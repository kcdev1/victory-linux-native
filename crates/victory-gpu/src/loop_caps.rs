//! `VICTORY_LOOP_CAPS=1` (diagnostics builds, off unless `1`): the loops our
//! translator cuts short, per shader.
//!
//! The translation stops every loop after a number of iterations per entry
//! (`victory_shader::emit::lower`, `count_iteration`: 128 in a pixel
//! program, 256 in a vertex, mesh or other non-compute one, 4,096 in a
//! compute one, unless `VICTORY_SHADER_LOOP_LIMIT` says otherwise). A loop
//! that runs longer on the console is cut: a conditional back edge falls
//! through to the loop's exit, an unconditional one discards the lane. The
//! console's `PS_IntegrateEnvBRDF` runs three loops of 256, 256 and 512
//! trips (1,024 samples each, unrolled); cut at 128 they filled the
//! lighting's DFG table at half its value, and every bounce-lit surface came
//! out 2x too dark (2026-12-02, a day's hunt).
//!
//! Since 1ead60ad (`victory_shader::emit::trips`) a loop whose trip count
//! the code fixes runs that count whole, below `TRIP_CEILING` (65,536) and
//! when no other loop is around or inside it; every other loop keeps the
//! cap.
//!
//! At a shader's first bind its native loops are read ([`loops`]): a loop
//! whose back edge tests a scalar counter set to a constant before the loop
//! and stepped by constants in it (through copies too) has a trip count the
//! code fixes; any other loop's count depends on data. A shader with a loop
//! of known count past its stage's cap that the translator still cuts
//! (nested, or 65,536 trips or more) gets one line then (`VICTORY_LOOP_CAPS:
//! shader ... loops the translator cuts`); its draws and dispatches are
//! counted, and every [`SUMMARY_FRAMES`] presented frames a line names
//! those that ran and how often, with the ops of shaders whose counted
//! loops past the cap run whole (the rule engaged: `PS_IntegrateEnvBRDF`
//! among them) and the ops of shaders whose loops have a data-driven count
//! (cut only when the data runs them past the cap; this census cannot see
//! that: `tools/gcn_emu.py loops` runs a program on given inputs and
//! reports it).
//!
//! The caps and the whole-count rule are read here as the lowering applies
//! them (shortcut: kept in step by hand with `lower.rs` `count_iteration`
//! and `trips.rs`; this reads the native code, the translator its IR, so
//! a shape one proves and the other does not is counted differently).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use victory_shader::HwStage;
use victory_shader::gfx10::{Encoding, Instruction};

use crate::object::This;

/// Presented frames between two summary lines.
const SUMMARY_FRAMES: u64 = 512;

/// The most iterations a loop is followed for when its count is worked
/// out ([`trips`]); past it the count is taken as not fixed.
const FOLLOW_MOST: u32 = 1 << 20;

/// `victory_shader::emit::trips::TRIP_CEILING`: a known count this large or
/// larger keeps the stage's cap.
const TRIP_CEILING: u32 = 1 << 16;

/// Whether `VICTORY_LOOP_CAPS=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_LOOP_CAPS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "VICTORY_LOOP_CAPS: shaders with loops past the translator's cap are named at their first bind, \
                 their ops counted every {SUMMARY_FRAMES} frames"
            );
        }
        on
    })
}

/// A loop of a native program: the back edge's branch at `latch` to
/// `header`, and how many times the header runs per entry when the code
/// fixes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Loop {
    pub(crate) header: usize,
    pub(crate) latch: usize,
    pub(crate) trips: Option<u32>,
}

/// What [`loops`] found in one shader, against its stage's cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) stage: &'static str,
    pub(crate) cap: u32,
    /// Loops of known count past the cap that the translator cuts.
    pub(crate) over: Vec<Loop>,
    /// Loops of known count past the cap that it runs whole.
    pub(crate) whole: Vec<Loop>,
    /// Loops whose count depends on data.
    pub(crate) unknown: usize,
    /// Loops of known count within the cap.
    pub(crate) within: usize,
}

impl Census {
    fn of(stage: HwStage, insts: &[Instruction], limit: u32) -> Census {
        let cap = stage_cap(stage, limit);
        let mut c = Census { stage: stage_name(stage), cap, over: Vec::new(), whole: Vec::new(), unknown: 0, within: 0 };
        let all = loops(insts);
        // A loop with another inside it or around it (their ranges nest).
        let nested = |l: &Loop| {
            all.iter().any(|o| o != l && (o.header <= l.header && l.latch <= o.latch || l.header <= o.header && o.latch <= l.latch))
        };
        let runs_whole = limit == victory_shader::emit::DEFAULT_LOOP_LIMIT;
        for l in &all {
            match l.trips {
                Some(t) if t > cap && runs_whole && t < TRIP_CEILING && !nested(l) => c.whole.push(*l),
                Some(t) if t > cap => c.over.push(*l),
                Some(_) => c.within += 1,
                None => c.unknown += 1,
            }
        }
        c
    }

    /// The loops past the cap the translator cuts, as a line says them.
    fn over_text(&self) -> String {
        loops_text(&self.over)
    }
}

fn loops_text(loops: &[Loop]) -> String {
    loops
        .iter()
        .map(|l| format!("{:#06x}-{:#06x} {} trips", l.header, l.latch, l.trips.unwrap_or(0)))
        .collect::<Vec<_>>()
        .join(", ")
}

impl Census {
    /// Whether ops of this shader are counted ([`drawn`]).
    fn counted(&self) -> bool {
        !self.over.is_empty() || !self.whole.is_empty() || self.unknown > 0
    }
}

fn stage_name(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Ls => "Ls",
        HwStage::Hs => "Hs",
        HwStage::Es => "Es",
        HwStage::Gs => "Gs",
        HwStage::Vs => "Vs",
        HwStage::Ps => "Ps",
        HwStage::Ms => "Ms",
        HwStage::Cs => "Cs",
    }
}

/// The lowering's cap for a stage (`count_iteration`): `limit` is
/// `victory_shader::emit::loop_limit()`, which only a switch moves from its
/// default.
pub(crate) fn stage_cap(stage: HwStage, limit: u32) -> u32 {
    if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
        return limit;
    }
    match stage {
        HwStage::Ps => 1 << 7,
        HwStage::Cs => 1 << 12,
        _ => 1 << 8,
    }
}

/// A scalar operand field: an SGPR (0-105), an inline integer, or the
/// literal after the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Sgpr(u8),
    Value(i64),
    Other,
}

fn src(field: u32, inst: &Instruction) -> Src {
    match field {
        0..=105 => Src::Sgpr(field as u8),
        128..=192 => Src::Value(i64::from(field) - 128),
        193..=208 => Src::Value(192 - i64::from(field)),
        255 => inst.words.get(1).map_or(Src::Other, |&w| Src::Value(i64::from(w as i32))),
        _ => Src::Other,
    }
}

/// A SOPP branch's target, if `inst` is one.
fn branch_target(inst: &Instruction) -> Option<usize> {
    let name = inst.name()?;
    if inst.encoding != Encoding::Sopp || !(name == "s_branch" || name.starts_with("s_cbranch_")) {
        return None;
    }
    let simm = i64::from((inst.words[0] & 0xffff) as u16 as i16);
    usize::try_from(inst.offset as i64 + 4 + simm * 4).ok()
}

/// The SGPRs a scalar or vector instruction writes, as far as a counter
/// check needs (conservative: an instruction whose destination is not
/// read here is taken to write nothing scalar unless it is SMEM or a lane
/// read).
fn sgpr_writes(inst: &Instruction) -> Vec<u8> {
    let w = inst.words[0];
    let name = inst.name().unwrap_or("");
    let wide = |n: u8| if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") { vec![n, n + 1] } else { vec![n] };
    match inst.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk if !name.starts_with("s_cmpk_") => wide(((w >> 16) & 0x7f) as u8),
        Encoding::Smem => {
            let n = ((w >> 6) & 0x7f) as u8;
            let count = match name.rsplit_once("dword").map(|(_, c)| c) {
                Some("x2") => 2,
                Some("x4") => 4,
                Some("x8") => 8,
                Some("x16") => 16,
                _ => 1,
            };
            (0..count).map(|k| n.saturating_add(k)).collect()
        }
        Encoding::Vop1 if name.starts_with("v_readfirstlane") => vec![((w >> 17) & 0xff) as u8],
        Encoding::Vop3 if name.starts_with("v_cmp") || name.starts_with("v_read") || name.contains("_co_") => {
            vec![(w & 0xff) as u8, ((w & 0xff) as u8).saturating_add(1)]
        }
        _ => Vec::new(),
    }
}

/// The loops of a program (each back edge), with their trip counts where
/// the code fixes them.
pub(crate) fn loops(insts: &[Instruction]) -> Vec<Loop> {
    let mut out = Vec::new();
    for (bi, b) in insts.iter().enumerate() {
        let Some(h) = branch_target(b) else { continue };
        if h > b.offset {
            continue;
        }
        let trips = insts.iter().position(|i| i.offset == h).and_then(|hi| trips(insts, hi, bi));
        out.push(Loop { header: h, latch: b.offset, trips });
    }
    out
}

/// A scalar register's value in a loop body ([`trips`]): the header value
/// of an SGPR plus a constant, a constant, or anything else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Header(u8, i64),
    Value(i64),
    Unknown,
}

impl Sym {
    fn plus(self, k: i64) -> Sym {
        match self {
            Sym::Header(r, c) => Sym::Header(r, c + k),
            Sym::Value(v) => Sym::Value(v + k),
            Sym::Unknown => Sym::Unknown,
        }
    }
}

/// How a scalar compare tests its two values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cmp {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

impl Cmp {
    fn of(word: &str) -> Option<Cmp> {
        Some(match word {
            "eq" => Cmp::Eq,
            "lg" => Cmp::Ne,
            "gt" => Cmp::Gt,
            "ge" => Cmp::Ge,
            "lt" => Cmp::Lt,
            "le" => Cmp::Le,
            _ => return None,
        })
    }

    fn test(self, a: i64, b: i64) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
        }
    }
}

/// The header runs per entry of the loop from `insts[hi]` to the back edge
/// `insts[bi]`, when the code fixes it: the back edge branches on SCC, set
/// by a compare of one SGPR with a constant; that SGPR's only writes in the
/// loop add constants to itself; and the last write before the loop sets
/// it to a constant. The count is followed iteration by iteration (32-bit
/// wrapping, signed or unsigned as the compare is).
fn trips(insts: &[Instruction], hi: usize, bi: usize) -> Option<u32> {
    let back = insts[bi].name()?;
    let continue_on = match back {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return None,
    };
    // The compare that set SCC last before the branch, inside the loop.
    let (ci, cmp) = (hi..bi).rev().find_map(|i| {
        let n = insts[i].name()?;
        if n.starts_with("s_cmp") {
            return Some(Some((i, n)));
        }
        // Another SCC writer first: not a counted loop.
        let scc = matches!(insts[i].encoding, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk)
            && !n.starts_with("s_mov")
            && !n.starts_with("s_movk")
            && !n.starts_with("s_cselect")
            && !n.starts_with("s_getpc");
        scc.then_some(None)
    })??;
    let w = insts[ci].words[0];
    let parts: Vec<&str> = cmp.split('_').collect();
    // s_cmp_<op>_<i32|u32> or s_cmpk_<op>_<i32|u32>
    let (op, kind) = (Cmp::of(parts.get(2)?)?, *parts.get(3)?);
    let signed = kind == "i32";
    let (reg, bound) = match insts[ci].encoding {
        Encoding::Sopk => {
            let imm = w & 0xffff;
            let k = if signed { i64::from(imm as u16 as i16) } else { i64::from(imm) };
            (((w >> 16) & 0x7f) as u8, k)
        }
        Encoding::Sopc => match (src(w & 0xff, &insts[ci]), src((w >> 8) & 0xff, &insts[ci])) {
            (Src::Sgpr(r), Src::Value(k)) => (r, k),
            _ => return None,
        },
        _ => return None,
    };
    let norm = |v: i64| -> i64 {
        let v = v as u32;
        if signed { i64::from(v as i32) } else { i64::from(v) }
    };
    // Scalar values through the loop body, as `header value of an SGPR +
    // a constant` ([`Sym`]): the counter may step through copies (s0 = s1
    // + 1; s0 += 1; s1 = s0 + 1, as `PS_IntegrateEnvBRDF`'s second loop).
    // A write inside a block the loop may skip (a forward branch within
    // it) is not followed.
    let skipped = |at: usize| {
        insts[hi..bi].iter().any(|i| branch_target(i).is_some_and(|t| t > i.offset && i.offset < at && at < t))
    };
    let mut sym: HashMap<u8, Sym> = HashMap::new();
    let read = |sym: &HashMap<u8, Sym>, r: u8| sym.get(&r).copied().unwrap_or(Sym::Header(r, 0));
    let mut at_compare = None;
    for (i, inst) in insts.iter().enumerate().take(bi).skip(hi) {
        if i == ci {
            at_compare = Some(read(&sym, reg));
        }
        let writes = sgpr_writes(inst);
        if writes.is_empty() {
            continue;
        }
        let w = inst.words[0];
        let name = inst.name().unwrap_or("");
        let value = match (name, inst.encoding) {
            _ if skipped(inst.offset) => Sym::Unknown,
            ("s_add_i32" | "s_add_u32" | "s_sub_i32" | "s_sub_u32", Encoding::Sop2) => {
                let sub = name.starts_with("s_sub");
                match (src(w & 0xff, inst), src((w >> 8) & 0xff, inst)) {
                    (Src::Sgpr(r), Src::Value(k)) => read(&sym, r).plus(if sub { -k } else { k }),
                    (Src::Value(k), Src::Sgpr(r)) if !sub => read(&sym, r).plus(k),
                    (Src::Value(a), Src::Value(b)) => Sym::Value(if sub { a - b } else { a + b }),
                    _ => Sym::Unknown,
                }
            }
            ("s_addk_i32", Encoding::Sopk) => read(&sym, ((w >> 16) & 0x7f) as u8).plus(i64::from((w & 0xffff) as u16 as i16)),
            ("s_mov_b32", Encoding::Sop1) => match src(w & 0xff, inst) {
                Src::Sgpr(r) => read(&sym, r),
                Src::Value(k) => Sym::Value(k),
                Src::Other => Sym::Unknown,
            },
            ("s_movk_i32", Encoding::Sopk) => Sym::Value(i64::from((w & 0xffff) as u16 as i16)),
            _ => Sym::Unknown,
        };
        for (k, r) in writes.into_iter().enumerate() {
            sym.insert(r, if k == 0 { value } else { Sym::Unknown });
        }
    }
    // The compare reads the counter's header value plus `before`; at the
    // back edge the counter is its header value plus `step`.
    let Some(Sym::Header(counter, before)) = at_compare else { return None };
    let Sym::Header(r, step) = read(&sym, counter) else { return None };
    if r != counter || step == 0 {
        return None;
    }
    let after = step - before;
    let reg = counter;
    // Its value on entry: the last write before the loop, a constant.
    let start = insts[..hi].iter().rev().find(|i| sgpr_writes(i).contains(&reg))?;
    let sw = start.words[0];
    let first = match (start.name()?, start.encoding) {
        ("s_mov_b32", Encoding::Sop1) => match src(sw & 0xff, start) {
            Src::Value(k) => k,
            _ => return None,
        },
        ("s_movk_i32", Encoding::Sopk) => i64::from((sw & 0xffff) as u16 as i16),
        _ => return None,
    };
    let mut v = first;
    for n in 1..=FOLLOW_MOST {
        v = norm(v + before);
        let again = op.test(v, bound) == continue_on;
        v = norm(v + after);
        if !again {
            return Some(n);
        }
    }
    None
}

/// The census of each shader looked at, by hash (`None`: no loop past the
/// cap and none of unknown count).
static CENSUS: LazyLock<Mutex<HashMap<String, Option<Arc<Census>>>>> = LazyLock::new(Default::default);

/// Some shader looked at has a loop past the cap or of unknown count: ops
/// are counted ([`drawn`]).
static COUNTING: AtomicBool = AtomicBool::new(false);

/// Ops since the last summary: by shader hash, those with loops past the
/// cap; and the ops (and shaders) whose loops only have data-driven counts.
#[derive(Default)]
struct Ran {
    over: HashMap<String, u64>,
    unknown_ops: u64,
    unknown_shaders: std::collections::HashSet<String>,
    /// Ops of shaders whose counted loops past the cap run whole.
    whole_ops: u64,
    since: u64,
}

static RAN: LazyLock<Mutex<Ran>> = LazyLock::new(Default::default);

/// A pipeline's shader is bound for the first time (`crate::pipeline::bound`):
/// its loops are read, once per hash, and one with loops past the cap is
/// named.
pub(crate) fn first_bind(hash: &str, container: &[u8], frame: u64) {
    if !on() {
        return;
    }
    if CENSUS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(hash) {
        return;
    }
    let census = census_of(container);
    let keep = census.as_ref().filter(|c| c.counted()).cloned().map(Arc::new);
    if let Some(c) = &keep {
        COUNTING.store(true, Ordering::Relaxed);
        if !c.over.is_empty() {
            tracing::info!(
                frame,
                "VICTORY_LOOP_CAPS: shader {hash} ({}) has loops the translator cuts at its cap of {}: {} \
                 (nested, or {TRIP_CEILING} trips or more); {} more of a known count run whole, {} of a data-driven count, \
                 {} within the cap",
                c.stage,
                c.cap,
                c.over_text(),
                c.whole.len(),
                c.unknown,
                c.within
            );
        }
    }
    CENSUS.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_owned(), keep);
}

/// The census of a shader container's native program(s): their loops
/// against the cap of their stage (the first program's census when it has
/// several; none if it has no native code or it does not decode).
fn census_of(container: &[u8]) -> Option<Census> {
    use victory_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = victory_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    let limit = victory_shader::emit::loop_limit();
    let mut all: Option<Census> = None;
    for p in &programs {
        let Ok(insts) = victory_shader::gfx10::decode(&p.code) else { continue };
        let c = Census::of(p.stage, &insts, limit);
        match &mut all {
            None => all = Some(c),
            Some(a) => {
                a.over.extend(c.over);
                a.unknown += c.unknown;
                a.within += c.within;
            }
        }
    }
    all
}

/// A draw or dispatch with pipeline `pipeline` is recorded: counted for its
/// shaders the census keeps.
pub(crate) fn drawn(pipeline: This) {
    if !COUNTING.load(Ordering::Relaxed) {
        return;
    }
    let Some(p) = crate::pipeline::host_pipeline(pipeline) else { return };
    let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = RAN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut unknown, mut whole) = (false, false);
    for s in &p.stages {
        if let Some(Some(c)) = census.get(&s.shader.hash) {
            if !c.over.is_empty() {
                *ran.over.entry(s.shader.hash.clone()).or_default() += 1;
            } else if !c.whole.is_empty() {
                whole = true;
            } else {
                unknown = true;
                if ran.unknown_shaders.len() < 1 << 16 {
                    ran.unknown_shaders.insert(s.shader.hash.clone());
                }
            }
        }
    }
    ran.unknown_ops += u64::from(unknown);
    ran.whole_ops += u64::from(whole);
}

/// At the present of `frame`: every [`SUMMARY_FRAMES`] frames, a line of
/// what ran since the last.
pub(crate) fn present(frame: u64) {
    if !on() || !frame.is_multiple_of(SUMMARY_FRAMES) {
        return;
    }
    let ran = std::mem::take(&mut *RAN.lock().unwrap_or_else(|e| e.into_inner()));
    let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let looked = census.len();
    let line = summary(&ran.over, |h| census.get(h).cloned().flatten());
    tracing::info!(
        frame,
        "VICTORY_LOOP_CAPS: frames {}-{frame}: {line}; {} ops ran counted loops past the cap whole; {} ops of {} shaders \
         whose loops have a data-driven count (cut only if they run past the cap); {looked} shaders looked at",
        ran.since.max(frame.saturating_sub(SUMMARY_FRAMES) + 1),
        ran.whole_ops,
        ran.unknown_ops,
        ran.unknown_shaders.len()
    );
    drop(census);
    RAN.lock().unwrap_or_else(|e| e.into_inner()).since = frame + 1;
}

/// The summary's part for shaders with loops past the cap: each with its
/// ops, most first.
fn summary(over: &HashMap<String, u64>, census: impl Fn(&str) -> Option<Arc<Census>>) -> String {
    if over.is_empty() {
        return "no op ran a shader with a loop the translator cuts at its cap".to_owned();
    }
    let mut v: Vec<(&String, &u64)> = over.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let total: u64 = over.values().sum();
    let each: Vec<String> = v
        .iter()
        .map(|(h, n)| match census(h) {
            Some(c) => format!("{h} {} x{n} ({}; cap {})", c.stage, c.over_text(), c.cap),
            None => format!("{h} x{n}"),
        })
        .collect();
    format!("{} shaders with loops the translator cuts at its cap ran {total} ops: {}", over.len(), each.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sop1(op: u32, sdst: u32, s0: u32) -> u32 {
        0xbe80_0000 | sdst << 16 | op << 8 | s0
    }
    fn sop2(op: u32, sdst: u32, s0: u32, s1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | s1 << 8 | s0
    }
    fn sopk(op: u32, sdst: u32, imm: u32) -> u32 {
        0xb000_0000 | op << 23 | sdst << 16 | (imm & 0xffff)
    }
    fn sopc(op: u32, s0: u32, s1: u32) -> u32 {
        0xbf00_0000 | op << 16 | s1 << 8 | s0
    }
    fn sopp(op: u32, imm: i32) -> u32 {
        0xbf80_0000 | op << 16 | (imm as u32 & 0xffff)
    }
    const NOP: u32 = 0xbf80_0000;
    const ENDPGM: u32 = 0xbf81_0000;
    const MOV: u32 = 3; // s_mov_b32 (SOP1)
    const ADD_I32: u32 = 2; // s_add_i32 (SOP2)
    const MOVK: u32 = 0; // s_movk_i32 (SOPK)
    const ADDK: u32 = 0xf; // s_addk_i32 (SOPK)
    const CMPK_EQ_I32: u32 = 3; // (SOPK)
    const CMP_LT_I32: u32 = 4; // (SOPC)
    const SCC0: u32 = 4;
    const SCC1: u32 = 5;
    const VCCNZ: u32 = 7;
    const BRANCH: u32 = 2;
    /// Inline integer `n` (0-64) as a scalar operand field.
    fn int(n: u32) -> u32 {
        128 + n
    }

    fn decode(words: &[u32]) -> Vec<Instruction> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        victory_shader::gfx10::decode(&bytes).expect("decodes")
    }

    /// A branch at word `at` back to word `to`.
    fn back(op: u32, at: usize, to: usize) -> u32 {
        sopp(op, to as i32 - at as i32 - 1)
    }

    /// The shape of `PS_IntegrateEnvBRDF`'s loops: s2 = 0; body; s2 += 1;
    /// s_cmpk_eq_i32 s2, 256; s_cbranch_scc0 back.
    fn counted(step_adds: usize, bound: u32) -> Vec<u32> {
        let mut w = vec![sop1(MOV, 2, int(0)), NOP];
        let header = w.len() - 1;
        for _ in 0..step_adds {
            w.push(sop2(ADD_I32, 2, 2, int(1)));
        }
        w.push(sopk(CMPK_EQ_I32, 2, bound));
        let at = w.len();
        w.push(back(SCC0, at, header));
        w.push(ENDPGM);
        w
    }

    #[test]
    fn a_counted_loop_has_its_trips() {
        let insts = decode(&counted(1, 256));
        assert_eq!(insts[1].name(), Some("s_nop"));
        assert_eq!(insts[3].name(), Some("s_cmpk_eq_i32"));
        let l = loops(&insts);
        assert_eq!(l, vec![Loop { header: 4, latch: 16, trips: Some(256) }]);
    }

    #[test]
    fn an_unrolled_counter_steps_by_its_adds() {
        // Two adds of 1 a trip, to 1024: 512 trips (the table's third loop).
        assert_eq!(loops(&decode(&counted(2, 1024)))[0].trips, Some(512));
    }

    #[test]
    fn other_starts_steps_and_compares() {
        // s3 = 10 (movk); body; s3 += 5 (addk); s_cmp_lt_i32 s3, 60; scc1 back: 10 -> 15 .. 60: 10 trips.
        let w = vec![
            sopk(MOVK, 3, 10),
            NOP,
            sopk(ADDK, 3, 5),
            sopc(CMP_LT_I32, 3, int(60)),
            back(SCC1, 4, 1),
            ENDPGM,
        ];
        assert_eq!(loops(&decode(&w))[0].trips, Some(10));
        // Counting down: s4 = 40; s4 -= ... as an add of a literal -2 (255 + literal).
        let w = vec![sop1(MOV, 4, int(40)), NOP, sop2(ADD_I32, 4, 4, 255), 0xffff_fffe, sopk(CMPK_EQ_I32, 4, 0), back(SCC0, 5, 1), ENDPGM];
        assert_eq!(loops(&decode(&w))[0].trips, Some(20));
    }

    #[test]
    fn a_counter_stepped_through_a_copy() {
        // PS_IntegrateEnvBRDF's second loop: s1 = 0; header; s0 = s1 + 1;
        // s0 += 1; s0 += 1; s1 = s0 + 1; s_cmpk_eq_i32 s1, 1024; scc0 back.
        let w = vec![
            sop1(MOV, 1, int(0)),
            NOP,
            sop2(ADD_I32, 0, 1, int(1)),
            sop2(ADD_I32, 0, 0, int(1)),
            sop2(ADD_I32, 0, 0, int(1)),
            sop2(ADD_I32, 1, 0, int(1)),
            sopk(CMPK_EQ_I32, 1, 1024),
            back(SCC0, 7, 1),
            ENDPGM,
        ];
        assert_eq!(loops(&decode(&w))[0].trips, Some(256));
    }

    #[test]
    fn a_step_the_loop_may_skip_is_not_followed() {
        // header; s_cbranch_vccnz over one add; add; add; compare; back.
        let w = vec![
            sop1(MOV, 2, int(0)),
            NOP,
            sopp(VCCNZ, 1),
            sop2(ADD_I32, 2, 2, int(1)),
            sop2(ADD_I32, 2, 2, int(1)),
            sopk(CMPK_EQ_I32, 2, 256),
            back(SCC0, 6, 1),
            ENDPGM,
        ];
        assert_eq!(loops(&decode(&w))[0].trips, None);
    }

    #[test]
    fn data_driven_loops_have_no_count() {
        // A back edge on VCC.
        let w = vec![NOP, NOP, back(VCCNZ, 2, 1), ENDPGM];
        assert_eq!(loops(&decode(&w))[0].trips, None);
        // A counter the loop also sets otherwise.
        let mut w = counted(1, 256);
        w.insert(2, sop1(MOV, 2, 7));
        // (the branch moved one word: rebuild it)
        let at = w.len() - 2;
        w[at] = back(SCC0, at, 1);
        assert_eq!(loops(&decode(&w))[0].trips, None);
        // A counter set from a register before the loop.
        let mut w = counted(1, 256);
        w[0] = sop1(MOV, 2, 9);
        assert_eq!(loops(&decode(&w))[0].trips, None);
        // An unconditional back edge (the exit is elsewhere).
        let w = vec![NOP, NOP, back(BRANCH, 2, 1), ENDPGM];
        assert_eq!(loops(&decode(&w))[0].trips, None);
    }

    #[test]
    fn the_census_holds_loops_past_the_stage_cap() {
        let insts = decode(&counted(1, 256));
        let limit = victory_shader::emit::DEFAULT_LOOP_LIMIT;
        // Past the pixel cap, alone: run whole (trips.rs).
        let ps = Census::of(HwStage::Ps, &insts, limit);
        assert_eq!((ps.cap, ps.over.len(), ps.whole.len(), ps.within), (128, 0, 1, 0));
        let cs = Census::of(HwStage::Cs, &insts, limit);
        assert_eq!((cs.cap, cs.over.len(), cs.whole.len(), cs.within), (4096, 0, 0, 1));
        assert_eq!(Census::of(HwStage::Vs, &insts, limit).cap, 256);
        // A cap the switch sets holds for every stage, counted loops too.
        let set = Census::of(HwStage::Cs, &insts, 64);
        assert_eq!((set.over.len(), set.whole.len()), (1, 0));
        assert_eq!(set.over_text(), "0x0004-0x0010 256 trips");
        // 65,536 trips or more: cut.
        let w = vec![sop1(MOV, 2, int(0)), NOP, sop2(ADD_I32, 2, 2, int(1)), sopc(CMP_LT_I32, 2, 255), 70_000, back(SCC1, 5, 1), ENDPGM];
        let big = Census::of(HwStage::Ps, &decode(&w), limit);
        assert_eq!((big.over.len(), big.whole.len()), (1, 0));
        assert_eq!(big.over[0].trips, Some(70_000));
        let mut w = counted(1, 0);
        w[0] = sopk(MOVK, 2, 0x8000); // from -32768 up to 0 ... 32768 trips: whole
        assert_eq!(Census::of(HwStage::Ps, &decode(&w), limit).whole[0].trips, Some(32768));
    }

    #[test]
    fn a_counted_loop_in_another_keeps_the_cap() {
        // outer: s3 = 0; [inner: s2 = 0; s2 += 1; s2 == 256?] s3 += 1; s3 == 2?
        let w = vec![
            sop1(MOV, 3, int(0)),
            sop1(MOV, 2, int(0)),
            NOP,
            sop2(ADD_I32, 2, 2, int(1)),
            sopk(CMPK_EQ_I32, 2, 256),
            back(SCC0, 5, 2),
            sop2(ADD_I32, 3, 3, int(1)),
            sopk(CMPK_EQ_I32, 3, 2),
            back(SCC0, 8, 1),
            ENDPGM,
        ];
        let insts = decode(&w);
        let l = loops(&insts);
        assert_eq!((l[0].trips, l[1].trips), (Some(256), Some(2)));
        let c = Census::of(HwStage::Ps, &insts, victory_shader::emit::DEFAULT_LOOP_LIMIT);
        assert_eq!((c.over.len(), c.whole.len(), c.within), (1, 0, 1));
        assert_eq!(c.over_text(), "0x0008-0x0014 256 trips");
    }

    /// A real program's loops: `tools/disasm.sh <hash>`'s listing copied to
    /// `target/loop-caps-probe.txt` (never into the repo), then
    /// `cargo test ... loop_caps -- --ignored --nocapture`. For
    /// PS_IntegrateEnvBRDF (a467d848ace5810d): 256, 256 and 512 trips.
    #[test]
    #[ignore = "needs a listing in target/loop-caps-probe.txt"]
    fn a_listing_from_tools_disasm() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/loop-caps-probe.txt");
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let mut bytes = Vec::new();
        for line in text.lines() {
            let Some((off, rest)) = line.trim_start().split_once(": ") else { continue };
            if off.len() != 6 || !off.chars().all(|c| c.is_ascii_hexdigit()) {
                continue;
            }
            for w in rest.split_whitespace().take_while(|w| w.len() == 8 && w.chars().all(|c| c.is_ascii_hexdigit())) {
                bytes.extend(u32::from_str_radix(w, 16).unwrap().to_le_bytes());
            }
        }
        // (A listing does not always give every word back: then this
        // probe cannot rebuild the program and says so.)
        let insts = match victory_shader::gfx10::decode(&bytes) {
            Ok(insts) => insts,
            Err(e) => return println!("the listing's words do not decode as a program: {e}"),
        };
        for l in loops(&insts) {
            println!("loop {:#06x}-{:#06x}: {:?} trips", l.header, l.latch, l.trips);
        }
    }

    #[test]
    fn the_summary_names_shaders_most_ops_first() {
        let c = Arc::new(Census::of(HwStage::Ps, &decode(&counted(1, 256)), 64));
        let mut over = HashMap::new();
        over.insert("a467d848ace5810d".to_owned(), 1);
        over.insert("1111111111111111".to_owned(), 3);
        let line = summary(&over, |h| (h == "a467d848ace5810d").then(|| c.clone()));
        assert_eq!(
            line,
            "2 shaders with loops the translator cuts at its cap ran 4 ops: 1111111111111111 x3; \
             a467d848ace5810d Ps x1 (0x0004-0x0010 256 trips; cap 64)"
        );
        assert!(summary(&HashMap::new(), |_| None).starts_with("no op ran"));
    }
}
