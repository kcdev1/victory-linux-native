//! The sampler pass (tools/driver-cold-starts-2026-11-27.md, 2B), with
//! `VICTORY_SAMPLER_ORDER=1` and a prebuild (`VICTORY_PREBUILD=start` or
//! `wait`) only; unset, nothing here runs and nothing changes.
//!
//! Some runs of a warm build spent 8-94 s at the start while the NVIDIA
//! driver compiled again pipelines that load from our library: it filed
//! them under new cache keys, and almost only pipelines with static
//! samplers missed (961 of 4,815 with samplers against 45 of 2,453
//! without). Above the driver the inputs were the same: vkd3d-proton
//! hands each static sampler to the driver as an embedded sampler built
//! from its description alone (`d3d12_setup_static_sampler_info`), at a
//! binding that is its place in the root signature, and our root
//! signatures list a stage's samplers in the order its translation has
//! them (`s<n>`, by first use in the code, kept in the shader cache).
//! Inferred, not proven: the driver's key follows the order in which the
//! process first meets each distinct embedded sampler, which the
//! prebuild's 8 threads and its list change from run to run.
//!
//! So before the prebuild, on one thread, the driver meets every sampler in
//! the same order each run: one small compute pipeline per sampler
//! ([`victory_shader::emit::ours::sampler_place_cs`], which samples through
//! it), made in the order of the file `samplers-<title>-<model>.bin` beside
//! the recipes, kept for the whole process. The file only grows: every
//! distinct description in the order first seen, never reordered or
//! pruned. Those of this run's recipes not in it yet are added (in the
//! recipes' order) before the pass, those the title's pipelines meet later
//! when they are made ([`note`], only once a pipeline was made); it is
//! written after the pass and with the library's saves.
//!
//! An entry whose pipeline is refused is skipped and the pass goes on: the
//! others' order stays the same either way. A refused entry new this run is
//! not written (a title pipeline made with it later adds it at the end); one
//! the file had stays, costing one refusal a run. Only a run of
//! [`REFUSALS_IN_A_ROW`] refusals ends the pass (a limit of the driver's on
//! embedded samplers, say, which the rest would meet too).
//!
//! The pass's line: `prebuild       samplers placed N (new M) in X ms`, M
//! the recipes' samplers new to the file, then `, refused R (first at entry
//! n: ...)` and `, stopped at entry n of T` when that happened.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::recipe::{Reader, put};

/// Whether `VICTORY_SAMPLER_ORDER=1`.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SAMPLER_ORDER").is_ok_and(|v| v.trim() == "1"))
}

/// The words of a static sampler's description: what the driver's
/// embedded sampler is made from (not its register or visibility).
const WORDS: usize = 10;

/// A distinct static sampler: filter, address modes U, V and W, the LOD
/// bias's bits, maximum anisotropy, comparison function, border colour,
/// and the bits of the least and the most LOD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Entry([u32; WORDS]);

impl Entry {
    pub(super) fn of(d: &D3D12_STATIC_SAMPLER_DESC) -> Entry {
        Entry([
            d.Filter.0 as u32,
            d.AddressU.0 as u32,
            d.AddressV.0 as u32,
            d.AddressW.0 as u32,
            d.MipLODBias.to_bits(),
            d.MaxAnisotropy,
            d.ComparisonFunc.0 as u32,
            d.BorderColor.0 as u32,
            d.MinLOD.to_bits(),
            d.MaxLOD.to_bits(),
        ])
    }

    /// The sampler as the pass's root signature has it: `s0` in the
    /// translations' sampler space, for every stage.
    fn desc(&self) -> D3D12_STATIC_SAMPLER_DESC {
        let w = self.0;
        D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(w[0] as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
            MipLODBias: f32::from_bits(w[4]),
            MaxAnisotropy: w[5],
            ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
            MinLOD: f32::from_bits(w[8]),
            MaxLOD: f32::from_bits(w[9]),
            ShaderRegister: 0,
            RegisterSpace: victory_shader::emit::SAMPLER_SPACE,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }
    }

    /// A comparison sampler (the filter's reduction is comparison), which
    /// must be sampled with a reference.
    fn comparison(&self) -> bool {
        self.0[0] >> 7 & 3 == 1
    }
}

/// The file's first bytes.
const MAGIC: [u8; 4] = *b"VSMP";
/// The version of its layout: `VSMP`, this, then the entries' words,
/// little-endian, [`WORDS`] an entry.
const VERSION: u32 = 1;

/// The sampler file's name for the title `title` on the console model
/// `console`, beside the recipes (`recipe::file_name`).
fn file_name(title: &str, console: crate::console::Console) -> String {
    format!("samplers-{title}-{}.bin", super::recipe::model(console))
}

fn encode(entries: &[Entry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + entries.len() * WORDS * 4);
    out.extend_from_slice(&MAGIC);
    put(&mut out, VERSION);
    for e in entries {
        for &w in &e.0 {
            put(&mut out, w);
        }
    }
    out
}

/// The entries of a file's bytes, in its order (an entry given twice
/// counts at its first place; a cut last entry is left out); `None` for a
/// file that is not one of this version.
fn parse(bytes: &[u8]) -> Option<Vec<Entry>> {
    let mut r = Reader(bytes);
    if r.bytes(4)? != MAGIC || r.u32()? != VERSION {
        return None;
    }
    let mut order = Order::default();
    while r.0.len() >= WORDS * 4 {
        let mut w = [0; WORDS];
        for word in &mut w {
            *word = r.u32()?;
        }
        order.note(Entry(w));
    }
    Some(order.entries)
}

/// The samplers in the order first seen, which only grows.
#[derive(Default)]
struct Order {
    entries: Vec<Entry>,
    seen: HashSet<Entry>,
    /// Entries the file has: written up to here.
    saved: usize,
}

impl Order {
    fn of(entries: Vec<Entry>) -> Order {
        let mut order = Order::default();
        for e in entries {
            order.note(e);
        }
        order.saved = order.entries.len();
        order
    }

    /// The entries at `refused` (places in `entries`, rising) that the
    /// file does not have yet left out; those it has stay where they are.
    fn forget_unsaved(&mut self, refused: &[usize]) {
        let gone: HashSet<usize> = refused.iter().copied().filter(|&n| n >= self.saved).collect();
        if gone.is_empty() {
            return;
        }
        let mut n = 0;
        let seen = &mut self.seen;
        self.entries.retain(|e| {
            let keep = !gone.contains(&n);
            if !keep {
                seen.remove(e);
            }
            n += 1;
            keep
        });
    }

    /// `e` at the end unless seen before; whether it is new.
    fn note(&mut self, e: Entry) -> bool {
        let new = self.seen.insert(e);
        if new {
            self.entries.push(e);
        }
        new
    }

    /// Before a write: what the file has now (`disk`, which another run
    /// may have added to since it was read) first, in its order, then ours
    /// it does not have, in ours. Whether that is more than the file has.
    fn over(&mut self, disk: Vec<Entry>) -> bool {
        let had = disk.len();
        let mine = std::mem::take(&mut self.entries);
        *self = Order::of(disk);
        for e in mine {
            self.note(e);
        }
        self.saved = had;
        self.entries.len() > had
    }
}

/// This run's order, from the pass on; `None` before it (and without it).
static ORDER: Mutex<Option<(Order, PathBuf)>> = Mutex::new(None);
/// Whether the pass ran: [`note`] keeps samplers from then on.
static KEEPING: AtomicBool = AtomicBool::new(false);
/// The pass's pipelines and their root signatures, kept for the whole
/// process: the driver might free a sampler's place with its last
/// pipeline.
static PLACED: Mutex<Vec<(ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(Vec::new());

/// Once a host pipeline was made (`HostPipeline::new`; not for one
/// refused): its root signature's static samplers, those not met yet at
/// the end of the order. Without the pass, one look at a flag.
pub(super) fn note(samplers: &[D3D12_STATIC_SAMPLER_DESC]) {
    if samplers.is_empty() || !KEEPING.load(Ordering::Relaxed) {
        return;
    }
    let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((order, _)) = order.as_mut() {
        for s in samplers {
            order.note(Entry::of(s));
        }
    }
}

/// The samplers of `shaders`' translations in order, each stage's as its
/// root signature lists them; a shader whose translation is not known yet
/// gives none (none is made here).
fn of_shaders<'a>(shaders: impl IntoIterator<Item = &'a Arc<Shader>>) -> Vec<Entry> {
    let mut out = Vec::new();
    for s in shaders {
        if !s.translation_known() {
            continue;
        }
        let Some(t) = s.translated() else { continue };
        for (n, ss) in t.host.static_samplers.iter().enumerate() {
            out.push(Entry::of(&super::host::static_sampler(ss, n as u32, D3D12_SHADER_VISIBILITY_ALL)));
        }
    }
    out
}

/// The pass's list: the file's entries in order, then the samplers of
/// `found` (the recipes', in their order) the file does not have; the
/// count of those.
fn pass_list(file: Vec<Entry>, found: impl IntoIterator<Item = Entry>) -> (Order, usize) {
    let mut order = Order::of(file);
    let new = found.into_iter().filter(|&e| order.note(e)).count();
    (order, new)
}

/// The pass, before the prebuild makes or queues `pipelines`' shaders'
/// pipelines (their translations looked up already, `prebuild::run`): the
/// file of the pipeline cache's folder `dir` for `title`, this run's
/// recipes' samplers added, and a pipeline made for each in order.
pub(super) fn place(dir: &Path, title: &str, shaders: &[&Arc<Shader>]) {
    let began = Instant::now();
    let path = dir.join(file_name(title, crate::console::current()));
    let file = match std::fs::read(&path) {
        Ok(bytes) => match parse(&bytes) {
            Some(file) => file,
            None => {
                // Kept for a look, not written over.
                let aside = path.with_extension("bin.unread");
                let moved = std::fs::rename(&path, &aside);
                println!(
                    "prebuild       samplers: {} is damaged or of another version; {}, a new order begins",
                    path.display(),
                    match &moved {
                        Ok(()) => format!("moved to {}", aside.display()),
                        Err(e) => format!("not moved ({e})"),
                    }
                );
                if moved.is_err() {
                    return;
                }
                Vec::new()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            println!("prebuild       samplers not placed: {}: {e}", path.display());
            return;
        }
    };
    let had = file.len();
    let (mut order, new) = pass_list(file, of_shaders(shaders.iter().copied()));
    let Some(host) = crate::host::host() else {
        println!("prebuild       samplers not placed: no host device");
        return;
    };
    let total = order.entries.len();
    // Two forms of the shader: by default, and with a reference.
    let code = [false, true].map(victory_shader::emit::ours::sampler_place_cs);
    let pass = run(&order.entries, |n, e| {
        let made = make(&host.device, e, &code[usize::from(e.comparison())]);
        if let Err(err) = &made {
            tracing::warn!(entry = n, ?e, error = %err, "sampler pass: a pipeline refused; the entry is skipped");
            host.log_messages();
        }
        made
    });
    let count = pass.made.len();
    let mut tail = String::new();
    if let Some((n, err)) = &pass.first_refusal {
        tail += &format!(", refused {} (first at entry {n}: {err})", pass.refused.len());
    }
    if let Some(n) = pass.ended_at {
        tail += &format!(", stopped at entry {n} of {total} after {REFUSALS_IN_A_ROW} refusals in a row");
    }
    // Not written: a refused entry new this run (met again in a title
    // pipeline that is made, it comes back at the end).
    order.forget_unsaved(&pass.refused);
    PLACED.lock().unwrap_or_else(|e| e.into_inner()).extend(pass.made);
    *ORDER.lock().unwrap_or_else(|e| e.into_inner()) = Some((order, path.clone()));
    KEEPING.store(true, Ordering::Relaxed);
    save();
    let ms = began.elapsed().as_millis();
    println!(
        "prebuild       samplers placed {count} (new {new}) in {ms} ms ({had} from {}){tail}",
        path.display(),
    );
    tracing::info!(placed = count, new, had, refused = pass.refused.len(), ms, "sampler pass");
}

/// This many refusals in a row end the pass.
const REFUSALS_IN_A_ROW: usize = 16;

/// What the pass made of its list.
struct Pass<T> {
    /// The pipelines made, in the list's order.
    made: Vec<T>,
    /// The places of the entries refused, rising.
    refused: Vec<usize>,
    /// The first refusal: its place and error.
    first_refusal: Option<(usize, String)>,
    /// The place after the run of [`REFUSALS_IN_A_ROW`] refusals that ended
    /// the pass, if one did and entries were left: those were not tried.
    ended_at: Option<usize>,
}

/// The pass over `entries` in order, `make` for each (with its place): a
/// refusal skips that entry, a run of [`REFUSALS_IN_A_ROW`] ends the pass.
fn run<T, E: std::fmt::Display>(entries: &[Entry], mut make: impl FnMut(usize, &Entry) -> Result<T, E>) -> Pass<T> {
    let mut pass = Pass {
        made: Vec::with_capacity(entries.len()),
        refused: Vec::new(),
        first_refusal: None,
        ended_at: None,
    };
    let mut in_a_row = 0;
    for (n, e) in entries.iter().enumerate() {
        match make(n, e) {
            Ok(made) => {
                pass.made.push(made);
                in_a_row = 0;
            }
            Err(err) => {
                pass.refused.push(n);
                pass.first_refusal.get_or_insert_with(|| (n, err.to_string()));
                in_a_row += 1;
                if in_a_row == REFUSALS_IN_A_ROW {
                    if n + 1 < entries.len() {
                        pass.ended_at = Some(n + 1);
                    }
                    break;
                }
            }
        }
    }
    pass
}

/// The pass's pipeline for `e`: a root signature of that one sampler and
/// the shader `code` sampling through it.
fn make(device: &ID3D12Device, e: &Entry, code: &[u8]) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let (root, _) = super::host::root_signature(device, &[], &[e.desc()], true)?;
    // SAFETY: the description points at live data and never releases its
    // pointer.
    let pso: ID3D12PipelineState = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })
    }?;
    Ok((root, pso))
}

/// From the pass and the library's saves (`library::save`): the samplers
/// met since the last write, at the end of the file. Without the pass,
/// nothing.
pub(super) fn save() {
    if !KEEPING.load(Ordering::Relaxed) {
        return;
    }
    let mut kept = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    let Some((order, path)) = kept.as_mut() else { return };
    if order.entries.len() == order.saved {
        return;
    }
    let disk = match std::fs::read(&*path) {
        Ok(bytes) => match parse(&bytes) {
            Some(disk) => disk,
            None => {
                tracing::warn!(path = %path.display(), "sampler order not saved: the file is not ours now");
                return;
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "sampler order not saved");
            return;
        }
    };
    if !order.over(disk) {
        return;
    }
    match super::library::write_atomically(path, &encode(&order.entries)) {
        Ok(()) => {
            tracing::info!(samplers = order.entries.len(), new = order.entries.len() - order.saved, "sampler order saved");
            order.saved = order.entries.len();
        }
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "sampler order not saved"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::tests::shuffled;

    fn entry(n: u32) -> Entry {
        Entry([n, 1, 2, 3, 0.5f32.to_bits(), 1, 4, 2, 0, 13.0f32.to_bits()])
    }

    /// An entry is the description the driver's sampler is made from: the
    /// register and the stage do not count; comparison follows the
    /// filter's reduction.
    #[test]
    fn an_entry_is_the_sampler_s_description() {
        let s = victory_shader::emit::StaticSampler::from_words([0x3088, 0x0054_0100, 0x1400_0080, 0x8000_0000]);
        let a = super::super::host::static_sampler(&s, 3, D3D12_SHADER_VISIBILITY_PIXEL);
        let b = super::super::host::static_sampler(&s, 0, D3D12_SHADER_VISIBILITY_VERTEX);
        assert_eq!(Entry::of(&a), Entry::of(&b));
        let d = Entry::of(&a).desc();
        assert_eq!(Entry::of(&d), Entry::of(&a));
        assert_eq!((d.ShaderRegister, d.RegisterSpace), (0, victory_shader::emit::SAMPLER_SPACE));
        assert_eq!(d.ShaderVisibility, D3D12_SHADER_VISIBILITY_ALL);
        assert_eq!((d.MipLODBias, d.MinLOD, d.MaxLOD), (0.5, 1.0, 5.25));
        let mut c = s;
        c.filter |= 0x80;
        let cmp = Entry::of(&super::super::host::static_sampler(&c, 0, D3D12_SHADER_VISIBILITY_ALL));
        assert!(cmp.comparison() && !Entry::of(&a).comparison());
        // Minimum and maximum reductions are not comparisons.
        for filter in [0x115, 0x195, 0x1D5] {
            assert!(!Entry([filter, 0, 0, 0, 0, 0, 0, 0, 0, 0]).comparison(), "{filter:#x}");
        }
    }

    /// The file reads back in its order; a file of another version or
    /// layout reads as none, a cut last entry is left out, an entry given
    /// twice counts at its first place.
    #[test]
    fn the_file_reads_back_in_its_order() {
        let entries: Vec<Entry> = [5, 3, 9, 1].map(entry).to_vec();
        let bytes = encode(&entries);
        assert_eq!(bytes.len(), 8 + 4 * 40);
        assert_eq!(parse(&bytes), Some(entries.clone()));
        assert_eq!(parse(&encode(&[])), Some(Vec::new()));
        assert_eq!(parse(&bytes[..bytes.len() - 7]), Some(entries[..3].to_vec()));
        let mut other = bytes.clone();
        other[4] = 2;
        assert_eq!(parse(&other), None);
        assert_eq!(parse(b"VPRC\x01\0\0\0"), None);
        assert_eq!(parse(&bytes[..6]), None);
        let twice = encode(&[entry(5), entry(3), entry(5), entry(7)]);
        assert_eq!(parse(&twice), Some([5, 3, 7].map(entry).to_vec()));
    }

    /// Over runs that meet samplers in shuffled orders, every write keeps
    /// what the file had as its start, in its order, and adds each new
    /// sampler once; nothing is ever pruned. Another writer's additions
    /// stay before this run's.
    #[test]
    fn the_file_only_grows_at_its_end() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(file_name("0123456789abcdef", crate::console::Console::SeriesS));
        let mut before: Vec<Entry> = Vec::new();
        for run in 0..20u64 {
            let disk = std::fs::read(&path).ok().and_then(|b| parse(&b)).unwrap_or_default();
            assert_eq!(disk, before, "run {run}");
            let mut order = Order::of(disk.clone());
            // Some samplers seen before, some new, in a shuffled order.
            for i in shuffled(12, run + 1) {
                order.note(entry((i as u32) * 7 % (6 + run as u32 * 3)));
            }
            if run == 9 {
                // Meanwhile another run added two (one this run met too).
                let mut theirs = disk.clone();
                theirs.extend([entry(1000), entry(0)].into_iter().filter(|e| !disk.contains(e)));
                std::fs::write(&path, encode(&theirs)).unwrap();
            }
            let now = std::fs::read(&path).ok().and_then(|b| parse(&b)).unwrap_or_default();
            if order.over(now.clone()) {
                std::fs::write(&path, encode(&order.entries)).unwrap();
            }
            let after = parse(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(after[..now.len()], now[..], "run {run}: the file's start kept");
            assert_eq!(after[..before.len()], before[..], "run {run}");
            let distinct: HashSet<_> = after.iter().collect();
            assert_eq!(distinct.len(), after.len(), "run {run}: once each");
            before = after;
        }
        assert!(before.contains(&entry(1000)));
    }

    /// The pass places the file's samplers in its order, then the recipes'
    /// new ones in the recipes' order, each once.
    #[test]
    fn the_pass_places_the_file_then_the_recipes_new_samplers() {
        let file = [4, 2, 8].map(entry).to_vec();
        let found = [2, 6, 4, 6, 1, 8, 3].map(entry);
        let (order, new) = pass_list(file.clone(), found);
        assert_eq!(order.entries, [4, 2, 8, 6, 1, 3].map(entry));
        assert_eq!(new, 3);
        assert_eq!(order.saved, 3, "the new ones are written");
        let (again, new) = pass_list(order.entries.clone(), found);
        assert_eq!((again.entries, new), (order.entries, 0));
        let (empty, new) = pass_list(Vec::new(), []);
        assert!(empty.entries.is_empty() && new == 0);
    }

    /// The recipes' samplers come from the translations known, stage by
    /// stage in the pipelines' order, each stage's in its root signature's
    /// order; a shader not looked up gives none and is not translated.
    #[test]
    fn the_recipes_samplers_follow_the_translations() {
        let words = [[0x92, 0x00c0_0000, 0x1400_0000, 0], [0x92, 0x00c0_0000, 0x1850_0000, 0], [0x3088, 0x0054_0100, 0x1400_0080, 0x8000_0000]];
        let a = super::super::tests::with_samplers(&words[..2]);
        let b = super::super::tests::with_samplers(&words[1..]);
        let unknown = super::super::shader("compute", b"a shader whose translation was never looked up");
        let got = of_shaders([&a, &unknown, &b]);
        let want: Vec<Entry> = [0, 1, 1, 2]
            .map(|n| {
                let s = victory_shader::emit::StaticSampler::from_words(words[n]);
                Entry::of(&super::super::host::static_sampler(&s, 0, D3D12_SHADER_VISIBILITY_ALL))
            })
            .to_vec();
        assert_eq!(got, want);
        assert!(!unknown.translation_known());
    }

    /// A refused entry is skipped and the pass goes on with the next, in
    /// order; only a run of refusals ends it. A refused entry new this run
    /// is not written and comes back at the end when met again; one the
    /// file had stays at its place.
    #[test]
    fn a_refused_entry_is_skipped() {
        let entries: Vec<Entry> = (0..40).map(entry).collect();
        let mut tried = Vec::new();
        let pass = run(&entries, |n, e| {
            tried.push(n);
            if [3, 7, 8].contains(&n) { Err(format!("refused {}", e.0[0])) } else { Ok(n) }
        });
        assert_eq!(tried, (0..40).collect::<Vec<_>>(), "every entry tried, in order");
        assert_eq!(pass.made.len(), 37);
        assert!(!pass.made.contains(&3) && pass.made.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(pass.refused, [3, 7, 8]);
        assert_eq!(pass.first_refusal, Some((3, "refused 3".to_owned())));
        assert_eq!(pass.ended_at, None);

        // The file had 0..5; 5.. are new this run.
        let (mut order, _) = pass_list(entries[..5].to_vec(), entries[5..].iter().copied());
        order.forget_unsaved(&pass.refused);
        let mut want: Vec<Entry> = (0..40).filter(|n| ![7, 8].contains(n)).map(entry).collect();
        assert_eq!(order.entries, want, "entry 3 stays, 7 and 8 are left out");
        assert_eq!(order.saved, 5);
        assert!(order.note(entry(8)), "met again, 8 comes back at the end");
        assert!(!order.note(entry(3)));
        want.push(entry(8));
        assert_eq!(order.entries, want);
        assert!(order.over(parse(&encode(&entries[..5])).unwrap()));
        assert_eq!(order.entries, want, "written after what the file has");
        assert_eq!(parse(&encode(&order.entries)).unwrap(), want);
    }

    /// A run of refusals in a row (a driver limit, say) ends the pass;
    /// refusals with entries made between them do not.
    #[test]
    fn a_run_of_refusals_ends_the_pass() {
        let entries: Vec<Entry> = (0..100).map(entry).collect();
        let mut tried = 0;
        let pass = run(&entries, |n, _| {
            tried += 1;
            if n >= 30 || n % 2 == 0 { Err("no") } else { Ok(()) }
        });
        assert_eq!(pass.ended_at, Some(30 + REFUSALS_IN_A_ROW));
        assert_eq!(tried, 30 + REFUSALS_IN_A_ROW);
        assert_eq!(pass.made.len(), 15);
        assert_eq!(pass.first_refusal.as_ref().map(|r| r.0), Some(0));
        // Refused to the very end: nothing was left untried.
        let pass = run(&entries[..30 + REFUSALS_IN_A_ROW], |n, _| if n >= 30 { Err("no") } else { Ok(()) });
        assert_eq!(pass.ended_at, None);
        assert_eq!(pass.refused.len(), REFUSALS_IN_A_ROW);
    }

    /// Without the pass, a pipeline's samplers are not kept.
    #[test]
    fn nothing_is_kept_without_the_pass() {
        if KEEPING.load(Ordering::Relaxed) {
            return; // a pass in this process (none of these tests runs one)
        }
        let s = victory_shader::emit::StaticSampler::from_words([0; 4]);
        note(&[super::super::host::static_sampler(&s, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        assert!(ORDER.lock().unwrap().is_none());
        save();
    }
}
