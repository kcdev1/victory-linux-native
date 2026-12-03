//! The offline batch: every shader found goes through the translator, and
//! what it cannot handle yet is tallied (decision 0003).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use victory_shader::emit;
use victory_shader::emit::host::{self, Host};
use victory_shader::emit::validator::Validator;
use victory_shader::structure::{self, Atom, LaneExit};
use victory_shader::{
    Container, FourCC, HwStage, NativeProgram, RootType, ShaderError, ir, native_programs,
};
use victory_shader::{io, picked, resource};

use crate::shader::{MAX_FILE, Source, sources};

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    translated: usize,
    instructions: usize,
    structured: usize,
    vector: usize,
    guarded: usize,
    /// Guards that read a mask the pass cannot see into.
    opaque: usize,
    lane_branches: usize,
    uniform_branches: usize,
    tracked: usize,
    loaded: usize,
    built: usize,
    constant: usize,
    /// Descriptors and scalar accesses with a computed address term.
    dynamic: usize,
    scalar: usize,
    used: usize,
    /// Used-resource entries whose root parameter no descriptor traces
    /// to, by resource and root type.
    untraced_used: BTreeMap<String, usize>,
    /// Root parameters descriptors trace to that no used entry names.
    unlisted: usize,
    /// Vertex and pixel programs, and those whose I/O was raised.
    io_programs: usize,
    io_raised: usize,
    interpolated: usize,
    vertex_values: usize,
    /// Exports by target kind.
    exports: BTreeMap<&'static str, usize>,
    /// Exports still packed as f16 pairs after the export patch.
    compressed: usize,
    /// Vertex and pixel programs every earlier stage handled, and how far
    /// emission got with them.
    emit_programs: usize,
    emitted: usize,
    validated: usize,
    pipelines: usize,
    /// The same for compute programs.
    cs_programs: usize,
    cs_emitted: usize,
    cs_validated: usize,
    cs_pipelines: usize,
    /// Compute programs emitted for 64-lane waves on a host of 32-lane
    /// ones, which refuses them.
    cs_wave64: usize,
    /// The same for mesh programs.
    ms_programs: usize,
    ms_emitted: usize,
    ms_validated: usize,
    ms_pipelines: usize,
    /// Reason → programs stopped by it, and the first one.
    failed: BTreeMap<String, (usize, String)>,
    /// With `--list`: one line per program and outcome.
    list: bool,
    lines: Vec<String>,
}

impl Tally {
    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn merge(&mut self, other: Tally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.programs += other.programs;
        self.translated += other.translated;
        self.instructions += other.instructions;
        self.structured += other.structured;
        self.vector += other.vector;
        self.guarded += other.guarded;
        self.opaque += other.opaque;
        self.lane_branches += other.lane_branches;
        self.uniform_branches += other.uniform_branches;
        self.tracked += other.tracked;
        self.loaded += other.loaded;
        self.built += other.built;
        self.constant += other.constant;
        self.dynamic += other.dynamic;
        self.scalar += other.scalar;
        self.used += other.used;
        for (k, n) in other.untraced_used {
            *self.untraced_used.entry(k).or_default() += n;
        }
        self.unlisted += other.unlisted;
        self.io_programs += other.io_programs;
        self.io_raised += other.io_raised;
        self.interpolated += other.interpolated;
        self.vertex_values += other.vertex_values;
        self.compressed += other.compressed;
        self.emit_programs += other.emit_programs;
        self.emitted += other.emitted;
        self.validated += other.validated;
        self.pipelines += other.pipelines;
        self.cs_programs += other.cs_programs;
        self.cs_emitted += other.cs_emitted;
        self.cs_validated += other.cs_validated;
        self.cs_pipelines += other.cs_pipelines;
        self.cs_wave64 += other.cs_wave64;
        self.ms_programs += other.ms_programs;
        self.ms_emitted += other.ms_emitted;
        self.ms_validated += other.ms_validated;
        self.ms_pipelines += other.ms_pipelines;
        for (k, n) in other.exports {
            *self.exports.entry(k).or_default() += n;
        }
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
    }
}

/// Emitted shaders by label, shared between threads.
type Kept = std::sync::Arc<Mutex<Vec<(String, emit::HostShader)>>>;

/// The optional checks after emission, one set per thread.
struct Checks {
    /// Shaders named in `VICTORY_PAIRS` (`vs+ps,...`, label substrings),
    /// kept to build those pipelines after the walk.
    keep: Option<Kept>,
    validator: Option<Validator>,
    host: Option<(Host, emit::HostShader)>,
}

pub fn run(
    paths: Vec<PathBuf>,
    validate: bool,
    pipelines: bool,
    list: bool,
    jobs: Option<usize>,
) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    // `VICTORY_HOST_MAX_WAVE=32`: translate as for a host whose waves have
    // at most 32 lanes (as the runtime does on such a card).
    if let Some(n) = std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_host_max_wave(n);
    }
    // `VICTORY_TEXTURE_FEEDBACK=1|2`: the marks of textures picked from the
    // view heap, as the runtime makes them (`fill_cache` sets it through
    // `Filler::open`). Without it a check of the marks offline saw none.
    victory_shader::emit::set_texture_feedback(victory_gpu::shader_cache::texture_feedback_switch());
    let dll = validate.then(Validator::default_path).flatten();
    if validate {
        Validator::load(dll.as_deref()).map_err(anyhow::Error::msg)?;
        println!(
            "validator    {}",
            dll.as_ref()
                .map_or("dxil.dll".into(), |p| p.display().to_string())
        );
    }
    if pipelines {
        Host::new(false).map_err(anyhow::Error::msg)?;
    }
    let pairs: Vec<(String, String)> = std::env::var("VICTORY_PAIRS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|p| p.split_once('+'))
        .map(|(v, p)| (v.trim().to_owned(), p.trim().to_owned()))
        .collect();
    let kept = std::sync::Arc::new(Mutex::new(Vec::new()));
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let seen = Mutex::new(HashSet::new());
    let total = Mutex::new(Tally::default());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        let mut t = Tally {
                            list,
                            ..Tally::default()
                        };
                        let mut checks = Checks {
                            keep: (!pairs.is_empty()).then(|| kept.clone()),
                            validator: validate
                                .then(|| Validator::load(dll.as_deref()).ok())
                                .flatten(),
                            host: pipelines
                                .then(|| Host::new(false).ok().map(|h| (h, host::stub_ps())))
                                .flatten(),
                        };
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            translate(job, entry.path(), &seen, &mut t, &mut checks);
                        }
                        lock(&total).merge(t);
                    });
                }
            });
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    println!(
        "programs     {} translated of {} ({} IR instructions)",
        t.translated, t.programs, t.instructions
    );
    println!(
        "structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; \
         branches {} per lane, {} uniform)",
        t.structured,
        t.translated,
        t.vector,
        t.guarded,
        t.opaque,
        t.lane_branches,
        t.uniform_branches
    );
    println!(
        "resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; \
         {} scalar accesses; {} with a computed term)",
        t.tracked, t.translated, t.loaded, t.built, t.constant, t.scalar, t.dynamic
    );
    println!(
        "  used-resource entries {}: {} not traced {:?}; {} traced parameters not listed",
        t.used,
        t.untraced_used.values().sum::<usize>(),
        t.untraced_used,
        t.unlisted
    );
    println!(
        "I/O          {} of {} vertex and pixel programs raised ({} interpolations, \
         {} vertex values; exports {:?}, {} still f16 pairs)",
        t.io_raised, t.io_programs, t.interpolated, t.vertex_values, t.exports, t.compressed
    );
    println!(
        "DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines",
        t.emitted, t.emit_programs, t.validated, t.pipelines
    );
    println!(
        "             {} emitted of {} compute programs; {} validated, {} pipelines",
        t.cs_emitted, t.cs_programs, t.cs_validated, t.cs_pipelines
    );
    if emit::host_max_wave() == 32 {
        println!(
            "             {} of those compute programs need 64-lane waves, which this host refuses",
            t.cs_wave64
        );
    }
    println!(
        "             {} emitted of {} mesh programs; {} validated, {} pipelines",
        t.ms_emitted, t.ms_programs, t.ms_validated, t.ms_pipelines
    );
    if !pairs.is_empty() {
        let host = Host::new(false).map_err(anyhow::Error::msg)?;
        let kept = lock(&kept);
        let find = |name: &str| kept.iter().find(|(l, _)| l.contains(name));
        for (v, p) in &pairs {
            let made = match (find(v), find(p)) {
                (Some((_, vs)), Some((_, ps))) => if vs.stage == HwStage::Ms {
                    host.mesh_pipeline(vs, ps)
                } else {
                    host.pipeline(vs, ps)
                }
                .map(|_| "pipeline created".to_owned())
                .unwrap_or_else(|e| e),
                _ => "not emitted".to_owned(),
            };
            println!("pair {v} + {p}: {made}");
        }
    }
    picked_write()?;
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:>7}  {reason}  (e.g. {example})");
    }
    Ok(())
}

fn translate(
    source: &Source,
    path: &Path,
    seen: &Mutex<HashSet<blake3::Hash>>,
    t: &mut Tally,
    checks: &mut Checks,
) {
    let example = || format!("{}{}", path.display(), source.label());
    let Some(bytes) = source.bytes() else {
        return t.fail("corrupt record".into(), example);
    };
    // The hash a run's log names the shader by (`hash=` in "first bind",
    // "shader does not translate", "host pipeline refused").
    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
    // Diagnostics: `VICTORY_TRANSLATE_ONLY=<hash prefix>,...` translates
    // those containers alone.
    static ONLY: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("VICTORY_TRANSLATE_ONLY")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    if !only.is_empty() && !only.iter().any(|o| hash.starts_with(o.as_str())) {
        return;
    }
    let example = || format!("{}{} #{hash}", path.display(), source.label());
    t.containers += 1;
    let Ok(container) = Container::parse(&bytes) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    let Some(dxil) = container.part(FourCC::DXIL).map(|p| p.data) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    // `~`: the hash of the code alone; containers that differ only around
    // it are translated once, the others listed as duplicates of it.
    let code = blake3::hash(dxil);
    let code8 = code.to_hex()[..8].to_owned();
    let example = || format!("{} ~{code8}", example());
    // `VICTORY_DUMP_MATCH=<dir>;<text>|<text>...`: the containers whose
    // line holds one of the texts (a name, `#hash`), as the title has them.
    if let Ok(spec) = std::env::var("VICTORY_DUMP_MATCH")
        && let Some((dir, texts)) = spec.split_once(';')
    {
        let line = example();
        if texts.split('|').any(|text| !text.is_empty() && line.contains(text)) {
            let name: String = source
                .label()
                .chars()
                .skip_while(|c| *c != ' ')
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                .take(70)
                .collect();
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(std::path::Path::new(dir).join(format!("{name}.{hash}.cdxil")), &bytes[..]);
        }
    }
    if let Some(list) = picked_list() {
        let name = source.label().split_once(' ').map_or_else(|| "?".to_owned(), |(_, n)| n.to_owned());
        lock(list).containers.push((code, hash.clone(), name));
    }
    if !lock(seen).insert(code) {
        t.duplicates += 1;
        if t.list {
            t.lines.push(format!("{}  duplicate", example()));
        }
        return;
    }
    let mut programs = match native_programs(dxil) {
        Ok(p) => p,
        Err(e) => return t.fail(e.to_string(), example),
    };
    // `VICTORY_SHADER_PATCH` (`native::diagnostic_patches`): words of the code
    // changed as in a run, to try a patch offline (with `VICTORY_TRANSLATE_ONLY`).
    let patches = victory_shader::native::diagnostic_patches_for(&hash);
    if !patches.is_empty()
        && let Some(p) = victory_shader::native::translated_program(&mut programs)
        && let Err(e) = p.patch_words(&patches)
    {
        return t.fail(e.to_string(), example);
    }
    // `VICTORY_FAIL_DUMP=<dir>`: the first 3 containers of each failure reason, as the title
    // has them (`.cdxil`), to work on a translator gap offline
    let dump = std::env::var_os("VICTORY_FAIL_DUMP");
    let before: Option<BTreeMap<String, usize>> = dump.as_ref().map(|_| t.failed.iter().map(|(k, v)| (k.clone(), v.0)).collect());
    // (by its hash for `VICTORY_WAVE32_ALLOW`, as at runtime)
    emit::with_program_hash(&hash, || translate_programs(&container, programs, &code, &example, t, checks));
    if let (Some(dir), Some(before)) = (dump, before) {
        for (reason, (n, _)) in &t.failed {
            let was = before.get(reason).copied().unwrap_or(0);
            if *n > was && was < 3 {
                let stem: String = reason.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).take(60).collect();
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stem}_{was}.cdxil")), &bytes[..]);
            }
        }
    }
}

fn translate_programs(
    container: &Container,
    programs: Vec<NativeProgram>,
    code: &blake3::Hash,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &mut Checks,
) {
    for p in programs {
        t.programs += 1;
        match victory_shader::spill::build(&p) {
            Ok(program) => {
                t.translated += 1;
                t.instructions += program.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
                // Per-lane descriptors are traced on the per-lane form; its
                // failure is listed after the resources' and I/O's.
                let structured = structure::structure(&program);
                let lanes = structured.as_ref().ok();
                let res = match resource::track(&program, &p.layout, p.stage, lanes) {
                    Ok(r) => {
                        tally_resources(&p, &r, t);
                        Some(r)
                    }
                    Err(ShaderError::Unsupported { offset, what }) => {
                        t.fail(format!("resources: {what}"), || {
                            format!("{} {:?} at {offset:#x}", example(), p.stage)
                        });
                        None
                    }
                    Err(e) => {
                        t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage));
                        None
                    }
                };
                // Where its stores' descriptors come from (`picked`): looked
                // for only when an output that says it is asked for.
                let stores = res.as_ref().filter(|_| picked_asked()).map(|r| picked::stores(&program, &p.layout, &p.used, r));
                picked_note(code, &p, &program, stores);
                let graphics = matches!(p.stage, HwStage::Vs | HwStage::Ps);
                let compute = p.stage == HwStage::Cs;
                let mut raised = None;
                if graphics || compute || p.stage == HwStage::Ms {
                    t.io_programs += usize::from(graphics);
                    match io::raise(&program, &p) {
                        Ok(r) => {
                            if graphics {
                                tally_io(&r, t);
                            }
                            raised = Some(r);
                        }
                        Err(ShaderError::Unsupported { offset, what }) => t
                            .fail(format!("I/O: {what}"), || {
                                format!("{} {:?} at {offset:#x}", example(), p.stage)
                            }),
                        Err(e) => t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage)),
                    }
                }
                let structured = match structured {
                    Ok(s) => {
                        tally_structured(&program, &s, t);
                        Some(s)
                    }
                    Err(e) => {
                        let reason = match e {
                            ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                            ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                            e => e.to_string(),
                        };
                        t.fail(reason, || format!("{} {:?}", example(), p.stage));
                        None
                    }
                };
                if let (Some(r), Some(i), Some(s)) = (res, raised, structured) {
                    let label = || format!("{} {:?}", example(), p.stage);
                    *counter(t, p.stage, 0) += 1;
                    match emit::emit(container, &p, &program, &s, &i, &r) {
                        Ok(shader) => {
                            census_line(&label(), &p, &program, &shader, stores.unwrap_or_default());
                            *counter(t, p.stage, 1) += 1;
                            if p.stage == HwStage::Cs
                                && emit::host_max_wave() == 32
                                && emit::required_wave(&shader.dxil) == Some(64)
                            {
                                t.cs_wave64 += 1;
                                if t.list {
                                    t.lines.push(format!("{}  emitted for 64-lane waves, which this host refuses", label()));
                                }
                            }
                            check(shader, t, checks, label);
                        }
                        Err(ShaderError::Unsupported { offset, what }) => t
                            .fail(format!("emit: {what}"), || {
                                format!("{} at {offset:#x}", label())
                            }),
                        Err(e) => t.fail(format!("emit: {e}"), label),
                    }
                }
            }
            Err(e) => {
                let reason = match e {
                    ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                    e => e.to_string(),
                };
                t.fail(reason, || format!("{} {:?}", example(), p.stage));
            }
        }
    }
}

/// `VICTORY_SHADER_CENSUS=<file>`: one line per emitted program, appended:
/// its label, the console program's instructions by encoding class (a
/// static count of the whole program, not of one thread's path), the
/// host module's instructions by kind (`emit::census::KINDS`), and its
/// stores and atomics through descriptors by where the descriptor comes
/// from (`picked_stores`: through views it picks from the view heap by an
/// index it computes; `st_<class>`: by each class of `picked::Via`).
fn census_line(label: &str, native: &NativeProgram, p: &ir::Program, shader: &emit::HostShader, stores: picked::Stores) {
    use std::io::Write;
    use victory_shader::gfx10::Fields;
    static OUT: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(out) = OUT.get_or_init(|| {
        let path = std::env::var_os("VICTORY_SHADER_CENSUS")?;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
        Some(Mutex::new(file))
    }) else {
        return;
    };
    let Some(census) = emit::census::take(&shader.dxil) else {
        return;
    };
    // total, vector, scalar, descriptor loads, buffer and memory, image, LDS, control, other
    let mut console = [0u32; 9];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        console[0] += 1;
        let k = match &inst.fields {
            Fields::Valu(_) => 1,
            Fields::Sop { .. } => 2,
            Fields::Smem { .. } => 3,
            Fields::Buffer { .. } | Fields::Flat { .. } => 4,
            Fields::Image { .. } => 5,
            Fields::Ds { .. } => 6,
            Fields::Sopp { .. } => 7,
            _ => 8,
        };
        console[k] += 1;
    }
    let mut line = format!("{label}\twave64={}", u8::from(native.wave64));
    for (name, n) in ["c_total", "c_valu", "c_sop", "c_smem", "c_buffer", "c_image", "c_ds", "c_sopp", "c_other"].iter().zip(console) {
        line.push_str(&format!("\t{name}={n}"));
    }
    for (name, n) in emit::census::KINDS.iter().zip(census.counts) {
        line.push_str(&format!("\t{name}={n}"));
    }
    line.push_str(&format!("\tpicked_stores={}", stores.picked_stores()));
    for via in picked::Via::ALL {
        line.push_str(&format!("\tst_{}={}", via.name(), stores.through(via)));
    }
    line.push('\n');
    let _ = lock(out).write_all(line.as_bytes());
}

/// `VICTORY_PICKED_STORES=<file>`: what [`picked_write`] lists.
#[derive(Default)]
struct PickedList {
    /// Every container walked, duplicates of a code too: the hash of its
    /// code, the hash a run's log names it by, its name.
    containers: Vec<(blake3::Hash, String, String)>,
    /// The programs that store or run atomics through descriptors, by the
    /// hash of their container's code: the stage, the stores sorted (none:
    /// the tracking did not follow a descriptor), and whether
    /// [`picked::of`], which tracks the program by itself as a runtime
    /// would ask, says the same.
    programs: Vec<(blake3::Hash, String, Option<picked::Stores>, bool)>,
}

fn picked_list() -> Option<&'static Mutex<PickedList>> {
    static LIST: std::sync::OnceLock<Option<Mutex<PickedList>>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| std::env::var_os("VICTORY_PICKED_STORES").map(|_| Mutex::default())).as_ref()
}

/// Whether an output that lists a program's stores by where their
/// descriptors come from is asked for: `VICTORY_PICKED_STORES` (the list)
/// or `VICTORY_SHADER_CENSUS` (its columns). Without either nothing reads
/// them, and a walk does not look for them.
fn picked_asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| picked_list().is_some() || std::env::var_os("VICTORY_SHADER_CENSUS").is_some())
}

/// Notes a program that stores through descriptors for [`picked_write`].
fn picked_note(code: &blake3::Hash, native: &NativeProgram, p: &ir::Program, stores: Option<picked::Stores>) {
    let Some(list) = picked_list() else {
        return;
    };
    if !picked::any(p) {
        return;
    }
    let agrees = picked::of(native) == stores;
    lock(list).programs.push((*code, format!("{:?}", native.stage), stores, agrees));
}

/// `VICTORY_PICKED_STORES=<file>`: the programs whose stores and atomics
/// go through views no used-resource entry names, written (not appended)
/// when the walk is over. First those that store through a view they pick
/// from the view heap by an index they compute out of memory or per lane,
/// then those whose every such index is made of root constants alone, then
/// those with other such stores, then those whose descriptors the tracking
/// did not follow; in
/// each part one line per container and program, sorted by name: the hash
/// a run's log names the container by, the stage, the name, the hash of
/// the code (`~`: containers with the same code are all listed), and the
/// stores by class as `class=buffer stores+texture stores`
/// (`picked::Via`).
fn picked_write() -> Result<()> {
    let (Some(path), Some(list)) = (std::env::var_os("VICTORY_PICKED_STORES"), picked_list()) else {
        return Ok(());
    };
    let list = lock(list);
    // (name, hash, stage, code, classes)
    let mut parts: [Vec<[String; 5]>; 4] = Default::default();
    let mut programs = [0usize; 4];
    let (mut bound, mut differs) = (0usize, 0usize);
    for (code, stage, stores, agrees) in &list.programs {
        differs += usize::from(!agrees);
        let part = match stores {
            Some(s) if s.through(picked::Via::HeapPicked) != 0 => 0,
            Some(s) if s.picked() => 1,
            Some(s) if s.undeclared() => 2,
            Some(_) => {
                bound += 1;
                continue;
            }
            None => 3,
        };
        programs[part] += 1;
        let columns = stores.map_or_else(|| "untraced".to_owned(), |s| s.columns().join(" "));
        let code8 = code.to_hex()[..8].to_owned();
        for (_, hash, name) in list.containers.iter().filter(|c| c.0 == *code) {
            parts[part].push([name.clone(), hash.clone(), stage.clone(), code8.clone(), columns.clone()]);
        }
    }
    let titles = [
        "store through a view they pick from the view heap by an index out of memory or a lane's own (heap_picked)",
        "store through a view they pick from the view heap by an index made of root constants alone (heap_root), none by another",
        "store through other views no used-resource entry names, none picked from the view heap by an index they compute",
        "store through a descriptor the tracking did not follow",
    ];
    let mut out = format!(
        "# Stores and atomics through descriptors, by where the descriptor comes from (victory-shader's picked.rs).\n\
         # {} programs store through descriptors ({} containers walked); {} of them only through views an entry names.\n\
         # Columns: hash (as a run's log names the container), stage, name, ~hash of the code, class=buffer+texture stores.\n\
         # picked::of (the program tracked by itself) differs from the census's tracking for {} programs.\n",
        list.programs.len(),
        list.containers.len(),
        bound,
        differs,
    );
    for ((title, lines), n) in titles.iter().zip(&mut parts).zip(programs) {
        lines.sort();
        out.push_str(&format!("\n# {n} programs ({} containers) {title}:\n", lines.len()));
        for [name, hash, stage, code8, columns] in lines.iter() {
            out.push_str(&format!("{hash}\t{stage}\t{name}\t~{code8}\t{columns}\n"));
        }
    }
    println!(
        "picked stores {} programs store through views picked from the view heap by an index they compute ({} out of \
         memory or per lane, {} of root constants alone); {} through other views no entry names; {} untraced; {} only \
         through named views ({})",
        programs[0] + programs[1],
        programs[0],
        programs[1],
        programs[2],
        programs[3],
        bound,
        std::path::Path::new(&path).display()
    );
    std::fs::write(&path, out)?;
    Ok(())
}

/// Validates an emitted shader if asked to.
fn check(
    mut shader: emit::HostShader,
    t: &mut Tally,
    checks: &mut Checks,
    label: impl Fn() -> String,
) {
    if let Some(keep) = &checks.keep {
        lock(keep).push((label(), shader.clone()));
    }
    // `VICTORY_EMIT_DUMP` with `--list`: every emitted shader as a file.
    if t.list
        && let Ok(dir) = std::env::var("VICTORY_EMIT_DUMP")
    {
        let name: String = label()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let _ = std::fs::write(
            format!("{dir}/{}.dxil", &name[name.len().saturating_sub(100)..]),
            &shader.dxil,
        );
    }
    if let Some((h, stub_ps)) = &checks.host {
        let made = match shader.stage {
            HwStage::Vs => h.pipeline(&shader, stub_ps).map(drop),
            HwStage::Cs => h.compute_pipeline(&shader).map(drop),
            HwStage::Ms => h.mesh_pipeline(&shader, stub_ps).map(drop),
            _ => host::stub_vs(&shader).and_then(|vs| h.pipeline(&vs, &shader).map(drop)),
        };
        match made {
            Ok(()) => {
                *counter(t, shader.stage, 3) += 1;
                if t.list {
                    t.lines.push(format!("{}  pipeline created", label()));
                }
            }
            Err(e) => t.fail(format!("pipeline: {e}"), &label),
        }
    }
    let Some(v) = checks.validator.as_mut() else {
        return;
    };
    match v.validate(&mut shader.dxil) {
        Ok(()) => {
            *counter(t, shader.stage, 2) += 1;
            if t.list {
                t.lines.push(format!("{}  validated", label()));
            }
        }
        Err(text) => {
            let first = text
                .lines()
                .find(|l| l.contains("error"))
                .unwrap_or(text.lines().next().unwrap_or(""))
                .to_owned();
            if let Ok(dir) = std::env::var("VICTORY_EMIT_DUMP") {
                let n = t
                    .failed
                    .get(&format!("validator: {first}"))
                    .map_or(0, |f| f.0);
                if n < 3 {
                    let name = format!(
                        "{dir}/{}_{n}",
                        first
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .take(40)
                            .collect::<String>()
                    );
                    let _ = std::fs::write(format!("{name}.dxil"), &shader.dxil);
                    let _ = std::fs::write(format!("{name}.txt"), format!("{}\n{text}", label()));
                }
            }
            t.fail(format!("validator: {first}"), label);
        }
    }
}

/// Emission counts of `stage`'s kind: 0 programs, 1 emitted, 2 validated,
/// 3 pipelines.
fn counter(t: &mut Tally, stage: HwStage, k: usize) -> &mut usize {
    let [a, b, c, d] = match stage {
        HwStage::Cs => [
            &mut t.cs_programs,
            &mut t.cs_emitted,
            &mut t.cs_validated,
            &mut t.cs_pipelines,
        ],
        HwStage::Ms => [
            &mut t.ms_programs,
            &mut t.ms_emitted,
            &mut t.ms_validated,
            &mut t.ms_pipelines,
        ],
        _ => [
            &mut t.emit_programs,
            &mut t.emitted,
            &mut t.validated,
            &mut t.pipelines,
        ],
    };
    [a, b, c, d].into_iter().nth(k).expect("0 to 3")
}

fn tally_io(r: &io::Io, t: &mut Tally) {
    t.io_raised += 1;
    for (_, i) in &r.interps {
        match i {
            io::Interp::Interpolated { .. } => t.interpolated += 1,
            io::Interp::Vertex { .. } => t.vertex_values += 1,
            io::Interp::Weighted { .. } => t.interpolated += 1,
        }
    }
    for e in &r.exports {
        let kind = match e.target {
            io::Target::Color(_) => "color",
            io::Target::Depth => "depth",
            io::Target::Null => "null",
            io::Target::Position(_) => "position",
            io::Target::Param { .. } => "param",
            io::Target::Unread => "unread param",
            io::Target::Primitive => "primitive",
            io::Target::PrimitiveParam { .. } => "primitive param",
        };
        *t.exports.entry(kind).or_default() += 1;
        t.compressed += usize::from(e.compressed);
    }
}

fn tally_resources(p: &NativeProgram, r: &resource::Resources, t: &mut Tally) {
    t.tracked += 1;
    t.scalar += r.scalar.len();
    t.dynamic += r.scalar.iter().filter(|s| s.1.dynamic.is_some()).count();
    let address = |load| r.scalar.iter().find(|s| s.0 == load).map(|s| s.1);
    let mut traced = HashSet::new();
    for leaf in r.descriptors.iter().flat_map(|d| d.source.leaves()) {
        let a = match *leaf {
            resource::Source::Loaded { load, .. } | resource::Source::Fetched { load, .. } => {
                t.loaded += 1;
                address(load)
            }
            resource::Source::Built { address, .. } => {
                t.built += 1;
                t.dynamic += usize::from(address.dynamic.is_some());
                Some(address)
            }
            resource::Source::Constant(_) => {
                t.constant += 1;
                None
            }
            resource::Source::Phi { .. }
            | resource::Source::Select { .. }
            | resource::Source::Lanes { .. }
            | resource::Source::LanePhi { .. } => {
                unreachable!("leaves are no phis, selects or per-lane choices")
            }
        };
        // Heaps hold dynamic resources, which no used entry lists; code
        // tables are no root parameter.
        if let Some(a) = a
            && a.param != resource::CODE
            && !matches!(
                p.layout[a.param].root,
                RootType::ResourceHeap | RootType::SamplerHeap
            )
        {
            traced.insert(p.layout[a.param].user_data);
        }
    }
    // Root constants are listed as a CBV, read straight from the SGPRs.
    traced.extend(
        r.params
            .iter()
            .map(|&(_, param, _)| &p.layout[param])
            .filter(|l| l.root == RootType::Constants)
            .map(|l| l.user_data),
    );
    let listed: HashSet<u8> = p.used.iter().map(|u| u.user_data).collect();
    t.used += p.used.len();
    // Immediate samplers are literals in the code: the distinct sampler
    // values (decoded) are matched against the listed entries, which do not
    // say which value is whose.
    let mut values: Vec<emit::StaticSampler> = Vec::new();
    for d in r
        .descriptors
        .iter()
        .filter(|d| d.role == resource::Role::Sampler)
    {
        for leaf in d.source.leaves() {
            if let resource::Source::Constant(words) = leaf
                && let Ok(w) = <[u32; 4]>::try_from(&words[..words.len().min(4)])
            {
                let s = emit::StaticSampler::from_words(w);
                if !values.contains(&s) {
                    values.push(s);
                }
            }
        }
    }
    // Engines often declare equal samplers at several registers, so equal
    // values may stand for several entries, but never more values than
    // entries.
    let immediate = p
        .used
        .iter()
        .filter(|u| u.root == RootType::ImmediateSampler)
        .count();
    let samplers_match = !values.is_empty() && values.len() <= immediate;
    let matched = |u: &&victory_shader::UsedResource| {
        if u.root == RootType::ImmediateSampler {
            samplers_match
        } else {
            traced.contains(&u.user_data)
        }
    };
    for u in p.used.iter().filter(|u| !matched(u)) {
        *t.untraced_used
            .entry(format!("{:?} via {:?}", u.kind, u.root))
            .or_default() += 1;
    }
    t.unlisted += traced.difference(&listed).count();
}

fn tally_structured(program: &ir::Program, s: &structure::Structured, t: &mut Tally) {
    t.structured += 1;
    for (block, guards) in program.blocks.iter().zip(&s.guards) {
        t.vector += block
            .insts
            .iter()
            .filter(|i| i.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for &g in guards.iter().flatten() {
            t.guarded += 1;
            let support = s.bools.support(g);
            t.opaque += usize::from(support.iter().any(|a| matches!(a, Atom::Opaque(_))));
        }
    }
    for exit in &s.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if s.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                t.uniform_branches += 1;
            } else {
                t.lane_branches += 1;
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `victory translate --fill-cache <dir>`: every container found goes
/// through the runtime's shader cache (`victory_gpu::shader_cache`), so a
/// run with that cache folder finds its translations made. The device
/// limits the runtime keys on come from `device`, else from the key file
/// the runtime wrote in `dir`; the switches that enter the key are this
/// process's environment, checked against that file unless
/// `current_switches`. No device is opened. In `output` key mode an entry
/// another build made that translates to other bytes here breaks the
/// version rule: it is kept and the fill fails, unless `accept_changed`,
/// which replaces it.
pub fn fill_cache(
    paths: Vec<PathBuf>,
    dir: &Path,
    device: (Option<u32>, Option<u32>),
    current_switches: bool,
    accept_changed: bool,
    jobs: Option<usize>,
) -> Result<()> {
    use victory_gpu::shader_cache::{self as sc, DeviceKey, KeyFile, Outcome};
    let paths = crate::default_paths(paths)?;
    let recorded = KeyFile::read(dir)?;
    let (device, from) = match (device, &recorded) {
        ((Some(host_max_wave), Some(view_heap_limit)), _) => (
            DeviceKey {
                host_max_wave,
                view_heap_limit,
            },
            "--host-max-wave and --view-heap-limit".to_owned(),
        ),
        ((None, None), Some(file)) => (file.device, dir.join(sc::KEY_FILE).display().to_string()),
        ((None, None), None) => anyhow::bail!(
            "no {} in {}: run the title (or a replay) once with this cache folder so the \
             runtime writes it, or give both --host-max-wave and --view-heap-limit \
             (the RTX 3080 under vkd3d-proton: 32 and 999999)",
            sc::KEY_FILE,
            dir.display()
        ),
        _ => anyhow::bail!("--host-max-wave and --view-heap-limit go together"),
    };
    let here = KeyFile::current(device);
    println!("cache        {}", dir.display());
    println!("key mode     {} (VICTORY_SHADER_CACHE_KEY)", sc::key_mode().name());
    println!("translator   build {} version {}", here.build, here.version);
    println!(
        "device       host_max_wave {} view_heap_limit {} (from {from})",
        device.host_max_wave, device.view_heap_limit
    );
    let [loops, sync, bvh, opt] = sc::parsed_switches();
    println!("switches     loop limit {loops}, group sync {sync}, BVH miss {bvh}, clean-up passes {opt:#x}");
    for (name, value) in sc::key_switches() {
        println!("  {name}={}", value.as_deref().unwrap_or("(unset)"));
    }
    if let Some(file) = &recorded {
        if file.device != device {
            println!(
                "note: the runtime's key file names host_max_wave {} view_heap_limit {}; \
                 these entries are for another device",
                file.device.host_max_wave, file.device.view_heap_limit
            );
        }
        if file.build != here.build {
            println!("note: the runtime that wrote the key file was another translator build ({})", file.build);
        }
        let mut differences = file.differences(&here);
        if file.mode != here.mode {
            differences.push((
                "VICTORY_SHADER_CACHE_KEY".to_owned(),
                Some(file.mode.clone()),
                Some(here.mode.clone()),
            ));
        }
        if !differences.is_empty() {
            for (name, theirs, mine) in &differences {
                println!(
                    "  differs: {name}: the runtime's {}, here {}",
                    theirs.as_deref().unwrap_or("(unset)"),
                    mine.as_deref().unwrap_or("(unset)")
                );
            }
            anyhow::ensure!(
                current_switches,
                "the switches that enter the key differ from the runtime's (listed above): \
                 set them as the run will have them, or pass --current-switches to fill \
                 for this environment"
            );
            println!("--current-switches: filling for this environment");
        }
    }
    let filler = sc::Filler::open(dir, device, accept_changed)?;
    // The run's log names its key too ("shader cache key"): another key
    // there is a fill for other switches or another device.
    println!("key          {}", filler.key_hex());
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    println!("threads      {threads}");
    let started = std::time::Instant::now();
    #[derive(Default)]
    struct Count {
        containers: usize,
        duplicates: usize,
        hits: usize,
        failure_hits: usize,
        stored: usize,
        failed: usize,
        checked: usize,
        retried: usize,
        replaced: usize,
        changed: usize,
        unwritten: usize,
        bytes: u64,
        reasons: BTreeMap<String, usize>,
        first_unwritten: Option<String>,
    }
    let total = Mutex::new(Count::default());
    let seen = Mutex::new(HashSet::new());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        let mut c = Count::default();
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else { continue };
                            // As the title hands it over: the container's own
                            // size (a container stored as is runs on in the file).
                            let size = bytes.get(0x18..0x1c).map_or(0, |b| {
                                u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize
                            });
                            let Some(container) = bytes.get(..size) else { continue };
                            if Container::parse(container).is_err() {
                                continue;
                            }
                            c.containers += 1;
                            if !lock(&seen).insert(blake3::hash(container)) {
                                c.duplicates += 1;
                                continue;
                            }
                            let filled = filler.fill(container);
                            let failed = filled.error.is_some();
                            match (filled.outcome, failed) {
                                (Outcome::Hit | Outcome::OtherBuild, false) => c.hits += 1,
                                (Outcome::Hit | Outcome::OtherBuild, true) => c.failure_hits += 1,
                                (Outcome::Stored, false) => c.stored += 1,
                                (Outcome::Stored, true) => c.failed += 1,
                                (Outcome::Checked, _) => c.checked += 1,
                                (Outcome::Retried, _) => c.retried += 1,
                                (Outcome::Replaced, _) => c.replaced += 1,
                                (Outcome::Changed, _) => {
                                    c.changed += 1;
                                    // (by the hash a run's log names it by)
                                    let hash = blake3::hash(container).to_hex();
                                    println!("changed      {}", &hash[..16]);
                                }
                            }
                            if let Some(e) = filled.error {
                                // By reason: "GFX10 code at 0x2dbc: ..." without the offset.
                                let reason = match e.split_once(": ") {
                                    Some((at, why)) if at.contains(" at 0x") => why.to_owned(),
                                    _ => e,
                                };
                                *c.reasons.entry(reason).or_default() += 1;
                            }
                            match filled.stored {
                                Ok(n) => c.bytes += n,
                                Err(e) => {
                                    c.unwritten += 1;
                                    c.first_unwritten.get_or_insert(e);
                                }
                            }
                        }
                        let mut t = lock(&total);
                        t.containers += c.containers;
                        t.duplicates += c.duplicates;
                        t.hits += c.hits;
                        t.failure_hits += c.failure_hits;
                        t.stored += c.stored;
                        t.failed += c.failed;
                        t.checked += c.checked;
                        t.retried += c.retried;
                        t.replaced += c.replaced;
                        t.changed += c.changed;
                        t.unwritten += c.unwritten;
                        t.bytes += c.bytes;
                        for (k, n) in c.reasons {
                            *t.reasons.entry(k).or_default() += n;
                        }
                        if t.first_unwritten.is_none() {
                            t.first_unwritten = c.first_unwritten;
                        }
                    });
                }
            });
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    let (files, size) = dir_size(dir);
    println!(
        "containers   {} ({} duplicates) in {:.1} s",
        t.containers,
        t.duplicates,
        started.elapsed().as_secs_f64()
    );
    println!(
        "entries      {} already there ({} of them failures), {} translated and stored, \
         {} failures stored, {} checked (same output, this build added), {} failures tried \
         again that now translate or fail otherwise",
        t.hits + t.failure_hits,
        t.failure_hits,
        t.stored,
        t.failed,
        t.checked,
        t.retried
    );
    if t.replaced + t.changed > 0 {
        println!(
            "changed      {} translations of TRANSLATOR_VERSION {} are other bytes in this build: \
             {} replaced (--accept-changed-output), {} kept",
            t.replaced + t.changed,
            victory_shader::TRANSLATOR_VERSION,
            t.replaced,
            t.changed
        );
    }
    println!(
        "written      {:.1} MB; the folder holds {files} files, {:.1} MB",
        t.bytes as f64 / 1e6,
        size as f64 / 1e6
    );
    if victory_shader::emit::texture_feedback() != 0 {
        let f = victory_shader::emit::texture_feedback_counts();
        println!(
            "feedback     mode {}: {} texture reads marked; left out: {} chosen by control flow or per lane, {} \
             fetched per lane, {} failed (of the translations made here, not those already there)",
            victory_shader::emit::texture_feedback(),
            f.marked,
            f.chosen,
            f.fetched,
            f.failed
        );
    }
    let mut reasons: Vec<_> = t.reasons.into_iter().collect();
    reasons.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    println!(
        "failures     {} containers do not translate",
        reasons.iter().map(|(_, n)| n).sum::<usize>()
    );
    for (reason, n) in reasons.iter().take(20) {
        println!("  {n:>7}  {reason}");
    }
    if let Some(e) = t.first_unwritten {
        anyhow::bail!("{} entries could not be written (first: {e})", t.unwritten);
    }
    anyhow::ensure!(
        t.changed == 0,
        "{} entries of TRANSLATOR_VERSION {} translate to other bytes in this build than in the \
         builds that stored them (kept: this build's runs use theirs unchecked): raise \
         TRANSLATOR_VERSION (crates/victory-shader/src/lib.rs) with translator changes that alter \
         output, or pass --accept-changed-output to replace them with this build's",
        t.changed,
        victory_shader::TRANSLATOR_VERSION
    );
    if t.replaced > 0 {
        println!(
            "note: {} entries replaced; other builds of TRANSLATOR_VERSION {} now use this \
             build's output unchecked",
            t.replaced,
            victory_shader::TRANSLATOR_VERSION
        );
    }
    Ok(())
}

/// Files under `dir` and their bytes.
fn dir_size(dir: &Path) -> (usize, u64) {
    walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .fold((0, 0), |(n, b), e| (n + 1, b + e.metadata().map_or(0, |m| m.len())))
}
