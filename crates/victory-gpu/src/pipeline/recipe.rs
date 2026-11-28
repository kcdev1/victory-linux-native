//! Recipes: what each host pipeline a run asked for is made from, kept so
//! that a later run can make it before the title creates it (the
//! prebuild, tools/pipeline-prebuild-plan-2026-11-26.md). A recipe holds a
//! title pipeline's shader containers by their whole BLAKE3 and its
//! graphics state as the title gave it ([`GraphicsState::encode`]: the
//! console's own formats, mapped again when read back), nothing of the
//! host's: a translator, format mapping or driver change keeps every
//! recipe.
//!
//! The containers go to `containers/<hash>.dxbc` in the pipeline cache's
//! folder, each once; the recipes to one file per title build and console
//! model, `recipes-<title hash>-<model>.bin` ([`Book`] has its layout).
//! Both are written whole under a staging name and renamed over the file
//! (`library::write_atomically`), with the library's saves: at most every
//! 20 s while the title asks for new pipelines, and at the end of the run.
//! A recipe no run has asked for in 10 runs is dropped, and the file keeps
//! at most as many as the early list (`library::EARLY_MAX`).
//!
//! Recording costs the title's thread one lock and the state's encoding
//! (some 500 bytes) at a pipeline's first request, once per pipeline;
//! the files are written by whichever thread saves the library (a
//! pipeline worker, or the end of the run). Nothing drawn changes.
//!
//! `VICTORY_PREBUILD_RECORD=0`: nothing is recorded. Nothing is either
//! under `VICTORY_SHADER_SWAP` (containers that are not the title's), for
//! the ray-tracing structure builder's pipelines, or with no title named
//! ([`record_for`]: a replay).
//!
//! `victory prebuild --check` reads a recipe file back with no GPU
//! ([`check`]): each recipe's containers, their translations in the shader
//! cache, its state and key, and its host pipeline described as far as it
//! can be without the device (`host::describe_offline`).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::Shader;
use super::host::{self, GraphicsState};
use super::make::Pending;

/// Writes `v` little-endian, as [`Reader::u32`] reads it.
pub(super) fn put(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Reads, in order, the values [`put`] wrote; `None` past the end.
pub(super) struct Reader<'a>(pub(super) &'a [u8]);

impl<'a> Reader<'a> {
    pub(super) fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    pub(super) fn u8(&mut self) -> Option<u8> {
        Some(self.bytes(1)?[0])
    }

    pub(super) fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }

    pub(super) fn i32(&mut self) -> Option<i32> {
        Some(self.u32()? as i32)
    }

    fn hash(&mut self) -> Option<[u8; 32]> {
        self.bytes(32)?.try_into().ok()
    }
}

/// The recipe file's first bytes.
const MAGIC: [u8; 4] = *b"VPRC";
/// The version of the file's layout ([`Book`]): raised whenever it
/// changes. A file of another version, or of another
/// [`GraphicsState::VERSION`], reads as empty.
const VERSION: u32 = 1;
/// Runs a recipe may go unasked for before it is dropped.
const PRUNE_AFTER: u32 = 10;
/// Recipes a file keeps, at most: as many as the early list.
const MAX: usize = super::library::EARLY_MAX;

/// How the title created a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The compute description: one compute shader.
    Compute = 0,
    /// The graphics description: its shaders, no state (no host pipeline
    /// is made for those).
    Graphics = 1,
    /// A stream: its shaders and its graphics state.
    Stream = 2,
}

impl Kind {
    fn of(code: u8) -> Option<Kind> {
        Some(match code {
            0 => Kind::Compute,
            1 => Kind::Graphics,
            2 => Kind::Stream,
            _ => return None,
        })
    }
}

/// Shader stages by the console's subobject type of each
/// (`super::subobject`), as a recipe names them.
const STAGES: [(u8, &str); 8] = [
    (1, "vertex"),
    (2, "pixel"),
    (3, "domain"),
    (4, "hull"),
    (5, "geometry"),
    (6, "compute"),
    (23, "amplification"),
    (24, "mesh"),
];

fn stage_id(stage: &str) -> Option<u8> {
    STAGES.iter().find(|s| s.1 == stage).map(|s| s.0)
}

/// The stage a recipe's stage id names.
pub(super) fn stage_name(id: u8) -> Option<&'static str> {
    STAGES.iter().find(|s| s.0 == id).map(|s| s.1)
}

/// What one title pipeline is made from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Recipe {
    pub(super) kind: Kind,
    /// Each stage's id ([`stage_name`]) and its container's whole BLAKE3,
    /// in the pipeline's order.
    pub(super) stages: Vec<(u8, [u8; 32])>,
    /// The title pipeline's key as the run that last asked for it made it
    /// (`make::Pending`): for checks only, a later build computes its own.
    pub(super) key: String,
    /// The graphics state ([`GraphicsState::encode`]), for a stream.
    pub(super) state: Option<Vec<u8>>,
    /// The last run that asked for it ([`Book::run`]).
    pub(super) last_seen: u32,
}

impl Recipe {
    /// The recipe of `p`, or `None` if it is not recorded: no shaders, a
    /// pipeline of the ray-tracing structure builder, a stage no recipe
    /// names.
    pub(super) fn of(p: &Pending) -> Option<Recipe> {
        if !p.recorded || p.shaders.is_empty() {
            return None;
        }
        let stages = p
            .shaders
            .iter()
            .map(|s| Some((stage_id(s.stage)?, s.full)))
            .collect::<Option<Vec<_>>>()?;
        let kind = match (&p.graphics, &p.shaders[..]) {
            (Some(_), _) => Kind::Stream,
            (None, [s]) if s.stage == "compute" => Kind::Compute,
            (None, _) => Kind::Graphics,
        };
        let state = p.graphics.as_ref().map(|g| {
            let mut bytes = Vec::with_capacity(512);
            g.encode(&mut bytes);
            bytes
        });
        Some(Recipe {
            kind,
            stages,
            key: p.key.clone(),
            state,
            last_seen: 0,
        })
    }

    /// What identifies a recipe across runs: its kind, stages and state;
    /// not the key, which a format mapping change changes.
    fn id(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&[self.kind as u8, self.stages.len() as u8]);
        for (stage, full) in &self.stages {
            h.update(&[*stage]);
            h.update(full);
        }
        match &self.state {
            Some(state) => {
                h.update(&[1]);
                h.update(&(state.len() as u64).to_le_bytes());
                h.update(state);
            }
            None => {
                h.update(&[0]);
            }
        }
        *h.finalize().as_bytes()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.kind as u8);
        out.push(self.stages.len() as u8);
        for (stage, full) in &self.stages {
            out.push(*stage);
            out.extend_from_slice(full);
        }
        out.push(self.key.len() as u8);
        out.extend_from_slice(self.key.as_bytes());
        match &self.state {
            Some(state) => {
                out.push(1);
                put(out, state.len() as u32);
                out.extend_from_slice(state);
            }
            None => out.push(0),
        }
        put(out, self.last_seen);
    }

    fn decode(r: &mut Reader) -> Option<Recipe> {
        let kind = Kind::of(r.u8()?)?;
        let stages = (0..r.u8()?)
            .map(|_| {
                let stage = r.u8()?;
                stage_name(stage)?;
                Some((stage, r.hash()?))
            })
            .collect::<Option<Vec<_>>>()?;
        let len = r.u8()?;
        let key = String::from_utf8(r.bytes(len.into())?.to_vec()).ok()?;
        let state = match r.u8()? {
            0 => None,
            1 => {
                let len = r.u32()? as usize;
                Some(r.bytes(len)?.to_vec())
            }
            _ => return None,
        };
        // A stream has a state, the descriptions have none.
        if (kind == Kind::Stream) != state.is_some() {
            return None;
        }
        Some(Recipe {
            kind,
            stages,
            key,
            state,
            last_seen: r.u32()?,
        })
    }
}

/// The first 16 hex digits of the title executable's BLAKE3, once
/// [`record_for`] has named it with recording on.
static TITLE: OnceLock<String> = OnceLock::new();

/// Records recipes of the title build whose executable has the BLAKE3
/// `title` (hex), unless `VICTORY_PREBUILD_RECORD=0` or
/// `VICTORY_SHADER_SWAP` is set.
pub(super) fn record_for(title: &str) {
    let off = std::env::var_os("VICTORY_PREBUILD_RECORD").is_some_and(|v| v == "0");
    if off || std::env::var_os("VICTORY_SHADER_SWAP").is_some() {
        tracing::info!(
            "pipeline recipes not recorded ({})",
            if off { "VICTORY_PREBUILD_RECORD=0" } else { "VICTORY_SHADER_SWAP" }
        );
        return;
    }
    let _ = TITLE.set(title.chars().take(16).collect());
}

/// The keys of the pipelines whose recipes this run noted, and those
/// recipes not saved yet.
struct Notes {
    keys: Option<HashSet<String>>,
    fresh: Vec<Noted>,
}

/// A recipe and the shaders whose containers it names.
struct Noted {
    recipe: Recipe,
    shaders: Vec<Arc<Shader>>,
}

static NOTES: Mutex<Notes> = Mutex::new(Notes {
    keys: None,
    fresh: Vec::new(),
});

/// Nanoseconds the title's threads spent in [`note`] since the start.
static NOTE_NS: AtomicU64 = AtomicU64::new(0);

/// At the first request of `p` (`make::ready`): its recipe is kept for
/// the next save, once per key.
pub(super) fn note(p: &Pending) {
    if TITLE.get().is_none() {
        return;
    }
    let began = std::time::Instant::now();
    if let Some(recipe) = Recipe::of(p) {
        let mut notes = NOTES.lock().unwrap_or_else(|e| e.into_inner());
        let keys = notes.keys.get_or_insert_with(HashSet::new);
        if keys.len() < MAX && keys.insert(p.key.clone()) {
            notes.fresh.push(Noted {
                recipe,
                shaders: p.shaders.clone(),
            });
        }
    }
    NOTE_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Where the container with the BLAKE3 `full` is kept, in the pipeline
/// cache's folder `dir`.
pub(super) fn container(dir: &Path, full: &[u8; 32]) -> std::path::PathBuf {
    dir.join("containers").join(format!("{}.dxbc", blake3::Hash::from(*full).to_hex()))
}

/// The recipe file's name for the title `title` on the console model
/// `console`.
pub(super) fn file_name(title: &str, console: crate::console::Console) -> String {
    format!("recipes-{title}-{}.bin", model(console))
}

/// The console model as the files of the pipeline cache name it.
pub(super) fn model(console: crate::console::Console) -> &'static str {
    match console {
        crate::console::Console::SeriesX => "series-x",
        crate::console::Console::SeriesS => "series-s",
    }
}

/// The recipes of a file and of this run, from the first save on.
///
/// The file: `VPRC`, [`VERSION`], [`GraphicsState::VERSION`], the run
/// that wrote it, the count of records, the records, and the BLAKE3 of
/// all before it. A record ([`Recipe`]): its kind, the count of stages,
/// per stage its id and its container's hash, the key's length and the
/// key, 1 and the state's length and bytes or 0 for no state, and the
/// last run that asked for it. Little-endian throughout. A file that is
/// short, damaged or of another version reads as empty.
struct Book {
    /// This run's number: one past the file's.
    run: u32,
    records: Vec<Recipe>,
    /// Where each recipe is in `records`, by [`Recipe::id`].
    ids: HashMap<[u8; 32], usize>,
    /// Containers known to be in `containers/`.
    stored: HashSet<[u8; 32]>,
    /// Containers a recipe names whose write failed (a full disk, say):
    /// tried again at the next save, not only when a later run asks for
    /// one of their pipelines again.
    unwritten: Vec<Arc<Shader>>,
    /// Recipes changed since the file was last written.
    dirty: bool,
}

/// The run and the recipes of a recipe file's bytes; `None` if they are
/// not one of this version.
pub(super) fn parse(bytes: &[u8]) -> Option<(u32, Vec<Recipe>)> {
    let (body, hash) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
    if blake3::hash(body).as_bytes() != hash {
        return None;
    }
    let r = &mut Reader(body);
    if r.bytes(4)? != MAGIC || r.u32()? != VERSION || r.u32()? != GraphicsState::VERSION {
        return None;
    }
    let run = r.u32()?;
    let count = r.u32()? as usize;
    // A record takes 8 bytes or more.
    if count > r.0.len() / 8 {
        return None;
    }
    let records = (0..count).map(|_| Recipe::decode(r)).collect::<Option<Vec<_>>>()?;
    r.0.is_empty().then_some((run, records))
}

impl Book {
    fn new(run: u32, records: Vec<Recipe>) -> Book {
        let mut book = Book {
            run,
            records,
            ids: HashMap::new(),
            stored: HashSet::new(),
            unwritten: Vec::new(),
            dirty: false,
        };
        book.index();
        book
    }

    /// The file at `path` for the run after the one that wrote it.
    fn load(path: &Path) -> Book {
        let (run, records) = match std::fs::read(path) {
            Ok(bytes) => parse(&bytes).unwrap_or_else(|| {
                tracing::info!(
                    path = %path.display(),
                    "pipeline recipes damaged or of another version; starting anew"
                );
                (0, Vec::new())
            }),
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(
                        error = %e,
                        path = %path.display(),
                        "pipeline recipes not read; starting anew"
                    );
                }
                (0, Vec::new())
            }
        };
        let run = run.saturating_add(1);
        tracing::info!(recipes = records.len(), run, "pipeline recipes read");
        Book::new(run, records)
    }

    fn index(&mut self) {
        self.ids = self.records.iter().enumerate().map(|(i, r)| (r.id(), i)).collect();
    }

    /// Takes in recipes this run asked for, and writes their containers
    /// that `dir/containers` does not have yet, with those an earlier save
    /// failed to write; how many it wrote.
    fn add(&mut self, dir: &Path, fresh: Vec<Noted>) -> usize {
        let mut shaders = std::mem::take(&mut self.unwritten);
        for Noted { mut recipe, shaders: of } in fresh {
            recipe.last_seen = self.run;
            let id = recipe.id();
            match self.ids.get(&id) {
                Some(&i) => self.records[i] = recipe,
                None => {
                    self.ids.insert(id, self.records.len());
                    self.records.push(recipe);
                }
            }
            self.dirty = true;
            shaders.extend(of);
        }
        if shaders.is_empty() {
            return 0;
        }
        if let Err(e) = std::fs::create_dir_all(dir.join("containers")) {
            tracing::warn!(error = %e, "pipeline recipes: no folder for their containers");
        }
        let mut written = 0;
        // The first failure, and how many failed: said once a save.
        let mut failed = None;
        let mut tried = HashSet::new();
        for s in shaders {
            if self.stored.contains(&s.full) || !tried.insert(s.full) {
                continue;
            }
            let path = container(dir, &s.full);
            let done = if path.exists() {
                Ok(false)
            } else {
                super::library::write_atomically(&path, &s.container).map(|()| true)
            };
            match done {
                Ok(new) => {
                    self.stored.insert(s.full);
                    written += usize::from(new);
                }
                Err(e) => {
                    failed.get_or_insert((e, format!("{s:?}")));
                    self.unwritten.push(s);
                }
            }
        }
        if let Some((e, shader)) = failed {
            tracing::warn!(
                error = %e,
                shader,
                failed = self.unwritten.len(),
                "pipeline recipes: containers not written; tried again at the next save"
            );
        }
        written
    }

    /// Drops the recipes no run has asked for in [`PRUNE_AFTER`] runs, and
    /// past [`MAX`] those asked for longest ago.
    fn prune(&mut self) {
        let run = self.run;
        let before = self.records.len();
        self.records.retain(|r| run.saturating_sub(r.last_seen) <= PRUNE_AFTER);
        if self.records.len() > MAX {
            // Stable: among recipes last seen in the same run, the order stays.
            self.records.sort_by_key(|r| std::cmp::Reverse(r.last_seen));
            self.records.truncate(MAX);
        }
        if self.records.len() != before {
            self.index();
        }
    }

    /// The file's bytes ([`Book`]).
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.records.len() * 640);
        out.extend_from_slice(&MAGIC);
        put(&mut out, VERSION);
        put(&mut out, GraphicsState::VERSION);
        put(&mut out, self.run);
        put(&mut out, self.records.len() as u32);
        for r in &self.records {
            r.encode(&mut out);
        }
        let hash = blake3::hash(&out);
        out.extend_from_slice(hash.as_bytes());
        out
    }

    /// Writes the file to `path` if a recipe changed since it was last
    /// written; its bytes, or 0 if nothing was written.
    fn write(&mut self, path: &Path) -> std::io::Result<usize> {
        if !self.dirty {
            return Ok(0);
        }
        self.prune();
        let bytes = self.encode();
        super::library::write_atomically(path, &bytes)?;
        self.dirty = false;
        Ok(bytes.len())
    }
}

/// From the library's saves (`library::save`, one at a time): the recipes
/// asked for since the last save, and their containers, into `dir`.
pub(super) fn save(dir: &Path) {
    static BOOK: Mutex<Option<Book>> = Mutex::new(None);
    let Some(title) = TITLE.get() else { return };
    let fresh = std::mem::take(&mut NOTES.lock().unwrap_or_else(|e| e.into_inner()).fresh);
    let mut book = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    if fresh.is_empty() && book.as_ref().is_none_or(|b| !b.dirty && b.unwritten.is_empty()) {
        return;
    }
    let path = dir.join(file_name(title, crate::console::current()));
    let book = book.get_or_insert_with(|| Book::load(&path));
    let new = fresh.len();
    let containers = book.add(dir, fresh);
    match book.write(&path) {
        Ok(bytes) => tracing::info!(
            recipes = book.records.len(),
            new,
            containers,
            bytes,
            run = book.run,
            note_us = NOTE_NS.load(Ordering::Relaxed) / 1000,
            "pipeline recipes saved"
        ),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "pipeline recipes not saved"),
    }
}

/// A recipe file's bytes, written by the run `run`, holding `records`
/// ([`Book`]).
#[cfg(test)]
pub(super) fn file_bytes(run: u32, records: Vec<Recipe>) -> Vec<u8> {
    Book::new(run, records).encode()
}

/// The recipe files in the pipeline cache's folder `dir`, by name.
pub(super) fn files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("recipes-") && n.ends_with(".bin"))
        })
        .collect();
    files.sort();
    files
}

/// What [`check`] found in a recipe file. Translations are counted once
/// per container, the rest once per recipe.
#[derive(Debug, Default)]
pub struct RecipeCheck {
    /// The run that wrote the file, and its recipes.
    pub run: u32,
    pub recipes: usize,
    /// Recipes of compute descriptions, graphics descriptions and streams.
    pub kinds: [usize; 3],
    /// Containers the recipes name, those not in `containers/`, and those
    /// whose bytes there are not the ones named.
    pub containers: usize,
    pub containers_missing: usize,
    pub containers_damaged: usize,
    /// Of the containers read: translations in the shader cache that the
    /// lookup's build made or checked, those only another build made
    /// (`output` mode, used unchecked), failure entries and entries whose
    /// container does not parse (they do not translate), and those with no
    /// entry the runtime would take (it would translate them; so is
    /// counted a container that does not parse and has no entry).
    pub translated: usize,
    pub other_build: usize,
    pub failures: usize,
    pub uncached: usize,
    /// Streams whose state decoded, and those whose state did not: each
    /// stream's, whether or not its containers are there.
    pub states_decoded: usize,
    pub states_failed: usize,
    /// Recipes whose key was computed again, those whose key is the one
    /// recorded, and those whose key the early list holds.
    pub keys: usize,
    pub keys_recorded: usize,
    pub keys_early: usize,
    /// Keys in the early list, and those no recipe gave.
    pub early: usize,
    pub early_unmatched: usize,
    /// Recipes whose root signature the host's library serialised, and
    /// why none was, if none was.
    pub roots: usize,
    pub roots_skipped: Option<String>,
    /// Recipes described ([`host::describe_offline`]), with their root
    /// signature serialised unless `roots_skipped`, and the mesh pipelines
    /// among them (the host's mesh shader support is not checked).
    pub described: usize,
    pub mesh: usize,
    /// Why recipes were not described: how many, and the first one.
    pub misses: std::collections::BTreeMap<String, (usize, String)>,
    /// Each recipe not described, with `list`.
    pub listed: Vec<String>,
}

impl std::fmt::Display for RecipeCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [compute, heads, streams] = self.kinds;
        writeln!(
            f,
            "recipes      {} (run {}): {compute} compute, {heads} graphics descriptions, {streams} streams",
            self.recipes, self.run
        )?;
        writeln!(
            f,
            "containers   {} named: {} missing, {} damaged",
            self.containers, self.containers_missing, self.containers_damaged
        )?;
        writeln!(
            f,
            "translations {} in the shader cache, {} only another build's (used unchecked), {} do not translate, {} not in the cache",
            self.translated, self.other_build, self.failures, self.uncached
        )?;
        writeln!(f, "states       {} decoded, {} failed", self.states_decoded, self.states_failed)?;
        writeln!(
            f,
            "keys         {} computed again: {} as recorded, {} in the early list ({} there, {} given by no recipe)",
            self.keys, self.keys_recorded, self.keys_early, self.early, self.early_unmatched
        )?;
        match &self.roots_skipped {
            Some(why) => writeln!(f, "roots        not serialised: {why}")?,
            None => writeln!(f, "roots        {} serialised by the host's library", self.roots)?,
        }
        writeln!(
            f,
            "described    {} of {} ({} mesh: the host's mesh shaders not checked)",
            self.described, self.recipes, self.mesh
        )?;
        for (why, (count, first)) in &self.misses {
            writeln!(f, "  {count:>6}  {why}; first {first}")?;
        }
        for line in &self.listed {
            writeln!(f, "  {line}")?;
        }
        Ok(())
    }
}

/// What a recipe's container gave the check.
enum Read {
    Missing,
    Damaged,
    Shader(Arc<Shader>, Found),
}

/// What the shader cache had for a container.
enum Found {
    Translated,
    OtherBuild,
    Fails(String),
    Uncached,
}

/// `victory prebuild --check` for the recipe file `file`: each recipe's
/// containers read from the pipeline cache's folder `dir`, their
/// translations from the shader cache (`shaders`, which translates
/// nothing), the state decoded, the title pipeline's key computed again
/// and looked up in `early`, the early list, and the host pipeline
/// described as far as it can be without the host device, its root
/// signature serialised with `roots`. Nothing is written. `list`: every
/// recipe not described is named in [`RecipeCheck::listed`].
pub(super) fn check(
    file: &Path,
    dir: &Path,
    shaders: &crate::shader_cache::Lookup,
    early: &HashSet<String>,
    roots: bool,
    list: bool,
) -> anyhow::Result<RecipeCheck> {
    let bytes = std::fs::read(file).map_err(|e| anyhow::anyhow!("reading {}: {e}", file.display()))?;
    let (run, records) = parse(&bytes)
        .ok_or_else(|| anyhow::anyhow!("{} is damaged or of another version", file.display()))?;
    let mut c = RecipeCheck {
        run,
        recipes: records.len(),
        early: early.len(),
        ..RecipeCheck::default()
    };
    let mut checker = Checker {
        dir,
        shaders,
        early,
        roots,
        read: HashMap::new(),
        given: HashSet::new(),
    };
    for r in &records {
        c.kinds[r.kind as usize] += 1;
        match checker.recipe(r, &mut c) {
            Ok(d) => {
                c.described += 1;
                c.mesh += usize::from(d.kind == "mesh");
                c.roots += usize::from(d.root_bytes > 0);
            }
            Err((why, what)) => {
                let line = format!("{what} ({:?}, key {})", r.kind, r.key);
                if list {
                    c.listed.push(format!("{why}: {line}"));
                }
                c.misses.entry(why).or_insert((0, line)).0 += 1;
            }
        }
    }
    for got in checker.read.values() {
        c.containers += 1;
        match got {
            Read::Missing => c.containers_missing += 1,
            Read::Damaged => c.containers_damaged += 1,
            Read::Shader(_, Found::Translated) => c.translated += 1,
            Read::Shader(_, Found::OtherBuild) => c.other_build += 1,
            Read::Shader(_, Found::Fails(_)) => c.failures += 1,
            Read::Shader(_, Found::Uncached) => c.uncached += 1,
        }
    }
    c.early_unmatched = early.difference(&checker.given).count();
    Ok(c)
}

/// What [`check`] goes by, and what it has read.
struct Checker<'a> {
    dir: &'a Path,
    shaders: &'a crate::shader_cache::Lookup,
    early: &'a HashSet<String>,
    roots: bool,
    /// Each container named so far, read once.
    read: HashMap<[u8; 32], Read>,
    /// The keys computed again.
    given: HashSet<String>,
}

impl Checker<'_> {
    /// The recipe `r` described, its key counted in `c`; why it is not, and
    /// what it fell short on.
    fn recipe(&mut self, r: &Recipe, c: &mut RecipeCheck) -> Result<host::Described, (String, String)> {
        let miss = |why: &str, what: String| Err((why.to_owned(), what));
        // Each stream's state is decoded and counted, whether or not its
        // containers are there.
        let state = r.state.as_deref().map(GraphicsState::decode);
        match &state {
            Some(Some(_)) => c.states_decoded += 1,
            Some(None) => c.states_failed += 1,
            None => {}
        }
        let mut stages = Vec::new();
        let mut lacking = None;
        for (stage, full) in &r.stages {
            let name = stage_name(*stage).expect("a recipe that parsed names its stages");
            let got = self.read.entry(*full).or_insert_with(|| read(self.dir, self.shaders, name, full));
            let hash = || format!("{name} {}", &blake3::Hash::from(*full).to_hex()[..16]);
            match got {
                Read::Missing => lacking = lacking.or(Some(("container missing", hash()))),
                Read::Damaged => lacking = lacking.or(Some(("container damaged", hash()))),
                Read::Shader(s, _) => stages.push(s.clone()),
            }
        }
        if let Some((why, what)) = lacking {
            return miss(why, what);
        }
        let state = match state {
            Some(Some(g)) => Some(Box::new(g)),
            Some(None) => return miss("state does not decode", format!("{stages:?}")),
            None => None,
        };
        let p = Pending::new(stages, state);
        c.keys += 1;
        c.keys_recorded += usize::from(p.key == r.key);
        c.keys_early += usize::from(self.early.contains(&p.key));
        self.given.insert(p.key.clone());
        let found = |s: &Arc<Shader>| match &self.read[&s.full] {
            Read::Shader(_, found) => found,
            _ => unreachable!("only containers read are stages"),
        };
        if let Some(s) = p.shaders.iter().find(|s| matches!(found(s), Found::Uncached)) {
            return miss("translation not in the shader cache", format!("{s:?}"));
        }
        for s in &p.shaders {
            if let Found::Fails(why) = found(s) {
                let why = why.lines().next().unwrap_or_default();
                return miss("a shader does not translate (as at runtime)", format!("{s:?}: {why}"));
            }
        }
        host::describe_offline(&p.shaders, p.graphics.as_deref(), self.roots)
            .or_else(|why| miss(&why, format!("{:?}", p.shaders)))
    }
}

/// The container with the BLAKE3 `full` from the pipeline cache's folder
/// `dir`, as the `stage` it is first named, and what the shader cache
/// `shaders` has for it.
fn read(dir: &Path, shaders: &crate::shader_cache::Lookup, stage: &'static str, full: &[u8; 32]) -> Read {
    use crate::shader_cache::Outcome;
    let bytes = match std::fs::read(container(dir, full)) {
        Ok(bytes) => bytes,
        Err(_) => return Read::Missing,
    };
    if blake3::hash(&bytes) != *full {
        return Read::Damaged;
    }
    let s = super::shader(stage, &bytes);
    let found = match shaders.find(&s.container) {
        None => Found::Uncached,
        Some((outcome, host)) => match s.translated_from(host) {
            Ok(_) if outcome == Outcome::OtherBuild => Found::OtherBuild,
            Ok(_) => Found::Translated,
            Err(why) => Found::Fails(why),
        },
    };
    Read::Shader(s, found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_ids_are_the_console_subobject_types() {
        for (id, stage) in STAGES {
            assert_eq!(super::super::subobject(id.into()), Some((24, Some(stage))));
            assert_eq!((stage_id(stage), stage_name(id)), (Some(id), Some(stage)));
        }
        assert_eq!(stage_name(0), None);
        assert_eq!(stage_id("ray"), None);
    }

    /// A pipeline as the title would create it: shaders made from
    /// `bytes` (unique per test, the shader table is shared) and an
    /// optional stream state.
    fn pending(stages: &[(&'static str, &[u8])], graphics: Option<GraphicsState>) -> Pending {
        let shaders = stages
            .iter()
            .map(|&(stage, bytes)| super::super::shader(stage, bytes))
            .collect();
        Pending::new(shaders, graphics.map(Box::new))
    }

    fn recipe(n: u8, last_seen: u32) -> Recipe {
        Recipe {
            kind: Kind::Stream,
            stages: vec![(1, [n; 32]), (2, [n ^ 0xff; 32])],
            key: format!("{n:032x}"),
            state: Some(vec![n; 3]),
            last_seen,
        }
    }

    #[test]
    fn recipes_are_those_of_their_pipelines() {
        let cs = pending(&[("compute", b"recipe test cs")], None);
        let r = Recipe::of(&cs).unwrap();
        assert_eq!(r.kind, Kind::Compute);
        assert_eq!(r.stages, [(6, *blake3::hash(b"recipe test cs").as_bytes())]);
        assert_eq!((r.key.as_str(), r.state.as_ref()), (cs.key.as_str(), None));
        let head = pending(&[("vertex", b"recipe test vs"), ("pixel", b"recipe test ps")], None);
        let r = Recipe::of(&head).unwrap();
        assert_eq!((r.kind, r.stages[0].0, r.stages[1].0), (Kind::Graphics, 1, 2));
        let stream = pending(
            &[("mesh", b"recipe test ms"), ("pixel", b"recipe test ps")],
            Some(GraphicsState::default()),
        );
        let r = Recipe::of(&stream).unwrap();
        let mut state = Vec::new();
        GraphicsState::default().encode(&mut state);
        assert_eq!((r.kind, r.stages[0].0, r.state), (Kind::Stream, 24, Some(state)));
        // None for no shaders, and for the structure builder's.
        assert!(Recipe::of(&pending(&[], None)).is_none());
        let mut builder = pending(&[("compute", b"recipe test builder")], None);
        builder.recorded = false;
        assert!(Recipe::of(&builder).is_none());
    }

    #[test]
    fn recipe_files_read_back_as_written() {
        let compute = Recipe {
            state: None,
            kind: Kind::Compute,
            ..recipe(3, 5)
        };
        let book = Book::new(7, vec![recipe(1, 7), recipe(2, 3), compute]);
        let bytes = book.encode();
        let (run, records) = parse(&bytes).expect("a recipe file");
        assert_eq!((run, &records), (7, &book.records));
        assert_eq!(parse(&Book::new(1, Vec::new()).encode()), Some((1, Vec::new())));
    }

    #[test]
    fn damaged_files_read_as_empty() {
        let bytes = Book::new(4, vec![recipe(1, 4), recipe(2, 4)]).encode();
        for len in 0..bytes.len() {
            assert!(parse(&bytes[..len]).is_none(), "cut at {len}");
        }
        for at in [0, 4, 12, 30, bytes.len() / 2, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x10;
            assert!(parse(&damaged).is_none(), "byte {at} changed");
        }
        assert!(parse(b"not a recipe file, not at all, nowhere near one").is_none());
        // A stream with no state, or a description with one.
        let stateless = Recipe {
            state: None,
            ..recipe(1, 4)
        };
        let compute = Recipe {
            kind: Kind::Compute,
            ..recipe(1, 4)
        };
        for r in [stateless, compute] {
            assert!(parse(&Book::new(4, vec![r]).encode()).is_none());
        }
        // Another version, with a hash that fits.
        let mut other = bytes[..bytes.len() - 32].to_vec();
        other[4] += 1;
        let hash = blake3::hash(&other);
        other.extend_from_slice(hash.as_bytes());
        assert!(parse(&other).is_none());
        // Such a file is a book of none, for the run after.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recipes.bin");
        std::fs::write(&path, &other).unwrap();
        let book = Book::load(&path);
        assert_eq!((book.run, book.records.len()), (1, 0));
        std::fs::write(&path, &bytes).unwrap();
        let book = Book::load(&path);
        assert_eq!((book.run, book.records.len()), (5, 2));
    }

    #[test]
    fn recipes_unasked_for_in_ten_runs_are_dropped() {
        let mut book = Book::new(20, (0..=20).map(|n| recipe(n, n.into())).collect());
        book.prune();
        let seen: Vec<u32> = book.records.iter().map(|r| r.last_seen).collect();
        assert_eq!(seen, (10..=20).collect::<Vec<_>>());
        // The index follows.
        for (i, r) in book.records.iter().enumerate() {
            assert_eq!(book.ids[&r.id()], i);
        }
    }

    #[test]
    fn files_keep_the_recipes_asked_for_last() {
        let mut records: Vec<Recipe> = (0..MAX + 5)
            .map(|n| Recipe {
                stages: vec![(6, blake3::hash(&n.to_le_bytes()).into())],
                ..recipe(0, if n < 5 { 2 } else { 3 })
            })
            .collect();
        records.swap(0, MAX);
        let mut book = Book::new(3, records);
        book.prune();
        assert_eq!(book.records.len(), MAX);
        assert!(book.records.iter().all(|r| r.last_seen == 3));
    }

    /// A run's recipes go to the file, their containers each once; the
    /// next run's file holds both runs', a recipe asked for again once.
    #[test]
    fn containers_are_written_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(file_name("0123456789abcdef", crate::console::Console::SeriesS));
        assert!(path.ends_with("recipes-0123456789abcdef-series-s.bin"));
        let (vs, ps, ps2) = (b"written once vs", b"written once ps", b"written once ps2");
        let noted = |p: &Pending| Noted {
            recipe: Recipe::of(p).unwrap(),
            shaders: p.shaders.clone(),
        };
        let a = pending(&[("vertex", vs), ("pixel", ps)], Some(GraphicsState::default()));
        let b = pending(&[("vertex", vs), ("pixel", ps2)], Some(GraphicsState::default()));
        let mut book = Book::load(&path);
        assert_eq!(book.add(dir.path(), vec![noted(&a), noted(&b)]), 3);
        assert!(book.write(&path).unwrap() > 0);
        // Nothing new: nothing written.
        assert_eq!(book.add(dir.path(), Vec::new()), 0);
        assert_eq!(book.write(&path).unwrap(), 0);
        let stored = |bytes: &[u8]| container(dir.path(), blake3::hash(bytes).as_bytes());
        assert_eq!(std::fs::read(stored(ps)).unwrap(), ps);
        std::fs::write(stored(vs), b"left alone").unwrap();
        // The next run: one of the same, one new.
        let c = pending(&[("compute", b"written once cs")], None);
        let mut next = Book::load(&path);
        assert_eq!(next.run, 2);
        assert_eq!(next.add(dir.path(), vec![noted(&a), noted(&c)]), 1);
        next.write(&path).unwrap();
        assert_eq!(std::fs::read(stored(vs)).unwrap(), b"left alone");
        let (run, records) = parse(&std::fs::read(&path).unwrap()).unwrap();
        let seen: Vec<(Kind, u32)> = records.iter().map(|r| (r.kind, r.last_seen)).collect();
        assert_eq!(run, 2);
        assert_eq!(seen, [(Kind::Stream, 2), (Kind::Stream, 1), (Kind::Compute, 2)]);
    }

    /// A container whose write failed is written at the next save, with
    /// no new recipe asking for it; each once, however many ask.
    #[test]
    fn containers_not_written_are_tried_again() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the folder should be: no container can be written.
        std::fs::write(dir.path().join("containers"), b"in the way").unwrap();
        let (vs, ps) = (b"tried again vs", b"tried again ps");
        let a = pending(&[("vertex", vs), ("pixel", ps)], Some(GraphicsState::default()));
        let b = pending(&[("vertex", vs)], None);
        let noted = |p: &Pending| Noted {
            recipe: Recipe::of(p).unwrap(),
            shaders: p.shaders.clone(),
        };
        let mut book = Book::new(1, Vec::new());
        assert_eq!(book.add(dir.path(), vec![noted(&a), noted(&b)]), 0);
        assert_eq!((book.records.len(), book.unwritten.len()), (2, 2));
        // Still in the way: still waiting.
        assert_eq!(book.add(dir.path(), Vec::new()), 0);
        assert_eq!(book.unwritten.len(), 2);
        std::fs::remove_file(dir.path().join("containers")).unwrap();
        assert_eq!(book.add(dir.path(), Vec::new()), 2);
        assert!(book.unwritten.is_empty());
        let stored = |bytes: &[u8]| container(dir.path(), blake3::hash(bytes).as_bytes());
        assert_eq!(std::fs::read(stored(vs)).unwrap(), vs);
        assert_eq!(std::fs::read(stored(ps)).unwrap(), ps);
        assert_eq!(book.add(dir.path(), vec![noted(&a)]), 0);
    }

    /// What the prebuild will do with a recipe: containers from the
    /// folder, the state decoded, gives the same title pipeline key.
    #[test]
    fn a_recipe_gives_back_its_pipeline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recipes.bin");
        let mut g = GraphicsState::default();
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let p = pending(&[("vertex", b"gives back vs"), ("pixel", b"gives back ps")], Some(g));
        let mut book = Book::load(&path);
        let noted = Noted {
            recipe: Recipe::of(&p).unwrap(),
            shaders: p.shaders.clone(),
        };
        book.add(dir.path(), vec![noted]);
        book.write(&path).unwrap();
        let (_, records) = parse(&std::fs::read(&path).unwrap()).unwrap();
        let [r] = &records[..] else { panic!("one recipe") };
        let shaders = r
            .stages
            .iter()
            .map(|(stage, full)| {
                let bytes = std::fs::read(container(dir.path(), full)).unwrap();
                super::super::shader(stage_name(*stage).unwrap(), &bytes)
            })
            .collect();
        let state = GraphicsState::decode(r.state.as_deref().unwrap()).unwrap();
        let again = Pending::new(shaders, Some(Box::new(state)));
        assert_eq!(again.key, p.key);
        assert_eq!(r.key, p.key);
    }

    /// A minimal container (no parts) that parses, made unique by `name`
    /// (the shader table is shared by every test).
    fn container_named(name: &str) -> Vec<u8> {
        let mut c = b"DXBC".to_vec();
        c.extend_from_slice(&blake3::hash(name.as_bytes()).as_bytes()[..16]);
        c.extend_from_slice(&[1, 0, 0, 0]);
        c.extend_from_slice(&32u32.to_le_bytes());
        c.extend_from_slice(&0u32.to_le_bytes());
        c
    }

    /// A translation with bindings of each kind the root signature has.
    fn host_shader() -> victory_shader::emit::HostShader {
        use victory_shader::emit::{HostShader, StaticSampler, UserData};
        HostShader {
            stage: victory_shader::HwStage::Cs,
            dxil: b"not checked offline".to_vec(),
            user_data: vec![UserData {
                index: 5,
                slot: 0,
                root: victory_shader::RootType::Constants,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0])],
            root_cbvs: vec![2],
            root_srvs: vec![3],
            root_uavs: vec![1],
            root_indexed_views: Vec::new(),
        }
    }

    /// The offline check of a recipe file: each recipe described, or why
    /// not, counted; nothing written to the shader cache.
    #[test]
    fn recipe_files_are_checked_offline() {
        use crate::shader_cache::{DeviceKey, KeyFile, Lookup};
        let dir = tempfile::tempdir().unwrap();
        let (pipelines, shaders) = (dir.path().join("pipelines"), dir.path().join("shaders"));
        std::fs::create_dir_all(&pipelines).unwrap();
        std::fs::create_dir_all(&shaders).unwrap();
        // As the tests leave the device limits: nothing changes for others.
        let device = DeviceKey::current();
        let runtime = KeyFile {
            mode: "build".to_owned(),
            build: "the recipe check's runtime".to_owned(),
            ..KeyFile::current(device)
        };
        let lookup = Lookup::open(&shaders, device, Some(&runtime)).unwrap();
        let bytes = |name: &str| container_named(&format!("recipe check {name}"));
        let [cs, vs, ps, gs, fails, uncached, missing, damaged, lost] =
            ["cs", "vs", "ps", "gs", "fails", "uncached", "missing", "damaged", "lost"].map(bytes);
        for c in [&cs, &vs, &ps, &gs, &missing, &damaged, &lost] {
            lookup.store(c, Ok(host_shader()));
        }
        lookup.store(&fails, Err("an instruction not translated\nand more".to_owned()));
        fn cache_files(dir: &Path) -> usize {
            std::fs::read_dir(dir)
                .unwrap()
                .flatten()
                .map(|e| if e.path().is_dir() { cache_files(&e.path()) } else { 1 })
                .sum()
        }
        let stored = cache_files(&shaders);
        let stream = || Some(GraphicsState::default());
        let recipes = [
            pending(&[("compute", &cs)], None),
            pending(&[("vertex", &vs), ("pixel", &ps)], stream()),
            pending(&[("vertex", &vs), ("pixel", &ps)], None),
            pending(&[("compute", &fails)], None),
            pending(&[("compute", &uncached)], None),
            pending(&[("compute", &missing)], None),
            pending(&[("compute", &damaged)], None),
            pending(&[("vertex", &vs), ("pixel", &ps)], stream()),
            pending(&[("geometry", &gs), ("pixel", &ps)], stream()),
            pending(&[("vertex", &lost), ("pixel", &ps)], stream()),
        ];
        let mut noted: Vec<Noted> = recipes
            .iter()
            .map(|p| Noted {
                recipe: Recipe::of(p).unwrap(),
                shaders: p.shaders.clone(),
            })
            .collect();
        // A state that does not decode.
        noted[7].recipe.state = Some(vec![1, 2, 3]);
        let file = pipelines.join("recipes.bin");
        let mut book = Book::load(&file);
        book.add(&pipelines, noted);
        book.write(&file).unwrap();
        for gone in [&missing, &lost] {
            std::fs::remove_file(container(&pipelines, blake3::hash(gone).as_bytes())).unwrap();
        }
        std::fs::write(container(&pipelines, blake3::hash(&damaged).as_bytes()), b"other bytes").unwrap();
        let early: HashSet<String> = [recipes[0].key.clone(), "f".repeat(32)].into();

        let c = check(&file, &pipelines, &lookup, &early, false, true).unwrap();
        assert_eq!((c.run, c.recipes, c.kinds), (1, 10, [5, 1, 4]));
        assert_eq!((c.containers, c.containers_missing, c.containers_damaged), (9, 2, 1));
        assert_eq!((c.translated, c.other_build, c.failures, c.uncached), (4, 0, 1, 1));
        // The stream whose container is missing has its state decoded too.
        assert_eq!((c.states_decoded, c.states_failed), (3, 1));
        assert_eq!((c.keys, c.keys_recorded, c.keys_early), (6, 6, 1));
        assert_eq!((c.early, c.early_unmatched), (2, 1));
        assert_eq!((c.described, c.mesh, c.roots), (2, 0, 0));
        let misses: Vec<(&str, usize)> = c.misses.iter().map(|(why, (n, _))| (why.as_str(), *n)).collect();
        assert_eq!(
            misses,
            [
                ("a shader does not translate (as at runtime)", 1),
                ("container damaged", 1),
                ("container missing", 2),
                ("graphics state not kept (plain description)", 1),
                ("only vertex, mesh, pixel and compute stages are translated", 1),
                ("state does not decode", 1),
                ("translation not in the shader cache", 1),
            ]
        );
        let first = &c.misses["a shader does not translate (as at runtime)"].1;
        assert!(first.ends_with(&format!(": an instruction not translated (Compute, key {})", recipes[3].key)), "{first}");
        assert_eq!(c.listed.len(), 8);
        let text = c.to_string();
        assert!(text.contains("described    2 of 10"), "{text}");
        assert!(text.contains("states       3 decoded, 1 failed"), "{text}");
        assert_eq!(cache_files(&shaders), stored, "the check wrote nothing to the shader cache");

        // Root signatures, where the host's library is there to serialise
        // them (on Linux vkd3d-proton at VICTORY_VKD3D).
        #[cfg(not(windows))]
        if let Err(e) = victory_shader::hostlib::d3d12() {
            eprintln!("{e}; root signatures not checked");
            return;
        }
        let c = check(&file, &pipelines, &lookup, &early, true, false).unwrap();
        assert_eq!((c.described, c.roots, c.listed.len()), (2, 2, 0));
    }
}
