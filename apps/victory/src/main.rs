//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod prebuild;
mod run;
mod shader;
mod translate;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Only the containers at these byte offsets in the file (hex with
        /// 0x or decimal, comma-separated; as the `@<offset>` of a listing
        /// line): the others are not unpacked or decoded (tools/disasm.sh).
        #[arg(long, value_delimiter = ',', value_parser = parse_offset)]
        at: Vec<u64>,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's; on Linux, DXC's libdxil.so at
        /// `VICTORY_DXIL`).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Translate every container into this shader cache folder (the
        /// runtime's `<cache>/shaders`) as the runtime would, so a run
        /// finds the translations made; the other checks are not run. The
        /// device limits come from the key file the runtime writes there
        /// (`device-key.txt`), or from --host-max-wave and
        /// --view-heap-limit. The switches that enter the key are read
        /// from the environment, as at runtime. No device is opened.
        #[arg(long, value_name = "DIR")]
        fill_cache: Option<PathBuf>,
        /// With --fill-cache: the host's widest wave (32 on NVIDIA).
        #[arg(long, requires = "fill_cache")]
        host_max_wave: Option<u32>,
        /// With --fill-cache: the host view heap's null slot (999999 on
        /// NVIDIA, whose heaps hold 1,000,000 views).
        #[arg(long, requires = "fill_cache")]
        view_heap_limit: Option<u32>,
        /// With --fill-cache: fill for this environment's switches even
        /// where they differ from those the key file records.
        #[arg(long, requires = "fill_cache")]
        current_switches: bool,
        /// With --fill-cache and VICTORY_SHADER_CACHE_KEY=output: replace
        /// entries another build made that translate to other bytes here
        /// (else the fill keeps them and fails: such a change needs a new
        /// TRANSLATOR_VERSION).
        #[arg(long, requires = "fill_cache")]
        accept_changed_output: bool,
    },
    /// The pipeline prebuild from the recipes past runs recorded
    /// (`VICTORY_PREBUILD_RECORD`): its offline check, or the pipelines
    /// made on the card with no title.
    Prebuild {
        /// Check without the GPU whether each recipe gives its host
        /// pipeline: its containers there, their translations in the
        /// shader cache as this build keys them (run the build that will
        /// run the title), its state decoded, its key computed again (and
        /// found in the early list), its root signature rebuilt (by
        /// vkd3d-proton's library at `VICTORY_VKD3D` on Linux). Nothing is
        /// translated or written.
        #[arg(long)]
        check: bool,
        /// Make on the card the host pipelines of the recipes recorded for
        /// this title executable (read for its key, never loaded or run),
        /// as a title run's VICTORY_PREBUILD=wait prebuild makes them, with
        /// the environment's switches and the configured cache; save the
        /// pipeline library and end. A line every second (made of all,
        /// refused, time gone and left), and with --window a window with
        /// the same. No limit unless VICTORY_PREBUILD_LIMIT_S is set.
        #[arg(long, value_name = "EXE", conflicts_with_all = ["check", "recipes", "cache", "as_key_file", "list"])]
        make: Option<PathBuf>,
        /// With --make: the console model (else VICTORY_CONSOLE, else
        /// Series X), as `run` takes it.
        #[arg(long, value_enum, requires = "make")]
        console: Option<Console>,
        /// With --make: the progress in a window too (Linux), drawn with
        /// clears into the swap chain's back buffer only. Off by default:
        /// the first window's card runs faulted (2026-12-02).
        #[arg(long, requires = "make", conflicts_with = "no_window")]
        window: bool,
        /// With --make: the console line only, no window (the default).
        #[arg(long, requires = "make")]
        no_window: bool,
        /// Recipe files (default: every `recipes-*.bin` in the cache's
        /// `pipelines` folder).
        recipes: Vec<PathBuf>,
        /// The cache folder, holding `shaders` and `pipelines` (default:
        /// the configured cache, as `run` uses).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Look translations up as the runtime that wrote the shader
        /// cache's key file keys them (its translator build or version),
        /// not as this build: a check from another build than the one that
        /// ran (this build's key layout is assumed).
        #[arg(long)]
        as_key_file: bool,
        /// Name every recipe that is not described.
        #[arg(long)]
        list: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory budgets,
        /// display modes); else `VICTORY_CONSOLE`, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Rebuild frames a diagnostics run captured (`VICTORY_REPLAY_CAPTURE`)
    /// on the host GPU, without the title, and save what they present as
    /// PNG (docs/replay.md). Diagnostics builds, Linux.
    Replay {
        capture: PathBuf,
        /// Where PNGs go (default: beside the capture).
        #[arg(long)]
        out: Option<PathBuf>,
        /// The captured frames to replay, `a-b` or comma-separated
        /// (default: every captured one); frames before them are replayed
        /// too but not timed or saved.
        #[arg(long)]
        frames: Option<String>,
        /// Also save the render targets those frames write.
        #[arg(long)]
        targets: bool,
        /// Name the command a host list faults or hangs at: each list run
        /// alone and timed, commands noted, breadcrumbs (slow).
        #[arg(long)]
        debug: bool,
        /// Replay the frames this many times and print each frame's CPU
        /// and GPU time (the frame report's split) per pass.
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// The pass whose frames are saved (default 1); a later one has
        /// the history of the passes before it.
        #[arg(long, default_value_t = 1)]
        save_pass: u32,
        /// Keep VICTORY_RELAY and VICTORY_LATE_WAIT as the environment has
        /// them (the launcher turns the relay on); without it the replay
        /// submits synchronously, the same way every time.
        #[arg(long)]
        late: bool,
        /// Leave out the capture's snapshots of the textures the GPU wrote
        /// before the frames (targets, depth, caches): the frames start
        /// from cleared ones, as with older captures.
        #[arg(long)]
        no_snapshot: bool,
        /// Replay nothing: print records `a-b` of the capture, the objects
        /// and memory they name, and what of their submissions names freed
        /// objects or memory no object holds (no GPU needed).
        #[arg(long)]
        inspect: Option<String>,
        /// With `--inspect`: also every record that writes or waits for a
        /// value at these addresses (hex, comma-separated).
        #[arg(long)]
        writes: Option<String>,
        /// The shader cache folder (default: the configured cache's, as
        /// `run` uses).
        #[arg(long)]
        cache: Option<PathBuf>,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// A byte offset as `shader-info --at` takes it: `0x` hex or decimal.
fn parse_offset(text: &str) -> Result<u64, String> {
    let text = text.trim();
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => text.parse(),
    }
    .map_err(|e| format!("not an offset: {text} ({e})"))
}

fn main() -> Result<()> {
    victory_core::logging::init("info");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            at,
        } => shader::run(paths, verbose || disasm, disasm, &at),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            fill_cache,
            host_max_wave,
            view_heap_limit,
            current_switches,
            accept_changed_output,
        } => {
            if let Some(dir) = fill_cache {
                anyhow::ensure!(!validate && !pipelines && !list, "--fill-cache runs alone");
                return translate::fill_cache(
                    paths,
                    &dir,
                    (host_max_wave, view_heap_limit),
                    current_switches,
                    accept_changed_output,
                    jobs,
                );
            }
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_host_max_wave(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Prebuild {
            check,
            make,
            console,
            window,
            no_window: _,
            recipes,
            cache,
            as_key_file,
            list,
        } => {
            if let Some(exe) = make {
                return prebuild::make(&exe, console, window);
            }
            anyhow::ensure!(check, "prebuild takes --check or --make <EXE>");
            prebuild::check(recipes, cache, as_key_file, list)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => run::run(&exe, unimplemented, strict, execute, console),
        Command::Replay {
            capture,
            out,
            frames,
            targets,
            debug,
            repeat,
            save_pass,
            late,
            no_snapshot,
            inspect,
            writes,
            cache,
        } => match inspect {
            Some(records) => inspect_capture(&capture, &records, writes.as_deref()),
            None => replay(&capture, out, frames, targets, debug, (repeat, save_pass, late, no_snapshot), cache),
        },
        Command::Config => show_config(),
    }
}

#[cfg(all(feature = "diagnostics", target_os = "linux"))]
fn replay(
    capture: &std::path::Path,
    out: Option<PathBuf>,
    frames: Option<String>,
    targets: bool,
    debug: bool,
    (repeat, save_pass, late, no_snapshot): (u32, u32, bool, bool),
    cache: Option<PathBuf>,
) -> Result<()> {
    let cache = match cache {
        Some(dir) => dir,
        None => victory_core::Config::load()?.cache_subdir("shaders")?,
    };
    victory_hle::modules::d3d12x::use_shader_cache(cache);
    let options = victory_gpu::replay::Options {
        out,
        frames,
        targets,
        debug,
        repeat: repeat.max(1),
        save_pass,
        late,
        no_snapshot,
    };
    // The process ends here, as the title's does: the pipeline workers
    // stopped, the card waited for, no exit handlers run (they faulted in
    // the host's shader compiler under a worker still compiling).
    let code = match victory_gpu::replay::run(capture, &options) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Error: {e}");
            1
        }
    };
    victory_gpu::replay::end(code)
}

#[cfg(all(feature = "diagnostics", target_os = "linux"))]
fn inspect_capture(capture: &std::path::Path, records: &str, writes: Option<&str>) -> Result<()> {
    let writes: Vec<u64> = writes
        .unwrap_or_default()
        .split(',')
        .filter(|w| !w.trim().is_empty())
        .map(|w| u64::from_str_radix(w.trim().trim_start_matches("0x"), 16))
        .collect::<Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("--writes: {e}"))?;
    let report = victory_gpu::replay::inspect(capture, records, &writes).map_err(anyhow::Error::msg)?;
    print!("{report}");
    Ok(())
}

#[cfg(not(all(feature = "diagnostics", target_os = "linux")))]
fn inspect_capture(_: &std::path::Path, _: &str, _: Option<&str>) -> Result<()> {
    anyhow::bail!("replay needs a Linux build with diagnostics (--features diagnostics)")
}

#[cfg(not(all(feature = "diagnostics", target_os = "linux")))]
fn replay(
    _: &std::path::Path,
    _: Option<PathBuf>,
    _: Option<String>,
    _: bool,
    _: bool,
    _: (u32, u32, bool, bool),
    _: Option<PathBuf>,
) -> Result<()> {
    anyhow::bail!("replay needs a Linux build with diagnostics (--features diagnostics)")
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made(args: &[&str]) -> Option<(bool, bool)> {
        let cli = Cli::try_parse_from(args).ok()?;
        match cli.command {
            Command::Prebuild {
                make: Some(_),
                window,
                no_window,
                ..
            } => Some((window, no_window)),
            _ => None,
        }
    }

    /// `prebuild --make` opens no window unless asked (the first window's
    /// card runs faulted); `--no-window` is still taken, and the two are
    /// not taken together.
    #[test]
    fn prebuild_make_has_no_window_by_default() {
        assert_eq!(made(&["victory", "prebuild", "--make", "game.exe"]), Some((false, false)));
        assert_eq!(made(&["victory", "prebuild", "--make", "game.exe", "--no-window"]), Some((false, true)));
        assert_eq!(made(&["victory", "prebuild", "--make", "game.exe", "--window"]), Some((true, false)));
        assert_eq!(made(&["victory", "prebuild", "--make", "game.exe", "--window", "--no-window"]), None);
        assert_eq!(made(&["victory", "prebuild", "--check", "--window"]), None);
    }
}
