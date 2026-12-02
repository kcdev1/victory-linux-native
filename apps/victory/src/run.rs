use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

/// The key the pipeline cache's recipe files name a title build by: the
/// BLAKE3 of its executable's bytes as they are on file (hex), on every
/// route (`victory_loader::prepare`'s `original_hash` on Windows).
pub(crate) fn title_hash(original: &[u8]) -> String {
    blake3::hash(original).to_hex().to_string()
}

/// The console model the title sees: `console` from the command line, else
/// `VICTORY_CONSOLE`, else the default (Series X).
pub(crate) fn console_model(console: Option<Console>) -> victory_hle::console::Console {
    let console = match console {
        Some(Console::SeriesX) => Some(victory_hle::console::Console::SeriesX),
        Some(Console::SeriesS) => Some(victory_hle::console::Console::SeriesS),
        None => victory_hle::console::Console::from_env(),
    };
    console.unwrap_or_default()
}

#[cfg(any(windows, target_os = "linux"))]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    let cfg = victory_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    #[cfg(windows)]
    let prepared = victory_loader::prepare(&original)?;
    #[cfg(windows)]
    let hash = prepared.original_hash.to_hex();
    #[cfg(target_os = "linux")]
    let hash = title_hash(&original);
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    // Beside the pipeline cache, per build: what each host pipeline the
    // title asks for is made from (`VICTORY_PREBUILD_RECORD=0`: nothing).
    victory_gpu::pipeline::record_recipes(&hash);
    // The capture key's pictures (F9): under the data directory, in a
    // folder made at the first press (`VICTORY_SIGHTING=0`: no key).
    victory_gpu::sighting::use_data_folder(&cfg.data_dir);
    // On Linux we map the original image ourselves; nothing is written.
    #[cfg(windows)]
    let image = victory_loader::load(&prepared, &images)?;
    #[cfg(target_os = "linux")]
    let image = victory_loader::load(&original, exe)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    #[cfg(windows)]
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest = std::fs::read_to_string(title_file(title_dir, "MicrosoftGame.config"))
        .unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    #[cfg(target_os = "linux")]
    {
        let path = std::path::absolute(exe).unwrap_or_else(|_| exe.to_owned());
        let dir = std::path::absolute(title_dir).unwrap_or_else(|_| title_dir.to_owned());
        victory_loader::linux::teb::set_process_parameters(
            &path.display().to_string(),
            &format!("\"{}\"", path.display()),
            &dir.display().to_string(),
        );
    }
    let title_resolution = std::env::var("VICTORY_TITLE_RESOLUTION").ok();
    if let Some(text) = &title_resolution {
        set_title_resolution(&image, &storage, text);
    }
    set_output_size(&image, &hash, title_resolution.is_some());
    pin_render_scale(&image, &hash);
    glass_marches(&image, &hash);
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(console_model(console));
    println!("console        {}", victory_hle::console::current().name());
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    // `VICTORY_BVH_HOOK=log`: the ray-tracing structure builder's real
    // exports, looked up before any image is bound, so the imports of it
    // bind to the hook's wrappers (victory_hle::modules::bvh_hook).
    use victory_hle::modules::bvh_hook;
    let bvh = dlls.iter().find(|(name, _)| name.eq_ignore_ascii_case(bvh_hook::DLL));
    if bvh_hook::install(|symbol| bvh?.1.export(symbol)) {
        println!("hooked         {} (VICTORY_BVH_HOOK=log)", bvh_hook::DLL);
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // With `VICTORY_SKIP_BINK` (`intro` or `1`) some exports of the title's
    // Bink DLL get thunks that stop movies early; without it this changes
    // nothing.
    let with_dlls = victory_hle::modules::bink::BinkSkipper(&with_dlls);
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    // Linux timers are fine-grained already.
    #[cfg(windows)]
    victory_hle::runtime::use_console_timers();
    // Ctrl+C, a kill or closing the window ends the title as the console
    // ends it (on Windows, the window close is caught by its procedure).
    #[cfg(target_os = "linux")]
    victory_hle::modules::lifecycle::end_on_signals();
    #[cfg(all(any(windows, target_os = "linux"), feature = "diagnostics"))]
    diagnostics(&image, &cfg);
    // `VICTORY_PREBUILD=start|wait`: the host pipelines past runs recorded,
    // queued or made before the title's first instruction, in this process.
    victory_hle::modules::d3d12x::prebuild_pipelines(&hash);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(any(windows, target_os = "linux"), feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    #[cfg(windows)]
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(any(windows, target_os = "linux"), feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// The file `name` in the title's folder: on Linux whatever its case, as
/// Windows finds it.
#[cfg(any(windows, target_os = "linux"))]
fn title_file(dir: &Path, name: &str) -> std::path::PathBuf {
    #[cfg(target_os = "linux")]
    if let Some(path) = victory_loader::linux::image::find_file(dir, name) {
        return path;
    }
    dir.join(name)
}

/// `VICTORY_TITLE_RESOLUTION=<width>x<height>`: Grand Theft Auto VI's
/// output size (window and screen-sized targets). Its own mode table is
/// capped at that size before it runs (the device takes the listed mode
/// nearest to the settings' size, see [`victory_game::modes`]), and its
/// settings file is given the same size, so that the settings agree with
/// the output when the game applies them. A settings file the title has
/// not written yet is left to it.
#[cfg(any(windows, target_os = "linux"))]
fn set_title_resolution(image: &victory_loader::LoadedImage, storage: &Path, text: &str) {
    use victory_game::{modes, settings};
    let Some(size) = settings::parse_output_size(text) else {
        eprintln!(
            "VICTORY_TITLE_RESOLUTION={text} ignored: not one of the game's modes \
             (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160)"
        );
        return;
    };
    const READ_ONLY_DATA: u32 = 0x4000_0000; // readable, not writable or executable
    const CODE: u32 = 0x6000_0000; // readable and executable
    let table = find_in_sections(image, READ_ONLY_DATA, modes::find);
    let capped = match table {
        Some(rva) => match image.write_bytes(rva, &modes::capped(size)) {
            Ok(()) => {
                println!(
                    "title modes    capped at {}x{} (table at {rva:#x})",
                    size.0, size.1
                );
                true
            }
            Err(e) => {
                eprintln!("VICTORY_TITLE_RESOLUTION: {e:#}");
                false
            }
        },
        None => {
            eprintln!("VICTORY_TITLE_RESOLUTION: the game's mode table was not found");
            false
        }
    };
    // Smaller back buffers leave most of their fixed block unused, which
    // the game asserts against.
    if capped && size != (3840, 2160) {
        match find_in_sections(image, CODE, modes::back_buffer_assert) {
            Some(rva) => match image.write_bytes(rva, &[0x90]) {
                Ok(()) => {
                    println!("title modes    back buffer block assertion at {rva:#x} removed")
                }
                Err(e) => eprintln!("VICTORY_TITLE_RESOLUTION: {e:#}"),
            },
            None => eprintln!(
                "VICTORY_TITLE_RESOLUTION: the back buffer block assertion was not found; \
                 the title may stop at it"
            ),
        }
    }
    let path = storage.join(settings::PATH);
    let Ok(xml) = std::fs::read_to_string(&path) else {
        println!(
            "title output   no settings file yet; {}x{} from the next start",
            size.0, size.1
        );
        return;
    };
    let before = settings::output_size(&xml);
    match settings::set_output_size(&xml, size) {
        Some(_) if before == Some(size) => {
            println!(
                "title output   {}x{} (already in the settings file)",
                size.0, size.1
            )
        }
        Some(new) => match std::fs::write(&path, new) {
            Ok(()) => println!(
                "title output   {}x{} (settings file had {:?})",
                size.0, size.1, before
            ),
            Err(e) => eprintln!("VICTORY_TITLE_RESOLUTION: writing {}: {e}", path.display()),
        },
        None => eprintln!(
            "VICTORY_TITLE_RESOLUTION: {} has no resolutionFullscreen; not changed",
            path.display()
        ),
    }
}

/// `VICTORY_OUTPUT=<width>x<height>` (one of the title's modes): the
/// title's output size, written into its live settings where it applies
/// them ([`victory_game::output`]), so the screen size, the back buffers,
/// our swap chain and the render size all follow (the world at the render
/// scale of it). Unset, nothing is written. Only the Series X 1.0.2.1
/// executable is patched, and only when every site holds the build's
/// bytes; a line for each site says what was done there. Refused next to
/// `VICTORY_TITLE_RESOLUTION`, another route to the output size, which
/// also takes out the pool check's `int3`.
#[cfg(any(windows, target_os = "linux"))]
fn set_output_size(image: &victory_loader::LoadedImage, hash: &str, title_resolution: bool) {
    use victory_game::{output, scale};
    let Some(text) = std::env::var("VICTORY_OUTPUT")
        .ok()
        .filter(|t| !t.trim().is_empty())
    else {
        return;
    };
    let size = match output::parse(&text) {
        Ok(size) => size,
        Err(why) => {
            eprintln!("VICTORY_OUTPUT ignored: {why}");
            return;
        }
    };
    if title_resolution {
        eprintln!(
            "VICTORY_OUTPUT ignored: VICTORY_TITLE_RESOLUTION is set too; both set the output \
             size, take one"
        );
        return;
    }
    if !scale::is_1_0_2_1(hash) {
        eprintln!(
            "VICTORY_OUTPUT ignored: the executable ({}) is not the Series X 1.0.2.1 build ({})",
            &hash[..hash.len().min(16)],
            scale::BUILD_1_0_2_1
        );
        return;
    }
    struct Title<'a>(&'a victory_loader::LoadedImage);
    impl output::Image for Title<'_> {
        fn read(&self, rva: usize, len: usize) -> Option<Vec<u8>> {
            let end = rva.checked_add(len)?;
            // SAFETY: inside the mapped image (its code section in this build).
            (end <= self.0.info().size_of_image as usize).then(|| unsafe {
                std::slice::from_raw_parts((self.0.base() + rva) as *const u8, len).to_vec()
            })
        }
        fn write(&mut self, rva: usize, bytes: &[u8]) -> Result<(), String> {
            self.0.write_bytes(rva, bytes).map_err(|e| format!("{e:#}"))
        }
    }
    let patches = output::patches(size);
    let outcomes = output::apply(&patches, &mut Title(image));
    let done = outcomes.iter().all(|o| *o == output::Outcome::Patched);
    // The pool check comes first and is harmless alone: the size is the
    // title's own whenever the applier (the last site) is not written.
    if done {
        println!("output size    {}x{} (VICTORY_OUTPUT)", size.0, size.1);
    } else {
        eprintln!(
            "output size    {}x{} NOT set (VICTORY_OUTPUT): the title keeps its own",
            size.0, size.1
        );
    }
    for (p, outcome) in patches.iter().zip(&outcomes) {
        let line = match outcome {
            output::Outcome::Patched => format!("  patched      {:#x}: {}", p.rva, p.what),
            output::Outcome::Differs(at) => format!(
                "  left alone   {:#x}: {}: byte {at} is {:#04x}, the build's {:#04x}",
                p.rva,
                p.what,
                image_byte(image, p.rva + at),
                p.expect[*at]
            ),
            output::Outcome::Outside => {
                format!("  left alone   {:#x}: {}: outside the image", p.rva, p.what)
            }
            output::Outcome::OtherSiteDiffers => format!(
                "  left alone   {:#x}: {}: another site of the set differs",
                p.rva, p.what
            ),
            output::Outcome::Failed(why) => {
                format!("  failed       {:#x}: {}: {why}", p.rva, p.what)
            }
            output::Outcome::NotTried => format!(
                "  not tried    {:#x}: {}: a write before it failed",
                p.rva, p.what
            ),
        };
        if done {
            println!("{line}");
        } else {
            eprintln!("{line}");
        }
    }
}

/// The image's byte at `rva` (inside it), for the log.
#[cfg(any(windows, target_os = "linux"))]
fn image_byte(image: &victory_loader::LoadedImage, rva: usize) -> u8 {
    // SAFETY: the caller read this byte through the same image a moment ago.
    unsafe { *((image.base() + rva) as *const u8) }
}

/// The title patches of [`victory_game::scale`], each asked for in the
/// environment and all off when it is not set:
/// - `VICTORY_RENDER_SCALE=<scale>` (0.5: the world at half the output's
///   width and height): the internal render scale fixed at that, from 0.2
///   to the title's 2/3 floor (smaller than 0.2 is taken as 0.2, and up to
///   0.667 as 2/3). Above 2/3 it is refused, since it draws more pixels and
///   takes more video memory than today, unless
///   `VICTORY_RENDER_SCALE_ABOVE_FLOOR=1` (still under 1). Unset, the title
///   keeps its dynamic scale, at its 2/3 floor on our host. It changes the
///   scene targets' sizes, so leave it unset for replays and comparisons
///   with captures.
/// - `VICTORY_OWN_UPSCALER=1`: the title's own upscaler on every profile.
/// - `VICTORY_NO_WATCHDOG=1`: the title's main-thread watchdog disarmed, so
///   a main loop that has not reported for 30 s is no longer ended by the
///   title's own write to address 0 (exe+0x23cf683). A real hang then
///   stays a hang: [`say_quieted_stalls`] writes a line every 5 s for as
///   long as it lasts, and nothing but the user or the launcher ends it.
/// - `VICTORY_STREAM_LIMITS=1`: the title's streaming batch ring made 32
///   batches (its own: 16) and a texture job list's caps doubled
///   ([`victory_game::streamer`]); `=ring` or `=caps` raises one of the two
///   alone (any other value but empty and 0: both). [`say_streamer`] then
///   writes the title's own counts every 5 s. `VICTORY_STREAM_WATCH=1`
///   writes that line alone,
///   with nothing patched (the same counts with the title's own limits).
///
/// Only the Series X 1.0.2.1 executable is patched, and each set only when
/// the image holds the bytes it replaces; otherwise it is logged and the
/// image left as it is.
#[cfg(any(windows, target_os = "linux"))]
fn pin_render_scale(image: &victory_loader::LoadedImage, hash: &str) {
    use victory_game::{scale, streamer};
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0");
    let scale_text = std::env::var("VICTORY_RENDER_SCALE")
        .ok()
        .filter(|t| !t.trim().is_empty());
    let own = on("VICTORY_OWN_UPSCALER");
    let no_watchdog = on("VICTORY_NO_WATCHDOG");
    // `ring` or `caps` for one of the two limits; any other value both.
    let stream_limits = std::env::var_os("VICTORY_STREAM_LIMITS")
        .and_then(|v| streamer::Raised::of(&v.to_string_lossy()));
    let mut stream_watch = on("VICTORY_STREAM_WATCH");
    if scale_text.is_none() && !own && !no_watchdog && stream_limits.is_none() && !stream_watch {
        return;
    }
    if !scale::is_1_0_2_1(hash) {
        eprintln!(
            "VICTORY_RENDER_SCALE / VICTORY_OWN_UPSCALER / VICTORY_NO_WATCHDOG / \
             VICTORY_STREAM_LIMITS / VICTORY_STREAM_WATCH ignored: \
             the executable ({}) is not the Series X 1.0.2.1 build ({})",
            &hash[..hash.len().min(16)],
            scale::BUILD_1_0_2_1
        );
        return;
    }
    let mut sets = Vec::new();
    if let Some(text) = scale_text {
        match scale::parse(&text, on("VICTORY_RENDER_SCALE_ABOVE_FLOOR")) {
            Ok(value) => {
                if value > scale::FLOOR {
                    eprintln!(
                        "VICTORY_RENDER_SCALE={text}: above the title's floor of 2/3 \
                         (VICTORY_RENDER_SCALE_ABOVE_FLOOR), more pixels and video memory \
                         than it draws on our host"
                    );
                }
                sets.push((
                    format!("render scale   pinned at {value}"),
                    scale::render_scale(value).to_vec(),
                ));
            }
            Err(why) => eprintln!("VICTORY_RENDER_SCALE ignored: {why}"),
        }
    }
    if own {
        sets.push((
            "upscaler       the title's own on every profile".to_owned(),
            vec![scale::own_upscaler()],
        ));
    }
    if no_watchdog {
        sets.push((
            "watchdog       disarmed (VICTORY_NO_WATCHDOG): a main loop silent for 30 s is \
             not ended by the title; it is said here every 5 s. A lost device or a deadlock \
             now stands, holding its video memory, until something outside ends the run: \
             only for runs under a time limit"
                .to_owned(),
            scale::watchdog().to_vec(),
        ));
    }
    if let Some(raised) = stream_limits {
        sets.push((raised.line(), raised.patches()));
    }
    let size = image.info().size_of_image as usize;
    let read = |rva: usize, len: usize| {
        let end = rva.checked_add(len)?;
        // SAFETY: inside the mapped image (its code section in this build).
        (end <= size).then(|| unsafe {
            std::slice::from_raw_parts((image.base() + rva) as *const u8, len).to_vec()
        })
    };
    for (done, patches) in sets {
        if let Some(p) = scale::mismatch(&patches, read) {
            eprintln!(
                "title patch    not applied ({}): the bytes at {:#x} are not the expected ones; \
                 nothing of that set written",
                p.what, p.rva
            );
            continue;
        }
        let written = patches
            .iter()
            .try_for_each(|p| image.write_bytes(p.rva, &p.new));
        match written {
            Ok(()) => {
                println!("{done}");
                for p in &patches {
                    println!(
                        "  patched      {:#x}: {} ({:02x?} -> {:02x?})",
                        p.rva, p.what, p.expect, p.new
                    );
                }
                if patches == scale::watchdog() {
                    say_quieted_stalls(image.base(), size);
                }
                stream_watch |= stream_limits.is_some_and(|raised| patches == raised.patches());
            }
            Err(e) => eprintln!("title patch    {done}: failed, maybe partly written: {e:#}"),
        }
    }
    if stream_watch {
        if stream_limits.is_none() {
            println!(
                "streamer       watched (VICTORY_STREAM_WATCH): the title's own counts are said \
                 here every 5 s; nothing of it is patched"
            );
        }
        say_streamer(image.base(), size);
    }
}

/// The streamer's line (`VICTORY_STREAM_LIMITS=1` with its patches written,
/// or `VICTORY_STREAM_WATCH=1`): a thread that looks at the title's own
/// counts every 10 ms (the batches its ring was made with and those in
/// flight, a job list's caps) and says every 5 s what it found
/// ([`victory_game::streamer::Watch`]): with the limits raised, a ring of 32
/// with looks that found over 16 in flight, and the doubled caps. It only
/// reads.
#[cfg(any(windows, target_os = "linux"))]
fn say_streamer(base: usize, size: usize) {
    use victory_game::streamer;
    /// The title's field at `at`.
    ///
    /// # Safety
    /// A mapped `T` (a plain integer), aligned, for the whole run.
    unsafe fn peek<T: Copy>(at: usize) -> T {
        // SAFETY: the caller's contract.
        unsafe { (at as *const T).read_volatile() }
    }
    // The last of the fields read below.
    if streamer::CAP_PAGES + 4 > size {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("victory-streamer-watch".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let mut watch = streamer::Watch::default();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(streamer::WATCH_LOOK_MS));
                // SAFETY: inside the mapped image's data (checked above),
                // at the title's own fields of these sizes; only read.
                let state = unsafe {
                    streamer::StreamerState {
                        batches: peek::<u8>(base + streamer::RING_BATCHES),
                        in_flight: peek::<u8>(base + streamer::RING_IN_FLIGHT),
                        caps: [
                            peek::<u32>(base + streamer::CAP_PAGES),
                            peek::<u32>(base + streamer::CAP_CHANGES),
                            peek::<u32>(base + streamer::CAP_NEW),
                        ],
                    }
                };
                if let Some(told) = watch.look(started.elapsed().as_millis() as u64, state) {
                    println!("{told}");
                }
            }
        });
    if let Err(e) = spawned {
        eprintln!("streamer       no thread to say its counts: {e}");
    }
}

/// With the title's watchdog disarmed (`VICTORY_NO_WATCHDOG=1`, its
/// patches written): a thread that keeps the watchdog's count in its place
/// ([`victory_game::scale::Quieted`], from the watchdog's own state in the
/// title's data, read once a second) and says a stall the watchdog would
/// have ended, every 5 s while it lasts and once when it is over. Without
/// it a title that hangs for good would only stand still.
#[cfg(any(windows, target_os = "linux"))]
fn say_quieted_stalls(base: usize, size: usize) {
    use victory_game::scale::{self, Stall};
    /// The title's field at `at`.
    ///
    /// # Safety
    /// A mapped `T` (a plain integer), aligned, for the whole run.
    unsafe fn peek<T: Copy>(at: usize) -> T {
        // SAFETY: the caller's contract.
        unsafe { (at as *const T).read_volatile() }
    }
    // The last of the fields read below.
    if scale::WATCHDOG_ENDED >= size {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("victory-title-watch".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let mut quiet = scale::Quieted::default();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                // SAFETY: inside the mapped image's data (checked above),
                // at the title's own fields of these sizes; only read.
                let state = unsafe {
                    scale::WatchdogState {
                        runs: peek::<u64>(base + scale::WATCHDOG_RUNS) != 0
                            && peek::<u8>(base + scale::WATCHDOG_ENDED) & 1 == 0,
                        held: peek::<u8>(base + scale::WATCHDOG_HELD) & 1 != 0
                            || peek::<u32>(base + scale::WATCHDOG_SCOPES) != 0,
                        beat: peek::<u64>(base + scale::WATCHDOG_BEAT),
                    }
                };
                match quiet.tick(started.elapsed().as_millis() as u64, state) {
                    Some(Stall::Standing { seconds, stalls }) => eprintln!(
                        "watchdog       disarmed: the title's main loop has not reported for \
                         {seconds} s (its own limit is 30 s; stalls past it this run: {stalls})"
                    ),
                    Some(Stall::Over {
                        seconds,
                        stalls,
                        why,
                    }) => eprintln!(
                        "watchdog       disarmed: after {seconds} s without a report, {why} \
                         (stalls past the title's 30 s limit this run: {stalls})"
                    ),
                    None => {}
                }
            }
        });
    if let Err(e) = spawned {
        eprintln!("watchdog       disarmed, and no thread to say its stalls: {e}");
    }
}

/// `VICTORY_GLASS_SSR=1` (off unless set): the title's reflection pre-pass
/// for see-through surfaces becomes the one that marches on screen
/// ([`victory_game::glass`]: one byte of the pass block, 0x05 -> 0x07).
/// Only the Series X 1.0.2.1 executable is patched, and only when the
/// image holds the block's sixteen bytes; otherwise a line says why and the
/// image is left as it is. The 5 s "glass reflections" line of the log
/// counts the pre-pass's dispatches of either kind.
#[cfg(any(windows, target_os = "linux"))]
fn glass_marches(image: &victory_loader::LoadedImage, hash: &str) {
    use victory_game::{glass, scale};
    let value = std::env::var("VICTORY_GLASS_SSR").ok();
    match glass::asked(value.as_deref()) {
        Ok(true) => {}
        Ok(false) => return,
        Err(bad) => {
            eprintln!("VICTORY_GLASS_SSR ignored: {bad:?} is not 1, on, 0 or off");
            return;
        }
    }
    if !scale::is_1_0_2_1(hash) {
        eprintln!(
            "VICTORY_GLASS_SSR ignored: the executable ({}) is not the Series X 1.0.2.1 build ({})",
            &hash[..hash.len().min(16)],
            scale::BUILD_1_0_2_1
        );
        return;
    }
    let patch = [glass::march()];
    let size = image.info().size_of_image as usize;
    let read = |rva: usize, len: usize| {
        let end = rva.checked_add(len)?;
        // SAFETY: inside the mapped image (its code section in this build).
        (end <= size).then(|| unsafe {
            std::slice::from_raw_parts((image.base() + rva) as *const u8, len).to_vec()
        })
    };
    let [p] = &patch;
    if scale::mismatch(&patch, read).is_some() {
        eprintln!(
            "glass reflections NOT changed (VICTORY_GLASS_SSR): the bytes at {:#x} are {:02x?}, the \
             build's {:02x?}; nothing written",
            p.rva,
            read(p.rva, p.expect.len()).unwrap_or_default(),
            p.expect
        );
        return;
    }
    // The one byte that differs (the test's immediate).
    let at = (0..p.new.len())
        .find(|&at| p.new[at] != p.expect[at])
        .unwrap_or(0);
    match image.write_bytes(p.rva + at, &p.new[at..=at]) {
        Ok(()) => println!(
            "glass reflections  the see-through pre-pass marches on screen (VICTORY_GLASS_SSR=1)\n  \
             patched      {:#x}: {} ({:#04x} -> {:#04x})",
            p.rva + at,
            p.what,
            p.expect[at],
            p.new[at]
        ),
        Err(e) => eprintln!("glass reflections NOT changed (VICTORY_GLASS_SSR): {e:#}"),
    }
}

/// The RVA `find` returns in the first image section whose access bits
/// (read, write, execute) are exactly `access`.
#[cfg(any(windows, target_os = "linux"))]
fn find_in_sections(
    image: &victory_loader::LoadedImage,
    access: u32,
    find: impl Fn(&[u8]) -> Option<usize>,
) -> Option<usize> {
    image.info().sections.iter().find_map(|s| {
        if s.characteristics & 0xe000_0000 != access {
            return None;
        }
        let len = s.virtual_size.min(s.file_size) as usize;
        // SAFETY: a mapped, readable section of the image.
        let data = unsafe {
            std::slice::from_raw_parts((image.base() + s.rva as usize) as *const u8, len)
        };
        find(data).map(|at| s.rva as usize + at)
    })
}

/// DLLs the host or our runtime provide are never taken from the title.
/// On Linux there is no host DLL: what the title ships (`vcruntime140`,
/// `msvcp140`, ...) is mapped unless our runtime serves it.
#[cfg(any(windows, target_os = "linux"))]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    let host_dll = cfg!(windows) && host.allows(dll);
    !host_dll && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(any(windows, target_os = "linux"))]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(any(windows, target_os = "linux"))]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // The Bink thunks for these DLLs too (`VICTORY_SKIP_BINK`).
                let resolver = victory_hle::modules::bink::BinkSkipper(&resolver);
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(any(windows, target_os = "linux"))]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(any(windows, target_os = "linux"))]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    /// With `VICTORY_GAME_DIR` (the dump): its executable, when it is the
    /// 1.0.2.1 build, holds on file the sixteen bytes `VICTORY_GLASS_SSR`'s
    /// patch expects (`victory_game::glass`), in its code section. Skipped
    /// without the dump or with another build.
    #[test]
    fn the_dumps_executable_holds_the_glass_block() {
        use victory_game::{glass, scale};
        let Some(dir) = std::env::var_os("VICTORY_GAME_DIR").filter(|d| !d.is_empty()) else {
            eprintln!("VICTORY_GAME_DIR names no dump; skipped");
            return;
        };
        let exe = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("game_scarlett_master.exe"))
            });
        let Some(exe) = exe else {
            eprintln!("no game_scarlett_master.exe in VICTORY_GAME_DIR; skipped");
            return;
        };
        let data = std::fs::read(&exe).unwrap();
        let hash = blake3::hash(&data).to_hex();
        if !scale::is_1_0_2_1(&hash) {
            eprintln!("the dump's executable ({hash}) is not the 1.0.2.1 build; skipped");
            return;
        }
        let info = victory_pe::ImageInfo::parse(&data).unwrap();
        let p = glass::march();
        let section = info
            .sections
            .iter()
            .find(|s| (s.rva as usize..(s.rva + s.virtual_size) as usize).contains(&p.rva))
            .expect("the block is in a section");
        // Code: executable and readable, not writable.
        assert_eq!(
            section.characteristics & 0xe000_0000,
            0x6000_0000,
            "{}",
            section.name
        );
        let at = info
            .rva_to_file_offset(p.rva as u32)
            .expect("the block is on file") as usize;
        let on_file = &data[at..at + p.expect.len()];
        assert_eq!(on_file, p.expect, "at {:#x} (file offset {at:#x})", p.rva);
        eprintln!(
            "build {} holds {:02x?} at {:#x} (file offset {at:#x}, {})",
            &hash[..16],
            on_file,
            p.rva,
            section.name.trim_end_matches('\0')
        );
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Option<Console>) -> Result<()> {
    anyhow::bail!("running titles requires Windows or Linux")
}
