//! `victory prebuild --check`: whether the recipes past runs recorded
//! (`victory_gpu::pipeline`'s recipe files) give their host pipelines,
//! checked without the GPU, before a prebuild spends GPU time on them
//! (tools/pipeline-prebuild-plan-2026-11-26.md, stage 3).
//!
//! `victory prebuild --make <exe>`: those host pipelines made on the card,
//! as a title run's `VICTORY_PREBUILD=wait` prebuild makes them, and then
//! the process ends: the title is never loaded.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::Console;

/// Makes the host pipelines of the recipes recorded for the title build
/// `exe` (only read, for its key: never loaded), on the console model
/// `console` (else `VICTORY_CONSOLE`), as a title run does before the
/// title starts (`victory_gpu::pipeline::prebuild_only`): the configured
/// cache, the environment's switches, the host device, the library saved
/// at the end. `window`: the progress in a window too (`--window`; drawn
/// with clears into the swap chain's back buffer only). Ends the process:
/// 0 when every pipeline was made (some may be refused), 2 when
/// `VICTORY_PREBUILD_LIMIT_S` left some unmade, 1 when nothing was made.
pub fn make(exe: &Path, console: Option<Console>, window: bool) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let hash = crate::run::title_hash(&original);
    drop(original);
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    victory_hle::console::set(crate::run::console_model(console));
    println!("console        {}", victory_hle::console::current().name());
    let code = match victory_hle::modules::d3d12x::prebuild_pipelines_only(&hash, window) {
        Ok(made) => {
            println!(
                "prebuild only  {} of {} pipelines made in {:.1} s ({} refused, {} not made); the title was not started",
                made.made, made.pipelines, made.seconds, made.refused, made.left
            );
            if made.left > 0 { 2 } else { 0 }
        }
        Err(why) => {
            eprintln!("Error: {why}");
            1
        }
    };
    victory_gpu::pipeline::end_prebuild_only(code)
}

/// Checks the recipe files `recipes` (default: every one in the cache's
/// `pipelines` folder) against the cache folder `cache` (default: the
/// configured one): `shaders` for the translations, `pipelines` for the
/// containers and the early list. Translations are looked up as this
/// build keys them, for the device the shader cache's key file names, or
/// with `as_key_file` as the runtime that wrote that file keys them (its
/// translator build or version, under this build's key layout). Nothing
/// is written and no device is opened. `list`: each recipe not described
/// is named.
pub fn check(recipes: Vec<PathBuf>, cache: Option<PathBuf>, as_key_file: bool, list: bool) -> Result<()> {
    use victory_gpu::shader_cache::{self as sc, KeyFile, Lookup};
    let cache = match cache {
        Some(dir) => dir,
        None => victory_core::Config::load()?.cache_dir,
    };
    let (shaders, pipelines) = (cache.join("shaders"), cache.join("pipelines"));
    let recipes = if recipes.is_empty() {
        victory_gpu::pipeline::recipe_files(&pipelines)
    } else {
        recipes
    };
    anyhow::ensure!(
        !recipes.is_empty(),
        "no recipe file (recipes-*.bin) in {}: a run records them (VICTORY_PREBUILD_RECORD)",
        pipelines.display()
    );
    let Some(file) = KeyFile::read(&shaders)? else {
        anyhow::bail!(
            "no {} in {}: the runtime writes it at its first translation, and the device \
             limits the translations are keyed on come from it",
            sc::KEY_FILE,
            shaders.display()
        );
    };
    let here = KeyFile::current(file.device);
    println!("cache        {}", cache.display());
    println!(
        "device       host_max_wave {} view_heap_limit {} (from {})",
        file.device.host_max_wave,
        file.device.view_heap_limit,
        shaders.join(sc::KEY_FILE).display()
    );
    let runtime = if as_key_file {
        println!(
            "translator   the key file's: {} {} version {} (this build: {})",
            file.mode, file.build, file.version, here.build
        );
        Some(&file)
    } else {
        println!("translator   this build's: {} {} version {}", here.mode, here.build, here.version);
        if (file.mode.as_str(), file.build.as_str()) != (here.mode.as_str(), here.build.as_str()) {
            println!(
                "note: the key file was written by another runtime ({} {} version {}); \
                 --as-key-file looks translations up as it",
                file.mode, file.build, file.version
            );
        }
        None
    };
    for (name, theirs, mine) in file.differences(&here) {
        println!(
            "note: {name} is {} for the runtime, {} here: translations are looked up for this \
             environment",
            theirs.as_deref().unwrap_or("(unset)"),
            mine.as_deref().unwrap_or("(unset)")
        );
    }
    let lookup = Lookup::open(&shaders, file.device, runtime)?;
    for path in &recipes {
        println!();
        println!("recipe file  {}", path.display());
        let started = std::time::Instant::now();
        let check = victory_gpu::pipeline::check_recipes(path, &pipelines, &lookup, list)?;
        print!("{check}");
        println!("took         {:.1} s", started.elapsed().as_secs_f64());
    }
    Ok(())
}
