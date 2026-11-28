//! `victory prebuild --check`: whether the recipes past runs recorded
//! (`victory_gpu::pipeline`'s recipe files) give their host pipelines,
//! checked without the GPU, before a prebuild spends GPU time on them
//! (tools/pipeline-prebuild-plan-2026-11-26.md, stage 3).

use std::path::PathBuf;

use anyhow::Result;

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
