//! A census of what the translator emits for a folder of title containers
//! (as `VICTORY_SHADER_SAVE` writes them, one file each): one line per
//! file, its name and the BLAKE3 of the DXIL emitted (or the error), for
//! comparing two builds or two settings of a switch byte for byte.
//!
//! `VICTORY_CENSUS_DIR=<folder>` and `VICTORY_CENSUS_OUT=<file>`; else
//! skipped. `VICTORY_CENSUS_EVERY=<n>` takes every n-th file (sorted by
//! name, default 1) and `VICTORY_CENSUS_ALSO=<name,...>` adds files by
//! name. Translated as for the RTX 3080 here: waves of at most 32 lanes,
//! no view heap limit. Run it alone (the host wave is process-wide).

use std::path::PathBuf;

#[test]
fn census_of_emitted_hashes() {
    let (Some(dir), Some(out)) = (std::env::var_os("VICTORY_CENSUS_DIR"), std::env::var_os("VICTORY_CENSUS_OUT"))
    else {
        eprintln!("VICTORY_CENSUS_DIR or VICTORY_CENSUS_OUT not set; skipped");
        return;
    };
    let every: usize = std::env::var("VICTORY_CENSUS_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let also: Vec<String> = std::env::var("VICTORY_CENSUS_ALSO")
        .map(|v| v.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let picked: Vec<PathBuf> = files
        .iter()
        .enumerate()
        .filter(|(n, p)| {
            n % every == 0 || p.file_name().and_then(|f| f.to_str()).is_some_and(|f| also.iter().any(|a| f.starts_with(a.as_str())))
        })
        .map(|(_, p)| p.clone())
        .collect();
    super::set_host_max_wave(32);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                loop {
                    let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(path) = picked.get(n) else { break };
                    let name = path.file_name().unwrap().to_string_lossy().into_owned();
                    let line = match std::fs::read(path) {
                        Ok(bytes) => match super::translate(&bytes) {
                            Ok(host) => format!("{name} {}", &blake3::hash(&host.dxil).to_hex()[..32]),
                            Err(e) => format!("{name} ERR {e}"),
                        },
                        Err(e) => format!("{name} UNREAD {e}"),
                    };
                    lines.lock().unwrap().push(line);
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let translated = lines.iter().filter(|l| !l.contains(" ERR ") && !l.contains(" UNREAD ")).count();
    eprintln!("census: {} files, {translated} translated", lines.len());
    std::fs::write(out, lines.join("\n") + "\n").unwrap();
}
