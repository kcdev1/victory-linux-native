use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn add(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn add_path(hash: &mut blake3::Hasher, path: &Path) {
    if path.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)
            .expect("read shader source directory")
            .map(|entry| entry.expect("read shader source entry").path())
            .collect();
        entries.sort();
        for entry in entries {
            add_path(hash, &entry);
        }
    } else {
        add(hash, path.as_os_str().as_encoded_bytes());
        add(hash, &fs::read(path).expect("read shader fingerprint input"));
    }
}

fn main() {
    let mut hash = blake3::Hasher::new();
    for path in ["build.rs", "src", "Cargo.toml", "../../Cargo.toml", "../../Cargo.lock"] {
        println!("cargo:rerun-if-changed={path}");
        add_path(&mut hash, Path::new(path));
    }
    let rustc = PathBuf::from(env::var_os("RUSTC").expect("Cargo rustc"));
    let version = Command::new(rustc).arg("-vV").output().expect("query rustc version");
    assert!(version.status.success(), "rustc version query failed");
    add(&mut hash, &version.stdout);
    for name in [
        "TARGET",
        "OPT_LEVEL",
        "DEBUG",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_FEATURE_DIAGNOSTICS",
        "CARGO_FEATURE_HOST",
    ] {
        add(&mut hash, env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_BUILD={}", hash.finalize().to_hex());
}
