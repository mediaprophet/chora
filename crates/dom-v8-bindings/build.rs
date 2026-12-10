use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use webidl_codegen::{CodegenConfig, generate_from_files};

fn collect_sorted_webidl(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to read WebIDL directory {}: {err}", dir.display()))
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            let ext = path.extension()?.to_str()?;
            if path.is_file() && (ext == "webidl" || ext == "bs") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    files
}

fn compile_bundle(dir_rel: &str, out_file: &str, gc_tag_start: u16, out_dir: &Path) {
    let dir = Path::new(dir_rel);
    println!("cargo:rerun-if-changed={dir_rel}");

    let files = collect_sorted_webidl(dir);
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }

    let refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    let cfg = CodegenConfig {
        crate_import: "browser_abi".to_string(),
        gc_tag_start,
        emit_v8_bindings: true,
    };
    let bundle = generate_from_files(&refs, &cfg).unwrap_or_else(|err| {
        panic!("webidl-codegen failed for bundle `{dir_rel}`: {err}");
    });

    let dest = out_dir.join(out_file);
    let sanitized = bundle
        .rust_source
        .replacen("#![allow(clippy::all, dead_code)]", "", 1);
    fs::write(&dest, sanitized).unwrap_or_else(|err| {
        panic!("failed to write {}: {err}", dest.display());
    });
}

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    compile_bundle("webidl/core", "core_webidl.rs", 100, &out_dir);
    compile_bundle(
        "webidl/graphics_host",
        "graphics_host_webidl.rs",
        1000,
        &out_dir,
    );
}
