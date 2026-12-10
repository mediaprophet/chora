#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use webidl_codegen::{CodegenConfig, generate_from_files};

fn main() {
    if let Err(err) = run() {
        eprintln!("webidl-codegen error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut cfg = CodegenConfig::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" | "--output" => {
                let path = args.next().ok_or("missing path after --output")?;
                output = Some(PathBuf::from(path));
            }
            "--crate-import" => {
                cfg.crate_import = args
                    .next()
                    .ok_or("missing identifier after --crate-import")?;
            }
            "--gc-tag-start" => {
                let raw = args.next().ok_or("missing u16 after --gc-tag-start")?;
                cfg.gc_tag_start = raw.parse()?;
            }
            "--no-v8" => {
                cfg.emit_v8_bindings = false;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: webidl-codegen [--output <file.rs>] [--crate-import <crate>] [--gc-tag-start <u16>] [--no-v8] <input.webidl>..."
                );
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {other}").into());
            }
            path => inputs.push(PathBuf::from(path)),
        }
    }

    if inputs.is_empty() {
        return Err("at least one WebIDL input file is required".into());
    }

    let path_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
    let bundle = generate_from_files(&path_refs, &cfg)?;

    match output {
        Some(out_path) => {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out_path, &bundle.rust_source)?;
        }
        None => {
            print!("{}", bundle.rust_source);
        }
    }

    Ok(())
}
