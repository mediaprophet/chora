// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Default-deny OS sandbox profile builders and Seatbelt SBPL generator (Spec 06 §2).

use crate::SandboxError;
use browser_abi::sandbox::SandboxProfileSpec;

/// Builds a content-process `SandboxProfileSpec` matching Spec 06 §2.1-2.2.
pub fn content_process_profile(
    access_files: Vec<String>,
    access_dirs: Vec<String>,
) -> SandboxProfileSpec {
    SandboxProfileSpec {
        sandbox_access_files: access_files,
        sandbox_access_dirs: access_dirs,
        allow_urandom_read: true,
        allow_font_server_lookup: true,
    }
}

/// Builds a stricter ServiceWorker `SandboxProfileSpec` (no font server lookup).
pub fn service_worker_profile(
    access_files: Vec<String>,
    access_dirs: Vec<String>,
) -> SandboxProfileSpec {
    SandboxProfileSpec {
        sandbox_access_files: access_files,
        sandbox_access_dirs: access_dirs,
        allow_urandom_read: true,
        allow_font_server_lookup: false,
    }
}

/// Validates all explicit path allowances fail-closed (no empty strings, NUL bytes,
/// or control characters).
pub fn validate_profile_paths(profile: &SandboxProfileSpec) -> Result<(), SandboxError> {
    for path in profile
        .sandbox_access_files
        .iter()
        .chain(profile.sandbox_access_dirs.iter())
    {
        if path.is_empty() {
            return Err(SandboxError::InvalidProfile(
                "sandbox access path must not be empty".to_string(),
            ));
        }
        if path.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r') {
            return Err(SandboxError::InvalidProfile(
                "sandbox access path contains forbidden NUL or newline byte".to_string(),
            ));
        }
    }
    Ok(())
}

fn escape_sbpl_literal(path: &str) -> Result<String, SandboxError> {
    if path.contains('"') || path.contains('\\') {
        return Err(SandboxError::InvalidProfile(
            "SBPL path contains forbidden quote or backslash".to_string(),
        ));
    }
    Ok(path.to_string())
}

/// Generates a default-deny macOS Seatbelt SBPL policy strictly matching Spec 06 §2.1.
pub fn generate_seatbelt_sbpl(profile: &SandboxProfileSpec) -> Result<String, SandboxError> {
    validate_profile_paths(profile)?;
    let mut sbpl = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow system-info)\n\
         (allow file-read-metadata\n\
           (literal \"/\")\n\
           (literal \"/Library\")\n\
           (literal \"/System\")\n\
           (literal \"/etc\"))\n\
         (allow file-read*\n\
           (subpath \"/Library/Fonts\")\n\
           (subpath \"/System/Library/Fonts\")\n\
           (subpath \"/System/Library/Frameworks/ApplicationServices.framework\")\n\
           (subpath \"/System/Library/Frameworks/CoreGraphics.framework\"))\n",
    );

    if profile.allow_urandom_read {
        sbpl.push_str("(allow file-read* (literal \"/dev/urandom\"))\n");
    }
    if profile.allow_font_server_lookup {
        sbpl.push_str("(allow mach-lookup (global-name \"com.apple.FontServer\"))\n");
    }
    for file in &profile.sandbox_access_files {
        let lit = escape_sbpl_literal(file)?;
        sbpl.push_str(&format!("(allow file-read* (literal \"{lit}\"))\n"));
    }
    for dir in &profile.sandbox_access_dirs {
        let sub = escape_sbpl_literal(dir)?;
        sbpl.push_str(&format!("(allow file-read* (subpath \"{sub}\"))\n"));
    }
    Ok(sbpl)
}
