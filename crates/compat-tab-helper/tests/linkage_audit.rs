// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Automated zero-linkage, Two-Room Spec Wall, and `#![forbid(unsafe_code)]` audit tests (`ATP-12A-7`).

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    // crates/compat-tab-helper/tests/linkage_audit.rs -> crates/compat-tab-helper -> crates -> repo_root
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

const BANNED_CORE_DEPS: &[&str] = &[
    "compat-tab-helper",
    "aether-desktop",
    "wry",
    "tao",
    "webkit2gtk",
    "option-ext",
    "ring",
    "\"num\"",
    "num =",
    "mozjs",
    "stylo",
    "webrender",
];

#[test]
fn core_crates_never_depend_on_compat_helper_webview_mpl_or_banned_crypto() {
    let root = repo_root();
    let core_crates = [
        "protocol-router",
        "qualia-web-bridge",
        "net-http3",
        "web-security-policy",
        "host-keystore",
        "storage-redb",
        "ipc-broker",
        "os-sandbox",
        "browser-abi",
        "host-capabilities",
    ];

    for crate_name in core_crates {
        let manifest_path = root.join("crates").join(crate_name).join("Cargo.toml");
        let manifest = fs::read_to_string(&manifest_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", manifest_path.display()));
        for banned in BANNED_CORE_DEPS {
            assert!(
                !manifest.contains(banned),
                "core crate {crate_name} Cargo.toml must NEVER reference '{banned}'"
            );
        }
    }

    // Even compat-tab-helper (the workspace member) must NEVER depend on OS-WebView / MPL crates.
    let helper_manifest =
        fs::read_to_string(root.join("crates/compat-tab-helper/Cargo.toml")).unwrap();
    for banned in [
        "aether-desktop",
        "wry",
        "tao",
        "webkit2gtk",
        "option-ext",
        "ring",
        "\"num\"",
        "num =",
    ] {
        assert!(
            !helper_manifest.contains(banned),
            "workspace crate compat-tab-helper must NEVER depend on '{banned}'"
        );
    }

    // Verify os-webview-bin declares its own standalone [workspace] isolation table.
    let os_webview_manifest =
        fs::read_to_string(root.join("crates/compat-tab-helper/os-webview-bin/Cargo.toml"))
            .unwrap();
    assert!(
        os_webview_manifest
            .lines()
            .any(|l| l.trim() == "[workspace]"),
        "os-webview-bin/Cargo.toml must declare standalone [workspace]"
    );
}

#[test]
fn forbid_unsafe_code_is_present_at_crate_roots_and_no_chora_paths_exist() {
    let root = repo_root();
    let roots = [
        "crates/protocol-router/src/lib.rs",
        "crates/compat-tab-helper/src/lib.rs",
        "crates/compat-tab-helper/src/main.rs",
        "crates/qualia-web-bridge/src/lib.rs",
    ];

    for rel in roots {
        let src = fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        assert!(
            src.contains("#![forbid(unsafe_code)]"),
            "{rel} must contain #![forbid(unsafe_code)]"
        );
    }

    // Verify zero references to C:\github\chora in WP-12 owned source files
    for dir in ["crates/protocol-router/src", "crates/compat-tab-helper/src"] {
        for entry in fs::read_dir(root.join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = fs::read_to_string(&path).unwrap().to_ascii_lowercase();
                assert!(
                    !text.contains("github\\chora") && !text.contains("github/chora"),
                    "Two-Room violation: {} references chora path",
                    path.display()
                );
            }
        }
    }
}

#[test]
fn resolved_cargo_dependency_graphs_contain_zero_banned_packages() {
    let root = repo_root();
    let banned_pkgs = [
        "compat-tab-helper",
        "aether-desktop",
        "wry",
        "tao",
        "webkit2gtk",
        "option-ext",
        "ring",
        "num",
        "mozjs",
        "stylo",
        "webrender",
    ];

    for (manifest_rel, pkg_name) in [
        ("crates/protocol-router/Cargo.toml", "protocol-router"),
        ("crates/compat-tab-helper/Cargo.toml", "compat-tab-helper"),
    ] {
        let manifest_path = root.join(manifest_rel);
        for banned in banned_pkgs {
            if banned == pkg_name {
                continue;
            }
            let output = std::process::Command::new("cargo")
                .args(["tree", "--manifest-path"])
                .arg(&manifest_path)
                .args(["-p", pkg_name, "-i", banned])
                .output()
                .expect("invoke cargo tree");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                stdout.trim().is_empty(),
                "{pkg_name} resolved dependency graph MUST NOT contain banned package '{banned}':\n{stdout}"
            );
        }
    }
}
