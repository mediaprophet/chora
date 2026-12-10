// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Standalone `compat-tab-helper` child process binary (`#![forbid(unsafe_code)]`).
//!
//! Connects `os-sandbox::ChildSandboxBootstrap` (re-validating `validate_sandbox_request`
//! and entering the OS sandbox), connects `ipc-broker::IpcOneShotBroker`, and runs
//! `CompatWorkerSession` over `CHOR` v1 pipes.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use browser_abi::ipc::{ExecutionProfile, RouteStamp};
use compat_tab_helper::driver::HeadlessCompatDriver;
use compat_tab_helper::supervisor::decode_nonce_hex;
use compat_tab_helper::worker::{CompatWorkerConfig, CompatWorkerSession};
use ipc_broker::transport::IpcOneShotBroker;
use os_sandbox::{CHILD_PROCESS_ARG, ChildSandboxBootstrap, platform_supports_sandbox};

struct CliArgs {
    bootstrap_token: String,
    ipc_server: String,
    stamp: RouteStamp,
    expected_profile: ExecutionProfile,
}

fn parse_args(raw: &[String]) -> Result<CliArgs, String> {
    let mut bootstrap_token: Option<String> = None;
    let mut ipc_server: Option<String> = None;
    let mut session_hex: Option<String> = None;
    let mut view: u64 = 1;
    let mut generation: u64 = 1;
    let mut document: u64 = 1;
    let mut viewport: u64 = 1;
    let mut expected_profile = ExecutionProfile::RequireSandbox;

    let mut i = 1usize;
    while i < raw.len() {
        let key = raw[i].as_str();
        let val = raw
            .get(i + 1)
            .ok_or_else(|| format!("missing value for argument {key}"))?;
        match key {
            CHILD_PROCESS_ARG => bootstrap_token = Some(val.clone()),
            "--ipc-server" => ipc_server = Some(val.clone()),
            "--session-hex" => session_hex = Some(val.clone()),
            "--view" => view = val.parse().map_err(|e| format!("invalid --view: {e}"))?,
            "--generation" => {
                generation = val
                    .parse()
                    .map_err(|e| format!("invalid --generation: {e}"))?
            }
            "--document" => {
                document = val
                    .parse()
                    .map_err(|e| format!("invalid --document: {e}"))?
            }
            "--viewport" => {
                viewport = val
                    .parse()
                    .map_err(|e| format!("invalid --viewport: {e}"))?
            }
            "--profile" => {
                expected_profile = match val.as_str() {
                    "trusted" => ExecutionProfile::TrustedEmbedding,
                    "sandbox" => ExecutionProfile::RequireSandbox,
                    other => return Err(format!("invalid --profile '{other}'")),
                };
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 2;
    }

    let token = bootstrap_token.ok_or("missing --content-process")?;
    let server = ipc_server.ok_or("missing --ipc-server")?;
    let session = decode_nonce_hex(&session_hex.ok_or("missing --session-hex")?)?;
    Ok(CliArgs {
        bootstrap_token: token,
        ipc_server: server,
        stamp: RouteStamp {
            session,
            view,
            generation,
            document,
            viewport,
        },
        expected_profile,
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let parsed = parse_args(&args)?;

    // Re-validate sandbox policy and enter OS sandbox BEFORE processing any IPC messages.
    let unpriv_cfg = ChildSandboxBootstrap::child_connect_and_enter(&parsed.bootstrap_token, true)
        .map_err(|e| format!("sandbox bootstrap failed: {e}"))?;

    let mut endpoint = IpcOneShotBroker::connect_worker(&parsed.ipc_server, parsed.stamp.session)
        .map_err(|e| format!("ipc broker connect failed: {e}"))?;

    let worker_cfg = CompatWorkerConfig {
        sandbox: unpriv_cfg.sandbox,
        multiprocess: unpriv_cfg.multiprocess,
        multiprocess_compiled: true,
        platform_supported: platform_supports_sandbox(),
        expected_profile: parsed.expected_profile,
        initial_stamp: parsed.stamp,
    };
    let mut session = CompatWorkerSession::new(worker_cfg, HeadlessCompatDriver::new())
        .map_err(|e| format!("worker startup failed: {e}"))?;
    session
        .run_on_broker(&mut endpoint)
        .map_err(|e| format!("worker loop failed: {e}"))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("compat-tab-helper: {err}");
            ExitCode::FAILURE
        }
    }
}
