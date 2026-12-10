// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Fail-closed OS process sandboxing for the clean-room browser (`WP-8`).
//!
//! All admission policy (`validate_sandbox_request`), profile construction,
//! owned-handle boundary fences, and IPC bootstrap handshakes are 100% safe Rust.
//! `unsafe` is strictly isolated inside platform backend modules
//! (`windows.rs`, `linux.rs`, `macos.rs`) with per-call `// SAFETY:` invariants.

#![deny(unsafe_code)]

pub mod admission;
pub mod owned_handle;
pub mod profile;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::time::Duration;
use thiserror::Error;

pub use admission::{
    CHILD_PROCESS_ARG, ChildBootstrapAck, ChildBootstrapPacket, ChildSandboxBootstrap,
    ContentProcessRole, UnprivilegedContentConfig, policy_error_to_io,
};
pub use browser_abi::sandbox::{SandboxPolicyError, SandboxProfileSpec, validate_sandbox_request};
pub use owned_handle::{OwnedStartupSlot, StartupBoundaryError, startup_panic_fence};
pub use profile::{
    content_process_profile, generate_seatbelt_sbpl, service_worker_profile, validate_profile_paths,
};

#[cfg(windows)]
pub use windows::{WindowsSandboxProcess, spawn_sandboxed_child};

/// Resource limits applied to a sandboxed child process when supported by the OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxResourceLimits {
    pub memory_limit_bytes: usize,
    pub max_active_processes: u32,
    pub restrict_ui: bool,
}

impl Default for SandboxResourceLimits {
    fn default() -> Self {
        Self {
            memory_limit_bytes: 512 * 1024 * 1024,
            max_active_processes: 1,
            restrict_ui: true,
        }
    }
}

/// Errors emitted by `os-sandbox` admission, profile validation, or OS enforcement.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error(transparent)]
    Policy(#[from] SandboxPolicyError),
    #[error("invalid sandbox profile: {0}")]
    InvalidProfile(String),
    #[error("sandbox bootstrap IPC failed: {0}")]
    Ipc(String),
    #[error("OS sandbox enforcement failed: {0}")]
    OsEnforcement(String),
    #[error("sandboxed child spawn failed: {0}")]
    Spawn(#[from] std::io::Error),
}

/// Returns `true` when this target OS has a qualified clean-room sandbox backend.
pub const fn platform_supports_sandbox() -> bool {
    cfg!(any(windows, target_os = "linux", target_os = "macos"))
}

/// Legacy `gaol`-era platform support predicate from Spec 06 §1.2.
pub const fn legacy_platform_supports_content_sandbox() -> bool {
    cfg!(all(
        not(target_os = "windows"),
        not(target_os = "ios"),
        not(target_os = "android"),
        not(target_env = "ohos"),
        not(target_arch = "arm"),
        not(target_arch = "aarch64"),
        not(target_arch = "riscv32"),
        not(target_arch = "riscv64"),
    ))
}

/// Enters the OS sandbox for the *current* process according to `profile`.
///
/// Fails closed if `profile` contains invalid paths or if the platform lacks a
/// qualified sandbox backend or enforcement fails.
pub fn enter_sandbox(profile: &SandboxProfileSpec) -> Result<(), SandboxError> {
    validate_profile_paths(profile)?;

    #[cfg(windows)]
    {
        windows::enter_current_process_sandbox(profile, SandboxResourceLimits::default())
    }
    #[cfg(target_os = "linux")]
    {
        linux::enter_current_process_sandbox(profile)
    }
    #[cfg(target_os = "macos")]
    {
        macos::enter_current_process_sandbox(profile)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = profile;
        Err(SandboxError::Policy(
            SandboxPolicyError::PlatformUnsupported,
        ))
    }
}

/// Specification for launching a sandboxed child executable.
#[derive(Clone, Debug)]
pub struct SandboxedSpawnConfig {
    pub executable: PathBuf,
    pub args: Vec<OsString>,
    pub env: Vec<(OsString, OsString)>,
    pub profile: SandboxProfileSpec,
    pub limits: SandboxResourceLimits,
    pub app_container_name: String,
}

/// Handle to a running sandboxed child process.
///
/// Dropping this handle terminates the child cleanly (via Win32 `KILL_ON_JOB_CLOSE`
/// on Windows or `Child::kill` + `wait` on Unix).
pub struct SandboxedChild {
    #[cfg(windows)]
    inner: windows::WindowsSandboxProcess,
    #[cfg(not(windows))]
    inner: std::process::Child,
}

impl SandboxedChild {
    /// Waits up to `timeout` for the child to exit.
    pub fn wait_with_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<ExitStatus>, SandboxError> {
        #[cfg(windows)]
        {
            self.inner.wait_with_timeout(timeout)
        }
        #[cfg(not(windows))]
        {
            let start = std::time::Instant::now();
            loop {
                if let Some(status) = self.inner.try_wait()? {
                    return Ok(Some(status));
                }
                if start.elapsed() >= timeout {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    /// Returns the OS process identifier of the sandboxed child.
    pub fn pid(&self) -> u32 {
        #[cfg(windows)]
        {
            self.inner.pid()
        }
        #[cfg(not(windows))]
        {
            self.inner.id()
        }
    }

    /// Terminates the sandboxed child immediately.
    pub fn kill(&mut self) -> Result<(), SandboxError> {
        #[cfg(windows)]
        {
            self.inner.terminate(1)
        }
        #[cfg(not(windows))]
        {
            self.inner.kill()?;
            let _ = self.inner.wait();
            Ok(())
        }
    }
}

#[cfg(not(windows))]
impl Drop for SandboxedChild {
    fn drop(&mut self) {
        let _ = self.inner.kill();
        let _ = self.inner.wait();
    }
}

/// Validates policy fail-closed and launches a sandboxed child process.
///
/// Always validates `validate_sandbox_request` BEFORE touching OS handles or spawning.
pub fn spawn_sandboxed_process(
    sandbox: bool,
    multiprocess: bool,
    multiprocess_compiled: bool,
    spawn_cfg: &SandboxedSpawnConfig,
) -> Result<SandboxedChild, SandboxError> {
    validate_sandbox_request(
        sandbox,
        multiprocess,
        multiprocess_compiled,
        platform_supports_sandbox(),
    )?;
    validate_profile_paths(&spawn_cfg.profile)?;

    #[cfg(windows)]
    {
        if sandbox {
            let proc = windows::spawn_sandboxed_child(spawn_cfg)?;
            Ok(SandboxedChild { inner: proc })
        } else {
            let proc = windows::spawn_unsandboxed_job_child(spawn_cfg)?;
            Ok(SandboxedChild { inner: proc })
        }
    }
    #[cfg(target_os = "linux")]
    {
        let _ = sandbox;
        let mut cmd = std::process::Command::new(&spawn_cfg.executable);
        cmd.args(&spawn_cfg.args);
        for (k, v) in &spawn_cfg.env {
            cmd.env(k, v);
        }
        let child = cmd.spawn()?;
        Ok(SandboxedChild { inner: child })
    }
    #[cfg(target_os = "macos")]
    {
        let _ = sandbox;
        let mut cmd = std::process::Command::new(&spawn_cfg.executable);
        cmd.args(&spawn_cfg.args);
        for (k, v) in &spawn_cfg.env {
            cmd.env(k, v);
        }
        let child = cmd.spawn()?;
        Ok(SandboxedChild { inner: child })
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        if sandbox {
            return Err(SandboxError::Policy(
                SandboxPolicyError::PlatformUnsupported,
            ));
        }
        let mut cmd = std::process::Command::new(&spawn_cfg.executable);
        cmd.args(&spawn_cfg.args);
        for (k, v) in &spawn_cfg.env {
            cmd.env(k, v);
        }
        let child = cmd.spawn()?;
        Ok(SandboxedChild { inner: child })
    }
}
