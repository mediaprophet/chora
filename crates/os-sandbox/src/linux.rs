// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Linux OS sandbox backend: `PR_SET_NO_NEW_PRIVS` + Landlock + seccomp-bpf.
//!
//! `unsafe` is strictly confined to the `libc::prctl(PR_SET_NO_NEW_PRIVS)` call
//! with explicit `// SAFETY:` documentation; Landlock and seccompiler use their safe Rust APIs.

#![allow(unsafe_code)]

use crate::SandboxError;
use browser_abi::sandbox::SandboxProfileSpec;
use landlock::{
    ABI, Access, AccessFs, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset, RulesetAttr,
    RulesetCreatedAttr, RulesetStatus,
};
use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};
use std::collections::BTreeMap;
use std::path::Path;

fn build_seccomp_filter() -> Result<BpfProgram, SandboxError> {
    let mut rules: BTreeMap<i64, Vec<seccompiler::SeccompRule>> = BTreeMap::new();
    let allowed_syscalls = [
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_close,
        libc::SYS_fstat,
        libc::SYS_lseek,
        libc::SYS_mmap,
        libc::SYS_mprotect,
        libc::SYS_munmap,
        libc::SYS_brk,
        libc::SYS_rt_sigaction,
        libc::SYS_rt_sigprocmask,
        libc::SYS_rt_sigreturn,
        libc::SYS_futex,
        libc::SYS_getrandom,
        libc::SYS_clock_gettime,
        libc::SYS_sched_yield,
        libc::SYS_recvmsg,
        libc::SYS_sendmsg,
        libc::SYS_exit,
        libc::SYS_exit_group,
        libc::SYS_sigaltstack,
        libc::SYS_madvise,
    ];
    for nr in allowed_syscalls {
        rules.insert(nr, vec![]);
    }

    let arch = std::env::consts::ARCH
        .try_into()
        .map_err(|e| SandboxError::OsEnforcement(format!("unsupported seccomp arch: {e:?}")))?;
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::KillProcess,
        SeccompAction::Allow,
        arch,
    )
    .map_err(|e| SandboxError::OsEnforcement(format!("SeccompFilter::new failed: {e}")))?;
    let bpf: BpfProgram = filter
        .try_into()
        .map_err(|e| SandboxError::OsEnforcement(format!("SeccompFilter compile failed: {e}")))?;
    Ok(bpf)
}

fn apply_landlock(profile: &SandboxProfileSpec) -> Result<(), SandboxError> {
    let abi = ABI::V3;
    let handled_fs = AccessFs::from_all(abi);
    let read_only = AccessFs::from_read(abi);

    let mut ruleset = Ruleset::default()
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(handled_fs)
        .map_err(|e| SandboxError::OsEnforcement(format!("Landlock handle_access failed: {e}")))?
        .create()
        .map_err(|e| SandboxError::OsEnforcement(format!("Landlock create failed: {e}")))?;

    if profile.allow_urandom_read && Path::new("/dev/urandom").exists() {
        let fd = PathFd::new("/dev/urandom")
            .map_err(|e| SandboxError::OsEnforcement(format!("Landlock /dev/urandom fd: {e}")))?;
        ruleset = ruleset
            .add_rule(PathBeneath::new(fd, AccessFs::ReadFile))
            .map_err(|e| SandboxError::OsEnforcement(format!("Landlock /dev/urandom rule: {e}")))?;
    }

    for file in &profile.sandbox_access_files {
        let path = Path::new(file);
        if path.exists() {
            let fd = PathFd::new(path).map_err(|e| {
                SandboxError::OsEnforcement(format!("Landlock file {file} fd: {e}"))
            })?;
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::ReadFile))
                .map_err(|e| {
                    SandboxError::OsEnforcement(format!("Landlock file {file} rule: {e}"))
                })?;
        }
    }

    for dir in &profile.sandbox_access_dirs {
        let path = Path::new(dir);
        if path.exists() {
            let fd = PathFd::new(path)
                .map_err(|e| SandboxError::OsEnforcement(format!("Landlock dir {dir} fd: {e}")))?;
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, read_only))
                .map_err(|e| {
                    SandboxError::OsEnforcement(format!("Landlock dir {dir} rule: {e}"))
                })?;
        }
    }

    let status = ruleset
        .restrict_self()
        .map_err(|e| SandboxError::OsEnforcement(format!("Landlock restrict_self failed: {e}")))?;
    if status.ruleset == RulesetStatus::NotEnforced {
        return Err(SandboxError::OsEnforcement(
            "Landlock is not enforced by running Linux kernel".to_string(),
        ));
    }
    Ok(())
}

/// Applies `PR_SET_NO_NEW_PRIVS`, Landlock filesystem lockdown, and seccomp-bpf
/// `KillProcess` default filter to the current Linux thread/process.
pub fn enter_current_process_sandbox(profile: &SandboxProfileSpec) -> Result<(), SandboxError> {
    // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` takes no pointers and irreversibly
    // prevents privilege escalation via execve on the calling thread and its descendants.
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "prctl(PR_SET_NO_NEW_PRIVS) failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    apply_landlock(profile)?;

    let bpf = build_seccomp_filter()?;
    seccompiler::apply_filter(&bpf).map_err(|e| {
        SandboxError::OsEnforcement(format!("seccompiler::apply_filter failed: {e}"))
    })?;
    Ok(())
}
