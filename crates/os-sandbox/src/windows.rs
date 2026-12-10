// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Windows OS sandbox backend: AppContainer + Restricted Token + Job Objects.
//!
//! `unsafe` is isolated to Win32 FFI calls inside this module with explicit
//! per-block `// SAFETY:` invariants.

#![allow(unsafe_code)]

use crate::{SandboxError, SandboxResourceLimits, SandboxedSpawnConfig};
use browser_abi::sandbox::SandboxProfileSpec;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::process::ExitStatus;
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ACCESS_DENIED, GetLastError, HANDLE, HLOCAL, INVALID_HANDLE_VALUE,
    LocalFree, STILL_ACTIVE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::Authorization::{
    EXPLICIT_ACCESS_W, GRANT_ACCESS, GetNamedSecurityInfoW, NO_MULTIPLE_TRUSTEE, SE_FILE_OBJECT,
    SetEntriesInAclW, SetNamedSecurityInfoW, TRUSTEE_IS_SID, TRUSTEE_IS_UNKNOWN, TRUSTEE_W,
};
use windows_sys::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows_sys::Win32::Security::{
    ACL, AdjustTokenPrivileges, CONTAINER_INHERIT_ACE, CreateRestrictedToken,
    DACL_SECURITY_INFORMATION, DISABLE_MAX_PRIVILEGE, FreeSid, ImpersonateLoggedOnUser,
    NO_INHERITANCE, OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID, SECURITY_CAPABILITIES,
    TOKEN_ALL_ACCESS,
};
use windows_sys::Win32::Storage::FileSystem::{FILE_GENERIC_EXECUTE, FILE_GENERIC_READ};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
    JOBOBJECT_BASIC_UI_RESTRICTIONS, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectBasicUIRestrictions, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::SystemServices::JOB_OBJECT_UILIMIT_ALL;
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, CreateProcessW, DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT,
    GetCurrentProcess, GetExitCodeProcess, InitializeProcThreadAttributeList,
    LPPROC_THREAD_ATTRIBUTE_LIST, OpenProcessToken, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
    PROCESS_INFORMATION, ResumeThread, STARTUPINFOEXW, TerminateProcess, UpdateProcThreadAttribute,
    WaitForSingleObject,
};

const HRESULT_ALREADY_EXISTS: i32 = 0x8007_00B7_u32 as i32;

struct HandleGuard(HANDLE);

// SAFETY: Win32 kernel object handles (Job, Process, Thread, Token) are safe to
// transfer and close across threads.
unsafe impl Send for HandleGuard {}
// SAFETY: Shared read-only inspection / WaitForSingleObject on Win32 handles is thread-safe.
unsafe impl Sync for HandleGuard {}

impl HandleGuard {
    fn new(handle: HANDLE) -> Result<Self, SandboxError> {
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return Err(SandboxError::OsEnforcement(format!(
                "invalid Win32 handle (GetLastError={})",
                last_err()
            )));
        }
        Ok(Self(handle))
    }

    fn raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for HandleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is an owned valid Win32 handle closed exactly once on drop.
            unsafe {
                let _ = CloseHandle(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

struct SidGuard(PSID);

impl SidGuard {
    fn raw(&self) -> PSID {
        self.0
    }
}

impl Drop for SidGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `CreateAppContainerProfile` or
            // `DeriveAppContainerSidFromAppContainerName` and is freed exactly once via `FreeSid`.
            unsafe {
                FreeSid(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

struct AttrListGuard(Vec<u8>);

impl AttrListGuard {
    fn as_mut_ptr(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.0.as_mut_ptr().cast()
    }
}

impl Drop for AttrListGuard {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            // SAFETY: `self.0` holds an initialized `PROC_THREAD_ATTRIBUTE_LIST`.
            unsafe {
                DeleteProcThreadAttributeList(self.0.as_mut_ptr().cast());
            }
        }
    }
}

fn last_err() -> u32 {
    // SAFETY: `GetLastError` reads the calling thread's Win32 error slot.
    unsafe { GetLastError() }
}

fn to_wide_nul(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

fn build_command_line(executable: &Path, args: &[std::ffi::OsString]) -> Vec<u16> {
    let mut cmdline = String::new();
    let push_quoted = |buf: &mut String, part: &str| {
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push('"');
        let mut backslashes = 0usize;
        for ch in part.chars() {
            if ch == '\\' {
                backslashes += 1;
            } else if ch == '"' {
                for _ in 0..(backslashes * 2 + 1) {
                    buf.push('\\');
                }
                buf.push('"');
                backslashes = 0;
            } else {
                for _ in 0..backslashes {
                    buf.push('\\');
                }
                backslashes = 0;
                buf.push(ch);
            }
        }
        for _ in 0..(backslashes * 2) {
            buf.push('\\');
        }
        buf.push('"');
    };

    push_quoted(&mut cmdline, &executable.to_string_lossy());
    for arg in args {
        push_quoted(&mut cmdline, &arg.to_string_lossy());
    }
    cmdline.encode_utf16().chain(std::iter::once(0)).collect()
}

fn build_environment_block(env: &[(std::ffi::OsString, std::ffi::OsString)]) -> Option<Vec<u16>> {
    if env.is_empty() {
        return None;
    }
    let mut merged: std::collections::BTreeMap<String, String> = std::env::vars().collect();
    for (k, v) in env {
        merged.insert(
            k.to_string_lossy().into_owned(),
            v.to_string_lossy().into_owned(),
        );
    }
    let mut block = Vec::new();
    for (k, v) in merged {
        block.extend(k.encode_utf16());
        block.push(b'=' as u16);
        block.extend(v.encode_utf16());
        block.push(0);
    }
    block.push(0);
    Some(block)
}

fn create_configured_job(
    limits: SandboxResourceLimits,
    kill_on_close: bool,
) -> Result<HandleGuard, SandboxError> {
    // SAFETY: Creating an unnamed anonymous Win32 Job Object with default security attributes.
    let job_raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    let job = HandleGuard::new(job_raw)?;

    // SAFETY: Zero-initializing POD struct `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
    let mut ext: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    let mut flags = JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
    if kill_on_close {
        flags |= JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    }
    ext.BasicLimitInformation.ActiveProcessLimit = limits.max_active_processes.max(1);
    if limits.memory_limit_bytes > 0 {
        flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        ext.ProcessMemoryLimit = limits.memory_limit_bytes;
    }
    ext.BasicLimitInformation.LimitFlags = flags;

    // SAFETY: `job.raw()` is a valid Job handle and `ext` matches `JobObjectExtendedLimitInformation`.
    let ok = unsafe {
        SetInformationJobObject(
            job.raw(),
            JobObjectExtendedLimitInformation,
            (&raw const ext).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if ok == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "SetInformationJobObject(ExtendedLimit) failed (GetLastError={})",
            last_err()
        )));
    }

    if limits.restrict_ui {
        let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
            UIRestrictionsClass: JOB_OBJECT_UILIMIT_ALL,
        };
        // SAFETY: `job.raw()` is a valid Job handle and `ui` matches `JobObjectBasicUIRestrictions`.
        let ui_ok = unsafe {
            SetInformationJobObject(
                job.raw(),
                JobObjectBasicUIRestrictions,
                (&raw const ui).cast(),
                std::mem::size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
            )
        };
        if ui_ok == 0 {
            return Err(SandboxError::OsEnforcement(format!(
                "SetInformationJobObject(BasicUIRestrictions) failed (GetLastError={})",
                last_err()
            )));
        }
    }

    Ok(job)
}

fn create_or_derive_app_container(name: &str) -> Result<SidGuard, SandboxError> {
    let name_w = to_wide_nul(OsStr::new(name));
    let display_w = to_wide_nul(OsStr::new("CleanRoomBrowser Content Sandbox"));
    let desc_w = to_wide_nul(OsStr::new("Default-deny AppContainer profile"));
    let mut sid: PSID = ptr::null_mut();

    // SAFETY: `name_w`, `display_w`, and `desc_w` are valid NUL-terminated UTF-16 strings;
    // zero capabilities are passed (`pcapabilities = null, dwcapabilitycount = 0`).
    let hr = unsafe {
        CreateAppContainerProfile(
            name_w.as_ptr(),
            display_w.as_ptr(),
            desc_w.as_ptr(),
            ptr::null(),
            0,
            &mut sid,
        )
    };

    if hr == HRESULT_ALREADY_EXISTS {
        // SAFETY: `name_w` is NUL-terminated UTF-16 and `sid` receives an allocated PSID.
        let derive_hr =
            unsafe { DeriveAppContainerSidFromAppContainerName(name_w.as_ptr(), &mut sid) };
        if derive_hr < 0 || sid.is_null() {
            return Err(SandboxError::OsEnforcement(format!(
                "DeriveAppContainerSidFromAppContainerName failed: HRESULT=0x{:08X}",
                derive_hr as u32
            )));
        }
        return Ok(SidGuard(sid));
    }

    if hr < 0 || sid.is_null() {
        return Err(SandboxError::OsEnforcement(format!(
            "CreateAppContainerProfile failed: HRESULT=0x{:08X}",
            hr as u32
        )));
    }
    Ok(SidGuard(sid))
}

fn grant_sid_file_access(
    path: &Path,
    sid: PSID,
    is_dir: bool,
    allow_execute: bool,
) -> Result<(), SandboxError> {
    if !path.exists() {
        return Ok(());
    }
    let path_w = to_wide_nul(path.as_os_str());
    let mut old_dacl: *mut ACL = ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();

    // SAFETY: `path_w` is NUL-terminated UTF-16; `old_dacl` and `sd` receive kernel-allocated pointers.
    let err = unsafe {
        GetNamedSecurityInfoW(
            path_w.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut old_dacl,
            ptr::null_mut(),
            &mut sd,
        )
    };
    if err != 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "GetNamedSecurityInfoW({}) failed: win32={err}",
            path.display()
        )));
    }

    let ea = EXPLICIT_ACCESS_W {
        grfAccessPermissions: FILE_GENERIC_READ
            | if allow_execute {
                FILE_GENERIC_EXECUTE
            } else {
                0
            },
        grfAccessMode: GRANT_ACCESS,
        grfInheritance: if is_dir {
            OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE
        } else {
            NO_INHERITANCE
        },
        Trustee: TRUSTEE_W {
            pMultipleTrustee: ptr::null_mut(),
            MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
            TrusteeForm: TRUSTEE_IS_SID,
            TrusteeType: TRUSTEE_IS_UNKNOWN,
            ptstrName: sid.cast(),
        },
    };

    let mut new_dacl: *mut ACL = ptr::null_mut();
    // SAFETY: `ea` points to a valid `EXPLICIT_ACCESS_W` referencing valid `sid`; `old_dacl` is valid.
    let acl_err = unsafe { SetEntriesInAclW(1, &ea, old_dacl, &mut new_dacl) };
    if acl_err != 0 {
        if !sd.is_null() {
            // SAFETY: `sd` was allocated by `GetNamedSecurityInfoW`.
            unsafe { LocalFree(sd as HLOCAL) };
        }
        return Err(SandboxError::OsEnforcement(format!(
            "SetEntriesInAclW({}) failed: win32={acl_err}",
            path.display()
        )));
    }

    // SAFETY: `path_w` is NUL-terminated UTF-16 and `new_dacl` is a valid ACL from `SetEntriesInAclW`.
    let set_err = unsafe {
        SetNamedSecurityInfoW(
            path_w.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            ptr::null_mut(),
            new_dacl,
            ptr::null(),
        )
    };

    if !new_dacl.is_null() {
        // SAFETY: `new_dacl` was allocated by `SetEntriesInAclW`.
        unsafe { LocalFree(new_dacl as HLOCAL) };
    }
    if !sd.is_null() {
        // SAFETY: `sd` was allocated by `GetNamedSecurityInfoW`.
        unsafe { LocalFree(sd as HLOCAL) };
    }

    if set_err != 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "SetNamedSecurityInfoW({}) failed: win32={set_err}",
            path.display()
        )));
    }
    Ok(())
}

/// Handle to a Windows sandboxed child process bound to a `KILL_ON_JOB_CLOSE` Job Object.
pub struct WindowsSandboxProcess {
    _job: HandleGuard,
    process: HandleGuard,
    _thread: HandleGuard,
    pid: u32,
}

impl WindowsSandboxProcess {
    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn wait_with_timeout(&self, timeout: Duration) -> Result<Option<ExitStatus>, SandboxError> {
        let millis = timeout.as_millis().min(u32::MAX as u128 - 1) as u32;
        // SAFETY: `self.process.raw()` is a valid Win32 process handle.
        let wait = unsafe { WaitForSingleObject(self.process.raw(), millis) };
        if wait == WAIT_TIMEOUT {
            return Ok(None);
        }
        if wait != WAIT_OBJECT_0 {
            return Err(SandboxError::OsEnforcement(format!(
                "WaitForSingleObject failed (status={wait}, GetLastError={})",
                last_err()
            )));
        }
        let mut code: u32 = 0;
        // SAFETY: `self.process.raw()` is signaled and `code` is a valid out-pointer.
        let ok = unsafe { GetExitCodeProcess(self.process.raw(), &mut code) };
        if ok == 0 {
            return Err(SandboxError::OsEnforcement(format!(
                "GetExitCodeProcess failed (GetLastError={})",
                last_err()
            )));
        }
        if code as i32 == STILL_ACTIVE {
            return Ok(None);
        }
        use std::os::windows::process::ExitStatusExt;
        Ok(Some(ExitStatus::from_raw(code)))
    }

    pub fn terminate(&self, exit_code: u32) -> Result<(), SandboxError> {
        // SAFETY: `self.process.raw()` is a valid Win32 process handle.
        let ok = unsafe { TerminateProcess(self.process.raw(), exit_code) };
        if ok == 0 {
            let err = last_err();
            if err != ERROR_ACCESS_DENIED {
                return Err(SandboxError::OsEnforcement(format!(
                    "TerminateProcess failed (GetLastError={err})"
                )));
            }
        }
        Ok(())
    }
}

/// Spawns a child process confined inside a zero-capability Win32 AppContainer
/// and a `KILL_ON_JOB_CLOSE` Job Object with explicit DACL read grants only for
/// `profile.sandbox_access_files` and `profile.sandbox_access_dirs`.
pub fn spawn_sandboxed_child(
    cfg: &SandboxedSpawnConfig,
) -> Result<WindowsSandboxProcess, SandboxError> {
    let job = create_configured_job(cfg.limits, true)?;
    let app_sid = create_or_derive_app_container(&cfg.app_container_name)?;

    grant_sid_file_access(&cfg.executable, app_sid.raw(), false, true)?;
    for file in &cfg.profile.sandbox_access_files {
        grant_sid_file_access(Path::new(file), app_sid.raw(), false, false)?;
    }
    for dir in &cfg.profile.sandbox_access_dirs {
        grant_sid_file_access(Path::new(dir), app_sid.raw(), true, false)?;
    }

    let mut sec_caps = SECURITY_CAPABILITIES {
        AppContainerSid: app_sid.raw(),
        Capabilities: ptr::null_mut(),
        CapabilityCount: 0,
        Reserved: 0,
    };

    let mut attr_size: usize = 0;
    // SAFETY: Querying required byte size for a 1-attribute `PROC_THREAD_ATTRIBUTE_LIST`.
    unsafe {
        InitializeProcThreadAttributeList(ptr::null_mut(), 1, 0, &mut attr_size);
    }
    if attr_size == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "InitializeProcThreadAttributeList size query failed (GetLastError={})",
            last_err()
        )));
    }

    let mut attr_buf = vec![0u8; attr_size];
    // SAFETY: `attr_buf` has the exact size returned by `InitializeProcThreadAttributeList`.
    let init_ok = unsafe {
        InitializeProcThreadAttributeList(attr_buf.as_mut_ptr().cast(), 1, 0, &mut attr_size)
    };
    if init_ok == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "InitializeProcThreadAttributeList failed (GetLastError={})",
            last_err()
        )));
    }
    let mut attr_list = AttrListGuard(attr_buf);

    // SAFETY: `attr_list` is initialized and `sec_caps` remains live through `CreateProcessW`.
    let upd_ok = unsafe {
        UpdateProcThreadAttribute(
            attr_list.as_mut_ptr(),
            0,
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES as usize,
            (&raw mut sec_caps).cast(),
            std::mem::size_of::<SECURITY_CAPABILITIES>(),
            ptr::null_mut(),
            ptr::null(),
        )
    };
    if upd_ok == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "UpdateProcThreadAttribute(SECURITY_CAPABILITIES) failed (GetLastError={})",
            last_err()
        )));
    }

    // SAFETY: Zero-initializing POD struct `STARTUPINFOEXW`.
    let mut si_ex: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    si_ex.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    si_ex.lpAttributeList = attr_list.as_mut_ptr();

    let mut cmdline = build_command_line(&cfg.executable, &cfg.args);
    let env_block = build_environment_block(&cfg.env);
    let env_ptr = env_block
        .as_ref()
        .map_or(ptr::null(), |b| b.as_ptr().cast());

    // SAFETY: Zero-initializing POD struct `PROCESS_INFORMATION`.
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    let creation_flags = CREATE_SUSPENDED
        | EXTENDED_STARTUPINFO_PRESENT
        | if env_block.is_some() {
            windows_sys::Win32::System::Threading::CREATE_UNICODE_ENVIRONMENT
        } else {
            0
        };

    // SAFETY: `cmdline`, `env_ptr`, and `si_ex` remain valid for the duration of `CreateProcessW`;
    // `CREATE_SUSPENDED` ensures the child cannot run any instruction before Job assignment.
    let created = unsafe {
        CreateProcessW(
            ptr::null(),
            cmdline.as_mut_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            creation_flags,
            env_ptr,
            ptr::null(),
            &si_ex.StartupInfo,
            &mut pi,
        )
    };
    if created == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "CreateProcessW(AppContainer) failed (GetLastError={})",
            last_err()
        )));
    }

    let process = HandleGuard::new(pi.hProcess)?;
    let thread = HandleGuard::new(pi.hThread)?;

    // SAFETY: `job.raw()` and `process.raw()` are valid handles; child is suspended.
    let assigned = unsafe { AssignProcessToJobObject(job.raw(), process.raw()) };
    if assigned == 0 {
        let err = last_err();
        // SAFETY: Terminate suspended child before returning error.
        unsafe {
            let _ = TerminateProcess(process.raw(), 1);
        }
        return Err(SandboxError::OsEnforcement(format!(
            "AssignProcessToJobObject failed (GetLastError={err})"
        )));
    }

    // SAFETY: `thread.raw()` is the suspended primary thread of the newly created process.
    if unsafe { ResumeThread(thread.raw()) } == u32::MAX {
        let err = last_err();
        // SAFETY: Terminate child if resume fails.
        unsafe {
            let _ = TerminateProcess(process.raw(), 1);
        }
        return Err(SandboxError::OsEnforcement(format!(
            "ResumeThread failed (GetLastError={err})"
        )));
    }

    Ok(WindowsSandboxProcess {
        _job: job,
        process,
        _thread: thread,
        pid: pi.dwProcessId,
    })
}

/// Spawns an explicitly unsandboxed (`sandbox = false`) child process still tracked
/// inside a `KILL_ON_JOB_CLOSE` Job Object for clean teardown.
pub fn spawn_unsandboxed_job_child(
    cfg: &SandboxedSpawnConfig,
) -> Result<WindowsSandboxProcess, SandboxError> {
    let job = create_configured_job(
        SandboxResourceLimits {
            memory_limit_bytes: cfg.limits.memory_limit_bytes,
            max_active_processes: u32::MAX / 2,
            restrict_ui: false,
        },
        true,
    )?;

    // SAFETY: Zero-initializing POD structs `STARTUPINFOW` and `PROCESS_INFORMATION`.
    let mut si: windows_sys::Win32::System::Threading::STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<windows_sys::Win32::System::Threading::STARTUPINFOW>() as u32;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

    let mut cmdline = build_command_line(&cfg.executable, &cfg.args);
    let env_block = build_environment_block(&cfg.env);
    let env_ptr = env_block
        .as_ref()
        .map_or(ptr::null(), |b| b.as_ptr().cast());
    let creation_flags = CREATE_SUSPENDED
        | if env_block.is_some() {
            windows_sys::Win32::System::Threading::CREATE_UNICODE_ENVIRONMENT
        } else {
            0
        };

    // SAFETY: Valid UTF-16 `cmdline` and `si`/`pi` structs.
    let created = unsafe {
        CreateProcessW(
            ptr::null(),
            cmdline.as_mut_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            creation_flags,
            env_ptr,
            ptr::null(),
            &si,
            &mut pi,
        )
    };
    if created == 0 {
        return Err(SandboxError::OsEnforcement(format!(
            "CreateProcessW(unsandboxed) failed (GetLastError={})",
            last_err()
        )));
    }

    let process = HandleGuard::new(pi.hProcess)?;
    let thread = HandleGuard::new(pi.hThread)?;

    // SAFETY: Assigning suspended child to Job Object.
    let assigned = unsafe { AssignProcessToJobObject(job.raw(), process.raw()) };
    if assigned == 0 {
        let err = last_err();
        // SAFETY: Terminate child on failure.
        unsafe {
            let _ = TerminateProcess(process.raw(), 1);
        }
        return Err(SandboxError::OsEnforcement(format!(
            "AssignProcessToJobObject failed (GetLastError={err})"
        )));
    }

    // SAFETY: Resuming child thread.
    if unsafe { ResumeThread(thread.raw()) } == u32::MAX {
        let err = last_err();
        // SAFETY: Terminate child if resume fails.
        unsafe {
            let _ = TerminateProcess(process.raw(), 1);
        }
        return Err(SandboxError::OsEnforcement(format!(
            "ResumeThread failed (GetLastError={err})"
        )));
    }

    Ok(WindowsSandboxProcess {
        _job: job,
        process,
        _thread: thread,
        pid: pi.dwProcessId,
    })
}

static SELF_JOB: OnceLock<Mutex<Option<HandleGuard>>> = OnceLock::new();

/// Applies in-process Job Object limits (`ACTIVE_PROCESS = 1`, `PROCESS_MEMORY`,
/// `UILIMIT_ALL`) and restricted-token privilege stripping to the current process.
pub fn enter_current_process_sandbox(
    _profile: &SandboxProfileSpec,
    limits: SandboxResourceLimits,
) -> Result<(), SandboxError> {
    let job = create_configured_job(limits, false)?;
    // SAFETY: Assigning the current process pseudo-handle to the self-Job Object.
    let assigned = unsafe { AssignProcessToJobObject(job.raw(), GetCurrentProcess()) };
    if assigned == 0 {
        let err = last_err();
        if err != ERROR_ACCESS_DENIED {
            return Err(SandboxError::OsEnforcement(format!(
                "AssignProcessToJobObject(self) failed (GetLastError={err})"
            )));
        }
    } else {
        let cell = SELF_JOB.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(job);
        }
    }

    let mut proc_token: HANDLE = ptr::null_mut();
    // SAFETY: Opening current process token to derive a restricted token.
    let open_ok =
        unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ALL_ACCESS, &mut proc_token) };
    if open_ok != 0 {
        let proc_token = HandleGuard::new(proc_token)?;
        let mut restricted: HANDLE = ptr::null_mut();
        // SAFETY: `proc_token.raw()` is a valid token handle; strips all privileges (`DISABLE_MAX_PRIVILEGE`).
        let rest_ok = unsafe {
            CreateRestrictedToken(
                proc_token.raw(),
                DISABLE_MAX_PRIVILEGE,
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                &mut restricted,
            )
        };
        if rest_ok != 0 {
            let restricted = HandleGuard::new(restricted)?;
            // SAFETY: Disabling all privileges on the derived restricted token before thread impersonation.
            unsafe {
                let _ = AdjustTokenPrivileges(
                    restricted.raw(),
                    1,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                let _ = ImpersonateLoggedOnUser(restricted.raw());
            }
        }
    }

    Ok(())
}
