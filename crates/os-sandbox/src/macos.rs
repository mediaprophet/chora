// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! macOS Seatbelt OS sandbox backend (`sandbox_init_with_parameters`).
//!
//! `unsafe` is strictly isolated to the `libSystem` Seatbelt FFI calls below.

#![allow(unsafe_code)]

use crate::{SandboxError, profile::generate_seatbelt_sbpl};
use browser_abi::sandbox::SandboxProfileSpec;
use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;

const SANDBOX_NAMED: u64 = 0x0001;

unsafe extern "C" {
    fn sandbox_init_with_parameters(
        profile: *const c_char,
        flags: u64,
        parameters: *const *const c_char,
        errorbuf: *mut *mut c_char,
    ) -> c_int;
    fn sandbox_free_error(errorbuf: *mut c_char);
}

/// Enters the macOS Seatbelt sandbox generated from `profile` (Spec 06 §2.1).
pub fn enter_current_process_sandbox(profile: &SandboxProfileSpec) -> Result<(), SandboxError> {
    let sbpl = generate_seatbelt_sbpl(profile)?;
    let c_sbpl = CString::new(sbpl)
        .map_err(|e| SandboxError::InvalidProfile(format!("SBPL contains NUL: {e}")))?;
    let mut err_buf: *mut c_char = ptr::null_mut();
    let null_params: [*const c_char; 1] = [ptr::null()];
    let _ = SANDBOX_NAMED;

    // SAFETY: `c_sbpl` is a valid NUL-terminated C string, `null_params` is a NULL-terminated
    // parameter array, and `err_buf` is freed via `sandbox_free_error` if non-null.
    let rc = unsafe {
        sandbox_init_with_parameters(c_sbpl.as_ptr(), 0, null_params.as_ptr(), &mut err_buf)
    };
    if rc != 0 {
        let msg = if !err_buf.is_null() {
            // SAFETY: `err_buf` is a NUL-terminated C string allocated by `sandbox_init_with_parameters`.
            let s = unsafe { CStr::from_ptr(err_buf) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: `err_buf` is freed once via Seatbelt's `sandbox_free_error`.
            unsafe { sandbox_free_error(err_buf) };
            s
        } else {
            format!("sandbox_init_with_parameters returned {rc}")
        };
        return Err(SandboxError::OsEnforcement(msg));
    }
    if !err_buf.is_null() {
        // SAFETY: Free any non-null buffer returned by Seatbelt.
        unsafe { sandbox_free_error(err_buf) };
    }
    Ok(())
}
