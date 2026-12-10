// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Fail-closed admission of explicitly requested content-process sandboxing.
//! A supported launch path is not proof of platform isolation qualification.

use std::fmt;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxPolicyError {
    MultiprocessNotCompiled,
    MultiprocessDisabled,
    PlatformUnsupported,
}

impl fmt::Display for SandboxPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::MultiprocessNotCompiled => {
                "Required content sandboxing is unavailable without the multiprocess build feature"
            },
            Self::MultiprocessDisabled => {
                "Required content sandboxing is unavailable with in-process content execution"
            },
            Self::PlatformUnsupported => {
                "Required content sandboxing is unsupported on this platform"
            },
        })
    }
}

impl std::error::Error for SandboxPolicyError {}

impl From<SandboxPolicyError> for io::Error {
    fn from(error: SandboxPolicyError) -> Self {
        Self::new(io::ErrorKind::Unsupported, error)
    }
}

/// Match the existing constellation sandbox launcher and child activation path.
/// In particular, Windows and current ARM/RISC-V paths cannot provide it.
pub const fn platform_supports_content_sandbox() -> bool {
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

/// Validate before configuring global state, starting threads or spawning a child.
/// Explicitly unsandboxed trusted embedding is a distinct, permitted mode.
pub fn validate_sandbox_request(
    required: bool,
    multiprocess_enabled: bool,
    multiprocess_compiled: bool,
) -> Result<(), SandboxPolicyError> {
    if !required {
        return Ok(());
    }
    if !multiprocess_compiled {
        return Err(SandboxPolicyError::MultiprocessNotCompiled);
    }
    if !multiprocess_enabled {
        return Err(SandboxPolicyError::MultiprocessDisabled);
    }
    if !platform_supports_content_sandbox() {
        return Err(SandboxPolicyError::PlatformUnsupported);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicitly_unsandboxed_embedding_remains_available() {
        for compiled in [false, true] {
            for enabled in [false, true] {
                assert_eq!(validate_sandbox_request(false, enabled, compiled), Ok(()));
            }
        }
    }

    #[test]
    fn sandbox_request_cannot_silently_use_a_single_process_build() {
        assert_eq!(
            validate_sandbox_request(true, true, false),
            Err(SandboxPolicyError::MultiprocessNotCompiled)
        );
    }

    #[test]
    fn sandbox_request_cannot_silently_use_in_process_content() {
        assert_eq!(
            validate_sandbox_request(true, false, true),
            Err(SandboxPolicyError::MultiprocessDisabled)
        );
    }

    #[test]
    fn admitted_request_requires_the_platform_launch_and_activation_path() {
        let expected = if platform_supports_content_sandbox() {
            Ok(())
        } else {
            Err(SandboxPolicyError::PlatformUnsupported)
        };
        assert_eq!(validate_sandbox_request(true, true, true), expected);
    }

    #[test]
    fn launch_errors_retain_the_unsupported_io_classification() {
        for error in [
            SandboxPolicyError::MultiprocessNotCompiled,
            SandboxPolicyError::MultiprocessDisabled,
            SandboxPolicyError::PlatformUnsupported,
        ] {
            let error: io::Error = error.into();
            assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_never_admits_required_content_sandboxing() {
        assert_eq!(
            validate_sandbox_request(true, true, true),
            Err(SandboxPolicyError::PlatformUnsupported)
        );
    }
}
