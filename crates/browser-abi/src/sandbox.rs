//! Fail-closed sandbox admission matrix and platform-neutral profile specification.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Fail-closed error returned when requested sandboxing cannot be satisfied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Error, Serialize, Deserialize)]
pub enum SandboxPolicyError {
    #[error("content sandboxing requested but multiprocess mode is not compiled in")]
    MultiprocessNotCompiled,
    #[error("content sandboxing requested but multiprocess mode is disabled")]
    MultiprocessDisabled,
    #[error("content sandboxing is not supported on this platform")]
    PlatformUnsupported,
}

/// Evaluates the fail-closed sandbox admission matrix (Spec 06 §1.1).
///
/// Explicitly requested sandboxing (`sandbox == true`) MUST NEVER silently downgrade
/// to unsandboxed or single-process execution.
pub const fn validate_sandbox_request(
    sandbox: bool,
    multiprocess: bool,
    multiprocess_compiled: bool,
    platform_supported: bool,
) -> Result<(), SandboxPolicyError> {
    if !sandbox {
        return Ok(());
    }
    if !multiprocess_compiled {
        return Err(SandboxPolicyError::MultiprocessNotCompiled);
    }
    if !multiprocess {
        return Err(SandboxPolicyError::MultiprocessDisabled);
    }
    if !platform_supported {
        return Err(SandboxPolicyError::PlatformUnsupported);
    }
    Ok(())
}

/// Platform-neutral default-deny sandbox profile allowances (zero ambient authority).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxProfileSpec {
    pub sandbox_access_files: Vec<String>,
    pub sandbox_access_dirs: Vec<String>,
    pub allow_urandom_read: bool,
    pub allow_font_server_lookup: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_sandbox_request_fail_closed_matrix() {
        // sandbox = false permits trusted embedding regardless of multiprocess/platform flags
        for mp in [false, true] {
            for compiled in [false, true] {
                for plat in [false, true] {
                    assert_eq!(validate_sandbox_request(false, mp, compiled, plat), Ok(()));
                }
            }
        }

        // sandbox = true fails closed in priority order
        assert_eq!(
            validate_sandbox_request(true, true, false, true),
            Err(SandboxPolicyError::MultiprocessNotCompiled)
        );
        assert_eq!(
            validate_sandbox_request(true, false, true, true),
            Err(SandboxPolicyError::MultiprocessDisabled)
        );
        assert_eq!(
            validate_sandbox_request(true, true, true, false),
            Err(SandboxPolicyError::PlatformUnsupported)
        );
        assert_eq!(validate_sandbox_request(true, true, true, true), Ok(()));
    }
}
