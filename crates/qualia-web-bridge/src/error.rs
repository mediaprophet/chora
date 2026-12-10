// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Unified error types for `qualia-web-bridge`.

use browser_abi::script::ScriptHostError;
use host_capabilities::CapabilityError;
use thiserror::Error;

/// Fail-closed error surface across `.qap`/`.qar` containers, QECP signatures,
/// Sanctuary quarantine, VibeScript execution, `.10d`/`.q42` viewports, and Solid vaults.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BridgeError {
    #[error("invalid container format: {0}")]
    InvalidContainer(String),

    #[error("manifest validation failed: {0}")]
    InvalidManifest(String),

    #[error("QECP signature verification failed: {0}")]
    QecpVerificationFailed(String),

    #[error("QECP key rejected: {0}")]
    QecpKeyRejected(String),

    #[error(
        "package '{0}' is quarantined at sanctuary://qap/staging/collected and cannot execute before natural-person activation"
    )]
    QuarantinedUnactivated(String),

    #[error("package '{0}' is not staged or installed")]
    UnknownPackage(String),

    #[error("QAR archive verification or rollback failed: {0}")]
    QarRollbackFailed(String),

    #[error("caller is not authorized for Qualia host operations: {0}")]
    UnauthorizedCaller(String),

    #[error("E300 undeclared capability '{0}'")]
    UndeclaredCapability(String),

    #[error("VibeScript error: {0}")]
    VibeScript(String),

    #[error("VibeScript tick budget exhausted")]
    TickBudgetExhausted,

    #[error("Prolog Sentinel 42 MiB budget exceeded: {0}")]
    SentinelBudgetExceeded(String),

    #[error("Solid vault path traversal or invalid URI: {0}")]
    InvalidVaultPath(String),

    #[error("Solid WAC access denied for '{resource}' ({mode})")]
    WacDenied { resource: String, mode: String },

    #[error("storage backend error: {0}")]
    Storage(String),

    #[error("work-graph indexing error: {0}")]
    WorkGraph(String),
}

impl From<BridgeError> for CapabilityError {
    fn from(err: BridgeError) -> Self {
        match err {
            BridgeError::UnauthorizedCaller(_)
            | BridgeError::QuarantinedUnactivated(_)
            | BridgeError::UndeclaredCapability(_)
            | BridgeError::WacDenied { .. }
            | BridgeError::QecpVerificationFailed(_)
            | BridgeError::QecpKeyRejected(_) => CapabilityError::Denied,
            BridgeError::InvalidVaultPath(_) => CapabilityError::InvalidContext,
            BridgeError::SentinelBudgetExceeded(_) => CapabilityError::TooLarge,
            other => CapabilityError::Operation(other.to_string()),
        }
    }
}

impl From<BridgeError> for ScriptHostError {
    fn from(err: BridgeError) -> Self {
        match err {
            BridgeError::TickBudgetExhausted => ScriptHostError::TickBudgetExhausted,
            BridgeError::SentinelBudgetExceeded(_) => ScriptHostError::HeapLimitExceeded,
            BridgeError::UndeclaredCapability(_)
            | BridgeError::QuarantinedUnactivated(_)
            | BridgeError::UnauthorizedCaller(_)
            | BridgeError::QecpVerificationFailed(_)
            | BridgeError::QecpKeyRejected(_)
            | BridgeError::WacDenied { .. } => ScriptHostError::CapabilityDenied,
            _ => ScriptHostError::CapabilityDenied,
        }
    }
}
