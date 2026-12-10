// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Isolated out-of-process legacy compatibility tab helper (`WP-12`).
//!
//! Enforces `#![forbid(unsafe_code)]`, `os-sandbox` fail-closed admission,
//! `CHOR` v1 `PeerGuard` IPC framing, and zero direct linkage of OS WebView crates
//! into core browser crates.

#![forbid(unsafe_code)]

pub mod driver;
pub mod supervisor;
pub mod worker;

pub use driver::{
    CompatInputEvent, CompatWebViewDriver, HeadlessCompatDriver, validate_compat_http_url,
};
pub use supervisor::{CompatHelperConfig, CompatHelperSupervisor, CompatSupervisorError};
pub use worker::{CompatWorkerConfig, CompatWorkerSession, WorkerStartupError};
