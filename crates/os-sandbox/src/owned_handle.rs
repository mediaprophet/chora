// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Safe owned-handle transfer & unwind-safe startup boundary (Spec 06 §3.1).
//!
//! Adapted from `vendor/first-party-chora-cleared/wp8_sandbox_lifecycle/owned_handle.rs`
//! using 100% safe Rust ownership transfer so `unsafe` stays isolated in OS backends.

use std::panic::{AssertUnwindSafe, catch_unwind};
use thiserror::Error;

/// Error returned by the owned-handle startup fence.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum StartupBoundaryError<E> {
    #[error("startup builder handle was null or already consumed")]
    MissingHandle,
    #[error("startup builder panicked across boundary")]
    Panicked,
    #[error(transparent)]
    Build(#[from] E),
}

/// Single-ownership startup handle cell that guarantees at-most-once reclamation.
#[derive(Debug)]
pub struct OwnedStartupSlot<T>(Option<Box<T>>);

impl<T> OwnedStartupSlot<T> {
    /// Allocates an owned startup handle on the heap.
    pub fn new(value: T) -> Self {
        Self(Some(Box::new(value)))
    }

    /// Represents an empty/null handle for negative-boundary tests.
    pub fn empty() -> Self {
        Self(None)
    }

    /// Returns `true` if the handle still holds unconsumed ownership.
    pub fn is_present(&self) -> bool {
        self.0.is_some()
    }

    /// Unconditionally reclaims the boxed payload before any fallible startup work runs.
    pub fn take(&mut self) -> Option<T> {
        self.0.take().map(|boxed| *boxed)
    }
}

/// Consumes `slot` unconditionally BEFORE running `build` inside a panic fence.
///
/// Regardless of whether `build` succeeds, returns `Err`, or panics, the consumed
/// `B` is dropped cleanly at most once and `slot` is left empty.
pub fn startup_panic_fence<B, E, R, F>(
    slot: &mut OwnedStartupSlot<B>,
    build: F,
) -> Result<R, StartupBoundaryError<E>>
where
    F: FnOnce(B) -> Result<R, E>,
{
    let Some(builder) = slot.take() else {
        return Err(StartupBoundaryError::MissingHandle);
    };
    match catch_unwind(AssertUnwindSafe(move || build(builder))) {
        Ok(Ok(engine)) => Ok(engine),
        Ok(Err(err)) => Err(StartupBoundaryError::Build(err)),
        Err(_) => Err(StartupBoundaryError::Panicked),
    }
}
