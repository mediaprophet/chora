//! Frozen clean-room ABI contracts for the browser engine (`WP-0B`).
//!
//! Zero `unsafe`, zero `v8`, zero `etalon`, zero `chora`.

#![forbid(unsafe_code)]

pub mod dom;
pub mod gc;
pub mod gpu;
pub mod ipc;
pub mod layout;
pub mod sandbox;
pub mod script;
pub mod style;
