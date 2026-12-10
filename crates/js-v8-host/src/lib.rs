#![deny(unsafe_code)]

//! Clean-room V8 JS runtime host, `ScriptHost`/`GcControl` implementation,
//! browser event loop, host capability IPC router, and Test262 harness (`WP-9`).

pub mod event_loop;
pub mod ipc_router;
pub mod isolate;
pub mod realm;
pub mod test262;
pub mod v8_ffi;
