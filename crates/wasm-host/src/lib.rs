#![forbid(unsafe_code)]

//! Clean-room sandboxed WebAssembly host (`wasmtime` 51 pooling + `wasmi` 2 micro-interpreter).
//!
//! Implements `host_capabilities::net_storage::WasmCapability`,
//! `browser_abi::script::ScriptHost` (`ScriptEngineKind::WebAssembly`),
//! and `browser_abi::gc::GcControl`.

pub mod config;
pub mod registry;
pub mod wasmi_host;
pub mod wasmtime_host;

pub use config::{WasmExecutionTier, WasmRealmStats, WasmScalar, WasmtimePoolConfig};
pub use registry::{CompiledModuleRecord, ModuleRegistry, OriginEpochScope, SerializedWasmModule};
pub use wasmi_host::WasmiMicroHost;
pub use wasmtime_host::WasmtimeHost;

#[cfg(test)]
mod tests;
