use serde::{Deserialize, Serialize};

/// Execution tier for sandboxed WebAssembly modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WasmExecutionTier {
    /// Multi-tab pooling JIT runtime backed by `wasmtime` 51.
    WasmtimePooling,
    /// Pure-Rust deterministic fuel-metered interpreter backed by `wasmi` 2.
    WasmiMicro,
}

/// Configuration for the shared `wasmtime` pooling allocator and runtime bounds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmtimePoolConfig {
    pub total_core_instances: u32,
    pub total_memories: u32,
    pub total_tables: u32,
    pub total_gc_heaps: u32,
    pub max_memories_per_module: u32,
    pub max_tables_per_module: u32,
    pub max_memory_bytes: usize,
    pub max_table_elements: usize,
    pub default_fuel: u64,
    pub default_epoch_deadline: u64,
}

impl Default for WasmtimePoolConfig {
    fn default() -> Self {
        Self {
            total_core_instances: 64,
            total_memories: 128,
            total_tables: 64,
            total_gc_heaps: 64,
            max_memories_per_module: 8,
            max_tables_per_module: 8,
            max_memory_bytes: 16 * 1024 * 1024,
            max_table_elements: 10_000,
            default_fuel: 1_000_000,
            default_epoch_deadline: 100,
        }
    }
}

/// Portable scalar WebAssembly value for typed host/WPT invocation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum WasmScalar {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

/// Accounting snapshot for a WebAssembly realm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmRealmStats {
    pub used_bytes: usize,
    pub allocated_bytes: usize,
    pub module_count: usize,
    pub instance_count: usize,
    pub fuel_consumed: u64,
}
