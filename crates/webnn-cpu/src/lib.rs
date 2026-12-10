//! Clean-room pure-Rust deterministic SIMD WebNN CPU backend.

#![cfg_attr(windows, forbid(unsafe_code))]
#![cfg_attr(not(windows), deny(unsafe_code))]

pub mod backend;
pub mod kernels;
pub mod p64_mmap;
pub mod tensor_data;

pub use backend::{CpuCompiledGraph, CpuWebNnBackend};
pub use p64_mmap::{
    P64MmapBacking, P64MmapError, apply_p64_linear_f32, decode_p64_slice_to_f32,
    open_p64_vault_mmap,
};
pub use webnn_core::{
    BackendError, CompiledGraph, MlOpSupportLimits, TensorBacking, TensorBackingMut, WebNnBackend,
};
