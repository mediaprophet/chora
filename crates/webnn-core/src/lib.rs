//! Clean-room W3C WebNN core IR, validation, optimization, `.p64` bridge, and WPT oracle.

#![forbid(unsafe_code)]

pub mod backend;
pub mod builder;
pub mod context;
pub mod dtype;
pub mod fusion;
pub mod p64_vault;
pub mod shape;
pub mod types;
pub mod wpt_harness;

pub use backend::{BackendError, CompiledGraph, TensorBacking, TensorBackingMut, WebNnBackend};
pub use builder::{MlGraph, MlGraphBuilder, MlOperandHandle};
pub use context::{ContextError, MlContext, MlTensor, WebNnHost};
pub use p64_vault::{P64MappedSlice, P64VaultError, P64WeightVault};
pub use shape::ValidationError;
pub use types::*;
