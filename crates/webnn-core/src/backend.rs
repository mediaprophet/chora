//! Shared clean-room trait contract between `webnn-core`, `webnn-cpu`, and `webnn-etalon`.

use crate::types::{
    GpuExportedTensorHandle, MlGraphIr, MlOpSupportLimits, MlTensorDescriptor, P64TensorSliceRef,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::MlDeviceType;
use thiserror::Error;

/// Unified error surface for WebNN backends.
#[derive(Debug, Error)]
pub enum BackendError {
    #[error("capability error: {0}")]
    Capability(#[from] CapabilityError),
    #[error("unsupported WebNN device: {0:?}")]
    UnsupportedDevice(MlDeviceType),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("graph compilation failed: {0}")]
    Compile(String),
    #[error("graph execution failed: {0}")]
    Execution(String),
    #[error("tensor error: {0}")]
    Tensor(String),
    #[error("GPU device lost: {0}")]
    DeviceLost(String),
    #[error("out of memory: {0}")]
    OutOfMemory(String),
}

/// Immutable input tensor backing passed to `CompiledGraph::dispatch` or `create_constant_tensor`.
#[derive(Clone, Copy, Debug)]
pub enum TensorBacking<'a> {
    HostBytes(&'a [u8]),
    P64Slice {
        bytes: &'a [u8],
        slice_ref: &'a P64TensorSliceRef,
    },
    Resident(u64),
}

impl<'a> TensorBacking<'a> {
    pub fn as_host_bytes(&self) -> Option<&'a [u8]> {
        match self {
            Self::HostBytes(bytes) => Some(bytes),
            Self::P64Slice { bytes, .. } => Some(bytes),
            Self::Resident(_) => None,
        }
    }
}

/// Mutable output tensor backing passed to `CompiledGraph::dispatch`.
#[derive(Debug)]
pub enum TensorBackingMut<'a> {
    HostBytes(&'a mut [u8]),
    Resident(u64),
}

/// Compiled backend-specific executable graph.
pub trait CompiledGraph: Send + Sync {
    fn input_names(&self) -> &[String];
    fn output_names(&self) -> &[String];

    /// Execute the graph using borrowed host buffers and/or backend-resident `MLTensor` handles.
    fn dispatch(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
        outputs: &mut [(&str, TensorBackingMut<'_>)],
    ) -> Result<(), BackendError>;

    /// Convenience helper allocating owned output byte vectors for every graph output.
    fn compute(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
    ) -> Result<Vec<(String, Vec<u8>)>, BackendError>;
}

/// Clean-room execution backend for W3C WebNN (`Cpu`, `Gpu`, or `Npu`).
pub trait WebNnBackend: Send + Sync {
    fn device_type(&self) -> MlDeviceType;
    fn supports_device(&self, device: MlDeviceType) -> bool;
    fn op_support_limits(&self) -> &MlOpSupportLimits;

    fn compile(&self, graph: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError>;

    fn create_tensor(&self, desc: &MlTensorDescriptor) -> Result<u64, BackendError>;

    fn create_constant_tensor(
        &self,
        desc: &MlTensorDescriptor,
        backing: TensorBacking<'_>,
    ) -> Result<u64, BackendError>;

    fn write_tensor(&self, tensor_id: u64, bytes: &[u8]) -> Result<(), BackendError>;
    fn read_tensor(&self, tensor_id: u64) -> Result<Vec<u8>, BackendError>;
    fn read_tensor_into(&self, tensor_id: u64, dst: &mut [u8]) -> Result<(), BackendError>;
    fn export_to_gpu(&self, tensor_id: u64) -> Result<GpuExportedTensorHandle, BackendError>;
    fn destroy_tensor(&self, tensor_id: u64) -> Result<(), BackendError>;
}
