//! W3C WebNN host capability, `MLContext` timeline, and `MLTensor` / `exportToGPU` lifecycle.

use crate::backend::{BackendError, CompiledGraph, TensorBacking, TensorBackingMut, WebNnBackend};
use crate::types::{GpuExportedTensorHandle, MlOpSupportLimits, MlTensorDescriptor, P64ByteSource};
use browser_abi::ipc::CallerContext;
use hashbrown::HashMap;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    MlDeviceType, MlPowerPreference, PermissionCapability, PermissionDecision, PermissionKind,
    WebNnCapability,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Errors raised by `MlContext` / `MlTensor` lifecycle operations.
#[derive(Debug, Error)]
pub enum ContextError {
    #[error("TypeError: {0}")]
    TypeError(String),
    #[error("InvalidStateError: {0}")]
    InvalidStateError(String),
    #[error("DataError: {0}")]
    DataError(String),
    #[error("OperationError: {0}")]
    OperationError(String),
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
}

/// Host capability implementation gating `WebNnCapability::create_context` on `CallerContext`
/// and optional `PermissionCapability` (`PermissionKind::WebNn`).
pub struct WebNnHost {
    backends: HashMap<MlDeviceType, Arc<dyn WebNnBackend>>,
    next_context_id: AtomicU64,
    active_contexts: Mutex<HashMap<u64, Arc<MlContext>>>,
    permission_enforced: bool,
}

impl WebNnHost {
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
            next_context_id: AtomicU64::new(1),
            active_contexts: Mutex::new(HashMap::new()),
            permission_enforced: false,
        }
    }

    pub fn with_permission_enforcement(mut self, enforce: bool) -> Self {
        self.permission_enforced = enforce;
        self
    }

    pub fn register_backend(&mut self, backend: Arc<dyn WebNnBackend>) {
        let device = backend.device_type();
        if backend.supports_device(device) {
            self.backends.insert(device, backend);
        }
    }

    /// Authorize and create a live [`MlContext`] against an optional permission checker.
    pub fn create_context_checked(
        &mut self,
        caller: &CallerContext,
        device: MlDeviceType,
        power: MlPowerPreference,
        permissions: Option<&dyn PermissionCapability>,
    ) -> Result<Arc<MlContext>, CapabilityError> {
        if caller.origin.trim().is_empty()
            || caller.webview.trim().is_empty()
            || caller.pipeline.trim().is_empty()
        {
            return Err(CapabilityError::InvalidContext);
        }
        if let Some(perms) = permissions {
            let decision = perms.query_permission(caller, PermissionKind::WebNn);
            match decision {
                PermissionDecision::Denied => return Err(CapabilityError::Denied),
                PermissionDecision::Prompt if self.permission_enforced => {
                    return Err(CapabilityError::Denied);
                }
                PermissionDecision::Granted | PermissionDecision::Prompt => {}
            }
        }
        let backend = self
            .backends
            .get(&device)
            .filter(|b| b.supports_device(device))
            .cloned()
            .ok_or(CapabilityError::Unavailable)?;

        let id = self.next_context_id.fetch_add(1, Ordering::Relaxed);
        let ctx = Arc::new(MlContext {
            id,
            device_type: device,
            power_preference: power,
            origin: caller.origin.clone(),
            backend,
            destroyed: AtomicBool::new(false),
            fusion_enabled: AtomicBool::new(true),
            next_tensor_id: AtomicU64::new(1),
            tensors: Mutex::new(HashMap::new()),
        });
        if let Ok(mut guard) = self.active_contexts.lock() {
            guard.insert(id, Arc::clone(&ctx));
        }
        Ok(ctx)
    }

    pub fn context(&self, id: u64) -> Option<Arc<MlContext>> {
        self.active_contexts.lock().ok()?.get(&id).cloned()
    }
}

impl Default for WebNnHost {
    fn default() -> Self {
        Self::new()
    }
}

impl WebNnCapability for WebNnHost {
    fn create_context(
        &mut self,
        caller: &CallerContext,
        device: MlDeviceType,
        power: MlPowerPreference,
    ) -> Result<u64, CapabilityError> {
        let ctx = self.create_context_checked(caller, device, power, None)?;
        Ok(ctx.id)
    }

    fn supports_device(&self, device: MlDeviceType) -> bool {
        self.backends
            .get(&device)
            .is_some_and(|b| b.supports_device(device))
    }
}

#[derive(Clone, Debug)]
struct MlTensorRecord {
    backend_tensor_id: u64,
    descriptor: MlTensorDescriptor,
    exportable: bool,
    exported_to_gpu: bool,
    destroyed: bool,
}

/// Handle to a WebNN `MLTensor` owned by an [`MlContext`].
#[derive(Clone, Debug)]
pub struct MlTensor {
    pub id: u64,
    pub context_id: u64,
    pub descriptor: MlTensorDescriptor,
    pub exportable: bool,
}

/// Live W3C `MLContext` owning timeline-ordered tensor operations and graph dispatch.
pub struct MlContext {
    id: u64,
    device_type: MlDeviceType,
    power_preference: MlPowerPreference,
    origin: String,
    backend: Arc<dyn WebNnBackend>,
    destroyed: AtomicBool,
    fusion_enabled: AtomicBool,
    next_tensor_id: AtomicU64,
    tensors: Mutex<HashMap<u64, MlTensorRecord>>,
}

impl MlContext {
    /// Construct a standalone `MlContext` directly around a backend (for tests or local embedders).
    pub fn from_backend(
        backend: Arc<dyn WebNnBackend>,
        power_preference: MlPowerPreference,
        origin: impl Into<String>,
    ) -> Self {
        Self {
            id: 1,
            device_type: backend.device_type(),
            power_preference,
            origin: origin.into(),
            backend,
            destroyed: AtomicBool::new(false),
            fusion_enabled: AtomicBool::new(true),
            next_tensor_id: AtomicU64::new(1),
            tensors: Mutex::new(HashMap::new()),
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn device_type(&self) -> MlDeviceType {
        self.device_type
    }

    pub fn power_preference(&self) -> MlPowerPreference {
        self.power_preference
    }

    pub fn origin(&self) -> &str {
        &self.origin
    }

    pub fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    pub fn backend(&self) -> &Arc<dyn WebNnBackend> {
        &self.backend
    }

    pub fn op_support_limits(&self) -> &MlOpSupportLimits {
        self.backend.op_support_limits()
    }

    pub fn fusion_enabled(&self) -> bool {
        self.fusion_enabled.load(Ordering::Acquire)
    }

    pub fn set_fusion_enabled(&self, enabled: bool) {
        self.fusion_enabled.store(enabled, Ordering::Release);
    }

    fn ensure_alive(&self) -> Result<(), ContextError> {
        if self.is_destroyed() {
            return Err(ContextError::InvalidStateError(
                "MLContext has been destroyed".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_tensor_descriptor(&self, desc: &MlTensorDescriptor) -> Result<(), ContextError> {
        let limits = self.backend.op_support_limits();
        let op_desc = crate::types::MlOperandDescriptor::new(desc.data_type, desc.shape.clone());
        let expected_limits = if desc.constant {
            &limits.constant
        } else {
            &limits.input
        };
        if !expected_limits.data_types.contains(&desc.data_type) {
            return Err(ContextError::TypeError(format!(
                "unsupported tensor dataType {:?}",
                desc.data_type
            )));
        }
        if !expected_limits.rank_range.contains(op_desc.rank()) {
            return Err(ContextError::TypeError(format!(
                "unsupported tensor rank {} (allowed {}..={})",
                op_desc.rank(),
                expected_limits.rank_range.min,
                expected_limits.rank_range.max
            )));
        }
        let byte_len = desc.byte_len().ok_or_else(|| {
            ContextError::TypeError("tensor byte length overflows usize".to_string())
        })?;
        if byte_len as u64 > limits.max_tensor_byte_length {
            return Err(ContextError::TypeError(format!(
                "tensor byte length {} exceeds maxTensorByteLength {}",
                byte_len, limits.max_tensor_byte_length
            )));
        }
        Ok(())
    }

    pub fn create_tensor(&self, desc: MlTensorDescriptor) -> Result<MlTensor, ContextError> {
        self.ensure_alive()?;
        if desc.constant {
            return Err(ContextError::TypeError(
                "createTensor cannot create constant tensor; use createConstantTensor".to_string(),
            ));
        }
        self.validate_tensor_descriptor(&desc)?;
        let backend_tensor_id = self.backend.create_tensor(&desc)?;
        let id = self.next_tensor_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .tensors
            .lock()
            .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
        guard.insert(
            id,
            MlTensorRecord {
                backend_tensor_id,
                descriptor: desc.clone(),
                exportable: false,
                exported_to_gpu: false,
                destroyed: false,
            },
        );
        Ok(MlTensor {
            id,
            context_id: self.id,
            descriptor: desc,
            exportable: false,
        })
    }

    pub fn create_exportable_tensor(
        &self,
        desc: MlTensorDescriptor,
    ) -> Result<MlTensor, ContextError> {
        self.ensure_alive()?;
        if desc.constant || desc.readable || desc.writable {
            return Err(ContextError::TypeError(
                "exportable MLTensor must not set readable, writable, or constant".to_string(),
            ));
        }
        self.validate_tensor_descriptor(&desc)?;
        let backend_tensor_id = self.backend.create_tensor(&desc)?;
        let id = self.next_tensor_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .tensors
            .lock()
            .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
        guard.insert(
            id,
            MlTensorRecord {
                backend_tensor_id,
                descriptor: desc.clone(),
                exportable: true,
                exported_to_gpu: false,
                destroyed: false,
            },
        );
        Ok(MlTensor {
            id,
            context_id: self.id,
            descriptor: desc,
            exportable: true,
        })
    }

    pub fn create_constant_tensor(
        &self,
        mut desc: MlTensorDescriptor,
        bytes: &[u8],
    ) -> Result<MlTensor, ContextError> {
        self.ensure_alive()?;
        if desc.readable || desc.writable {
            return Err(ContextError::TypeError(
                "constant MLTensor must not be readable or writable".to_string(),
            ));
        }
        desc.constant = true;
        self.validate_tensor_descriptor(&desc)?;
        let expected_len = desc
            .byte_len()
            .ok_or_else(|| ContextError::TypeError("tensor byte length overflow".to_string()))?;
        if bytes.len() != expected_len {
            return Err(ContextError::DataError(format!(
                "constant tensor byte length mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }
        let backend_tensor_id = self
            .backend
            .create_constant_tensor(&desc, TensorBacking::HostBytes(bytes))?;
        let id = self.next_tensor_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .tensors
            .lock()
            .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
        guard.insert(
            id,
            MlTensorRecord {
                backend_tensor_id,
                descriptor: desc.clone(),
                exportable: false,
                exported_to_gpu: false,
                destroyed: false,
            },
        );
        Ok(MlTensor {
            id,
            context_id: self.id,
            descriptor: desc,
            exportable: false,
        })
    }

    /// Create a read-only constant `MLTensor` backed directly by a zero-copy `.p64` slice.
    pub fn create_p64_constant_tensor(
        &self,
        mut desc: MlTensorDescriptor,
        source: &dyn P64ByteSource,
    ) -> Result<MlTensor, ContextError> {
        self.ensure_alive()?;
        desc.constant = true;
        desc.readable = false;
        desc.writable = false;
        self.validate_tensor_descriptor(&desc)?;
        let backing = TensorBacking::P64Slice {
            bytes: source.as_bytes(),
            slice_ref: source.slice_ref(),
        };
        let backend_tensor_id = self.backend.create_constant_tensor(&desc, backing)?;
        let id = self.next_tensor_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .tensors
            .lock()
            .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
        guard.insert(
            id,
            MlTensorRecord {
                backend_tensor_id,
                descriptor: desc.clone(),
                exportable: false,
                exported_to_gpu: false,
                destroyed: false,
            },
        );
        Ok(MlTensor {
            id,
            context_id: self.id,
            descriptor: desc,
            exportable: false,
        })
    }

    pub fn write_tensor(&self, tensor: &MlTensor, bytes: &[u8]) -> Result<(), ContextError> {
        self.ensure_alive()?;
        if tensor.context_id != self.id {
            return Err(ContextError::TypeError(
                "MLTensor belongs to a different MLContext".to_string(),
            ));
        }
        let backend_id = {
            let guard = self
                .tensors
                .lock()
                .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
            let rec = guard
                .get(&tensor.id)
                .ok_or_else(|| ContextError::InvalidStateError("unknown MLTensor".to_string()))?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(
                    "cannot write to destroyed MLTensor".to_string(),
                ));
            }
            if !rec.descriptor.writable || rec.descriptor.constant {
                return Err(ContextError::TypeError(
                    "MLTensor is not writable".to_string(),
                ));
            }
            if rec.exported_to_gpu {
                return Err(ContextError::InvalidStateError(
                    "cannot write to MLTensor exported to WebGPU".to_string(),
                ));
            }
            let expected = rec.descriptor.byte_len().unwrap_or(0);
            if bytes.len() != expected {
                return Err(ContextError::DataError(format!(
                    "writeTensor byte length mismatch: expected {expected}, got {}",
                    bytes.len()
                )));
            }
            rec.backend_tensor_id
        };
        self.backend.write_tensor(backend_id, bytes)?;
        Ok(())
    }

    pub fn read_tensor(&self, tensor: &MlTensor) -> Result<Vec<u8>, ContextError> {
        self.ensure_alive()?;
        if tensor.context_id != self.id {
            return Err(ContextError::TypeError(
                "MLTensor belongs to a different MLContext".to_string(),
            ));
        }
        let backend_id = {
            let guard = self
                .tensors
                .lock()
                .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
            let rec = guard
                .get(&tensor.id)
                .ok_or_else(|| ContextError::InvalidStateError("unknown MLTensor".to_string()))?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(
                    "cannot read destroyed MLTensor".to_string(),
                ));
            }
            if !rec.descriptor.readable {
                return Err(ContextError::TypeError(
                    "MLTensor is not readable".to_string(),
                ));
            }
            if rec.exported_to_gpu {
                return Err(ContextError::InvalidStateError(
                    "cannot read MLTensor exported to WebGPU".to_string(),
                ));
            }
            rec.backend_tensor_id
        };
        Ok(self.backend.read_tensor(backend_id)?)
    }

    /// BYOB `readTensor(tensor, outputBufferView)` filling caller-owned `dst` without extra allocation.
    pub fn read_tensor_into(&self, tensor: &MlTensor, dst: &mut [u8]) -> Result<(), ContextError> {
        self.ensure_alive()?;
        if tensor.context_id != self.id {
            return Err(ContextError::TypeError(
                "MLTensor belongs to a different MLContext".to_string(),
            ));
        }
        let backend_id = {
            let guard = self
                .tensors
                .lock()
                .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
            let rec = guard
                .get(&tensor.id)
                .ok_or_else(|| ContextError::InvalidStateError("unknown MLTensor".to_string()))?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(
                    "cannot read destroyed MLTensor".to_string(),
                ));
            }
            if !rec.descriptor.readable {
                return Err(ContextError::TypeError(
                    "MLTensor is not readable".to_string(),
                ));
            }
            let expected = rec.descriptor.byte_len().unwrap_or(0);
            if dst.len() < expected {
                return Err(ContextError::TypeError(format!(
                    "BYOB buffer too small: need {expected} bytes, got {}",
                    dst.len()
                )));
            }
            rec.backend_tensor_id
        };
        self.backend.read_tensor_into(backend_id, dst)?;
        Ok(())
    }

    pub fn export_to_gpu(
        &self,
        tensor: &MlTensor,
    ) -> Result<GpuExportedTensorHandle, ContextError> {
        self.ensure_alive()?;
        if tensor.context_id != self.id {
            return Err(ContextError::TypeError(
                "MLTensor belongs to a different MLContext".to_string(),
            ));
        }
        let backend_id = {
            let mut guard = self
                .tensors
                .lock()
                .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
            let rec = guard
                .get_mut(&tensor.id)
                .ok_or_else(|| ContextError::InvalidStateError("unknown MLTensor".to_string()))?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(
                    "cannot export destroyed MLTensor".to_string(),
                ));
            }
            if !rec.exportable {
                return Err(ContextError::TypeError(
                    "MLTensor was not created as exportable".to_string(),
                ));
            }
            if rec.exported_to_gpu {
                return Err(ContextError::InvalidStateError(
                    "MLTensor is already exported to WebGPU".to_string(),
                ));
            }
            rec.exported_to_gpu = true;
            rec.backend_tensor_id
        };
        Ok(self.backend.export_to_gpu(backend_id)?)
    }

    /// Idempotent `MLTensor.destroy()` (calling twice is a safe no-op).
    pub fn destroy_tensor(&self, tensor: &MlTensor) -> Result<(), ContextError> {
        if tensor.context_id != self.id {
            return Err(ContextError::TypeError(
                "MLTensor belongs to a different MLContext".to_string(),
            ));
        }
        let backend_id = {
            let mut guard = self
                .tensors
                .lock()
                .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;
            let Some(rec) = guard.get_mut(&tensor.id) else {
                return Ok(());
            };
            if rec.destroyed {
                return Ok(());
            }
            rec.destroyed = true;
            rec.backend_tensor_id
        };
        self.backend.destroy_tensor(backend_id)?;
        Ok(())
    }

    /// Execute a compiled graph with resident `MLTensor` inputs and outputs.
    pub fn dispatch(
        &self,
        graph: &dyn CompiledGraph,
        inputs: &[(&str, &MlTensor)],
        outputs: &[(&str, &MlTensor)],
    ) -> Result<(), ContextError> {
        self.ensure_alive()?;
        let guard = self
            .tensors
            .lock()
            .map_err(|_| ContextError::OperationError("tensor table poisoned".to_string()))?;

        let mut input_ids = Vec::with_capacity(inputs.len());
        let mut seen_input_ids = Vec::with_capacity(inputs.len());
        for &(name, tensor) in inputs {
            if tensor.context_id != self.id {
                return Err(ContextError::TypeError(format!(
                    "input tensor '{name}' belongs to a different MLContext"
                )));
            }
            let rec = guard.get(&tensor.id).ok_or_else(|| {
                ContextError::InvalidStateError(format!("unknown input MLTensor '{name}'"))
            })?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(format!(
                    "input MLTensor '{name}' has been destroyed"
                )));
            }
            if rec.exported_to_gpu {
                return Err(ContextError::InvalidStateError(format!(
                    "input MLTensor '{name}' is exported to WebGPU"
                )));
            }
            seen_input_ids.push(tensor.id);
            input_ids.push((name, TensorBacking::Resident(rec.backend_tensor_id)));
        }

        let mut output_ids = Vec::with_capacity(outputs.len());
        let mut seen_output_ids = Vec::with_capacity(outputs.len());
        for &(name, tensor) in outputs {
            if tensor.context_id != self.id {
                return Err(ContextError::TypeError(format!(
                    "output tensor '{name}' belongs to a different MLContext"
                )));
            }
            if seen_input_ids.contains(&tensor.id) || seen_output_ids.contains(&tensor.id) {
                return Err(ContextError::TypeError(format!(
                    "output tensor '{name}' aliases another input or output MLTensor"
                )));
            }
            let rec = guard.get(&tensor.id).ok_or_else(|| {
                ContextError::InvalidStateError(format!("unknown output MLTensor '{name}'"))
            })?;
            if rec.destroyed {
                return Err(ContextError::InvalidStateError(format!(
                    "output MLTensor '{name}' has been destroyed"
                )));
            }
            if rec.descriptor.constant {
                return Err(ContextError::TypeError(format!(
                    "cannot dispatch output into constant MLTensor '{name}'"
                )));
            }
            if rec.exported_to_gpu {
                return Err(ContextError::InvalidStateError(format!(
                    "output MLTensor '{name}' is exported to WebGPU"
                )));
            }
            seen_output_ids.push(tensor.id);
            output_ids.push((name, TensorBackingMut::Resident(rec.backend_tensor_id)));
        }
        drop(guard);

        graph.dispatch(&input_ids, &mut output_ids)?;
        Ok(())
    }

    /// Idempotent `MLContext.destroy()` releasing all backend tensors.
    pub fn destroy(&self) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Ok(mut guard) = self.tensors.lock() {
            for rec in guard.values_mut() {
                if !rec.destroyed {
                    rec.destroyed = true;
                    let _ = self.backend.destroy_tensor(rec.backend_tensor_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MlGraphIr, MlOperandDataType};

    struct MockBackend {
        limits: MlOpSupportLimits,
        next_id: AtomicU64,
        tensors: Mutex<HashMap<u64, (MlTensorDescriptor, Vec<u8>)>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                limits: MlOpSupportLimits::standard_all(),
                next_id: AtomicU64::new(1),
                tensors: Mutex::new(HashMap::new()),
            }
        }
    }

    struct MockGraph;
    impl CompiledGraph for MockGraph {
        fn input_names(&self) -> &[String] {
            &[]
        }
        fn output_names(&self) -> &[String] {
            &[]
        }
        fn dispatch(
            &self,
            _inputs: &[(&str, TensorBacking<'_>)],
            _outputs: &mut [(&str, TensorBackingMut<'_>)],
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn compute(
            &self,
            _inputs: &[(&str, TensorBacking<'_>)],
        ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
            Ok(Vec::new())
        }
    }

    impl WebNnBackend for MockBackend {
        fn device_type(&self) -> MlDeviceType {
            MlDeviceType::Cpu
        }
        fn supports_device(&self, device: MlDeviceType) -> bool {
            device == MlDeviceType::Cpu
        }
        fn op_support_limits(&self) -> &MlOpSupportLimits {
            &self.limits
        }
        fn compile(&self, _graph: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError> {
            Ok(Box::new(MockGraph))
        }
        fn create_tensor(&self, desc: &MlTensorDescriptor) -> Result<u64, BackendError> {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let len = desc.byte_len().unwrap_or(0);
            self.tensors
                .lock()
                .unwrap()
                .insert(id, (desc.clone(), vec![0u8; len]));
            Ok(id)
        }
        fn create_constant_tensor(
            &self,
            desc: &MlTensorDescriptor,
            backing: TensorBacking<'_>,
        ) -> Result<u64, BackendError> {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let bytes = backing.as_host_bytes().unwrap_or(&[]).to_vec();
            self.tensors
                .lock()
                .unwrap()
                .insert(id, (desc.clone(), bytes));
            Ok(id)
        }
        fn write_tensor(&self, tensor_id: u64, bytes: &[u8]) -> Result<(), BackendError> {
            let mut guard = self.tensors.lock().unwrap();
            let entry = guard
                .get_mut(&tensor_id)
                .ok_or_else(|| BackendError::Tensor("missing".into()))?;
            entry.1.copy_from_slice(bytes);
            Ok(())
        }
        fn read_tensor(&self, tensor_id: u64) -> Result<Vec<u8>, BackendError> {
            let guard = self.tensors.lock().unwrap();
            let entry = guard
                .get(&tensor_id)
                .ok_or_else(|| BackendError::Tensor("missing".into()))?;
            Ok(entry.1.clone())
        }
        fn read_tensor_into(&self, tensor_id: u64, dst: &mut [u8]) -> Result<(), BackendError> {
            let guard = self.tensors.lock().unwrap();
            let entry = guard
                .get(&tensor_id)
                .ok_or_else(|| BackendError::Tensor("missing".into()))?;
            dst[..entry.1.len()].copy_from_slice(&entry.1);
            Ok(())
        }
        fn export_to_gpu(&self, tensor_id: u64) -> Result<GpuExportedTensorHandle, BackendError> {
            let guard = self.tensors.lock().unwrap();
            let entry = guard
                .get(&tensor_id)
                .ok_or_else(|| BackendError::Tensor("missing".into()))?;
            Ok(GpuExportedTensorHandle {
                tensor_id,
                descriptor: entry.0.clone(),
                zero_copy_handle: None,
                gpu_buffer_id: Some(browser_abi::gpu::GenerationalResourceId {
                    index: tensor_id as u32,
                    epoch: 1,
                }),
            })
        }
        fn destroy_tensor(&self, tensor_id: u64) -> Result<(), BackendError> {
            self.tensors.lock().unwrap().remove(&tensor_id);
            Ok(())
        }
    }

    struct DenyPerms;
    impl PermissionCapability for DenyPerms {
        fn query_permission(&self, _: &CallerContext, _: PermissionKind) -> PermissionDecision {
            PermissionDecision::Denied
        }
        fn request_permission(
            &mut self,
            _: &CallerContext,
            _: PermissionKind,
        ) -> Result<PermissionDecision, CapabilityError> {
            Ok(PermissionDecision::Denied)
        }
    }

    fn test_caller(origin: &str) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "w1".into(),
            pipeline: "p1".into(),
            navigation_epoch: [2; 16],
            origin: origin.into(),
            private_browsing: false,
        }
    }

    #[test]
    fn capability_origin_and_permission_gating() {
        let mut host = WebNnHost::new();
        host.register_backend(Arc::new(MockBackend::new()));

        assert!(host.supports_device(MlDeviceType::Cpu));
        assert!(!host.supports_device(MlDeviceType::Gpu));

        let bad_caller = test_caller("");
        assert_eq!(
            host.create_context(&bad_caller, MlDeviceType::Cpu, MlPowerPreference::Default),
            Err(CapabilityError::InvalidContext)
        );

        let good_caller = test_caller("https://example.org");
        assert!(matches!(
            host.create_context_checked(
                &good_caller,
                MlDeviceType::Cpu,
                MlPowerPreference::Default,
                Some(&DenyPerms),
            ),
            Err(CapabilityError::Denied)
        ));

        let ctx_id = host
            .create_context(&good_caller, MlDeviceType::Cpu, MlPowerPreference::LowPower)
            .expect("valid cpu context");
        assert!(host.context(ctx_id).is_some());
    }

    #[test]
    fn tensor_lifecycle_and_export_fail_closed() {
        let ctx = MlContext::from_backend(
            Arc::new(MockBackend::new()),
            MlPowerPreference::Default,
            "https://example.org",
        );

        let rw = ctx
            .create_tensor(MlTensorDescriptor {
                data_type: MlOperandDataType::Float32,
                shape: vec![2],
                readable: true,
                writable: true,
                constant: false,
            })
            .unwrap();
        ctx.write_tensor(&rw, &[0, 0, 0x80, 0x3f, 0, 0, 0, 0x40])
            .unwrap();
        assert_eq!(ctx.read_tensor(&rw).unwrap().len(), 8);

        // Destroy twice is idempotent; use after destroy fails closed
        ctx.destroy_tensor(&rw).unwrap();
        ctx.destroy_tensor(&rw).unwrap();
        assert!(ctx.write_tensor(&rw, &[0; 8]).is_err());
        assert!(ctx.read_tensor(&rw).is_err());

        // Exportable tensor roundtrip
        let exp = ctx
            .create_exportable_tensor(MlTensorDescriptor {
                data_type: MlOperandDataType::Float32,
                shape: vec![4],
                readable: false,
                writable: false,
                constant: false,
            })
            .unwrap();
        let exported = ctx.export_to_gpu(&exp).unwrap();
        assert_eq!(exported.tensor_id, exp.id);
        assert!(ctx.export_to_gpu(&exp).is_err());

        ctx.destroy();
        assert!(
            ctx.create_tensor(MlTensorDescriptor {
                data_type: MlOperandDataType::Float32,
                shape: vec![1],
                readable: true,
                writable: true,
                constant: false,
            })
            .is_err()
        );
    }
}
