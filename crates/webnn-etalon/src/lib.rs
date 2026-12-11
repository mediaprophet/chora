//! Clean-room Etalon WebGPU/WGSL-Forge WebNN GPU backend and optional NPU adapters.

#![cfg_attr(
    not(any(feature = "directml", feature = "coreml")),
    forbid(unsafe_code)
)]
#![cfg_attr(any(feature = "directml", feature = "coreml"), deny(unsafe_code))]

pub mod compiler;
pub mod device;
pub mod npu;
pub mod p64_upload;
pub mod wgsl_kernels;

use std::sync::Arc;

use host_capabilities::net_storage::{MlDeviceType, MlPowerPreference};
pub use webnn_core::{
    BackendError, CompiledGraph, GpuExportedTensorHandle, MlGraphIr, MlOpSupportLimits,
    MlTensorDescriptor, TensorBacking, TensorBackingMut, WebNnBackend,
};

pub use compiler::EtalonCompiledGraph;
pub use device::{AdapterProbe, AdapterProbeResult, EtalonWebNnDevice, PipelineCacheStats};
pub use npu::{NpuAdapter, NpuProbe, NpuProbeResult};

/// Clean-room Etalon WebGPU + WGSL-Forge implementation of [`WebNnBackend`].
#[derive(Debug)]
pub struct EtalonWebNnBackend {
    device: Arc<EtalonWebNnDevice>,
    device_type: MlDeviceType,
    limits: MlOpSupportLimits,
    npu: Option<NpuAdapter>,
}

impl EtalonWebNnBackend {
    /// Opens a physical hardware GPU backend (fails closed if no physical GPU adapter exists).
    pub fn new_gpu(power: MlPowerPreference) -> Result<Self, BackendError> {
        let device = Arc::new(EtalonWebNnDevice::new_gpu(power)?);
        Ok(Self {
            device,
            device_type: MlDeviceType::Gpu,
            limits: MlOpSupportLimits::standard_all(),
            npu: None,
        })
    }

    /// Creates a headless `Backends::NOOP` backend for CI lifecycle & Prism WGSL validation.
    pub fn new_noop() -> Self {
        Self {
            device: Arc::new(EtalonWebNnDevice::new_noop()),
            device_type: MlDeviceType::Gpu,
            limits: MlOpSupportLimits::standard_all(),
            npu: None,
        }
    }

    /// Opens a physical GPU backend when available, otherwise falls back to `Backends::NOOP`.
    /// Callers must inspect [`Self::is_hardware_gpu`] before claiming physical GPU execution.
    pub fn new_gpu_or_noop(power: MlPowerPreference) -> Self {
        let device = Arc::new(EtalonWebNnDevice::new_gpu_or_noop(power));
        Self {
            device,
            device_type: MlDeviceType::Gpu,
            limits: MlOpSupportLimits::standard_all(),
            npu: None,
        }
    }

    /// Binds to an existing `etalon::Device` + `etalon::Queue` (W3C `ML.createContext(GPUDevice)`).
    pub fn from_gpu_device(
        device: etalon::Device,
        queue: etalon::Queue,
        adapter_info: Option<etalon::AdapterInfo>,
    ) -> Self {
        Self {
            device: Arc::new(EtalonWebNnDevice::from_gpu_device(
                device,
                queue,
                adapter_info,
            )),
            device_type: MlDeviceType::Gpu,
            limits: MlOpSupportLimits::standard_all(),
            npu: None,
        }
    }

    /// Opens a hardware NPU backend (`directml` on Windows, `coreml` on Apple), failing closed
    /// with `CapabilityError::Unavailable` when NPU feature or hardware is absent.
    pub fn new_npu() -> Result<Self, BackendError> {
        let npu = NpuAdapter::try_open()?;
        let device = Arc::new(EtalonWebNnDevice::new_gpu_or_noop(
            MlPowerPreference::HighPerformance,
        ));
        Ok(Self {
            device,
            device_type: MlDeviceType::Npu,
            limits: MlOpSupportLimits::standard_all(),
            npu: Some(npu),
        })
    }

    pub fn device(&self) -> &Arc<EtalonWebNnDevice> {
        &self.device
    }

    pub fn is_hardware_gpu(&self) -> bool {
        self.device.is_hardware_gpu()
    }

    pub fn npu_adapter(&self) -> Option<&NpuAdapter> {
        self.npu.as_ref()
    }

    pub fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        self.device.pipeline_cache_stats()
    }
}

impl WebNnBackend for EtalonWebNnBackend {
    fn device_type(&self) -> MlDeviceType {
        self.device_type
    }

    fn supports_device(&self, device: MlDeviceType) -> bool {
        match device {
            MlDeviceType::Gpu => AdapterProbe::available(),
            MlDeviceType::Npu => NpuProbe::available(),
            MlDeviceType::Cpu => false,
        }
    }

    fn op_support_limits(&self) -> &MlOpSupportLimits {
        &self.limits
    }

    fn compile(&self, graph: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError> {
        let compiled = EtalonCompiledGraph::compile(Arc::clone(&self.device), graph)?;
        Ok(Box::new(compiled))
    }

    fn create_tensor(&self, desc: &MlTensorDescriptor) -> Result<u64, BackendError> {
        self.device.create_tensor(desc)
    }

    fn create_constant_tensor(
        &self,
        desc: &MlTensorDescriptor,
        backing: TensorBacking<'_>,
    ) -> Result<u64, BackendError> {
        self.device.create_constant_tensor(desc, backing)
    }

    fn write_tensor(&self, tensor_id: u64, bytes: &[u8]) -> Result<(), BackendError> {
        self.device.write_tensor(tensor_id, bytes)
    }

    fn read_tensor(&self, tensor_id: u64) -> Result<Vec<u8>, BackendError> {
        self.device.read_tensor(tensor_id)
    }

    fn read_tensor_into(&self, tensor_id: u64, dst: &mut [u8]) -> Result<(), BackendError> {
        self.device.read_tensor_into(tensor_id, dst)
    }

    fn export_to_gpu(&self, tensor_id: u64) -> Result<GpuExportedTensorHandle, BackendError> {
        self.device.export_to_gpu(tensor_id)
    }

    fn destroy_tensor(&self, tensor_id: u64) -> Result<(), BackendError> {
        self.device.destroy_tensor(tensor_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use webnn_core::{
        MlConstantPayload, MlNode, MlOp, MlOperand, MlOperandDataType, MlOperandDescriptor,
        MlOperandKind,
    };

    fn make_add_relu_graph() -> MlGraphIr {
        MlGraphIr {
            operands: vec![
                MlOperand {
                    id: 0,
                    kind: MlOperandKind::Input {
                        name: "x".to_string(),
                    },
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                },
                MlOperand {
                    id: 1,
                    kind: MlOperandKind::Constant,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 2]),
                },
                MlOperand {
                    id: 2,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                },
                MlOperand {
                    id: 3,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                },
            ],
            nodes: vec![
                MlNode {
                    id: 0,
                    op: MlOp::Add,
                    inputs: vec![0, 1],
                    outputs: vec![2],
                    label: "add".to_string(),
                },
                MlNode {
                    id: 1,
                    op: MlOp::Relu,
                    inputs: vec![2],
                    outputs: vec![3],
                    label: "relu".to_string(),
                },
            ],
            inputs: vec![("x".to_string(), 0)],
            outputs: vec![("y".to_string(), 3)],
            constants: vec![(
                1,
                MlConstantPayload::Bytes(Arc::from(
                    [1.0f32, -5.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<u8>>(),
                )),
            )],
            fused: false,
        }
    }

    #[test]
    fn backend_compiles_caches_and_executes_when_gpu_available() {
        let backend = EtalonWebNnBackend::new_gpu_or_noop(MlPowerPreference::Default);
        let graph = make_add_relu_graph();

        let compiled1 = backend.compile(&graph).expect("compile graph 1");
        let stats1 = backend.pipeline_cache_stats();
        assert_eq!(stats1.cached_entries, 2);
        assert_eq!(stats1.misses, 2);
        assert_eq!(stats1.hits, 0);

        // Compiling a second time hits the blake3-keyed pipeline cache deterministically.
        let _compiled2 = backend.compile(&graph).expect("compile graph 2");
        let stats2 = backend.pipeline_cache_stats();
        assert_eq!(stats2.cached_entries, 2);
        assert_eq!(stats2.misses, 2);
        assert_eq!(stats2.hits, 2);

        let x_bytes: Vec<u8> = [2.0f32, 3.0, -4.0, 6.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let outs = compiled1
            .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
            .expect("compute");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].0, "y");
        assert_eq!(outs[0].1.len(), 16);

        if backend.is_hardware_gpu() {
            let actual: Vec<f32> = outs[0]
                .1
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            // [2+1, 3-5, -4+1, 6-5] = [3, -2, -3, 1] -> relu -> [3, 0, 0, 1]
            assert_eq!(actual, vec![3.0, 0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn create_context_from_gpu_device_roundtrip() {
        let (device, queue) = etalon::Device::noop(&etalon::DeviceDescriptor::default());
        let backend = EtalonWebNnBackend::from_gpu_device(device, queue, None);
        assert!(!backend.is_hardware_gpu());
        assert_eq!(backend.device_type(), MlDeviceType::Gpu);
    }
}
