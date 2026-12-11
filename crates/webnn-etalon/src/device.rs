//! Etalon GPU device lifecycle, memory budget tracking, `MLTensor` buffer residency,
//! `exportToGPU` handles, staging buffer pool, and `blake3`-keyed pipeline cache.

use std::sync::{Arc, Mutex, mpsc};

use browser_abi::gpu::{
    DeviceLostReason, DeviceReadyState, GenerationalResourceId, GpuMemoryBudget,
    SurfacePixelFormat, ZeroCopyGpuHandle,
};
use etalon::{
    Adapter, AdapterInfo, Backend, Backends, BindGroupLayout, BindGroupLayoutEntry, Buffer,
    BufferDescriptor, BufferUsages, COPY_BUFFER_ALIGNMENT, CommandEncoderDescriptor,
    ComputePipeline, ComputePipelineDescriptor, Device, DeviceDescriptor, DeviceType, Features,
    Instance, InstanceDescriptor, Limits, MapMode, MemoryHints, NoopBackendOptions,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PollType, PowerPreference, Queue,
    RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource,
};
use hashbrown::{HashMap, HashSet};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::MlPowerPreference;
use webnn_core::{
    BackendError, GpuExportedTensorHandle, MlTensorDescriptor, P64TensorSliceRef, TensorBacking,
};

/// Default logical VRAM budget when adapter does not report a tighter limit (2 GiB).
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum number of reusable `MAP_READ` staging buffers retained in the pool.
const MAX_POOLED_STAGING_BUFFERS: usize = 8;

/// Result of probing the host for a hardware GPU adapter via `etalon`.
#[derive(Clone, Debug)]
pub struct AdapterProbeResult {
    pub available: bool,
    pub adapter_name: Option<String>,
    pub backend: Option<Backend>,
    pub device_type: Option<DeviceType>,
    pub limits: Option<Limits>,
}

/// Non-falsifying probe for physical `etalon` GPU adapters (never counts `Backends::NOOP`).
pub struct AdapterProbe;

impl AdapterProbe {
    /// Returns `true` iff at least one physical hardware GPU backend (Vulkan/DX12/Metal/GL)
    /// can enumerate or open an adapter on this host.
    pub fn available() -> bool {
        Self::probe(MlPowerPreference::Default).available
    }

    /// Probes the host GPU backends according to `power` preference.
    pub fn probe(power: MlPowerPreference) -> AdapterProbeResult {
        let hw_backends = hardware_backends();
        if hw_backends.is_empty() {
            return AdapterProbeResult {
                available: false,
                adapter_name: None,
                backend: None,
                device_type: None,
                limits: None,
            };
        }

        let instance = Instance::new(InstanceDescriptor {
            backends: hw_backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let options = RequestAdapterOptions {
            power_preference: to_etalon_power(power),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        };

        let adapter = pollster::block_on(instance.request_adapter(&options)).ok();
        match adapter {
            Some(adapter) => {
                let info = adapter.get_info();
                let limits = adapter.limits();
                AdapterProbeResult {
                    available: info.backend != Backend::Noop,
                    adapter_name: Some(info.name),
                    backend: Some(info.backend),
                    device_type: Some(info.device_type),
                    limits: Some(limits),
                }
            }
            None => AdapterProbeResult {
                available: false,
                adapter_name: None,
                backend: None,
                device_type: None,
                limits: None,
            },
        }
    }
}

fn hardware_backends() -> Backends {
    let all = Instance::enabled_backend_features();
    all.difference(Backends::NOOP)
}

const fn to_etalon_power(power: MlPowerPreference) -> PowerPreference {
    match power {
        MlPowerPreference::Default => PowerPreference::None,
        MlPowerPreference::HighPerformance => PowerPreference::HighPerformance,
        MlPowerPreference::LowPower => PowerPreference::LowPower,
    }
}

/// Rounds `byte_len` up to a non-zero multiple of `COPY_BUFFER_ALIGNMENT` (4 bytes).
#[inline]
pub fn align_buffer_size(byte_len: usize) -> u64 {
    let align = COPY_BUFFER_ALIGNMENT as usize;
    let min_len = byte_len.max(align);
    let rem = min_len % align;
    let aligned = if rem == 0 {
        min_len
    } else {
        min_len + (align - rem)
    };
    aligned as u64
}

/// Compiled compute pipeline paired with its explicit bind group layout and WGSL `blake3` hash.
#[derive(Debug)]
pub struct CachedPipeline {
    pub pipeline: ComputePipeline,
    pub bind_group_layout: BindGroupLayout,
    pub source_hash: [u8; 32],
    pub entry_point: String,
    pub prism_binding_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PipelineCacheKey {
    source_hash: [u8; 32],
    entry_point: String,
    layout_signature: Vec<(u32, bool)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCacheStats {
    pub cached_entries: usize,
    pub hits: usize,
    pub misses: usize,
}

#[derive(Debug)]
struct ResidentTensor {
    resource_id: GenerationalResourceId,
    descriptor: MlTensorDescriptor,
    byte_len: usize,
    allocated_bytes: u64,
    buffer: Buffer,
}

#[derive(Debug)]
struct BufferIdAllocator {
    next_index: u32,
    free: Vec<(u32, u32)>,
}

impl Default for BufferIdAllocator {
    fn default() -> Self {
        Self {
            next_index: 1,
            free: Vec::new(),
        }
    }
}

impl BufferIdAllocator {
    fn alloc(&mut self) -> GenerationalResourceId {
        if let Some((index, epoch)) = self.free.pop() {
            GenerationalResourceId {
                index,
                epoch: epoch.saturating_add(1).max(1),
            }
        } else {
            let index = self.next_index;
            self.next_index = self.next_index.saturating_add(1);
            GenerationalResourceId { index, epoch: 1 }
        }
    }

    fn release(&mut self, id: GenerationalResourceId) {
        self.free.push((id.index, id.epoch));
    }
}

#[derive(Debug)]
struct StagingEntry {
    capacity: u64,
    buffer: Buffer,
}

#[derive(Debug)]
struct DeviceRuntimeState {
    ready_state: DeviceReadyState,
    budget_bytes: u64,
    used_bytes: u64,
    next_tensor_id: u64,
    id_alloc: BufferIdAllocator,
    tensors: HashMap<u64, ResidentTensor>,
    destroyed_tensors: HashSet<u64>,
    pipeline_cache: HashMap<PipelineCacheKey, Arc<CachedPipeline>>,
    cache_hits: usize,
    cache_misses: usize,
    staging_pool: Vec<StagingEntry>,
}

impl DeviceRuntimeState {
    fn new(budget_bytes: u64) -> Self {
        let mut ready_state = DeviceReadyState::new();
        let _ = ready_state.mark_ready();
        Self {
            ready_state,
            budget_bytes: budget_bytes.max(1024),
            used_bytes: 0,
            next_tensor_id: 1,
            id_alloc: BufferIdAllocator::default(),
            tensors: HashMap::new(),
            destroyed_tensors: HashSet::new(),
            pipeline_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            staging_pool: Vec::new(),
        }
    }

    fn check_alive(&self) -> Result<(), BackendError> {
        if self.ready_state.lost {
            let msg = self
                .ready_state
                .pending
                .as_ref()
                .map(|(_, m)| m.clone())
                .unwrap_or_else(|| "Etalon GPU device lost".to_string());
            return Err(BackendError::DeviceLost(msg));
        }
        Ok(())
    }

    fn used_pct_after(&self, additional_bytes: u64) -> u8 {
        let total = self.used_bytes.saturating_add(additional_bytes);
        let pct = ((total as u128).saturating_mul(100)) / (self.budget_bytes as u128).max(1);
        pct.min(100) as u8
    }

    fn reserve_memory(&mut self, additional_bytes: u64) -> Result<(), BackendError> {
        self.check_alive()?;
        let pct = self.used_pct_after(additional_bytes);
        if GpuMemoryBudget::triggers_device_loss(pct) {
            let msg = format!(
                "VRAM usage {}% reached device-loss threshold ({}%)",
                pct,
                GpuMemoryBudget::DEVICE_LOSS_PCT
            );
            let _ = self
                .ready_state
                .record_loss(DeviceLostReason::Unknown, msg.clone());
            return Err(BackendError::DeviceLost(msg));
        }
        if !GpuMemoryBudget::allows_creation(pct) {
            return Err(BackendError::OutOfMemory(format!(
                "VRAM usage {}% reached creation limit ({}%)",
                pct,
                GpuMemoryBudget::CREATION_LIMIT_PCT
            )));
        }
        self.used_bytes = self.used_bytes.saturating_add(additional_bytes);
        Ok(())
    }

    fn release_memory(&mut self, bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
    }
}

/// Etalon GPU device & queue owner for W3C WebNN execution, tensor residency, and caching.
#[derive(Debug)]
pub struct EtalonWebNnDevice {
    instance: Option<Instance>,
    adapter: Option<Adapter>,
    device: Device,
    queue: Queue,
    adapter_info: AdapterInfo,
    is_noop: bool,
    state: Mutex<DeviceRuntimeState>,
}

impl EtalonWebNnDevice {
    /// Opens a real hardware GPU `EtalonWebNnDevice` via `etalon`.
    /// Fails closed with `CapabilityError::Unavailable` when no hardware adapter exists.
    pub fn new_gpu(power: MlPowerPreference) -> Result<Self, BackendError> {
        let hw_backends = hardware_backends();
        if hw_backends.is_empty() {
            return Err(BackendError::Capability(CapabilityError::Unavailable));
        }

        let instance = Instance::new(InstanceDescriptor {
            backends: hw_backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: to_etalon_power(power),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|_| BackendError::Capability(CapabilityError::Unavailable))?;

        let info = adapter.get_info();
        if info.backend == Backend::Noop {
            return Err(BackendError::Capability(CapabilityError::Unavailable));
        }

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("webnn-etalon-gpu"),
            required_features: Features::empty(),
            required_limits: limits,
            experimental_features: Default::default(),
            memory_hints: MemoryHints::Performance,
            trace: Default::default(),
            default_queue: Default::default(),
        }))
        .map_err(|_| BackendError::Capability(CapabilityError::Unavailable))?;

        Ok(Self {
            instance: Some(instance),
            adapter: Some(adapter),
            device,
            queue,
            adapter_info: info,
            is_noop: false,
            state: Mutex::new(DeviceRuntimeState::new(DEFAULT_VRAM_BUDGET_BYTES)),
        })
    }

    /// Creates a headless `Backends::NOOP` `EtalonWebNnDevice` for CI lifecycle & Prism validation.
    pub fn new_noop() -> Self {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::NOOP,
            backend_options: etalon::BackendOptions {
                noop: NoopBackendOptions::enabled(),
                ..Default::default()
            },
            ..InstanceDescriptor::new_without_display_handle()
        });
        let (device, queue) = Device::noop(&DeviceDescriptor {
            label: Some("webnn-etalon-noop"),
            required_features: Features::empty(),
            required_limits: Limits::default(),
            experimental_features: Default::default(),
            memory_hints: MemoryHints::default(),
            trace: Default::default(),
            default_queue: Default::default(),
        });
        let info = device.adapter_info();
        Self {
            instance: Some(instance),
            adapter: None,
            device,
            queue,
            adapter_info: info,
            is_noop: true,
            state: Mutex::new(DeviceRuntimeState::new(DEFAULT_VRAM_BUDGET_BYTES)),
        }
    }

    /// Opens a hardware GPU device when available, otherwise falls back to `Backends::NOOP`.
    /// Callers must check [`Self::is_hardware_gpu`] before claiming physical GPU execution.
    pub fn new_gpu_or_noop(power: MlPowerPreference) -> Self {
        Self::new_gpu(power).unwrap_or_else(|_| Self::new_noop())
    }

    /// Binds to an existing `etalon::Device` + `etalon::Queue` (W3C `ML.createContext(GPUDevice)`).
    pub fn from_gpu_device(
        device: Device,
        queue: Queue,
        adapter_info: Option<AdapterInfo>,
    ) -> Self {
        let info = adapter_info.unwrap_or_else(|| device.adapter_info());
        let is_noop = info.backend == Backend::Noop;
        Self {
            instance: None,
            adapter: None,
            device,
            queue,
            adapter_info: info,
            is_noop,
            state: Mutex::new(DeviceRuntimeState::new(DEFAULT_VRAM_BUDGET_BYTES)),
        }
    }

    pub fn is_noop(&self) -> bool {
        self.is_noop
    }

    pub fn is_hardware_gpu(&self) -> bool {
        !self.is_noop && self.adapter_info.backend != Backend::Noop
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    pub fn instance(&self) -> Option<&Instance> {
        self.instance.as_ref()
    }

    pub fn adapter(&self) -> Option<&Adapter> {
        self.adapter.as_ref()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Overrides the logical VRAM budget (useful for deterministic 95%/99% budget tests).
    pub fn set_memory_budget_bytes(&self, budget_bytes: u64) {
        let mut st = self.state.lock().expect("device state lock poisoned");
        st.budget_bytes = budget_bytes.max(1024);
    }

    /// Returns `(used_bytes, budget_bytes, used_pct)`.
    pub fn memory_usage(&self) -> (u64, u64, u8) {
        let st = self.state.lock().expect("device state lock poisoned");
        let pct = st.used_pct_after(0);
        (st.used_bytes, st.budget_bytes, pct)
    }

    pub fn is_device_lost(&self) -> bool {
        self.state
            .lock()
            .expect("device state lock poisoned")
            .ready_state
            .lost
    }

    pub fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        let st = self.state.lock().expect("device state lock poisoned");
        PipelineCacheStats {
            cached_entries: st.pipeline_cache.len(),
            hits: st.cache_hits,
            misses: st.cache_misses,
        }
    }

    /// Allocates a GPU buffer of `align_buffer_size(byte_len)` bytes, enforcing `GpuMemoryBudget`.
    pub fn create_storage_buffer(
        &self,
        label: &str,
        byte_len: usize,
        extra_usages: BufferUsages,
    ) -> Result<Buffer, BackendError> {
        let size = align_buffer_size(byte_len);
        {
            let mut st = self.state.lock().expect("device state lock poisoned");
            st.reserve_memory(size)?;
        }
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | BufferUsages::COPY_SRC
                | extra_usages,
            mapped_at_creation: false,
        });
        Ok(buffer)
    }

    /// Allocates and initializes a GPU storage buffer via `Queue::write_buffer`.
    pub fn create_storage_buffer_init(
        &self,
        label: &str,
        bytes: &[u8],
        extra_usages: BufferUsages,
    ) -> Result<Buffer, BackendError> {
        let buffer = self.create_storage_buffer(label, bytes.len(), extra_usages)?;
        if !bytes.is_empty() {
            self.write_buffer_padded(&buffer, 0, bytes);
        }
        Ok(buffer)
    }

    /// Allocates and initializes a uniform buffer (aligned to 16 bytes minimum).
    pub fn create_uniform_buffer_init(
        &self,
        label: &str,
        bytes: &[u8],
    ) -> Result<Buffer, BackendError> {
        let min_uniform_len = bytes.len().max(16);
        let size = align_buffer_size(min_uniform_len);
        {
            let st = self.state.lock().expect("device state lock poisoned");
            st.check_alive()?;
        }
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            self.write_buffer_padded(&buffer, 0, bytes);
        }
        Ok(buffer)
    }

    /// Writes `bytes` to `buffer` at `offset` (padding tail to `COPY_BUFFER_ALIGNMENT` if needed).
    pub fn write_buffer_padded(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let align = COPY_BUFFER_ALIGNMENT as usize;
        let rem = bytes.len() % align;
        if rem == 0 {
            self.queue.write_buffer(buffer, offset, bytes);
        } else {
            let mut padded = Vec::with_capacity(bytes.len() + (align - rem));
            padded.extend_from_slice(bytes);
            padded.resize(bytes.len() + (align - rem), 0);
            self.queue.write_buffer(buffer, offset, &padded);
        }
    }

    /// Reads `byte_len` bytes back from a GPU buffer via a pooled `MAP_READ` staging buffer.
    pub fn read_buffer_bytes(
        &self,
        buffer: &Buffer,
        byte_len: usize,
    ) -> Result<Vec<u8>, BackendError> {
        {
            let st = self.state.lock().expect("device state lock poisoned");
            st.check_alive()?;
        }
        if byte_len == 0 {
            return Ok(Vec::new());
        }

        let copy_size = align_buffer_size(byte_len);
        let staging = self.acquire_staging_buffer(copy_size);

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("webnn-etalon-readback"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, copy_size);
        let cmd = encoder.finish();
        let _ = self.queue.submit([cmd]);

        let (tx, rx) = mpsc::channel();
        staging
            .slice(..copy_size)
            .map_async(MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.device
            .poll(PollType::wait_indefinitely())
            .map_err(|err| BackendError::Execution(format!("device poll failed: {err}")))?;

        let map_res = rx
            .recv()
            .map_err(|_| BackendError::Execution("staging buffer map callback dropped".into()))?;
        map_res
            .map_err(|err| BackendError::Execution(format!("staging buffer map failed: {err}")))?;

        let out = {
            let view = staging
                .slice(..copy_size)
                .get_mapped_range()
                .map_err(|err| {
                    BackendError::Execution(format!("get_mapped_range failed: {err}"))
                })?;
            view[..byte_len].to_vec()
        };
        staging.unmap();
        self.release_staging_buffer(copy_size, staging);
        Ok(out)
    }

    fn acquire_staging_buffer(&self, required_size: u64) -> Buffer {
        let mut st = self.state.lock().expect("device state lock poisoned");
        if let Some(pos) = st
            .staging_pool
            .iter()
            .position(|entry| entry.capacity >= required_size)
        {
            return st.staging_pool.swap_remove(pos).buffer;
        }
        drop(st);
        self.device.create_buffer(&BufferDescriptor {
            label: Some("webnn-etalon-staging-read"),
            size: required_size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn release_staging_buffer(&self, capacity: u64, buffer: Buffer) {
        let mut st = self.state.lock().expect("device state lock poisoned");
        if st.staging_pool.len() < MAX_POOLED_STAGING_BUFFERS {
            st.staging_pool.push(StagingEntry { capacity, buffer });
        }
    }

    /// Creates an empty resident `MLTensor` buffer on the GPU device.
    pub fn create_tensor(&self, desc: &MlTensorDescriptor) -> Result<u64, BackendError> {
        let byte_len = desc
            .byte_len()
            .ok_or_else(|| BackendError::Tensor("tensor byte length overflow".to_string()))?;
        let allocated_bytes = align_buffer_size(byte_len);

        let mut st = self.state.lock().expect("device state lock poisoned");
        st.reserve_memory(allocated_bytes)?;

        let mut usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
        if desc.readable {
            usage |= BufferUsages::COPY_SRC;
        }
        if desc.writable && !desc.constant {
            usage |= BufferUsages::COPY_DST;
        }

        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("webnn-mltensor"),
            size: allocated_bytes,
            usage,
            mapped_at_creation: false,
        });

        let tensor_id = st.next_tensor_id;
        st.next_tensor_id = st.next_tensor_id.saturating_add(1);
        let resource_id = st.id_alloc.alloc();

        st.tensors.insert(
            tensor_id,
            ResidentTensor {
                resource_id,
                descriptor: desc.clone(),
                byte_len,
                allocated_bytes,
                buffer,
            },
        );
        Ok(tensor_id)
    }

    /// Creates a constant resident `MLTensor` initialized from host bytes, `.p64` slice, or resident tensor.
    pub fn create_constant_tensor(
        &self,
        desc: &MlTensorDescriptor,
        backing: TensorBacking<'_>,
    ) -> Result<u64, BackendError> {
        let byte_len = desc.byte_len().ok_or_else(|| {
            BackendError::Tensor("constant tensor byte length overflow".to_string())
        })?;
        let mut const_desc = desc.clone();
        const_desc.constant = true;
        const_desc.writable = false;

        match backing {
            TensorBacking::HostBytes(bytes) => {
                if bytes.len() != byte_len {
                    return Err(BackendError::Tensor(format!(
                        "constant tensor byte length mismatch: expected {byte_len}, got {}",
                        bytes.len()
                    )));
                }
                let id = self.create_tensor(&const_desc)?;
                let buf = self.tensor_buffer(id)?.0;
                self.write_buffer_padded(&buf, 0, bytes);
                let _ = self.queue.submit([]);
                Ok(id)
            }
            TensorBacking::P64Slice { bytes, slice_ref } => {
                self.create_constant_tensor_from_p64(&const_desc, bytes, slice_ref)
            }
            TensorBacking::Resident(src_id) => {
                let (src_buf, _, src_len) = self.tensor_buffer(src_id)?;
                if src_len != byte_len {
                    return Err(BackendError::Tensor(format!(
                        "resident tensor byte length mismatch: expected {byte_len}, got {src_len}"
                    )));
                }
                let id = self.create_tensor(&const_desc)?;
                let dst_buf = self.tensor_buffer(id)?.0;
                let copy_size = align_buffer_size(byte_len);
                let mut encoder = self
                    .device
                    .create_command_encoder(&CommandEncoderDescriptor {
                        label: Some("webnn-copy-const-tensor"),
                    });
                encoder.copy_buffer_to_buffer(&src_buf, 0, &dst_buf, 0, copy_size);
                let _ = self.queue.submit([encoder.finish()]);
                Ok(id)
            }
        }
    }

    fn create_constant_tensor_from_p64(
        &self,
        desc: &MlTensorDescriptor,
        bytes: &[u8],
        slice_ref: &P64TensorSliceRef,
    ) -> Result<u64, BackendError> {
        let expected = desc
            .byte_len()
            .ok_or_else(|| BackendError::Tensor("p64 tensor byte length overflow".to_string()))?;
        if bytes.len() != slice_ref.byte_len {
            return Err(BackendError::Tensor(format!(
                "p64 slice length mismatch: ref={}, bytes={}",
                slice_ref.byte_len,
                bytes.len()
            )));
        }
        if bytes.len() < expected {
            return Err(BackendError::Tensor(format!(
                "p64 tensor '{}' too small: expected at least {expected} bytes, got {}",
                slice_ref.name,
                bytes.len()
            )));
        }
        let id = self.create_tensor(desc)?;
        let buf = self.tensor_buffer(id)?.0;
        crate::p64_upload::upload_p64_slice_to_buffer(self, &buf, bytes, slice_ref)?;
        let _ = self.queue.submit([]);
        Ok(id)
    }

    pub fn write_tensor(&self, tensor_id: u64, bytes: &[u8]) -> Result<(), BackendError> {
        let (buffer, byte_len) = {
            let st = self.state.lock().expect("device state lock poisoned");
            st.check_alive()?;
            if st.destroyed_tensors.contains(&tensor_id) {
                return Err(BackendError::Tensor(format!(
                    "tensor {tensor_id} has been destroyed"
                )));
            }
            let entry = st
                .tensors
                .get(&tensor_id)
                .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
            if entry.descriptor.constant || !entry.descriptor.writable {
                return Err(BackendError::Tensor(format!(
                    "tensor {tensor_id} is not writable"
                )));
            }
            if bytes.len() != entry.byte_len {
                return Err(BackendError::Tensor(format!(
                    "write_tensor byte length mismatch: expected {}, got {}",
                    entry.byte_len,
                    bytes.len()
                )));
            }
            (entry.buffer.clone(), entry.byte_len)
        };
        if byte_len > 0 {
            self.write_buffer_padded(&buffer, 0, bytes);
            let _ = self.queue.submit([]);
        }
        Ok(())
    }

    pub fn read_tensor(&self, tensor_id: u64) -> Result<Vec<u8>, BackendError> {
        let (buffer, desc, byte_len) = self.tensor_buffer(tensor_id)?;
        if !desc.readable {
            return Err(BackendError::Tensor(format!(
                "tensor {tensor_id} is not readable"
            )));
        }
        self.read_buffer_bytes(&buffer, byte_len)
    }

    pub fn read_tensor_into(&self, tensor_id: u64, dst: &mut [u8]) -> Result<(), BackendError> {
        let (buffer, desc, byte_len) = self.tensor_buffer(tensor_id)?;
        if !desc.readable {
            return Err(BackendError::Tensor(format!(
                "tensor {tensor_id} is not readable"
            )));
        }
        if dst.len() != byte_len {
            return Err(BackendError::Tensor(format!(
                "read_tensor_into destination length mismatch: expected {byte_len}, got {}",
                dst.len()
            )));
        }
        let data = self.read_buffer_bytes(&buffer, byte_len)?;
        dst.copy_from_slice(&data);
        Ok(())
    }

    /// Exports a resident `MLTensor` GPU buffer handle for WebGPU interop (`MLContext.exportToGPU`).
    pub fn export_to_gpu(&self, tensor_id: u64) -> Result<GpuExportedTensorHandle, BackendError> {
        let st = self.state.lock().expect("device state lock poisoned");
        st.check_alive()?;
        if st.destroyed_tensors.contains(&tensor_id) {
            return Err(BackendError::Tensor(format!(
                "cannot export destroyed tensor {tensor_id}"
            )));
        }
        let entry = st
            .tensors
            .get(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        let byte_len_u32 = u32::try_from(entry.allocated_bytes).unwrap_or(u32::MAX);
        Ok(GpuExportedTensorHandle {
            tensor_id,
            descriptor: entry.descriptor.clone(),
            zero_copy_handle: Some(ZeroCopyGpuHandle::CpuFallbackStaging {
                buffer_id: entry.resource_id,
                width: (byte_len_u32 / 4).max(1),
                height: 1,
                bytes_per_row: byte_len_u32.max(4),
                format: SurfacePixelFormat::Rgba8Unorm,
            }),
            gpu_buffer_id: Some(entry.resource_id),
        })
    }

    /// Destroys a resident `MLTensor` (idempotent if already destroyed; fails closed on unknown id).
    pub fn destroy_tensor(&self, tensor_id: u64) -> Result<(), BackendError> {
        let mut st = self.state.lock().expect("device state lock poisoned");
        if st.destroyed_tensors.contains(&tensor_id) {
            return Ok(());
        }
        let entry = st
            .tensors
            .remove(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        entry.buffer.destroy();
        st.release_memory(entry.allocated_bytes);
        st.id_alloc.release(entry.resource_id);
        st.destroyed_tensors.insert(tensor_id);
        Ok(())
    }

    pub fn tensor_buffer(
        &self,
        tensor_id: u64,
    ) -> Result<(Buffer, MlTensorDescriptor, usize), BackendError> {
        let st = self.state.lock().expect("device state lock poisoned");
        st.check_alive()?;
        if st.destroyed_tensors.contains(&tensor_id) {
            return Err(BackendError::Tensor(format!(
                "tensor {tensor_id} has been destroyed"
            )));
        }
        let entry = st
            .tensors
            .get(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        Ok((
            entry.buffer.clone(),
            entry.descriptor.clone(),
            entry.byte_len,
        ))
    }

    /// Validates `wgsl` via Prism (`etalon_wgsl_forge::validate_wgsl`) and returns a cached
    /// `etalon::ComputePipeline` keyed by the `blake3` hash of `wgsl` + entry point + layout.
    pub fn get_or_compile_pipeline(
        &self,
        wgsl: &str,
        entry_point: &str,
        entries: &[BindGroupLayoutEntry],
    ) -> Result<(Arc<CachedPipeline>, bool), BackendError> {
        let hash = *blake3::hash(wgsl.as_bytes()).as_bytes();
        let layout_signature: Vec<(u32, bool)> = entries
            .iter()
            .map(|e| {
                let is_uniform = matches!(
                    e.ty,
                    etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        ..
                    }
                );
                (e.binding, is_uniform)
            })
            .collect();
        let key = PipelineCacheKey {
            source_hash: hash,
            entry_point: entry_point.to_string(),
            layout_signature,
        };

        {
            let mut st = self.state.lock().expect("device state lock poisoned");
            st.check_alive()?;
            if let Some(cached) = st.pipeline_cache.get(&key).cloned() {
                st.cache_hits = st.cache_hits.saturating_add(1);
                return Ok((cached, true));
            }
        }

        let report = etalon_wgsl_forge::validate_wgsl(wgsl).map_err(|err| {
            BackendError::Compile(format!(
                "Prism WGSL validation failed for {entry_point}: {err}"
            ))
        })?;
        if !report.prism_validated {
            return Err(BackendError::Compile(
                "etalon-wgsl-forge prism-validate feature is disabled".to_string(),
            ));
        }

        let shader = self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some(entry_point),
            source: ShaderSource::Wgsl(wgsl.into()),
        });
        let bind_group_layout =
            self.device
                .create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                    label: Some(entry_point),
                    entries,
                });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            });

        let compiled = Arc::new(CachedPipeline {
            pipeline,
            bind_group_layout,
            source_hash: hash,
            entry_point: entry_point.to_string(),
            prism_binding_count: report.binding_count,
        });

        let mut st = self.state.lock().expect("device state lock poisoned");
        st.cache_misses = st.cache_misses.saturating_add(1);
        st.pipeline_cache.insert(key, Arc::clone(&compiled));
        Ok((compiled, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use webnn_core::{MlOperandDataType, MlOperandDescriptor};

    #[test]
    fn adapter_probe_runs_without_panic() {
        let probe = AdapterProbe::probe(MlPowerPreference::Default);
        if probe.available {
            assert_ne!(probe.backend, Some(Backend::Noop));
            assert!(probe.adapter_name.is_some());
        } else {
            assert!(probe.backend.is_none());
        }
    }

    #[test]
    fn noop_device_tensor_lifecycle_export_and_budget() {
        let dev = EtalonWebNnDevice::new_noop();
        assert!(dev.is_noop());
        assert!(!dev.is_hardware_gpu());

        let desc = MlTensorDescriptor::from_operand(
            MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
            true,
            true,
        );
        let tid = dev.create_tensor(&desc).expect("create tensor");

        let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        dev.write_tensor(tid, &payload).expect("write tensor");
        let readback = dev.read_tensor(tid).expect("read tensor");
        assert_eq!(readback, payload);

        let mut dst = vec![0u8; 16];
        dev.read_tensor_into(tid, &mut dst)
            .expect("read tensor into");
        assert_eq!(dst, payload);

        let exported = dev.export_to_gpu(tid).expect("exportToGPU");
        assert_eq!(exported.tensor_id, tid);
        assert!(exported.gpu_buffer_id.is_some());
        assert!(exported.zero_copy_handle.is_some());

        // Destroy twice is idempotent; subsequent access fails closed.
        dev.destroy_tensor(tid).expect("destroy first");
        dev.destroy_tensor(tid).expect("destroy second idempotent");
        assert!(dev.read_tensor(tid).is_err());
        assert!(dev.write_tensor(tid, &payload).is_err());
        assert!(dev.export_to_gpu(tid).is_err());

        // Constant tensor cannot be written.
        let c_desc = MlTensorDescriptor {
            data_type: MlOperandDataType::Float32,
            shape: vec![2],
            readable: true,
            writable: false,
            constant: true,
        };
        let c_bytes: Vec<u8> = [5.0f32, 6.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let cid = dev
            .create_constant_tensor(&c_desc, TensorBacking::HostBytes(&c_bytes))
            .expect("create constant tensor");
        assert!(dev.write_tensor(cid, &c_bytes).is_err());
        assert_eq!(dev.read_tensor(cid).expect("read const"), c_bytes);
        dev.destroy_tensor(cid).expect("destroy const");

        // Memory budget 95% OOM and 99% DeviceLost thresholds.
        dev.set_memory_budget_bytes(1024);
        let big_desc = MlTensorDescriptor::from_operand(
            MlOperandDescriptor::new(MlOperandDataType::Uint8, vec![976]),
            true,
            true,
        );
        assert!(matches!(
            dev.create_tensor(&big_desc),
            Err(BackendError::OutOfMemory(_))
        ));
        assert!(!dev.is_device_lost());

        let huge_desc = MlTensorDescriptor::from_operand(
            MlOperandDescriptor::new(MlOperandDataType::Uint8, vec![1016]),
            true,
            true,
        );
        assert!(matches!(
            dev.create_tensor(&huge_desc),
            Err(BackendError::DeviceLost(_))
        ));
        assert!(dev.is_device_lost());
    }
}
