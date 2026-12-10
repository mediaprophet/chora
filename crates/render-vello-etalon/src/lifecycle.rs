use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, mpsc};

use browser_abi::gpu::{
    DeviceLostReason, DeviceReadyState, GenerationalResourceId, GpuMemoryBudget, GpuResourceFamily,
    MapDeliveryState, RequestDeviceOutcome, WebGpuErrorKind,
};
use etalon_core::instance::{Adapter, Instance};
use etalon_core::resource::Buffer;
#[cfg(test)]
use etalon_core::resource::{BufferAccessResult, BufferMapOperation};
use etalon_core_remote::global::Global;
#[cfg(test)]
use etalon_core_remote_types::RequestAdapterOptions;
#[cfg(test)]
use etalon_core_remote_types::binding_model::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingResource, BufferBinding, BufferBindingLayout, TextureBindingLayout,
};
#[cfg(test)]
use etalon_core_remote_types::ffi::FfiOption;
#[cfg(test)]
use etalon_core_remote_types::id::{AdapterId, BindGroupId, CommandBufferId, CommandEncoderId};
use etalon_core_remote_types::id::{
    BindGroupLayoutId, BufferId, ComputePipelineId, DeviceId, ExternalTextureId, PipelineLayoutId,
    QueueId, RenderPipelineId, ShaderModuleId, TextureId, TextureViewId,
};
use etalon_core_remote_types::pipelines::{
    ComputePipelineDescriptor, ProgrammableStageDescriptor, RenderPipelineDescriptor, VertexState,
};
#[cfg(test)]
use etalon_core_remote_types::{BufferDescriptor, ShaderModuleDescriptor, TextureDescriptor};
use etalon_core_remote_types::{
    ExternalTextureDescriptor, PipelineError, RequestDeviceError, TextureViewDescriptor,
};
use etalon_types::error::{Error as EtalonError, ErrorFilter, ErrorType, WebGpuError};
use etalon_types::{
    BackendOptions, Backends, BufferAddress, DeviceDescriptor, Features, ImageSubresourceRange,
    InstanceDescriptor, InstanceFlags, Limits, MemoryBudgetThresholds, NoopBackendOptions,
    TextureComponentSwizzle,
};
#[cfg(test)]
use etalon_types::{
    BufferBindingType, BufferUsagesWebGPU, Extent3d, MapMode, ShaderStagesWebGPU, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, TextureViewDimension,
};
use thiserror::Error;

/// Converts a frozen [`GenerationalResourceId`] to a typed `etalon-core-remote-types` `Id<M>`.
#[inline]
pub fn to_remote_id<M: etalon_core_remote_types::id::Marker>(
    id: GenerationalResourceId,
) -> etalon_core_remote_types::id::Id<M> {
    etalon_core_remote_types::id::Id::zip(id.index, id.epoch)
}

/// Converts a typed `etalon-core-remote-types` `Id<M>` to [`GenerationalResourceId`].
#[inline]
pub fn from_remote_id<M: etalon_core_remote_types::id::Marker>(
    id: etalon_core_remote_types::id::Id<M>,
) -> GenerationalResourceId {
    let (index, epoch) = id.unzip();
    GenerationalResourceId { index, epoch }
}

#[derive(Debug, Default)]
struct FamilyAllocatorState {
    free: Vec<(u32, u32)>,
    next_index: u32,
    live_count: usize,
}

impl FamilyAllocatorState {
    fn alloc(&mut self) -> GenerationalResourceId {
        self.live_count += 1;
        if let Some((index, epoch)) = self.free.pop() {
            let next_epoch = epoch.checked_add(1).expect("resource ID epoch exhausted");
            GenerationalResourceId {
                index,
                epoch: next_epoch,
            }
        } else {
            let index = self.next_index;
            self.next_index = self
                .next_index
                .checked_add(1)
                .expect("resource ID index space exhausted");
            GenerationalResourceId { index, epoch: 1 }
        }
    }

    fn release(&mut self, id: GenerationalResourceId) -> bool {
        if self.live_count == 0 {
            return false;
        }
        self.live_count -= 1;
        self.free.push((id.index, id.epoch));
        true
    }
}

/// 25-family isolated generational ID allocator hub with owner-first retirement tracking (Spec 01 §2).
///
/// Each [`GpuResourceFamily`] has its own independent `Mutex` so allocating or retiring in one
/// family never blocks another. Lock poisoning is terminal.
pub struct ContentIdentityHub {
    families: [Mutex<FamilyAllocatorState>; 25],
    retired_by_owner: Mutex<BTreeSet<(GpuResourceFamily, GenerationalResourceId)>>,
}

impl Default for ContentIdentityHub {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentIdentityHub {
    pub fn new() -> Self {
        Self {
            families: std::array::from_fn(|_| Mutex::new(FamilyAllocatorState::default())),
            retired_by_owner: Mutex::new(BTreeSet::new()),
        }
    }

    #[inline]
    fn family_slot(family: GpuResourceFamily) -> usize {
        GpuResourceFamily::ALL
            .iter()
            .position(|f| *f == family)
            .expect("all 25 families present in GpuResourceFamily::ALL")
    }

    /// Allocates a fresh generational ID in `family`. Never blocks other families.
    pub fn allocate(&self, family: GpuResourceFamily) -> GenerationalResourceId {
        let idx = Self::family_slot(family);
        let mut guard = self.families[idx]
            .lock()
            .expect("identity allocator mutex poisoned (terminal)");
        let id = guard.alloc();
        drop(guard);
        let mut pending = self
            .retired_by_owner
            .lock()
            .expect("owner retirement tracker poisoned");
        pending.insert((family, id));
        id
    }

    /// Marks `id` as dropped on content side; does NOT free back to allocator until GPU owner acks.
    pub fn is_awaiting_owner_free(
        &self,
        family: GpuResourceFamily,
        id: GenerationalResourceId,
    ) -> bool {
        self.retired_by_owner
            .lock()
            .expect("owner retirement tracker poisoned")
            .contains(&(family, id))
    }

    /// Owner-first retirement: frees `id` back into `family`'s free list ONLY upon `Free*` from GPU owner
    /// (or immediately if initial IPC reservation failed before GPU owner received it).
    pub fn free_from_owner(&self, family: GpuResourceFamily, id: GenerationalResourceId) -> bool {
        let removed = self
            .retired_by_owner
            .lock()
            .expect("owner retirement tracker poisoned")
            .remove(&(family, id));
        if !removed {
            return false;
        }
        let idx = Self::family_slot(family);
        let mut guard = self.families[idx]
            .lock()
            .expect("identity allocator mutex poisoned (terminal)");
        guard.release(id)
    }

    /// Number of currently live (un-freed) IDs in `family`.
    pub fn live_count(&self, family: GpuResourceFamily) -> usize {
        let idx = Self::family_slot(family);
        self.families[idx]
            .lock()
            .expect("identity allocator mutex poisoned (terminal)")
            .live_count
    }
}

/// Outbound notifications emitted from the trusted GPU owner domain to content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WebGpuOwnerMsg {
    DeviceLost {
        device: GenerationalResourceId,
        reason: DeviceLostReason,
        message: String,
    },
    UncapturedError {
        device: GenerationalResourceId,
        kind: WebGpuErrorKind,
        message: String,
    },
    FreeResource {
        family: GpuResourceFamily,
        id: GenerationalResourceId,
    },
    FreeDevice {
        device_id: GenerationalResourceId,
        queue_id: GenerationalResourceId,
    },
    FreeRejectedDevice {
        device_id: GenerationalResourceId,
        queue_id: GenerationalResourceId,
    },
    FreeRenderPipeline(GenerationalResourceId),
    FreeComputePipeline(GenerationalResourceId),
}

/// Per-device scope wrapping [`DeviceReadyState`] on the GPU owner thread.
#[derive(Clone, Debug)]
pub struct DeviceScope {
    pub device_id: DeviceId,
    pub queue_id: QueueId,
    pub ready_state: DeviceReadyState,
}

impl DeviceScope {
    pub fn new(device_id: DeviceId, queue_id: QueueId) -> Self {
        Self {
            device_id,
            queue_id,
            ready_state: DeviceReadyState::new(),
        }
    }
}

/// Owner-thread callback marshalling queue (Spec 01 §5.1).
///
/// Guarantees:
/// - Completion closures are `Send + FnOnce(T)` and never capture the non-`Send` `Global`.
/// - `drain()` removes the callback from the `BTreeMap` **before** invoking it.
/// - `cancel_all()` cancels pending callbacks in registration order (`BTreeMap` ascending IDs).
/// - `queue.onSubmittedWorkDone` and `buffer.mapAsync` share the exact same FIFO queue.
pub struct OwnerQueue<T: Send + 'static> {
    next_id: u64,
    pending: BTreeMap<u64, Box<dyn FnOnce(T)>>,
    tx: mpsc::Sender<(u64, T)>,
    rx: mpsc::Receiver<(u64, T)>,
}

impl<T: Send + 'static> Default for OwnerQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> OwnerQueue<T> {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            next_id: 0,
            pending: BTreeMap::new(),
            tx,
            rx,
        }
    }

    /// Registers a completion callback and returns a `Send + FnOnce(T)` signal closure.
    pub fn register_signal<F>(&mut self, callback: F) -> Box<dyn FnOnce(T) + Send + 'static>
    where
        F: FnOnce(T) + 'static,
    {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("OwnerQueue monotonic u64 ID exhausted");
        let id = self.next_id;
        self.pending.insert(id, Box::new(callback));
        let tx = self.tx.clone();
        Box::new(move |val: T| {
            let _ = tx.send((id, val));
        })
    }

    /// Drains all completed signals currently in the MPSC channel, removing each entry
    /// from `pending` BEFORE invoking its callback to prevent re-entrancy borrow panics.
    pub fn drain(&mut self) -> usize {
        let mut count = 0usize;
        while let Ok((id, val)) = self.rx.try_recv() {
            if let Some(cb) = self.pending.remove(&id) {
                cb(val);
                count += 1;
            }
        }
        count
    }

    /// Cancels all pending callbacks in registration order, invoking each with `aborted()`.
    pub fn cancel_all(&mut self, aborted: impl Fn() -> T) -> usize {
        let pending = std::mem::take(&mut self.pending);
        let count = pending.len();
        for (_, cb) in pending {
            cb(aborted());
        }
        // Discard any late arrivals already in the receiver for cancelled IDs.
        while self.rx.try_recv().is_ok() {}
        count
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// Shared payload emitted by [`OwnerQueue<OwnerQueueSignal>`] so `mapAsync` and
/// `onSubmittedWorkDone` strictly share one FIFO ordering domain.
#[derive(Clone, Debug)]
pub enum OwnerQueueSignal {
    BufferMap(Result<(), String>),
    SubmittedWorkDone,
    Aborted,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MapValidationError {
    #[error("buffer size mismatch: actual={actual}, claimed={claimed}")]
    SizeMismatch { actual: u64, claimed: u64 },
    #[error("mapping range overflowed u64")]
    Overflow,
    #[error("mapping range [{offset}..{end}) out of bounds for size {actual}")]
    OutOfBounds { offset: u64, end: u64, actual: u64 },
    #[error("mapping length exceeds addressable usize")]
    ExceedsUsize,
    #[error("shared memory length {shm_len} does not match buffer size {actual}")]
    SharedMemoryLengthMismatch { shm_len: usize, actual: u64 },
}

/// Validates mapping bounds before allocating or slicing (Spec 01 §5.2).
pub fn validate_mapping_range(
    actual_size: u64,
    claimed_size: u64,
    offset: u64,
    size: Option<u64>,
) -> Result<Range<usize>, MapValidationError> {
    if actual_size != claimed_size {
        return Err(MapValidationError::SizeMismatch {
            actual: actual_size,
            claimed: claimed_size,
        });
    }
    let end = match size {
        Some(len) => offset
            .checked_add(len)
            .ok_or(MapValidationError::Overflow)?,
        None => actual_size,
    };
    if offset > end || end > actual_size {
        return Err(MapValidationError::OutOfBounds {
            offset,
            end,
            actual: actual_size,
        });
    }
    let start_usize = usize::try_from(offset).map_err(|_| MapValidationError::ExceedsUsize)?;
    let end_usize = usize::try_from(end).map_err(|_| MapValidationError::ExceedsUsize)?;
    Ok(start_usize..end_usize)
}

/// Acknowledged async buffer-map delivery guard (`MapDelivery`, Spec 01 §5.2).
///
/// If dropped while in [`MapDeliveryState::MappedPendingAck`], immediately unmaps the backend
/// buffer so no orphaned GPU mapping remains locked.
pub struct MapDeliveryGuard {
    state: MapDeliveryState,
    buffer: Arc<Buffer>,
    unmapped_on_drop: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl MapDeliveryGuard {
    pub fn new(buffer: Arc<Buffer>) -> Self {
        Self {
            state: MapDeliveryState::MappedPendingAck,
            buffer,
            unmapped_on_drop: None,
        }
    }

    pub fn with_drop_flag(buffer: Arc<Buffer>, flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self {
            state: MapDeliveryState::MappedPendingAck,
            buffer,
            unmapped_on_drop: Some(flag),
        }
    }

    pub fn state(&self) -> MapDeliveryState {
        self.state
    }

    /// Disarms the drop-unmap guard once IPC delivery to content has succeeded.
    pub fn delivered(mut self) -> MapDeliveryState {
        self.state = MapDeliveryState::Delivered;
        self.state
    }
}

impl Drop for MapDeliveryGuard {
    fn drop(&mut self) {
        if self.state == MapDeliveryState::MappedPendingAck {
            self.buffer.unmap();
            self.state = MapDeliveryState::Unmapped;
            if let Some(ref flag) = self.unmapped_on_drop {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }
}

/// Validates and writes host shared-memory bytes into a `MapMode::Write`-mapped backend buffer,
/// then unmaps the buffer (Spec 01 §5.2).
pub fn write_mapped_bytes(
    global: &Global,
    buffer_id: BufferId,
    actual_size: u64,
    shared_mem: &[u8],
    range: Range<usize>,
) -> Result<(), MapValidationError> {
    if u64::try_from(shared_mem.len()).ok() != Some(actual_size) {
        return Err(MapValidationError::SharedMemoryLengthMismatch {
            shm_len: shared_mem.len(),
            actual: actual_size,
        });
    }
    if range.start > range.end || range.end > shared_mem.len() {
        return Err(MapValidationError::OutOfBounds {
            offset: range.start as u64,
            end: range.end as u64,
            actual: actual_size,
        });
    }

    let len = (range.end - range.start) as BufferAddress;
    if len > 0 {
        let mapping = global
            .buffer_get_mapped_range(buffer_id, range.start as BufferAddress, Some(len))
            .map_err(|_| MapValidationError::OutOfBounds {
                offset: range.start as u64,
                end: range.end as u64,
                actual: actual_size,
            })?;
        let mut write_slice = mapping.write_slice();
        if write_slice.len() != range.len() {
            return Err(MapValidationError::OutOfBounds {
                offset: range.start as u64,
                end: range.end as u64,
                actual: actual_size,
            });
        }
        write_slice.copy_from_slice(&shared_mem[range]);
    }
    global.buffer_unmap(buffer_id);
    Ok(())
}

/// Dedicated private `Backends::NOOP` factory that mints already-destroyed `(Device, Queue)` pairs
/// for `RequestDeviceOutcome::OtherClosedDevice` (Spec 01 §4).
///
/// This private instance MUST NEVER be exposed to content `requestAdapter`.
pub struct ClosedDeviceFactory {
    instance: Arc<Instance>,
    adapter: Arc<Adapter>,
}

impl Default for ClosedDeviceFactory {
    fn default() -> Self {
        Self::new()
    }
}

impl ClosedDeviceFactory {
    pub fn new() -> Self {
        let instance_desc = InstanceDescriptor {
            backends: Backends::NOOP,
            flags: InstanceFlags::empty(),
            memory_budget_thresholds: Default::default(),
            backend_options: BackendOptions {
                noop: NoopBackendOptions {
                    enable: true,
                    features: Some(Features::empty()),
                    limits: Some(Limits::downlevel_defaults()),
                    ..Default::default()
                },
                ..BackendOptions::default()
            },
            display: None,
        };
        let instance = Instance::new("clean-room-closed-device-noop", instance_desc, None);
        let adapter = instance
            .request_adapter(
                &etalon_types::RequestAdapterOptions::default(),
                Backends::NOOP,
            )
            .expect("private NOOP adapter for closed devices must initialize");
        Self { instance, adapter }
    }

    #[cfg(test)]
    pub(crate) fn adapter(&self) -> &Arc<Adapter> {
        &self.adapter
    }

    /// Mints an already-destroyed `(Device, Queue)` pair using minimal downlevel limits,
    /// verifies `!device.is_valid()`, and imports both into `target_global` under
    /// `(target_device_id, target_queue_id)`.
    pub fn mint_and_import_closed_device(
        &self,
        target_global: &Global,
        target_device_id: DeviceId,
        target_queue_id: QueueId,
    ) -> Result<(), RequestDeviceError> {
        let (device, queue) = self
            .adapter
            .request_device(&DeviceDescriptor {
                label: Some(Cow::Borrowed("clean-room-closed-device")),
                required_limits: Limits::downlevel_defaults(),
                ..Default::default()
            })
            .map_err(|err| RequestDeviceError::Other(err.to_string()))?;

        // Pre-publication destruction invariant (Spec 01 §4.1 item 2).
        device.destroy();
        assert!(
            !device.is_valid(),
            "ClosedDeviceFactory device must be invalid before hub publication"
        );

        target_global.import_device(device, target_device_id);
        target_global.import_queue(queue, target_queue_id);
        Ok(())
    }

    pub fn poll(&self, force_wait: bool) {
        let _ = self.instance.poll_all_devices(force_wait);
    }
}

/// Maps `etalon_types::error::Error` to [`WebGpuErrorKind`], suppressing `DeviceLost` (`None`).
pub fn classify_etalon_error(err: &EtalonError) -> Option<WebGpuErrorKind> {
    match err.webgpu_error_type() {
        ErrorType::Validation => Some(WebGpuErrorKind::Validation),
        ErrorType::OutOfMemory => Some(WebGpuErrorKind::OutOfMemory),
        ErrorType::Internal => Some(WebGpuErrorKind::Internal),
        ErrorType::DeviceLost => None,
    }
}

/// Maps `ErrorType` directly, suppressing `DeviceLost` (`None`).
pub const fn classify_error_type(ty: ErrorType) -> Option<WebGpuErrorKind> {
    match ty {
        ErrorType::Validation => Some(WebGpuErrorKind::Validation),
        ErrorType::OutOfMemory => Some(WebGpuErrorKind::OutOfMemory),
        ErrorType::Internal => Some(WebGpuErrorKind::Internal),
        ErrorType::DeviceLost => None,
    }
}

/// Materializes an invalid `TextureView` inside a nested validation error scope so no duplicate
/// validation error leaks onto the device timeline (Spec 01 §6.2).
pub fn materialize_invalid_texture_view(
    global: &Global,
    device_id: DeviceId,
    texture_id: TextureId,
    view_id: TextureViewId,
) {
    global.device_push_error_scope(device_id, ErrorFilter::Validation);
    let invalid_desc = TextureViewDescriptor {
        label: Some(Cow::Borrowed("invalid-texture-view")),
        format: None,
        dimension: None,
        usage: None,
        range: ImageSubresourceRange {
            aspect: etalon_types::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(0),
            base_array_layer: 0,
            array_layer_count: None,
        },
        swizzle: TextureComponentSwizzle::default(),
    };
    global.texture_create_view(texture_id, &invalid_desc, view_id);
    let _ = global.device_pop_error_scope(device_id);
}

/// Materializes an invalid `BindGroupLayout` via `Global::create_bind_group_layout_error`.
pub fn materialize_invalid_bind_group_layout(
    global: &Global,
    device_id: DeviceId,
    bgl_id: BindGroupLayoutId,
    label: Option<&str>,
) {
    global.create_bind_group_layout_error(device_id, bgl_id, label.map(Cow::Borrowed));
}

/// Materializes an invalid `ExternalTexture` via `Global::create_external_texture_error`.
pub fn materialize_invalid_external_texture(
    global: &Global,
    device_id: DeviceId,
    et_id: ExternalTextureId,
    desc: &ExternalTextureDescriptor,
) {
    global.create_external_texture_error(device_id, et_id, desc);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineAsyncOutcome {
    CreatedLive,
    ResolvedInvalidOnLostDevice,
    RejectedAndFreed(WebGpuErrorKind, String),
}

/// Trusted GPU owner loop owning `etalon_core_remote::global::Global`, `ClosedDeviceFactory`,
/// per-device `DeviceReadyState` scopes, and the shared [`OwnerQueue`] (Spec 01 §§1–6).
pub struct GpuOwnerLoop {
    pub global: Global,
    pub closed_factory: ClosedDeviceFactory,
    pub queue: OwnerQueue<OwnerQueueSignal>,
    pub devices: BTreeMap<DeviceId, DeviceScope>,
    pub outbox: Vec<WebGpuOwnerMsg>,
}

impl GpuOwnerLoop {
    /// Creates the GPU owner loop with strict WebGPU compliance flags and 95%/99% memory thresholds.
    pub fn new(backends: Backends) -> Self {
        let instance_desc = InstanceDescriptor {
            backends,
            flags: InstanceFlags::STRICT_WEBGPU_COMPLIANCE
                | InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION,
            memory_budget_thresholds: MemoryBudgetThresholds {
                for_resource_creation: Some(GpuMemoryBudget::CREATION_LIMIT_PCT),
                for_device_loss: Some(GpuMemoryBudget::DEVICE_LOSS_PCT),
            },
            backend_options: BackendOptions::default(),
            display: None,
        };
        Self {
            global: Global::new("clean-room-gpu-owner", instance_desc, None),
            closed_factory: ClosedDeviceFactory::new(),
            queue: OwnerQueue::new(),
            devices: BTreeMap::new(),
            outbox: Vec::new(),
        }
    }

    /// Checks memory budget for resource creation (`< 95%`) or device loss (`>= 99%`).
    pub fn check_memory_budget(&mut self, device_id: DeviceId, used_pct: u8) -> bool {
        if GpuMemoryBudget::triggers_device_loss(used_pct) {
            self.record_device_loss(
                device_id,
                DeviceLostReason::Unknown,
                format!(
                    "GPU memory pressure exceeded {}%",
                    GpuMemoryBudget::DEVICE_LOSS_PCT
                ),
            );
            return false;
        }
        GpuMemoryBudget::allows_creation(used_pct)
    }

    /// Executes `requestDevice` outcome handling per Spec 01 §3.3 matrix.
    pub fn handle_request_device_outcome(
        &mut self,
        outcome: RequestDeviceOutcome,
        device_id: DeviceId,
        queue_id: QueueId,
    ) -> Result<(), RequestDeviceError> {
        let dev_gen = from_remote_id(device_id);
        let queue_gen = from_remote_id(queue_id);
        match outcome {
            RequestDeviceOutcome::Success => {
                self.devices
                    .insert(device_id, DeviceScope::new(device_id, queue_id));
                Ok(())
            }
            RequestDeviceOutcome::SuccessUndelivered => {
                self.global.device_remove(device_id);
                self.global.queue_remove(queue_id);
                self.outbox.push(WebGpuOwnerMsg::FreeRejectedDevice {
                    device_id: dev_gen,
                    queue_id: queue_gen,
                });
                Ok(())
            }
            RequestDeviceOutcome::UnsupportedFeature => {
                self.outbox.push(WebGpuOwnerMsg::FreeRejectedDevice {
                    device_id: dev_gen,
                    queue_id: queue_gen,
                });
                Err(RequestDeviceError::UnsupportedFeature(
                    "requested WebGPU feature unsupported".to_string(),
                ))
            }
            RequestDeviceOutcome::LimitsExceeded => {
                self.outbox.push(WebGpuOwnerMsg::FreeRejectedDevice {
                    device_id: dev_gen,
                    queue_id: queue_gen,
                });
                Err(RequestDeviceError::FailedLimit(
                    "requested WebGPU limits exceeded".to_string(),
                ))
            }
            RequestDeviceOutcome::OtherClosedDevice => {
                self.closed_factory.mint_and_import_closed_device(
                    &self.global,
                    device_id,
                    queue_id,
                )?;
                let mut scope = DeviceScope::new(device_id, queue_id);
                let _ = scope.ready_state.record_loss(
                    DeviceLostReason::Unknown,
                    "closed device (RequestDeviceError::Other)",
                );
                self.devices.insert(device_id, scope);
                Ok(())
            }
        }
    }

    /// Registers a `DeviceReady` ack from content, flushing any buffered early loss at most once.
    pub fn on_device_ready(&mut self, device_id: DeviceId) {
        if let Some(scope) = self.devices.get_mut(&device_id)
            && let Some((reason, message)) = scope.ready_state.mark_ready()
        {
            self.outbox.push(WebGpuOwnerMsg::DeviceLost {
                device: from_remote_id(device_id),
                reason,
                message,
            });
        }
    }

    /// Records a backend `DeviceLost` callback through the `DeviceReadyState` barrier.
    pub fn record_device_loss(
        &mut self,
        device_id: DeviceId,
        reason: DeviceLostReason,
        message: impl Into<String>,
    ) {
        if let Some(scope) = self.devices.get_mut(&device_id)
            && let Some((r, msg)) = scope.ready_state.record_loss(reason, message)
        {
            self.outbox.push(WebGpuOwnerMsg::DeviceLost {
                device: from_remote_id(device_id),
                reason: r,
                message: msg,
            });
        }
    }

    /// Dispatches an uncaptured error only if `device_id` is registered and NOT lost (Spec 01 §6.2).
    pub fn dispatch_uncaptured_error(
        &mut self,
        device_id: DeviceId,
        err: &EtalonError,
        message: impl Into<String>,
    ) {
        let Some(kind) = classify_etalon_error(err) else {
            return;
        };
        if let Some(scope) = self.devices.get(&device_id)
            && !scope.ready_state.retired
            && !scope.ready_state.lost
        {
            self.outbox.push(WebGpuOwnerMsg::UncapturedError {
                device: from_remote_id(device_id),
                kind,
                message: message.into(),
            });
        }
    }

    /// Owner-first retirement of a device (`DropDevice`): retires barrier, cancels pending map ops,
    /// removes backend objects, and emits `FreeDevice`.
    pub fn drop_device(&mut self, device_id: DeviceId) {
        if let Some(mut scope) = self.devices.remove(&device_id) {
            scope.ready_state.retire();
            self.global.device_destroy(device_id);
            let _ = self.global.device_remove(device_id);
            let _ = self.global.queue_remove(scope.queue_id);
            self.outbox.push(WebGpuOwnerMsg::FreeDevice {
                device_id: from_remote_id(device_id),
                queue_id: from_remote_id(scope.queue_id),
            });
        }
    }

    /// Async compute pipeline creation with W3C lost-device fallback (Spec 01 §6.1).
    pub fn create_compute_pipeline_async(
        &mut self,
        device_id: DeviceId,
        desc: &ComputePipelineDescriptor,
        pipeline_id: ComputePipelineId,
        ipc_delivered: bool,
    ) -> PipelineAsyncOutcome {
        let device_valid = self.global.resolve_device_id(device_id).is_valid();
        match self
            .global
            .device_create_compute_pipeline_or_error(device_id, desc, pipeline_id)
        {
            Ok(()) => {
                if !ipc_delivered {
                    self.global.compute_pipeline_remove(pipeline_id);
                    self.outbox
                        .push(WebGpuOwnerMsg::FreeComputePipeline(from_remote_id(
                            pipeline_id,
                        )));
                }
                if device_valid {
                    PipelineAsyncOutcome::CreatedLive
                } else {
                    PipelineAsyncOutcome::ResolvedInvalidOnLostDevice
                }
            }
            Err(err) => {
                if !device_valid {
                    self.global
                        .device_create_compute_pipeline(device_id, desc, pipeline_id);
                    if !ipc_delivered {
                        self.global.compute_pipeline_remove(pipeline_id);
                        self.outbox
                            .push(WebGpuOwnerMsg::FreeComputePipeline(from_remote_id(
                                pipeline_id,
                            )));
                    }
                    PipelineAsyncOutcome::ResolvedInvalidOnLostDevice
                } else {
                    self.outbox
                        .push(WebGpuOwnerMsg::FreeComputePipeline(from_remote_id(
                            pipeline_id,
                        )));
                    match err {
                        PipelineError::Validation(m) => {
                            PipelineAsyncOutcome::RejectedAndFreed(WebGpuErrorKind::Validation, m)
                        }
                        PipelineError::Internal(m) => {
                            PipelineAsyncOutcome::RejectedAndFreed(WebGpuErrorKind::Internal, m)
                        }
                    }
                }
            }
        }
    }

    /// Async render pipeline creation with W3C lost-device fallback (Spec 01 §6.1).
    pub fn create_render_pipeline_async(
        &mut self,
        device_id: DeviceId,
        desc: &RenderPipelineDescriptor,
        pipeline_id: RenderPipelineId,
        ipc_delivered: bool,
    ) -> PipelineAsyncOutcome {
        let device_valid = self.global.resolve_device_id(device_id).is_valid();
        match self
            .global
            .device_create_render_pipeline_or_error(device_id, desc, pipeline_id)
        {
            Ok(()) => {
                if !ipc_delivered {
                    self.global.render_pipeline_remove(pipeline_id);
                    self.outbox
                        .push(WebGpuOwnerMsg::FreeRenderPipeline(from_remote_id(
                            pipeline_id,
                        )));
                }
                if device_valid {
                    PipelineAsyncOutcome::CreatedLive
                } else {
                    PipelineAsyncOutcome::ResolvedInvalidOnLostDevice
                }
            }
            Err(err) => {
                if !device_valid {
                    self.global
                        .device_create_render_pipeline(device_id, desc, pipeline_id);
                    if !ipc_delivered {
                        self.global.render_pipeline_remove(pipeline_id);
                        self.outbox
                            .push(WebGpuOwnerMsg::FreeRenderPipeline(from_remote_id(
                                pipeline_id,
                            )));
                    }
                    PipelineAsyncOutcome::ResolvedInvalidOnLostDevice
                } else {
                    self.outbox
                        .push(WebGpuOwnerMsg::FreeRenderPipeline(from_remote_id(
                            pipeline_id,
                        )));
                    match err {
                        PipelineError::Validation(m) => {
                            PipelineAsyncOutcome::RejectedAndFreed(WebGpuErrorKind::Validation, m)
                        }
                        PipelineError::Internal(m) => {
                            PipelineAsyncOutcome::RejectedAndFreed(WebGpuErrorKind::Internal, m)
                        }
                    }
                }
            }
        }
    }

    /// Polls both the main `Global` hub and `ClosedDeviceFactory`'s private Noop `Global`,
    /// then drains the `OwnerQueue` FIFO.
    pub fn poll_once(&mut self, force_wait: bool) -> usize {
        let _ = self.global.poll_all_devices(force_wait);
        self.closed_factory.poll(force_wait);
        self.queue.drain()
    }
}

/// Helper building a minimal dummy `ComputePipelineDescriptor` for validation/lost-device tests.
pub fn dummy_compute_pipeline_desc<'a>(
    module: ShaderModuleId,
    layout: Option<PipelineLayoutId>,
    entry_point: Option<&'a str>,
) -> ComputePipelineDescriptor<'a> {
    ComputePipelineDescriptor {
        label: Some(Cow::Borrowed("compute-pipeline")),
        layout,
        stage: ProgrammableStageDescriptor {
            module,
            entry_point: entry_point.map(Cow::Borrowed),
            constants: Default::default(),
        },
    }
}

/// Helper building a minimal dummy `RenderPipelineDescriptor` for validation/lost-device tests.
pub fn dummy_render_pipeline_desc<'a>(
    module: ShaderModuleId,
    layout: Option<PipelineLayoutId>,
    entry_point: Option<&'a str>,
) -> RenderPipelineDescriptor<'a> {
    RenderPipelineDescriptor {
        label: Some(Cow::Borrowed("render-pipeline")),
        layout,
        vertex: VertexState {
            stage: ProgrammableStageDescriptor {
                module,
                entry_point: entry_point.map(Cow::Borrowed),
                constants: Default::default(),
            },
            buffers: Cow::Borrowed(&[]),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn identity_hub_isolates_25_families_and_enforces_owner_first_retirement() {
        let hub = ContentIdentityHub::new();
        assert_eq!(GpuResourceFamily::ALL.len(), 25);

        let b1 = hub.allocate(GpuResourceFamily::Buffer);
        let t1 = hub.allocate(GpuResourceFamily::Texture);
        assert_eq!(b1, GenerationalResourceId { index: 0, epoch: 1 });
        assert_eq!(t1, GenerationalResourceId { index: 0, epoch: 1 });
        assert!(hub.is_awaiting_owner_free(GpuResourceFamily::Buffer, b1));

        // Releasing before owner ack is not done; allocating again produces index=1, epoch=1.
        let b2 = hub.allocate(GpuResourceFamily::Buffer);
        assert_eq!(b2, GenerationalResourceId { index: 1, epoch: 1 });
        assert_eq!(hub.live_count(GpuResourceFamily::Buffer), 2);

        // Only after FreeBuffer from GPU owner is b1's index reused with incremented epoch.
        assert!(hub.free_from_owner(GpuResourceFamily::Buffer, b1));
        assert!(!hub.free_from_owner(GpuResourceFamily::Buffer, b1));
        let b3 = hub.allocate(GpuResourceFamily::Buffer);
        assert_eq!(b3, GenerationalResourceId { index: 0, epoch: 2 });
        assert_ne!(b3, b1);
    }

    #[test]
    fn device_ready_barrier_buffers_early_loss_and_handles_outcome_matrix() {
        let mut owner = GpuOwnerLoop::new(Backends::empty());
        let hub = ContentIdentityHub::new();

        let d1: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let q1: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        owner
            .handle_request_device_outcome(RequestDeviceOutcome::Success, d1, q1)
            .unwrap();

        // Early loss is buffered until DeviceReady arrives
        owner.record_device_loss(d1, DeviceLostReason::Unknown, "early-loss");
        owner.record_device_loss(d1, DeviceLostReason::Destroyed, "duplicate-loss");
        assert!(owner.outbox.is_empty());

        owner.on_device_ready(d1);
        assert_eq!(
            owner.outbox,
            vec![WebGpuOwnerMsg::DeviceLost {
                device: from_remote_id(d1),
                reason: DeviceLostReason::Unknown,
                message: "early-loss".to_string(),
            }]
        );
        owner.outbox.clear();

        // Repeated DeviceReady does not re-emit
        owner.on_device_ready(d1);
        assert!(owner.outbox.is_empty());

        // UnsupportedFeature / LimitsExceeded emit FreeRejectedDevice
        let d2: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let q2: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        assert!(matches!(
            owner.handle_request_device_outcome(RequestDeviceOutcome::UnsupportedFeature, d2, q2),
            Err(RequestDeviceError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            owner.outbox.pop(),
            Some(WebGpuOwnerMsg::FreeRejectedDevice { .. })
        ));
    }

    #[test]
    fn closed_device_factory_mints_invalid_device_and_aborts_map_without_error_scope_noise() {
        let mut owner = GpuOwnerLoop::new(Backends::empty());
        let hub = ContentIdentityHub::new();

        let dev_raw = hub.allocate(GpuResourceFamily::Device);
        let queue_raw = hub.allocate(GpuResourceFamily::Queue);
        let dev_id: DeviceId = to_remote_id(dev_raw);
        let queue_id: QueueId = to_remote_id(queue_raw);

        owner
            .handle_request_device_outcome(
                RequestDeviceOutcome::OtherClosedDevice,
                dev_id,
                queue_id,
            )
            .expect("OtherClosedDevice resolves with already-lost device");

        assert!(!owner.global.resolve_device_id(dev_id).is_valid());

        // Buffered loss flushes when DeviceReady arrives
        owner.on_device_ready(dev_id);
        assert!(matches!(
            owner.outbox.pop(),
            Some(WebGpuOwnerMsg::DeviceLost {
                reason: DeviceLostReason::Unknown,
                ..
            })
        ));

        // Create buffer on closed device and mapAsync -> completes with Aborted, popErrorScope -> None
        let buf_id: BufferId = to_remote_id(hub.allocate(GpuResourceFamily::Buffer));
        owner.global.device_create_buffer(
            dev_id,
            &BufferDescriptor {
                label: None,
                size: 64,
                usage: BufferUsagesWebGPU::MAP_READ | BufferUsagesWebGPU::COPY_DST,
                mapped_at_creation: false,
            },
            buf_id,
        );
        owner
            .global
            .device_push_error_scope(dev_id, ErrorFilter::Validation);

        let observed: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        let observed_clone = Rc::clone(&observed);
        let signal = owner.queue.register_signal(move |sig| {
            if let OwnerQueueSignal::BufferMap(res) = sig {
                *observed_clone.borrow_mut() = Some(res);
            }
        });
        owner.global.buffer_map_async(
            buf_id,
            0,
            Some(64),
            BufferMapOperation {
                mode: MapMode::Read,
                callback: Some(Box::new(move |res: BufferAccessResult| {
                    let mapped = res.map_err(|e| format!("{e:?}"));
                    signal(OwnerQueueSignal::BufferMap(mapped));
                })),
            },
        );
        owner.poll_once(true);

        let map_res = observed
            .borrow_mut()
            .take()
            .expect("mapAsync callback fired");
        assert!(map_res.is_err(), "closed device mapAsync must abort");

        // Lost device emits NO validation errors on popErrorScope
        let popped = owner.global.device_pop_error_scope(dev_id).unwrap();
        assert!(popped.is_none());

        // Async compute pipeline on closed device resolves as invalid object (not rejected)
        let sm_id: ShaderModuleId = to_remote_id(hub.allocate(GpuResourceFamily::ShaderModule));
        owner.global.device_create_shader_module(
            dev_id,
            &ShaderModuleDescriptor {
                label: None,
                code: Cow::Borrowed("@compute @workgroup_size(1) fn main() {}"),
            },
            sm_id,
        );
        let cp_id: ComputePipelineId =
            to_remote_id(hub.allocate(GpuResourceFamily::ComputePipeline));
        let cp_desc = dummy_compute_pipeline_desc(sm_id, None, Some("main"));
        let outcome = owner.create_compute_pipeline_async(dev_id, &cp_desc, cp_id, true);
        assert_eq!(outcome, PipelineAsyncOutcome::ResolvedInvalidOnLostDevice);

        // Materializing invalid texture view inside nested validation scope suppresses error
        let tex_id: TextureId = to_remote_id(hub.allocate(GpuResourceFamily::Texture));
        owner.global.device_create_texture(
            dev_id,
            &TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: vec![],
            },
            tex_id,
        );
        let view_id: TextureViewId = to_remote_id(hub.allocate(GpuResourceFamily::TextureView));
        materialize_invalid_texture_view(&owner.global, dev_id, tex_id, view_id);

        owner.drop_device(dev_id);
        assert!(matches!(
            owner.outbox.pop(),
            Some(WebGpuOwnerMsg::FreeDevice { .. })
        ));
    }

    #[test]
    fn owner_queue_drains_map_async_before_submitted_work_done_and_guard_unmaps_on_drop() {
        let mut queue: OwnerQueue<OwnerQueueSignal> = OwnerQueue::new();
        let events = Rc::new(RefCell::new(Vec::<&'static str>::new()));

        let e1 = Rc::clone(&events);
        let sig_map = queue.register_signal(move |_| e1.borrow_mut().push("mapAsync"));
        let e2 = Rc::clone(&events);
        let sig_work = queue.register_signal(move |_| e2.borrow_mut().push("onSubmittedWorkDone"));

        // Fire signals in FIFO registration order
        sig_map(OwnerQueueSignal::BufferMap(Ok(())));
        sig_work(OwnerQueueSignal::SubmittedWorkDone);
        assert_eq!(queue.drain(), 2);
        assert_eq!(*events.borrow(), vec!["mapAsync", "onSubmittedWorkDone"]);

        // Cancel remaining signals in registration order
        let cancelled = Rc::new(RefCell::new(0usize));
        let c1 = Rc::clone(&cancelled);
        let _late = queue.register_signal(move |sig| {
            assert!(matches!(sig, OwnerQueueSignal::Aborted));
            *c1.borrow_mut() += 1;
        });
        assert_eq!(queue.cancel_all(|| OwnerQueueSignal::Aborted), 1);
        assert_eq!(*cancelled.borrow(), 1);

        // Bounds validation (explicit size + None => rest of buffer)
        assert_eq!(validate_mapping_range(64, 64, 16, Some(32)), Ok(16..48));
        assert_eq!(validate_mapping_range(64, 64, 16, None), Ok(16..64));
        assert!(matches!(
            validate_mapping_range(64, 64, 80, None),
            Err(MapValidationError::OutOfBounds { .. })
        ));
        assert!(matches!(
            validate_mapping_range(64, 32, 0, Some(32)),
            Err(MapValidationError::SizeMismatch { .. })
        ));
        assert!(matches!(
            validate_mapping_range(64, 64, u64::MAX, Some(2)),
            Err(MapValidationError::Overflow)
        ));
        assert!(matches!(
            validate_mapping_range(64, 64, 32, Some(48)),
            Err(MapValidationError::OutOfBounds { .. })
        ));

        // Guard unmaps on drop when undelivered
        let owner = GpuOwnerLoop::new(Backends::empty());
        let hub = ContentIdentityHub::new();
        let dev_id: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let queue_id: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        owner
            .closed_factory
            .mint_and_import_closed_device(&owner.global, dev_id, queue_id)
            .unwrap();
        let buf_id: BufferId = to_remote_id(hub.allocate(GpuResourceFamily::Buffer));
        owner.global.device_create_buffer(
            dev_id,
            &BufferDescriptor {
                label: None,
                size: 32,
                usage: BufferUsagesWebGPU::MAP_READ,
                mapped_at_creation: false,
            },
            buf_id,
        );
        let buf = owner.global.resolve_buffer_id(buf_id);
        let unmapped = Arc::new(AtomicBool::new(false));
        {
            let guard = MapDeliveryGuard::with_drop_flag(Arc::clone(&buf), Arc::clone(&unmapped));
            assert_eq!(guard.state(), MapDeliveryState::MappedPendingAck);
        }
        assert!(unmapped.load(Ordering::Acquire));

        let delivered_flag = Arc::new(AtomicBool::new(false));
        {
            let guard = MapDeliveryGuard::with_drop_flag(buf, Arc::clone(&delivered_flag));
            assert_eq!(guard.delivered(), MapDeliveryState::Delivered);
        }
        assert!(!delivered_flag.load(Ordering::Acquire));
    }

    #[test]
    fn memory_budget_and_device_lost_error_classification_match_spec() {
        assert_eq!(classify_error_type(ErrorType::DeviceLost), None);
        assert_eq!(
            classify_error_type(ErrorType::Validation),
            Some(WebGpuErrorKind::Validation)
        );
        assert_eq!(
            classify_error_type(ErrorType::OutOfMemory),
            Some(WebGpuErrorKind::OutOfMemory)
        );
        assert_eq!(
            classify_error_type(ErrorType::Internal),
            Some(WebGpuErrorKind::Internal)
        );

        let mut owner = GpuOwnerLoop::new(Backends::empty());
        let hub = ContentIdentityHub::new();
        let d: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let q: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        owner
            .handle_request_device_outcome(RequestDeviceOutcome::Success, d, q)
            .unwrap();
        owner.on_device_ready(d);
        assert!(owner.check_memory_budget(d, 94));
        assert!(!owner.check_memory_budget(d, 95));
        assert!(owner.outbox.is_empty());
        assert!(!owner.check_memory_budget(d, 99));
        assert!(matches!(
            owner.outbox.pop(),
            Some(WebGpuOwnerMsg::DeviceLost { .. })
        ));
    }

    #[test]
    fn owner_queue_marshals_worker_signal_and_cancels_teardown_cleanly() {
        let mut queue: OwnerQueue<usize> = OwnerQueue::new();
        let captured = Rc::new(RefCell::new(Vec::<usize>::new()));
        let captured_clone = Rc::clone(&captured);
        let signal = queue.register_signal(move |val| captured_clone.borrow_mut().push(val));
        assert_eq!(Rc::strong_count(&captured), 2);

        let handle = std::thread::spawn(move || {
            signal(42);
        });
        handle.join().expect("worker thread joined");
        assert!(captured.borrow().is_empty());
        assert_eq!(queue.drain(), 1);
        assert_eq!(*captured.borrow(), vec![42]);

        // Unfired callback registered and dropped on teardown releases its Rc capture cleanly
        let teardown_rc = Rc::new(());
        let teardown_clone = Rc::clone(&teardown_rc);
        let late_signal = queue.register_signal(move |_| {
            let _keep = &teardown_clone;
        });
        assert_eq!(Rc::strong_count(&teardown_rc), 2);
        assert_eq!(queue.cancel_all(|| 0), 1);
        assert_eq!(Rc::strong_count(&teardown_rc), 1);
        late_signal(99);
        assert_eq!(queue.drain(), 0);
    }

    #[test]
    fn closed_device_isolation_queue_done_and_cross_device_validation() {
        let mut owner = GpuOwnerLoop::new(Backends::empty());
        let hub = ContentIdentityHub::new();

        // Content adapter selection cannot see ClosedDeviceFactory's private NOOP instance
        let probe_adapter: AdapterId = to_remote_id(hub.allocate(GpuResourceFamily::Adapter));
        let req_opts = RequestAdapterOptions {
            power_preference: etalon_types::PowerPreference::None,
            force_fallback_adapter: false,
        };
        assert!(
            owner
                .global
                .request_adapter(&req_opts, false, Backends::all(), probe_adapter)
                .is_err()
        );

        let closed_dev: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let closed_queue: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        owner
            .closed_factory
            .mint_and_import_closed_device(&owner.global, closed_dev, closed_queue)
            .unwrap();

        let closed_buf: BufferId = to_remote_id(hub.allocate(GpuResourceFamily::Buffer));
        owner.global.device_create_buffer(
            closed_dev,
            &BufferDescriptor {
                label: None,
                size: 16,
                usage: BufferUsagesWebGPU::UNIFORM | BufferUsagesWebGPU::COPY_DST,
                mapped_at_creation: false,
            },
            closed_buf,
        );

        // Command submission on closed queue returns None, yet onSubmittedWorkDone fires
        let enc_id: CommandEncoderId =
            to_remote_id(hub.allocate(GpuResourceFamily::CommandEncoder));
        let cmd_id: CommandBufferId = to_remote_id(hub.allocate(GpuResourceFamily::CommandBuffer));
        owner
            .global
            .device_create_command_encoder(closed_dev, &Default::default(), enc_id);
        owner
            .global
            .command_encoder_finish(enc_id, &Default::default(), cmd_id);
        assert_eq!(owner.global.queue_submit(closed_queue, &[cmd_id]), None);
        let (done_tx, done_rx) = mpsc::channel();
        owner.global.queue_on_submitted_work_done(
            closed_queue,
            Box::new(move || {
                let _ = done_tx.send(());
            }),
        );
        owner.poll_once(true);
        done_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("onSubmittedWorkDone fires on closed queue");

        // Live device referencing a closed-device buffer hits Etalon Validation error;
        // invalid texture view materialization suppresses duplicate validation on creation.
        let (live_device, live_queue) = owner
            .closed_factory
            .adapter()
            .request_device(&DeviceDescriptor {
                label: None,
                required_limits: Limits::downlevel_defaults(),
                ..Default::default()
            })
            .unwrap();
        let live_dev: DeviceId = to_remote_id(hub.allocate(GpuResourceFamily::Device));
        let live_q: QueueId = to_remote_id(hub.allocate(GpuResourceFamily::Queue));
        owner.global.import_device(live_device, live_dev);
        owner.global.import_queue(live_queue, live_q);

        owner
            .global
            .device_push_error_scope(live_dev, ErrorFilter::Validation);
        let bgl_id: BindGroupLayoutId =
            to_remote_id(hub.allocate(GpuResourceFamily::BindGroupLayout));
        owner.global.device_create_bind_group_layout(
            live_dev,
            &BindGroupLayoutDescriptor {
                label: None,
                entries: Cow::Owned(vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStagesWebGPU::COMPUTE,
                    buffer: FfiOption::Some(BufferBindingLayout {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }),
                    sampler: FfiOption::None,
                    texture: FfiOption::None,
                    storage_texture: FfiOption::None,
                    external_texture: false,
                }]),
            },
            bgl_id,
        );
        let bg_id: BindGroupId = to_remote_id(hub.allocate(GpuResourceFamily::BindGroup));
        owner.global.device_create_bind_group(
            live_dev,
            &BindGroupDescriptor {
                label: None,
                layout: bgl_id,
                entries: Cow::Owned(vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: closed_buf,
                        offset: 0,
                        size: FfiOption::Some(16),
                    }),
                }]),
            },
            bg_id,
        );
        let cross_err = owner
            .global
            .device_pop_error_scope(live_dev)
            .unwrap()
            .expect("cross-device reference must fail validation");
        assert!(matches!(cross_err, EtalonError::Validation { .. }));

        // On a live device, invalid_texture_view suppresses duplicate validation at creation,
        // and rejects use when bound in a bind group.
        let tex_id: TextureId = to_remote_id(hub.allocate(GpuResourceFamily::Texture));
        owner.global.device_create_texture(
            live_dev,
            &TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: vec![],
            },
            tex_id,
        );
        let view_id: TextureViewId = to_remote_id(hub.allocate(GpuResourceFamily::TextureView));
        owner
            .global
            .device_push_error_scope(live_dev, ErrorFilter::Validation);
        materialize_invalid_texture_view(&owner.global, live_dev, tex_id, view_id);
        assert!(
            owner
                .global
                .device_pop_error_scope(live_dev)
                .unwrap()
                .is_none()
        );

        let tex_bgl: BindGroupLayoutId =
            to_remote_id(hub.allocate(GpuResourceFamily::BindGroupLayout));
        owner.global.device_create_bind_group_layout(
            live_dev,
            &BindGroupLayoutDescriptor {
                label: None,
                entries: Cow::Owned(vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStagesWebGPU::COMPUTE,
                    buffer: FfiOption::None,
                    sampler: FfiOption::None,
                    texture: FfiOption::Some(TextureBindingLayout {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    }),
                    storage_texture: FfiOption::None,
                    external_texture: false,
                }]),
            },
            tex_bgl,
        );
        owner
            .global
            .device_push_error_scope(live_dev, ErrorFilter::Validation);
        let bad_bg: BindGroupId = to_remote_id(hub.allocate(GpuResourceFamily::BindGroup));
        owner.global.device_create_bind_group(
            live_dev,
            &BindGroupDescriptor {
                label: None,
                layout: tex_bgl,
                entries: Cow::Owned(vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view_id),
                }]),
            },
            bad_bg,
        );
        let view_err = owner
            .global
            .device_pop_error_scope(live_dev)
            .unwrap()
            .expect("binding invalid texture view must trigger validation error");
        assert!(matches!(view_err, EtalonError::Validation { .. }));

        // write_mapped_bytes safe copy & bounds rejection
        let mapped_buf: BufferId = to_remote_id(hub.allocate(GpuResourceFamily::Buffer));
        owner.global.device_create_buffer(
            live_dev,
            &BufferDescriptor {
                label: None,
                size: 16,
                usage: BufferUsagesWebGPU::MAP_WRITE | BufferUsagesWebGPU::COPY_SRC,
                mapped_at_creation: true,
            },
            mapped_buf,
        );
        let src = [7u8; 16];
        assert!(matches!(
            write_mapped_bytes(&owner.global, mapped_buf, 16, &[0u8; 8], 0..8),
            Err(MapValidationError::SharedMemoryLengthMismatch { .. })
        ));
        assert!(matches!(
            write_mapped_bytes(
                &owner.global,
                mapped_buf,
                16,
                &src,
                Range { start: 8, end: 4 }
            ),
            Err(MapValidationError::OutOfBounds { .. })
        ));
        assert!(matches!(
            write_mapped_bytes(&owner.global, mapped_buf, 16, &src, 8..20),
            Err(MapValidationError::OutOfBounds { .. })
        ));
        write_mapped_bytes(&owner.global, mapped_buf, 16, &src, 8..16)
            .expect("safe mapped range write & unmap succeeds");
    }
}
