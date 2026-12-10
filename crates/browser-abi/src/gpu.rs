//! Frozen Etalon WebGPU lifecycle, generational resource IDs, and zero-copy GPU surface handles.

use crate::ipc::RouteStamp;
use core::num::NonZeroU64;
use serde::{Deserialize, Serialize};

/// All 25 WebGPU/Etalon resource families maintained by independent generational allocators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GpuResourceFamily {
    Adapter,
    Surface,
    Device,
    Queue,
    Buffer,
    TextureView,
    Texture,
    ExternalTexture,
    Sampler,
    BindGroupLayout,
    PipelineLayout,
    BindGroup,
    ShaderModule,
    RenderPipeline,
    ComputePipeline,
    PipelineCache,
    CommandEncoder,
    CommandBuffer,
    RenderPassEncoder,
    ComputePassEncoder,
    RenderBundleEncoder,
    RenderBundle,
    QuerySet,
    Blas,
    Tlas,
}

impl GpuResourceFamily {
    pub const ALL: [Self; 25] = [
        Self::Adapter,
        Self::Surface,
        Self::Device,
        Self::Queue,
        Self::Buffer,
        Self::TextureView,
        Self::Texture,
        Self::ExternalTexture,
        Self::Sampler,
        Self::BindGroupLayout,
        Self::PipelineLayout,
        Self::BindGroup,
        Self::ShaderModule,
        Self::RenderPipeline,
        Self::ComputePipeline,
        Self::PipelineCache,
        Self::CommandEncoder,
        Self::CommandBuffer,
        Self::RenderPassEncoder,
        Self::ComputePassEncoder,
        Self::RenderBundleEncoder,
        Self::RenderBundle,
        Self::QuerySet,
        Self::Blas,
        Self::Tlas,
    ];
}

/// Generational `(index, epoch)` identifier isomorphic to `etalon-core-remote-types` `RawId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GenerationalResourceId {
    pub index: u32,
    pub epoch: u32,
}

impl GenerationalResourceId {
    /// Packs `(index, epoch)` into a `NonZeroU64` (`None` if both `index == 0` and `epoch == 0`).
    pub const fn to_nonzero_u64(self) -> Option<NonZeroU64> {
        let raw = (self.index as u64) | ((self.epoch as u64) << 32);
        NonZeroU64::new(raw)
    }

    /// Unpacks a `NonZeroU64` into `(index, epoch)`.
    pub const fn from_nonzero_u64(raw: NonZeroU64) -> Self {
        let val = raw.get();
        Self {
            index: val as u32,
            epoch: (val >> 32) as u32,
        }
    }
}

/// Supported WebGPU canvas presentation pixel formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfacePixelFormat {
    Bgra8Unorm,
    Rgba8Unorm,
}

/// Cross-process zero-copy GPU texture handle (with bounded CPU staging fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZeroCopyGpuHandle {
    DxgiSharedHandle {
        handle: u64,
        width: u32,
        height: u32,
        format: SurfacePixelFormat,
    },
    DmaBuf {
        fd_id: u64,
        stride: u32,
        modifier: u64,
        width: u32,
        height: u32,
        format: SurfacePixelFormat,
    },
    IoSurface {
        surface_id: u32,
        width: u32,
        height: u32,
        format: SurfacePixelFormat,
    },
    CpuFallbackStaging {
        buffer_id: GenerationalResourceId,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        format: SurfacePixelFormat,
    },
}

/// W3C WebGPU `GPUDeviceLostReason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceLostReason {
    Unknown,
    Destroyed,
}

/// Device readiness and early-loss barrier state machine (Spec 01 §3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceReadyState {
    pub ready: bool,
    pub retired: bool,
    pub lost: bool,
    pub pending: Option<(DeviceLostReason, String)>,
}

impl DeviceReadyState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a device-loss callback from the GPU owner.
    ///
    /// Returns `Some(...)` immediately only when `!retired && !lost && ready`.
    /// If `!ready`, buffers the event in `pending` until `mark_ready()` fires.
    pub fn record_loss(
        &mut self,
        reason: DeviceLostReason,
        message: impl Into<String>,
    ) -> Option<(DeviceLostReason, String)> {
        if self.retired || self.lost {
            return None;
        }
        self.lost = true;
        let event = (reason, message.into());
        if self.ready {
            Some(event)
        } else {
            self.pending = Some(event);
            None
        }
    }

    /// Marks the device registered on the script side (`DeviceReady`), flushing any buffered loss once.
    pub fn mark_ready(&mut self) -> Option<(DeviceLostReason, String)> {
        if self.retired {
            return None;
        }
        self.ready = true;
        self.pending.take()
    }

    /// Retires the device scope (`DropDevice` or undelivered success), cancelling pending loss.
    pub fn retire(&mut self) {
        self.retired = true;
        self.pending = None;
    }
}

/// Outcome matrix for `GPUAdapter.requestDevice()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RequestDeviceOutcome {
    Success,
    SuccessUndelivered,
    UnsupportedFeature,
    LimitsExceeded,
    OtherClosedDevice,
}

/// Guard state for acknowledged async buffer-map delivery (`MapDelivery`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MapDeliveryState {
    Unmapped,
    MappedPendingAck,
    Delivered,
}

/// W3C WebGPU error classification (`DeviceLost` is excluded from error scopes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WebGpuErrorKind {
    Validation,
    OutOfMemory,
    Internal,
}

/// Etalon GPU memory budget thresholds (Spec 01 §1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuMemoryBudget;

impl GpuMemoryBudget {
    pub const CREATION_LIMIT_PCT: u8 = 95;
    pub const DEVICE_LOSS_PCT: u8 = 99;

    pub const fn allows_creation(used_pct: u8) -> bool {
        used_pct < Self::CREATION_LIMIT_PCT
    }

    pub const fn triggers_device_loss(used_pct: u8) -> bool {
        used_pct >= Self::DEVICE_LOSS_PCT
    }
}

/// Per-slot state in the `GPUCanvasContext` staging ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanvasStagingSlotState {
    Unassigned,
    Available,
    Mapping,
    Mapped,
}

/// Three-state render machine for Vello 2D canvas targets (`VelloDrawTarget`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VelloRenderState {
    Drawing,
    RenderedToTexture,
    RenderedToBuffer,
}

/// Cross-process GPU surface presentation boundary (`render-vello-etalon`).
pub trait GpuSurfacePresenter {
    fn register_surface(&mut self, stamp: RouteStamp, format: SurfacePixelFormat) -> u64;
    fn present_surface(&mut self, surface_id: u64, stamp: RouteStamp, handle: ZeroCopyGpuHandle);
    fn retire_surface(&mut self, surface_id: u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_families_count_and_generational_id_roundtrip() {
        assert_eq!(GpuResourceFamily::ALL.len(), 25);
        assert_eq!(
            GenerationalResourceId { index: 0, epoch: 0 }.to_nonzero_u64(),
            None
        );

        let samples = [
            (0_u32, 1_u32),
            (1, 1),
            (u32::MAX / 2, 7),
            (u32::MAX, u32::MAX),
        ];
        for (index, epoch) in samples {
            let id = GenerationalResourceId { index, epoch };
            let packed = id.to_nonzero_u64().expect("non-zero");
            let unpacked = GenerationalResourceId::from_nonzero_u64(packed);
            assert_eq!(unpacked, id);
        }
    }

    #[test]
    fn device_ready_state_buffers_early_loss_and_delivers_at_most_once() {
        // Early loss buffered until mark_ready
        let mut s1 = DeviceReadyState::new();
        assert_eq!(s1.record_loss(DeviceLostReason::Destroyed, "early"), None);
        assert_eq!(s1.record_loss(DeviceLostReason::Unknown, "duplicate"), None);
        assert_eq!(
            s1.mark_ready(),
            Some((DeviceLostReason::Destroyed, "early".to_string()))
        );
        assert_eq!(s1.mark_ready(), None);

        // Loss after ready fires immediately once
        let mut s2 = DeviceReadyState::new();
        assert_eq!(s2.mark_ready(), None);
        assert_eq!(
            s2.record_loss(DeviceLostReason::Unknown, "oom"),
            Some((DeviceLostReason::Unknown, "oom".to_string()))
        );
        assert_eq!(s2.record_loss(DeviceLostReason::Unknown, "again"), None);

        // Retire cancels buffered loss and blocks later transitions
        let mut s3 = DeviceReadyState::new();
        assert_eq!(s3.record_loss(DeviceLostReason::Unknown, "pending"), None);
        s3.retire();
        assert_eq!(s3.mark_ready(), None);
        assert_eq!(s3.record_loss(DeviceLostReason::Destroyed, "late"), None);
    }

    #[test]
    fn memory_budget_thresholds_match_spec() {
        assert!(GpuMemoryBudget::allows_creation(94));
        assert!(!GpuMemoryBudget::allows_creation(95));
        assert!(!GpuMemoryBudget::triggers_device_loss(98));
        assert!(GpuMemoryBudget::triggers_device_loss(99));
    }
}
