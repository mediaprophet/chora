use browser_abi::gpu::{
    CanvasStagingSlotState, GenerationalResourceId, GpuResourceFamily, SurfacePixelFormat,
    ZeroCopyGpuHandle,
};
use etalon_types::TextureUsages;
use thiserror::Error;

use crate::lifecycle::{ContentIdentityHub, WebGpuOwnerMsg};
use crate::vello_target::aligned_bytes_per_row;

/// Number of staging ring slots reserved per `GPUCanvasContext` (Spec 01 §7.1).
pub const PRESENTATION_BUFFER_COUNT: usize = 10;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanvasConfigError {
    #[error("TRANSIENT_ATTACHMENT usage is forbidden on WebGPU canvas context")]
    TransientAttachmentForbidden,
    #[error("invalid canvas dimensions ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("canvas context is destroyed")]
    Destroyed,
    #[error("no available staging slot in 10-slot presentation ring")]
    StagingRingExhausted,
}

/// Configuration for a [`GpuCanvasContext`] presentation surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanvasConfiguration {
    pub width: u32,
    pub height: u32,
    pub format: SurfacePixelFormat,
    pub usage: TextureUsages,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingRingSlot {
    pub buffer_id: GenerationalResourceId,
    pub state: CanvasStagingSlotState,
    pub byte_size: u64,
    pub epoch: u64,
}

/// Result of presenting a frame through [`GpuCanvasContext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentationResult {
    Promoted {
        epoch: u64,
        handle: ZeroCopyGpuHandle,
        slot_index: Option<usize>,
    },
    DroppedStaleEpoch {
        frame_epoch: u64,
        current_epoch: u64,
    },
}

/// `GPUCanvasContext` staging ring & monotonic epoch presentation state machine (Spec 01 §7.1).
pub struct GpuCanvasContext {
    config: Option<CanvasConfiguration>,
    slots: [StagingRingSlot; PRESENTATION_BUFFER_COUNT],
    current_epoch: u64,
    latest_presented_epoch: u64,
    latest_handle: Option<ZeroCopyGpuHandle>,
    destroyed: bool,
}

impl GpuCanvasContext {
    /// Reserves `PRESENTATION_BUFFER_COUNT = 10` buffer IDs in `Unassigned` state.
    pub fn new(ids: &ContentIdentityHub) -> Self {
        let slots = std::array::from_fn(|_| StagingRingSlot {
            buffer_id: ids.allocate(GpuResourceFamily::Buffer),
            state: CanvasStagingSlotState::Unassigned,
            byte_size: 0,
            epoch: 0,
        });
        Self {
            config: None,
            slots,
            current_epoch: 0,
            latest_presented_epoch: 0,
            latest_handle: None,
            destroyed: false,
        }
    }

    pub fn configure(&mut self, config: CanvasConfiguration) -> Result<(), CanvasConfigError> {
        if self.destroyed {
            return Err(CanvasConfigError::Destroyed);
        }
        if config.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) {
            return Err(CanvasConfigError::TransientAttachmentForbidden);
        }
        if config.width == 0 || config.height == 0 {
            return Err(CanvasConfigError::InvalidDimensions {
                width: config.width,
                height: config.height,
            });
        }
        self.current_epoch = self.current_epoch.saturating_add(1);
        self.config = Some(config);
        let bytes_per_row = aligned_bytes_per_row(config.width);
        let needed_bytes = u64::from(bytes_per_row) * u64::from(config.height);
        for slot in &mut self.slots {
            if slot.state == CanvasStagingSlotState::Unassigned {
                slot.state = CanvasStagingSlotState::Available;
                slot.byte_size = needed_bytes;
            }
        }
        Ok(())
    }

    pub fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    pub fn latest_presented_epoch(&self) -> u64 {
        self.latest_presented_epoch
    }

    pub fn latest_handle(&self) -> Option<ZeroCopyGpuHandle> {
        self.latest_handle
    }

    pub fn slots(&self) -> &[StagingRingSlot; PRESENTATION_BUFFER_COUNT] {
        &self.slots
    }

    /// Presents a zero-copy GPU texture handle (`DxgiSharedHandle` / `DmaBuf` / `IoSurface`)
    /// gated by monotonic `frame_epoch >= latest_presented_epoch`.
    pub fn present_zero_copy(
        &mut self,
        frame_epoch: u64,
        handle: ZeroCopyGpuHandle,
    ) -> Result<PresentationResult, CanvasConfigError> {
        if self.destroyed {
            return Err(CanvasConfigError::Destroyed);
        }
        if frame_epoch < self.latest_presented_epoch {
            return Ok(PresentationResult::DroppedStaleEpoch {
                frame_epoch,
                current_epoch: self.latest_presented_epoch,
            });
        }
        self.latest_presented_epoch = frame_epoch;
        self.latest_handle = Some(handle);
        Ok(PresentationResult::Promoted {
            epoch: frame_epoch,
            handle,
            slot_index: None,
        })
    }

    /// Acquires an `Available` slot in the 10-slot ring (`Available -> Mapping`),
    /// recreating size metadata if configuration dimensions changed.
    pub fn begin_staging_map(&mut self, frame_epoch: u64) -> Result<usize, CanvasConfigError> {
        if self.destroyed {
            return Err(CanvasConfigError::Destroyed);
        }
        let cfg = self.config.ok_or(CanvasConfigError::InvalidDimensions {
            width: 0,
            height: 0,
        })?;
        let needed = u64::from(aligned_bytes_per_row(cfg.width)) * u64::from(cfg.height);
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.state == CanvasStagingSlotState::Available {
                slot.state = CanvasStagingSlotState::Mapping;
                slot.byte_size = needed;
                slot.epoch = frame_epoch;
                return Ok(idx);
            }
        }
        Err(CanvasConfigError::StagingRingExhausted)
    }

    /// Completes staging readback (`Mapping -> Mapped -> Available`) and promotes if epoch is current.
    pub fn finish_staging_map(
        &mut self,
        slot_index: usize,
    ) -> Result<PresentationResult, CanvasConfigError> {
        if self.destroyed {
            return Err(CanvasConfigError::Destroyed);
        }
        let cfg = self.config.ok_or(CanvasConfigError::InvalidDimensions {
            width: 0,
            height: 0,
        })?;
        let slot = &mut self.slots[slot_index];
        slot.state = CanvasStagingSlotState::Mapped;
        let frame_epoch = slot.epoch;
        let handle = ZeroCopyGpuHandle::CpuFallbackStaging {
            buffer_id: slot.buffer_id,
            width: cfg.width,
            height: cfg.height,
            bytes_per_row: aligned_bytes_per_row(cfg.width),
            format: cfg.format,
        };
        slot.state = CanvasStagingSlotState::Available;

        if frame_epoch < self.latest_presented_epoch {
            return Ok(PresentationResult::DroppedStaleEpoch {
                frame_epoch,
                current_epoch: self.latest_presented_epoch,
            });
        }
        self.latest_presented_epoch = frame_epoch;
        self.latest_handle = Some(handle);
        Ok(PresentationResult::Promoted {
            epoch: frame_epoch,
            handle,
            slot_index: Some(slot_index),
        })
    }

    /// Releases all inactive staging buffers on `DestroyContext`, emitting `FreeResource(Buffer, id)`.
    pub fn destroy_context(&mut self, outbox: &mut Vec<WebGpuOwnerMsg>) {
        self.destroyed = true;
        self.latest_handle = None;
        for slot in &mut self.slots {
            if slot.state != CanvasStagingSlotState::Mapping {
                slot.state = CanvasStagingSlotState::Unassigned;
                outbox.push(WebGpuOwnerMsg::FreeResource {
                    family: GpuResourceFamily::Buffer,
                    id: slot.buffer_id,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_context_rejects_transient_attachment_and_enforces_10_slot_epoch_gating() {
        let ids = ContentIdentityHub::new();
        let mut ctx = GpuCanvasContext::new(&ids);
        assert_eq!(ctx.slots().len(), PRESENTATION_BUFFER_COUNT);

        // TRANSIENT_ATTACHMENT is rejected fail-closed
        let bad = ctx.configure(CanvasConfiguration {
            width: 64,
            height: 64,
            format: SurfacePixelFormat::Bgra8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
        });
        assert_eq!(bad, Err(CanvasConfigError::TransientAttachmentForbidden));

        // Valid Rgba8Unorm configuration activates all 10 slots
        ctx.configure(CanvasConfiguration {
            width: 64,
            height: 64,
            format: SurfacePixelFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        })
        .unwrap();

        let s0 = ctx.begin_staging_map(2).unwrap();
        assert_eq!(ctx.slots()[s0].state, CanvasStagingSlotState::Mapping);
        let p2 = ctx.finish_staging_map(s0).unwrap();
        assert!(matches!(p2, PresentationResult::Promoted { epoch: 2, .. }));

        // Stale epoch 1 is dropped
        let s1 = ctx.begin_staging_map(1).unwrap();
        let stale = ctx.finish_staging_map(s1).unwrap();
        assert!(matches!(
            stale,
            PresentationResult::DroppedStaleEpoch {
                frame_epoch: 1,
                current_epoch: 2
            }
        ));

        // Zero-copy handle promotes epoch 3
        let zc = ctx
            .present_zero_copy(
                3,
                ZeroCopyGpuHandle::DxgiSharedHandle {
                    handle: 0xDEAD_BEEF,
                    width: 64,
                    height: 64,
                    format: SurfacePixelFormat::Bgra8Unorm,
                },
            )
            .unwrap();
        assert!(matches!(zc, PresentationResult::Promoted { epoch: 3, .. }));

        let mut outbox = Vec::new();
        ctx.destroy_context(&mut outbox);
        assert_eq!(outbox.len(), PRESENTATION_BUFFER_COUNT);
    }
}
