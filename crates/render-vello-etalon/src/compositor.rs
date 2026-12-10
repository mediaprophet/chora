use std::collections::BTreeMap;

use browser_abi::gpu::{GpuSurfacePresenter, SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{
    Frame, FrameMailbox, FrameSlotPayload, ProtocolError, RouteStamp, ZeroCopySurfaceFrame,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceSlot {
    pub surface_id: u64,
    pub stamp: RouteStamp,
    pub format: SurfacePixelFormat,
    pub latest_handle: Option<ZeroCopyGpuHandle>,
    pub present_count: u64,
}

/// Cross-process GPU surface presenter implementing frozen [`GpuSurfacePresenter`] and bridging
/// zero-copy GPU handles into [`FrameMailbox`] without CPU pixel readback.
#[derive(Default)]
pub struct EtalonSurfacePresenter {
    next_surface_id: u64,
    surfaces: BTreeMap<u64, SurfaceSlot>,
}

impl EtalonSurfacePresenter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn surface(&self, surface_id: u64) -> Option<&SurfaceSlot> {
        self.surfaces.get(&surface_id)
    }

    /// Publishes a [`ZeroCopySurfaceFrame`] directly into `mailbox` with zero CPU pixel copies.
    pub fn publish_to_mailbox(
        &mut self,
        mailbox: &mut FrameMailbox,
        surface_id: u64,
        stamp: RouteStamp,
        sequence: u64,
        capture_id: u64,
        handle: ZeroCopyGpuHandle,
    ) -> Result<(), ProtocolError> {
        self.present_surface(surface_id, stamp, handle);
        let frame = ZeroCopySurfaceFrame {
            stamp,
            sequence,
            capture_id,
            handle,
        };
        mailbox.publish_zero_copy(frame)
    }

    /// Publishes a CPU RGBA8 fallback frame into `mailbox`.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_cpu_fallback_frame(
        &self,
        mailbox: &mut FrameMailbox,
        stamp: RouteStamp,
        sequence: u64,
        capture_id: u64,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<(), ProtocolError> {
        mailbox.publish(Frame {
            stamp,
            sequence,
            capture_id,
            width,
            height,
            rgba,
        })
    }

    /// Returns `true` if `handle` represents a true zero-copy OS GPU surface handle
    /// (`DxgiSharedHandle`, `DmaBuf`, or `IoSurface`) requiring zero CPU pixel allocations.
    #[inline]
    pub const fn is_zero_copy_handle(handle: &ZeroCopyGpuHandle) -> bool {
        matches!(
            handle,
            ZeroCopyGpuHandle::DxgiSharedHandle { .. }
                | ZeroCopyGpuHandle::DmaBuf { .. }
                | ZeroCopyGpuHandle::IoSurface { .. }
        )
    }

    /// Consumes the latest zero-copy frame from `mailbox` if present without touching CPU pixel buffers.
    pub fn take_zero_copy_frame(mailbox: &mut FrameMailbox) -> Option<ZeroCopySurfaceFrame> {
        match mailbox.take_payload() {
            Some(FrameSlotPayload::ZeroCopySurface(z)) => Some(z),
            Some(other) => {
                // Only ZeroCopySurface handles are consumed here.
                let _ = other;
                None
            }
            None => None,
        }
    }
}

impl GpuSurfacePresenter for EtalonSurfacePresenter {
    fn register_surface(&mut self, stamp: RouteStamp, format: SurfacePixelFormat) -> u64 {
        self.next_surface_id = self
            .next_surface_id
            .checked_add(1)
            .expect("surface ID exhausted");
        let id = self.next_surface_id;
        self.surfaces.insert(
            id,
            SurfaceSlot {
                surface_id: id,
                stamp,
                format,
                latest_handle: None,
                present_count: 0,
            },
        );
        id
    }

    fn present_surface(&mut self, surface_id: u64, stamp: RouteStamp, handle: ZeroCopyGpuHandle) {
        if let Some(slot) = self.surfaces.get_mut(&surface_id)
            && slot.stamp == stamp
        {
            slot.latest_handle = Some(handle);
            slot.present_count += 1;
        }
    }

    fn retire_surface(&mut self, surface_id: u64) {
        self.surfaces.remove(&surface_id);
    }
}

#[cfg(feature = "native-shared-handles")]
pub mod shared_handle_ffi {
    //! Opt-in OS native shared handle import/export (`DXGI` / `DMA-BUF` / `IOSurface`) via `etalon`.

    use etalon::Device;

    /// Wraps `etalon::Device` HAL import boundary when `native-shared-handles` is explicitly enabled.
    ///
    /// # Safety
    /// Caller must ensure any native handle (`HANDLE` / `dma-buf fd` / `IOSurfaceID`) is valid for
    /// the lifetime of the imported texture, owned by the matching physical GPU adapter, matches
    /// `initial_state` (unless `TextureUses::UNINITIALIZED`), and has defined contents if `cleared` is `true`.
    #[allow(unsafe_code)]
    pub unsafe fn import_shared_texture_from_hal<A: etalon_hal::Api>(
        device: &Device,
        hal_texture: A::Texture,
        desc: &etalon::TextureDescriptor<'_>,
        initial_state: etalon::TextureUses,
        cleared: bool,
    ) -> etalon::Texture {
        // SAFETY: Preconditions enforced by caller contract documented above.
        unsafe { device.create_texture_from_hal::<A>(hal_texture, desc, initial_state, cleared) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::gpu::GenerationalResourceId;

    fn test_stamp() -> RouteStamp {
        RouteStamp {
            session: [0x5A; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        }
    }

    #[test]
    fn presenter_publishes_zero_copy_handles_to_frame_mailbox_with_zero_cpu_bytes() {
        let stamp = test_stamp();
        let mut presenter = EtalonSurfacePresenter::new();
        let sid = presenter.register_surface(stamp, SurfacePixelFormat::Bgra8Unorm);
        let mut mailbox = FrameMailbox::new(stamp);

        for (seq, cap, handle) in [
            (
                1_u64,
                10_u64,
                ZeroCopyGpuHandle::DxgiSharedHandle {
                    handle: 0x1234_5678,
                    width: 1920,
                    height: 1080,
                    format: SurfacePixelFormat::Bgra8Unorm,
                },
            ),
            (
                2_u64,
                11_u64,
                ZeroCopyGpuHandle::DmaBuf {
                    fd_id: 7,
                    stride: 7680,
                    modifier: 0,
                    width: 1920,
                    height: 1080,
                    format: SurfacePixelFormat::Rgba8Unorm,
                },
            ),
            (
                3_u64,
                12_u64,
                ZeroCopyGpuHandle::IoSurface {
                    surface_id: 99,
                    width: 1280,
                    height: 720,
                    format: SurfacePixelFormat::Bgra8Unorm,
                },
            ),
        ] {
            assert!(EtalonSurfacePresenter::is_zero_copy_handle(&handle));
            mailbox.begin_capture(cap).unwrap();
            presenter
                .publish_to_mailbox(&mut mailbox, sid, stamp, seq, cap, handle)
                .unwrap();
            let got = EtalonSurfacePresenter::take_zero_copy_frame(&mut mailbox).unwrap();
            assert_eq!(got.handle, handle);
            assert_eq!(got.sequence, seq);
        }

        // CpuFallbackStaging handle is still valid metadata when GPU sharing is unavailable
        let fallback = ZeroCopyGpuHandle::CpuFallbackStaging {
            buffer_id: GenerationalResourceId { index: 1, epoch: 1 },
            width: 64,
            height: 64,
            bytes_per_row: 256,
            format: SurfacePixelFormat::Rgba8Unorm,
        };
        assert!(!EtalonSurfacePresenter::is_zero_copy_handle(&fallback));

        presenter.retire_surface(sid);
        assert!(presenter.surface(sid).is_none());
    }
}
