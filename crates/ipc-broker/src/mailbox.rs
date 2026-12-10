// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Bounded frame & zero-copy GPU surface mailbox bound to `RouteStamp` epochs.

use browser_abi::gpu::ZeroCopyGpuHandle;
use browser_abi::ipc::{
    Frame, FrameLayout, FrameMailbox, FrameSlotPayload, ProtocolError, RouteStamp,
    ZeroCopySurfaceFrame, checked_frame_layout,
};

/// Broker-side wrapper around `browser_abi::ipc::FrameMailbox` tracking active
/// `RouteStamp` transitions, capture reservation, and zero-copy GPU surface handoffs.
pub struct SurfaceMailbox {
    stamp: RouteStamp,
    inner: FrameMailbox,
}

impl SurfaceMailbox {
    pub fn new(stamp: RouteStamp) -> Self {
        Self {
            stamp,
            inner: FrameMailbox::new(stamp),
        }
    }

    pub fn stamp(&self) -> RouteStamp {
        self.stamp
    }

    /// Validates dimensions and reserves 4x conservative readback memory before capture.
    pub fn reserve_readback_layout(width: u32, height: u32) -> Result<FrameLayout, ProtocolError> {
        checked_frame_layout(width, height)
    }

    pub fn begin_capture(&mut self, capture_id: u64) -> Result<(), ProtocolError> {
        self.inner.begin_capture(capture_id)
    }

    pub fn publish_rgba(&mut self, frame: Frame) -> Result<(), ProtocolError> {
        self.inner.publish(frame)
    }

    pub fn publish_zero_copy(&mut self, frame: ZeroCopySurfaceFrame) -> Result<(), ProtocolError> {
        self.inner.publish_zero_copy(frame)
    }

    /// Publishes a `ZeroCopyGpuHandle` for the current capture id & sequence.
    pub fn publish_gpu_handle(
        &mut self,
        sequence: u64,
        capture_id: u64,
        handle: ZeroCopyGpuHandle,
    ) -> Result<(), ProtocolError> {
        self.inner.publish_zero_copy(ZeroCopySurfaceFrame {
            stamp: self.stamp,
            sequence,
            capture_id,
            handle,
        })
    }

    pub fn take_rgba(&mut self) -> Option<Frame> {
        self.inner.take()
    }

    pub fn take_payload(&mut self) -> Option<FrameSlotPayload> {
        self.inner.take_payload()
    }

    /// Rotates the active `RouteStamp` on navigation/resize/document epoch change,
    /// discarding any in-flight capture or stale frame.
    pub fn invalidate(&mut self, next_stamp: RouteStamp) {
        self.stamp = next_stamp;
        self.inner.invalidate(next_stamp);
    }

    /// Accepts a worker invalidation only if `RouteStamp::accepts_worker_invalidation` holds.
    pub fn accept_worker_invalidation(
        &mut self,
        incoming: RouteStamp,
    ) -> Result<(), ProtocolError> {
        if !self.stamp.accepts_worker_invalidation(incoming) {
            return Err(ProtocolError::StaleFrame);
        }
        self.invalidate(incoming);
        Ok(())
    }

    pub fn cancel_capture(&mut self) {
        self.inner.cancel_capture();
    }

    pub fn close(&mut self) {
        self.inner.close();
    }
}
