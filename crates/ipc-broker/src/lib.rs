// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Trusted parent ↔ worker IPC broker (`WP-8`, `#![forbid(unsafe_code)]`).
//!
//! Unites `ipc-channel`, `aether-chora-bridge-protocol` (`CHOR` v1),
//! `browser_abi::ipc` (`PeerGuard`, `FrameMailbox`, `ZeroCopySurfaceFrame`), and
//! `host_capabilities::messaging` (`HostMessagingService`, `PendingHostRequests`).

#![forbid(unsafe_code)]

pub mod mailbox;
pub mod message_lifecycle;
pub mod messaging_broker;
pub mod protocol_bridge;
pub mod transport;

pub use browser_abi::gpu::{GpuResourceFamily, SurfacePixelFormat, ZeroCopyGpuHandle};
pub use browser_abi::ipc::{
    CallerContext, Control, ControlEnvelope, ExecutionProfile, Frame, FrameLayout, FrameMailbox,
    FrameSlotPayload, MAX_CHANNEL_BYTES, MAX_CONTROL_BYTES, MAX_DEADLINE_SECS, MAX_FRAME_BYTES,
    MAX_PAYLOAD_BYTES, MAX_PENDING, MAX_REPLY_BYTES, Nonce, PeerGuard, PeerRole, ProtocolError,
    ReplyError, RouteStamp, Sequence, VerifiedMessage, WireMessage, WorkerFailure,
    ZeroCopySurfaceFrame, checked_frame_layout, validate_channel_name,
};
pub use host_capabilities::messaging::{
    ActiveRouteSnapshot, CancellationToken, HostMessageRequestHandle, HostMessagingEligibility,
    HostMessagingService, PendingHostRequests, PendingRequestMeta, bound_reply,
    validate_host_messaging_eligibility,
};
pub use mailbox::SurfaceMailbox;
pub use message_lifecycle::{PendingRequest, PendingRequests};
pub use messaging_broker::{ChannelHandlerRegistry, HostMessageSubmission, HostMessagingBroker};
pub use protocol_bridge::{read_chor_message, write_chor_message};
pub use transport::{BrokerEndpoint, IpcOneShotBroker, TransportPacket};
