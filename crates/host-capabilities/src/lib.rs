//! Frozen clean-room host capability contracts (`WP-0B`).
//!
//! Zero `unsafe`, zero ambient authority.

#![forbid(unsafe_code)]

pub mod keystore;
pub mod messaging;
pub mod net_storage;
pub mod qualia_bridge;
pub mod tls_protocols;

use browser_abi::ipc::{CallerContext, ReplyError, RouteStamp};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Auditable caller and delegation context accompanying privileged host capability calls.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityAuditContext {
    pub caller: CallerContext,
    pub stamp: RouteStamp,
    pub actor_id: String,
    pub delegation_id: Option<String>,
}

/// Unified host capability error surface.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum CapabilityError {
    #[error("capability denied")]
    Denied,
    #[error("invalid caller context")]
    InvalidContext,
    #[error("capability busy")]
    Busy,
    #[error("capability timed out")]
    TimedOut,
    #[error("payload exceeds size limit")]
    TooLarge,
    #[error("capability unavailable")]
    Unavailable,
    #[error("operation not supported")]
    NotSupported,
    #[error("operation failed: {0}")]
    Operation(String),
}

impl From<ReplyError> for CapabilityError {
    fn from(value: ReplyError) -> Self {
        match value {
            ReplyError::Denied => Self::Denied,
            ReplyError::Cancelled | ReplyError::InvalidContext => Self::InvalidContext,
            ReplyError::TimedOut => Self::TimedOut,
            ReplyError::Unavailable => Self::Unavailable,
            ReplyError::TooLarge => Self::TooLarge,
            ReplyError::Busy => Self::Busy,
        }
    }
}

/// Top-level capability bundle exposed to trusted host embedders and IPC brokers.
pub trait HostCapabilities {
    fn messaging(&self) -> &dyn messaging::HostMessagingService;
    fn keystore(&self) -> &dyn keystore::HostKeystoreService;
    fn tls_control(&self) -> &dyn tls_protocols::HostTlsControl;
    fn protocols(&self) -> &tls_protocols::ProtocolRegistry;
    fn network(&self) -> &dyn net_storage::NetworkCapability;
    fn storage(&self) -> &dyn net_storage::StorageCapability;
    fn permissions(&self) -> &dyn net_storage::PermissionCapability;
    fn gpu_surface(&self) -> &dyn net_storage::GpuSurfaceCapability;
    fn webrtc(&self) -> &dyn net_storage::WebRtcCapability;
    fn webnn(&self) -> &dyn net_storage::WebNnCapability;
    fn wasm(&self) -> &dyn net_storage::WasmCapability;
    fn qualia_bridge(&self) -> &dyn qualia_bridge::QualiaBridgeCapability;
}
