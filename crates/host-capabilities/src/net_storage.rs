//! Network, partitioned storage, permissions, GPU surface, WebRTC, WebNN, and WASM host capabilities.

use crate::CapabilityError;
use browser_abi::gpu::{SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{CallerContext, RouteStamp};
use serde::{Deserialize, Serialize};

/// WHATWG Fetch request destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FetchDestination {
    Document,
    Frame,
    IFrame,
    Script,
    Style,
    Image,
    Font,
    Fetch,
    Empty,
}

/// WHATWG Fetch response tainting classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResponseTainting {
    Basic,
    Cors,
    Opaque,
}

/// Host network fetch descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchRequest {
    pub url: String,
    pub method: String,
    pub destination: FetchDestination,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    pub solid_content_negotiation: bool,
}

/// Host network fetch response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchResponse {
    pub status: u16,
    pub tainting: ResponseTainting,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Web security policy verdict (CSP, CORS, Mixed Content, COOP/COEP).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecurityPolicyVerdict {
    Allow,
    Block(String),
    UpgradeToHttps,
}

/// Out-of-process network fetch and policy enforcement capability (`WP-7`).
pub trait NetworkCapability {
    fn fetch(
        &mut self,
        caller: &CallerContext,
        request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError>;

    fn evaluate_security_policy(
        &self,
        caller: &CallerContext,
        request: &FetchRequest,
    ) -> SecurityPolicyVerdict;
}

/// Partitioned browser storage area kind (`WP-8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageAreaKind {
    IndexedDb,
    LocalStorage,
    CacheApi,
    Opfs,
}

/// Origin- and private-browsing-partitioned storage capability.
pub trait StorageCapability {
    fn get_item(
        &self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError>;

    fn set_item(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError>;

    fn remove_item(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError>;

    fn clear_partition(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError>;
}

/// Browser permission category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermissionKind {
    Geolocation,
    Notifications,
    Camera,
    Microphone,
    ClipboardRead,
    ClipboardWrite,
    Midi,
    WebGpu,
    WebNn,
    HostMessaging,
}

/// Permission status outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermissionDecision {
    Granted,
    Denied,
    Prompt,
}

/// Per-origin permission query and prompting capability.
pub trait PermissionCapability {
    fn query_permission(&self, caller: &CallerContext, kind: PermissionKind) -> PermissionDecision;
    fn request_permission(
        &mut self,
        caller: &CallerContext,
        kind: PermissionKind,
    ) -> Result<PermissionDecision, CapabilityError>;
}

/// Cross-process zero-copy GPU surface registration & presentation (`WP-5`).
pub trait GpuSurfaceCapability {
    fn register_surface(
        &mut self,
        stamp: RouteStamp,
        format: SurfacePixelFormat,
    ) -> Result<u64, CapabilityError>;

    fn present_surface(
        &mut self,
        surface_id: u64,
        stamp: RouteStamp,
        handle: ZeroCopyGpuHandle,
    ) -> Result<(), CapabilityError>;

    fn retire_surface(&mut self, surface_id: u64) -> Result<(), CapabilityError>;
}

/// Host WebRTC transport capability (`WP-7`).
pub trait WebRtcCapability {
    fn create_peer_connection(&mut self, caller: &CallerContext) -> Result<u64, CapabilityError>;
    fn close_peer_connection(&mut self, peer_id: u64) -> Result<(), CapabilityError>;
}

/// W3C WebNN `MLDeviceType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlDeviceType {
    Cpu,
    Gpu,
    Npu,
}

/// W3C WebNN `MLPowerPreference`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlPowerPreference {
    Default,
    HighPerformance,
    LowPower,
}

/// Host WebNN execution context capability (`WP-6`).
pub trait WebNnCapability {
    fn create_context(
        &mut self,
        caller: &CallerContext,
        device: MlDeviceType,
        power: MlPowerPreference,
    ) -> Result<u64, CapabilityError>;

    fn supports_device(&self, device: MlDeviceType) -> bool;
}

/// Host WebAssembly module compilation and sandboxed instantiation capability (`WP-8`).
pub trait WasmCapability {
    fn compile_module(
        &mut self,
        caller: &CallerContext,
        wasm_bytes: &[u8],
    ) -> Result<u64, CapabilityError>;

    fn instantiate_sandboxed(
        &mut self,
        caller: &CallerContext,
        module_id: u64,
    ) -> Result<u64, CapabilityError>;
}
