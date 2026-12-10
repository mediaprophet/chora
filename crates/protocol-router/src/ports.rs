// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Intra-WP-12 clean-room trait ports decoupling `protocol-router` (`Worker 12A`)
//! from `qualia-web-bridge` (`Worker 12B`) with zero circular Cargo dependencies.

use browser_abi::ipc::CallerContext;
use host_capabilities::CapabilityError;
use host_capabilities::qualia_bridge::{NQuin48, QualiaHostGrant};
use host_capabilities::tls_protocols::{ProtocolResponse, SocialWebBackend};
use serde::{Deserialize, Serialize};

/// Native QualiaDB / Aether / Etalon / VibeScript viewport dispatch target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QualiaViewportKind {
    /// Aether `.qap` application package (`application/vnd.qualia.qap`).
    AetherQap,
    /// QualiaDB `.q42` knowledge volume (`application/vnd.qualia.q42`).
    Q42Knowledge,
    /// Etalon `.10d` holographic 10D v2 scene (`application/vnd.qualia.10d`).
    Etalon10dScene,
    /// VibeScript `.vibe` module (`text/x-vibescript`).
    VibeScriptModule,
    /// General `qualia://`, `webizen://`, or `sanctuary://` resource.
    QualiaSchemeResource,
}

/// Request sent across [`DualWebViewportPort`] when routing to a native Qualia viewport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportDispatchRequest {
    pub url: String,
    pub kind: QualiaViewportKind,
    pub media_type: Option<String>,
    pub caller: CallerContext,
    pub grant: Option<QualiaHostGrant>,
    pub payload_bytes: Option<Vec<u8>>,
}

/// Verified payload metadata returned by `qualia-web-bridge` for native Aether/Etalon rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewportPayloadKind {
    AetherQap {
        qap_id: String,
        entrypoint: Option<String>,
        manifest_digest_hex: String,
        layers: Vec<String>,
    },
    Q42Knowledge {
        volume_generation: u64,
        block_count: usize,
        quin_count: usize,
        verified_parity: bool,
    },
    Etalon10dScene {
        has_holo_0306: bool,
        container_bytes: usize,
        scene_uri: String,
    },
    VibeScriptModule {
        source_name: String,
        required_capabilities: Vec<String>,
        evaluation_json: Option<String>,
        receipt_quins: Option<[NQuin48; 2]>,
    },
    QualiaResource {
        uri: String,
        content_type: String,
        body: Vec<u8>,
    },
}

/// Native viewport descriptor emitted by [`DualWebViewportPort::dispatch_viewport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeViewportDescriptor {
    pub target_url: String,
    pub kind: QualiaViewportKind,
    pub payload: ViewportPayloadKind,
    pub headers: Vec<(String, String)>,
}

/// Port implemented by `qualia-web-bridge` for dispatching `.10d`, `.q42`, `.qap`, `.vibe`,
/// `qualia://`, `webizen://`, and `sanctuary://` targets into native viewports.
pub trait DualWebViewportPort: Send + Sync {
    fn dispatch_viewport(
        &mut self,
        request: ViewportDispatchRequest,
    ) -> Result<NativeViewportDescriptor, CapabilityError>;
}

/// Staging & QECP verification status of a `.qap`-backed WebExtension or Qualia package.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QapExtensionDescriptor {
    pub qap_id: String,
    pub version: String,
    pub host_permissions: Vec<String>,
    pub api_permissions: Vec<String>,
    /// True only after explicit natural-person activation (`collect != activate`).
    pub active: bool,
    pub qecp_verified: bool,
}

/// Message invocation targeting an activated `.qap`-backed extension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QapExtensionInvokeRequest {
    pub qap_id: String,
    pub caller: CallerContext,
    pub grant: Option<QualiaHostGrant>,
    pub channel: String,
    pub payload_json: String,
}

/// Outcome of routing an extension message through [`QapExtensionPort`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QapExtensionInvokeResult {
    pub qap_id: String,
    pub response_json: String,
    pub receipt_quins: Option<[NQuin48; 2]>,
}

/// Port implemented by `qualia-web-bridge` connecting `protocol-router::webext` to
/// QECP-signed, Sanctuary-quarantined `.qap` extension packages.
pub trait QapExtensionPort: Send + Sync {
    /// Stages raw `.qap` bytes in `sanctuary://qap/staging/collected` (`CollectedUnactivated`).
    fn stage_qap_extension(
        &mut self,
        qap_id: &str,
        qap_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError>;

    /// Verifies QECP (`Ed25519 + ML-DSA-87`) against `trusted_pk_bytes` and activates in Sentinel.
    fn activate_qap_extension(
        &mut self,
        qap_id: &str,
        principal_did: &str,
        trusted_pk_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError>;

    /// Returns current quarantine/activation metadata for `qap_id`.
    fn inspect_extension(&self, qap_id: &str) -> Result<QapExtensionDescriptor, CapabilityError>;

    /// Routes an extension message; MUST fail closed if `qap_id` is unactivated/quarantined.
    fn route_extension_message(
        &mut self,
        request: QapExtensionInvokeRequest,
    ) -> Result<QapExtensionInvokeResult, CapabilityError>;
}

/// WAC access modes evaluated by [`SolidVaultPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolidAccessMode {
    Read,
    Write,
    Append,
    Control,
}

/// Read request against a `HostPlugged` Solid pod vault.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolidReadRequest {
    pub url: String,
    pub accept: String,
    pub actor_webid: Option<String>,
}

/// Web Access Control (WAC) authorization query for a Solid pod resource.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolidAclCheckRequest {
    pub resource_url: String,
    pub actor_webid: Option<String>,
    pub mode: SolidAccessMode,
}

/// Port implemented by `qualia-web-bridge` for `HostPlugged` Solid/LDP vault reads, writes, and WAC.
pub trait SolidVaultPort: SocialWebBackend + Send + Sync {
    /// Returns `true` if `url` targets a host-hosted pod/vault managed locally rather than remote HTTP.
    fn intercepts_uri(&self, url: &str) -> bool;

    /// Reads a resource from the local `HostPlugged` Solid vault (enforcing WAC + traversal safety).
    fn read_resource(
        &self,
        request: &SolidReadRequest,
    ) -> Result<ProtocolResponse, CapabilityError>;

    /// Checks whether `actor_webid` holds `mode` (`acl:Read`, `acl:Write`, etc.) on `resource_url`.
    fn check_wac_access(&self, request: &SolidAclCheckRequest) -> Result<bool, CapabilityError>;
}
