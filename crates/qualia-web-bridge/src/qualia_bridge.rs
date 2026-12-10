// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Governed QualiaDB / Aether / Etalon / VibeScript bridge (`ATP-12B-5`).
//!
//! Implements:
//! - [`host_capabilities::qualia_bridge::QualiaBridgeCapability`]
//! - [`protocol_router::ports::DualWebViewportPort`] (`.10d` `HOLO` `0x0306`, `.q42` `Q42VOL\0\0` v3, `.qap`, `.vibe`, `qualia://`)
//! - [`protocol_router::ports::QapExtensionPort`] (quarantine-gated `.qap` extensions)

use crate::error::BridgeError;
use crate::qap_container::{PROLOG_SENTINEL_MAX_MIB, QapContainerReader, compute_crc32c};
use crate::qecp::{QecpPublicKey, hex_encode, sha256_bytes};
use crate::quarantine::SanctuaryQuarantineManager;
use crate::vibe_host::{PROLOG_SENTINEL_MAX_BYTES, VibeScriptHost};
use browser_abi::ipc::CallerContext;
use browser_abi::script::{ScriptHost, ScriptRealmConfig, ScriptRealmId};
use host_capabilities::CapabilityError;
use host_capabilities::qualia_bridge::{
    AdmissionRequest, AdmissionTicket, AppSessionDescriptor, CommandReceipt, CommandRequest,
    CommandStatus, ExecutionReceiptHeader, NQuin48, QapPackageSpec, QualiaBridgeCapability,
    QualiaHostGrant, ensure_qualia_caller_authorized,
};
use protocol_router::ports::{
    DualWebViewportPort, NativeViewportDescriptor, QapExtensionDescriptor,
    QapExtensionInvokeRequest, QapExtensionInvokeResult, QapExtensionPort, QualiaViewportKind,
    ViewportDispatchRequest, ViewportPayloadKind,
};
use qualia_app_contract::{
    AppId, CommandEffect, DecimalU64, EffectSet as ContractEffectSet, canonical_core_qaps,
};
use std::collections::{BTreeMap, BTreeSet};
use storage_redb::sanctuary::Q42VolumeHeaderV3;
use vibescript_abi::SentinelPolicyGate;

/// `.10d` outer container magic (`10d\0`).
pub const MAGIC_10D: [u8; 4] = *b"10d\0";
/// `.10d` header size (64 bytes).
pub const HEADER_10D_SIZE: usize = 64;
/// `.10d` section descriptor size (24 bytes).
pub const SECTION_DESC_10D_SIZE: usize = 24;
/// `.10d` section type for `FieldSidecar`.
pub const SECTION_TYPE_FIELD_SIDECAR: u8 = 8;
/// `.10d` section type for `ManifoldIdentityV2` (`MID2`).
pub const SECTION_TYPE_MANIFOLD_IDENTITY_V2: u8 = 15;
/// `MID2` magic (`MID2`).
pub const MID2_MAGIC: [u8; 4] = *b"MID2";
/// `MID2` header size (112 bytes).
pub const MID2_HEADER_SIZE: usize = 112;
/// `MID2` field record size (48 bytes).
pub const MID2_FIELD_RECORD_SIZE: usize = 48;
/// `FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE` (`0x0306`).
pub const FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE: u16 = 0x0306;
/// `HOLO` phase-space header magic.
pub const HOLO_MAGIC: [u8; 4] = *b"HOLO";
/// `HOLO` header size (64 bytes).
pub const HOLO_HEADER_SIZE: usize = 64;
/// TDR-safe max raymarching steps in `HOLO` (`<= 32`).
pub const HOLO_MAX_RAYMARCH_STEPS: u8 = 32;

/// Validated metadata extracted from a `.10d` container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Validated10dMetadata {
    pub version: u16,
    pub section_count: u32,
    pub has_holo_0306: bool,
    pub max_raymarch_steps: u8,
}

/// Validates a `.10d` v1/v2 container and verifies `FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE` (`0x0306`)
/// and its `HOLO` phase-space header + Castagnoli CRC-32C integrity.
pub fn validate_10d_holographic_v2(raw: &[u8]) -> Result<Validated10dMetadata, BridgeError> {
    if raw.len() < HEADER_10D_SIZE {
        return Err(BridgeError::InvalidContainer(
            ".10d buffer smaller than 64-byte header".into(),
        ));
    }
    if raw[0..4] != MAGIC_10D {
        return Err(BridgeError::InvalidContainer(
            "invalid .10d magic (expected 10d\\0)".into(),
        ));
    }
    let version = u16::from_le_bytes([raw[4], raw[5]]);
    if version != 1 && version != 2 {
        return Err(BridgeError::InvalidContainer(format!(
            "unsupported .10d version {version}"
        )));
    }
    if raw[18..20] != [0, 0] {
        return Err(BridgeError::InvalidContainer(
            ".10d header pad0 must be zero".into(),
        ));
    }
    let section_table_offset = u32::from_le_bytes(raw[56..60].try_into().unwrap()) as usize;
    let section_count = u32::from_le_bytes(raw[60..64].try_into().unwrap()) as usize;
    if section_table_offset < HEADER_10D_SIZE || section_count == 0 || section_count > 1024 {
        return Err(BridgeError::InvalidContainer(
            ".10d missing or invalid section table pointer".into(),
        ));
    }
    let table_bytes = section_count
        .checked_mul(SECTION_DESC_10D_SIZE)
        .ok_or_else(|| BridgeError::InvalidContainer(".10d section table overflow".into()))?;
    let table_end = section_table_offset
        .checked_add(table_bytes)
        .ok_or_else(|| {
            BridgeError::InvalidContainer(".10d section table bounds overflow".into())
        })?;
    if table_end > raw.len() {
        return Err(BridgeError::InvalidContainer(
            ".10d section table exceeds container length".into(),
        ));
    }

    struct SectionRow<'a> {
        section_type: u8,
        payload: &'a [u8],
    }

    let mut sections = Vec::with_capacity(section_count);
    for idx in 0..section_count {
        let off = section_table_offset + idx * SECTION_DESC_10D_SIZE;
        let row = &raw[off..off + SECTION_DESC_10D_SIZE];
        let section_type = row[0];
        let alignment_tier = row[1];
        let reserved16 = u16::from_le_bytes([row[2], row[3]]);
        if reserved16 != 0 {
            return Err(BridgeError::InvalidContainer(
                ".10d section descriptor reserved16 must be zero".into(),
            ));
        }
        let align = match alignment_tier {
            0 => 1usize,
            1 => 4usize,
            2 => 16usize,
            3 => 64usize,
            other => {
                return Err(BridgeError::InvalidContainer(format!(
                    ".10d invalid alignment tier {other}"
                )));
            }
        };
        let byte_offset = u32::from_le_bytes(row[4..8].try_into().unwrap()) as usize;
        let byte_length = u32::from_le_bytes(row[8..12].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(row[20..24].try_into().unwrap());
        if !byte_offset.is_multiple_of(align) {
            return Err(BridgeError::InvalidContainer(
                ".10d section payload misaligned".into(),
            ));
        }
        let end = byte_offset
            .checked_add(byte_length)
            .ok_or_else(|| BridgeError::InvalidContainer(".10d section range overflow".into()))?;
        if end > raw.len() {
            return Err(BridgeError::InvalidContainer(
                ".10d section payload out of bounds".into(),
            ));
        }
        let payload = &raw[byte_offset..end];
        if compute_crc32c(payload) != expected_crc {
            return Err(BridgeError::InvalidContainer(format!(
                ".10d section {idx} CRC-32C mismatch"
            )));
        }
        sections.push(SectionRow {
            section_type,
            payload,
        });
    }

    let mid2 = sections
        .iter()
        .find(|s| s.section_type == SECTION_TYPE_MANIFOLD_IDENTITY_V2)
        .ok_or_else(|| {
            BridgeError::InvalidContainer(
                ".10d missing ManifoldIdentityV2 (MID2) section for HOLO 0x0306".into(),
            )
        })?;
    if mid2.payload.len() < MID2_HEADER_SIZE || mid2.payload[0..4] != MID2_MAGIC {
        return Err(BridgeError::InvalidContainer(
            ".10d MID2 section header invalid".into(),
        ));
    }
    let mid2_ver = u16::from_le_bytes([mid2.payload[4], mid2.payload[5]]);
    let mid2_hdr_sz = u16::from_le_bytes([mid2.payload[6], mid2.payload[7]]) as usize;
    let mid2_decl_len = u32::from_le_bytes(mid2.payload[8..12].try_into().unwrap()) as usize;
    let field_count = u16::from_le_bytes([mid2.payload[12], mid2.payload[13]]) as usize;
    if mid2_ver != 2
        || mid2_hdr_sz != MID2_HEADER_SIZE
        || mid2_decl_len != mid2.payload.len()
        || MID2_HEADER_SIZE + field_count * MID2_FIELD_RECORD_SIZE != mid2.payload.len()
    {
        return Err(BridgeError::InvalidContainer(
            ".10d MID2 header/length/field_count mismatch".into(),
        ));
    }

    let mut holo_ref: Option<(u32, u64, u64)> = None;
    for f_idx in 0..field_count {
        let f_off = MID2_HEADER_SIZE + f_idx * MID2_FIELD_RECORD_SIZE;
        let rec = &mid2.payload[f_off..f_off + MID2_FIELD_RECORD_SIZE];
        let kind = u16::from_le_bytes([rec[8], rec[9]]);
        if kind == FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE {
            let payload_section_id = u32::from_le_bytes(rec[20..24].try_into().unwrap());
            let payload_offset = u64::from_le_bytes(rec[24..32].try_into().unwrap());
            let payload_length = u64::from_le_bytes(rec[32..40].try_into().unwrap());
            holo_ref = Some((payload_section_id, payload_offset, payload_length));
            break;
        }
    }

    let (sec_id, p_off, p_len) = holo_ref.ok_or_else(|| {
        BridgeError::InvalidContainer(
            ".10d MID2 lacks FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE (0x0306)".into(),
        )
    })?;
    let target_section = sections
        .iter()
        .find(|s| u32::from(s.section_type) == sec_id)
        .ok_or_else(|| {
            BridgeError::InvalidContainer(format!(
                ".10d HOLO 0x0306 references missing section {sec_id}"
            ))
        })?;
    let p_start = usize::try_from(p_off)
        .map_err(|_| BridgeError::InvalidContainer(".10d HOLO offset overflow".into()))?;
    let p_size = usize::try_from(p_len)
        .map_err(|_| BridgeError::InvalidContainer(".10d HOLO length overflow".into()))?;
    let p_end = p_start
        .checked_add(p_size)
        .ok_or_else(|| BridgeError::InvalidContainer(".10d HOLO range overflow".into()))?;
    if p_end > target_section.payload.len() || p_size < HOLO_HEADER_SIZE {
        return Err(BridgeError::InvalidContainer(
            ".10d HOLO payload out of bounds or smaller than 64B".into(),
        ));
    }
    let holo_hdr = &target_section.payload[p_start..p_end];
    if holo_hdr[0..4] != HOLO_MAGIC {
        return Err(BridgeError::InvalidContainer(
            ".10d HOLO header missing magic 'HOLO'".into(),
        ));
    }
    let holo_ver = u16::from_le_bytes([holo_hdr[4], holo_hdr[5]]);
    let max_raymarch_steps = holo_hdr[13];
    let expected_hdr_crc = u32::from_le_bytes(holo_hdr[60..64].try_into().unwrap());
    if holo_ver != 1 || max_raymarch_steps == 0 || max_raymarch_steps > HOLO_MAX_RAYMARCH_STEPS {
        return Err(BridgeError::InvalidContainer(
            ".10d HOLO invalid version or raymarch step bound (> 32)".into(),
        ));
    }
    if compute_crc32c(&holo_hdr[..60]) != expected_hdr_crc {
        return Err(BridgeError::InvalidContainer(
            ".10d HOLO header CRC-32C mismatch".into(),
        ));
    }

    Ok(Validated10dMetadata {
        version,
        section_count: section_count as u32,
        has_holo_0306: true,
        max_raymarch_steps,
    })
}

/// Builds a wire-exact minimal `.10d` v2 container carrying `MID2` (`0x0306`) and a `HOLO` header.
pub fn build_minimal_holo_10d_v2() -> Vec<u8> {
    // 1. HOLO 64B header inside FieldSidecar (section_type = 8)
    let mut holo = [0u8; HOLO_HEADER_SIZE];
    holo[0..4].copy_from_slice(&HOLO_MAGIC);
    holo[4..6].copy_from_slice(&1u16.to_le_bytes());
    holo[12] = 1; // max_harmonic_order = 1
    holo[13] = 24; // max_raymarch_steps <= 32
    // proxy_aabb_min = [-1, -1, -1], max = [1, 1, 1]
    for i in 0..3 {
        holo[16 + i * 4..20 + i * 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        holo[28 + i * 4..32 + i * 4].copy_from_slice(&(1.0f32).to_le_bytes());
    }
    let holo_hdr_crc = compute_crc32c(&holo[..60]);
    holo[60..64].copy_from_slice(&holo_hdr_crc.to_le_bytes());

    // 2. MID2 (112B header + 1 * 48B TypedFieldRecord = 160B)
    let mid2_len = MID2_HEADER_SIZE + MID2_FIELD_RECORD_SIZE;
    let mut mid2 = vec![0u8; mid2_len];
    mid2[0..4].copy_from_slice(&MID2_MAGIC);
    mid2[4..6].copy_from_slice(&2u16.to_le_bytes());
    mid2[6..8].copy_from_slice(&(MID2_HEADER_SIZE as u16).to_le_bytes());
    mid2[8..12].copy_from_slice(&(mid2_len as u32).to_le_bytes());
    mid2[12..14].copy_from_slice(&1u16.to_le_bytes());
    mid2[14] = 10; // 10 axes
    mid2[16..32].copy_from_slice(&[0x42; 16]); // entity_id
    mid2[32..40].copy_from_slice(&1u64.to_le_bytes()); // profile_id
    mid2[40..48].copy_from_slice(&1u64.to_le_bytes()); // domain_id
    mid2[48..56].copy_from_slice(&1u64.to_le_bytes()); // coordinate_convention_id

    // Field record 0 at offset 112: kind = 0x0306 -> section 8, offset 0, length 64
    let rec = &mut mid2[MID2_HEADER_SIZE..MID2_HEADER_SIZE + MID2_FIELD_RECORD_SIZE];
    rec[0..8].copy_from_slice(&1u64.to_le_bytes());
    rec[8..10].copy_from_slice(&FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE.to_le_bytes());
    rec[20..24].copy_from_slice(&u32::from(SECTION_TYPE_FIELD_SIDECAR).to_le_bytes());
    rec[24..32].copy_from_slice(&0u64.to_le_bytes());
    rec[32..40].copy_from_slice(&(HOLO_HEADER_SIZE as u64).to_le_bytes());

    // Layout: [64B header] [48B section table (2 entries)] [padding to 64B = 128] [holo 64B @ 128] [mid2 160B @ 192]
    let table_offset = HEADER_10D_SIZE; // 64
    let field_sec_offset = 128usize; // 64-byte aligned
    let mid2_sec_offset = 192usize; // 64-byte aligned
    let total_len = mid2_sec_offset + mid2.len();
    let mut out = vec![0u8; total_len];

    out[0..4].copy_from_slice(&MAGIC_10D);
    out[4..6].copy_from_slice(&2u16.to_le_bytes());
    out[6..8].copy_from_slice(&1u16.to_le_bytes());
    out[56..60].copy_from_slice(&(table_offset as u32).to_le_bytes());
    out[60..64].copy_from_slice(&2u32.to_le_bytes());

    // Section 0: FieldSidecar (type=8, tier=3 (64B))
    let r0 = &mut out[table_offset..table_offset + SECTION_DESC_10D_SIZE];
    r0[0] = SECTION_TYPE_FIELD_SIDECAR;
    r0[1] = 3;
    r0[4..8].copy_from_slice(&(field_sec_offset as u32).to_le_bytes());
    r0[8..12].copy_from_slice(&(holo.len() as u32).to_le_bytes());
    r0[20..24].copy_from_slice(&compute_crc32c(&holo).to_le_bytes());

    // Section 1: ManifoldIdentityV2 (type=15, tier=3 (64B))
    let r1 =
        &mut out[table_offset + SECTION_DESC_10D_SIZE..table_offset + 2 * SECTION_DESC_10D_SIZE];
    r1[0] = SECTION_TYPE_MANIFOLD_IDENTITY_V2;
    r1[1] = 3;
    r1[4..8].copy_from_slice(&(mid2_sec_offset as u32).to_le_bytes());
    r1[8..12].copy_from_slice(&(mid2.len() as u32).to_le_bytes());
    r1[20..24].copy_from_slice(&compute_crc32c(&mid2).to_le_bytes());

    out[field_sec_offset..field_sec_offset + holo.len()].copy_from_slice(&holo);
    out[mid2_sec_offset..mid2_sec_offset + mid2.len()].copy_from_slice(&mid2);
    out
}

/// Checks whether an origin string is an Old-Web (`http:` / `https:` / `data:` / `blob:` / `about:`) origin.
fn is_old_web_or_untrusted_origin(origin: &str) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "null"
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("data:")
        || lower.starts_with("blob:")
        || lower.starts_with("about:")
}

fn ensure_qualia_caller(
    caller: &CallerContext,
    grant: Option<&QualiaHostGrant>,
) -> Result<(), CapabilityError> {
    if is_old_web_or_untrusted_origin(&caller.origin) {
        return Err(CapabilityError::InvalidContext);
    }
    ensure_qualia_caller_authorized(caller, grant)
}

/// Native QualiaDB / Aether / Etalon / VibeScript host bridge implementing
/// `QualiaBridgeCapability`, `DualWebViewportPort`, and `QapExtensionPort`.
pub struct NativeQualiaBridge {
    grants: BTreeMap<String, QualiaHostGrant>,
    quarantine: SanctuaryQuarantineManager,
    vibe_host: VibeScriptHost,
    realms_by_origin: BTreeMap<String, ScriptRealmId>,
    resources: BTreeMap<String, (String, Vec<u8>)>,
    qaps: BTreeMap<String, QapPackageSpec>,
    revision: u64,
    clock_unix: u64,
}

impl Default for NativeQualiaBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeQualiaBridge {
    pub fn new() -> Self {
        let mut qaps = BTreeMap::new();
        for spec in canonical_core_qaps() {
            qaps.insert(spec.qap_id.clone(), spec);
        }
        Self {
            grants: BTreeMap::new(),
            quarantine: SanctuaryQuarantineManager::new(),
            vibe_host: VibeScriptHost::new(),
            realms_by_origin: BTreeMap::new(),
            resources: BTreeMap::new(),
            qaps,
            revision: 1,
            clock_unix: 1_760_000_000,
        }
    }

    pub fn register_grant(&mut self, grant: QualiaHostGrant) {
        self.grants.insert(grant.allowed_origin.clone(), grant);
    }

    pub fn register_qualia_resource(
        &mut self,
        uri: impl Into<String>,
        content_type: impl Into<String>,
        body: Vec<u8>,
    ) {
        self.resources
            .insert(uri.into(), (content_type.into(), body));
    }

    pub fn quarantine(&self) -> &SanctuaryQuarantineManager {
        &self.quarantine
    }

    pub fn quarantine_mut(&mut self) -> &mut SanctuaryQuarantineManager {
        &mut self.quarantine
    }

    pub fn vibe_host(&self) -> &VibeScriptHost {
        &self.vibe_host
    }

    pub fn vibe_host_mut(&mut self) -> &mut VibeScriptHost {
        &mut self.vibe_host
    }

    fn ensure_realm_for_caller(
        &mut self,
        caller: &CallerContext,
    ) -> Result<ScriptRealmId, CapabilityError> {
        if let Some(&id) = self.realms_by_origin.get(&caller.origin) {
            return Ok(id);
        }
        let id = self
            .vibe_host
            .create_realm(ScriptRealmConfig {
                origin: caller.origin.clone(),
                private_browsing: caller.private_browsing,
                navigation_epoch: caller.navigation_epoch,
                max_heap_bytes: PROLOG_SENTINEL_MAX_BYTES,
                max_ticks: 50_000,
            })
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;
        self.realms_by_origin.insert(caller.origin.clone(), id);
        Ok(id)
    }

    fn bump_clock(&mut self) -> u64 {
        self.clock_unix = self.clock_unix.saturating_add(1);
        self.clock_unix
    }
}

impl QualiaBridgeCapability for NativeQualiaBridge {
    fn describe_session(
        &self,
        caller: &CallerContext,
    ) -> Result<AppSessionDescriptor, CapabilityError> {
        ensure_qualia_caller(caller, self.grants.get(&caller.origin))?;
        Ok(AppSessionDescriptor {
            app_version: "0.0.41".to_string(),
            package_digest: hex_encode(&sha256_bytes(caller.origin.as_bytes())),
            engine_version: "qualia-web-bridge/0.1.0".to_string(),
            schema_version: 2,
            session_id: format!("session:{}", caller.webview),
            document_id: caller.pipeline.clone(),
            open_mode: if caller.private_browsing {
                "private".to_string()
            } else {
                "governed".to_string()
            },
            revision: DecimalU64(self.revision),
            is_dirty: false,
            is_durable: !caller.private_browsing,
            execution_source: caller.origin.clone(),
            capabilities: vec!["capability.invoke".to_string()],
            payload_refs: self.resources.keys().cloned().collect(),
        })
    }

    fn execute_command(
        &mut self,
        caller: &CallerContext,
        request: &CommandRequest,
    ) -> Result<CommandReceipt, CapabilityError> {
        ensure_qualia_caller(caller, self.grants.get(&caller.origin))?;
        let before = self.revision;
        if request.expected_revision.0 != before {
            return Err(CapabilityError::Operation(format!(
                "revision conflict: expected {}, current {before}",
                request.expected_revision.0
            )));
        }
        self.revision = self.revision.saturating_add(1);
        let mut effects = ContractEffectSet::default();
        effects.insert(CommandEffect::DocumentMutation);
        let app_id = AppId::new(request.command_id.app_id())
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;
        Ok(CommandReceipt {
            request_id: request.request_id.clone(),
            actor_id: request.actor_id.clone(),
            app_id,
            command_id: request.command_id.clone(),
            target_id: request.target.document_id.clone(),
            before_revision: DecimalU64(before),
            after_revision: DecimalU64(self.revision),
            status: CommandStatus::Success,
            effects,
            result: serde_json::json!({
                "origin": caller.origin,
                "command": request.command_id.as_str(),
                "status": "committed",
            }),
            job_handle: None,
            warnings: Vec::new(),
            provenance_ref: Some(format!("qualia:cmd:{}", request.request_id)),
            authority_decision_ref: Some(format!("grant:{}", caller.origin)),
            cost_cents: None,
        })
    }

    fn admit_vibe_call(
        &mut self,
        caller: &CallerContext,
        request: &AdmissionRequest,
    ) -> Result<AdmissionTicket, CapabilityError> {
        ensure_qualia_caller(caller, self.grants.get(&caller.origin))?;
        self.vibe_host
            .sentinel_mut()
            .admit_call(request)
            .map_err(|t| CapabilityError::Operation(format!("Sentinel admission failed: {t:?}")))
    }

    fn commit_vibe_receipt(
        &mut self,
        caller: &CallerContext,
        receipt: &ExecutionReceiptHeader,
    ) -> Result<[NQuin48; 2], CapabilityError> {
        ensure_qualia_caller(caller, self.grants.get(&caller.origin))?;
        self.vibe_host
            .sentinel_mut()
            .commit_receipt(receipt)
            .map_err(|t| CapabilityError::Operation(format!("Sentinel receipt failed: {t:?}")))
    }

    fn resolve_qap_package(
        &self,
        caller: &CallerContext,
        qap_id: &str,
    ) -> Result<QapPackageSpec, CapabilityError> {
        ensure_qualia_caller(caller, self.grants.get(&caller.origin))?;
        if let Ok(rec) = self.quarantine.ensure_executable(qap_id) {
            return Ok(QapPackageSpec::new(
                &rec.manifest.qap_id,
                &rec.manifest.title,
                &rec.manifest.version,
                "2.0",
                qualia_app_contract::QapDistributionMode::SeparateRepoDownloadable,
                &format!("https://webizen.org/qap/{qap_id}"),
                &format!("did:git:webizen:{qap_id}"),
                "stable",
                rec.activated_by_did
                    .as_deref()
                    .unwrap_or(&rec.manifest.author_did),
                Vec::new(),
                Vec::new(),
                &rec.manifest.entrypoint_vibe,
            ));
        }
        self.qaps
            .get(qap_id)
            .cloned()
            .ok_or_else(|| CapabilityError::Operation(format!("unknown QAP '{qap_id}'")))
    }
}

impl DualWebViewportPort for NativeQualiaBridge {
    fn dispatch_viewport(
        &mut self,
        request: ViewportDispatchRequest,
    ) -> Result<NativeViewportDescriptor, CapabilityError> {
        // Fail closed on missing grant, origin mismatch, private browsing denial, or Old-Web callers.
        ensure_qualia_caller(&request.caller, request.grant.as_ref())?;

        let payload = match request.kind {
            QualiaViewportKind::Etalon10dScene => {
                let bytes = request
                    .payload_bytes
                    .or_else(|| self.resources.get(&request.url).map(|(_, b)| b.clone()))
                    .ok_or_else(|| {
                        CapabilityError::Operation(format!(
                            "missing .10d container bytes for '{}'",
                            request.url
                        ))
                    })?;
                let meta = validate_10d_holographic_v2(&bytes).map_err(CapabilityError::from)?;
                ViewportPayloadKind::Etalon10dScene {
                    has_holo_0306: meta.has_holo_0306,
                    container_bytes: bytes.len(),
                    scene_uri: request.url.clone(),
                }
            }
            QualiaViewportKind::Q42Knowledge => {
                let bytes = request
                    .payload_bytes
                    .or_else(|| self.resources.get(&request.url).map(|(_, b)| b.clone()))
                    .ok_or_else(|| {
                        CapabilityError::Operation(format!(
                            "missing .q42 volume bytes for '{}'",
                            request.url
                        ))
                    })?;
                let hdr = Q42VolumeHeaderV3::decode_and_verify(&bytes)
                    .map_err(CapabilityError::Operation)?;
                ViewportPayloadKind::Q42Knowledge {
                    volume_generation: hdr.generation,
                    block_count: hdr.blocks.len(),
                    quin_count: hdr.index_quins.len(),
                    verified_parity: true,
                }
            }
            QualiaViewportKind::AetherQap => {
                if let Some(bytes) = request.payload_bytes {
                    let reader =
                        QapContainerReader::parse(&bytes).map_err(CapabilityError::from)?;
                    let manifest = reader
                        .parse_and_validate_manifest()
                        .map_err(CapabilityError::from)?;
                    let digest_hex = hex_encode(&sha256_bytes(&bytes));
                    ViewportPayloadKind::AetherQap {
                        qap_id: manifest.qap_id,
                        entrypoint: Some(manifest.entrypoint_vibe),
                        manifest_digest_hex: digest_hex,
                        layers: manifest
                            .multi_scale_layers
                            .iter()
                            .map(|l| l.token().to_string())
                            .collect(),
                    }
                } else {
                    let qap_id = request
                        .url
                        .rsplit('/')
                        .next()
                        .unwrap_or("")
                        .trim_end_matches(".qap");
                    let active = self
                        .quarantine
                        .ensure_executable(qap_id)
                        .map_err(CapabilityError::from)?;
                    ViewportPayloadKind::AetherQap {
                        qap_id: active.qap_id.clone(),
                        entrypoint: Some(active.manifest.entrypoint_vibe.clone()),
                        manifest_digest_hex: active.sha256_hex.clone(),
                        layers: active
                            .manifest
                            .multi_scale_layers
                            .iter()
                            .map(|l| l.token().to_string())
                            .collect(),
                    }
                }
            }
            QualiaViewportKind::VibeScriptModule => {
                let bytes = request
                    .payload_bytes
                    .or_else(|| self.resources.get(&request.url).map(|(_, b)| b.clone()))
                    .ok_or_else(|| {
                        CapabilityError::Operation(format!(
                            "missing .vibe source bytes for '{}'",
                            request.url
                        ))
                    })?;
                let src = std::str::from_utf8(&bytes).map_err(|e| {
                    CapabilityError::Operation(format!("invalid UTF-8 in .vibe module: {e}"))
                })?;
                let realm = self.ensure_realm_for_caller(&request.caller)?;
                let report = self
                    .vibe_host
                    .eval_vibe_report(realm, &request.url, src)
                    .map_err(CapabilityError::from)?;
                ViewportPayloadKind::VibeScriptModule {
                    source_name: request.url.clone(),
                    required_capabilities: report.declared_capabilities,
                    evaluation_json: report.value_json,
                    receipt_quins: report
                        .receipt_quins
                        .map(|(a, b)| [NQuin48::from(a), NQuin48::from(b)]),
                }
            }
            QualiaViewportKind::QualiaSchemeResource => {
                if let Some((ct, body)) = self.resources.get(&request.url) {
                    ViewportPayloadKind::QualiaResource {
                        uri: request.url.clone(),
                        content_type: ct.clone(),
                        body: body.clone(),
                    }
                } else if let Some(body) = request.payload_bytes {
                    ViewportPayloadKind::QualiaResource {
                        uri: request.url.clone(),
                        content_type: request
                            .media_type
                            .unwrap_or_else(|| "application/octet-stream".to_string()),
                        body,
                    }
                } else {
                    return Err(CapabilityError::Operation(format!(
                        "resource '{}' not found in Qualia registry",
                        request.url
                    )));
                }
            }
        };

        Ok(NativeViewportDescriptor {
            target_url: request.url,
            kind: request.kind,
            payload,
            headers: vec![
                (
                    "X-Qualia-Execution-Engine".to_string(),
                    "VibeScript".to_string(),
                ),
                (
                    "X-Qualia-Sentinel-Limit-MiB".to_string(),
                    PROLOG_SENTINEL_MAX_MIB.to_string(),
                ),
            ],
        })
    }
}

impl QapExtensionPort for NativeQualiaBridge {
    fn stage_qap_extension(
        &mut self,
        qap_id: &str,
        qap_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError> {
        let ts = self.bump_clock();
        let rec = self
            .quarantine
            .collect_qap(qap_id, qap_bytes.to_vec(), ts)
            .map_err(CapabilityError::from)?;
        Ok(QapExtensionDescriptor {
            qap_id: rec.qap_id.clone(),
            version: rec.manifest.version.clone(),
            host_permissions: rec.manifest.host_permissions.clone(),
            api_permissions: rec.manifest.api_permissions.clone(),
            active: false,
            qecp_verified: false,
        })
    }

    fn activate_qap_extension(
        &mut self,
        qap_id: &str,
        principal_did: &str,
        trusted_pk_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError> {
        let trusted_pk =
            QecpPublicKey::from_wire_bytes(trusted_pk_bytes).map_err(CapabilityError::from)?;
        let ts = self.bump_clock();
        let outcome = self
            .quarantine
            .activate_by_natural_person(qap_id, principal_did, &trusted_pk, ts)
            .map_err(CapabilityError::from)?;
        Ok(QapExtensionDescriptor {
            qap_id: outcome.qap_id,
            version: outcome.manifest.version,
            host_permissions: outcome.manifest.host_permissions,
            api_permissions: outcome.manifest.api_permissions,
            active: true,
            qecp_verified: true,
        })
    }

    fn inspect_extension(&self, qap_id: &str) -> Result<QapExtensionDescriptor, CapabilityError> {
        let rec = self
            .quarantine
            .inspect(qap_id)
            .map_err(CapabilityError::from)?;
        Ok(QapExtensionDescriptor {
            qap_id: rec.qap_id.clone(),
            version: rec.manifest.version.clone(),
            host_permissions: rec.manifest.host_permissions.clone(),
            api_permissions: rec.manifest.api_permissions.clone(),
            active: rec.state == crate::quarantine::QapStagingState::ActivatedInSentinel,
            qecp_verified: rec.qecp_verified,
        })
    }

    fn route_extension_message(
        &mut self,
        request: QapExtensionInvokeRequest,
    ) -> Result<QapExtensionInvokeResult, CapabilityError> {
        ensure_qualia_caller(&request.caller, request.grant.as_ref())?;
        let active = self
            .quarantine
            .ensure_executable(&request.qap_id)
            .map_err(CapabilityError::from)?
            .clone();

        let reader = QapContainerReader::parse(&active.raw_bytes).map_err(CapabilityError::from)?;
        let entry_path = &active.manifest.entrypoint_vibe;
        let vibe_bytes = reader.entry_slice(entry_path).ok_or_else(|| {
            CapabilityError::Operation(format!(
                "activated QAP '{}' missing entrypoint '{entry_path}'",
                request.qap_id
            ))
        })?;
        let vibe_src = std::str::from_utf8(vibe_bytes).map_err(|e| {
            CapabilityError::Operation(format!("invalid UTF-8 in QAP entrypoint: {e}"))
        })?;

        let realm = self.ensure_realm_for_caller(&request.caller)?;
        let allowed_caps: BTreeSet<String> = active
            .manifest
            .required_capabilities
            .iter()
            .cloned()
            .collect();
        self.vibe_host
            .set_realm_allowed_capabilities(realm, allowed_caps)
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;

        let report = self
            .vibe_host
            .eval_vibe_report(realm, entry_path, vibe_src)
            .map_err(CapabilityError::from)?;

        let receipt_quins = report
            .receipt_quins
            .map(|(a, b)| [NQuin48::from(a), NQuin48::from(b)])
            .or_else(|| active.activation_receipt.map(|r| [r, r]));

        let response_json = serde_json::json!({
            "qap_id": request.qap_id,
            "channel": request.channel,
            "result": report.value_json,
            "payload_echo": request.payload_json,
        })
        .to_string();

        Ok(QapExtensionInvokeResult {
            qap_id: request.qap_id,
            response_json,
            receipt_quins,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qap_container::{
        QAP_FLAG_CBOR_LD_MANIFEST, QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
        QAP_FLAG_LIVE_VIBE_OVERLAY_READY, QapContainerWriter, QapEntrySectionKind,
        QapManifestDescriptor,
    };
    use crate::qecp::QecpKeypair;
    use qualia_app_contract::DelegationMode;
    use storage_redb::sanctuary::Q42VolumeHeaderV3;

    fn qualia_caller(origin: &str, private: bool) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: [2; 16],
            origin: origin.to_string(),
            private_browsing: private,
        }
    }

    #[test]
    fn qualia_bridge_rejects_old_web_and_unauthorized_private_callers_fail_closed() {
        let mut bridge = NativeQualiaBridge::new();
        let old_web = qualia_caller("https://untrusted.example", false);
        let grant = QualiaHostGrant {
            allowed_origin: "https://untrusted.example".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        };
        // Even with a fabricated grant claiming https://, Old-Web origin fails closed!
        assert_eq!(
            bridge
                .dispatch_viewport(ViewportDispatchRequest {
                    url: "qualia://poet/scene.10d".to_string(),
                    kind: QualiaViewportKind::Etalon10dScene,
                    media_type: None,
                    caller: old_web.clone(),
                    grant: Some(grant),
                    payload_bytes: Some(build_minimal_holo_10d_v2()),
                })
                .unwrap_err(),
            CapabilityError::InvalidContext
        );
        assert_eq!(
            bridge.describe_session(&old_web).unwrap_err(),
            CapabilityError::InvalidContext
        );

        // Unauthorized private browsing fails closed
        let priv_caller = qualia_caller("qualia://poet", true);
        let non_priv_grant = QualiaHostGrant {
            allowed_origin: "qualia://poet".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        };
        assert_eq!(
            bridge
                .dispatch_viewport(ViewportDispatchRequest {
                    url: "qualia://poet/scene.10d".to_string(),
                    kind: QualiaViewportKind::Etalon10dScene,
                    media_type: None,
                    caller: priv_caller,
                    grant: Some(non_priv_grant),
                    payload_bytes: Some(build_minimal_holo_10d_v2()),
                })
                .unwrap_err(),
            CapabilityError::Denied
        );
    }

    #[test]
    fn dispatches_10d_holo_q42_vibe_and_quarantined_qap_extensions() {
        let mut bridge = NativeQualiaBridge::new();
        let caller = qualia_caller("qualia://poet", false);
        let grant = QualiaHostGrant {
            allowed_origin: "qualia://poet".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        };

        // 1. .10d HOLO 0x0306 validation passes, and corrupt .10d without 0x0306 fails
        let valid_10d = build_minimal_holo_10d_v2();
        let desc_10d = bridge
            .dispatch_viewport(ViewportDispatchRequest {
                url: "qualia://poet/tree.10d".to_string(),
                kind: QualiaViewportKind::Etalon10dScene,
                media_type: Some("application/vnd.qualia.10d".to_string()),
                caller: caller.clone(),
                grant: Some(grant.clone()),
                payload_bytes: Some(valid_10d),
            })
            .unwrap();
        assert!(matches!(
            desc_10d.payload,
            ViewportPayloadKind::Etalon10dScene {
                has_holo_0306: true,
                ..
            }
        ));
        assert!(
            bridge
                .dispatch_viewport(ViewportDispatchRequest {
                    url: "qualia://poet/bad.10d".to_string(),
                    kind: QualiaViewportKind::Etalon10dScene,
                    media_type: None,
                    caller: caller.clone(),
                    grant: Some(grant.clone()),
                    payload_bytes: Some(b"not-a-10d".to_vec()),
                })
                .is_err()
        );

        // 2. .q42 Q42VOL\0\0 v3 + NQuin48 parity
        let mut vol = Q42VolumeHeaderV3::new(7);
        vol.add_block("qualia://poet/facts", b"fact-payload", 100);
        let q42_bytes = vol.encode_cbor().unwrap();
        let desc_q42 = bridge
            .dispatch_viewport(ViewportDispatchRequest {
                url: "qualia://poet/knowledge.q42".to_string(),
                kind: QualiaViewportKind::Q42Knowledge,
                media_type: None,
                caller: caller.clone(),
                grant: Some(grant.clone()),
                payload_bytes: Some(q42_bytes),
            })
            .unwrap();
        assert!(matches!(
            desc_q42.payload,
            ViewportPayloadKind::Q42Knowledge {
                volume_generation: 7,
                block_count: 1,
                quin_count: 1,
                verified_parity: true,
            }
        ));

        // 3. QapExtensionPort quarantine -> activate -> route message
        let kp = QecpKeypair::from_seed_pair([0x21; 32], [0x43; 32]).unwrap();
        let mut manifest = QapManifestDescriptor::new_compliant(
            "ext-clinical",
            "Clinical Extension",
            "1.0.0",
            "vibe/main.vibe",
        );
        manifest.required_capabilities = vec!["ClinicalRisk.framingham".to_string()];
        let mut writer = QapContainerWriter::new(
            QAP_FLAG_CBOR_LD_MANIFEST
                | QAP_FLAG_LIVE_VIBE_OVERLAY_READY
                | QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
        );
        writer.add_entry(
            "manifest/qap.q42.yaml",
            QapEntrySectionKind::YamlLdQ42Manifest,
            manifest.to_yaml_text().into_bytes(),
        );
        writer.add_entry(
            "vibe/main.vibe",
            QapEntrySectionKind::VibeScriptModule,
            br#"
                requires [ capability("ClinicalRisk.framingham") ];
                effect fn main() {
                    capability.invoke("ClinicalRisk.framingham", { "age": 48 })
                }
            "#
            .to_vec(),
        );
        let qap_bytes = writer.sign_and_seal(&kp, "did:q42:person:alice").unwrap();

        let staged = bridge
            .stage_qap_extension("ext-clinical", &qap_bytes)
            .unwrap();
        assert!(!staged.active);
        assert_eq!(
            bridge
                .route_extension_message(QapExtensionInvokeRequest {
                    qap_id: "ext-clinical".to_string(),
                    caller: caller.clone(),
                    grant: Some(grant.clone()),
                    channel: "eval".to_string(),
                    payload_json: "{}".to_string(),
                })
                .unwrap_err(),
            CapabilityError::Denied
        );

        let activated = bridge
            .activate_qap_extension(
                "ext-clinical",
                "did:q42:person:alice",
                &kp.public_key().to_wire_bytes(),
            )
            .unwrap();
        assert!(activated.active);
        assert!(activated.qecp_verified);

        let invoke_res = bridge
            .route_extension_message(QapExtensionInvokeRequest {
                qap_id: "ext-clinical".to_string(),
                caller,
                grant: Some(grant),
                channel: "eval".to_string(),
                payload_json: "{}".to_string(),
            })
            .unwrap();
        let [q0, q1] = invoke_res.receipt_quins.expect("NQuin48 receipts");
        assert!(q0.verify_parity());
        assert!(q1.verify_parity());

        // 4. Reject .10d with raymarch > 32 or corrupted HOLO header CRC
        let mut bad_steps_10d = build_minimal_holo_10d_v2();
        bad_steps_10d[128 + 13] = 64; // > HOLO_MAX_RAYMARCH_STEPS
        assert!(validate_10d_holographic_v2(&bad_steps_10d).is_err());

        // 5. QualiaBridgeCapability command execution + admission + QAP resolution
        let poet_caller = qualia_caller("qualia://poet", false);
        bridge.register_grant(QualiaHostGrant {
            allowed_origin: "qualia://poet".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        });
        let spec = bridge.resolve_qap_package(&poet_caller, "poet").unwrap();
        assert_eq!(spec.qap_id, "poet");
        let cmd_receipt = bridge
            .execute_command(
                &poet_caller,
                &CommandRequest {
                    request_id: "req-1".to_string(),
                    command_id: qualia_app_contract::CommandId::parse("poet::save_canvas").unwrap(),
                    command_version: "1.0".to_string(),
                    target: qualia_app_contract::CommandTarget {
                        session_id: "s-1".to_string(),
                        document_id: "doc-1".to_string(),
                        document_revision: DecimalU64(1),
                        object_ids: Vec::new(),
                        selection: qualia_app_contract::SelectionKind::None,
                        subtarget: None,
                    },
                    params: serde_json::json!({}),
                    expected_revision: DecimalU64(1),
                    actor_id: "did:q42:person:alice".to_string(),
                    delegation_id: None,
                    approval_id: None,
                    idempotency_key: "idem-1".to_string(),
                },
            )
            .unwrap();
        assert_eq!(cmd_receipt.status, CommandStatus::Success);
        assert_eq!(cmd_receipt.after_revision, DecimalU64(2));
    }
}
