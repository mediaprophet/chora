// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Wire-exact `.qap` (`QAP\0` v1) page-aligned binary reader/writer and
//! `yaml-ld-q42/v2` `QapManifestDescriptor` validator (`ATP-12B-1`).

use crate::error::BridgeError;
use crate::qecp::{
    CBOR_LD_TAG, QecpKeypair, QecpPublicKey, QecpSignatureEnvelope, hex_encode, sha256_bytes,
};
use serde::{Deserialize, Serialize};

/// Magic bytes for a canonical Qualia Application Package container (`.qap`): `QAP\0`.
pub const QAP_MAGIC: [u8; 4] = *b"QAP\0";
/// Current `.qap` container specification version.
pub const QAP_VERSION: u16 = 1;
/// Fixed header size (64 bytes, cache-line aligned).
pub const QAP_HEADER_LEN: usize = 64;
/// Every entry payload inside `.qap` is aligned to a 64-byte boundary for zero-copy `mmap`.
pub const QAP_ENTRY_ALIGN: usize = 64;
/// Sanctuary Staging URI where collected `.qap` packages land prior to explicit activation (`collect != activate`).
pub const QAP_COLLECTED_STAGING_URI: &str = "sanctuary://qap/staging/collected";
/// Maximum Prolog Sentinel hot-path arena budget in MiB.
pub const PROLOG_SENTINEL_MAX_MIB: u32 = 42;
/// Domain-separation label for `.qap` detached QECP signatures (`signatures/qecp.sig`).
pub const QAP_SIGNING_DOMAIN: &str = "QAP-CONTAINER-V1";

/// Flag: package carries a hybrid post-quantum QECP (`Ed25519 + ML-DSA-87`) detached signature.
pub const QAP_FLAG_SIGNED_QECP: u16 = 1 << 0;
/// Flag: package embeds a W3C CBOR-LD (`0xD9 0x05 0x01`) binary manifest derived from `qap.q42.yaml`.
pub const QAP_FLAG_CBOR_LD_MANIFEST: u16 = 1 << 1;
/// Flag: package embeds live `.vibe` scripts supporting hot-reload without Rust recompilation.
pub const QAP_FLAG_LIVE_VIBE_OVERLAY_READY: u16 = 1 << 2;
/// Flag: package declares the 7-Layer Multi-Scale Computational Hierarchy (`L0`–`L6`, `L6QuantumPhysics`).
pub const QAP_FLAG_L0_L6_HIERARCHY_DECLARED: u16 = 1 << 3;

/// The 7-Layer Multi-Scale Computational Hierarchy (`L0`–`L6`) required in every `yaml-ld-q42` v2 manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MultiScaleLayer {
    L0Continuum,
    L1RigidArticulatedPgaXpbd,
    L2SoftBodyFluid,
    L3MolecularChemical,
    L4CellularBiological,
    L5EcologicalGeomorphic,
    /// `L6QuantumPhysics` — encompassing quantum dynamics, quantum physics, and quantum chemistry.
    L6QuantumPhysics,
}

impl MultiScaleLayer {
    pub const ALL: [Self; 7] = [
        Self::L0Continuum,
        Self::L1RigidArticulatedPgaXpbd,
        Self::L2SoftBodyFluid,
        Self::L3MolecularChemical,
        Self::L4CellularBiological,
        Self::L5EcologicalGeomorphic,
        Self::L6QuantumPhysics,
    ];

    pub const fn token(self) -> &'static str {
        match self {
            Self::L0Continuum => "L0Continuum",
            Self::L1RigidArticulatedPgaXpbd => "L1RigidArticulatedPgaXpbd",
            Self::L2SoftBodyFluid => "L2SoftBodyFluid",
            Self::L3MolecularChemical => "L3MolecularChemical",
            Self::L4CellularBiological => "L4CellularBiological",
            Self::L5EcologicalGeomorphic => "L5EcologicalGeomorphic",
            Self::L6QuantumPhysics => "L6QuantumPhysics",
        }
    }

    pub fn from_token(token: &str) -> Option<Self> {
        match token.trim() {
            "L0Continuum" | "L0" => Some(Self::L0Continuum),
            "L1RigidArticulatedPgaXpbd" | "L1" => Some(Self::L1RigidArticulatedPgaXpbd),
            "L2SoftBodyFluid" | "L2" => Some(Self::L2SoftBodyFluid),
            "L3MolecularChemical" | "L3" => Some(Self::L3MolecularChemical),
            "L4CellularBiological" | "L4" => Some(Self::L4CellularBiological),
            "L5EcologicalGeomorphic" | "L5" => Some(Self::L5EcologicalGeomorphic),
            "L6QuantumPhysics" | "L6" => Some(Self::L6QuantumPhysics),
            _ => None,
        }
    }
}

/// Section classification for each entry inside a `.qap` container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QapEntrySectionKind {
    YamlLdQ42Manifest,
    CborLdBinaryManifest,
    VibeScriptModule,
    Q42OntologyVault,
    Holographic10dV2Asset,
    AetherCompiledModule,
    QecpDetachedSignature,
    EvidentiaryProvenanceLog,
    EnvironmentCompatibilityMatrix,
}

const fn section_kind_wire_tag(kind: QapEntrySectionKind) -> u8 {
    match kind {
        QapEntrySectionKind::YamlLdQ42Manifest => 1,
        QapEntrySectionKind::CborLdBinaryManifest => 2,
        QapEntrySectionKind::VibeScriptModule => 3,
        QapEntrySectionKind::Q42OntologyVault => 4,
        QapEntrySectionKind::Holographic10dV2Asset => 5,
        QapEntrySectionKind::AetherCompiledModule => 6,
        QapEntrySectionKind::QecpDetachedSignature => 7,
        QapEntrySectionKind::EvidentiaryProvenanceLog => 8,
        QapEntrySectionKind::EnvironmentCompatibilityMatrix => 9,
    }
}

/// Canonical `yaml-ld-q42` v2 package descriptor (`manifest/qap.q42.yaml`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QapManifestDescriptor {
    pub schema_format: String,
    pub qap_id: String,
    pub title: String,
    pub version: String,
    pub license: String,
    pub author_did: String,
    pub qdp_context_domain: String,
    pub sanctuary_staging_uri: String,
    pub targets: Vec<String>,
    pub multi_scale_layers: Vec<MultiScaleLayer>,
    pub entrypoint_vibe: String,
    pub required_capabilities: Vec<String>,
    pub host_permissions: Vec<String>,
    pub api_permissions: Vec<String>,
    pub prolog_sentinel_arena_limit_mib: u32,
}

impl QapManifestDescriptor {
    /// Creates a baseline compliant `yaml-ld-q42/v2` manifest descriptor.
    pub fn new_compliant(
        qap_id: impl Into<String>,
        title: impl Into<String>,
        version: impl Into<String>,
        entrypoint_vibe: impl Into<String>,
    ) -> Self {
        Self {
            schema_format: "yaml-ld-q42/v2".to_string(),
            qap_id: qap_id.into(),
            title: title.into(),
            version: version.into(),
            license: "CC-BY-NC-ND-4.0".to_string(),
            author_did: "did:q42:person:timothy-holborn".to_string(),
            qdp_context_domain: "webizen.org".to_string(),
            sanctuary_staging_uri: QAP_COLLECTED_STAGING_URI.to_string(),
            targets: vec![
                "aether-native-desktop".to_string(),
                "webizen-host-qap".to_string(),
            ],
            multi_scale_layers: MultiScaleLayer::ALL.to_vec(),
            entrypoint_vibe: entrypoint_vibe.into(),
            required_capabilities: vec!["capability.invoke".to_string()],
            host_permissions: Vec::new(),
            api_permissions: Vec::new(),
            prolog_sentinel_arena_limit_mib: PROLOG_SENTINEL_MAX_MIB,
        }
    }

    /// Validates fail-closed:
    /// 1. `schema_format` starts with/contains `"yaml-ld-q42"`,
    /// 2. All 7 layers `L0Continuum..=L6QuantumPhysics` are declared,
    /// 3. `prolog_sentinel_arena_limit_mib <= 42`,
    /// 4. `sanctuary_staging_uri == "sanctuary://qap/staging/collected"`,
    /// 5. Non-empty `qap_id` and `entrypoint_vibe`.
    pub fn validate(&self) -> Result<(), BridgeError> {
        if !self.schema_format.contains("yaml-ld-q42") {
            return Err(BridgeError::InvalidManifest(format!(
                "invalid schema_format '{}': expected yaml-ld-q42",
                self.schema_format
            )));
        }
        if self.qap_id.trim().is_empty() {
            return Err(BridgeError::InvalidManifest(
                "qap_id must be non-empty".into(),
            ));
        }
        for required_layer in MultiScaleLayer::ALL {
            if !self.multi_scale_layers.contains(&required_layer) {
                return Err(BridgeError::InvalidManifest(format!(
                    "manifest missing mandatory 7-layer entry '{}'",
                    required_layer.token()
                )));
            }
        }
        if self.prolog_sentinel_arena_limit_mib == 0
            || self.prolog_sentinel_arena_limit_mib > PROLOG_SENTINEL_MAX_MIB
        {
            return Err(BridgeError::SentinelBudgetExceeded(format!(
                "prolog_sentinel_arena_limit_mib ({}) must be in 1..={PROLOG_SENTINEL_MAX_MIB}",
                self.prolog_sentinel_arena_limit_mib
            )));
        }
        if self.sanctuary_staging_uri != QAP_COLLECTED_STAGING_URI {
            return Err(BridgeError::InvalidManifest(format!(
                "sanctuary_staging_uri '{}' must equal '{QAP_COLLECTED_STAGING_URI}'",
                self.sanctuary_staging_uri
            )));
        }
        if self.entrypoint_vibe.trim().is_empty() {
            return Err(BridgeError::InvalidManifest(
                "entrypoint_vibe must be non-empty".into(),
            ));
        }
        Ok(())
    }

    /// Parses and validates a `qap.q42.yaml` UTF-8 manifest document.
    pub fn parse_and_validate_yaml_text(yaml_text: &str) -> Result<Self, BridgeError> {
        if yaml_text.trim().is_empty() {
            return Err(BridgeError::InvalidManifest("empty qap.q42.yaml".into()));
        }

        let extract_scalar = |keys: &[&str]| -> Option<String> {
            for line in yaml_text.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with('#') {
                    continue;
                }
                for key in keys {
                    if let Some(rest) = trimmed.strip_prefix(&format!("{key}:")) {
                        let val = rest.trim().trim_matches('"').trim_matches('\'');
                        if !val.is_empty() {
                            return Some(val.to_string());
                        }
                    }
                }
            }
            None
        };

        let schema_format =
            extract_scalar(&["schema_format"]).unwrap_or_else(|| "yaml-ld-q42/v2".to_string());
        let qap_id = extract_scalar(&["qap_id"])
            .ok_or_else(|| BridgeError::InvalidManifest("missing qap_id in yaml-ld-q42".into()))?;
        let title = extract_scalar(&["title", "display_name"]).unwrap_or_else(|| qap_id.clone());
        let version = extract_scalar(&["version"]).unwrap_or_else(|| "0.1.0".to_string());
        let license = extract_scalar(&["license"]).unwrap_or_else(|| "CC-BY-NC-ND-4.0".to_string());
        let author_did = extract_scalar(&["author_did"])
            .unwrap_or_else(|| "did:q42:person:timothy-holborn".to_string());
        let qdp_context_domain = extract_scalar(&["qdp_context_domain", "qdp_domain"])
            .unwrap_or_else(|| "webizen.org".to_string());
        let sanctuary_staging_uri = extract_scalar(&["sanctuary_staging_uri"])
            .unwrap_or_else(|| QAP_COLLECTED_STAGING_URI.to_string());
        let entrypoint_vibe = extract_scalar(&["entrypoint_vibe", "entrypoint", "main_module"])
            .unwrap_or_else(|| "vibe/main.vibe".to_string());

        let prolog_sentinel_arena_limit_mib =
            if let Some(raw) = extract_scalar(&["prolog_sentinel_arena_limit_mib"]) {
                raw.parse::<u32>().map_err(|_| {
                    BridgeError::InvalidManifest(format!(
                        "invalid prolog_sentinel_arena_limit_mib '{raw}'"
                    ))
                })?
            } else {
                PROLOG_SENTINEL_MAX_MIB
            };

        let mut layers = Vec::new();
        for layer in MultiScaleLayer::ALL {
            if yaml_text.contains(layer.token()) {
                layers.push(layer);
            }
        }

        let mut req_caps = Vec::new();
        let mut host_perms = Vec::new();
        let mut api_perms = Vec::new();
        let mut section: Option<&str> = None;
        for line in yaml_text.lines() {
            let t = line.trim();
            if t.starts_with("required_capabilities:") {
                section = Some("caps");
                continue;
            } else if t.starts_with("host_permissions:") {
                section = Some("hosts");
                continue;
            } else if t.starts_with("api_permissions:") {
                section = Some("apis");
                continue;
            } else if !t.starts_with("- ") && t.contains(':') {
                section = None;
            }
            if let Some(item) = t.strip_prefix("- ") {
                let val = item.trim().trim_matches('"').trim_matches('\'').to_string();
                match section {
                    Some("caps") if !val.is_empty() && !req_caps.contains(&val) => {
                        req_caps.push(val);
                    }
                    Some("hosts") if !val.is_empty() && !host_perms.contains(&val) => {
                        host_perms.push(val);
                    }
                    Some("apis") if !val.is_empty() && !api_perms.contains(&val) => {
                        api_perms.push(val);
                    }
                    _ => {}
                }
            }
        }

        let desc = Self {
            schema_format,
            qap_id,
            title,
            version,
            license,
            author_did,
            qdp_context_domain,
            sanctuary_staging_uri,
            targets: vec![
                "aether-native-desktop".to_string(),
                "webizen-host-qap".to_string(),
            ],
            multi_scale_layers: layers,
            entrypoint_vibe,
            required_capabilities: req_caps,
            host_permissions: host_perms,
            api_permissions: api_perms,
            prolog_sentinel_arena_limit_mib,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Serializes to UTF-8 `yaml-ld-q42/v2` YAML text.
    pub fn to_yaml_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("schema_format: \"{}\"\n", self.schema_format));
        out.push_str(&format!("qap_id: \"{}\"\n", self.qap_id));
        out.push_str(&format!("title: \"{}\"\n", self.title));
        out.push_str(&format!("version: \"{}\"\n", self.version));
        out.push_str(&format!("license: \"{}\"\n", self.license));
        out.push_str(&format!("author_did: \"{}\"\n", self.author_did));
        out.push_str(&format!(
            "qdp_context_domain: \"{}\"\n",
            self.qdp_context_domain
        ));
        out.push_str(&format!(
            "sanctuary_staging_uri: \"{}\"\n",
            self.sanctuary_staging_uri
        ));
        out.push_str(&format!("entrypoint_vibe: \"{}\"\n", self.entrypoint_vibe));
        out.push_str(&format!(
            "prolog_sentinel_arena_limit_mib: {}\n",
            self.prolog_sentinel_arena_limit_mib
        ));
        out.push_str("multi_scale_layers:\n");
        for layer in &self.multi_scale_layers {
            out.push_str(&format!("  - \"{}\"\n", layer.token()));
        }
        if !self.required_capabilities.is_empty() {
            out.push_str("required_capabilities:\n");
            for cap in &self.required_capabilities {
                out.push_str(&format!("  - \"{cap}\"\n"));
            }
        }
        if !self.host_permissions.is_empty() {
            out.push_str("host_permissions:\n");
            for hp in &self.host_permissions {
                out.push_str(&format!("  - \"{hp}\"\n"));
            }
        }
        if !self.api_permissions.is_empty() {
            out.push_str("api_permissions:\n");
            for ap in &self.api_permissions {
                out.push_str(&format!("  - \"{ap}\"\n"));
            }
        }
        out
    }

    /// Compiles this descriptor into a W3C CBOR-LD (`0xD9 0x05 0x01`) binary payload.
    pub fn to_cbor_ld_bytes(&self) -> Result<Vec<u8>, BridgeError> {
        self.validate()?;
        let json_body = serde_json::to_vec(self).map_err(|e| {
            BridgeError::InvalidManifest(format!("CBOR-LD manifest encode failed: {e}"))
        })?;
        let mut out = Vec::with_capacity(CBOR_LD_TAG.len() + json_body.len());
        out.extend_from_slice(&CBOR_LD_TAG);
        out.extend_from_slice(&json_body);
        Ok(out)
    }

    /// Decodes and validates a `CBOR_LD_TAG` (`0xD9 0x05 0x01`) binary manifest.
    pub fn from_cbor_ld_bytes(bytes: &[u8]) -> Result<Self, BridgeError> {
        if bytes.len() <= CBOR_LD_TAG.len() || bytes[0..3] != CBOR_LD_TAG {
            return Err(BridgeError::InvalidManifest(
                "binary manifest missing W3C CBOR-LD tag 0xD9 0x05 0x01".into(),
            ));
        }
        let desc: Self = serde_json::from_slice(&bytes[3..]).map_err(|e| {
            BridgeError::InvalidManifest(format!("invalid CBOR-LD manifest payload: {e}"))
        })?;
        desc.validate()?;
        Ok(desc)
    }
}

/// Castagnoli CRC-32C (`0x82F6_3B78` reflected polynomial).
pub fn compute_crc32c(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

/// Builds the canonical signing payload covering `.qap` flags and all non-signature TOC entries.
pub fn compute_qap_signing_payload(
    flags: u16,
    non_sig_entries: &[(&str, QapEntrySectionKind, &[u8])],
) -> Result<Vec<u8>, BridgeError> {
    let has_manifest = non_sig_entries.iter().any(|(_, kind, _)| {
        matches!(
            kind,
            QapEntrySectionKind::YamlLdQ42Manifest | QapEntrySectionKind::CborLdBinaryManifest
        )
    });
    if !has_manifest {
        return Err(BridgeError::InvalidContainer(
            "QAP signing payload requires at least one manifest entry".into(),
        ));
    }
    let mut out = Vec::with_capacity(64 + non_sig_entries.len() * 64);
    out.extend_from_slice(b"QAP-SIGNING-PAYLOAD-V1\0");
    out.extend_from_slice(&QAP_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(non_sig_entries.len() as u32).to_le_bytes());
    for (path, kind, payload) in non_sig_entries {
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.push(section_kind_wire_tag(*kind));
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&sha256_bytes(payload));
    }
    Ok(out)
}

/// Metadata for a single 64-byte page-aligned entry inside a `.qap` container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QapTocEntry {
    pub path: String,
    pub section_kind: QapEntrySectionKind,
    pub offset: u64,
    pub length: u64,
    pub digest_hex: String,
}

/// Builder that packs files into a 64-byte page-aligned `.qap` (`QAP\0` v1) binary container.
pub struct QapContainerWriter {
    pub flags: u16,
    pending_entries: Vec<(String, QapEntrySectionKind, Vec<u8>)>,
}

impl QapContainerWriter {
    pub fn new(flags: u16) -> Self {
        Self {
            flags,
            pending_entries: Vec::new(),
        }
    }

    pub fn add_entry(
        &mut self,
        path: impl Into<String>,
        section_kind: QapEntrySectionKind,
        bytes: Vec<u8>,
    ) {
        self.pending_entries
            .push((path.into(), section_kind, bytes));
    }

    /// Signs all non-signature entries with `keypair` and embeds `signatures/qecp.sig`.
    pub fn sign_and_seal(
        &mut self,
        keypair: &QecpKeypair,
        signer_did: &str,
    ) -> Result<Vec<u8>, BridgeError> {
        self.pending_entries.retain(|(p, k, _)| {
            p != "signatures/qecp.sig" && *k != QapEntrySectionKind::QecpDetachedSignature
        });
        self.flags |= QAP_FLAG_SIGNED_QECP;
        let refs: Vec<(&str, QapEntrySectionKind, &[u8])> = self
            .pending_entries
            .iter()
            .map(|(p, k, b)| (p.as_str(), *k, b.as_slice()))
            .collect();
        let signing_payload = compute_qap_signing_payload(self.flags, &refs)?;
        let envelope = keypair.sign(QAP_SIGNING_DOMAIN, signer_did, &signing_payload)?;
        self.add_entry(
            "signatures/qecp.sig",
            QapEntrySectionKind::QecpDetachedSignature,
            envelope.to_cbor_ld_bytes(),
        );
        self.seal()
    }

    /// Seals all added entries into a 64-byte page-aligned `.qap` byte vector.
    pub fn seal(&self) -> Result<Vec<u8>, BridgeError> {
        let mut buf = vec![0u8; QAP_HEADER_LEN];
        let mut toc = Vec::with_capacity(self.pending_entries.len());
        let mut first_manifest_digest = [0u8; 32];

        for (idx, (path, kind, payload)) in self.pending_entries.iter().enumerate() {
            align_to(&mut buf, QAP_ENTRY_ALIGN);
            let offset = buf.len() as u64;
            let length = payload.len() as u64;
            let digest = sha256_bytes(payload);
            if idx == 0 {
                first_manifest_digest = digest;
            }
            buf.extend_from_slice(payload);

            toc.push(QapTocEntry {
                path: path.clone(),
                section_kind: *kind,
                offset,
                length,
                digest_hex: hex_encode(&digest),
            });
        }

        align_to(&mut buf, QAP_ENTRY_ALIGN);
        let index_offset = buf.len() as u64;
        let toc_json = serde_json::to_vec(&toc)
            .map_err(|e| BridgeError::InvalidContainer(format!("QAP TOC serialize failed: {e}")))?;
        let mut index_bytes = Vec::with_capacity(CBOR_LD_TAG.len() + toc_json.len());
        index_bytes.extend_from_slice(&CBOR_LD_TAG);
        index_bytes.extend_from_slice(&toc_json);
        let index_length = index_bytes.len() as u64;
        buf.extend_from_slice(&index_bytes);

        align_to(&mut buf, QAP_ENTRY_ALIGN);
        let total_length = buf.len() as u64;

        let entry_count = u32::try_from(toc.len())
            .map_err(|_| BridgeError::InvalidContainer("QAP entry_count overflow".into()))?;
        buf[0..4].copy_from_slice(&QAP_MAGIC);
        buf[4..6].copy_from_slice(&QAP_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&entry_count.to_le_bytes());
        buf[12..20].copy_from_slice(&index_offset.to_le_bytes());
        buf[20..28].copy_from_slice(&index_length.to_le_bytes());
        buf[28..36].copy_from_slice(&total_length.to_le_bytes());
        buf[40..64].copy_from_slice(&first_manifest_digest[0..24]);

        let crc = compute_crc32c(&buf[QAP_HEADER_LEN..]);
        buf[36..40].copy_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }
}

/// Validated zero-copy reader over a `.qap` (`QAP\0` v1) byte slice.
pub struct QapContainerReader<'a> {
    pub raw: &'a [u8],
    pub version: u16,
    pub flags: u16,
    pub crc32c: u32,
    pub manifest_digest_prefix: [u8; 24],
    pub entries: Vec<QapTocEntry>,
}

impl<'a> QapContainerReader<'a> {
    /// Parses and validates header, total length, CRC32C, 64-byte alignment, CBOR-LD index tag,
    /// per-entry SHA-256 digests, and (if `QAP_FLAG_SIGNED_QECP`) dual QECP signature.
    pub fn parse(raw: &'a [u8]) -> Result<Self, BridgeError> {
        if raw.len() < QAP_HEADER_LEN {
            return Err(BridgeError::InvalidContainer(
                "buffer smaller than 64-byte QAP header".into(),
            ));
        }
        if raw[0..4] != QAP_MAGIC {
            return Err(BridgeError::InvalidContainer(
                "invalid QAP magic (expected QAP\\0)".into(),
            ));
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if version != QAP_VERSION {
            return Err(BridgeError::InvalidContainer(format!(
                "unsupported QAP version {version}"
            )));
        }
        let flags = u16::from_le_bytes([raw[6], raw[7]]);
        let entry_count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let index_offset_u64 = u64::from_le_bytes(raw[12..20].try_into().unwrap());
        let index_length_u64 = u64::from_le_bytes(raw[20..28].try_into().unwrap());
        let total_length_u64 = u64::from_le_bytes(raw[28..36].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(raw[36..40].try_into().unwrap());
        let manifest_digest_prefix: [u8; 24] = raw[40..64].try_into().unwrap();

        if total_length_u64 != raw.len() as u64 {
            return Err(BridgeError::InvalidContainer(format!(
                "QAP total_length mismatch: header={total_length_u64}, actual={}",
                raw.len()
            )));
        }
        let actual_crc = compute_crc32c(&raw[QAP_HEADER_LEN..]);
        if actual_crc != expected_crc {
            return Err(BridgeError::InvalidContainer(format!(
                "QAP CRC32C mismatch: expected={expected_crc:#010x}, actual={actual_crc:#010x}"
            )));
        }

        let index_offset = usize::try_from(index_offset_u64)
            .map_err(|_| BridgeError::InvalidContainer("QAP index_offset overflow".into()))?;
        let index_length = usize::try_from(index_length_u64)
            .map_err(|_| BridgeError::InvalidContainer("QAP index_length overflow".into()))?;
        if !index_offset.is_multiple_of(QAP_ENTRY_ALIGN) {
            return Err(BridgeError::InvalidContainer(
                "QAP index_offset is not 64-byte aligned".into(),
            ));
        }
        let index_end = index_offset
            .checked_add(index_length)
            .ok_or_else(|| BridgeError::InvalidContainer("QAP index range overflow".into()))?;
        if index_end > raw.len() || index_length < CBOR_LD_TAG.len() {
            return Err(BridgeError::InvalidContainer(
                "QAP index out of bounds".into(),
            ));
        }
        let index_slice = &raw[index_offset..index_end];
        if index_slice[0..3] != CBOR_LD_TAG {
            return Err(BridgeError::InvalidContainer(
                "QAP index missing W3C CBOR-LD tag (0xD9 0x05 0x01)".into(),
            ));
        }
        let entries: Vec<QapTocEntry> = serde_json::from_slice(&index_slice[3..]).map_err(|e| {
            BridgeError::InvalidContainer(format!("failed to decode QAP index: {e}"))
        })?;
        if entries.len() != entry_count {
            return Err(BridgeError::InvalidContainer(
                "QAP entry_count mismatch".into(),
            ));
        }

        for (idx, entry) in entries.iter().enumerate() {
            let start = usize::try_from(entry.offset)
                .map_err(|_| BridgeError::InvalidContainer("QAP entry offset overflow".into()))?;
            let length = usize::try_from(entry.length)
                .map_err(|_| BridgeError::InvalidContainer("QAP entry length overflow".into()))?;
            if !start.is_multiple_of(QAP_ENTRY_ALIGN) || start < QAP_HEADER_LEN {
                return Err(BridgeError::InvalidContainer(format!(
                    "entry '{}' offset {} is not 64-byte page-aligned",
                    entry.path, entry.offset
                )));
            }
            let end = start
                .checked_add(length)
                .ok_or_else(|| BridgeError::InvalidContainer("entry range overflow".into()))?;
            if end > index_offset {
                return Err(BridgeError::InvalidContainer(format!(
                    "entry '{}' overlaps index",
                    entry.path
                )));
            }
            let digest = sha256_bytes(&raw[start..end]);
            let digest_hex = hex_encode(&digest);
            if digest_hex != entry.digest_hex {
                return Err(BridgeError::InvalidContainer(format!(
                    "entry '{}' SHA-256 digest mismatch",
                    entry.path
                )));
            }
            if idx == 0 && digest[0..24] != manifest_digest_prefix {
                return Err(BridgeError::InvalidContainer(
                    "header manifest_digest prefix mismatch".into(),
                ));
            }
        }

        let reader = Self {
            raw,
            version,
            flags,
            crc32c: expected_crc,
            manifest_digest_prefix,
            entries,
        };
        if (flags & QAP_FLAG_SIGNED_QECP) != 0 {
            reader.verify_qecp_signature()?;
        }
        Ok(reader)
    }

    pub fn entry_slice(&self, path: &str) -> Option<&'a [u8]> {
        self.entries.iter().find(|e| e.path == path).map(|e| {
            let start = e.offset as usize;
            let end = start + e.length as usize;
            &self.raw[start..end]
        })
    }

    /// Parses and validates the embedded `yaml-ld-q42` (`manifest/qap.q42.yaml` or
    /// `manifest/qap_manifest.cborld`) descriptor.
    pub fn parse_and_validate_manifest(&self) -> Result<QapManifestDescriptor, BridgeError> {
        if let Some(yaml_bytes) = self
            .entries
            .iter()
            .find(|e| e.section_kind == QapEntrySectionKind::YamlLdQ42Manifest)
            .map(|e| &self.raw[e.offset as usize..(e.offset + e.length) as usize])
        {
            let yaml_text = std::str::from_utf8(yaml_bytes).map_err(|e| {
                BridgeError::InvalidManifest(format!("manifest YAML is not valid UTF-8: {e}"))
            })?;
            return QapManifestDescriptor::parse_and_validate_yaml_text(yaml_text);
        }
        if let Some(cborld_bytes) = self
            .entries
            .iter()
            .find(|e| e.section_kind == QapEntrySectionKind::CborLdBinaryManifest)
            .map(|e| &self.raw[e.offset as usize..(e.offset + e.length) as usize])
        {
            return QapManifestDescriptor::from_cbor_ld_bytes(cborld_bytes);
        }
        Err(BridgeError::InvalidManifest(
            "QAP container contains neither yaml-ld-q42 nor CBOR-LD manifest".into(),
        ))
    }

    fn collect_signing_payload(&self) -> Result<(Vec<u8>, &'a [u8]), BridgeError> {
        let sig_entries: Vec<&QapTocEntry> = self
            .entries
            .iter()
            .filter(|e| {
                e.path == "signatures/qecp.sig"
                    || e.section_kind == QapEntrySectionKind::QecpDetachedSignature
            })
            .collect();
        if sig_entries.len() != 1 {
            return Err(BridgeError::QecpVerificationFailed(format!(
                "QAP container with QAP_FLAG_SIGNED_QECP must have exactly 1 signatures/qecp.sig entry (found {})",
                sig_entries.len()
            )));
        }
        let sig_entry = sig_entries[0];
        if sig_entry.path != "signatures/qecp.sig"
            || sig_entry.section_kind != QapEntrySectionKind::QecpDetachedSignature
        {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid detached signature path or section kind in QAP TOC".into(),
            ));
        }
        let sig_slice =
            &self.raw[sig_entry.offset as usize..(sig_entry.offset + sig_entry.length) as usize];

        let mut non_sig = Vec::with_capacity(self.entries.len().saturating_sub(1));
        for e in &self.entries {
            if e.path == "signatures/qecp.sig" {
                continue;
            }
            let slice = &self.raw[e.offset as usize..(e.offset + e.length) as usize];
            non_sig.push((e.path.as_str(), e.section_kind, slice));
        }
        let signing_payload = compute_qap_signing_payload(self.flags, &non_sig)?;
        Ok((signing_payload, sig_slice))
    }

    pub fn verify_qecp_signature(&self) -> Result<QecpSignatureEnvelope, BridgeError> {
        if (self.flags & QAP_FLAG_SIGNED_QECP) == 0 {
            return Err(BridgeError::QecpVerificationFailed(
                "QAP container does not carry QAP_FLAG_SIGNED_QECP".into(),
            ));
        }
        let (signing_payload, sig_slice) = self.collect_signing_payload()?;
        let envelope = QecpSignatureEnvelope::from_bytes(sig_slice)?;
        envelope.verify(QAP_SIGNING_DOMAIN, &signing_payload)?;
        Ok(envelope)
    }

    pub fn verify_qecp_with_trusted_key(
        &self,
        trusted_pk: &QecpPublicKey,
    ) -> Result<QecpSignatureEnvelope, BridgeError> {
        if (self.flags & QAP_FLAG_SIGNED_QECP) == 0 {
            return Err(BridgeError::QecpVerificationFailed(
                "QAP container does not carry QAP_FLAG_SIGNED_QECP".into(),
            ));
        }
        let (signing_payload, sig_slice) = self.collect_signing_payload()?;
        let envelope = QecpSignatureEnvelope::from_bytes(sig_slice)?;
        envelope.verify_with_trusted_key(QAP_SIGNING_DOMAIN, &signing_payload, trusted_pk)?;
        Ok(envelope)
    }
}

fn align_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qap_bytes(kp: &QecpKeypair) -> Vec<u8> {
        let manifest =
            QapManifestDescriptor::new_compliant("demo-qap", "Demo QAP", "1.0.0", "vibe/main.vibe");
        let yaml = manifest.to_yaml_text();
        let cborld = manifest.to_cbor_ld_bytes().unwrap();

        let mut writer = QapContainerWriter::new(
            QAP_FLAG_CBOR_LD_MANIFEST
                | QAP_FLAG_LIVE_VIBE_OVERLAY_READY
                | QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
        );
        writer.add_entry(
            "manifest/qap.q42.yaml",
            QapEntrySectionKind::YamlLdQ42Manifest,
            yaml.into_bytes(),
        );
        writer.add_entry(
            "manifest/qap_manifest.cborld",
            QapEntrySectionKind::CborLdBinaryManifest,
            cborld,
        );
        writer.add_entry(
            "vibe/main.vibe",
            QapEntrySectionKind::VibeScriptModule,
            b"let x = 40 + 2;".to_vec(),
        );
        writer
            .sign_and_seal(kp, "did:q42:person:timothy-holborn")
            .unwrap()
    }

    #[test]
    fn qap_round_trip_alignment_crc_digest_and_manifest_validation() {
        let kp = QecpKeypair::from_seed_pair([0x12; 32], [0x34; 32]).unwrap();
        let bytes = sample_qap_bytes(&kp);
        let reader = QapContainerReader::parse(&bytes).unwrap();
        assert_eq!(reader.version, QAP_VERSION);
        assert_ne!(reader.flags & QAP_FLAG_SIGNED_QECP, 0);
        for entry in &reader.entries {
            assert_eq!(entry.offset % (QAP_ENTRY_ALIGN as u64), 0);
        }
        reader
            .verify_qecp_with_trusted_key(kp.public_key())
            .unwrap();
        let manifest = reader.parse_and_validate_manifest().unwrap();
        assert_eq!(manifest.qap_id, "demo-qap");
        assert_eq!(manifest.multi_scale_layers.len(), 7);
        assert_eq!(manifest.sanctuary_staging_uri, QAP_COLLECTED_STAGING_URI);
        assert!(manifest.prolog_sentinel_arena_limit_mib <= 42);

        // Corrupt CRC32C (flip a byte in payload without updating header CRC)
        let mut corrupt_crc = bytes.clone();
        corrupt_crc[70] ^= 0x01;
        assert!(matches!(
            QapContainerReader::parse(&corrupt_crc),
            Err(BridgeError::InvalidContainer(_))
        ));

        // Recompute CRC after tampering entry payload -> fails on entry SHA-256 digest!
        let mut tampered_entry = bytes.clone();
        tampered_entry[64] ^= 0x01;
        let new_crc = compute_crc32c(&tampered_entry[QAP_HEADER_LEN..]);
        tampered_entry[36..40].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            QapContainerReader::parse(&tampered_entry),
            Err(BridgeError::InvalidContainer(_))
        ));
    }

    #[test]
    fn qap_manifest_rejects_missing_l6_or_missing_layer_or_excess_sentinel_or_wrong_staging_uri() {
        let mut m = QapManifestDescriptor::new_compliant("bad", "Bad", "1.0.0", "vibe/main.vibe");
        m.multi_scale_layers
            .retain(|l| *l != MultiScaleLayer::L6QuantumPhysics);
        assert!(matches!(m.validate(), Err(BridgeError::InvalidManifest(_))));

        let mut m2 =
            QapManifestDescriptor::new_compliant("bad2", "Bad2", "1.0.0", "vibe/main.vibe");
        m2.multi_scale_layers
            .retain(|l| *l != MultiScaleLayer::L3MolecularChemical);
        assert!(matches!(
            m2.validate(),
            Err(BridgeError::InvalidManifest(_))
        ));

        let mut m3 =
            QapManifestDescriptor::new_compliant("bad3", "Bad3", "1.0.0", "vibe/main.vibe");
        m3.prolog_sentinel_arena_limit_mib = 43;
        assert!(matches!(
            m3.validate(),
            Err(BridgeError::SentinelBudgetExceeded(_))
        ));

        let mut m4 =
            QapManifestDescriptor::new_compliant("bad4", "Bad4", "1.0.0", "vibe/main.vibe");
        m4.sanctuary_staging_uri = "https://remote.example/staging".to_string();
        assert!(matches!(
            m4.validate(),
            Err(BridgeError::InvalidManifest(_))
        ));

        // YAML text validation fails closed when missing L6QuantumPhysics or over 42 MiB
        let bad_yaml =
            "schema_format: yaml-ld-q42/v2\nqap_id: test\nprolog_sentinel_arena_limit_mib: 64\n";
        assert!(QapManifestDescriptor::parse_and_validate_yaml_text(bad_yaml).is_err());

        // Unsigned container fails verify_qecp_signature
        let mut unsigned = QapContainerWriter::new(QAP_FLAG_L0_L6_HIERARCHY_DECLARED);
        unsigned.add_entry(
            "manifest/qap.q42.yaml",
            QapEntrySectionKind::YamlLdQ42Manifest,
            QapManifestDescriptor::new_compliant("u", "U", "1.0.0", "vibe/main.vibe")
                .to_yaml_text()
                .into_bytes(),
        );
        let unsigned_bytes = unsigned.seal().unwrap();
        let reader = QapContainerReader::parse(&unsigned_bytes).unwrap();
        assert!(matches!(
            reader.verify_qecp_signature(),
            Err(BridgeError::QecpVerificationFailed(_))
        ));
    }
}
