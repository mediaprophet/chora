// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Sanctuary Staging Quarantine (`collect != activate`) and `.qar` (`QAR\0` v1)
//! bitemporal archival & fail-closed rollback (`ATP-12B-3`).

use crate::error::BridgeError;
use crate::qap_container::{
    QAP_COLLECTED_STAGING_URI, QAP_FLAG_SIGNED_QECP, QapContainerReader, QapManifestDescriptor,
};
use crate::qecp::{QecpPublicKey, hex_encode, sha256_bytes};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use storage_redb::sanctuary::{
    PreservedEvidentiaryTimestamps, Q42VolumeHeaderV3, QarArchiveEntry, SanctuaryVolumeBridge,
    q_hash_u64,
};
use vibescript_abi::{NQuin48, q_hash_str};

/// Quarantine lifecycle state of a `.qap` package (`collect != activate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QapStagingState {
    /// Staged at `sanctuary://qap/staging/collected`. Execution is strictly blocked.
    CollectedUnactivated,
    /// Verified by QECP (`Ed25519 + ML-DSA-87`) and explicitly activated by a natural person.
    ActivatedInSentinel,
    /// Superseded version archived to a `QAR\0` v1 cold-storage snapshot.
    ArchivedColdQar,
}

/// Record describing a staged or activated `.qap` package.
#[derive(Clone, Debug)]
pub struct ManagedQapRecord {
    pub qap_id: String,
    pub state: QapStagingState,
    pub staging_uri: String,
    pub manifest: QapManifestDescriptor,
    pub raw_bytes: Vec<u8>,
    pub sha256_hex: String,
    pub version_sequence: u32,
    pub collected_at_unix: u64,
    pub activated_at_unix: Option<u64>,
    pub activated_by_did: Option<String>,
    pub qecp_verified: bool,
    pub activation_receipt: Option<NQuin48>,
}

/// Result of `activate_by_natural_person`.
#[derive(Clone, Debug)]
pub struct ActivationOutcome {
    pub qap_id: String,
    pub version_sequence: u32,
    pub manifest: QapManifestDescriptor,
    pub activation_receipt: NQuin48,
    /// Populated when an older active version was superseded and sealed into a `.qar` snapshot.
    pub superseded_qar_bytes: Option<Vec<u8>>,
    /// Companion `.q42` v3 lineage volume bytes when an upgrade snapshot was sealed.
    pub superseded_q42_lineage_bytes: Option<Vec<u8>>,
}

/// Result of `rollback_from_qar`.
#[derive(Clone, Debug)]
pub struct RollbackOutcome {
    pub qap_id: String,
    pub restored_version: String,
    pub restored_version_sequence: u32,
    pub archived_entry: QarArchiveEntry,
    pub rollback_receipt: NQuin48,
}

/// Stateful Sanctuary Staging Quarantine & `.qar` rollback manager.
#[derive(Default)]
pub struct SanctuaryQuarantineManager {
    collected: BTreeMap<String, ManagedQapRecord>,
    active: BTreeMap<String, ManagedQapRecord>,
    cold_qars: Vec<(String, Vec<u8>)>,
    lamport_counter: u64,
}

impl SanctuaryQuarantineManager {
    pub fn new() -> Self {
        Self::default()
    }

    fn next_lamport(&mut self) -> u64 {
        self.lamport_counter = self.lamport_counter.saturating_add(1);
        self.lamport_counter
    }

    /// Collects raw `.qap` bytes into `sanctuary://qap/staging/collected` (`CollectedUnactivated`).
    ///
    /// Validates container framing, CRC32C, entry digests, and `yaml-ld-q42` manifest,
    /// without activating or executing any `.vibe` code.
    pub fn collect_qap(
        &mut self,
        qap_id: impl Into<String>,
        raw_bytes: Vec<u8>,
        now_unix: u64,
    ) -> Result<&ManagedQapRecord, BridgeError> {
        let qap_id = qap_id.into();
        if qap_id.trim().is_empty() {
            return Err(BridgeError::InvalidManifest(
                "qap_id must be non-empty".into(),
            ));
        }
        let reader = QapContainerReader::parse(&raw_bytes)?;
        let manifest = reader.parse_and_validate_manifest()?;
        if manifest.qap_id != qap_id {
            return Err(BridgeError::InvalidManifest(format!(
                "staged qap_id '{qap_id}' does not match manifest qap_id '{}'",
                manifest.qap_id
            )));
        }
        let sha256_hex = hex_encode(&sha256_bytes(&raw_bytes));
        let timestamp = now_unix.max(1);
        let record = ManagedQapRecord {
            qap_id: qap_id.clone(),
            state: QapStagingState::CollectedUnactivated,
            staging_uri: format!("{QAP_COLLECTED_STAGING_URI}/{qap_id}"),
            manifest,
            raw_bytes,
            sha256_hex,
            version_sequence: 0,
            collected_at_unix: timestamp,
            activated_at_unix: None,
            activated_by_did: None,
            qecp_verified: false,
            activation_receipt: None,
        };
        self.collected.insert(qap_id.clone(), record);
        Ok(self.collected.get(&qap_id).expect("inserted"))
    }

    /// Fail-closed execution gate (`collect != activate`).
    ///
    /// Returns the active `ManagedQapRecord` only if `qap_id` is in `ActivatedInSentinel`
    /// and QECP-verified; returns `QuarantinedUnactivated` if only staged in `collected`.
    pub fn ensure_executable(&self, qap_id: &str) -> Result<&ManagedQapRecord, BridgeError> {
        if let Some(active) = self.active.get(qap_id)
            && active.state == QapStagingState::ActivatedInSentinel
            && active.qecp_verified
        {
            return Ok(active);
        }
        if self.collected.contains_key(qap_id) {
            return Err(BridgeError::QuarantinedUnactivated(qap_id.to_string()));
        }
        Err(BridgeError::UnknownPackage(qap_id.to_string()))
    }

    /// Inspects current staging/activation state for `qap_id` (active takes precedence over staged).
    pub fn inspect(&self, qap_id: &str) -> Result<&ManagedQapRecord, BridgeError> {
        if let Some(active) = self.active.get(qap_id) {
            return Ok(active);
        }
        if let Some(staged) = self.collected.get(qap_id) {
            return Ok(staged);
        }
        Err(BridgeError::UnknownPackage(qap_id.to_string()))
    }

    /// Explicit natural-person activation (`collect != activate`):
    /// 1. Validates `principal_did` is a non-empty natural-person DID.
    /// 2. Re-verifies `.qap` CRC32C, digests, `yaml-ld-q42`, and QECP (`Ed25519 + ML-DSA-87`)
    ///    against `trusted_pk` (rejecting unsigned `.qap` fail-closed).
    /// 3. If an older version of `qap_id` is active, archives it into a 64-byte-aligned
    ///    `QAR\0` v1 cold-storage snapshot via `SanctuaryVolumeBridge`.
    /// 4. Transitions to `ActivatedInSentinel` and mints a parity-valid `NQuin48` receipt.
    pub fn activate_by_natural_person(
        &mut self,
        qap_id: &str,
        principal_did: &str,
        trusted_pk: &QecpPublicKey,
        now_unix: u64,
    ) -> Result<ActivationOutcome, BridgeError> {
        if principal_did.trim().is_empty() || !principal_did.starts_with("did:") {
            return Err(BridgeError::UnauthorizedCaller(
                "natural-person activation requires a valid 'did:' principal identifier".into(),
            ));
        }

        let staged = self
            .collected
            .get(qap_id)
            .ok_or_else(|| BridgeError::UnknownPackage(qap_id.to_string()))?
            .clone();

        // Re-verify container, manifest, and pinned QECP fail-closed before leaving quarantine.
        let reader = QapContainerReader::parse(&staged.raw_bytes)?;
        if (reader.flags & QAP_FLAG_SIGNED_QECP) == 0 {
            return Err(BridgeError::QecpVerificationFailed(
                "unsigned .qap cannot be activated in Sentinel".into(),
            ));
        }
        reader.verify_qecp_with_trusted_key(trusted_pk)?;
        let manifest = reader.parse_and_validate_manifest()?;

        let ts = now_unix.max(staged.collected_at_unix).max(1);
        let mut next_seq = 1u32;
        let mut superseded_qar_bytes = None;
        let mut superseded_q42_lineage_bytes = None;

        if let Some(prior_active) = self.active.get(qap_id) {
            next_seq = prior_active.version_sequence.saturating_add(1);
            let archive_ts = PreservedEvidentiaryTimestamps {
                original_created_at_unix: prior_active.collected_at_unix.max(1),
                original_modified_at_unix: prior_active
                    .activated_at_unix
                    .unwrap_or(prior_active.collected_at_unix)
                    .max(prior_active.collected_at_unix),
                sanctuary_ingested_at_unix: prior_active.collected_at_unix.max(1),
                archived_superseded_at_unix: ts.max(prior_active.collected_at_unix),
            };
            let logical_uri = format!("sanctuary://qap/active/{qap_id}");
            let entry_id = format!("qar-{qap_id}-v{}", prior_active.version_sequence);

            let mut bridge = SanctuaryVolumeBridge::new();
            bridge
                .push_qar_entry(
                    entry_id,
                    &logical_uri,
                    prior_active.version_sequence,
                    prior_active.raw_bytes.clone(),
                    archive_ts,
                    principal_did,
                )
                .map_err(BridgeError::QarRollbackFailed)?;
            let qar_bytes = bridge.seal_qar().map_err(BridgeError::QarRollbackFailed)?;

            let mut q42_vol = Q42VolumeHeaderV3::new(u64::from(prior_active.version_sequence));
            q42_vol.add_block(
                format!("{logical_uri}/v{}", prior_active.version_sequence),
                &prior_active.raw_bytes,
                ts,
            );
            let q42_bytes = q42_vol
                .encode_cbor()
                .map_err(BridgeError::QarRollbackFailed)?;

            self.cold_qars.push((qap_id.to_string(), qar_bytes.clone()));
            superseded_qar_bytes = Some(qar_bytes);
            superseded_q42_lineage_bytes = Some(q42_bytes);
        }

        let lamport = self.next_lamport();
        let receipt = NQuin48::from_parts(
            q_hash_str(&format!("sanctuary://qap/active/{qap_id}")),
            q_hash_str("qualia:qap:activated_by_natural_person"),
            q_hash_str(&staged.sha256_hex),
            q_hash_str(principal_did),
            (u64::from(next_seq) << 32) | (lamport & 0xFFFF_FFFF),
        );

        let activated = ManagedQapRecord {
            qap_id: qap_id.to_string(),
            state: QapStagingState::ActivatedInSentinel,
            staging_uri: format!("sanctuary://qap/active/{qap_id}"),
            manifest: manifest.clone(),
            raw_bytes: staged.raw_bytes,
            sha256_hex: staged.sha256_hex,
            version_sequence: next_seq,
            collected_at_unix: staged.collected_at_unix,
            activated_at_unix: Some(ts),
            activated_by_did: Some(principal_did.to_string()),
            qecp_verified: true,
            activation_receipt: Some(receipt),
        };

        self.collected.remove(qap_id);
        self.active.insert(qap_id.to_string(), activated);

        Ok(ActivationOutcome {
            qap_id: qap_id.to_string(),
            version_sequence: next_seq,
            manifest,
            activation_receipt: receipt,
            superseded_qar_bytes,
            superseded_q42_lineage_bytes,
        })
    }

    /// Fail-closed rollback from a `QAR\0` v1 archive via `SanctuaryVolumeBridge::verify_and_read_qar`.
    ///
    /// Verifies QAR header, TOC SHA-256, 64-byte alignment, payload digests, custody chain,
    /// chronology, `NQuin48` Hamming parity, and QECP signature against `trusted_pk`.
    pub fn rollback_from_qar(
        &mut self,
        qap_id: &str,
        qar_bytes: &[u8],
        trusted_pk: &QecpPublicKey,
        now_unix: u64,
    ) -> Result<RollbackOutcome, BridgeError> {
        let entries = SanctuaryVolumeBridge::verify_and_read_qar(qar_bytes)
            .map_err(BridgeError::QarRollbackFailed)?;

        let expected_uri = format!("sanctuary://qap/active/{qap_id}");
        let (entry, archived_qap_bytes) = entries
            .into_iter()
            .rev()
            .find(|(e, _)| e.logical_artifact_uri == expected_uri)
            .ok_or_else(|| {
                BridgeError::QarRollbackFailed(format!(
                    "QAR archive contains no entry for '{expected_uri}'"
                ))
            })?;

        // Re-verify the recalled .qap container + QECP signature against trusted_pk before restoring.
        let reader = QapContainerReader::parse(&archived_qap_bytes)?;
        if (reader.flags & QAP_FLAG_SIGNED_QECP) == 0 {
            return Err(BridgeError::QecpVerificationFailed(
                "archived .qap lacks QAP_FLAG_SIGNED_QECP".into(),
            ));
        }
        reader.verify_qecp_with_trusted_key(trusted_pk)?;
        let manifest = reader.parse_and_validate_manifest()?;
        if manifest.qap_id != qap_id {
            return Err(BridgeError::QarRollbackFailed(format!(
                "archived .qap manifest id '{}' mismatches '{qap_id}'",
                manifest.qap_id
            )));
        }

        let sha256_hex = hex_encode(&sha256_bytes(&archived_qap_bytes));
        let lamport = self.next_lamport();
        let ts = now_unix
            .max(entry.timestamps.archived_superseded_at_unix)
            .max(1);
        let receipt = NQuin48::from_parts(
            q_hash_str(&expected_uri),
            q_hash_str("qualia:qap:rolled_back_from_qar"),
            q_hash_str(&sha256_hex),
            q_hash_u64(&entry.custodian_did),
            (u64::from(entry.version_sequence) << 32) | (lamport & 0xFFFF_FFFF),
        );

        let restored = ManagedQapRecord {
            qap_id: qap_id.to_string(),
            state: QapStagingState::ActivatedInSentinel,
            staging_uri: expected_uri,
            manifest: manifest.clone(),
            raw_bytes: archived_qap_bytes,
            sha256_hex,
            version_sequence: entry.version_sequence,
            collected_at_unix: entry.timestamps.original_created_at_unix,
            activated_at_unix: Some(ts),
            activated_by_did: Some(entry.custodian_did.clone()),
            qecp_verified: true,
            activation_receipt: Some(receipt),
        };
        self.active.insert(qap_id.to_string(), restored);

        Ok(RollbackOutcome {
            qap_id: qap_id.to_string(),
            restored_version: manifest.version,
            restored_version_sequence: entry.version_sequence,
            archived_entry: entry,
            rollback_receipt: receipt,
        })
    }

    pub fn cold_qar_count(&self) -> usize {
        self.cold_qars.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qap_container::{
        QAP_FLAG_CBOR_LD_MANIFEST, QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
        QAP_FLAG_LIVE_VIBE_OVERLAY_READY, QapContainerWriter, QapEntrySectionKind,
    };
    use crate::qecp::QecpKeypair;

    fn build_signed_qap(kp: &QecpKeypair, qap_id: &str, version: &str, code: &str) -> Vec<u8> {
        let manifest =
            QapManifestDescriptor::new_compliant(qap_id, "Test App", version, "vibe/main.vibe");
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
            code.as_bytes().to_vec(),
        );
        writer
            .sign_and_seal(kp, "did:q42:person:timothy-holborn")
            .unwrap()
    }

    #[test]
    fn collect_blocks_execution_until_natural_person_activation_and_qar_rollback_works() {
        let kp = QecpKeypair::from_seed_pair([0x10; 32], [0x20; 32]).unwrap();
        let v1 = build_signed_qap(&kp, "poet-ext", "1.0.0", "let ver = 1;");
        let v2 = build_signed_qap(&kp, "poet-ext", "2.0.0", "let ver = 2;");

        let mut mgr = SanctuaryQuarantineManager::new();
        let staged = mgr.collect_qap("poet-ext", v1, 1000).unwrap();
        assert_eq!(staged.state, QapStagingState::CollectedUnactivated);
        assert!(staged.staging_uri.starts_with(QAP_COLLECTED_STAGING_URI));

        // collect != activate: execution is strictly denied while CollectedUnactivated!
        assert!(matches!(
            mgr.ensure_executable("poet-ext"),
            Err(BridgeError::QuarantinedUnactivated(_))
        ));

        // Activate v1 by natural person
        let act1 = mgr
            .activate_by_natural_person("poet-ext", "did:q42:person:alice", kp.public_key(), 1010)
            .unwrap();
        assert_eq!(act1.version_sequence, 1);
        assert!(act1.activation_receipt.verify_parity());
        assert!(act1.superseded_qar_bytes.is_none());
        assert_eq!(
            mgr.ensure_executable("poet-ext").unwrap().manifest.version,
            "1.0.0"
        );

        // Stage and activate v2 -> archives v1 into QAR\0 v1
        mgr.collect_qap("poet-ext", v2, 2000).unwrap();
        let act2 = mgr
            .activate_by_natural_person("poet-ext", "did:q42:person:alice", kp.public_key(), 2010)
            .unwrap();
        assert_eq!(act2.version_sequence, 2);
        let qar_bytes = act2.superseded_qar_bytes.expect("v1 archived to .qar");
        assert_eq!(
            mgr.ensure_executable("poet-ext").unwrap().manifest.version,
            "2.0.0"
        );

        // Tampered QAR payload AND tampered QAR TOC both fail closed
        let mut tampered_qar = qar_bytes.clone();
        tampered_qar[64] ^= 0x5A;
        assert!(matches!(
            mgr.rollback_from_qar("poet-ext", &tampered_qar, kp.public_key(), 2020),
            Err(BridgeError::QarRollbackFailed(_))
        ));
        let mut tampered_toc = qar_bytes.clone();
        let toc_off = u64::from_le_bytes(tampered_toc[16..24].try_into().unwrap()) as usize;
        tampered_toc[toc_off + 2] ^= 0x5A;
        assert!(matches!(
            mgr.rollback_from_qar("poet-ext", &tampered_toc, kp.public_key(), 2020),
            Err(BridgeError::QarRollbackFailed(_))
        ));

        // Valid QAR rollback restores v1
        let rb = mgr
            .rollback_from_qar("poet-ext", &qar_bytes, kp.public_key(), 2020)
            .unwrap();
        assert_eq!(rb.restored_version, "1.0.0");
        assert_eq!(rb.restored_version_sequence, 1);
        assert!(rb.rollback_receipt.verify_parity());
        assert_eq!(
            mgr.ensure_executable("poet-ext").unwrap().manifest.version,
            "1.0.0"
        );

        // Unsigned .qap and invalid principal DID fail closed on activation
        let mut unsigned_writer = QapContainerWriter::new(QAP_FLAG_L0_L6_HIERARCHY_DECLARED);
        unsigned_writer.add_entry(
            "manifest/qap.q42.yaml",
            QapEntrySectionKind::YamlLdQ42Manifest,
            QapManifestDescriptor::new_compliant(
                "unsigned-ext",
                "Unsigned",
                "1.0.0",
                "vibe/main.vibe",
            )
            .to_yaml_text()
            .into_bytes(),
        );
        let unsigned_bytes = unsigned_writer.seal().unwrap();
        mgr.collect_qap("unsigned-ext", unsigned_bytes, 3000)
            .unwrap();
        assert!(matches!(
            mgr.activate_by_natural_person(
                "unsigned-ext",
                "did:q42:person:alice",
                kp.public_key(),
                3010
            ),
            Err(BridgeError::QecpVerificationFailed(_))
        ));
        assert!(matches!(
            mgr.activate_by_natural_person("unsigned-ext", "not-a-did", kp.public_key(), 3010),
            Err(BridgeError::UnauthorizedCaller(_))
        ));
    }
}
