use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Magic bytes for the `.qar` (`QAR\0` v1) Evidentiary & Bitemporal Cold-Storage Archive.
pub const QAR_MAGIC: [u8; 4] = *b"QAR\0";
/// Current `.qar` container version.
pub const QAR_VERSION: u16 = 1;
/// 64-byte page alignment for `.qar` and `.q42` archival entries.
pub const QAR_ENTRY_ALIGN: usize = 64;
/// Fixed header size for `.qar` containers.
pub const QAR_HEADER_LEN: usize = 64;

/// Magic bytes for `.q42` v3 unified volume manifests (`Q42VOL\0\0`).
pub const Q42_VOLUME_MAGIC: [u8; 8] = *b"Q42VOL\0\0";
/// Current `.q42` volume descriptor version (`v3`).
pub const Q42_VOLUME_VERSION_V3: u16 = 3;

/// 48-byte 6-column `NQuin48` topological quad with Hamming parity verification for the 42 MiB Prolog Sentinel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NQuin48 {
    pub subject: u64,
    pub predicate: u64,
    pub object: u64,
    pub graph_context: u64,
    pub temporal_epoch: u64,
    pub parity_and_flags: u64,
}

const _: () = assert!(std::mem::size_of::<NQuin48>() == 48);

impl NQuin48 {
    pub fn new(
        subject: u64,
        predicate: u64,
        object: u64,
        graph_context: u64,
        temporal_epoch: u64,
    ) -> Self {
        let parity_and_flags = (subject
            ^ predicate.rotate_left(13)
            ^ object.rotate_left(27)
            ^ graph_context.rotate_left(41)
            ^ temporal_epoch.rotate_left(53))
            | 0x4200_0000_0000_0000;
        Self {
            subject,
            predicate,
            object,
            graph_context,
            temporal_epoch,
            parity_and_flags,
        }
    }

    pub fn verify_parity(&self) -> bool {
        let expected = (self.subject
            ^ self.predicate.rotate_left(13)
            ^ self.object.rotate_left(27)
            ^ self.graph_context.rotate_left(41)
            ^ self.temporal_epoch.rotate_left(53))
            | 0x4200_0000_0000_0000;
        self.parity_and_flags == expected
    }

    pub fn to_le_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..8].copy_from_slice(&self.subject.to_le_bytes());
        out[8..16].copy_from_slice(&self.predicate.to_le_bytes());
        out[16..24].copy_from_slice(&self.object.to_le_bytes());
        out[24..32].copy_from_slice(&self.graph_context.to_le_bytes());
        out[32..40].copy_from_slice(&self.temporal_epoch.to_le_bytes());
        out[40..48].copy_from_slice(&self.parity_and_flags.to_le_bytes());
        out
    }

    pub fn from_le_bytes(src: &[u8; 48]) -> Result<Self, String> {
        let q = Self {
            subject: u64::from_le_bytes(src[0..8].try_into().unwrap()),
            predicate: u64::from_le_bytes(src[8..16].try_into().unwrap()),
            object: u64::from_le_bytes(src[16..24].try_into().unwrap()),
            graph_context: u64::from_le_bytes(src[24..32].try_into().unwrap()),
            temporal_epoch: u64::from_le_bytes(src[32..40].try_into().unwrap()),
            parity_and_flags: u64::from_le_bytes(src[40..48].try_into().unwrap()),
        };
        if !q.verify_parity() {
            return Err("NQuin48 Hamming parity verification failed".to_string());
        }
        Ok(q)
    }
}

/// Deterministic FNV-1a + SplitMix64 hash matching `qap-format-core::q_hash_u64`.
pub fn q_hash_u64(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^ (h >> 31)
}

/// `.q42` v3 block descriptor inside a unified `.q42` volume header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Q42BlockDescriptorV3 {
    pub locator: String,
    pub byte_length: u64,
    pub first_object_hash: u64,
    pub last_object_hash: u64,
    pub quin_count: u64,
    pub sha256: [u8; 32],
}

/// `.q42` v3 unified volume snapshot header + `NQuin48` index table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Q42VolumeHeaderV3 {
    pub magic: [u8; 8],
    pub version: u16,
    pub generation: u64,
    pub blocks: Vec<Q42BlockDescriptorV3>,
    pub index_quins: Vec<NQuin48>,
}

impl Q42VolumeHeaderV3 {
    pub fn new(generation: u64) -> Self {
        Self {
            magic: Q42_VOLUME_MAGIC,
            version: Q42_VOLUME_VERSION_V3,
            generation,
            blocks: Vec::new(),
            index_quins: Vec::new(),
        }
    }

    pub fn add_block(&mut self, locator: impl Into<String>, payload: &[u8], epoch: u64) {
        let loc = locator.into();
        let digest = sha256_bytes(payload);
        let obj_hash = q_hash_u64(&loc);
        let quin = NQuin48::new(
            obj_hash,
            q_hash_u64("qualia:q42:block"),
            u64::from_le_bytes(digest[0..8].try_into().unwrap()),
            q_hash_u64("sanctuary://volume/q42-v3"),
            epoch,
        );
        self.blocks.push(Q42BlockDescriptorV3 {
            locator: loc,
            byte_length: payload.len() as u64,
            first_object_hash: obj_hash,
            last_object_hash: obj_hash,
            quin_count: 1,
            sha256: digest,
        });
        self.index_quins.push(quin);
    }

    pub fn encode_cbor(&self) -> Result<Vec<u8>, String> {
        if self.magic != Q42_VOLUME_MAGIC || self.version != Q42_VOLUME_VERSION_V3 {
            return Err("invalid .q42 v3 header".to_string());
        }
        for q in &self.index_quins {
            if !q.verify_parity() {
                return Err("NQuin48 parity failure before .q42 encode".to_string());
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(&Q42_VOLUME_MAGIC);
        out.extend_from_slice(&Q42_VOLUME_VERSION_V3.to_le_bytes());
        ciborium::into_writer(self, &mut out)
            .map_err(|e| format!("ciborium encode failed: {e}"))?;
        Ok(out)
    }

    pub fn decode_and_verify(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 10 || bytes[0..8] != Q42_VOLUME_MAGIC {
            return Err("invalid Q42VOL magic".to_string());
        }
        let ver = u16::from_le_bytes([bytes[8], bytes[9]]);
        if ver != Q42_VOLUME_VERSION_V3 {
            return Err(format!("unsupported .q42 version {ver}"));
        }
        let hdr: Self = ciborium::from_reader(&bytes[10..])
            .map_err(|e| format!("ciborium decode failed: {e}"))?;
        if hdr.magic != Q42_VOLUME_MAGIC || hdr.version != Q42_VOLUME_VERSION_V3 {
            return Err("corrupt .q42 v3 header fields".to_string());
        }
        for q in &hdr.index_quins {
            if !q.verify_parity() {
                return Err("NQuin48 parity mismatch in .q42 volume".to_string());
            }
        }
        Ok(hdr)
    }
}

/// Preserved evidentiary timestamps across the 4 temporal axes (*Evidence Act* compliance).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreservedEvidentiaryTimestamps {
    pub original_created_at_unix: u64,
    pub original_modified_at_unix: u64,
    pub sanctuary_ingested_at_unix: u64,
    pub archived_superseded_at_unix: u64,
}

impl PreservedEvidentiaryTimestamps {
    pub fn validate_chronology(&self) -> Result<(), String> {
        if self.original_created_at_unix == 0
            || self.original_modified_at_unix == 0
            || self.sanctuary_ingested_at_unix == 0
            || self.archived_superseded_at_unix == 0
        {
            return Err("all 4 evidentiary timestamps must be non-zero".to_string());
        }
        if self.original_modified_at_unix < self.original_created_at_unix {
            return Err("original_modified_at_unix precedes original_created_at_unix".to_string());
        }
        if self.archived_superseded_at_unix < self.sanctuary_ingested_at_unix {
            return Err(
                "archived_superseded_at_unix precedes sanctuary_ingested_at_unix".to_string(),
            );
        }
        Ok(())
    }
}

/// 64-byte-aligned evidentiary entry inside a `QAR\0` v1 snapshot container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QarArchiveEntry {
    pub archive_entry_id: String,
    pub logical_artifact_uri: String,
    pub version_sequence: u32,
    pub offset: u64,
    pub length: u64,
    pub payload_digest_hex: String,
    pub cumulative_custody_chain_hash_hex: String,
    pub timestamps: PreservedEvidentiaryTimestamps,
    pub custodian_did: String,
    pub lineage_quin: NQuin48,
}

/// Clean trait boundary allowing `qap-format-core` or custom Sanctuary cold-storage sinks to
/// consume sealed `QAR\0` v1 / `.q42` v3 snapshots without forcing `ed25519-dalek 2.2` into
/// default builds prior to `ATP-8-0`.
pub trait SanctuaryArchiveSink {
    fn write_qar_snapshot(&mut self, container_bytes: &[u8]) -> Result<(), String>;
    fn write_q42_volume(&mut self, volume_bytes: &[u8]) -> Result<(), String>;
}

/// In-memory / byte-buffer bridge sealing `.qar` (`QAR\0` v1) 64-byte aligned containers
/// and `.q42` v3 volume manifests with `NQuin48` Hamming parity verification.
#[derive(Default)]
pub struct SanctuaryVolumeBridge {
    pending_entries: Vec<PendingQarEntry>,
}

struct PendingQarEntry {
    archive_entry_id: String,
    logical_artifact_uri: String,
    version_sequence: u32,
    payload: Vec<u8>,
    timestamps: PreservedEvidentiaryTimestamps,
    custodian_did: String,
}

impl SanctuaryVolumeBridge {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_qar_entry(
        &mut self,
        archive_entry_id: impl Into<String>,
        logical_artifact_uri: impl Into<String>,
        version_sequence: u32,
        payload: Vec<u8>,
        timestamps: PreservedEvidentiaryTimestamps,
        custodian_did: impl Into<String>,
    ) -> Result<(), String> {
        timestamps.validate_chronology()?;
        self.pending_entries.push(PendingQarEntry {
            archive_entry_id: archive_entry_id.into(),
            logical_artifact_uri: logical_artifact_uri.into(),
            version_sequence,
            payload,
            timestamps,
            custodian_did: custodian_did.into(),
        });
        Ok(())
    }

    /// Seals a 64-byte page-aligned `QAR\0` v1 binary container.
    pub fn seal_qar(&self) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; QAR_HEADER_LEN];
        let mut entries = Vec::with_capacity(self.pending_entries.len());
        let mut prev_chain: Option<String> = None;

        for item in &self.pending_entries {
            align_to(&mut buf, QAR_ENTRY_ALIGN);
            let offset = buf.len() as u64;
            let length = item.payload.len() as u64;
            buf.extend_from_slice(&item.payload);

            let digest = sha256_bytes(&item.payload);
            let digest_hex = hex_encode(&digest);
            let chain_hash = compute_custody_chain_hash(
                prev_chain.as_deref(),
                &item.logical_artifact_uri,
                item.version_sequence,
                &digest_hex,
                &item.timestamps,
                &item.custodian_did,
            );
            prev_chain = Some(chain_hash.clone());

            let lineage_quin = NQuin48::new(
                q_hash_u64(&item.logical_artifact_uri),
                q_hash_u64("qualia:qar:archived_version"),
                q_hash_u64(&digest_hex),
                q_hash_u64(&item.custodian_did),
                item.timestamps.archived_superseded_at_unix,
            );

            entries.push(QarArchiveEntry {
                archive_entry_id: item.archive_entry_id.clone(),
                logical_artifact_uri: item.logical_artifact_uri.clone(),
                version_sequence: item.version_sequence,
                offset,
                length,
                payload_digest_hex: digest_hex,
                cumulative_custody_chain_hash_hex: chain_hash,
                timestamps: item.timestamps,
                custodian_did: item.custodian_did.clone(),
                lineage_quin,
            });
        }

        align_to(&mut buf, QAR_ENTRY_ALIGN);
        let toc_offset = buf.len() as u64;
        let mut toc_bytes = Vec::new();
        ciborium::into_writer(&entries, &mut toc_bytes)
            .map_err(|e| format!("QAR TOC encode failed: {e}"))?;
        let toc_len = toc_bytes.len() as u64;
        buf.extend_from_slice(&toc_bytes);
        align_to(&mut buf, QAR_ENTRY_ALIGN);

        // Header layout (64 bytes):
        // [0..4]   magic = b"QAR\0"
        // [4..6]   version = 1u16 LE
        // [6..8]   flags = 0u16 LE
        // [8..16]  entry_count u64 LE
        // [16..24] toc_offset u64 LE
        // [24..32] toc_len u64 LE
        // [32..64] SHA-256 of TOC bytes
        let toc_digest = sha256_bytes(&toc_bytes);
        buf[0..4].copy_from_slice(&QAR_MAGIC);
        buf[4..6].copy_from_slice(&QAR_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&0u16.to_le_bytes());
        buf[8..16].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        buf[16..24].copy_from_slice(&toc_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&toc_len.to_le_bytes());
        buf[32..64].copy_from_slice(&toc_digest);
        Ok(buf)
    }

    /// Reads, verifies 64-byte alignment, payload SHA-256 digests, cumulative custody chain,
    /// chronology, and `NQuin48` Hamming parity of a sealed `QAR\0` v1 container.
    pub fn verify_and_read_qar(raw: &[u8]) -> Result<Vec<(QarArchiveEntry, Vec<u8>)>, String> {
        if raw.len() < QAR_HEADER_LEN || raw[0..4] != QAR_MAGIC {
            return Err("invalid QAR magic or truncated header".to_string());
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if version != QAR_VERSION {
            return Err(format!("unsupported QAR version {version}"));
        }
        let entry_count = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let toc_offset = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
        let toc_len = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
        if !toc_offset.is_multiple_of(QAR_ENTRY_ALIGN) || toc_offset + toc_len > raw.len() {
            return Err("QAR TOC out of bounds or unaligned".to_string());
        }
        let toc_bytes = &raw[toc_offset..toc_offset + toc_len];
        if sha256_bytes(toc_bytes) != raw[32..64] {
            return Err("QAR TOC SHA-256 mismatch".to_string());
        }
        let entries: Vec<QarArchiveEntry> =
            ciborium::from_reader(toc_bytes).map_err(|e| format!("QAR TOC decode failed: {e}"))?;
        if entries.len() != entry_count {
            return Err("QAR TOC entry count mismatch".to_string());
        }

        let mut prev_chain: Option<String> = None;
        let mut recalled = Vec::with_capacity(entries.len());
        for entry in entries {
            if !entry.offset.is_multiple_of(QAR_ENTRY_ALIGN as u64) {
                return Err("QAR payload offset is not 64-byte aligned".to_string());
            }
            let start = entry.offset as usize;
            let end = start + (entry.length as usize);
            if end > toc_offset {
                return Err("QAR payload out of bounds".to_string());
            }
            entry.timestamps.validate_chronology()?;
            if !entry.lineage_quin.verify_parity() {
                return Err("QAR NQuin48 Hamming parity mismatch".to_string());
            }
            let payload = raw[start..end].to_vec();
            let digest_hex = hex_encode(&sha256_bytes(&payload));
            if digest_hex != entry.payload_digest_hex {
                return Err("QAR payload digest mismatch".to_string());
            }
            let expected_chain = compute_custody_chain_hash(
                prev_chain.as_deref(),
                &entry.logical_artifact_uri,
                entry.version_sequence,
                &digest_hex,
                &entry.timestamps,
                &entry.custodian_did,
            );
            if expected_chain != entry.cumulative_custody_chain_hash_hex {
                return Err("QAR custody chain hash mismatch".to_string());
            }
            prev_chain = Some(expected_chain);
            recalled.push((entry, payload));
        }
        Ok(recalled)
    }

    pub fn flush_to_sink<S: SanctuaryArchiveSink>(
        &self,
        sink: &mut S,
        q42_volume: &Q42VolumeHeaderV3,
    ) -> Result<(), String> {
        let qar_bytes = self.seal_qar()?;
        let q42_bytes = q42_volume.encode_cbor()?;
        sink.write_qar_snapshot(&qar_bytes)?;
        sink.write_q42_volume(&q42_bytes)?;
        Ok(())
    }
}

fn align_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn compute_custody_chain_hash(
    prev_chain_hash_hex: Option<&str>,
    logical_artifact_uri: &str,
    version_sequence: u32,
    payload_digest_hex: &str,
    timestamps: &PreservedEvidentiaryTimestamps,
    custodian_did: &str,
) -> String {
    let material = format!(
        "QAR_CHAIN_V1|prev={}|uri={}|seq={}|digest={}|c={}|m={}|i={}|a={}|custodian={}",
        prev_chain_hash_hex.unwrap_or("GENESIS"),
        logical_artifact_uri,
        version_sequence,
        payload_digest_hex,
        timestamps.original_created_at_unix,
        timestamps.original_modified_at_unix,
        timestamps.sanctuary_ingested_at_unix,
        timestamps.archived_superseded_at_unix,
        custodian_did
    );
    hex_encode(&sha256_bytes(material.as_bytes()))
}
