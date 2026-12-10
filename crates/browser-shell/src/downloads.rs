//! Streaming download manager with pause/resume/cancel, incremental SHA-256
//! integrity verification (`sha2`), dangerous-extension quarantine flagging,
//! and private-browsing separation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Unique download identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DownloadId(pub u64);

/// Lifecycle state of a browser download.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DownloadState {
    InProgress,
    Paused,
    Completed,
    Cancelled,
    Failed(String),
    Quarantined { reason: String },
}

/// Public snapshot of a tracked download item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadItem {
    pub id: DownloadId,
    pub url: String,
    pub filename: String,
    pub target_path: PathBuf,
    pub total_bytes: Option<u64>,
    pub received_bytes: u64,
    pub state: DownloadState,
    pub expected_sha256: Option<String>,
    pub actual_sha256: Option<String>,
    pub quarantined: bool,
    pub private_browsing: bool,
}

/// Errors emitted by `DownloadManager`.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum DownloadError {
    #[error("download {0:?} not found")]
    NotFound(DownloadId),
    #[error("invalid download state transition for {0:?}: {1}")]
    InvalidState(DownloadId, String),
}

struct DownloadEntry {
    item: DownloadItem,
    hasher: Sha256,
    buffer: Vec<u8>,
}

/// Manages active and completed downloads with SHA-256 verification and quarantine checks.
#[derive(Default)]
pub struct DownloadManager {
    next_id: u64,
    entries: BTreeMap<DownloadId, DownloadEntry>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start_download(
        &mut self,
        url: impl Into<String>,
        filename: impl Into<String>,
        target_path: PathBuf,
        total_bytes: Option<u64>,
        expected_sha256: Option<String>,
        private_browsing: bool,
    ) -> DownloadId {
        self.next_id = self.next_id.saturating_add(1);
        let id = DownloadId(self.next_id);
        let fname = filename.into();
        let quarantined = is_dangerous_filename(&fname);
        let item = DownloadItem {
            id,
            url: url.into(),
            filename: fname,
            target_path,
            total_bytes,
            received_bytes: 0,
            state: DownloadState::InProgress,
            expected_sha256: expected_sha256.map(|s| s.to_ascii_lowercase()),
            actual_sha256: None,
            quarantined,
            private_browsing,
        };
        self.entries.insert(
            id,
            DownloadEntry {
                item,
                hasher: Sha256::new(),
                buffer: Vec::new(),
            },
        );
        id
    }

    pub fn push_chunk(&mut self, id: DownloadId, chunk: &[u8]) -> Result<u64, DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        if entry.item.state != DownloadState::InProgress {
            return Err(DownloadError::InvalidState(
                id,
                format!("cannot receive chunk while state is {:?}", entry.item.state),
            ));
        }
        entry.hasher.update(chunk);
        entry.buffer.extend_from_slice(chunk);
        entry.item.received_bytes = entry.item.received_bytes.saturating_add(chunk.len() as u64);
        Ok(entry.item.received_bytes)
    }

    pub fn pause(&mut self, id: DownloadId) -> Result<(), DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        if entry.item.state != DownloadState::InProgress {
            return Err(DownloadError::InvalidState(
                id,
                "can only pause InProgress download".to_string(),
            ));
        }
        entry.item.state = DownloadState::Paused;
        Ok(())
    }

    pub fn resume(&mut self, id: DownloadId) -> Result<(), DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        if entry.item.state != DownloadState::Paused {
            return Err(DownloadError::InvalidState(
                id,
                "can only resume Paused download".to_string(),
            ));
        }
        entry.item.state = DownloadState::InProgress;
        Ok(())
    }

    pub fn cancel(&mut self, id: DownloadId) -> Result<(), DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        match entry.item.state {
            DownloadState::InProgress | DownloadState::Paused => {
                entry.item.state = DownloadState::Cancelled;
                entry.buffer.clear();
                Ok(())
            }
            _ => Err(DownloadError::InvalidState(
                id,
                "download already finished".to_string(),
            )),
        }
    }

    /// Finalizes the download, verifies `expected_sha256` if set, and flags dangerous
    /// executable/script extensions into `DownloadState::Quarantined`.
    pub fn finish(&mut self, id: DownloadId) -> Result<&DownloadItem, DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        if entry.item.state != DownloadState::InProgress {
            return Err(DownloadError::InvalidState(
                id,
                "can only finish InProgress download".to_string(),
            ));
        }
        let digest = entry.hasher.clone().finalize();
        let digest_hex = hex_encode(&digest);
        entry.item.actual_sha256 = Some(digest_hex.clone());

        if let Some(expected) = &entry.item.expected_sha256
            && expected != &digest_hex
        {
            entry.item.state = DownloadState::Failed(format!(
                "SHA-256 mismatch: expected {expected}, got {digest_hex}"
            ));
            entry.buffer.clear();
            return Ok(&entry.item);
        }

        if entry.item.quarantined {
            entry.item.state = DownloadState::Quarantined {
                reason: format!(
                    "dangerous executable/script file extension: {}",
                    entry.item.filename
                ),
            };
        } else {
            entry.item.state = DownloadState::Completed;
        }
        Ok(&entry.item)
    }

    /// Releases a quarantined download after explicit user confirmation.
    pub fn release_quarantine(&mut self, id: DownloadId) -> Result<(), DownloadError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(DownloadError::NotFound(id))?;
        if !matches!(entry.item.state, DownloadState::Quarantined { .. }) {
            return Err(DownloadError::InvalidState(
                id,
                "download is not quarantined".to_string(),
            ));
        }
        entry.item.quarantined = false;
        entry.item.state = DownloadState::Completed;
        Ok(())
    }

    pub fn get(&self, id: DownloadId) -> Option<&DownloadItem> {
        self.entries.get(&id).map(|e| &e.item)
    }

    pub fn downloaded_bytes(&self, id: DownloadId) -> Option<&[u8]> {
        self.entries.get(&id).map(|e| e.buffer.as_slice())
    }

    pub fn list_public_downloads(&self) -> Vec<&DownloadItem> {
        self.entries
            .values()
            .filter(|e| !e.item.private_browsing)
            .map(|e| &e.item)
            .collect()
    }

    /// Drops all private-browsing download records and buffers on private session exit.
    pub fn purge_private_downloads(&mut self) {
        self.entries.retain(|_, e| !e.item.private_browsing);
    }
}

pub fn is_dangerous_filename(filename: &str) -> bool {
    let ext = Path::new(filename)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    matches!(
        ext.as_deref(),
        Some(
            "exe"
                | "msi"
                | "bat"
                | "cmd"
                | "ps1"
                | "vbs"
                | "vbe"
                | "js"
                | "jse"
                | "scr"
                | "dll"
                | "sh"
                | "com"
                | "pif"
        )
    )
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_pause_resume_cancel_sha256_and_quarantine() {
        let mut mgr = DownloadManager::new();

        // 1. Valid SHA-256 download with pause/resume
        let payload = b"clean-room-browser-payload";
        let expected_hex = hex_encode(&Sha256::digest(payload));
        let d1 = mgr.start_download(
            "https://example.org/app.tar.zst",
            "app.tar.zst",
            PathBuf::from("/downloads/app.tar.zst"),
            Some(payload.len() as u64),
            Some(expected_hex.clone()),
            false,
        );
        mgr.push_chunk(d1, &payload[..10]).unwrap();
        mgr.pause(d1).unwrap();
        assert!(mgr.push_chunk(d1, b"x").is_err());
        mgr.resume(d1).unwrap();
        mgr.push_chunk(d1, &payload[10..]).unwrap();
        let item1 = mgr.finish(d1).unwrap().clone();
        assert_eq!(item1.state, DownloadState::Completed);
        assert_eq!(item1.actual_sha256.as_deref(), Some(expected_hex.as_str()));
        assert!(!item1.quarantined);

        // 2. Tampered SHA-256 fails closed
        let d2 = mgr.start_download(
            "https://example.org/tampered.bin",
            "tampered.bin",
            PathBuf::from("/downloads/tampered.bin"),
            None,
            Some("0".repeat(64)),
            false,
        );
        mgr.push_chunk(d2, b"corrupt").unwrap();
        let item2 = mgr.finish(d2).unwrap();
        assert!(matches!(item2.state, DownloadState::Failed(_)));

        // 3. Dangerous extension is quarantined until explicit release
        let d3 = mgr.start_download(
            "https://example.org/setup.exe",
            "setup.exe",
            PathBuf::from("/downloads/setup.exe"),
            None,
            None,
            false,
        );
        mgr.push_chunk(d3, b"MZ").unwrap();
        assert!(matches!(
            mgr.finish(d3).unwrap().state,
            DownloadState::Quarantined { .. }
        ));
        mgr.release_quarantine(d3).unwrap();
        assert_eq!(mgr.get(d3).unwrap().state, DownloadState::Completed);

        // 4. Cancelled + private download purge
        let d4 = mgr.start_download(
            "https://private.example/secret.pdf",
            "secret.pdf",
            PathBuf::from("/downloads/secret.pdf"),
            None,
            None,
            true,
        );
        assert_eq!(mgr.list_public_downloads().len(), 3);
        mgr.cancel(d4).unwrap();
        assert_eq!(mgr.get(d4).unwrap().state, DownloadState::Cancelled);
        mgr.purge_private_downloads();
        assert!(mgr.get(d4).is_none());
    }
}
