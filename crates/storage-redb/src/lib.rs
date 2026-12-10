#![forbid(unsafe_code)]

//! Clean-room origin- and private-browsing-partitioned storage engine (`redb` 5.0.1).
//!
//! Implements:
//! - `host_capabilities::net_storage::StorageCapability` (`IndexedDb`, `LocalStorage`, `CacheApi`, `Opfs`)
//!   with `redb::backends::InMemoryBackend` isolation for `private_browsing == true` and origin/localStorage quotas.
//! - W3C IndexedDB engine (key ordering, `IDBKeyRange`, unique/multiEntry indexes, ACID commit/abort, `databases()`).
//! - Sanctuary `.q42` v3 / `.qar` (`QAR\0` v1) archival bridge (`NQuin48` parity, 64-byte alignment, `SanctuaryArchiveSink`).

pub mod idb;
pub mod partition;
pub mod sanctuary;

pub use idb::{
    IdbDatabaseInfo, IdbEngine, IdbError, IdbIndexSpec, IdbKey, IdbKeyRange, IdbTransaction,
    IdbTransactionMode,
};
pub use partition::{
    DEFAULT_ORIGIN_QUOTA_BYTES, LOCAL_STORAGE_QUOTA_BYTES, RedbStorageService, StorageQuotaConfig,
};
pub use sanctuary::{
    NQuin48, PreservedEvidentiaryTimestamps, Q42_VOLUME_MAGIC, Q42_VOLUME_VERSION_V3,
    Q42BlockDescriptorV3, Q42VolumeHeaderV3, QAR_ENTRY_ALIGN, QAR_HEADER_LEN, QAR_MAGIC,
    QAR_VERSION, QarArchiveEntry, SanctuaryArchiveSink, SanctuaryVolumeBridge, q_hash_u64,
};

#[cfg(test)]
mod tests;
