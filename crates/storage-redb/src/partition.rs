use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{StorageAreaKind, StorageCapability};
use redb::backends::InMemoryBackend;
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Default per-origin total storage quota (50 MiB).
pub const DEFAULT_ORIGIN_QUOTA_BYTES: usize = 50 * 1024 * 1024;
/// W3C `localStorage` per-origin budget (5 MiB in UTF-16 bytes).
pub const LOCAL_STORAGE_QUOTA_BYTES: usize = 5 * 1024 * 1024;

const KV_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("kv_partition_v1");
const META_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("kv_usage_meta_v1");

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct OriginQuotaLedger {
    total_bytes: usize,
    local_storage_utf16_bytes: usize,
}

/// Configuration for `RedbStorageService`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageQuotaConfig {
    pub origin_quota_bytes: usize,
    pub local_storage_quota_bytes: usize,
}

impl Default for StorageQuotaConfig {
    fn default() -> Self {
        Self {
            origin_quota_bytes: DEFAULT_ORIGIN_QUOTA_BYTES,
            local_storage_quota_bytes: LOCAL_STORAGE_QUOTA_BYTES,
        }
    }
}

/// Origin- and private-browsing-partitioned storage service backed by `redb` 5.0.1.
///
/// - Persistent (`private_browsing == false`) uses a file-backed `redb::Database` (or
///   injected persistent `redb::Database`) and never shares state with private partitions.
/// - Private (`private_browsing == true`) routes strictly to `redb::backends::InMemoryBackend`
///   with zero disk writes, wiped on `clear_partition` or drop.
pub struct RedbStorageService {
    persistent_db: Database,
    ephemeral_db: Database,
    quota_config: StorageQuotaConfig,
    usage_cache: BTreeMap<(String, bool), OriginQuotaLedger>,
}

impl RedbStorageService {
    /// Opens or creates a persistent file-backed `redb` database at `path` alongside an
    /// isolated `InMemoryBackend` for `private_browsing == true`.
    pub fn open(
        path: impl AsRef<Path>,
        quota_config: StorageQuotaConfig,
    ) -> Result<Self, CapabilityError> {
        let persistent_db = Database::create(path.as_ref())
            .map_err(|e| CapabilityError::Operation(format!("redb persistent open failed: {e}")))?;
        let ephemeral_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| CapabilityError::Operation(format!("redb in-memory init failed: {e}")))?;

        let mut svc = Self {
            persistent_db,
            ephemeral_db,
            quota_config,
            usage_cache: BTreeMap::new(),
        };
        svc.init_tables()?;
        Ok(svc)
    }

    /// Creates a completely in-memory instance (both persistent and private partitions
    /// backed by separate `InMemoryBackend`s; useful for hermetic testing).
    pub fn in_memory(quota_config: StorageQuotaConfig) -> Result<Self, CapabilityError> {
        let persistent_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| {
                CapabilityError::Operation(format!("redb persistent mem init failed: {e}"))
            })?;
        let ephemeral_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| {
                CapabilityError::Operation(format!("redb ephemeral mem init failed: {e}"))
            })?;
        let mut svc = Self {
            persistent_db,
            ephemeral_db,
            quota_config,
            usage_cache: BTreeMap::new(),
        };
        svc.init_tables()?;
        Ok(svc)
    }

    fn init_tables(&mut self) -> Result<(), CapabilityError> {
        for db in [&self.persistent_db, &self.ephemeral_db] {
            let txn = db
                .begin_write()
                .map_err(|e| CapabilityError::Operation(format!("redb begin_write failed: {e}")))?;
            {
                let _ = txn.open_table(KV_TABLE).map_err(|e| {
                    CapabilityError::Operation(format!("redb open_table failed: {e}"))
                })?;
                let _ = txn.open_table(META_TABLE).map_err(|e| {
                    CapabilityError::Operation(format!("redb open_table failed: {e}"))
                })?;
            }
            txn.commit()
                .map_err(|e| CapabilityError::Operation(format!("redb commit failed: {e}")))?;
        }
        Ok(())
    }

    pub fn quota_config(&self) -> &StorageQuotaConfig {
        &self.quota_config
    }

    /// Returns current tracked byte usage for `(origin, private_browsing)`.
    pub fn origin_usage_bytes(
        &self,
        origin: &str,
        private_browsing: bool,
    ) -> Result<usize, CapabilityError> {
        validate_origin(origin)?;
        Ok(self
            .usage_cache
            .get(&(origin.to_string(), private_browsing))
            .map(|l| l.total_bytes)
            .unwrap_or(0))
    }

    /// Enumerates all keys stored in a specific `(origin, private_browsing, area)` partition.
    pub fn list_keys(
        &self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
    ) -> Result<Vec<String>, CapabilityError> {
        validate_origin(origin)?;
        let prefix = partition_prefix(origin, area);
        let db = self.db_for(private_browsing);
        let txn = db
            .begin_read()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_read failed: {e}")))?;
        let table = txn
            .open_table(KV_TABLE)
            .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
        let mut keys = Vec::new();
        for entry in table
            .range(prefix.as_str()..)
            .map_err(|e| CapabilityError::Operation(format!("redb range failed: {e}")))?
        {
            let (k, _) =
                entry.map_err(|e| CapabilityError::Operation(format!("redb entry failed: {e}")))?;
            let k_str = k.value();
            if let Some(user_key) = k_str.strip_prefix(&prefix) {
                keys.push(user_key.to_string());
            } else {
                break;
            }
        }
        Ok(keys)
    }

    fn db_for(&self, private_browsing: bool) -> &Database {
        if private_browsing {
            &self.ephemeral_db
        } else {
            &self.persistent_db
        }
    }

    fn db_for_mut(&mut self, private_browsing: bool) -> &Database {
        if private_browsing {
            &self.ephemeral_db
        } else {
            &self.persistent_db
        }
    }

    fn load_ledger(
        &self,
        origin: &str,
        private_browsing: bool,
    ) -> Result<OriginQuotaLedger, CapabilityError> {
        if let Some(cached) = self
            .usage_cache
            .get(&(origin.to_string(), private_browsing))
        {
            return Ok(cached.clone());
        }
        let db = self.db_for(private_browsing);
        let txn = db
            .begin_read()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_read failed: {e}")))?;
        let table = txn
            .open_table(META_TABLE)
            .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
        if let Some(guard) = table
            .get(origin)
            .map_err(|e| CapabilityError::Operation(format!("redb get failed: {e}")))?
        {
            let ledger: OriginQuotaLedger = serde_json::from_slice(guard.value())
                .map_err(|e| CapabilityError::Operation(format!("corrupt quota ledger: {e}")))?;
            Ok(ledger)
        } else {
            Ok(OriginQuotaLedger::default())
        }
    }
}

impl StorageCapability for RedbStorageService {
    fn get_item(
        &self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError> {
        validate_origin(origin)?;
        let composite = composite_key(origin, area, key);
        let db = self.db_for(private_browsing);
        let txn = db
            .begin_read()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_read failed: {e}")))?;
        let table = txn
            .open_table(KV_TABLE)
            .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
        let val = table
            .get(composite.as_str())
            .map_err(|e| CapabilityError::Operation(format!("redb get failed: {e}")))?
            .map(|guard| guard.value().to_vec());
        Ok(val)
    }

    fn set_item(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError> {
        validate_origin(origin)?;
        let composite = composite_key(origin, area, key);
        let mut ledger = self.load_ledger(origin, private_browsing)?;

        let db = self.db_for_mut(private_browsing);
        let txn = db
            .begin_write()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_write failed: {e}")))?;

        let old_len = {
            let table = txn
                .open_table(KV_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let existing = table
                .get(composite.as_str())
                .map_err(|e| CapabilityError::Operation(format!("redb get failed: {e}")))?;
            existing.map(|g| g.value().len())
        };

        let old_entry_bytes = old_len.map(|l| key.len().saturating_add(l)).unwrap_or(0);
        let new_entry_bytes = key.len().saturating_add(value.len());

        let new_total = ledger
            .total_bytes
            .saturating_sub(old_entry_bytes)
            .saturating_add(new_entry_bytes);
        if new_total > self.quota_config.origin_quota_bytes {
            return Err(CapabilityError::TooLarge);
        }

        if area == StorageAreaKind::LocalStorage {
            let old_utf16 = old_len
                .map(|l| utf16_byte_cost(key.as_bytes()) + utf16_slice_cost_bytes(l))
                .unwrap_or(0);
            let new_utf16 = utf16_byte_cost(key.as_bytes()) + utf16_byte_cost(value);
            let next_ls = ledger
                .local_storage_utf16_bytes
                .saturating_sub(old_utf16)
                .saturating_add(new_utf16);
            if next_ls > self.quota_config.local_storage_quota_bytes {
                return Err(CapabilityError::TooLarge);
            }
            ledger.local_storage_utf16_bytes = next_ls;
        }
        ledger.total_bytes = new_total;

        {
            let mut table = txn
                .open_table(KV_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            table
                .insert(composite.as_str(), value)
                .map_err(|e| CapabilityError::Operation(format!("redb insert failed: {e}")))?;
        }
        {
            let mut meta = txn
                .open_table(META_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let encoded = serde_json::to_vec(&ledger)
                .map_err(|e| CapabilityError::Operation(format!("ledger encode failed: {e}")))?;
            meta.insert(origin, encoded.as_slice())
                .map_err(|e| CapabilityError::Operation(format!("redb meta insert failed: {e}")))?;
        }
        txn.commit()
            .map_err(|e| CapabilityError::Operation(format!("redb commit failed: {e}")))?;

        self.usage_cache
            .insert((origin.to_string(), private_browsing), ledger);
        Ok(())
    }

    fn remove_item(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError> {
        validate_origin(origin)?;
        let composite = composite_key(origin, area, key);
        let mut ledger = self.load_ledger(origin, private_browsing)?;

        let db = self.db_for_mut(private_browsing);
        let txn = db
            .begin_write()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_write failed: {e}")))?;

        let removed_len = {
            let mut table = txn
                .open_table(KV_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let old = table
                .remove(composite.as_str())
                .map_err(|e| CapabilityError::Operation(format!("redb remove failed: {e}")))?;
            old.map(|g| g.value().len())
        };

        if let Some(val_len) = removed_len {
            ledger.total_bytes = ledger
                .total_bytes
                .saturating_sub(key.len().saturating_add(val_len));
            if area == StorageAreaKind::LocalStorage {
                let ls_cost = utf16_byte_cost(key.as_bytes()) + utf16_slice_cost_bytes(val_len);
                ledger.local_storage_utf16_bytes =
                    ledger.local_storage_utf16_bytes.saturating_sub(ls_cost);
            }
            let mut meta = txn
                .open_table(META_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let encoded = serde_json::to_vec(&ledger)
                .map_err(|e| CapabilityError::Operation(format!("ledger encode failed: {e}")))?;
            meta.insert(origin, encoded.as_slice())
                .map_err(|e| CapabilityError::Operation(format!("redb meta insert failed: {e}")))?;
        }

        txn.commit()
            .map_err(|e| CapabilityError::Operation(format!("redb commit failed: {e}")))?;
        self.usage_cache
            .insert((origin.to_string(), private_browsing), ledger);
        Ok(())
    }

    fn clear_partition(
        &mut self,
        origin: &str,
        private_browsing: bool,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError> {
        validate_origin(origin)?;
        let prefix = partition_prefix(origin, area);
        let mut ledger = self.load_ledger(origin, private_browsing)?;

        let db = self.db_for_mut(private_browsing);
        let txn = db
            .begin_write()
            .map_err(|e| CapabilityError::Operation(format!("redb begin_write failed: {e}")))?;

        let keys_to_remove: Vec<(String, usize)> = {
            let table = txn
                .open_table(KV_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let mut found = Vec::new();
            for entry in table
                .range(prefix.as_str()..)
                .map_err(|e| CapabilityError::Operation(format!("redb range failed: {e}")))?
            {
                let (k, v) = entry
                    .map_err(|e| CapabilityError::Operation(format!("redb entry failed: {e}")))?;
                if let Some(user_key) = k.value().strip_prefix(&prefix) {
                    found.push((k.value().to_string(), user_key.len() + v.value().len()));
                } else {
                    break;
                }
            }
            found
        };

        {
            let mut table = txn
                .open_table(KV_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            for (full_key, byte_len) in &keys_to_remove {
                table
                    .remove(full_key.as_str())
                    .map_err(|e| CapabilityError::Operation(format!("redb remove failed: {e}")))?;
                ledger.total_bytes = ledger.total_bytes.saturating_sub(*byte_len);
            }
        }
        if area == StorageAreaKind::LocalStorage {
            ledger.local_storage_utf16_bytes = 0;
        }
        {
            let mut meta = txn
                .open_table(META_TABLE)
                .map_err(|e| CapabilityError::Operation(format!("redb open_table failed: {e}")))?;
            let encoded = serde_json::to_vec(&ledger)
                .map_err(|e| CapabilityError::Operation(format!("ledger encode failed: {e}")))?;
            meta.insert(origin, encoded.as_slice())
                .map_err(|e| CapabilityError::Operation(format!("redb meta insert failed: {e}")))?;
        }
        txn.commit()
            .map_err(|e| CapabilityError::Operation(format!("redb commit failed: {e}")))?;
        self.usage_cache
            .insert((origin.to_string(), private_browsing), ledger);
        Ok(())
    }
}

fn validate_origin(origin: &str) -> Result<(), CapabilityError> {
    if origin.is_empty() || origin.contains('\0') {
        return Err(CapabilityError::InvalidContext);
    }
    Ok(())
}

fn area_tag(area: StorageAreaKind) -> &'static str {
    match area {
        StorageAreaKind::IndexedDb => "idb",
        StorageAreaKind::LocalStorage => "ls",
        StorageAreaKind::CacheApi => "cache",
        StorageAreaKind::Opfs => "opfs",
    }
}

fn partition_prefix(origin: &str, area: StorageAreaKind) -> String {
    format!("{origin}\x1f{}\x1f", area_tag(area))
}

fn composite_key(origin: &str, area: StorageAreaKind, key: &str) -> String {
    format!("{origin}\x1f{}\x1f{key}", area_tag(area))
}

fn utf16_byte_cost(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.encode_utf16().count().saturating_mul(2),
        Err(_) => bytes.len(),
    }
}

fn utf16_slice_cost_bytes(len: usize) -> usize {
    len
}
