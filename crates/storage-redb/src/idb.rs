use redb::backends::InMemoryBackend;
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use thiserror::Error;

const IDB_CATALOG_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("idb_catalog_v1");
const IDB_STORE_DATA_TABLE: TableDefinition<&str, &[u8]> =
    TableDefinition::new("idb_store_data_v1");

/// W3C IndexedDB error surface.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum IdbError {
    #[error("DataError: {0}")]
    DataError(String),
    #[error("ConstraintError: {0}")]
    ConstraintError(String),
    #[error("NotFoundError: {0}")]
    NotFoundError(String),
    #[error("ReadOnlyError: {0}")]
    ReadOnlyError(String),
    #[error("TransactionInactiveError: {0}")]
    TransactionInactiveError(String),
    #[error("InvalidStateError: {0}")]
    InvalidStateError(String),
    #[error("VersionError: {0}")]
    VersionError(String),
    #[error("InvalidAccessError: {0}")]
    InvalidAccessError(String),
    #[error("StorageError: {0}")]
    StorageError(String),
}

/// W3C IndexedDB key following strict total ordering:
/// `Number < Date < String < Binary < Array`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum IdbKey {
    Number(f64),
    Date(f64),
    String(String),
    Binary(Vec<u8>),
    Array(Vec<IdbKey>),
}

impl IdbKey {
    pub fn number(val: f64) -> Result<Self, IdbError> {
        if val.is_nan() {
            return Err(IdbError::DataError(
                "NaN is not a valid IndexedDB key".to_string(),
            ));
        }
        let normalized = if val == 0.0 { 0.0 } else { val };
        Ok(Self::Number(normalized))
    }

    pub fn date(millis: f64) -> Result<Self, IdbError> {
        if millis.is_nan() || !millis.is_finite() {
            return Err(IdbError::DataError(
                "Invalid Date is not a valid IndexedDB key".to_string(),
            ));
        }
        let normalized = if millis == 0.0 { 0.0 } else { millis };
        Ok(Self::Date(normalized))
    }

    pub fn array(items: Vec<IdbKey>) -> Result<Self, IdbError> {
        for item in &items {
            item.validate()?;
        }
        Ok(Self::Array(items))
    }

    pub fn validate(&self) -> Result<(), IdbError> {
        match self {
            Self::Number(v) => {
                if v.is_nan() {
                    Err(IdbError::DataError("NaN number key".to_string()))
                } else {
                    Ok(())
                }
            }
            Self::Date(v) => {
                if v.is_nan() || !v.is_finite() {
                    Err(IdbError::DataError("invalid Date key".to_string()))
                } else {
                    Ok(())
                }
            }
            Self::String(_) | Self::Binary(_) => Ok(()),
            Self::Array(items) => {
                for item in items {
                    item.validate()?;
                }
                Ok(())
            }
        }
    }

    fn type_rank(&self) -> u8 {
        match self {
            Self::Number(_) => 0,
            Self::Date(_) => 1,
            Self::String(_) => 2,
            Self::Binary(_) => 3,
            Self::Array(_) => 4,
        }
    }
}

impl PartialEq for IdbKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for IdbKey {}

impl PartialOrd for IdbKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IdbKey {
    fn cmp(&self, other: &Self) -> Ordering {
        let r1 = self.type_rank();
        let r2 = other.type_rank();
        if r1 != r2 {
            return r1.cmp(&r2);
        }
        match (self, other) {
            (Self::Number(a), Self::Number(b)) | (Self::Date(a), Self::Date(b)) => {
                let a_norm = if *a == 0.0 { 0.0 } else { *a };
                let b_norm = if *b == 0.0 { 0.0 } else { *b };
                a_norm.total_cmp(&b_norm)
            }
            (Self::String(a), Self::String(b)) => a.encode_utf16().cmp(b.encode_utf16()),
            (Self::Binary(a), Self::Binary(b)) => a.cmp(b),
            (Self::Array(a), Self::Array(b)) => {
                for (ia, ib) in a.iter().zip(b.iter()) {
                    let ord = ia.cmp(ib);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            _ => unreachable!(),
        }
    }
}

/// W3C `IDBKeyRange`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdbKeyRange {
    pub lower: Option<IdbKey>,
    pub upper: Option<IdbKey>,
    pub lower_open: bool,
    pub upper_open: bool,
}

impl IdbKeyRange {
    pub fn only(value: IdbKey) -> Result<Self, IdbError> {
        value.validate()?;
        Ok(Self {
            lower: Some(value.clone()),
            upper: Some(value),
            lower_open: false,
            upper_open: false,
        })
    }

    pub fn lower_bound(lower: IdbKey, open: bool) -> Result<Self, IdbError> {
        lower.validate()?;
        Ok(Self {
            lower: Some(lower),
            upper: None,
            lower_open: open,
            upper_open: true,
        })
    }

    pub fn upper_bound(upper: IdbKey, open: bool) -> Result<Self, IdbError> {
        upper.validate()?;
        Ok(Self {
            lower: None,
            upper: Some(upper),
            lower_open: true,
            upper_open: open,
        })
    }

    pub fn bound(
        lower: IdbKey,
        upper: IdbKey,
        lower_open: bool,
        upper_open: bool,
    ) -> Result<Self, IdbError> {
        lower.validate()?;
        upper.validate()?;
        match lower.cmp(&upper) {
            Ordering::Greater => {
                return Err(IdbError::DataError(
                    "lower key is greater than upper key".to_string(),
                ));
            }
            Ordering::Equal if lower_open || upper_open => {
                return Err(IdbError::DataError(
                    "lower and upper keys are equal with an open bound".to_string(),
                ));
            }
            _ => {}
        }
        Ok(Self {
            lower: Some(lower),
            upper: Some(upper),
            lower_open,
            upper_open,
        })
    }

    pub fn includes(&self, key: &IdbKey) -> bool {
        if let Some(ref lower) = self.lower {
            match key.cmp(lower) {
                Ordering::Less => return false,
                Ordering::Equal if self.lower_open => return false,
                _ => {}
            }
        }
        if let Some(ref upper) = self.upper {
            match key.cmp(upper) {
                Ordering::Greater => return false,
                Ordering::Equal if self.upper_open => return false,
                _ => {}
            }
        }
        true
    }
}

/// Summary returned by `IDBFactory.databases()`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdbDatabaseInfo {
    pub name: String,
    pub version: u64,
}

/// Specification for creating a secondary IndexedDB index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdbIndexSpec {
    pub name: String,
    pub key_path: String,
    pub unique: bool,
    pub multi_entry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct IdbIndexSchema {
    name: String,
    key_path: String,
    unique: bool,
    multi_entry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct IdbStoreSchema {
    name: String,
    key_path: Option<String>,
    auto_increment: bool,
    next_auto_key: u64,
    indexes: BTreeMap<String, IdbIndexSchema>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct IdbDatabaseSchema {
    name: String,
    version: u64,
    stores: BTreeMap<String, IdbStoreSchema>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct StoreRecordsState {
    records: BTreeMap<IdbKey, JsonValue>,
    /// `index_name -> index_key -> set of primary keys`
    index_entries: BTreeMap<String, BTreeMap<IdbKey, BTreeSet<IdbKey>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdbTransactionMode {
    ReadOnly,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TxnLifecycle {
    Active,
    Committed,
    Aborted,
}

/// Partitioned IndexedDB engine backed by `redb` 5.0.1 (`InMemoryBackend` when `private_browsing`).
pub struct IdbEngine {
    persistent_db: Database,
    ephemeral_db: Database,
}

impl IdbEngine {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IdbError> {
        let persistent_db = Database::create(path.as_ref())
            .map_err(|e| IdbError::StorageError(format!("redb open failed: {e}")))?;
        let ephemeral_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| IdbError::StorageError(format!("redb mem init failed: {e}")))?;
        let engine = Self {
            persistent_db,
            ephemeral_db,
        };
        engine.init_tables()?;
        Ok(engine)
    }

    pub fn in_memory() -> Result<Self, IdbError> {
        let persistent_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| IdbError::StorageError(format!("redb mem init failed: {e}")))?;
        let ephemeral_db = Database::builder()
            .create_with_backend(InMemoryBackend::new())
            .map_err(|e| IdbError::StorageError(format!("redb mem init failed: {e}")))?;
        let engine = Self {
            persistent_db,
            ephemeral_db,
        };
        engine.init_tables()?;
        Ok(engine)
    }

    fn init_tables(&self) -> Result<(), IdbError> {
        for db in [&self.persistent_db, &self.ephemeral_db] {
            let txn = db
                .begin_write()
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let _ = txn
                .open_table(IDB_CATALOG_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let _ = txn
                .open_table(IDB_STORE_DATA_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            txn.commit()
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
        }
        Ok(())
    }

    fn db_for(&self, private_browsing: bool) -> &Database {
        if private_browsing {
            &self.ephemeral_db
        } else {
            &self.persistent_db
        }
    }

    pub fn open_database(
        &self,
        origin: &str,
        private_browsing: bool,
        name: &str,
        requested_version: Option<u64>,
    ) -> Result<IdbDatabaseInfo, IdbError> {
        validate_origin(origin)?;
        if let Some(0) = requested_version {
            return Err(IdbError::DataError(
                "database version cannot be 0".to_string(),
            ));
        }
        let db = self.db_for(private_browsing);
        let key = db_catalog_key(origin, name);
        let txn = db
            .begin_write()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        let schema = {
            let mut cat = txn
                .open_table(IDB_CATALOG_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let existing = cat
                .get(key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?
                .map(|g| serde_json::from_slice::<IdbDatabaseSchema>(g.value()))
                .transpose()
                .map_err(|e| IdbError::StorageError(e.to_string()))?;

            let mut schema = match existing {
                Some(s) => {
                    if let Some(req) = requested_version {
                        if req < s.version {
                            return Err(IdbError::VersionError(format!(
                                "requested version {req} is less than existing {}",
                                s.version
                            )));
                        }
                        IdbDatabaseSchema { version: req, ..s }
                    } else {
                        s
                    }
                }
                None => IdbDatabaseSchema {
                    name: name.to_string(),
                    version: requested_version.unwrap_or(1),
                    stores: BTreeMap::new(),
                },
            };
            let encoded =
                serde_json::to_vec(&schema).map_err(|e| IdbError::StorageError(e.to_string()))?;
            cat.insert(key.as_str(), encoded.as_slice())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            schema.stores.clear();
            schema
        };
        txn.commit()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        Ok(IdbDatabaseInfo {
            name: schema.name,
            version: schema.version,
        })
    }

    pub fn delete_database(
        &self,
        origin: &str,
        private_browsing: bool,
        name: &str,
    ) -> Result<(), IdbError> {
        validate_origin(origin)?;
        let db = self.db_for(private_browsing);
        let cat_key = db_catalog_key(origin, name);
        let store_prefix = format!("{origin}\x1f{name}\x1f");
        let txn = db
            .begin_write()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        {
            let mut cat = txn
                .open_table(IDB_CATALOG_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            cat.remove(cat_key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;

            let mut data = txn
                .open_table(IDB_STORE_DATA_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let keys: Vec<String> = data
                .range(store_prefix.as_str()..)
                .map_err(|e| IdbError::StorageError(e.to_string()))?
                .filter_map(|res| res.ok().map(|(k, _)| k.value().to_string()))
                .take_while(|k| k.starts_with(&store_prefix))
                .collect();
            for k in keys {
                data.remove(k.as_str())
                    .map_err(|e| IdbError::StorageError(e.to_string()))?;
            }
        }
        txn.commit()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        Ok(())
    }

    pub fn databases(
        &self,
        origin: &str,
        private_browsing: bool,
    ) -> Result<Vec<IdbDatabaseInfo>, IdbError> {
        validate_origin(origin)?;
        let prefix = format!("{origin}\x1f");
        let db = self.db_for(private_browsing);
        let txn = db
            .begin_read()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        let cat = txn
            .open_table(IDB_CATALOG_TABLE)
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        let mut out = Vec::new();
        for entry in cat
            .range(prefix.as_str()..)
            .map_err(|e| IdbError::StorageError(e.to_string()))?
        {
            let (k, v) = entry.map_err(|e| IdbError::StorageError(e.to_string()))?;
            if !k.value().starts_with(&prefix) {
                break;
            }
            let schema: IdbDatabaseSchema = serde_json::from_slice(v.value())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            out.push(IdbDatabaseInfo {
                name: schema.name,
                version: schema.version,
            });
        }
        Ok(out)
    }

    pub fn create_object_store(
        &self,
        origin: &str,
        private_browsing: bool,
        db_name: &str,
        store_name: &str,
        key_path: Option<String>,
        auto_increment: bool,
    ) -> Result<(), IdbError> {
        validate_origin(origin)?;
        let db = self.db_for(private_browsing);
        let cat_key = db_catalog_key(origin, db_name);
        let txn = db
            .begin_write()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        {
            let mut cat = txn
                .open_table(IDB_CATALOG_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let raw = cat
                .get(cat_key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?
                .ok_or_else(|| IdbError::NotFoundError(format!("database `{db_name}` not found")))?
                .value()
                .to_vec();
            let mut schema: IdbDatabaseSchema =
                serde_json::from_slice(&raw).map_err(|e| IdbError::StorageError(e.to_string()))?;
            if schema.stores.contains_key(store_name) {
                return Err(IdbError::ConstraintError(format!(
                    "object store `{store_name}` already exists"
                )));
            }
            schema.stores.insert(
                store_name.to_string(),
                IdbStoreSchema {
                    name: store_name.to_string(),
                    key_path,
                    auto_increment,
                    next_auto_key: 1,
                    indexes: BTreeMap::new(),
                },
            );
            let encoded =
                serde_json::to_vec(&schema).map_err(|e| IdbError::StorageError(e.to_string()))?;
            cat.insert(cat_key.as_str(), encoded.as_slice())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;

            let mut data = txn
                .open_table(IDB_STORE_DATA_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let store_key = store_data_key(origin, db_name, store_name);
            let empty = ciborium_encode(&StoreRecordsState::default())?;
            data.insert(store_key.as_str(), empty.as_slice())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
        }
        txn.commit()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        Ok(())
    }

    pub fn create_index(
        &self,
        origin: &str,
        private_browsing: bool,
        db_name: &str,
        store_name: &str,
        spec: IdbIndexSpec,
    ) -> Result<(), IdbError> {
        let index_name = spec.name;
        let key_path = spec.key_path;
        let unique = spec.unique;
        let multi_entry = spec.multi_entry;
        validate_origin(origin)?;
        let db = self.db_for(private_browsing);
        let cat_key = db_catalog_key(origin, db_name);
        let store_key = store_data_key(origin, db_name, store_name);
        let txn = db
            .begin_write()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        {
            let mut cat = txn
                .open_table(IDB_CATALOG_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let raw = cat
                .get(cat_key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?
                .ok_or_else(|| IdbError::NotFoundError(format!("database `{db_name}` not found")))?
                .value()
                .to_vec();
            let mut schema: IdbDatabaseSchema =
                serde_json::from_slice(&raw).map_err(|e| IdbError::StorageError(e.to_string()))?;
            let store = schema.stores.get_mut(store_name).ok_or_else(|| {
                IdbError::NotFoundError(format!("store `{store_name}` not found"))
            })?;
            if store.indexes.contains_key(&index_name) {
                return Err(IdbError::ConstraintError(format!(
                    "index `{index_name}` already exists"
                )));
            }
            let idx_schema = IdbIndexSchema {
                name: index_name.clone(),
                key_path: key_path.clone(),
                unique,
                multi_entry,
            };

            // Backfill index over existing records atomically; abort on unique collision.
            let mut data = txn
                .open_table(IDB_STORE_DATA_TABLE)
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let raw_data = data
                .get(store_key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?
                .map(|g| g.value().to_vec());
            let mut state = match raw_data {
                Some(b) => ciborium_decode::<StoreRecordsState>(&b)?,
                None => StoreRecordsState::default(),
            };
            let mut idx_map: BTreeMap<IdbKey, BTreeSet<IdbKey>> = BTreeMap::new();
            for (pk, val) in &state.records {
                let idx_keys = extract_index_keys(val, &key_path, multi_entry)?;
                for ik in idx_keys {
                    let set = idx_map.entry(ik).or_default();
                    if unique && !set.is_empty() {
                        return Err(IdbError::ConstraintError(format!(
                            "unique constraint violation building index `{index_name}`"
                        )));
                    }
                    set.insert(pk.clone());
                }
            }
            state.index_entries.insert(index_name.clone(), idx_map);
            store.indexes.insert(index_name, idx_schema);

            let encoded_schema =
                serde_json::to_vec(&schema).map_err(|e| IdbError::StorageError(e.to_string()))?;
            cat.insert(cat_key.as_str(), encoded_schema.as_slice())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            let encoded_state = ciborium_encode(&state)?;
            data.insert(store_key.as_str(), encoded_state.as_slice())
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
        }
        txn.commit()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        Ok(())
    }

    pub fn begin_transaction<'a>(
        &'a self,
        origin: &str,
        private_browsing: bool,
        db_name: &str,
        scope_stores: &[&str],
        mode: IdbTransactionMode,
    ) -> Result<IdbTransaction<'a>, IdbError> {
        validate_origin(origin)?;
        if scope_stores.is_empty() {
            return Err(IdbError::InvalidAccessError(
                "transaction scope must include at least one object store".to_string(),
            ));
        }
        let db = self.db_for(private_browsing);
        let cat_key = db_catalog_key(origin, db_name);
        let rtxn = db
            .begin_read()
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        let cat = rtxn
            .open_table(IDB_CATALOG_TABLE)
            .map_err(|e| IdbError::StorageError(e.to_string()))?;
        let raw_schema = cat
            .get(cat_key.as_str())
            .map_err(|e| IdbError::StorageError(e.to_string()))?
            .ok_or_else(|| IdbError::NotFoundError(format!("database `{db_name}` not found")))?
            .value()
            .to_vec();
        let schema: IdbDatabaseSchema = serde_json::from_slice(&raw_schema)
            .map_err(|e| IdbError::StorageError(e.to_string()))?;

        let data_table = rtxn
            .open_table(IDB_STORE_DATA_TABLE)
            .map_err(|e| IdbError::StorageError(e.to_string()))?;

        let mut stores = BTreeMap::new();
        for &s_name in scope_stores {
            if !schema.stores.contains_key(s_name) {
                return Err(IdbError::NotFoundError(format!(
                    "object store `{s_name}` not in database `{db_name}`"
                )));
            }
            let s_key = store_data_key(origin, db_name, s_name);
            let state = match data_table
                .get(s_key.as_str())
                .map_err(|e| IdbError::StorageError(e.to_string()))?
            {
                Some(g) => ciborium_decode::<StoreRecordsState>(g.value())?,
                None => StoreRecordsState::default(),
            };
            stores.insert(s_name.to_string(), state);
        }

        Ok(IdbTransaction {
            db,
            origin: origin.to_string(),
            db_name: db_name.to_string(),
            mode,
            lifecycle: TxnLifecycle::Active,
            schema,
            stores,
        })
    }
}

/// Staged ACID transaction over one or more IndexedDB object stores.
///
/// Mutations are buffered inside `stores` and flushed inside a single `redb::WriteTransaction`
/// ONLY upon `commit()`. Calling `abort()` or dropping without `commit()` rolls back cleanly.
pub struct IdbTransaction<'a> {
    db: &'a Database,
    origin: String,
    db_name: String,
    mode: IdbTransactionMode,
    lifecycle: TxnLifecycle,
    schema: IdbDatabaseSchema,
    stores: BTreeMap<String, StoreRecordsState>,
}

impl<'a> IdbTransaction<'a> {
    fn ensure_active(&self) -> Result<(), IdbError> {
        match self.lifecycle {
            TxnLifecycle::Active => Ok(()),
            TxnLifecycle::Committed | TxnLifecycle::Aborted => Err(
                IdbError::TransactionInactiveError("transaction is no longer active".to_string()),
            ),
        }
    }

    fn ensure_writable(&self) -> Result<(), IdbError> {
        self.ensure_active()?;
        if self.mode != IdbTransactionMode::ReadWrite {
            return Err(IdbError::ReadOnlyError(
                "cannot mutate in a readonly transaction".to_string(),
            ));
        }
        Ok(())
    }

    pub fn put(
        &mut self,
        store_name: &str,
        explicit_key: Option<IdbKey>,
        value: JsonValue,
    ) -> Result<IdbKey, IdbError> {
        self.write_record(store_name, explicit_key, value, true)
    }

    pub fn add(
        &mut self,
        store_name: &str,
        explicit_key: Option<IdbKey>,
        value: JsonValue,
    ) -> Result<IdbKey, IdbError> {
        self.write_record(store_name, explicit_key, value, false)
    }

    fn write_record(
        &mut self,
        store_name: &str,
        explicit_key: Option<IdbKey>,
        mut value: JsonValue,
        overwrite: bool,
    ) -> Result<IdbKey, IdbError> {
        self.ensure_writable()?;
        let store_schema =
            self.schema.stores.get_mut(store_name).ok_or_else(|| {
                IdbError::NotFoundError(format!("store `{store_name}` not in scope"))
            })?;
        let state = self
            .stores
            .get_mut(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;

        let key = resolve_record_key(store_schema, explicit_key, &mut value)?;

        if !overwrite && state.records.contains_key(&key) {
            return Err(IdbError::ConstraintError(
                "key already exists in object store".to_string(),
            ));
        }

        // Check unique index constraints BEFORE mutating `state` so errors leave state intact.
        let mut new_index_keys: Vec<(String, Vec<IdbKey>)> = Vec::new();
        for (idx_name, idx_schema) in &store_schema.indexes {
            let keys = extract_index_keys(&value, &idx_schema.key_path, idx_schema.multi_entry)?;
            if idx_schema.unique
                && let Some(idx_map) = state.index_entries.get(idx_name)
            {
                for ik in &keys {
                    if let Some(existing_pks) = idx_map.get(ik)
                        && existing_pks.iter().any(|pk| pk != &key)
                    {
                        return Err(IdbError::ConstraintError(format!(
                            "unique index `{idx_name}` constraint violation"
                        )));
                    }
                }
            }
            new_index_keys.push((idx_name.clone(), keys));
        }

        // Remove old index entries if overwriting.
        if let Some(old_val) = state.records.get(&key).cloned() {
            for (idx_name, idx_schema) in &store_schema.indexes {
                let old_keys =
                    extract_index_keys(&old_val, &idx_schema.key_path, idx_schema.multi_entry)?;
                if let Some(idx_map) = state.index_entries.get_mut(idx_name) {
                    for ok in old_keys {
                        if let Some(set) = idx_map.get_mut(&ok) {
                            set.remove(&key);
                            if set.is_empty() {
                                idx_map.remove(&ok);
                            }
                        }
                    }
                }
            }
        }

        // Insert record and new index entries.
        state.records.insert(key.clone(), value);
        for (idx_name, keys) in new_index_keys {
            let idx_map = state.index_entries.entry(idx_name).or_default();
            for ik in keys {
                idx_map.entry(ik).or_default().insert(key.clone());
            }
        }
        Ok(key)
    }

    pub fn get(&self, store_name: &str, key: &IdbKey) -> Result<Option<JsonValue>, IdbError> {
        self.ensure_active()?;
        key.validate()?;
        let state = self
            .stores
            .get(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        Ok(state.records.get(key).cloned())
    }

    pub fn get_all(
        &self,
        store_name: &str,
        range: Option<&IdbKeyRange>,
        count: Option<usize>,
    ) -> Result<Vec<(IdbKey, JsonValue)>, IdbError> {
        self.ensure_active()?;
        let state = self
            .stores
            .get(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        let mut out = Vec::new();
        for (k, v) in &state.records {
            if range.is_none_or(|r| r.includes(k)) {
                out.push((k.clone(), v.clone()));
                if count.is_some_and(|c| out.len() >= c) {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn delete(&mut self, store_name: &str, range: &IdbKeyRange) -> Result<usize, IdbError> {
        self.ensure_writable()?;
        let store_schema =
            self.schema.stores.get(store_name).ok_or_else(|| {
                IdbError::NotFoundError(format!("store `{store_name}` not in scope"))
            })?;
        let state = self
            .stores
            .get_mut(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;

        let keys: Vec<IdbKey> = state
            .records
            .keys()
            .filter(|k| range.includes(k))
            .cloned()
            .collect();
        let count = keys.len();
        for pk in keys {
            if let Some(old_val) = state.records.remove(&pk) {
                for (idx_name, idx_schema) in &store_schema.indexes {
                    let old_keys =
                        extract_index_keys(&old_val, &idx_schema.key_path, idx_schema.multi_entry)?;
                    if let Some(idx_map) = state.index_entries.get_mut(idx_name) {
                        for ok in old_keys {
                            if let Some(set) = idx_map.get_mut(&ok) {
                                set.remove(&pk);
                                if set.is_empty() {
                                    idx_map.remove(&ok);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    pub fn clear(&mut self, store_name: &str) -> Result<(), IdbError> {
        self.ensure_writable()?;
        let state = self
            .stores
            .get_mut(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        state.records.clear();
        for idx_map in state.index_entries.values_mut() {
            idx_map.clear();
        }
        Ok(())
    }

    pub fn count(&self, store_name: &str, range: Option<&IdbKeyRange>) -> Result<usize, IdbError> {
        self.ensure_active()?;
        let state = self
            .stores
            .get(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        Ok(state
            .records
            .keys()
            .filter(|k| range.is_none_or(|r| r.includes(k)))
            .count())
    }

    pub fn index_get(
        &self,
        store_name: &str,
        index_name: &str,
        key: &IdbKey,
    ) -> Result<Option<JsonValue>, IdbError> {
        self.ensure_active()?;
        key.validate()?;
        let state = self
            .stores
            .get(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        let idx_map = state
            .index_entries
            .get(index_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("index `{index_name}` not found")))?;
        let Some(pks) = idx_map.get(key) else {
            return Ok(None);
        };
        let Some(first_pk) = pks.iter().next() else {
            return Ok(None);
        };
        Ok(state.records.get(first_pk).cloned())
    }

    pub fn index_get_all(
        &self,
        store_name: &str,
        index_name: &str,
        range: Option<&IdbKeyRange>,
    ) -> Result<Vec<(IdbKey, JsonValue)>, IdbError> {
        self.ensure_active()?;
        let state = self
            .stores
            .get(store_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("store `{store_name}` not in scope")))?;
        let idx_map = state
            .index_entries
            .get(index_name)
            .ok_or_else(|| IdbError::NotFoundError(format!("index `{index_name}` not found")))?;
        let mut out = Vec::new();
        for (ik, pks) in idx_map {
            if range.is_none_or(|r| r.includes(ik)) {
                for pk in pks {
                    if let Some(val) = state.records.get(pk) {
                        out.push((pk.clone(), val.clone()));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Commits staged mutations atomically via a `redb::WriteTransaction`.
    pub fn commit(&mut self) -> Result<(), IdbError> {
        if self.lifecycle == TxnLifecycle::Aborted {
            return Err(IdbError::InvalidStateError(
                "cannot commit an aborted transaction".to_string(),
            ));
        }
        if self.lifecycle == TxnLifecycle::Committed {
            return Err(IdbError::InvalidStateError(
                "transaction already committed".to_string(),
            ));
        }

        if self.mode == IdbTransactionMode::ReadWrite {
            let wtxn = self
                .db
                .begin_write()
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
            {
                let mut cat = wtxn
                    .open_table(IDB_CATALOG_TABLE)
                    .map_err(|e| IdbError::StorageError(e.to_string()))?;
                let cat_key = db_catalog_key(&self.origin, &self.db_name);
                let encoded_schema = serde_json::to_vec(&self.schema)
                    .map_err(|e| IdbError::StorageError(e.to_string()))?;
                cat.insert(cat_key.as_str(), encoded_schema.as_slice())
                    .map_err(|e| IdbError::StorageError(e.to_string()))?;

                let mut data = wtxn
                    .open_table(IDB_STORE_DATA_TABLE)
                    .map_err(|e| IdbError::StorageError(e.to_string()))?;
                for (store_name, state) in &self.stores {
                    let s_key = store_data_key(&self.origin, &self.db_name, store_name);
                    let encoded = ciborium_encode(state)?;
                    data.insert(s_key.as_str(), encoded.as_slice())
                        .map_err(|e| IdbError::StorageError(e.to_string()))?;
                }
            }
            wtxn.commit()
                .map_err(|e| IdbError::StorageError(e.to_string()))?;
        }

        self.lifecycle = TxnLifecycle::Committed;
        Ok(())
    }

    /// Explicitly aborts the transaction, discarding all staged mutations.
    pub fn abort(&mut self) -> Result<(), IdbError> {
        if self.lifecycle != TxnLifecycle::Active {
            return Err(IdbError::InvalidStateError(
                "cannot abort an inactive transaction".to_string(),
            ));
        }
        self.lifecycle = TxnLifecycle::Aborted;
        Ok(())
    }
}

fn validate_origin(origin: &str) -> Result<(), IdbError> {
    if origin.is_empty() || origin.contains('\0') {
        return Err(IdbError::DataError("invalid origin".to_string()));
    }
    Ok(())
}

fn db_catalog_key(origin: &str, db_name: &str) -> String {
    format!("{origin}\x1f{db_name}")
}

fn store_data_key(origin: &str, db_name: &str, store_name: &str) -> String {
    format!("{origin}\x1f{db_name}\x1f{store_name}")
}

fn ciborium_encode<T: Serialize>(value: &T) -> Result<Vec<u8>, IdbError> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out)
        .map_err(|e| IdbError::StorageError(format!("ciborium encode failed: {e}")))?;
    Ok(out)
}

fn ciborium_decode<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, IdbError> {
    ciborium::from_reader(bytes)
        .map_err(|e| IdbError::StorageError(format!("ciborium decode failed: {e}")))
}

fn resolve_record_key(
    schema: &mut IdbStoreSchema,
    explicit_key: Option<IdbKey>,
    value: &mut JsonValue,
) -> Result<IdbKey, IdbError> {
    match (&schema.key_path, explicit_key) {
        (Some(_), Some(_)) => Err(IdbError::DataError(
            "explicit key provided for in-line keyPath store".to_string(),
        )),
        (Some(kp), None) => {
            if let Some(extracted) = extract_json_path(value, kp) {
                let k = json_to_idb_key(extracted)?;
                if schema.auto_increment
                    && let IdbKey::Number(num) = k
                    && num >= (schema.next_auto_key as f64)
                    && num.is_finite()
                {
                    schema.next_auto_key = (num.floor() as u64).saturating_add(1);
                }
                Ok(k)
            } else if schema.auto_increment {
                let gen_id = schema.next_auto_key;
                schema.next_auto_key = gen_id.saturating_add(1);
                inject_json_path(value, kp, JsonValue::from(gen_id))?;
                IdbKey::number(gen_id as f64)
            } else {
                Err(IdbError::DataError(format!(
                    "missing keyPath `{kp}` and autoIncrement is false"
                )))
            }
        }
        (None, Some(k)) => {
            k.validate()?;
            if schema.auto_increment
                && let IdbKey::Number(num) = k
                && num >= (schema.next_auto_key as f64)
                && num.is_finite()
            {
                schema.next_auto_key = (num.floor() as u64).saturating_add(1);
            }
            Ok(k)
        }
        (None, None) => {
            if schema.auto_increment {
                let gen_id = schema.next_auto_key;
                schema.next_auto_key = gen_id.saturating_add(1);
                IdbKey::number(gen_id as f64)
            } else {
                Err(IdbError::DataError(
                    "no key provided for out-of-line key store without autoIncrement".to_string(),
                ))
            }
        }
    }
}

fn extract_json_path<'a>(value: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    let mut cur = value;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

fn inject_json_path(value: &mut JsonValue, path: &str, key_val: JsonValue) -> Result<(), IdbError> {
    let segments: Vec<&str> = path.split('.').collect();
    let Some((last, parents)) = segments.split_last() else {
        return Err(IdbError::DataError("empty keyPath".to_string()));
    };
    let mut cur = value;
    for p in parents {
        if !cur.is_object() {
            return Err(IdbError::DataError(
                "cannot inject keyPath into non-object".to_string(),
            ));
        }
        let obj = cur.as_object_mut().unwrap();
        cur = obj
            .entry((*p).to_string())
            .or_insert_with(|| JsonValue::Object(serde_json::Map::new()));
    }
    let obj = cur
        .as_object_mut()
        .ok_or_else(|| IdbError::DataError("value is not an object for keyPath".to_string()))?;
    obj.insert((*last).to_string(), key_val);
    Ok(())
}

fn json_to_idb_key(v: &JsonValue) -> Result<IdbKey, IdbError> {
    match v {
        JsonValue::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| IdbError::DataError("invalid number key".to_string()))?;
            IdbKey::number(f)
        }
        JsonValue::String(s) => Ok(IdbKey::String(s.clone())),
        JsonValue::Array(arr) => {
            let mut keys = Vec::with_capacity(arr.len());
            for item in arr {
                keys.push(json_to_idb_key(item)?);
            }
            IdbKey::array(keys)
        }
        _ => Err(IdbError::DataError(
            "value cannot be converted to a valid IndexedDB key".to_string(),
        )),
    }
}

fn extract_index_keys(
    value: &JsonValue,
    key_path: &str,
    multi_entry: bool,
) -> Result<Vec<IdbKey>, IdbError> {
    let Some(val) = extract_json_path(value, key_path) else {
        return Ok(Vec::new());
    };
    if multi_entry && let JsonValue::Array(items) = val {
        let mut out = BTreeSet::new();
        for item in items {
            if let Ok(k) = json_to_idb_key(item) {
                out.insert(k);
            }
        }
        return Ok(out.into_iter().collect());
    }
    match json_to_idb_key(val) {
        Ok(k) => Ok(vec![k]),
        Err(_) => Ok(Vec::new()),
    }
}
