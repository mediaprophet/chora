//! W3C Web Storage (`Storage`, `StorageEvent`, `localStorage`, `sessionStorage`)
//! and IndexedDB 3.0 bindings backed by `HostDispatchSink` (`StorageCapability`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use host_capabilities::CapabilityError;
use host_capabilities::net_storage::StorageAreaKind;
use serde::{Deserialize, Serialize};

use crate::bridge::{
    TemplateRegistry, create_uint8_array_from_slice, read_array_buffer_view_bytes,
};
use crate::graphics_host::runtime::{
    GraphicsHostRegistryHandle, create_event_object, current_host_context,
    dispatch_event_on_object, get_event_handler_prop, get_graphics_template, get_obj_prop,
    get_obj_prop_bool, get_obj_prop_string, get_obj_prop_u64, install_event_target_methods,
    make_dom_exception, register_graphics_templates, register_weak_slot, set_accessor_ro,
    set_accessor_rw, set_event_handler_prop, set_method, set_static_method, throw_dom_exception,
    throw_type_error, v8_str,
};
use crate::graphics_host_webidl::{
    IDBCursorState, IDBCursorWithValueState, IDBDatabaseState, IDBFactoryState, IDBIndexState,
    IDBKeyRangeState, IDBObjectStoreState, IDBOpenDBRequestState, IDBRequestState,
    IDBTransactionState, IDBVersionChangeEventState, StorageEventState, StorageState,
    with_idb_database_state, with_idb_index_state, with_idb_key_range_state,
    with_idb_object_store_state, with_idb_transaction_state, wrap_new_idb_cursor_with_template,
    wrap_new_idb_cursor_with_value_with_template, wrap_new_idb_database_with_template,
    wrap_new_idb_factory_with_template, wrap_new_idb_index_with_template,
    wrap_new_idb_key_range_with_template, wrap_new_idb_object_store_with_template,
    wrap_new_idb_open_db_request_with_template, wrap_new_idb_request_with_template,
    wrap_new_idb_transaction_with_template, wrap_new_idb_version_change_event_with_template,
    wrap_new_storage_event_with_template, wrap_new_storage_with_template,
};

const WEB_STORAGE_QUOTA_BYTES: usize = 5 * 1024 * 1024;
const WEB_STORAGE_KEYS_MANIFEST: &str = "__webstorage_keys_v1__";
const IDB_CATALOG_KEY: &str = "idb:__catalog_v1__";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StorageKind {
    Local,
    Session,
}

#[derive(Clone)]
pub struct StorageWrapperRecord {
    pub kind: StorageKind,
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
    fn variant_rank(&self) -> u8 {
        match self {
            Self::Number(_) => 0,
            Self::Date(_) => 1,
            Self::String(_) => 2,
            Self::Binary(_) => 3,
            Self::Array(_) => 4,
        }
    }

    pub fn cmp_key(&self, other: &Self) -> Ordering {
        let ra = self.variant_rank();
        let rb = other.variant_rank();
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Number(a), Self::Number(b)) | (Self::Date(a), Self::Date(b)) => {
                a.partial_cmp(b).unwrap_or(Ordering::Equal)
            }
            (Self::String(a), Self::String(b)) => {
                // W3C compares UTF-16 code units.
                a.encode_utf16().cmp(b.encode_utf16())
            }
            (Self::Binary(a), Self::Binary(b)) => a.cmp(b),
            (Self::Array(a), Self::Array(b)) => {
                for (xa, xb) in a.iter().zip(b.iter()) {
                    let ord = xa.cmp_key(xb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            _ => Ordering::Equal,
        }
    }
}

impl PartialEq for IdbKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_key(other) == Ordering::Equal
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
        self.cmp_key(other)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum StoredVal {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Date(f64),
    Bytes(Vec<u8>),
    Array(Vec<StoredVal>),
    Object(Vec<(String, StoredVal)>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum KeyPathSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct KeyRangeRecord {
    pub lower: Option<IdbKey>,
    pub upper: Option<IdbKey>,
    pub lower_open: bool,
    pub upper_open: bool,
}

impl KeyRangeRecord {
    pub fn includes(&self, key: &IdbKey) -> bool {
        if let Some(low) = &self.lower {
            let ord = key.cmp_key(low);
            if ord == Ordering::Less || (self.lower_open && ord == Ordering::Equal) {
                return false;
            }
        }
        if let Some(up) = &self.upper {
            let ord = key.cmp_key(up);
            if ord == Ordering::Greater || (self.upper_open && ord == Ordering::Equal) {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdbIndexData {
    pub name: String,
    pub key_path: KeyPathSpec,
    pub unique: bool,
    pub multi_entry: bool,
    /// Sorted list of `(index_key, primary_key)`.
    pub entries: Vec<(IdbKey, IdbKey)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdbStoreData {
    pub name: String,
    pub key_path: Option<KeyPathSpec>,
    pub auto_increment: bool,
    pub next_key: i64,
    /// Sorted list of `(primary_key, value)`.
    pub records: Vec<(IdbKey, StoredVal)>,
    pub indexes: BTreeMap<String, IdbIndexData>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdbDbData {
    pub name: String,
    pub version: u64,
    pub stores: BTreeMap<String, IdbStoreData>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TxState {
    Active,
    Inactive,
    Finished,
    Aborted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReqReadyState {
    Pending,
    Done,
}

pub struct IdbDbHandleRecord {
    pub db_name: String,
    pub origin: String,
    pub private_browsing: bool,
    pub version: u64,
    pub closed: bool,
    pub active_versionchange_tx: Option<u64>,
    pub cached_db: IdbDbData,
}

pub struct IdbTxRecord {
    pub db_slot: u64,
    pub db_name: String,
    pub origin: String,
    pub private_browsing: bool,
    pub mode: String,
    pub durability: String,
    pub store_names: Vec<String>,
    pub state: TxState,
    pub working_db: IdbDbData,
    pub pre_tx_snapshot: IdbDbData,
    pub pending_requests: usize,
    pub error_name: Option<String>,
    pub error_msg: Option<String>,
    pub tx_js: Option<v8::Global<v8::Object>>,
    pub db_js: Option<v8::Global<v8::Object>>,
    pub open_req_on_commit: Option<(u64, v8::Global<v8::Object>)>,
}

pub struct IdbRequestRecord {
    pub ready_state: ReqReadyState,
    pub result_val: Option<v8::Global<v8::Value>>,
    pub error_name: Option<String>,
    pub error_msg: Option<String>,
    pub source_val: Option<v8::Global<v8::Value>>,
    pub tx_slot: Option<u64>,
    pub tx_val: Option<v8::Global<v8::Object>>,
    pub is_open_req: bool,
}

pub struct IdbObjectStoreHandleRecord {
    pub tx_slot: u64,
    pub name: String,
}

pub struct IdbIndexHandleRecord {
    pub tx_slot: u64,
    pub store_name: String,
    pub name: String,
}

#[derive(Clone)]
pub struct CursorItem {
    pub key: IdbKey,
    pub primary_key: IdbKey,
    pub value: Option<StoredVal>,
}

pub struct IdbCursorRecord {
    pub tx_slot: u64,
    pub store_name: String,
    pub index_name: Option<String>,
    pub direction: String,
    pub has_value: bool,
    pub items: Vec<CursorItem>,
    pub pos: usize,
    pub req_slot: u64,
    pub req_js: v8::Global<v8::Object>,
    pub source_js: v8::Global<v8::Value>,
    pub active: bool,
}

pub enum IdbPendingTask {
    FinishOpenNoUpgrade {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        db_slot: u64,
        db_js: v8::Global<v8::Object>,
    },
    RunOpenUpgrade {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        db_slot: u64,
        db_js: v8::Global<v8::Object>,
        tx_slot: u64,
        tx_js: v8::Global<v8::Object>,
        old_version: u64,
        new_version: u64,
    },
    FinishDelete {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        old_version: u64,
    },
    OpenError {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        err_name: &'static str,
        err_msg: String,
    },
    CompleteRequest {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        tx_slot: u64,
    },
    FailRequest {
        req_slot: u64,
        req_js: v8::Global<v8::Object>,
        tx_slot: u64,
    },
    AutoCommitTx {
        tx_slot: u64,
    },
}

#[derive(Default)]
pub struct StorageHostState {
    pub storages: BTreeMap<u64, StorageWrapperRecord>,
    pub local_fallback: BTreeMap<(String, bool), BTreeMap<String, String>>,
    pub session_stores: BTreeMap<(String, bool), BTreeMap<String, String>>,
    pub idb_fallback_dbs: BTreeMap<(String, bool, String), IdbDbData>,
    pub idb_fallback_catalog: BTreeMap<(String, bool), BTreeMap<String, u64>>,
    pub key_ranges: BTreeMap<u64, KeyRangeRecord>,
    pub idb_dbs: BTreeMap<u64, IdbDbHandleRecord>,
    pub idb_txs: BTreeMap<u64, IdbTxRecord>,
    pub idb_reqs: BTreeMap<u64, IdbRequestRecord>,
    pub idb_stores: BTreeMap<u64, IdbObjectStoreHandleRecord>,
    pub idb_indexes: BTreeMap<u64, IdbIndexHandleRecord>,
    pub idb_cursors: BTreeMap<u64, IdbCursorRecord>,
    pub pending_tasks: VecDeque<IdbPendingTask>,
}

impl StorageHostState {
    pub fn release_slot(&mut self, slot_id: u64) {
        self.storages.remove(&slot_id);
        self.key_ranges.remove(&slot_id);
        self.idb_dbs.remove(&slot_id);
        self.idb_txs.remove(&slot_id);
        self.idb_reqs.remove(&slot_id);
        self.idb_stores.remove(&slot_id);
        self.idb_indexes.remove(&slot_id);
        self.idb_cursors.remove(&slot_id);
    }
}

// ============================================================================
// Persistent backing helpers over HostDispatchSink (StorageAreaKind)
// ============================================================================

fn utf16_byte_len(s: &str) -> usize {
    s.encode_utf16().count() * 2
}

fn storage_map_utf16_bytes(map: &BTreeMap<String, String>) -> usize {
    map.iter()
        .map(|(k, v)| utf16_byte_len(k) + utf16_byte_len(v))
        .sum()
}

fn load_local_map(
    scope: &mut v8::PinScope<'_, '_>,
) -> (String, bool, BTreeMap<String, String>, bool) {
    let (sink, caller, _, _) = current_host_context(scope);
    let origin = caller.origin.clone();
    let priv_b = caller.private_browsing;
    let keys_res = sink.borrow().storage_get(
        &caller,
        StorageAreaKind::LocalStorage,
        WEB_STORAGE_KEYS_MANIFEST,
    );
    match keys_res {
        Ok(Some(bytes)) => {
            let keys: Vec<String> = serde_json::from_slice(&bytes).unwrap_or_default();
            let mut out = BTreeMap::new();
            let sb = sink.borrow();
            for k in keys {
                if let Ok(Some(vb)) = sb.storage_get(&caller, StorageAreaKind::LocalStorage, &k) {
                    out.insert(k, String::from_utf8_lossy(&vb).to_string());
                }
            }
            (origin, priv_b, out, true)
        }
        Ok(None) => (origin, priv_b, BTreeMap::new(), true),
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported) => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            let map = g
                .storage
                .local_fallback
                .get(&(origin.clone(), priv_b))
                .cloned()
                .unwrap_or_default();
            (origin, priv_b, map, false)
        }
        Err(_) => (origin, priv_b, BTreeMap::new(), true),
    }
}

fn idb_db_storage_key(name: &str) -> String {
    format!("idb:db:{name}")
}

fn idb_load_catalog(
    scope: &mut v8::PinScope<'_, '_>,
    origin: &str,
    priv_b: bool,
) -> BTreeMap<String, u64> {
    let (sink, caller, _, _) = current_host_context(scope);
    let mut c = caller;
    c.origin = origin.to_string();
    c.private_browsing = priv_b;
    let res = sink
        .borrow()
        .storage_get(&c, StorageAreaKind::IndexedDb, IDB_CATALOG_KEY);
    match res {
        Ok(Some(bytes)) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Ok(None) => BTreeMap::new(),
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported) => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            g.storage
                .idb_fallback_catalog
                .get(&(origin.to_string(), priv_b))
                .cloned()
                .unwrap_or_default()
        }
        Err(_) => BTreeMap::new(),
    }
}

fn idb_save_catalog(
    scope: &mut v8::PinScope<'_, '_>,
    origin: &str,
    priv_b: bool,
    cat: &BTreeMap<String, u64>,
) {
    let (sink, caller, _, _) = current_host_context(scope);
    let mut c = caller;
    c.origin = origin.to_string();
    c.private_browsing = priv_b;
    let bytes = serde_json::to_vec(cat).unwrap_or_default();
    let res =
        sink.borrow_mut()
            .storage_set(&c, StorageAreaKind::IndexedDb, IDB_CATALOG_KEY, &bytes);
    if matches!(
        res,
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported)
    ) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        g.storage
            .idb_fallback_catalog
            .insert((origin.to_string(), priv_b), cat.clone());
    }
}

fn idb_load_db(
    scope: &mut v8::PinScope<'_, '_>,
    origin: &str,
    priv_b: bool,
    name: &str,
) -> Option<IdbDbData> {
    let (sink, caller, _, _) = current_host_context(scope);
    let mut c = caller;
    c.origin = origin.to_string();
    c.private_browsing = priv_b;
    let key = idb_db_storage_key(name);
    let res = sink
        .borrow()
        .storage_get(&c, StorageAreaKind::IndexedDb, &key);
    match res {
        Ok(Some(bytes)) => serde_json::from_slice(&bytes).ok(),
        Ok(None) => None,
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported) => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            g.storage
                .idb_fallback_dbs
                .get(&(origin.to_string(), priv_b, name.to_string()))
                .cloned()
        }
        Err(_) => None,
    }
}

fn idb_save_db(scope: &mut v8::PinScope<'_, '_>, origin: &str, priv_b: bool, db: &IdbDbData) {
    let (sink, caller, _, _) = current_host_context(scope);
    let mut c = caller;
    c.origin = origin.to_string();
    c.private_browsing = priv_b;
    let bytes = serde_json::to_vec(db).unwrap_or_default();
    let key = idb_db_storage_key(&db.name);
    let res = sink
        .borrow_mut()
        .storage_set(&c, StorageAreaKind::IndexedDb, &key, &bytes);
    if matches!(
        res,
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported)
    ) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        g.storage
            .idb_fallback_dbs
            .insert((origin.to_string(), priv_b, db.name.clone()), db.clone());
    }
    let mut cat = idb_load_catalog(scope, origin, priv_b);
    cat.insert(db.name.clone(), db.version);
    idb_save_catalog(scope, origin, priv_b, &cat);
}

fn idb_delete_db(scope: &mut v8::PinScope<'_, '_>, origin: &str, priv_b: bool, name: &str) -> u64 {
    let mut cat = idb_load_catalog(scope, origin, priv_b);
    let old_ver = cat.remove(name).unwrap_or(0);
    idb_save_catalog(scope, origin, priv_b, &cat);
    let (sink, caller, _, _) = current_host_context(scope);
    let mut c = caller;
    c.origin = origin.to_string();
    c.private_browsing = priv_b;
    let key = idb_db_storage_key(name);
    let res = sink
        .borrow_mut()
        .storage_remove(&c, StorageAreaKind::IndexedDb, &key);
    if matches!(
        res,
        Err(CapabilityError::Unavailable) | Err(CapabilityError::NotSupported)
    ) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        g.storage
            .idb_fallback_dbs
            .remove(&(origin.to_string(), priv_b, name.to_string()));
    }
    old_ver
}

// ============================================================================
// JS <-> IdbKey / StoredVal Conversion
// ============================================================================

fn js_to_idb_key(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
    depth: usize,
) -> Result<IdbKey, (&'static str, &'static str)> {
    if depth > 64 {
        return Err(("DataError", "Key recursion depth exceeded"));
    }
    if val.is_number() {
        let n = val.number_value(scope).unwrap_or(f64::NAN);
        if n.is_nan() {
            return Err(("DataError", "NaN is not a valid IndexedDB key"));
        }
        return Ok(IdbKey::Number(if n == 0.0 { 0.0 } else { n }));
    }
    if val.is_date()
        && let Ok(d) = v8::Local::<v8::Date>::try_from(val)
    {
        let ms = d.value_of();
        if ms.is_nan() || !ms.is_finite() {
            return Err(("DataError", "Invalid Date is not a valid IndexedDB key"));
        }
        return Ok(IdbKey::Date(if ms == 0.0 { 0.0 } else { ms }));
    }
    if val.is_string() {
        return Ok(IdbKey::String(val.to_rust_string_lossy(scope)));
    }
    if (val.is_array_buffer() || val.is_array_buffer_view())
        && let Some(bytes) = read_array_buffer_view_bytes(scope, val)
    {
        return Ok(IdbKey::Binary(bytes));
    }
    if val.is_array()
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        let len = arr.length();
        let mut items = Vec::with_capacity(len as usize);
        for i in 0..len {
            let has_el = arr.has_index(scope, i).unwrap_or(false);
            if !has_el {
                return Err(("DataError", "Sparse array is not a valid IndexedDB key"));
            }
            let elem = arr
                .get_index(scope, i)
                .ok_or(("DataError", "Missing array key element"))?;
            items.push(js_to_idb_key(scope, elem, depth + 1)?);
        }
        return Ok(IdbKey::Array(items));
    }
    Err(("DataError", "Value is not a valid IndexedDB key"))
}

fn idb_key_to_js<'s>(scope: &mut v8::PinScope<'s, '_>, key: &IdbKey) -> v8::Local<'s, v8::Value> {
    match key {
        IdbKey::Number(n) => v8::Number::new(scope, *n).into(),
        IdbKey::Date(ms) => v8::Date::new(scope, *ms)
            .map(|d| d.into())
            .unwrap_or_else(|| v8::Number::new(scope, *ms).into()),
        IdbKey::String(s) => v8_str(scope, s).into(),
        IdbKey::Binary(b) => {
            if let Some(u8arr) = create_uint8_array_from_slice(scope, b)
                && let Some(ab) = u8arr.buffer(scope)
            {
                ab.into()
            } else {
                v8::ArrayBuffer::new(scope, 0).into()
            }
        }
        IdbKey::Array(items) => {
            let arr = v8::Array::new(scope, items.len() as i32);
            for (i, item) in items.iter().enumerate() {
                let v = idb_key_to_js(scope, item);
                arr.set_index(scope, i as u32, v);
            }
            arr.into()
        }
    }
}

fn js_to_stored_val(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
    depth: usize,
) -> Result<StoredVal, (&'static str, &'static str)> {
    if depth > 64 {
        return Err(("DataError", "Value recursion depth exceeded"));
    }
    if val.is_undefined() {
        return Ok(StoredVal::Undefined);
    }
    if val.is_null() {
        return Ok(StoredVal::Null);
    }
    if val.is_boolean() {
        return Ok(StoredVal::Bool(val.boolean_value(scope)));
    }
    if val.is_number() {
        return Ok(StoredVal::Number(val.number_value(scope).unwrap_or(0.0)));
    }
    if val.is_string() {
        return Ok(StoredVal::String(val.to_rust_string_lossy(scope)));
    }
    if val.is_date()
        && let Ok(d) = v8::Local::<v8::Date>::try_from(val)
    {
        return Ok(StoredVal::Date(d.value_of()));
    }
    if (val.is_array_buffer() || val.is_array_buffer_view())
        && let Some(bytes) = read_array_buffer_view_bytes(scope, val)
    {
        return Ok(StoredVal::Bytes(bytes));
    }
    if val.is_array()
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        let len = arr.length();
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len {
            let el = arr
                .get_index(scope, i)
                .unwrap_or_else(|| v8::undefined(scope).into());
            out.push(js_to_stored_val(scope, el, depth + 1)?);
        }
        return Ok(StoredVal::Array(out));
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(val) {
        if obj.is_function() || obj.is_symbol() {
            return Err((
                "DataCloneError",
                "Function/Symbol cannot be cloned into IndexedDB",
            ));
        }
        let mut fields = Vec::new();
        if let Some(names) = obj.get_own_property_names(scope, v8::GetPropertyNamesArgs::default())
        {
            let len = names.length();
            for i in 0..len {
                if let Some(kv) = names.get_index(scope, i) {
                    let ks = kv.to_rust_string_lossy(scope);
                    let vv = obj
                        .get(scope, kv)
                        .unwrap_or_else(|| v8::undefined(scope).into());
                    fields.push((ks, js_to_stored_val(scope, vv, depth + 1)?));
                }
            }
        }
        return Ok(StoredVal::Object(fields));
    }
    Err(("DataCloneError", "Unsupported value for IndexedDB storage"))
}

fn stored_val_to_js<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    val: &StoredVal,
) -> v8::Local<'s, v8::Value> {
    match val {
        StoredVal::Undefined => v8::undefined(scope).into(),
        StoredVal::Null => v8::null(scope).into(),
        StoredVal::Bool(b) => v8::Boolean::new(scope, *b).into(),
        StoredVal::Number(n) => v8::Number::new(scope, *n).into(),
        StoredVal::String(s) => v8_str(scope, s).into(),
        StoredVal::Date(ms) => v8::Date::new(scope, *ms)
            .map(|d| d.into())
            .unwrap_or_else(|| v8::Number::new(scope, *ms).into()),
        StoredVal::Bytes(b) => create_uint8_array_from_slice(scope, b)
            .map(|u| u.into())
            .unwrap_or_else(|| v8::undefined(scope).into()),
        StoredVal::Array(items) => {
            let arr = v8::Array::new(scope, items.len() as i32);
            for (i, item) in items.iter().enumerate() {
                let v = stored_val_to_js(scope, item);
                arr.set_index(scope, i as u32, v);
            }
            arr.into()
        }
        StoredVal::Object(fields) => {
            let obj = v8::Object::new(scope);
            for (k, v) in fields {
                let kk = v8_str(scope, k);
                let vv = stored_val_to_js(scope, v);
                obj.set(scope, kk.into(), vv);
            }
            obj.into()
        }
    }
}

fn stored_val_to_key(val: &StoredVal) -> Option<IdbKey> {
    match val {
        StoredVal::Number(n) if !n.is_nan() => {
            Some(IdbKey::Number(if *n == 0.0 { 0.0 } else { *n }))
        }
        StoredVal::Date(ms) if ms.is_finite() => {
            Some(IdbKey::Date(if *ms == 0.0 { 0.0 } else { *ms }))
        }
        StoredVal::String(s) => Some(IdbKey::String(s.clone())),
        StoredVal::Bytes(b) => Some(IdbKey::Binary(b.clone())),
        StoredVal::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(stored_val_to_key(it)?);
            }
            Some(IdbKey::Array(out))
        }
        _ => None,
    }
}

fn extract_dotted_val<'a>(mut cur: &'a StoredVal, path: &str) -> Option<&'a StoredVal> {
    if path.is_empty() {
        return Some(cur);
    }
    for seg in path.split('.') {
        match cur {
            StoredVal::Object(fields) => {
                cur = &fields.iter().find(|(k, _)| k == seg)?.1;
            }
            StoredVal::String(s) if seg == "length" => {
                // Handled below only for simple property reads; return None here cleanly.
                let _ = s;
                return None;
            }
            _ => return None,
        }
    }
    Some(cur)
}

fn extract_key_from_path(val: &StoredVal, kp: &KeyPathSpec) -> Option<IdbKey> {
    match kp {
        KeyPathSpec::Single(p) => extract_dotted_val(val, p).and_then(stored_val_to_key),
        KeyPathSpec::Multiple(paths) => {
            let mut keys = Vec::with_capacity(paths.len());
            for p in paths {
                keys.push(extract_dotted_val(val, p).and_then(stored_val_to_key)?);
            }
            Some(IdbKey::Array(keys))
        }
    }
}

fn inject_key_into_path(val: &mut StoredVal, kp: &KeyPathSpec, key: &IdbKey) -> bool {
    let KeyPathSpec::Single(path) = kp else {
        return false;
    };
    let key_sv = match key {
        IdbKey::Number(n) => StoredVal::Number(*n),
        IdbKey::Date(ms) => StoredVal::Date(*ms),
        IdbKey::String(s) => StoredVal::String(s.clone()),
        IdbKey::Binary(b) => StoredVal::Bytes(b.clone()),
        IdbKey::Array(arr) => StoredVal::Array(
            arr.iter()
                .map(|k| match k {
                    IdbKey::Number(n) => StoredVal::Number(*n),
                    IdbKey::Date(ms) => StoredVal::Date(*ms),
                    IdbKey::String(s) => StoredVal::String(s.clone()),
                    IdbKey::Binary(b) => StoredVal::Bytes(b.clone()),
                    IdbKey::Array(_) => StoredVal::Undefined,
                })
                .collect(),
        ),
    };
    let segs: Vec<&str> = path.split('.').collect();
    if segs.is_empty() {
        return false;
    }
    let mut cur = val;
    for (idx, seg) in segs.iter().enumerate() {
        let is_last = idx + 1 == segs.len();
        let StoredVal::Object(fields) = cur else {
            return false;
        };
        if is_last {
            if let Some(pos) = fields.iter().position(|(k, _)| k == seg) {
                fields[pos].1 = key_sv;
            } else {
                fields.push(((*seg).to_string(), key_sv));
            }
            return true;
        }
        let pos = if let Some(p) = fields.iter().position(|(k, _)| k == seg) {
            p
        } else {
            fields.push(((*seg).to_string(), StoredVal::Object(Vec::new())));
            fields.len() - 1
        };
        cur = &mut fields[pos].1;
    }
    false
}

fn parse_key_path_spec(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Option<KeyPathSpec> {
    if val.is_null_or_undefined() {
        return None;
    }
    if val.is_string() {
        return Some(KeyPathSpec::Single(val.to_rust_string_lossy(scope)));
    }
    if val.is_array()
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        let mut out = Vec::with_capacity(arr.length() as usize);
        for i in 0..arr.length() {
            if let Some(el) = arr.get_index(scope, i) {
                out.push(el.to_rust_string_lossy(scope));
            }
        }
        return Some(KeyPathSpec::Multiple(out));
    }
    None
}

fn key_path_to_js<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    kp: Option<&KeyPathSpec>,
) -> v8::Local<'s, v8::Value> {
    match kp {
        None => v8::null(scope).into(),
        Some(KeyPathSpec::Single(s)) => v8_str(scope, s).into(),
        Some(KeyPathSpec::Multiple(v)) => {
            let arr = v8::Array::new(scope, v.len() as i32);
            for (i, s) in v.iter().enumerate() {
                let sv = v8_str(scope, s);
                arr.set_index(scope, i as u32, sv.into());
            }
            arr.into()
        }
    }
}

fn string_list_to_js<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    items: &[String],
) -> v8::Local<'s, v8::Value> {
    let arr = v8::Array::new(scope, items.len() as i32);
    for (i, s) in items.iter().enumerate() {
        let sv = v8_str(scope, s);
        arr.set_index(scope, i as u32, sv.into());
    }
    arr.into()
}

fn parse_query_to_range(
    scope: &mut v8::PinScope<'_, '_>,
    query: v8::Local<'_, v8::Value>,
) -> Result<Option<KeyRangeRecord>, (&'static str, &'static str)> {
    if query.is_null_or_undefined() {
        return Ok(None);
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(query)
        && obj.is_api_wrapper()
    {
        let slot = with_idb_key_range_state(scope, obj, |s| s.gc_slot_id);
        if let Some(id) = slot {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            if let Some(kr) = g.storage.key_ranges.get(&id) {
                return Ok(Some(kr.clone()));
            }
        }
    }
    let key = js_to_idb_key(scope, query, 0)?;
    Ok(Some(KeyRangeRecord {
        lower: Some(key.clone()),
        upper: Some(key),
        lower_open: false,
        upper_open: false,
    }))
}

fn rebuild_store_indexes(store: &mut IdbStoreData) -> Result<(), (&'static str, String)> {
    for idx in store.indexes.values_mut() {
        idx.entries.clear();
        for (pk, val) in &store.records {
            let Some(extracted) = extract_dotted_or_multi(val, &idx.key_path) else {
                continue;
            };
            let keys_to_add = if idx.multi_entry
                && let StoredVal::Array(arr) = extracted
            {
                let mut seen = Vec::new();
                for item in arr {
                    if let Some(k) = stored_val_to_key(item)
                        && !seen.contains(&k)
                    {
                        seen.push(k);
                    }
                }
                seen
            } else if let Some(k) = extract_key_from_path(val, &idx.key_path) {
                vec![k]
            } else {
                Vec::new()
            };
            for ik in keys_to_add {
                if idx.unique && idx.entries.iter().any(|(existing, _)| existing == &ik) {
                    return Err((
                        "ConstraintError",
                        format!("Unique index '{}' violated during rebuild", idx.name),
                    ));
                }
                idx.entries.push((ik, pk.clone()));
            }
        }
        idx.entries
            .sort_by(|(ka, pa), (kb, pb)| ka.cmp_key(kb).then_with(|| pa.cmp_key(pb)));
    }
    Ok(())
}

fn extract_dotted_or_multi<'a>(val: &'a StoredVal, kp: &KeyPathSpec) -> Option<&'a StoredVal> {
    match kp {
        KeyPathSpec::Single(p) => extract_dotted_val(val, p),
        KeyPathSpec::Multiple(_) => None,
    }
}

fn index_entries_for_record(val: &StoredVal, idx: &IdbIndexData) -> Vec<IdbKey> {
    if idx.multi_entry
        && let KeyPathSpec::Single(p) = &idx.key_path
        && let Some(StoredVal::Array(arr)) = extract_dotted_val(val, p)
    {
        let mut out = Vec::new();
        for item in arr {
            if let Some(k) = stored_val_to_key(item)
                && !out.contains(&k)
            {
                out.push(k);
            }
        }
        return out;
    }
    extract_key_from_path(val, &idx.key_path)
        .into_iter()
        .collect()
}

fn store_put_or_add(
    store: &mut IdbStoreData,
    mut val: StoredVal,
    explicit_key: Option<IdbKey>,
    no_overwrite: bool,
) -> Result<IdbKey, (&'static str, String)> {
    let key = if let Some(kp) = &store.key_path {
        if explicit_key.is_some() {
            return Err((
                "DataError",
                "Explicit key not allowed on store with keyPath".to_string(),
            ));
        }
        if let Some(k) = extract_key_from_path(&val, kp) {
            if store.auto_increment
                && let IdbKey::Number(n) = k
                && n >= store.next_key as f64
                && n.is_finite()
            {
                store.next_key = (n.floor() as i64).saturating_add(1);
            }
            k
        } else if store.auto_increment {
            let next_id = store.next_key;
            store.next_key = store.next_key.saturating_add(1);
            let k = IdbKey::Number(next_id as f64);
            if !inject_key_into_path(&mut val, kp, &k) {
                return Err((
                    "DataError",
                    "Cannot inject generated key into value keyPath".to_string(),
                ));
            }
            k
        } else {
            return Err((
                "DataError",
                "Value missing required keyPath property".to_string(),
            ));
        }
    } else if let Some(k) = explicit_key {
        if store.auto_increment
            && let IdbKey::Number(n) = &k
            && *n >= store.next_key as f64
            && n.is_finite()
        {
            store.next_key = (n.floor() as i64).saturating_add(1);
        }
        k
    } else if store.auto_increment {
        let next_id = store.next_key;
        store.next_key = store.next_key.saturating_add(1);
        IdbKey::Number(next_id as f64)
    } else {
        return Err((
            "DataError",
            "No key provided for out-of-line store".to_string(),
        ));
    };

    let existing_pos = store.records.iter().position(|(pk, _)| pk == &key);
    if no_overwrite && existing_pos.is_some() {
        return Err((
            "ConstraintError",
            "Key already exists in object store".to_string(),
        ));
    }

    // Check unique constraints on all indexes before committing mutation.
    for idx in store.indexes.values() {
        if !idx.unique {
            continue;
        }
        let new_iks = index_entries_for_record(&val, idx);
        for ik in new_iks {
            if idx
                .entries
                .iter()
                .any(|(existing_ik, existing_pk)| existing_ik == &ik && existing_pk != &key)
            {
                return Err((
                    "ConstraintError",
                    format!("Unique index '{}' constraint violated", idx.name),
                ));
            }
        }
    }

    // Update primary records.
    match existing_pos {
        Some(pos) => store.records[pos].1 = val.clone(),
        None => {
            store.records.push((key.clone(), val.clone()));
            store.records.sort_by(|(ka, _), (kb, _)| ka.cmp_key(kb));
        }
    }

    // Update indexes.
    for idx in store.indexes.values_mut() {
        idx.entries.retain(|(_, pk)| pk != &key);
        for ik in index_entries_for_record(&val, idx) {
            idx.entries.push((ik, key.clone()));
        }
        idx.entries
            .sort_by(|(ka, pa), (kb, pb)| ka.cmp_key(kb).then_with(|| pa.cmp_key(pb)));
    }

    Ok(key)
}

fn store_delete_range(store: &mut IdbStoreData, range: &KeyRangeRecord) {
    let mut removed_pks = BTreeSet::new();
    store.records.retain(|(pk, _)| {
        if range.includes(pk) {
            removed_pks.insert(pk.clone());
            false
        } else {
            true
        }
    });
    if !removed_pks.is_empty() {
        for idx in store.indexes.values_mut() {
            idx.entries.retain(|(_, pk)| !removed_pks.contains(pk));
        }
    }
}

// ============================================================================
// Web Storage (`Storage` + `StorageEvent`)
// ============================================================================

fn wrap_storage_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    kind: StorageKind,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "Storage").expect("Storage template registered");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle
        .0
        .borrow_mut()
        .storage
        .storages
        .insert(slot_id, StorageWrapperRecord { kind });
    let state = StorageState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let raw_obj = wrap_new_storage_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, raw_obj, slot_id);

    // Wrap in JS Proxy so bracket property access (`localStorage["x"] = "1"`, `delete localStorage["x"]`)
    // preserves `instanceof Storage` and delegates to WebIDL Storage methods cleanly.
    let src = v8_str(
        scope,
        "(function(t) { return new Proxy(t, {
            get(target, prop) {
                if (typeof prop === 'symbol') return Reflect.get(target, prop, target);
                if (prop in target) {
                    const v = Reflect.get(target, prop, target);
                    return typeof v === 'function' ? v.bind(target) : v;
                }
                const item = target.getItem(String(prop));
                return item === null ? undefined : item;
            },
            set(target, prop, value) {
                if (typeof prop === 'symbol') return false;
                target.setItem(String(prop), String(value));
                return true;
            },
            has(target, prop) {
                if (prop in target) return true;
                return typeof prop !== 'symbol' && target.getItem(String(prop)) !== null;
            },
            deleteProperty(target, prop) {
                if (typeof prop !== 'symbol') target.removeItem(String(prop));
                return true;
            },
            ownKeys(target) {
                const keys = [];
                for (let i = 0; i < target.length; i++) keys.push(target.key(i));
                return keys;
            },
            getOwnPropertyDescriptor(target, prop) {
                if (typeof prop === 'symbol') return undefined;
                const val = target.getItem(String(prop));
                if (val === null) return undefined;
                return { enumerable: true, configurable: true, writable: true, value: val };
            }
        }); })",
    );
    if let Some(script) = v8::Script::compile(scope, src, None)
        && let Some(fn_val) = script.run(scope)
        && let Ok(proxy_fn) = v8::Local::<v8::Function>::try_from(fn_val)
    {
        let recv = v8::undefined(scope);
        if let Some(proxied) = proxy_fn.call(scope, recv.into(), &[raw_obj.into()])
            && let Ok(p_obj) = v8::Local::<v8::Object>::try_from(proxied)
        {
            return p_obj;
        }
    }
    raw_obj
}

fn storage_kind_of(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Option<StorageKind> {
    let slot = with_storage_state_checked(scope, this)?;
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    handle
        .0
        .borrow()
        .storage
        .storages
        .get(&slot)
        .map(|r| r.kind)
}

fn with_storage_state_checked(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<u64> {
    crate::graphics_host_webidl::with_storage_state(scope, obj, |s| s.gc_slot_id)
}

fn storage_read_map(
    scope: &mut v8::PinScope<'_, '_>,
    kind: StorageKind,
) -> (String, bool, BTreeMap<String, String>, bool) {
    match kind {
        StorageKind::Local => load_local_map(scope),
        StorageKind::Session => {
            let (_, caller, _, _) = current_host_context(scope);
            let origin = caller.origin.clone();
            let priv_b = caller.private_browsing;
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            let map = g
                .storage
                .session_stores
                .get(&(origin.clone(), priv_b))
                .cloned()
                .unwrap_or_default();
            (origin, priv_b, map, false)
        }
    }
}

fn storage_length_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    let (_, _, map, _) = storage_read_map(scope, kind);
    rv.set(v8::Integer::new_from_unsigned(scope, map.len() as u32).into());
}

fn storage_key_fn(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    let idx = args.get(0).uint32_value(scope).unwrap_or(u32::MAX) as usize;
    let (_, _, map, _) = storage_read_map(scope, kind);
    if let Some(k) = map.keys().nth(idx) {
        rv.set(v8_str(scope, k).into());
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn storage_get_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "Storage.getItem requires 1 argument");
        return;
    }
    let key = args.get(0).to_rust_string_lossy(scope);
    let (_, _, map, _) = storage_read_map(scope, kind);
    if let Some(v) = map.get(&key) {
        rv.set(v8_str(scope, v).into());
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn storage_set_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "Storage.setItem requires 2 arguments");
        return;
    }
    let key = args.get(0).to_rust_string_lossy(scope);
    let val = args.get(1).to_rust_string_lossy(scope);
    let (origin, priv_b, mut map, backed_by_sink) = storage_read_map(scope, kind);
    map.insert(key.clone(), val.clone());
    if storage_map_utf16_bytes(&map) > WEB_STORAGE_QUOTA_BYTES {
        throw_dom_exception(
            scope,
            "QuotaExceededError",
            "Web Storage 5 MiB UTF-16 quota exceeded",
        );
        return;
    }
    match kind {
        StorageKind::Local => {
            if backed_by_sink {
                let (sink, caller, _, _) = current_host_context(scope);
                let keys: Vec<String> = map.keys().cloned().collect();
                let manifest = serde_json::to_vec(&keys).unwrap_or_default();
                let mut sb = sink.borrow_mut();
                let set_res = sb
                    .storage_set(&caller, StorageAreaKind::LocalStorage, &key, val.as_bytes())
                    .and_then(|()| {
                        sb.storage_set(
                            &caller,
                            StorageAreaKind::LocalStorage,
                            WEB_STORAGE_KEYS_MANIFEST,
                            &manifest,
                        )
                    });
                if let Err(e) = set_res {
                    let name = if matches!(e, CapabilityError::TooLarge) {
                        "QuotaExceededError"
                    } else {
                        "OperationError"
                    };
                    drop(sb);
                    throw_dom_exception(scope, name, &e.to_string());
                }
            } else {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow_mut()
                    .storage
                    .local_fallback
                    .insert((origin, priv_b), map);
            }
        }
        StorageKind::Session => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            handle
                .0
                .borrow_mut()
                .storage
                .session_stores
                .insert((origin, priv_b), map);
        }
    }
}

fn storage_remove_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "Storage.removeItem requires 1 argument");
        return;
    }
    let key = args.get(0).to_rust_string_lossy(scope);
    let (origin, priv_b, mut map, backed_by_sink) = storage_read_map(scope, kind);
    map.remove(&key);
    match kind {
        StorageKind::Local => {
            if backed_by_sink {
                let (sink, caller, _, _) = current_host_context(scope);
                let keys: Vec<String> = map.keys().cloned().collect();
                let manifest = serde_json::to_vec(&keys).unwrap_or_default();
                let mut sb = sink.borrow_mut();
                let _ = sb.storage_remove(&caller, StorageAreaKind::LocalStorage, &key);
                let _ = sb.storage_set(
                    &caller,
                    StorageAreaKind::LocalStorage,
                    WEB_STORAGE_KEYS_MANIFEST,
                    &manifest,
                );
            } else {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow_mut()
                    .storage
                    .local_fallback
                    .insert((origin, priv_b), map);
            }
        }
        StorageKind::Session => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            handle
                .0
                .borrow_mut()
                .storage
                .session_stores
                .insert((origin, priv_b), map);
        }
    }
}

fn storage_clear(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(kind) = storage_kind_of(scope, args.this()) else {
        throw_type_error(scope, "Invalid Storage receiver");
        return;
    };
    let (origin, priv_b, _, backed_by_sink) = storage_read_map(scope, kind);
    match kind {
        StorageKind::Local => {
            if backed_by_sink {
                let (sink, caller, _, _) = current_host_context(scope);
                let _ = sink
                    .borrow_mut()
                    .storage_clear(&caller, StorageAreaKind::LocalStorage);
            } else {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow_mut()
                    .storage
                    .local_fallback
                    .remove(&(origin, priv_b));
            }
        }
        StorageKind::Session => {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            handle
                .0
                .borrow_mut()
                .storage
                .session_stores
                .remove(&(origin, priv_b));
        }
    }
}

fn storage_event_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "StorageEvent constructor requires type");
        return;
    }
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let tmpl = get_graphics_template(scope, "StorageEvent").expect("StorageEvent template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let state = StorageEventState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_storage_event_with_template(scope, tmpl, state, None);
    let t_k = v8_str(scope, "type");
    let t_v = v8_str(scope, &ev_type);
    let _ = obj.create_data_property(scope, t_k.into(), t_v.into());
    if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        for field in [
            "key",
            "oldValue",
            "newValue",
            "url",
            "storageArea",
            "bubbles",
            "cancelable",
        ] {
            if let Some(val) = get_obj_prop(scope, init, field) {
                let fk = v8_str(scope, field);
                let _ = obj.create_data_property(scope, fk.into(), val);
            }
        }
    }
    rv.set(obj.into());
}

// ============================================================================
// IDBVersionChangeEvent & IDBKeyRange
// ============================================================================

fn spawn_idb_version_change_event<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ev_type: &str,
    old_version: u64,
    new_version: Option<u64>,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "IDBVersionChangeEvent")
        .expect("IDBVersionChangeEvent template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let state = IDBVersionChangeEventState {
        gc_slot_id: slot_id,
        old_version,
        new_version,
        ..Default::default()
    };
    let obj = wrap_new_idb_version_change_event_with_template(scope, tmpl, state, None);
    let tk = v8_str(scope, "type");
    let tv = v8_str(scope, ev_type);
    let _ = obj.create_data_property(scope, tk.into(), tv.into());
    let ok = v8_str(scope, "oldVersion");
    let ov = v8::Number::new(scope, old_version as f64);
    let _ = obj.create_data_property(scope, ok.into(), ov.into());
    let nk = v8_str(scope, "newVersion");
    let nv: v8::Local<v8::Value> = match new_version {
        Some(v) => v8::Number::new(scope, v as f64).into(),
        None => v8::null(scope).into(),
    };
    let _ = obj.create_data_property(scope, nk.into(), nv);
    obj
}

fn idb_version_change_event_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "IDBVersionChangeEvent requires type");
        return;
    }
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let (old_v, new_v) = if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        let ov = get_obj_prop_u64(scope, init, "oldVersion").unwrap_or(0);
        let nv = get_obj_prop_u64(scope, init, "newVersion");
        (ov, nv)
    } else {
        (0, None)
    };
    rv.set(spawn_idb_version_change_event(scope, &ev_type, old_v, new_v).into());
}

fn spawn_key_range<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: KeyRangeRecord,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "IDBKeyRange").expect("IDBKeyRange template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle
        .0
        .borrow_mut()
        .storage
        .key_ranges
        .insert(slot_id, rec);
    let state = IDBKeyRangeState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_idb_key_range_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn kr_only(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(k) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(scope, "DataError", "Invalid key for IDBKeyRange.only");
        return;
    };
    let obj = spawn_key_range(
        scope,
        KeyRangeRecord {
            lower: Some(k.clone()),
            upper: Some(k),
            lower_open: false,
            upper_open: false,
        },
    );
    rv.set(obj.into());
}

fn kr_lower_bound(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(k) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Invalid lower key for IDBKeyRange.lowerBound",
        );
        return;
    };
    let open = args.length() > 1 && args.get(1).boolean_value(scope);
    let obj = spawn_key_range(
        scope,
        KeyRangeRecord {
            lower: Some(k),
            upper: None,
            lower_open: open,
            upper_open: true,
        },
    );
    rv.set(obj.into());
}

fn kr_upper_bound(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(k) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Invalid upper key for IDBKeyRange.upperBound",
        );
        return;
    };
    let open = args.length() > 1 && args.get(1).boolean_value(scope);
    let obj = spawn_key_range(
        scope,
        KeyRangeRecord {
            lower: None,
            upper: Some(k),
            lower_open: true,
            upper_open: open,
        },
    );
    rv.set(obj.into());
}

fn kr_bound(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(lower) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Invalid lower key for IDBKeyRange.bound",
        );
        return;
    };
    let Ok(upper) = js_to_idb_key(scope, args.get(1), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Invalid upper key for IDBKeyRange.bound",
        );
        return;
    };
    let lower_open = args.length() > 2 && args.get(2).boolean_value(scope);
    let upper_open = args.length() > 3 && args.get(3).boolean_value(scope);
    let ord = lower.cmp_key(&upper);
    if ord == Ordering::Greater || (ord == Ordering::Equal && (lower_open || upper_open)) {
        throw_dom_exception(
            scope,
            "DataError",
            "IDBKeyRange lower bound exceeds upper bound",
        );
        return;
    }
    let obj = spawn_key_range(
        scope,
        KeyRangeRecord {
            lower: Some(lower),
            upper: Some(upper),
            lower_open,
            upper_open,
        },
    );
    rv.set(obj.into());
}

fn kr_prop_lower(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = with_idb_key_range_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let low = handle
        .0
        .borrow()
        .storage
        .key_ranges
        .get(&id)
        .and_then(|r| r.lower.clone());
    match low {
        Some(k) => rv.set(idb_key_to_js(scope, &k)),
        None => rv.set(v8::undefined(scope).into()),
    }
}

fn kr_prop_upper(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = with_idb_key_range_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let up = handle
        .0
        .borrow()
        .storage
        .key_ranges
        .get(&id)
        .and_then(|r| r.upper.clone());
    match up {
        Some(k) => rv.set(idb_key_to_js(scope, &k)),
        None => rv.set(v8::undefined(scope).into()),
    }
}

fn kr_prop_lower_open(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = with_idb_key_range_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let b = handle
        .0
        .borrow()
        .storage
        .key_ranges
        .get(&id)
        .map(|r| r.lower_open)
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn kr_prop_upper_open(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = with_idb_key_range_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let b = handle
        .0
        .borrow()
        .storage
        .key_ranges
        .get(&id)
        .map(|r| r.upper_open)
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn kr_includes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = with_idb_key_range_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let Ok(k) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Invalid key passed to IDBKeyRange.includes",
        );
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let inc = handle
        .0
        .borrow()
        .storage
        .key_ranges
        .get(&id)
        .map(|r| r.includes(&k))
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, inc).into());
}

// ============================================================================
// IDB Microtask Event Runner & Transaction Lifecycle
// ============================================================================

fn enqueue_idb_task(scope: &mut v8::PinScope<'_, '_>, task: IdbPendingTask) {
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle.0.borrow_mut().storage.pending_tasks.push_back(task);
    }
    if let Some(ft) = v8::Function::new(scope, idb_microtask_runner) {
        scope.enqueue_microtask(ft);
    }
}

fn idb_microtask_runner(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let task = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        g.storage.pending_tasks.pop_front()
    };
    let Some(task) = task else {
        return;
    };

    match task {
        IdbPendingTask::FinishOpenNoUpgrade {
            req_slot,
            req_js,
            db_slot: _,
            db_js,
        } => {
            {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                    let dv: v8::Local<v8::Value> = v8::Local::new(scope, &db_js).into();
                    req.result_val = Some(v8::Global::new(scope, dv));
                }
            }
            let req_obj = v8::Local::new(scope, &req_js);
            let ev = create_event_object(scope, "success", &[]);
            dispatch_event_on_object(scope, req_obj, ev);
        }
        IdbPendingTask::RunOpenUpgrade {
            req_slot,
            req_js,
            db_slot,
            db_js,
            tx_slot,
            tx_js,
            old_version,
            new_version,
        } => {
            {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                    let dv: v8::Local<v8::Value> = v8::Local::new(scope, &db_js).into();
                    req.result_val = Some(v8::Global::new(scope, dv));
                    req.tx_slot = Some(tx_slot);
                    req.tx_val = Some(tx_js.clone());
                }
            }
            let req_obj = v8::Local::new(scope, &req_js);
            let ev = spawn_idb_version_change_event(
                scope,
                "upgradeneeded",
                old_version,
                Some(new_version),
            );
            dispatch_event_on_object(scope, req_obj, ev);

            // Check whether upgrade tx was aborted inside onupgradeneeded.
            let tx_state = {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow()
                    .storage
                    .idb_txs
                    .get(&tx_slot)
                    .map(|t| t.state)
                    .unwrap_or(TxState::Aborted)
            };
            if tx_state == TxState::Active {
                let pending = {
                    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                    handle
                        .0
                        .borrow()
                        .storage
                        .idb_txs
                        .get(&tx_slot)
                        .map(|t| t.pending_requests)
                        .unwrap_or(0)
                };
                if pending == 0 {
                    finalize_commit_tx(scope, tx_slot);
                    {
                        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                        let mut g = handle.0.borrow_mut();
                        if let Some(db) = g.storage.idb_dbs.get_mut(&db_slot) {
                            db.active_versionchange_tx = None;
                        }
                        if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                            req.tx_slot = None;
                            req.tx_val = None;
                        }
                    }
                    let ev_s = create_event_object(scope, "success", &[]);
                    dispatch_event_on_object(scope, req_obj, ev_s);
                } else {
                    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                    let mut g = handle.0.borrow_mut();
                    if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
                        tx.open_req_on_commit = Some((req_slot, req_js.clone()));
                    }
                }
            } else if tx_state == TxState::Finished {
                {
                    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                    let mut g = handle.0.borrow_mut();
                    if let Some(db) = g.storage.idb_dbs.get_mut(&db_slot) {
                        db.active_versionchange_tx = None;
                    }
                    if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                        req.tx_slot = None;
                        req.tx_val = None;
                    }
                }
                let ev_s = create_event_object(scope, "success", &[]);
                dispatch_event_on_object(scope, req_obj, ev_s);
            } else {
                // Aborted
                {
                    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                    let mut g = handle.0.borrow_mut();
                    if let Some(db) = g.storage.idb_dbs.get_mut(&db_slot) {
                        db.active_versionchange_tx = None;
                    }
                    if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                        req.error_name = Some("AbortError".to_string());
                        req.error_msg = Some("Versionchange transaction aborted".to_string());
                        req.result_val = None;
                        req.tx_slot = None;
                        req.tx_val = None;
                    }
                }
                let b = v8::Boolean::new(scope, true).into();
                let ev_e =
                    create_event_object(scope, "error", &[("bubbles", b), ("cancelable", b)]);
                dispatch_event_on_object(scope, req_obj, ev_e);
            }
        }
        IdbPendingTask::FinishDelete {
            req_slot,
            req_js,
            old_version,
        } => {
            {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                    let undef: v8::Local<v8::Value> = v8::undefined(scope).into();
                    req.result_val = Some(v8::Global::new(scope, undef));
                }
            }
            let _ = old_version;
            let req_obj = v8::Local::new(scope, &req_js);
            let ev = create_event_object(scope, "success", &[]);
            dispatch_event_on_object(scope, req_obj, ev);
        }
        IdbPendingTask::OpenError {
            req_slot,
            req_js,
            err_name,
            err_msg,
        } => {
            {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                    req.error_name = Some(err_name.to_string());
                    req.error_msg = Some(err_msg);
                }
            }
            let req_obj = v8::Local::new(scope, &req_js);
            let b = v8::Boolean::new(scope, true).into();
            let ev = create_event_object(scope, "error", &[("bubbles", b), ("cancelable", b)]);
            dispatch_event_on_object(scope, req_obj, ev);
        }
        IdbPendingTask::CompleteRequest {
            req_slot,
            req_js,
            tx_slot,
        } => {
            {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                }
            }
            let req_obj = v8::Local::new(scope, &req_js);
            let ev = create_event_object(scope, "success", &[]);
            dispatch_event_on_object(scope, req_obj, ev);
            decrement_tx_pending_and_maybe_commit(scope, tx_slot);
        }
        IdbPendingTask::FailRequest {
            req_slot,
            req_js,
            tx_slot,
        } => {
            let (err_name, err_msg) = {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                let mut g = handle.0.borrow_mut();
                if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                    req.ready_state = ReqReadyState::Done;
                    (
                        req.error_name
                            .clone()
                            .unwrap_or_else(|| "UnknownError".to_string()),
                        req.error_msg.clone().unwrap_or_default(),
                    )
                } else {
                    ("UnknownError".to_string(), String::new())
                }
            };
            let req_obj = v8::Local::new(scope, &req_js);
            let b = v8::Boolean::new(scope, true).into();
            let ev = create_event_object(scope, "error", &[("bubbles", b), ("cancelable", b)]);
            let not_prevented = dispatch_event_on_object(scope, req_obj, ev);
            // W3C IndexedDB: if error event wasn't preventDefault()ed, abort transaction and rollback!
            let tx_still_active = {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow()
                    .storage
                    .idb_txs
                    .get(&tx_slot)
                    .map(|t| matches!(t.state, TxState::Active | TxState::Inactive))
                    .unwrap_or(false)
            };
            if not_prevented && tx_still_active {
                abort_tx_with_reason(scope, tx_slot, Some(err_name), Some(err_msg));
            } else {
                decrement_tx_pending_and_maybe_commit(scope, tx_slot);
            }
        }
        IdbPendingTask::AutoCommitTx { tx_slot } => {
            let should_commit = {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle
                    .0
                    .borrow()
                    .storage
                    .idb_txs
                    .get(&tx_slot)
                    .map(|t| t.state == TxState::Active && t.pending_requests == 0)
                    .unwrap_or(false)
            };
            if should_commit {
                finalize_commit_tx(scope, tx_slot);
            }
        }
    }
}

fn decrement_tx_pending_and_maybe_commit(scope: &mut v8::PinScope<'_, '_>, tx_slot: u64) {
    let need_commit = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
            tx.pending_requests = tx.pending_requests.saturating_sub(1);
            tx.state == TxState::Active && tx.pending_requests == 0
        } else {
            false
        }
    };
    if need_commit {
        enqueue_idb_task(scope, IdbPendingTask::AutoCommitTx { tx_slot });
    }
}

fn finalize_commit_tx(scope: &mut v8::PinScope<'_, '_>, tx_slot: u64) {
    let commit_info = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
            return;
        };
        if tx.state == TxState::Aborted || tx.state == TxState::Finished {
            return;
        }
        tx.state = TxState::Finished;
        let working = tx.working_db.clone();
        let db_slot = tx.db_slot;
        let mode = tx.mode.clone();
        let origin = tx.origin.clone();
        let priv_b = tx.private_browsing;
        let tx_js = tx.tx_js.take();
        let db_js = tx.db_js.take();
        let open_req_on_commit = tx.open_req_on_commit.take();
        if let Some(db) = g.storage.idb_dbs.get_mut(&db_slot) {
            db.cached_db = working.clone();
            db.version = working.version;
            if db.active_versionchange_tx == Some(tx_slot) {
                db.active_versionchange_tx = None;
            }
        }
        Some((
            working,
            mode,
            origin,
            priv_b,
            tx_js,
            db_js,
            open_req_on_commit,
        ))
    };
    let Some((working, mode, origin, priv_b, tx_js, db_js, open_req_on_commit)) = commit_info
    else {
        return;
    };
    if mode != "readonly" {
        idb_save_db(scope, &origin, priv_b, &working);
    }
    if let Some(tx_global) = tx_js {
        let tx_obj = v8::Local::new(scope, &tx_global);
        let ev = create_event_object(scope, "complete", &[]);
        dispatch_event_on_object(scope, tx_obj, ev);
    }
    if let Some((open_req_slot, open_req_js)) = open_req_on_commit {
        {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let mut g = handle.0.borrow_mut();
            if let Some(req) = g.storage.idb_reqs.get_mut(&open_req_slot) {
                req.ready_state = ReqReadyState::Done;
                if let Some(dg) = &db_js {
                    let dv: v8::Local<v8::Value> = v8::Local::new(scope, dg).into();
                    req.result_val = Some(v8::Global::new(scope, dv));
                }
                req.tx_slot = None;
                req.tx_val = None;
            }
        }
        let open_req_obj = v8::Local::new(scope, &open_req_js);
        let ev = create_event_object(scope, "success", &[]);
        dispatch_event_on_object(scope, open_req_obj, ev);
    }
}

fn abort_tx_with_reason(
    scope: &mut v8::PinScope<'_, '_>,
    tx_slot: u64,
    err_name: Option<String>,
    err_msg: Option<String>,
) {
    let abort_info = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
            return;
        };
        if tx.state == TxState::Aborted || tx.state == TxState::Finished {
            return;
        }
        tx.state = TxState::Aborted;
        tx.working_db = tx.pre_tx_snapshot.clone();
        tx.error_name = err_name.or_else(|| Some("AbortError".to_string()));
        tx.error_msg = err_msg.or_else(|| Some("Transaction aborted".to_string()));
        let db_slot = tx.db_slot;
        let snap = tx.pre_tx_snapshot.clone();
        let tx_js = tx.tx_js.take();
        let db_js = tx.db_js.take();
        if let Some(db) = g.storage.idb_dbs.get_mut(&db_slot) {
            db.cached_db = snap;
            db.version = db.cached_db.version;
            if db.active_versionchange_tx == Some(tx_slot) {
                db.active_versionchange_tx = None;
            }
        }
        Some((tx_js, db_js))
    };
    if let Some((Some(tx_global), _)) = abort_info {
        let tx_obj = v8::Local::new(scope, &tx_global);
        let b = v8::Boolean::new(scope, true).into();
        let ev = create_event_object(scope, "abort", &[("bubbles", b)]);
        dispatch_event_on_object(scope, tx_obj, ev);
    }
}

// ============================================================================
// IDBFactory, IDBRequest, IDBOpenDBRequest, IDBDatabase, IDBTransaction
// ============================================================================

fn spawn_idb_request<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    source: Option<v8::Local<'_, v8::Value>>,
    tx_slot: Option<u64>,
    tx_obj: Option<v8::Local<'_, v8::Object>>,
    is_open: bool,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl_name = if is_open {
        "IDBOpenDBRequest"
    } else {
        "IDBRequest"
    };
    let tmpl = get_graphics_template(scope, tmpl_name).expect("IDBRequest template registered");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let rec = IdbRequestRecord {
        ready_state: ReqReadyState::Pending,
        result_val: None,
        error_name: None,
        error_msg: None,
        source_val: source.map(|v| v8::Global::new(scope, v)),
        tx_slot,
        tx_val: tx_obj.map(|v| v8::Global::new(scope, v)),
        is_open_req: is_open,
    };
    handle.0.borrow_mut().storage.idb_reqs.insert(slot_id, rec);

    let obj = if is_open {
        let st = IDBOpenDBRequestState {
            gc_slot_id: slot_id,
            ..Default::default()
        };
        wrap_new_idb_open_db_request_with_template(scope, tmpl, st, None)
    } else {
        let st = IDBRequestState {
            gc_slot_id: slot_id,
            ..Default::default()
        };
        wrap_new_idb_request_with_template(scope, tmpl, st, None)
    };
    register_weak_slot(scope, obj, slot_id);
    let pk_k = v8_str(scope, "__gh_idb_req_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    let sv = v8::Number::new(scope, slot_id as f64);
    obj.set_private(scope, pk, sv.into());
    (slot_id, obj)
}

fn spawn_idb_database<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: IdbDbHandleRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl =
        get_graphics_template(scope, "IDBDatabase").expect("IDBDatabase template registered");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let name = rec.db_name.clone();
    let version = rec.version;
    handle.0.borrow_mut().storage.idb_dbs.insert(slot_id, rec);
    let st = IDBDatabaseState {
        gc_slot_id: slot_id,
        name,
        version,
        ..Default::default()
    };
    let obj = wrap_new_idb_database_with_template(scope, tmpl, st, None);
    register_weak_slot(scope, obj, slot_id);
    (slot_id, obj)
}

fn spawn_idb_transaction<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    mut rec: IdbTxRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl =
        get_graphics_template(scope, "IDBTransaction").expect("IDBTransaction template registered");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let _ = &rec.durability;
    let st = IDBTransactionState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_idb_transaction_with_template(scope, tmpl, st, None);
    rec.tx_js = Some(v8::Global::new(scope, obj));
    handle.0.borrow_mut().storage.idb_txs.insert(slot_id, rec);
    register_weak_slot(scope, obj, slot_id);
    (slot_id, obj)
}

fn idb_factory_open(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "IDBFactory.open requires database name");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let req_version: Option<u64> = if args.length() > 1 && !args.get(1).is_undefined() {
        let Some(v) = args.get(1).number_value(scope) else {
            throw_type_error(scope, "Invalid version");
            return;
        };
        if v.is_nan() || !v.is_finite() || v < 1.0 {
            throw_type_error(scope, "IDBFactory.open version must be a positive integer");
            return;
        }
        Some(v as u64)
    } else {
        None
    };

    let (_, caller, _, _) = current_host_context(scope);
    let origin = caller.origin.clone();
    let priv_b = caller.private_browsing;
    let existing = idb_load_db(scope, &origin, priv_b, &name);

    let (req_slot, req_obj) = spawn_idb_request(scope, None, None, None, true);
    let req_js = v8::Global::new(scope, req_obj);

    let old_version = existing.as_ref().map(|d| d.version).unwrap_or(0);
    let target_version = req_version.unwrap_or(if old_version == 0 { 1 } else { old_version });

    if target_version < old_version {
        enqueue_idb_task(
            scope,
            IdbPendingTask::OpenError {
                req_slot,
                req_js,
                err_name: "VersionError",
                err_msg: format!(
                    "Requested version ({target_version}) is less than existing version ({old_version})"
                ),
            },
        );
        rv.set(req_obj.into());
        return;
    }

    let needs_upgrade = target_version > old_version;
    let mut db_data = existing.unwrap_or(IdbDbData {
        name: name.clone(),
        version: target_version,
        stores: BTreeMap::new(),
    });
    let pre_snapshot = db_data.clone();
    db_data.version = target_version;

    let db_rec = IdbDbHandleRecord {
        db_name: name.clone(),
        origin: origin.clone(),
        private_browsing: priv_b,
        version: target_version,
        closed: false,
        active_versionchange_tx: None,
        cached_db: db_data.clone(),
    };
    let (db_slot, db_obj) = spawn_idb_database(scope, db_rec);
    let db_js = v8::Global::new(scope, db_obj);

    if needs_upgrade {
        let store_names: Vec<String> = db_data.stores.keys().cloned().collect();
        let tx_rec = IdbTxRecord {
            db_slot,
            db_name: name,
            origin,
            private_browsing: priv_b,
            mode: "versionchange".to_string(),
            durability: "default".to_string(),
            store_names,
            state: TxState::Active,
            working_db: db_data,
            pre_tx_snapshot: pre_snapshot,
            pending_requests: 0,
            error_name: None,
            error_msg: None,
            tx_js: None,
            db_js: Some(db_js.clone()),
            open_req_on_commit: None,
        };
        let (tx_slot, tx_obj) = spawn_idb_transaction(scope, tx_rec);
        {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            if let Some(db) = handle.0.borrow_mut().storage.idb_dbs.get_mut(&db_slot) {
                db.active_versionchange_tx = Some(tx_slot);
            }
        }
        let tx_js = v8::Global::new(scope, tx_obj);
        enqueue_idb_task(
            scope,
            IdbPendingTask::RunOpenUpgrade {
                req_slot,
                req_js,
                db_slot,
                db_js,
                tx_slot,
                tx_js,
                old_version,
                new_version: target_version,
            },
        );
    } else {
        enqueue_idb_task(
            scope,
            IdbPendingTask::FinishOpenNoUpgrade {
                req_slot,
                req_js,
                db_slot,
                db_js,
            },
        );
    }
    rv.set(req_obj.into());
}

fn idb_factory_delete_db(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "IDBFactory.deleteDatabase requires name");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let (_, caller, _, _) = current_host_context(scope);
    let old_version = idb_delete_db(scope, &caller.origin, caller.private_browsing, &name);
    let (req_slot, req_obj) = spawn_idb_request(scope, None, None, None, true);
    let req_js = v8::Global::new(scope, req_obj);
    enqueue_idb_task(
        scope,
        IdbPendingTask::FinishDelete {
            req_slot,
            req_js,
            old_version,
        },
    );
    rv.set(req_obj.into());
}

fn idb_factory_databases(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, caller, _, _) = current_host_context(scope);
    let cat = idb_load_catalog(scope, &caller.origin, caller.private_browsing);
    let arr = v8::Array::new(scope, cat.len() as i32);
    for (i, (name, ver)) in cat.into_iter().enumerate() {
        let info = v8::Object::new(scope);
        let nk = v8_str(scope, "name");
        let nv = v8_str(scope, &name);
        let vk = v8_str(scope, "version");
        let vv = v8::Number::new(scope, ver as f64);
        info.set(scope, nk.into(), nv.into());
        info.set(scope, vk.into(), vv.into());
        arr.set_index(scope, i as u32, info.into());
    }
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, arr.into());
    rv.set(resolver.get_promise(scope).into());
}

fn idb_factory_cmp(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(a) = js_to_idb_key(scope, args.get(0), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "First argument to IDBFactory.cmp is not a valid key",
        );
        return;
    };
    let Ok(b) = js_to_idb_key(scope, args.get(1), 0) else {
        throw_dom_exception(
            scope,
            "DataError",
            "Second argument to IDBFactory.cmp is not a valid key",
        );
        return;
    };
    let n = match a.cmp_key(&b) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    };
    rv.set(v8::Integer::new(scope, n).into());
}

fn req_slot_of(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> Option<u64> {
    let pk_k = v8_str(scope, "__gh_idb_req_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    obj.get_private(scope, pk)
        .and_then(|v| v.integer_value(scope))
        .filter(|&n| n > 0)
        .map(|n| n as u64)
}

fn idb_req_result_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = req_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    let Some(req) = g.storage.idb_reqs.get(&slot) else {
        return;
    };
    if req.ready_state == ReqReadyState::Pending {
        drop(g);
        throw_dom_exception(scope, "InvalidStateError", "Request has not finished");
        return;
    }
    if let Some(res) = &req.result_val {
        let local = v8::Local::new(scope, res);
        rv.set(local);
    } else {
        rv.set(v8::undefined(scope).into());
    }
}

fn idb_req_error_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = req_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    let Some(req) = g.storage.idb_reqs.get(&slot) else {
        return;
    };
    if req.ready_state == ReqReadyState::Pending {
        drop(g);
        throw_dom_exception(scope, "InvalidStateError", "Request has not finished");
        return;
    }
    let err = req.error_name.clone().zip(req.error_msg.clone());
    drop(g);
    if let Some((name, msg)) = err {
        rv.set(make_dom_exception(scope, &name, &msg));
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn idb_req_source_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = req_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(req) = g.storage.idb_reqs.get(&slot)
        && let Some(src) = &req.source_val
    {
        rv.set(v8::Local::new(scope, src));
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn idb_req_tx_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = req_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(req) = g.storage.idb_reqs.get(&slot)
        && let Some(tx) = &req.tx_val
    {
        rv.set(v8::Local::new(scope, tx).into());
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn idb_req_ready_state_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = req_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let s = handle
        .0
        .borrow()
        .storage
        .idb_reqs
        .get(&slot)
        .map(|r| match r.ready_state {
            ReqReadyState::Pending => "pending",
            ReqReadyState::Done => "done",
        })
        .unwrap_or("done");
    rv.set(v8_str(scope, s).into());
}

fn idb_on_prop_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
    prop_name: &str,
) {
    let ev_type = prop_name.strip_prefix("on").unwrap_or(prop_name);
    rv.set(get_event_handler_prop(scope, args.this(), ev_type));
}

fn idb_on_prop_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    prop_name: &str,
) {
    let ev_type = prop_name.strip_prefix("on").unwrap_or(prop_name);
    set_event_handler_prop(scope, args.this(), ev_type, args.get(0));
}

macro_rules! on_prop_pair {
    ($get_fn:ident, $set_fn:ident, $name:literal) => {
        fn $get_fn(
            scope: &mut v8::PinScope<'_, '_>,
            args: v8::FunctionCallbackArguments,
            rv: v8::ReturnValue,
        ) {
            idb_on_prop_get(scope, args, rv, $name);
        }
        fn $set_fn(
            scope: &mut v8::PinScope<'_, '_>,
            args: v8::FunctionCallbackArguments,
            _rv: v8::ReturnValue,
        ) {
            idb_on_prop_set(scope, args, $name);
        }
    };
}

on_prop_pair!(on_success_get, on_success_set, "onsuccess");
on_prop_pair!(on_error_get, on_error_set, "onerror");
on_prop_pair!(on_blocked_get, on_blocked_set, "onblocked");
on_prop_pair!(
    on_upgradeneeded_get,
    on_upgradeneeded_set,
    "onupgradeneeded"
);
on_prop_pair!(on_abort_get, on_abort_set, "onabort");
on_prop_pair!(on_close_get, on_close_set, "onclose");
on_prop_pair!(
    on_versionchange_get,
    on_versionchange_set,
    "onversionchange"
);
on_prop_pair!(on_complete_get, on_complete_set, "oncomplete");

fn idb_db_name_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let name = handle
        .0
        .borrow()
        .storage
        .idb_dbs
        .get(&slot)
        .map(|d| d.db_name.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &name).into());
}

fn idb_db_version_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let ver = handle
        .0
        .borrow()
        .storage
        .idb_dbs
        .get(&slot)
        .map(|d| d.version)
        .unwrap_or(0);
    rv.set(v8::Number::new(scope, ver as f64).into());
}

fn idb_db_store_names_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let names: Vec<String> = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(db) = g.storage.idb_dbs.get(&slot) else {
            return;
        };
        if let Some(vtx) = db.active_versionchange_tx
            && let Some(tx) = g.storage.idb_txs.get(&vtx)
        {
            tx.working_db.stores.keys().cloned().collect()
        } else {
            db.cached_db.stores.keys().cloned().collect()
        }
    };
    rv.set(string_list_to_js(scope, &names));
}

fn idb_db_create_object_store(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(db_slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "createObjectStore requires store name");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let (key_path, auto_increment) = if let Ok(opts) =
        v8::Local::<v8::Object>::try_from(args.get(1))
    {
        let kp = get_obj_prop(scope, opts, "keyPath").and_then(|v| parse_key_path_spec(scope, v));
        let ai = get_obj_prop_bool(scope, opts, "autoIncrement").unwrap_or(false);
        (kp, ai)
    } else {
        (None, false)
    };

    let tx_slot = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(db) = g.storage.idb_dbs.get(&db_slot) else {
            return;
        };
        let Some(vtx) = db.active_versionchange_tx else {
            drop(g);
            throw_dom_exception(
                scope,
                "InvalidStateError",
                "createObjectStore may only be called inside a versionchange transaction",
            );
            return;
        };
        let Some(tx) = g.storage.idb_txs.get_mut(&vtx) else {
            return;
        };
        if tx.working_db.stores.contains_key(&name) {
            drop(g);
            throw_dom_exception(scope, "ConstraintError", "Object store already exists");
            return;
        }
        tx.working_db.stores.insert(
            name.clone(),
            IdbStoreData {
                name: name.clone(),
                key_path,
                auto_increment,
                next_key: 1,
                records: Vec::new(),
                indexes: BTreeMap::new(),
            },
        );
        if !tx.store_names.contains(&name) {
            tx.store_names.push(name.clone());
        }
        vtx
    };

    rv.set(spawn_idb_object_store(scope, tx_slot, &name).into());
}

fn idb_db_delete_object_store(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(db_slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "deleteObjectStore requires store name");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    let Some(db) = g.storage.idb_dbs.get(&db_slot) else {
        return;
    };
    let Some(vtx) = db.active_versionchange_tx else {
        drop(g);
        throw_dom_exception(
            scope,
            "InvalidStateError",
            "deleteObjectStore may only be called inside a versionchange transaction",
        );
        return;
    };
    if let Some(tx) = g.storage.idb_txs.get_mut(&vtx) {
        if tx.working_db.stores.remove(&name).is_none() {
            drop(g);
            throw_dom_exception(scope, "NotFoundError", "Object store does not exist");
            return;
        }
        tx.store_names.retain(|s| s != &name);
    }
}

fn idb_db_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(db_slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(db) = handle.0.borrow_mut().storage.idb_dbs.get_mut(&db_slot) {
        db.closed = true;
    }
}

fn idb_db_transaction(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(db_slot) = with_idb_database_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "IDBDatabase.transaction requires storeNames");
        return;
    }
    let mut store_names = Vec::new();
    let sn_val = args.get(0);
    if sn_val.is_string() {
        store_names.push(sn_val.to_rust_string_lossy(scope));
    } else if let Ok(arr) = v8::Local::<v8::Array>::try_from(sn_val) {
        for i in 0..arr.length() {
            if let Some(el) = arr.get_index(scope, i) {
                store_names.push(el.to_rust_string_lossy(scope));
            }
        }
    } else {
        throw_type_error(scope, "Invalid storeNames");
        return;
    }
    if store_names.is_empty() {
        throw_dom_exception(scope, "InvalidAccessError", "storeNames cannot be empty");
        return;
    }
    let mode = if args.length() > 1 && !args.get(1).is_undefined() {
        args.get(1).to_rust_string_lossy(scope)
    } else {
        "readonly".to_string()
    };
    if mode != "readonly" && mode != "readwrite" {
        throw_type_error(scope, "Invalid transaction mode");
        return;
    }
    let durability = if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(2)) {
        get_obj_prop_string(scope, opts, "durability").unwrap_or_else(|| "default".to_string())
    } else {
        "default".to_string()
    };

    let (origin, priv_b, db_name, working_db) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(db) = g.storage.idb_dbs.get(&db_slot) else {
            return;
        };
        if db.closed {
            drop(g);
            throw_dom_exception(scope, "InvalidStateError", "Database connection is closed");
            return;
        }
        if db.active_versionchange_tx.is_some() {
            drop(g);
            throw_dom_exception(
                scope,
                "InvalidStateError",
                "Versionchange transaction is running",
            );
            return;
        }
        for sn in &store_names {
            if !db.cached_db.stores.contains_key(sn) {
                drop(g);
                throw_dom_exception(scope, "NotFoundError", "Object store not found");
                return;
            }
        }
        (
            db.origin.clone(),
            db.private_browsing,
            db.db_name.clone(),
            db.cached_db.clone(),
        )
    };

    let db_js = v8::Global::new(scope, args.this());
    let tx_rec = IdbTxRecord {
        db_slot,
        db_name,
        origin,
        private_browsing: priv_b,
        mode,
        durability,
        store_names,
        state: TxState::Active,
        working_db: working_db.clone(),
        pre_tx_snapshot: working_db,
        pending_requests: 0,
        error_name: None,
        error_msg: None,
        tx_js: None,
        db_js: Some(db_js),
        open_req_on_commit: None,
    };
    let (tx_slot, tx_obj) = spawn_idb_transaction(scope, tx_rec);
    // If no requests are queued inside this turn, auto-commit at end of turn!
    enqueue_idb_task(scope, IdbPendingTask::AutoCommitTx { tx_slot });
    rv.set(tx_obj.into());
}

fn idb_tx_object_store(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 1 {
        throw_type_error(scope, "IDBTransaction.objectStore requires name");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(tx) = g.storage.idb_txs.get(&tx_slot) else {
            return;
        };
        if tx.state == TxState::Finished || tx.state == TxState::Aborted {
            drop(g);
            throw_dom_exception(scope, "InvalidStateError", "Transaction has finished");
            return;
        }
        if !tx.store_names.contains(&name) || !tx.working_db.stores.contains_key(&name) {
            drop(g);
            throw_dom_exception(
                scope,
                "NotFoundError",
                "Object store not in transaction scope",
            );
            return;
        }
    }
    rv.set(spawn_idb_object_store(scope, tx_slot, &name).into());
}

fn idb_tx_commit(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    finalize_commit_tx(scope, tx_slot);
}

fn idb_tx_abort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    abort_tx_with_reason(
        scope,
        tx_slot,
        Some("AbortError".to_string()),
        Some("Transaction aborted by script".to_string()),
    );
}

fn idb_tx_mode_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let m = handle
        .0
        .borrow()
        .storage
        .idb_txs
        .get(&tx_slot)
        .map(|t| t.mode.clone())
        .unwrap_or_else(|| "readonly".to_string());
    rv.set(v8_str(scope, &m).into());
}

fn idb_tx_db_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(tx) = g.storage.idb_txs.get(&tx_slot)
        && let Some(db) = &tx.db_js
    {
        rv.set(v8::Local::new(scope, db).into());
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn idb_tx_error_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let err = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.error_name.clone().zip(t.error_msg.clone()))
    };
    match err {
        Some((n, m)) => rv.set(make_dom_exception(scope, &n, &m)),
        None => rv.set(v8::null(scope).into()),
    }
}

fn idb_tx_store_names_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tx_slot) = with_idb_transaction_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let names = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .map(|t| t.store_names.clone())
            .unwrap_or_default()
    };
    rv.set(string_list_to_js(scope, &names));
}

// ============================================================================
// IDBObjectStore & IDBIndex & IDBCursor
// ============================================================================

fn spawn_idb_object_store<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    tx_slot: u64,
    name: &str,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "IDBObjectStore").expect("IDBObjectStore template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle.0.borrow_mut().storage.idb_stores.insert(
        slot_id,
        IdbObjectStoreHandleRecord {
            tx_slot,
            name: name.to_string(),
        },
    );
    let st = IDBObjectStoreState {
        gc_slot_id: slot_id,
        name: name.to_string(),
        ..Default::default()
    };
    let obj = wrap_new_idb_object_store_with_template(scope, tmpl, st, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn spawn_idb_index<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    tx_slot: u64,
    store_name: &str,
    name: &str,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "IDBIndex").expect("IDBIndex template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle.0.borrow_mut().storage.idb_indexes.insert(
        slot_id,
        IdbIndexHandleRecord {
            tx_slot,
            store_name: store_name.to_string(),
            name: name.to_string(),
        },
    );
    let st = IDBIndexState {
        gc_slot_id: slot_id,
        name: name.to_string(),
        ..Default::default()
    };
    let obj = wrap_new_idb_index_with_template(scope, tmpl, st, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn spawn_idb_cursor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: IdbCursorRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let has_val = rec.has_value;
    let tmpl_name = if has_val {
        "IDBCursorWithValue"
    } else {
        "IDBCursor"
    };
    let tmpl = get_graphics_template(scope, tmpl_name).expect("IDBCursor template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let _dir = &rec.direction;
    handle
        .0
        .borrow_mut()
        .storage
        .idb_cursors
        .insert(slot_id, rec);
    let obj = if has_val {
        let st = IDBCursorWithValueState {
            gc_slot_id: slot_id,
            ..Default::default()
        };
        wrap_new_idb_cursor_with_value_with_template(scope, tmpl, st, None)
    } else {
        let st = IDBCursorState {
            gc_slot_id: slot_id,
            ..Default::default()
        };
        wrap_new_idb_cursor_with_template(scope, tmpl, st, None)
    };
    register_weak_slot(scope, obj, slot_id);
    let pk_k = v8_str(scope, "__gh_idb_cursor_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    let sv = v8::Number::new(scope, slot_id as f64);
    obj.set_private(scope, pk, sv.into());
    (slot_id, obj)
}

fn queue_request_success<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    source: v8::Local<'_, v8::Value>,
    tx_slot: u64,
    result: v8::Local<'_, v8::Value>,
) -> v8::Local<'s, v8::Object> {
    let tx_obj = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.tx_js.as_ref())
            .map(|tg| v8::Local::new(scope, tg))
    };
    let (req_slot, req_obj) = spawn_idb_request(scope, Some(source), Some(tx_slot), tx_obj, false);
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
            req.result_val = Some(v8::Global::new(scope, result));
        }
        if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
            tx.pending_requests += 1;
        }
    }
    let req_js = v8::Global::new(scope, req_obj);
    enqueue_idb_task(
        scope,
        IdbPendingTask::CompleteRequest {
            req_slot,
            req_js,
            tx_slot,
        },
    );
    req_obj
}

fn queue_request_error<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    source: v8::Local<'_, v8::Value>,
    tx_slot: u64,
    err_name: &str,
    err_msg: &str,
) -> v8::Local<'s, v8::Object> {
    let tx_obj = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.tx_js.as_ref())
            .map(|tg| v8::Local::new(scope, tg))
    };
    let (req_slot, req_obj) = spawn_idb_request(scope, Some(source), Some(tx_slot), tx_obj, false);
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
            req.error_name = Some(err_name.to_string());
            req.error_msg = Some(err_msg.to_string());
        }
        if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
            tx.pending_requests += 1;
        }
    }
    let req_js = v8::Global::new(scope, req_obj);
    enqueue_idb_task(
        scope,
        IdbPendingTask::FailRequest {
            req_slot,
            req_js,
            tx_slot,
        },
    );
    req_obj
}

fn store_put_add_impl(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
    no_overwrite: bool,
) {
    let Some(store_slot) = with_idb_object_store_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (tx_slot, store_name, mode, tx_state) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(st) = g.storage.idb_stores.get(&store_slot) else {
            return;
        };
        let Some(tx) = g.storage.idb_txs.get(&st.tx_slot) else {
            return;
        };
        (st.tx_slot, st.name.clone(), tx.mode.clone(), tx.state)
    };
    if tx_state != TxState::Active {
        throw_dom_exception(
            scope,
            "TransactionInactiveError",
            "Transaction is not active",
        );
        return;
    }
    if mode == "readonly" {
        throw_dom_exception(
            scope,
            "ReadOnlyError",
            "Cannot mutate in readonly transaction",
        );
        return;
    }
    let Ok(val) = js_to_stored_val(scope, args.get(0), 0) else {
        throw_dom_exception(scope, "DataCloneError", "Value cannot be structured-cloned");
        return;
    };
    let explicit_key = if args.length() > 1 && !args.get(1).is_undefined() {
        match js_to_idb_key(scope, args.get(1), 0) {
            Ok(k) => Some(k),
            Err((e, m)) => {
                throw_dom_exception(scope, e, m);
                return;
            }
        }
    } else {
        None
    };

    let res = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
            return;
        };
        let Some(store) = tx.working_db.stores.get_mut(&store_name) else {
            return;
        };
        store_put_or_add(store, val, explicit_key, no_overwrite)
    };
    let src: v8::Local<v8::Value> = args.this().into();
    match res {
        Ok(key) => {
            let k_js = idb_key_to_js(scope, &key);
            rv.set(queue_request_success(scope, src, tx_slot, k_js).into());
        }
        Err((e, m)) => {
            // ConstraintError / DataError during put/add fires an async error event on the request
            // (and aborts the transaction if unprevented, matching W3C IndexedDB!).
            rv.set(queue_request_error(scope, src, tx_slot, e, &m).into());
        }
    }
}

fn store_put(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    store_put_add_impl(scope, args, rv, false);
}

fn store_add(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    store_put_add_impl(scope, args, rv, true);
}

fn store_delete(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(store_slot) = with_idb_object_store_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (tx_slot, store_name, mode, tx_state) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(st) = g.storage.idb_stores.get(&store_slot) else {
            return;
        };
        let Some(tx) = g.storage.idb_txs.get(&st.tx_slot) else {
            return;
        };
        (st.tx_slot, st.name.clone(), tx.mode.clone(), tx.state)
    };
    if tx_state != TxState::Active {
        throw_dom_exception(
            scope,
            "TransactionInactiveError",
            "Transaction is not active",
        );
        return;
    }
    if mode == "readonly" {
        throw_dom_exception(
            scope,
            "ReadOnlyError",
            "Cannot delete in readonly transaction",
        );
        return;
    }
    let range = match parse_query_to_range(scope, args.get(0)) {
        Ok(Some(r)) => r,
        Ok(None) => {
            throw_dom_exception(
                scope,
                "DataError",
                "delete requires a valid key or IDBKeyRange",
            );
            return;
        }
        Err((e, m)) => {
            throw_dom_exception(scope, e, m);
            return;
        }
    };
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot)
            && let Some(store) = tx.working_db.stores.get_mut(&store_name)
        {
            store_delete_range(store, &range);
        }
    }
    let undef: v8::Local<v8::Value> = v8::undefined(scope).into();
    rv.set(queue_request_success(scope, args.this().into(), tx_slot, undef).into());
}

fn store_clear(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(store_slot) = with_idb_object_store_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (tx_slot, store_name, mode, tx_state) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(st) = g.storage.idb_stores.get(&store_slot) else {
            return;
        };
        let Some(tx) = g.storage.idb_txs.get(&st.tx_slot) else {
            return;
        };
        (st.tx_slot, st.name.clone(), tx.mode.clone(), tx.state)
    };
    if tx_state != TxState::Active {
        throw_dom_exception(
            scope,
            "TransactionInactiveError",
            "Transaction is not active",
        );
        return;
    }
    if mode == "readonly" {
        throw_dom_exception(
            scope,
            "ReadOnlyError",
            "Cannot clear in readonly transaction",
        );
        return;
    }
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot)
            && let Some(store) = tx.working_db.stores.get_mut(&store_name)
        {
            store.records.clear();
            for idx in store.indexes.values_mut() {
                idx.entries.clear();
            }
        }
    }
    let undef: v8::Local<v8::Value> = v8::undefined(scope).into();
    rv.set(queue_request_success(scope, args.this().into(), tx_slot, undef).into());
}

fn query_records_store_or_index(
    store: &IdbStoreData,
    index_name: Option<&str>,
    range: Option<&KeyRangeRecord>,
) -> Vec<(IdbKey, IdbKey, StoredVal)> {
    match index_name {
        None => store
            .records
            .iter()
            .filter(|(pk, _)| range.is_none_or(|r| r.includes(pk)))
            .map(|(pk, val)| (pk.clone(), pk.clone(), val.clone()))
            .collect(),
        Some(iname) => {
            let Some(idx) = store.indexes.get(iname) else {
                return Vec::new();
            };
            idx.entries
                .iter()
                .filter(|(ik, _)| range.is_none_or(|r| r.includes(ik)))
                .filter_map(|(ik, pk)| {
                    store
                        .records
                        .iter()
                        .find(|(rpk, _)| rpk == pk)
                        .map(|(_, val)| (ik.clone(), pk.clone(), val.clone()))
                })
                .collect()
        }
    }
}

enum QueryOp {
    Get,
    GetKey,
    GetAll,
    GetAllKeys,
    Count,
}

fn execute_query_op(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
    tx_slot: u64,
    store_name: &str,
    index_name: Option<&str>,
    op: QueryOp,
) {
    let tx_state = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .map(|t| t.state)
            .unwrap_or(TxState::Aborted)
    };
    if tx_state != TxState::Active {
        throw_dom_exception(
            scope,
            "TransactionInactiveError",
            "Transaction is not active",
        );
        return;
    }
    let range = match parse_query_to_range(scope, args.get(0)) {
        Ok(r) => r,
        Err((e, m)) => {
            throw_dom_exception(scope, e, m);
            return;
        }
    };
    let count_limit = if args.length() > 1 && !args.get(1).is_undefined() {
        args.get(1).uint32_value(scope).map(|c| c as usize)
    } else {
        None
    };

    let matches = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(tx) = g.storage.idb_txs.get(&tx_slot) else {
            return;
        };
        let Some(store) = tx.working_db.stores.get(store_name) else {
            return;
        };
        query_records_store_or_index(store, index_name, range.as_ref())
    };

    let result_val: v8::Local<v8::Value> = match op {
        QueryOp::Get => matches
            .first()
            .map(|(_, _, v)| stored_val_to_js(scope, v))
            .unwrap_or_else(|| v8::undefined(scope).into()),
        QueryOp::GetKey => matches
            .first()
            .map(|(_, pk, _)| idb_key_to_js(scope, pk))
            .unwrap_or_else(|| v8::undefined(scope).into()),
        QueryOp::GetAll => {
            let take_n = count_limit.unwrap_or(matches.len());
            let slice = &matches[..take_n.min(matches.len())];
            let arr = v8::Array::new(scope, slice.len() as i32);
            for (i, (_, _, v)) in slice.iter().enumerate() {
                let jv = stored_val_to_js(scope, v);
                arr.set_index(scope, i as u32, jv);
            }
            arr.into()
        }
        QueryOp::GetAllKeys => {
            let take_n = count_limit.unwrap_or(matches.len());
            let slice = &matches[..take_n.min(matches.len())];
            let arr = v8::Array::new(scope, slice.len() as i32);
            for (i, (_, pk, _)) in slice.iter().enumerate() {
                let jk = idb_key_to_js(scope, pk);
                arr.set_index(scope, i as u32, jk);
            }
            arr.into()
        }
        QueryOp::Count => v8::Integer::new_from_unsigned(scope, matches.len() as u32).into(),
    };
    rv.set(queue_request_success(scope, args.this().into(), tx_slot, result_val).into());
}

fn execute_open_cursor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
    tx_slot: u64,
    store_name: &str,
    index_name: Option<&str>,
    has_value: bool,
) {
    let tx_state = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .map(|t| t.state)
            .unwrap_or(TxState::Aborted)
    };
    if tx_state != TxState::Active {
        throw_dom_exception(
            scope,
            "TransactionInactiveError",
            "Transaction is not active",
        );
        return;
    }
    let range = match parse_query_to_range(scope, args.get(0)) {
        Ok(r) => r,
        Err((e, m)) => {
            throw_dom_exception(scope, e, m);
            return;
        }
    };
    let direction = if args.length() > 1 && !args.get(1).is_undefined() {
        args.get(1).to_rust_string_lossy(scope)
    } else {
        "next".to_string()
    };

    let mut matches = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(tx) = g.storage.idb_txs.get(&tx_slot) else {
            return;
        };
        let Some(store) = tx.working_db.stores.get(store_name) else {
            return;
        };
        query_records_store_or_index(store, index_name, range.as_ref())
    };

    if direction == "prev" || direction == "prevunique" {
        matches.reverse();
    }
    if direction == "nextunique" || direction == "prevunique" {
        let mut deduped: Vec<(IdbKey, IdbKey, StoredVal)> = Vec::new();
        for item in matches {
            if deduped.last().is_some_and(|last| last.0 == item.0) {
                continue;
            }
            deduped.push(item);
        }
        matches = deduped;
    }

    let tx_obj = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.tx_js.as_ref())
            .map(|tg| v8::Local::new(scope, tg))
    };
    let src: v8::Local<v8::Value> = args.this().into();
    let (req_slot, req_obj) = spawn_idb_request(scope, Some(src), Some(tx_slot), tx_obj, false);

    if matches.is_empty() {
        {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let mut g = handle.0.borrow_mut();
            if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                let n: v8::Local<v8::Value> = v8::null(scope).into();
                req.result_val = Some(v8::Global::new(scope, n));
            }
            if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
                tx.pending_requests += 1;
            }
        }
    } else {
        let items: Vec<CursorItem> = matches
            .into_iter()
            .map(|(k, pk, v)| CursorItem {
                key: k,
                primary_key: pk,
                value: if has_value { Some(v) } else { None },
            })
            .collect();
        let req_js = v8::Global::new(scope, req_obj);
        let source_js = v8::Global::new(scope, src);
        let (_, cursor_obj) = spawn_idb_cursor(
            scope,
            IdbCursorRecord {
                tx_slot,
                store_name: store_name.to_string(),
                index_name: index_name.map(str::to_string),
                direction,
                has_value,
                items,
                pos: 0,
                req_slot,
                req_js,
                source_js,
                active: true,
            },
        );
        {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let mut g = handle.0.borrow_mut();
            if let Some(req) = g.storage.idb_reqs.get_mut(&req_slot) {
                let cv: v8::Local<v8::Value> = cursor_obj.into();
                req.result_val = Some(v8::Global::new(scope, cv));
            }
            if let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) {
                tx.pending_requests += 1;
            }
        }
    }

    let req_js = v8::Global::new(scope, req_obj);
    enqueue_idb_task(
        scope,
        IdbPendingTask::CompleteRequest {
            req_slot,
            req_js,
            tx_slot,
        },
    );
    rv.set(req_obj.into());
}

fn store_info(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Option<(u64, String)> {
    let slot = with_idb_object_store_state(scope, this, |s| s.gc_slot_id)?;
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    let st = g.storage.idb_stores.get(&slot)?;
    Some((st.tx_slot, st.name.clone()))
}

fn index_info(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Option<(u64, String, String)> {
    let slot = with_idb_index_state(scope, this, |s| s.gc_slot_id)?;
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    let ix = g.storage.idb_indexes.get(&slot)?;
    Some((ix.tx_slot, ix.store_name.clone(), ix.name.clone()))
}

fn store_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, None, QueryOp::Get);
    }
}
fn store_get_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, None, QueryOp::GetKey);
    }
}
fn store_get_all(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, None, QueryOp::GetAll);
    }
}
fn store_get_all_keys(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, None, QueryOp::GetAllKeys);
    }
}
fn store_count(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, None, QueryOp::Count);
    }
}
fn store_open_cursor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_open_cursor(scope, args, rv, tx, &sn, None, true);
    }
}
fn store_open_key_cursor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn)) = store_info(scope, args.this()) {
        execute_open_cursor(scope, args, rv, tx, &sn, None, false);
    }
}

fn store_create_index(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, store_name)) = store_info(scope, args.this()) else {
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "createIndex requires name and keyPath");
        return;
    }
    let idx_name = args.get(0).to_rust_string_lossy(scope);
    let Some(kp) = parse_key_path_spec(scope, args.get(1)) else {
        throw_dom_exception(scope, "SyntaxError", "Invalid keyPath for createIndex");
        return;
    };
    let (unique, multi_entry) = if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(2)) {
        (
            get_obj_prop_bool(scope, opts, "unique").unwrap_or(false),
            get_obj_prop_bool(scope, opts, "multiEntry").unwrap_or(false),
        )
    } else {
        (false, false)
    };
    if multi_entry && matches!(kp, KeyPathSpec::Multiple(_)) {
        throw_dom_exception(
            scope,
            "InvalidAccessError",
            "multiEntry cannot be true with array keyPath",
        );
        return;
    }

    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
        return;
    };
    if tx.mode != "versionchange" {
        drop(g);
        throw_dom_exception(
            scope,
            "InvalidStateError",
            "createIndex may only be called during a versionchange transaction",
        );
        return;
    }
    let Some(store) = tx.working_db.stores.get_mut(&store_name) else {
        return;
    };
    if store.indexes.contains_key(&idx_name) {
        drop(g);
        throw_dom_exception(scope, "ConstraintError", "Index already exists");
        return;
    }
    store.indexes.insert(
        idx_name.clone(),
        IdbIndexData {
            name: idx_name.clone(),
            key_path: kp,
            unique,
            multi_entry,
            entries: Vec::new(),
        },
    );
    if let Err((e, m)) = rebuild_store_indexes(store) {
        store.indexes.remove(&idx_name);
        drop(g);
        throw_dom_exception(scope, e, &m);
        return;
    }
    drop(g);
    rv.set(spawn_idb_index(scope, tx_slot, &store_name, &idx_name).into());
}

fn store_index_fn(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, store_name)) = store_info(scope, args.this()) else {
        return;
    };
    let idx_name = args.get(0).to_rust_string_lossy(scope);
    let exists = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|tx| tx.working_db.stores.get(&store_name))
            .is_some_and(|st| st.indexes.contains_key(&idx_name))
    };
    if !exists {
        throw_dom_exception(scope, "NotFoundError", "Index not found");
        return;
    }
    rv.set(spawn_idb_index(scope, tx_slot, &store_name, &idx_name).into());
}

fn store_delete_index(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some((tx_slot, store_name)) = store_info(scope, args.this()) else {
        return;
    };
    let idx_name = args.get(0).to_rust_string_lossy(scope);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
        return;
    };
    if tx.mode != "versionchange" {
        drop(g);
        throw_dom_exception(
            scope,
            "InvalidStateError",
            "deleteIndex requires versionchange",
        );
        return;
    }
    if let Some(store) = tx.working_db.stores.get_mut(&store_name)
        && store.indexes.remove(&idx_name).is_none()
    {
        drop(g);
        throw_dom_exception(scope, "NotFoundError", "Index not found");
    }
}

fn store_name_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((_, sn)) = store_info(scope, args.this()) {
        rv.set(v8_str(scope, &sn).into());
    }
}

fn store_key_path_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, sn)) = store_info(scope, args.this()) else {
        return;
    };
    let kp = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|tx| tx.working_db.stores.get(&sn))
            .and_then(|st| st.key_path.clone())
    };
    rv.set(key_path_to_js(scope, kp.as_ref()));
}

fn store_index_names_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, sn)) = store_info(scope, args.this()) else {
        return;
    };
    let names = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|tx| tx.working_db.stores.get(&sn))
            .map(|st| st.indexes.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default()
    };
    rv.set(string_list_to_js(scope, &names));
}

fn store_auto_inc_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, sn)) = store_info(scope, args.this()) else {
        return;
    };
    let ai = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        g.storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|tx| tx.working_db.stores.get(&sn))
            .is_some_and(|st| st.auto_increment)
    };
    rv.set(v8::Boolean::new(scope, ai).into());
}

fn store_tx_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((tx_slot, _)) = store_info(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(tx) = g.storage.idb_txs.get(&tx_slot)
        && let Some(tj) = &tx.tx_js
    {
        rv.set(v8::Local::new(scope, tj).into());
    }
}

fn idx_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, Some(&ix), QueryOp::Get);
    }
}
fn idx_get_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, Some(&ix), QueryOp::GetKey);
    }
}
fn idx_get_all(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, Some(&ix), QueryOp::GetAll);
    }
}
fn idx_get_all_keys(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, Some(&ix), QueryOp::GetAllKeys);
    }
}
fn idx_count(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_query_op(scope, args, rv, tx, &sn, Some(&ix), QueryOp::Count);
    }
}
fn idx_open_cursor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_open_cursor(scope, args, rv, tx, &sn, Some(&ix), true);
    }
}
fn idx_open_key_cursor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    if let Some((tx, sn, ix)) = index_info(scope, args.this()) {
        execute_open_cursor(scope, args, rv, tx, &sn, Some(&ix), false);
    }
}

fn idx_name_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((_, _, ix)) = index_info(scope, args.this()) {
        rv.set(v8_str(scope, &ix).into());
    }
}
fn idx_unique_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((tx_slot, sn, ix)) = index_info(scope, args.this()) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.working_db.stores.get(&sn))
            .and_then(|s| s.indexes.get(&ix))
            .is_some_and(|i| i.unique);
        rv.set(v8::Boolean::new(scope, u).into());
    }
}
fn idx_multi_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((tx_slot, sn, ix)) = index_info(scope, args.this()) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let m = handle
            .0
            .borrow()
            .storage
            .idb_txs
            .get(&tx_slot)
            .and_then(|t| t.working_db.stores.get(&sn))
            .and_then(|s| s.indexes.get(&ix))
            .is_some_and(|i| i.multi_entry);
        rv.set(v8::Boolean::new(scope, m).into());
    }
}
fn idx_key_path_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((tx_slot, sn, ix)) = index_info(scope, args.this()) {
        let kp = {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            g.storage
                .idb_txs
                .get(&tx_slot)
                .and_then(|t| t.working_db.stores.get(&sn))
                .and_then(|s| s.indexes.get(&ix))
                .map(|i| i.key_path.clone())
        };
        rv.set(key_path_to_js(scope, kp.as_ref()));
    }
}
fn idx_store_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((tx_slot, sn, _)) = index_info(scope, args.this()) {
        rv.set(spawn_idb_object_store(scope, tx_slot, &sn).into());
    }
}

fn cursor_slot_of(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> Option<u64> {
    let pk_k = v8_str(scope, "__gh_idb_cursor_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    obj.get_private(scope, pk)
        .and_then(|v| v.integer_value(scope))
        .filter(|&n| n > 0)
        .map(|n| n as u64)
}

fn cursor_prop_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let k = handle
        .0
        .borrow()
        .storage
        .idb_cursors
        .get(&slot)
        .and_then(|c| c.items.get(c.pos).map(|i| i.key.clone()));
    if let Some(k) = k {
        rv.set(idb_key_to_js(scope, &k));
    }
}

fn cursor_prop_pk(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let k = handle
        .0
        .borrow()
        .storage
        .idb_cursors
        .get(&slot)
        .and_then(|c| c.items.get(c.pos).map(|i| i.primary_key.clone()));
    if let Some(k) = k {
        rv.set(idb_key_to_js(scope, &k));
    }
}

fn cursor_prop_val(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let v = handle
        .0
        .borrow()
        .storage
        .idb_cursors
        .get(&slot)
        .and_then(|c| c.items.get(c.pos).and_then(|i| i.value.clone()));
    if let Some(v) = v {
        rv.set(stored_val_to_js(scope, &v));
    }
}

fn cursor_prop_dir(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let d = handle
        .0
        .borrow()
        .storage
        .idb_cursors
        .get(&slot)
        .map(|c| c.direction.clone())
        .unwrap_or_else(|| "next".to_string());
    rv.set(v8_str(scope, &d).into());
}

fn cursor_prop_req(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(c) = g.storage.idb_cursors.get(&slot) {
        rv.set(v8::Local::new(scope, &c.req_js).into());
    }
}

fn cursor_prop_src(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(c) = g.storage.idb_cursors.get(&slot) {
        rv.set(v8::Local::new(scope, &c.source_js));
    }
}

fn cursor_continue_internal(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    step: usize,
    target_key: Option<IdbKey>,
) {
    let Some(slot) = cursor_slot_of(scope, this) else {
        return;
    };
    let this_val: v8::Local<v8::Value> = this.into();
    let null_val: v8::Local<v8::Value> = v8::null(scope).into();
    let (req_slot, req_js, tx_slot, exhausted) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(c) = g.storage.idb_cursors.get_mut(&slot) else {
            return;
        };
        if !c.active {
            drop(g);
            throw_dom_exception(scope, "InvalidStateError", "Cursor is not active");
            return;
        }
        if let Some(tk) = target_key {
            let is_prev = c.direction.starts_with("prev");
            let mut idx = c.pos + 1;
            while idx < c.items.len() {
                let ord = c.items[idx].key.cmp_key(&tk);
                let ok = if is_prev {
                    ord != Ordering::Greater
                } else {
                    ord != Ordering::Less
                };
                if ok {
                    break;
                }
                idx += 1;
            }
            c.pos = idx;
        } else {
            c.pos += step;
        }
        let exhausted = c.pos >= c.items.len();
        c.active = !exhausted;
        let rs = c.req_slot;
        let rj = c.req_js.clone();
        let ts = c.tx_slot;
        if let Some(req) = g.storage.idb_reqs.get_mut(&rs) {
            req.ready_state = ReqReadyState::Pending;
            req.result_val = Some(if exhausted {
                v8::Global::new(scope, null_val)
            } else {
                v8::Global::new(scope, this_val)
            });
        }
        if let Some(tx) = g.storage.idb_txs.get_mut(&ts) {
            tx.pending_requests += 1;
        }
        (rs, rj, ts, exhausted)
    };
    let _ = exhausted;
    enqueue_idb_task(
        scope,
        IdbPendingTask::CompleteRequest {
            req_slot,
            req_js,
            tx_slot,
        },
    );
}

fn cursor_advance(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let count = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    if count == 0 {
        throw_type_error(scope, "IDBCursor.advance count must be >= 1");
        return;
    }
    cursor_continue_internal(scope, args.this(), count, None);
}

fn cursor_continue(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let tk = if args.length() > 0 && !args.get(0).is_undefined() {
        match js_to_idb_key(scope, args.get(0), 0) {
            Ok(k) => Some(k),
            Err((e, m)) => {
                throw_dom_exception(scope, e, m);
                return;
            }
        }
    } else {
        None
    };
    cursor_continue_internal(scope, args.this(), 1, tk);
}

fn cursor_update(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let Ok(val) = js_to_stored_val(scope, args.get(0), 0) else {
        throw_dom_exception(scope, "DataCloneError", "Value cannot be cloned");
        return;
    };
    let (tx_slot, store_name, pk, has_kp) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(c) = g.storage.idb_cursors.get(&slot) else {
            return;
        };
        let Some(item) = c.items.get(c.pos) else {
            return;
        };
        let has_kp = g
            .storage
            .idb_txs
            .get(&c.tx_slot)
            .and_then(|tx| tx.working_db.stores.get(&c.store_name))
            .is_some_and(|st| st.key_path.is_some());
        (
            c.tx_slot,
            c.store_name.clone(),
            item.primary_key.clone(),
            has_kp,
        )
    };
    let res = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
            return;
        };
        if tx.mode == "readonly" {
            drop(g);
            throw_dom_exception(
                scope,
                "ReadOnlyError",
                "Cannot update in readonly transaction",
            );
            return;
        }
        let Some(store) = tx.working_db.stores.get_mut(&store_name) else {
            return;
        };
        store_put_or_add(store, val, if has_kp { None } else { Some(pk) }, false)
    };
    let src: v8::Local<v8::Value> = args.this().into();
    match res {
        Ok(k) => {
            let kj = idb_key_to_js(scope, &k);
            rv.set(queue_request_success(scope, src, tx_slot, kj).into());
        }
        Err((e, m)) => {
            rv.set(queue_request_error(scope, src, tx_slot, e, &m).into());
        }
    }
}

fn cursor_delete(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = cursor_slot_of(scope, args.this()) else {
        return;
    };
    let (tx_slot, store_name, pk) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(c) = g.storage.idb_cursors.get(&slot) else {
            return;
        };
        let Some(item) = c.items.get(c.pos) else {
            return;
        };
        (c.tx_slot, c.store_name.clone(), item.primary_key.clone())
    };
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(tx) = g.storage.idb_txs.get_mut(&tx_slot) else {
            return;
        };
        if tx.mode == "readonly" {
            drop(g);
            throw_dom_exception(
                scope,
                "ReadOnlyError",
                "Cannot delete in readonly transaction",
            );
            return;
        }
        if let Some(store) = tx.working_db.stores.get_mut(&store_name) {
            store_delete_range(
                store,
                &KeyRangeRecord {
                    lower: Some(pk.clone()),
                    upper: Some(pk),
                    lower_open: false,
                    upper_open: false,
                },
            );
        }
    }
    let undef: v8::Local<v8::Value> = v8::undefined(scope).into();
    rv.set(queue_request_success(scope, args.this().into(), tx_slot, undef).into());
}

// ============================================================================
// Registration & Global Installation
// ============================================================================

fn illegal_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    throw_type_error(scope, "Illegal constructor");
}

pub fn install(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    let event_target_tmpl = reg.get(scope, "EventTarget");
    let event_tmpl = reg.get(scope, "Event");

    // 1. Storage
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "Storage");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "length", storage_length_get);
        set_method(scope, proto, "key", storage_key_fn);
        set_method(scope, proto, "getItem", storage_get_item);
        set_method(scope, proto, "setItem", storage_set_item);
        set_method(scope, proto, "removeItem", storage_remove_item);
        set_method(scope, proto, "clear", storage_clear);
        reg.register(scope, "Storage", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "Storage");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 2. StorageEvent
    {
        let tmpl = v8::FunctionTemplate::new(scope, storage_event_ctor);
        let cn = v8_str(scope, "StorageEvent");
        tmpl.set_class_name(cn);
        if let Some(et) = event_tmpl {
            tmpl.inherit(et);
        }
        reg.register(scope, "StorageEvent", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "StorageEvent");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 3. IDBVersionChangeEvent
    {
        let tmpl = v8::FunctionTemplate::new(scope, idb_version_change_event_ctor);
        let cn = v8_str(scope, "IDBVersionChangeEvent");
        tmpl.set_class_name(cn);
        if let Some(et) = event_tmpl {
            tmpl.inherit(et);
        }
        reg.register(scope, "IDBVersionChangeEvent", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBVersionChangeEvent");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 4. IDBKeyRange
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBKeyRange");
        tmpl.set_class_name(cn);
        set_static_method(scope, tmpl, "only", kr_only);
        set_static_method(scope, tmpl, "lowerBound", kr_lower_bound);
        set_static_method(scope, tmpl, "upperBound", kr_upper_bound);
        set_static_method(scope, tmpl, "bound", kr_bound);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "lower", kr_prop_lower);
        set_accessor_ro(scope, proto, "upper", kr_prop_upper);
        set_accessor_ro(scope, proto, "lowerOpen", kr_prop_lower_open);
        set_accessor_ro(scope, proto, "upperOpen", kr_prop_upper_open);
        set_method(scope, proto, "includes", kr_includes);
        reg.register(scope, "IDBKeyRange", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBKeyRange");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 5. IDBRequest : EventTarget
    let idb_req_tmpl = {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBRequest");
        tmpl.set_class_name(cn);
        if let Some(et) = event_target_tmpl {
            tmpl.inherit(et);
        }
        let proto = tmpl.prototype_template(scope);
        install_event_target_methods(scope, proto);
        let tag_sym = v8::Symbol::get_to_string_tag(scope);
        let tag_val = v8_str(scope, "IDBRequest");
        proto.set(tag_sym.into(), tag_val.into());
        set_accessor_ro(scope, proto, "result", idb_req_result_get);
        set_accessor_ro(scope, proto, "error", idb_req_error_get);
        set_accessor_ro(scope, proto, "source", idb_req_source_get);
        set_accessor_ro(scope, proto, "transaction", idb_req_tx_get);
        set_accessor_ro(scope, proto, "readyState", idb_req_ready_state_get);
        set_accessor_rw(scope, proto, "onsuccess", on_success_get, on_success_set);
        set_accessor_rw(scope, proto, "onerror", on_error_get, on_error_set);
        reg.register(scope, "IDBRequest", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBRequest");
            global.set(scope, k.into(), ctor.into());
        }
        tmpl
    };

    // 6. IDBOpenDBRequest : IDBRequest
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBOpenDBRequest");
        tmpl.set_class_name(cn);
        tmpl.inherit(idb_req_tmpl);
        let proto = tmpl.prototype_template(scope);
        set_accessor_rw(scope, proto, "onblocked", on_blocked_get, on_blocked_set);
        set_accessor_rw(
            scope,
            proto,
            "onupgradeneeded",
            on_upgradeneeded_get,
            on_upgradeneeded_set,
        );
        reg.register(scope, "IDBOpenDBRequest", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBOpenDBRequest");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 7. IDBDatabase : EventTarget
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBDatabase");
        tmpl.set_class_name(cn);
        if let Some(et) = event_target_tmpl {
            tmpl.inherit(et);
        }
        let proto = tmpl.prototype_template(scope);
        install_event_target_methods(scope, proto);
        let tag_sym = v8::Symbol::get_to_string_tag(scope);
        let tag_val = v8_str(scope, "IDBDatabase");
        proto.set(tag_sym.into(), tag_val.into());
        set_accessor_ro(scope, proto, "name", idb_db_name_get);
        set_accessor_ro(scope, proto, "version", idb_db_version_get);
        set_accessor_ro(scope, proto, "objectStoreNames", idb_db_store_names_get);
        set_accessor_rw(scope, proto, "onabort", on_abort_get, on_abort_set);
        set_accessor_rw(scope, proto, "onclose", on_close_get, on_close_set);
        set_accessor_rw(scope, proto, "onerror", on_error_get, on_error_set);
        set_accessor_rw(
            scope,
            proto,
            "onversionchange",
            on_versionchange_get,
            on_versionchange_set,
        );
        set_method(scope, proto, "transaction", idb_db_transaction);
        set_method(scope, proto, "close", idb_db_close);
        set_method(
            scope,
            proto,
            "createObjectStore",
            idb_db_create_object_store,
        );
        set_method(
            scope,
            proto,
            "deleteObjectStore",
            idb_db_delete_object_store,
        );
        reg.register(scope, "IDBDatabase", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBDatabase");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 8. IDBTransaction : EventTarget
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBTransaction");
        tmpl.set_class_name(cn);
        if let Some(et) = event_target_tmpl {
            tmpl.inherit(et);
        }
        let proto = tmpl.prototype_template(scope);
        install_event_target_methods(scope, proto);
        let tag_sym = v8::Symbol::get_to_string_tag(scope);
        let tag_val = v8_str(scope, "IDBTransaction");
        proto.set(tag_sym.into(), tag_val.into());
        set_accessor_ro(scope, proto, "objectStoreNames", idb_tx_store_names_get);
        set_accessor_ro(scope, proto, "mode", idb_tx_mode_get);
        set_accessor_ro(scope, proto, "db", idb_tx_db_get);
        set_accessor_ro(scope, proto, "error", idb_tx_error_get);
        set_accessor_rw(scope, proto, "onabort", on_abort_get, on_abort_set);
        set_accessor_rw(scope, proto, "oncomplete", on_complete_get, on_complete_set);
        set_accessor_rw(scope, proto, "onerror", on_error_get, on_error_set);
        set_method(scope, proto, "objectStore", idb_tx_object_store);
        set_method(scope, proto, "commit", idb_tx_commit);
        set_method(scope, proto, "abort", idb_tx_abort);
        reg.register(scope, "IDBTransaction", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBTransaction");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 9. IDBObjectStore
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBObjectStore");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "name", store_name_get);
        set_accessor_ro(scope, proto, "keyPath", store_key_path_get);
        set_accessor_ro(scope, proto, "indexNames", store_index_names_get);
        set_accessor_ro(scope, proto, "transaction", store_tx_get);
        set_accessor_ro(scope, proto, "autoIncrement", store_auto_inc_get);
        set_method(scope, proto, "put", store_put);
        set_method(scope, proto, "add", store_add);
        set_method(scope, proto, "delete", store_delete);
        set_method(scope, proto, "clear", store_clear);
        set_method(scope, proto, "get", store_get);
        set_method(scope, proto, "getKey", store_get_key);
        set_method(scope, proto, "getAll", store_get_all);
        set_method(scope, proto, "getAllKeys", store_get_all_keys);
        set_method(scope, proto, "count", store_count);
        set_method(scope, proto, "openCursor", store_open_cursor);
        set_method(scope, proto, "openKeyCursor", store_open_key_cursor);
        set_method(scope, proto, "createIndex", store_create_index);
        set_method(scope, proto, "index", store_index_fn);
        set_method(scope, proto, "deleteIndex", store_delete_index);
        reg.register(scope, "IDBObjectStore", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBObjectStore");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 10. IDBIndex
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBIndex");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "name", idx_name_get);
        set_accessor_ro(scope, proto, "objectStore", idx_store_get);
        set_accessor_ro(scope, proto, "keyPath", idx_key_path_get);
        set_accessor_ro(scope, proto, "multiEntry", idx_multi_get);
        set_accessor_ro(scope, proto, "unique", idx_unique_get);
        set_method(scope, proto, "get", idx_get);
        set_method(scope, proto, "getKey", idx_get_key);
        set_method(scope, proto, "getAll", idx_get_all);
        set_method(scope, proto, "getAllKeys", idx_get_all_keys);
        set_method(scope, proto, "count", idx_count);
        set_method(scope, proto, "openCursor", idx_open_cursor);
        set_method(scope, proto, "openKeyCursor", idx_open_key_cursor);
        reg.register(scope, "IDBIndex", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBIndex");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 11. IDBCursor & IDBCursorWithValue
    let cursor_tmpl = {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBCursor");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "source", cursor_prop_src);
        set_accessor_ro(scope, proto, "direction", cursor_prop_dir);
        set_accessor_ro(scope, proto, "key", cursor_prop_key);
        set_accessor_ro(scope, proto, "primaryKey", cursor_prop_pk);
        set_accessor_ro(scope, proto, "request", cursor_prop_req);
        set_method(scope, proto, "advance", cursor_advance);
        set_method(scope, proto, "continue", cursor_continue);
        set_method(scope, proto, "continuePrimaryKey", cursor_continue);
        set_method(scope, proto, "update", cursor_update);
        set_method(scope, proto, "delete", cursor_delete);
        reg.register(scope, "IDBCursor", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBCursor");
            global.set(scope, k.into(), ctor.into());
        }
        tmpl
    };

    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBCursorWithValue");
        tmpl.set_class_name(cn);
        tmpl.inherit(cursor_tmpl);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "value", cursor_prop_val);
        reg.register(scope, "IDBCursorWithValue", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBCursorWithValue");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 12. IDBFactory
    {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_ctor);
        let cn = v8_str(scope, "IDBFactory");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_method(scope, proto, "open", idb_factory_open);
        set_method(scope, proto, "deleteDatabase", idb_factory_delete_db);
        set_method(scope, proto, "databases", idb_factory_databases);
        set_method(scope, proto, "cmp", idb_factory_cmp);
        reg.register(scope, "IDBFactory", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "IDBFactory");
            global.set(scope, k.into(), ctor.into());
        }
    }

    register_graphics_templates(scope, reg);

    // Install singletons on `global`: `localStorage`, `sessionStorage`, `indexedDB`.
    let local_obj = wrap_storage_object(scope, StorageKind::Local);
    let lk = v8_str(scope, "localStorage");
    global.set(scope, lk.into(), local_obj.into());

    let session_obj = wrap_storage_object(scope, StorageKind::Session);
    let sk = v8_str(scope, "sessionStorage");
    global.set(scope, sk.into(), session_obj.into());

    let idb_tmpl = get_graphics_template(scope, "IDBFactory").expect("IDBFactory template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let idb_slot = handle.0.borrow_mut().alloc_slot_id();
    let idb_obj = wrap_new_idb_factory_with_template(
        scope,
        idb_tmpl,
        IDBFactoryState {
            gc_slot_id: idb_slot,
            ..Default::default()
        },
        None,
    );
    let ik = v8_str(scope, "indexedDB");
    global.set(scope, ik.into(), idb_obj.into());
}
