//! WHATWG Fetch, File/Blob, FormData, Headers, WebSocket, CloseEvent, and WebTransport
//! bindings backed by `HostDispatchSink` (`NetworkCapability`).

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use host_capabilities::net_storage::{
    FetchDestination, FetchRequest, ResponseTainting, SecurityPolicyVerdict,
};

use crate::bridge::{
    TemplateRegistry, create_uint8_array_from_slice, read_array_buffer_view_bytes,
};
use crate::graphics_host::runtime::{
    GraphicsHostRegistryHandle, create_event_object, current_host_context,
    dispatch_event_on_object, get_graphics_template, get_obj_prop, get_obj_prop_bool,
    get_obj_prop_string, get_obj_prop_u64, install_event_target_methods, make_dom_exception,
    register_graphics_templates, register_weak_slot, set_accessor_ro, set_accessor_rw, set_method,
    set_static_method, throw_dom_exception, throw_range_error, throw_type_error, v8_str,
};
use crate::graphics_host_webidl::{
    BlobState, CloseEventState, FileState, FormDataState, HeadersState, RequestState,
    ResponseState, WebSocketState, WebTransportState, with_form_data_state, with_headers_state,
    with_request_state, with_response_state, with_web_socket_state, with_web_transport_state,
    wrap_new_blob_with_template, wrap_new_close_event_with_template, wrap_new_file_with_template,
    wrap_new_form_data_with_template, wrap_new_headers_with_template,
    wrap_new_request_with_template, wrap_new_response_with_template,
    wrap_new_web_socket_with_template, wrap_new_web_transport_with_template,
};

#[derive(Clone)]
pub struct BlobRecord {
    pub bytes: Vec<u8>,
    pub content_type: String,
    pub file_name: Option<String>,
    pub last_modified: i64,
}

#[derive(Clone)]
pub enum FormDataEntry {
    Text(String),
    Blob { blob_slot: u64, filename: String },
}

#[derive(Default)]
pub struct FormDataRecord {
    pub entries: Vec<(String, FormDataEntry)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeadersGuard {
    None,
    Immutable,
}

pub struct HeadersRecord {
    pub guard: HeadersGuard,
    pub list: Vec<(String, String)>,
}

#[derive(Clone)]
pub struct RequestRecord {
    pub method: String,
    pub url: String,
    pub headers_slot: u64,
    pub headers_js: v8::Global<v8::Object>,
    pub destination: String,
    pub referrer: String,
    pub mode: String,
    pub credentials: String,
    pub signal_js: Option<v8::Global<v8::Value>>,
    pub body: Option<Vec<u8>>,
    pub body_used: bool,
}

#[derive(Clone)]
pub struct ResponseRecord {
    pub resp_type: String,
    pub url: String,
    pub redirected: bool,
    pub status: u16,
    pub status_text: String,
    pub headers_slot: u64,
    pub headers_js: v8::Global<v8::Object>,
    pub body: Vec<u8>,
    pub has_body: bool,
    pub body_used: bool,
}

pub struct WebSocketRecord {
    pub url: String,
    pub socket_id: Option<u64>,
    pub ready_state: u16,
    pub buffered_amount: u64,
    pub extensions: String,
    pub protocol: String,
    pub binary_type: String,
}

pub struct WebTransportRecord {
    pub url: String,
    pub session_id: Option<u64>,
    pub closed: bool,
    pub closed_resolver: Option<v8::Global<v8::PromiseResolver>>,
    pub draining_resolver: Option<v8::Global<v8::PromiseResolver>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeadersIteratorKind {
    Key,
    Value,
    KeyValue,
}

pub struct HeadersIteratorRecord {
    pub headers_slot: u64,
    pub kind: HeadersIteratorKind,
    pub index: usize,
    pub finished: bool,
}

#[derive(Default)]
pub struct FetchWsHostState {
    pub blobs: BTreeMap<u64, BlobRecord>,
    pub form_datas: BTreeMap<u64, FormDataRecord>,
    pub headers: BTreeMap<u64, HeadersRecord>,
    pub headers_iterators: BTreeMap<u64, HeadersIteratorRecord>,
    pub headers_iter_proto: Option<v8::Global<v8::Object>>,
    pub requests: BTreeMap<u64, RequestRecord>,
    pub responses: BTreeMap<u64, ResponseRecord>,
    pub websockets: BTreeMap<u64, WebSocketRecord>,
    pub webtransports: BTreeMap<u64, WebTransportRecord>,
}

impl FetchWsHostState {
    pub fn release_slot(&mut self, slot_id: u64) {
        self.blobs.remove(&slot_id);
        self.form_datas.remove(&slot_id);
        self.headers.remove(&slot_id);
        self.headers_iterators.remove(&slot_id);
        self.requests.remove(&slot_id);
        self.responses.remove(&slot_id);
        self.websockets.remove(&slot_id);
        self.webtransports.remove(&slot_id);
    }
}

// ============================================================================
// Blob & File
// ============================================================================

fn normalize_mime_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if !trimmed.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        return String::new();
    }
    if let Ok(parsed) = trimmed.parse::<mime::Mime>() {
        return parsed.essence_str().to_ascii_lowercase();
    }
    trimmed.to_ascii_lowercase()
}

fn now_epoch_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn blob_slot_of(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> Option<u64> {
    let pk_k = v8_str(scope, "__gh_blob_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    obj.get_private(scope, pk)
        .and_then(|v| v.integer_value(scope))
        .filter(|&n| n > 0)
        .map(|n| n as u64)
}

fn collect_blob_parts(
    scope: &mut v8::PinScope<'_, '_>,
    parts_val: v8::Local<'_, v8::Value>,
) -> Result<Vec<u8>, &'static str> {
    if parts_val.is_undefined() || parts_val.is_null() {
        return Ok(Vec::new());
    }
    let Ok(arr) = v8::Local::<v8::Array>::try_from(parts_val) else {
        return Err("blobParts must be a sequence");
    };
    let mut out = Vec::new();
    for i in 0..arr.length() {
        let Some(item) = arr.get_index(scope, i) else {
            continue;
        };
        if let Ok(obj) = v8::Local::<v8::Object>::try_from(item)
            && let Some(slot) = blob_slot_of(scope, obj)
        {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            if let Some(rec) = handle.0.borrow().fetch_ws.blobs.get(&slot) {
                out.extend_from_slice(&rec.bytes);
            }
            continue;
        }
        if (item.is_array_buffer() || item.is_array_buffer_view())
            && let Some(b) = read_array_buffer_view_bytes(scope, item)
        {
            out.extend_from_slice(&b);
            continue;
        }
        out.extend_from_slice(item.to_rust_string_lossy(scope).as_bytes());
    }
    Ok(out)
}

fn spawn_blob_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: BlobRecord,
) -> v8::Local<'s, v8::Object> {
    let is_file = rec.file_name.is_some();
    let tmpl = get_graphics_template(scope, if is_file { "File" } else { "Blob" })
        .expect("Blob/File template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle.0.borrow_mut().fetch_ws.blobs.insert(slot_id, rec);
    let obj = if is_file {
        wrap_new_file_with_template(
            scope,
            tmpl,
            FileState {
                gc_slot_id: slot_id,
                ..Default::default()
            },
            None,
        )
    } else {
        wrap_new_blob_with_template(
            scope,
            tmpl,
            BlobState {
                gc_slot_id: slot_id,
                ..Default::default()
            },
            None,
        )
    };
    register_weak_slot(scope, obj, slot_id);
    let pk_k = v8_str(scope, "__gh_blob_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    let sv = v8::Number::new(scope, slot_id as f64);
    obj.set_private(scope, pk, sv.into());
    obj
}

fn blob_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let bytes = if args.length() > 0 && !args.get(0).is_undefined() {
        match collect_blob_parts(scope, args.get(0)) {
            Ok(b) => b,
            Err(m) => {
                throw_type_error(scope, m);
                return;
            }
        }
    } else {
        Vec::new()
    };
    let ctype = if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        get_obj_prop_string(scope, opts, "type")
            .map(|s| normalize_mime_type(&s))
            .unwrap_or_default()
    } else {
        String::new()
    };
    let obj = spawn_blob_obj(
        scope,
        BlobRecord {
            bytes,
            content_type: ctype,
            file_name: None,
            last_modified: 0,
        },
    );
    rv.set(obj.into());
}

fn file_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 2 {
        throw_type_error(scope, "File constructor requires fileBits and fileName");
        return;
    }
    let bytes = match collect_blob_parts(scope, args.get(0)) {
        Ok(b) => b,
        Err(m) => {
            throw_type_error(scope, m);
            return;
        }
    };
    let file_name = args.get(1).to_rust_string_lossy(scope);
    let (ctype, last_mod) = if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(2)) {
        let ct = get_obj_prop_string(scope, opts, "type")
            .map(|s| normalize_mime_type(&s))
            .unwrap_or_default();
        let lm = get_obj_prop(scope, opts, "lastModified")
            .and_then(|v| v.integer_value(scope))
            .unwrap_or_else(now_epoch_millis);
        (ct, lm)
    } else {
        (String::new(), now_epoch_millis())
    };
    let obj = spawn_blob_obj(
        scope,
        BlobRecord {
            bytes,
            content_type: ctype,
            file_name: Some(file_name),
            last_modified: last_mod,
        },
    );
    rv.set(obj.into());
}

fn blob_size_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let len = handle
        .0
        .borrow()
        .fetch_ws
        .blobs
        .get(&slot)
        .map(|b| b.bytes.len())
        .unwrap_or(0);
    rv.set(v8::Number::new(scope, len as f64).into());
}

fn blob_type_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let t = handle
        .0
        .borrow()
        .fetch_ws
        .blobs
        .get(&slot)
        .map(|b| b.content_type.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &t).into());
}

fn file_name_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let n = handle
        .0
        .borrow()
        .fetch_ws
        .blobs
        .get(&slot)
        .and_then(|b| b.file_name.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &n).into());
}

fn file_last_mod_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let lm = handle
        .0
        .borrow()
        .fetch_ws
        .blobs
        .get(&slot)
        .map(|b| b.last_modified)
        .unwrap_or(0);
    rv.set(v8::Number::new(scope, lm as f64).into());
}

fn blob_slice(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let bytes = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&slot)
            .map(|b| b.bytes.clone())
            .unwrap_or_default()
    };
    let len = bytes.len() as i64;
    let clamp_idx = |v: i64| -> usize {
        if v < 0 {
            (len + v).max(0) as usize
        } else {
            v.min(len) as usize
        }
    };
    let start = if args.length() > 0 && !args.get(0).is_undefined() {
        clamp_idx(args.get(0).integer_value(scope).unwrap_or(0))
    } else {
        0
    };
    let end = if args.length() > 1 && !args.get(1).is_undefined() {
        clamp_idx(args.get(1).integer_value(scope).unwrap_or(len))
    } else {
        len as usize
    };
    let slice = if start < end {
        bytes[start..end].to_vec()
    } else {
        Vec::new()
    };
    let ctype = if args.length() > 2 && !args.get(2).is_undefined() {
        normalize_mime_type(&args.get(2).to_rust_string_lossy(scope))
    } else {
        String::new()
    };
    let obj = spawn_blob_obj(
        scope,
        BlobRecord {
            bytes: slice,
            content_type: ctype,
            file_name: None,
            last_modified: 0,
        },
    );
    rv.set(obj.into());
}

fn resolve_promise_val<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    val: v8::Local<'s, v8::Value>,
) -> v8::Local<'s, v8::Promise> {
    let r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    r.resolve(scope, val);
    r.get_promise(scope)
}

fn reject_promise_type_error<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    msg: &str,
) -> v8::Local<'s, v8::Promise> {
    let r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let m = v8_str(scope, msg);
    let err = v8::Exception::type_error(scope, m);
    r.reject(scope, err);
    r.get_promise(scope)
}

fn reject_promise_dom_exc<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    msg: &str,
) -> v8::Local<'s, v8::Promise> {
    let r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let err = make_dom_exception(scope, name, msg);
    r.reject(scope, err);
    r.get_promise(scope)
}

fn create_readable_stream_for_bytes<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    bytes: &[u8],
) -> v8::Local<'s, v8::Value> {
    let Some(u8arr) = create_uint8_array_from_slice(scope, bytes) else {
        return v8::null(scope).into();
    };
    // Try `new ReadableStream({ start(controller) { if (chunk.byteLength) controller.enqueue(chunk); controller.close(); } })`
    let global = scope.get_current_context().global(scope);
    let rs_k = v8_str(scope, "ReadableStream");
    if let Some(rs_val) = global.get(scope, rs_k.into())
        && rs_val.is_function()
    {
        let code = v8_str(
            scope,
            "(function(chunk){ return new ReadableStream({ start(c) { if (chunk.byteLength > 0) c.enqueue(chunk); c.close(); } }); })",
        );
        if let Some(script) = v8::Script::compile(scope, code, None)
            && let Some(fn_v) = script.run(scope)
            && let Ok(f) = v8::Local::<v8::Function>::try_from(fn_v)
        {
            let undef = v8::undefined(scope);
            if let Some(stream) = f.call(scope, undef.into(), &[u8arr.into()]) {
                return stream;
            }
        }
    }
    // Standalone fallback stream object with `getReader()`
    let code = v8_str(
        scope,
        "(function(chunk){ let read = false; return { locked: false, getReader(){ this.locked = true; return { read(){ if (!read && chunk.byteLength > 0){ read = true; return Promise.resolve({ done: false, value: chunk }); } return Promise.resolve({ done: true, value: undefined }); }, releaseLock(){ this.locked = false; }, cancel(){ return Promise.resolve(); } }; } }; })",
    );
    if let Some(script) = v8::Script::compile(scope, code, None)
        && let Some(fn_v) = script.run(scope)
        && let Ok(f) = v8::Local::<v8::Function>::try_from(fn_v)
    {
        let undef = v8::undefined(scope);
        if let Some(stream) = f.call(scope, undef.into(), &[u8arr.into()]) {
            return stream;
        }
    }
    u8arr.into()
}

fn blob_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let bytes = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&slot)
            .map(|b| b.bytes.clone())
            .unwrap_or_default()
    };
    let s = String::from_utf8_lossy(&bytes).into_owned();
    let v = v8_str(scope, &s).into();
    rv.set(resolve_promise_val(scope, v).into());
}

fn blob_ab(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let bytes = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&slot)
            .map(|b| b.bytes.clone())
            .unwrap_or_default()
    };
    let u8 = create_uint8_array_from_slice(scope, &bytes).expect("u8arr");
    let ab: v8::Local<v8::Value> = u8.buffer(scope).unwrap().into();
    rv.set(resolve_promise_val(scope, ab).into());
}

fn blob_bytes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let bytes = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&slot)
            .map(|b| b.bytes.clone())
            .unwrap_or_default()
    };
    let u8: v8::Local<v8::Value> = create_uint8_array_from_slice(scope, &bytes)
        .expect("u8arr")
        .into();
    rv.set(resolve_promise_val(scope, u8).into());
}

fn blob_stream(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = blob_slot_of(scope, args.this()) else {
        return;
    };
    let bytes = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&slot)
            .map(|b| b.bytes.clone())
            .unwrap_or_default()
    };
    rv.set(create_readable_stream_for_bytes(scope, &bytes));
}

// ============================================================================
// FormData
// ============================================================================

fn form_data_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tmpl = get_graphics_template(scope, "FormData").expect("FormData template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle
        .0
        .borrow_mut()
        .fetch_ws
        .form_datas
        .insert(slot_id, FormDataRecord::default());
    let obj = wrap_new_form_data_with_template(
        scope,
        tmpl,
        FormDataState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn fd_make_entry(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
    filename: Option<String>,
) -> FormDataEntry {
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(val)
        && let Some(blob_slot) = blob_slot_of(scope, obj)
    {
        let existing = {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            handle.0.borrow().fetch_ws.blobs.get(&blob_slot).cloned()
        };
        if let Some(mut rec) = existing {
            let fname = filename
                .or_else(|| rec.file_name.clone())
                .unwrap_or_else(|| "blob".to_string());
            rec.file_name = Some(fname.clone());
            if rec.last_modified == 0 {
                rec.last_modified = now_epoch_millis();
            }
            let file_obj = spawn_blob_obj(scope, rec);
            let file_slot = blob_slot_of(scope, file_obj).unwrap();
            return FormDataEntry::Blob {
                blob_slot: file_slot,
                filename: fname,
            };
        }
    }
    FormDataEntry::Text(val.to_rust_string_lossy(scope))
}

fn fd_entry_to_js<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    entry: &FormDataEntry,
) -> v8::Local<'s, v8::Value> {
    match entry {
        FormDataEntry::Text(s) => v8_str(scope, s).into(),
        FormDataEntry::Blob {
            blob_slot,
            filename,
        } => {
            let rec = {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                handle.0.borrow().fetch_ws.blobs.get(blob_slot).cloned()
            };
            let Some(mut rec) = rec else {
                return v8::null(scope).into();
            };
            if rec.file_name.is_none() {
                rec.file_name = Some(filename.clone());
            }
            spawn_blob_obj(scope, rec).into()
        }
    }
}

fn fd_append(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "FormData.append requires name and value");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let fname = if args.length() > 2 && !args.get(2).is_undefined() {
        Some(args.get(2).to_rust_string_lossy(scope))
    } else {
        None
    };
    let entry = fd_make_entry(scope, args.get(1), fname);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(fd) = handle.0.borrow_mut().fetch_ws.form_datas.get_mut(&slot) {
        fd.entries.push((name, entry));
    }
}

fn fd_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "FormData.set requires name and value");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    let fname = if args.length() > 2 && !args.get(2).is_undefined() {
        Some(args.get(2).to_rust_string_lossy(scope))
    } else {
        None
    };
    let entry = fd_make_entry(scope, args.get(1), fname);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(fd) = handle.0.borrow_mut().fetch_ws.form_datas.get_mut(&slot) {
        let mut placed = false;
        let mut next = Vec::with_capacity(fd.entries.len() + 1);
        for (k, v) in fd.entries.drain(..) {
            if k == name {
                if !placed {
                    next.push((name.clone(), entry.clone()));
                    placed = true;
                }
            } else {
                next.push((k, v));
            }
        }
        if !placed {
            next.push((name, entry));
        }
        fd.entries = next;
    }
}

fn fd_delete(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(fd) = handle.0.borrow_mut().fetch_ws.form_datas.get_mut(&slot) {
        fd.entries.retain(|(k, _)| k != &name);
    }
}

fn fd_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    let found = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .form_datas
            .get(&slot)
            .and_then(|fd| {
                fd.entries
                    .iter()
                    .find(|(k, _)| k == &name)
                    .map(|(_, v)| v.clone())
            })
    };
    match found {
        Some(e) => rv.set(fd_entry_to_js(scope, &e)),
        None => rv.set(v8::null(scope).into()),
    }
}

fn fd_get_all(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    let items: Vec<FormDataEntry> = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .form_datas
            .get(&slot)
            .map(|fd| {
                fd.entries
                    .iter()
                    .filter(|(k, _)| k == &name)
                    .map(|(_, v)| v.clone())
                    .collect()
            })
            .unwrap_or_default()
    };
    let arr = v8::Array::new(scope, items.len() as i32);
    for (i, item) in items.iter().enumerate() {
        let jv = fd_entry_to_js(scope, item);
        arr.set_index(scope, i as u32, jv);
    }
    rv.set(arr.into());
}

fn fd_has(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let has = handle
        .0
        .borrow()
        .fetch_ws
        .form_datas
        .get(&slot)
        .is_some_and(|fd| fd.entries.iter().any(|(k, _)| k == &name));
    rv.set(v8::Boolean::new(scope, has).into());
}

fn fd_entries_arr(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_form_data_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let entries = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .form_datas
            .get(&slot)
            .map(|fd| fd.entries.clone())
            .unwrap_or_default()
    };
    let arr = v8::Array::new(scope, entries.len() as i32);
    for (i, (k, v)) in entries.iter().enumerate() {
        let pair = v8::Array::new(scope, 2);
        let ks = v8_str(scope, k);
        let jv = fd_entry_to_js(scope, v);
        pair.set_index(scope, 0, ks.into());
        pair.set_index(scope, 1, jv);
        arr.set_index(scope, i as u32, pair.into());
    }
    rv.set(arr.into());
}

// ============================================================================
// Headers
// ============================================================================

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            matches!(
                b,
                b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^'
                    | b'_' | b'`' | b'|' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
            )
        })
}

fn normalize_header_value(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim_matches(|c| matches!(c, '\t' | ' '));
    if trimmed.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
        return Err("Invalid header value containing NUL/CR/LF");
    }
    Ok(trimmed.to_string())
}

fn spawn_headers_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: HeadersRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl = get_graphics_template(scope, "Headers").expect("Headers template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle.0.borrow_mut().fetch_ws.headers.insert(slot_id, rec);
    let obj = wrap_new_headers_with_template(
        scope,
        tmpl,
        HeadersState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    (slot_id, obj)
}

fn headers_sorted_pairs(h: &HeadersRecord) -> Vec<(String, String)> {
    let mut combined: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, v) in &h.list {
        combined.entry(k.clone()).or_default().push(v.clone());
    }
    let mut pairs = Vec::new();
    for (k, vs) in combined {
        if k == "set-cookie" {
            for v in vs {
                pairs.push((k.clone(), v));
            }
        } else {
            pairs.push((k, vs.join(", ")));
        }
    }
    pairs
}

fn push_header_pair_value(
    scope: &mut v8::PinScope<'_, '_>,
    pair_val: v8::Local<'_, v8::Value>,
    sym_iter: v8::Local<'_, v8::Symbol>,
    out: &mut Vec<(String, String)>,
) -> Result<(), &'static str> {
    let (k, v) = if let Ok(pair) = v8::Local::<v8::Array>::try_from(pair_val) {
        if pair.length() != 2 {
            return Err("Headers sequence item must have length 2");
        }
        let k = pair
            .get_index(scope, 0)
            .map(|x| x.to_rust_string_lossy(scope))
            .unwrap_or_default();
        let v = pair
            .get_index(scope, 1)
            .map(|x| x.to_rust_string_lossy(scope))
            .unwrap_or_default();
        (k, v)
    } else if let Ok(pair_obj) = v8::Local::<v8::Object>::try_from(pair_val)
        && let Some(pair_iter_val) = pair_obj.get(scope, sym_iter.into())
        && let Ok(pair_iter_fn) = v8::Local::<v8::Function>::try_from(pair_iter_val)
    {
        let Some(iter_val) = pair_iter_fn.call(scope, pair_obj.into(), &[]) else {
            return Err("Headers sequence item iterator threw");
        };
        let Ok(iter_obj) = v8::Local::<v8::Object>::try_from(iter_val) else {
            return Err("Headers sequence item iterator is not an object");
        };
        let next_k = v8_str(scope, "next");
        let done_k = v8_str(scope, "done");
        let value_k = v8_str(scope, "value");
        let mut items = Vec::with_capacity(2);
        loop {
            let Some(next_val) = iter_obj.get(scope, next_k.into()) else {
                return Err("Headers sequence item iterator missing next");
            };
            let Ok(next_fn) = v8::Local::<v8::Function>::try_from(next_val) else {
                return Err("Headers sequence item iterator next is not callable");
            };
            let Some(step_val) = next_fn.call(scope, iter_obj.into(), &[]) else {
                return Err("Headers sequence item iterator.next() threw");
            };
            let Ok(step_obj) = v8::Local::<v8::Object>::try_from(step_val) else {
                return Err("Headers sequence item iterator step is not an object");
            };
            if step_obj
                .get(scope, done_k.into())
                .is_some_and(|d| d.boolean_value(scope))
            {
                break;
            }
            let val = step_obj
                .get(scope, value_k.into())
                .map(|x| x.to_rust_string_lossy(scope))
                .unwrap_or_default();
            items.push(val);
            if items.len() > 2 {
                return Err("Headers sequence item must have length 2");
            }
        }
        if items.len() != 2 {
            return Err("Headers sequence item must have length 2");
        }
        (items.remove(0), items.remove(0))
    } else {
        return Err("Headers sequence item must be [name, value]");
    };
    if !is_valid_header_name(&k) {
        return Err("Invalid header name");
    }
    let nv = normalize_header_value(&v)?;
    out.push((k.to_ascii_lowercase(), nv));
    Ok(())
}

fn fill_headers_from_init(
    scope: &mut v8::PinScope<'_, '_>,
    init: v8::Local<'_, v8::Value>,
    out: &mut Vec<(String, String)>,
) -> Result<(), &'static str> {
    if init.is_undefined() {
        return Ok(());
    }
    if init.is_null() {
        return Err("HeadersInit cannot be null");
    }
    let Ok(obj) = v8::Local::<v8::Object>::try_from(init) else {
        return Err("Invalid HeadersInit");
    };
    let sym_iter = v8::Symbol::get_iterator(scope);
    let has_own_iter = obj
        .has_own_property(scope, sym_iter.into())
        .unwrap_or(false);
    if !has_own_iter
        && obj.is_api_wrapper()
        && let Some(src_slot) = with_headers_state(scope, obj, |s| s.gc_slot_id)
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(src) = handle.0.borrow().fetch_ws.headers.get(&src_slot) {
            out.extend(src.list.clone());
        }
        return Ok(());
    }
    if let Some(iter_fn_val) = obj.get(scope, sym_iter.into())
        && !iter_fn_val.is_null_or_undefined()
    {
        let Ok(iter_fn) = v8::Local::<v8::Function>::try_from(iter_fn_val) else {
            return Err("HeadersInit @@iterator is not callable");
        };
        let Some(iter_val) = iter_fn.call(scope, obj.into(), &[]) else {
            return Err("HeadersInit iterator threw");
        };
        let Ok(iter_obj) = v8::Local::<v8::Object>::try_from(iter_val) else {
            return Err("HeadersInit iterator is not an object");
        };
        let next_k = v8_str(scope, "next");
        let done_k = v8_str(scope, "done");
        let value_k = v8_str(scope, "value");
        loop {
            let Some(next_val) = iter_obj.get(scope, next_k.into()) else {
                return Err("HeadersInit iterator missing next");
            };
            let Ok(next_fn) = v8::Local::<v8::Function>::try_from(next_val) else {
                return Err("HeadersInit iterator next is not callable");
            };
            let Some(step_val) = next_fn.call(scope, iter_obj.into(), &[]) else {
                return Err("HeadersInit iterator.next() threw");
            };
            let Ok(step_obj) = v8::Local::<v8::Object>::try_from(step_val) else {
                return Err("HeadersInit iterator step is not an object");
            };
            if step_obj
                .get(scope, done_k.into())
                .is_some_and(|d| d.boolean_value(scope))
            {
                break;
            }
            let Some(pair_val) = step_obj.get(scope, value_k.into()) else {
                return Err("HeadersInit sequence item missing");
            };
            push_header_pair_value(scope, pair_val, sym_iter, out)?;
        }
        return Ok(());
    }
    if let Some(names) = obj.get_own_property_names(scope, v8::GetPropertyNamesArgs::default()) {
        for i in 0..names.length() {
            if let Some(kv) = names.get_index(scope, i) {
                let k = kv.to_rust_string_lossy(scope);
                let v = obj
                    .get(scope, kv)
                    .map(|x| x.to_rust_string_lossy(scope))
                    .unwrap_or_default();
                if !is_valid_header_name(&k) {
                    return Err("Invalid header name");
                }
                let nv = normalize_header_value(&v)?;
                out.push((k.to_ascii_lowercase(), nv));
            }
        }
        return Ok(());
    }
    Err("Invalid HeadersInit")
}

fn headers_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let mut list = Vec::new();
    if args.length() > 0
        && !args.get(0).is_undefined()
        && let Err(m) = fill_headers_from_init(scope, args.get(0), &mut list)
    {
        throw_type_error(scope, m);
        return;
    }
    let (_, obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::None,
            list,
        },
    );
    rv.set(obj.into());
}

fn headers_append(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "Headers.append requires name and value");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    if !is_valid_header_name(&name) {
        throw_type_error(scope, "Invalid header name");
        return;
    }
    let val = match normalize_header_value(&args.get(1).to_rust_string_lossy(scope)) {
        Ok(v) => v,
        Err(m) => {
            throw_type_error(scope, m);
            return;
        }
    };
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    if let Some(h) = g.fetch_ws.headers.get_mut(&slot) {
        if h.guard == HeadersGuard::Immutable {
            drop(g);
            throw_type_error(scope, "Headers are immutable");
            return;
        }
        h.list.push((name.to_ascii_lowercase(), val));
    }
}

fn headers_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    if args.length() < 2 {
        throw_type_error(scope, "Headers.set requires name and value");
        return;
    }
    let name = args.get(0).to_rust_string_lossy(scope);
    if !is_valid_header_name(&name) {
        throw_type_error(scope, "Invalid header name");
        return;
    }
    let val = match normalize_header_value(&args.get(1).to_rust_string_lossy(scope)) {
        Ok(v) => v,
        Err(m) => {
            throw_type_error(scope, m);
            return;
        }
    };
    let lc = name.to_ascii_lowercase();
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    if let Some(h) = g.fetch_ws.headers.get_mut(&slot) {
        if h.guard == HeadersGuard::Immutable {
            drop(g);
            throw_type_error(scope, "Headers are immutable");
            return;
        }
        h.list.retain(|(k, _)| k != &lc);
        h.list.push((lc, val));
    }
}

fn headers_delete(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    if !is_valid_header_name(&name) {
        throw_type_error(scope, "Invalid header name");
        return;
    }
    let lc = name.to_ascii_lowercase();
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    if let Some(h) = g.fetch_ws.headers.get_mut(&slot) {
        if h.guard == HeadersGuard::Immutable {
            drop(g);
            throw_type_error(scope, "Headers are immutable");
            return;
        }
        h.list.retain(|(k, _)| k != &lc);
    }
}

fn headers_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    if !is_valid_header_name(&name) {
        throw_type_error(scope, "Invalid header name");
        return;
    }
    let lc = name.to_ascii_lowercase();
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    if let Some(h) = g.fetch_ws.headers.get(&slot) {
        let vals: Vec<&str> = h
            .list
            .iter()
            .filter(|(k, _)| k == &lc)
            .map(|(_, v)| v.as_str())
            .collect();
        if vals.is_empty() {
            rv.set(v8::null(scope).into());
        } else {
            let joined = vals.join(", ");
            rv.set(v8_str(scope, &joined).into());
        }
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn headers_has(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let name = args.get(0).to_rust_string_lossy(scope);
    if !is_valid_header_name(&name) {
        throw_type_error(scope, "Invalid header name");
        return;
    }
    let lc = name.to_ascii_lowercase();
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let has = handle
        .0
        .borrow()
        .fetch_ws
        .headers
        .get(&slot)
        .is_some_and(|h| h.list.iter().any(|(k, _)| k == &lc));
    rv.set(v8::Boolean::new(scope, has).into());
}

fn headers_get_set_cookie(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let cookies: Vec<String> = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .headers
            .get(&slot)
            .map(|h| {
                h.list
                    .iter()
                    .filter(|(k, _)| k == "set-cookie")
                    .map(|(_, v)| v.clone())
                    .collect()
            })
            .unwrap_or_default()
    };
    let arr = v8::Array::new(scope, cookies.len() as i32);
    for (i, c) in cookies.iter().enumerate() {
        let cv = v8_str(scope, c);
        arr.set_index(scope, i as u32, cv.into());
    }
    rv.set(arr.into());
}

fn headers_for_each(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_headers_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        throw_type_error(scope, "Headers.forEach requires callback");
        return;
    };
    let items: Vec<(String, String)> = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(h) = g.fetch_ws.headers.get(&slot) else {
            return;
        };
        headers_sorted_pairs(h)
    };
    let this_arg = if args.length() > 1 {
        args.get(1)
    } else {
        v8::undefined(scope).into()
    };
    let this_hdr: v8::Local<v8::Value> = args.this().into();
    for (k, v) in items {
        let vv = v8_str(scope, &v).into();
        let kv = v8_str(scope, &k).into();
        let _ = cb.call(scope, this_arg, &[vv, kv, this_hdr]);
    }
}

fn headers_iter_slot_of(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<u64> {
    let pk_k = v8_str(scope, "__gh_headers_iter_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    obj.get_private(scope, pk)
        .and_then(|v| v.integer_value(scope))
        .filter(|&n| n > 0)
        .map(|n| n as u64)
}

fn headers_iterator_next(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(iter_slot) = headers_iter_slot_of(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let step: Option<(HeadersIteratorKind, (String, String))> = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(rec) = g
            .fetch_ws
            .headers_iterators
            .get(&iter_slot)
            .map(|r| (r.headers_slot, r.kind, r.index, r.finished))
        else {
            return;
        };
        let (headers_slot, kind, index, finished) = rec;
        if finished {
            None
        } else {
            let pair = g
                .fetch_ws
                .headers
                .get(&headers_slot)
                .map(headers_sorted_pairs)
                .and_then(|pairs| pairs.get(index).cloned());
            if let Some(iter_rec) = g.fetch_ws.headers_iterators.get_mut(&iter_slot) {
                if pair.is_some() {
                    iter_rec.index += 1;
                } else {
                    iter_rec.finished = true;
                }
            }
            pair.map(|p| (kind, p))
        }
    };
    let res = v8::Object::new(scope);
    let value_k = v8_str(scope, "value");
    let done_k = v8_str(scope, "done");
    if let Some((kind, (k, v))) = step {
        let value: v8::Local<'_, v8::Value> = match kind {
            HeadersIteratorKind::Key => v8_str(scope, &k).into(),
            HeadersIteratorKind::Value => v8_str(scope, &v).into(),
            HeadersIteratorKind::KeyValue => {
                let arr = v8::Array::new(scope, 2);
                let ks = v8_str(scope, &k);
                let vs = v8_str(scope, &v);
                arr.set_index(scope, 0, ks.into());
                arr.set_index(scope, 1, vs.into());
                arr.into()
            }
        };
        res.set(scope, value_k.into(), value);
        let f = v8::Boolean::new(scope, false);
        res.set(scope, done_k.into(), f.into());
    } else {
        let u = v8::undefined(scope);
        res.set(scope, value_k.into(), u.into());
        let t = v8::Boolean::new(scope, true);
        res.set(scope, done_k.into(), t.into());
    }
    rv.set(res.into());
}

fn get_or_init_headers_iter_proto<'s>(
    scope: &mut v8::PinScope<'s, '_>,
) -> v8::Local<'s, v8::Object> {
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(g) = handle.0.borrow().fetch_ws.headers_iter_proto.as_ref() {
        return v8::Local::new(scope, g);
    }
    let proto = v8::Object::new(scope);
    let src = v8_str(
        scope,
        "Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]()))",
    );
    if let Some(script) = v8::Script::compile(scope, src, None)
        && let Some(iter_proto) = script.run(scope)
        && !iter_proto.is_null_or_undefined()
    {
        proto.set_prototype(scope, iter_proto);
    }
    if let Some(next_fn) = v8::Function::new(scope, headers_iterator_next) {
        let k = v8_str(scope, "next");
        proto.set(scope, k.into(), next_fn.into());
    }
    let sym_tag = v8::Symbol::get_to_string_tag(scope);
    let tag_val = v8_str(scope, "Headers Iterator");
    let _ = proto.create_data_property(scope, sym_tag.into(), tag_val.into());
    let g = v8::Global::new(scope, proto);
    handle.0.borrow_mut().fetch_ws.headers_iter_proto = Some(g);
    proto
}

fn spawn_headers_iterator(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    kind: HeadersIteratorKind,
    mut rv: v8::ReturnValue,
) {
    if !this.is_api_wrapper() {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let Some(headers_slot) = with_headers_state(scope, this, |s| s.gc_slot_id) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let iter_slot = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let id = g.alloc_slot_id();
        g.fetch_ws.headers_iterators.insert(
            id,
            HeadersIteratorRecord {
                headers_slot,
                kind,
                index: 0,
                finished: false,
            },
        );
        id
    };
    let proto = get_or_init_headers_iter_proto(scope);
    let obj = v8::Object::new(scope);
    obj.set_prototype(scope, proto.into());
    let pk_k = v8_str(scope, "__gh_headers_iter_slot__");
    let pk = v8::Private::for_api(scope, Some(pk_k));
    let slot_v = v8::Number::new(scope, iter_slot as f64);
    obj.set_private(scope, pk, slot_v.into());
    register_weak_slot(scope, obj, iter_slot);
    rv.set(obj.into());
}

fn headers_keys(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    spawn_headers_iterator(scope, args.this(), HeadersIteratorKind::Key, rv);
}

fn headers_values(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    spawn_headers_iterator(scope, args.this(), HeadersIteratorKind::Value, rv);
}

fn headers_entries(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    spawn_headers_iterator(scope, args.this(), HeadersIteratorKind::KeyValue, rv);
}

// ============================================================================
// Request & Response & fetch()
// ============================================================================

fn extract_body_bytes(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Result<(Option<Vec<u8>>, Option<String>), &'static str> {
    if val.is_undefined() || val.is_null() {
        return Ok((None, None));
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(val)
        && let Some(bslot) = blob_slot_of(scope, obj)
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(b) = handle.0.borrow().fetch_ws.blobs.get(&bslot) {
            let ct = if b.content_type.is_empty() {
                None
            } else {
                Some(b.content_type.clone())
            };
            return Ok((Some(b.bytes.clone()), ct));
        }
    }
    if (val.is_array_buffer() || val.is_array_buffer_view())
        && let Some(b) = read_array_buffer_view_bytes(scope, val)
    {
        return Ok((Some(b), None));
    }
    let s = val.to_rust_string_lossy(scope);
    Ok((
        Some(s.into_bytes()),
        Some("text/plain;charset=UTF-8".to_string()),
    ))
}

fn spawn_request_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: RequestRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl = get_graphics_template(scope, "Request").expect("Request template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle.0.borrow_mut().fetch_ws.requests.insert(slot_id, rec);
    let obj = wrap_new_request_with_template(
        scope,
        tmpl,
        RequestState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    (slot_id, obj)
}

fn spawn_response_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: ResponseRecord,
) -> (u64, v8::Local<'s, v8::Object>) {
    let tmpl = get_graphics_template(scope, "Response").expect("Response template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    handle
        .0
        .borrow_mut()
        .fetch_ws
        .responses
        .insert(slot_id, rec);
    let obj = wrap_new_response_with_template(
        scope,
        tmpl,
        ResponseState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    (slot_id, obj)
}

fn build_request_record(
    scope: &mut v8::PinScope<'_, '_>,
    input: v8::Local<'_, v8::Value>,
    init: Option<v8::Local<'_, v8::Object>>,
) -> Result<RequestRecord, &'static str> {
    let (_, _, doc_url, _) = current_host_context(scope);
    let existing_req = if let Ok(in_obj) = v8::Local::<v8::Object>::try_from(input)
        && in_obj.is_api_wrapper()
        && let Some(in_slot) = with_request_state(scope, in_obj, |s| s.gc_slot_id)
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle.0.borrow().fetch_ws.requests.get(&in_slot).cloned()
    } else {
        None
    };

    let mut rec = if let Some(existing) = existing_req {
        if existing.body_used {
            return Err("Cannot construct Request from Request with used body");
        }
        let cloned_list = {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            handle
                .0
                .borrow()
                .fetch_ws
                .headers
                .get(&existing.headers_slot)
                .map(|h| h.list.clone())
                .unwrap_or_default()
        };
        let (h_slot, h_obj) = spawn_headers_obj(
            scope,
            HeadersRecord {
                guard: HeadersGuard::None,
                list: cloned_list,
            },
        );
        RequestRecord {
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            ..existing
        }
    } else {
        let raw_url = if let Ok(in_obj) = v8::Local::<v8::Object>::try_from(input)
            && let Some(href) = get_obj_prop_string(scope, in_obj, "href")
            && !href.is_empty()
        {
            href
        } else {
            input.to_rust_string_lossy(scope)
        };
        let resolved = doc_url
            .join(&raw_url)
            .map_err(|_| "Failed to parse URL in Request")?;
        let (h_slot, h_obj) = spawn_headers_obj(
            scope,
            HeadersRecord {
                guard: HeadersGuard::None,
                list: Vec::new(),
            },
        );
        RequestRecord {
            method: "GET".to_string(),
            url: resolved.to_string(),
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            destination: String::new(),
            referrer: "about:client".to_string(),
            mode: "cors".to_string(),
            credentials: "same-origin".to_string(),
            signal_js: None,
            body: None,
            body_used: false,
        }
    };

    if let Some(init_obj) = init {
        if let Some(m) = get_obj_prop_string(scope, init_obj, "method") {
            let up = m.to_ascii_uppercase();
            rec.method = if matches!(
                up.as_str(),
                "DELETE" | "GET" | "HEAD" | "OPTIONS" | "POST" | "PUT"
            ) {
                up
            } else {
                m
            };
        }
        if let Some(hv) = get_obj_prop(scope, init_obj, "headers") {
            let mut list = Vec::new();
            fill_headers_from_init(scope, hv, &mut list)?;
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            if let Some(h) = handle
                .0
                .borrow_mut()
                .fetch_ws
                .headers
                .get_mut(&rec.headers_slot)
            {
                h.list = list;
            }
        }
        if let Some(bv) = get_obj_prop(scope, init_obj, "body") {
            if matches!(rec.method.as_str(), "GET" | "HEAD") && !bv.is_null_or_undefined() {
                return Err("Request with GET/HEAD method cannot have body");
            }
            let (body, default_ct) = extract_body_bytes(scope, bv)?;
            rec.body = body;
            if let Some(ct) = default_ct {
                let handle = GraphicsHostRegistryHandle::get_or_init(scope);
                if let Some(h) = handle
                    .0
                    .borrow_mut()
                    .fetch_ws
                    .headers
                    .get_mut(&rec.headers_slot)
                    && !h.list.iter().any(|(k, _)| k == "content-type")
                {
                    h.list.push(("content-type".to_string(), ct));
                }
            }
        }
        if let Some(mode) = get_obj_prop_string(scope, init_obj, "mode") {
            rec.mode = mode;
        }
        if let Some(creds) = get_obj_prop_string(scope, init_obj, "credentials") {
            rec.credentials = creds;
        }
        if let Some(sig) = get_obj_prop(scope, init_obj, "signal")
            && !sig.is_null_or_undefined()
        {
            rec.signal_js = Some(v8::Global::new(scope, sig));
        }
    }
    Ok(rec)
}

fn request_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "Request constructor requires input");
        return;
    }
    let init = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    match build_request_record(scope, args.get(0), init) {
        Ok(rec) => {
            let (_, obj) = spawn_request_obj(scope, rec);
            rv.set(obj.into());
        }
        Err(m) => throw_type_error(scope, m),
    }
}

fn response_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (body_opt, default_ct) = if args.length() > 0 && !args.get(0).is_null_or_undefined() {
        match extract_body_bytes(scope, args.get(0)) {
            Ok(res) => res,
            Err(m) => {
                throw_type_error(scope, m);
                return;
            }
        }
    } else {
        (None, None)
    };
    let mut status: u16 = 200;
    let mut status_text = String::new();
    let mut header_list = Vec::new();
    if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        if let Some(st) = get_obj_prop_u64(scope, init, "status") {
            if !(200..=599).contains(&st) {
                throw_range_error(scope, "Response status must be in [200, 599]");
                return;
            }
            status = st as u16;
        }
        if let Some(stxt) = get_obj_prop_string(scope, init, "statusText") {
            status_text = stxt;
        }
        if let Some(hv) = get_obj_prop(scope, init, "headers")
            && let Err(m) = fill_headers_from_init(scope, hv, &mut header_list)
        {
            throw_type_error(scope, m);
            return;
        }
    }
    if let Some(ct) = default_ct
        && !header_list.iter().any(|(k, _)| k == "content-type")
    {
        header_list.push(("content-type".to_string(), ct));
    }
    let (h_slot, h_obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::None,
            list: header_list,
        },
    );
    let has_body = body_opt.is_some();
    let (_, obj) = spawn_response_obj(
        scope,
        ResponseRecord {
            resp_type: "default".to_string(),
            url: String::new(),
            redirected: false,
            status,
            status_text,
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            body: body_opt.unwrap_or_default(),
            has_body,
            body_used: false,
        },
    );
    rv.set(obj.into());
}

fn response_static_error(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (h_slot, h_obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::Immutable,
            list: Vec::new(),
        },
    );
    let (_, obj) = spawn_response_obj(
        scope,
        ResponseRecord {
            resp_type: "error".to_string(),
            url: String::new(),
            redirected: false,
            status: 0,
            status_text: String::new(),
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            body: Vec::new(),
            has_body: false,
            body_used: false,
        },
    );
    rv.set(obj.into());
}

fn response_static_redirect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "Response.redirect requires url");
        return;
    }
    let (_, _, doc_url, _) = current_host_context(scope);
    let raw = args.get(0).to_rust_string_lossy(scope);
    let Ok(parsed) = doc_url.join(&raw) else {
        throw_type_error(scope, "Invalid URL in Response.redirect");
        return;
    };
    let status = if args.length() > 1 && !args.get(1).is_undefined() {
        args.get(1).uint32_value(scope).unwrap_or(0) as u16
    } else {
        302
    };
    if !matches!(status, 301 | 302 | 303 | 307 | 308) {
        throw_range_error(scope, "Invalid redirect status");
        return;
    }
    let (h_slot, h_obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::Immutable,
            list: vec![("location".to_string(), parsed.to_string())],
        },
    );
    let (_, obj) = spawn_response_obj(
        scope,
        ResponseRecord {
            resp_type: "default".to_string(),
            url: String::new(),
            redirected: false,
            status,
            status_text: String::new(),
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            body: Vec::new(),
            has_body: false,
            body_used: false,
        },
    );
    rv.set(obj.into());
}

fn response_static_json(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(json_str) = v8::json::stringify(scope, args.get(0)) else {
        throw_type_error(scope, "Failed to serialize value as JSON");
        return;
    };
    let json_bytes = json_str.to_rust_string_lossy(scope).into_bytes();
    let mut header_list = vec![("content-type".to_string(), "application/json".to_string())];
    let mut status: u16 = 200;
    let mut status_text = String::new();
    if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        if let Some(st) = get_obj_prop_u64(scope, init, "status") {
            status = st as u16;
        }
        if let Some(stxt) = get_obj_prop_string(scope, init, "statusText") {
            status_text = stxt;
        }
        if let Some(hv) = get_obj_prop(scope, init, "headers") {
            let _ = fill_headers_from_init(scope, hv, &mut header_list);
        }
    }
    let (h_slot, h_obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::None,
            list: header_list,
        },
    );
    let (_, obj) = spawn_response_obj(
        scope,
        ResponseRecord {
            resp_type: "default".to_string(),
            url: String::new(),
            redirected: false,
            status,
            status_text,
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            body: json_bytes,
            has_body: true,
            body_used: false,
        },
    );
    rv.set(obj.into());
}

enum BodyConsumeMode {
    Text,
    Json,
    ArrayBuffer,
    Bytes,
    Blob,
}

fn consume_body_common(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    mut rv: v8::ReturnValue,
    mode: BodyConsumeMode,
) {
    let bytes_and_ct: Result<(Vec<u8>, String), &'static str> =
        if let Some(slot) = with_response_state(scope, this, |s| s.gc_slot_id) {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let mut g = handle.0.borrow_mut();
            let Some(rec) = g.fetch_ws.responses.get_mut(&slot) else {
                return;
            };
            if rec.body_used {
                Err("Response body has already been consumed")
            } else {
                rec.body_used = true;
                let hs = rec.headers_slot;
                let bytes = rec.body.clone();
                let ct = g
                    .fetch_ws
                    .headers
                    .get(&hs)
                    .and_then(|h| {
                        h.list
                            .iter()
                            .find(|(k, _)| k == "content-type")
                            .map(|(_, v)| v.clone())
                    })
                    .unwrap_or_default();
                Ok((bytes, ct))
            }
        } else if let Some(slot) = with_request_state(scope, this, |s| s.gc_slot_id) {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let mut g = handle.0.borrow_mut();
            let Some(rec) = g.fetch_ws.requests.get_mut(&slot) else {
                return;
            };
            if rec.body_used {
                Err("Request body has already been consumed")
            } else {
                rec.body_used = true;
                let hs = rec.headers_slot;
                let bytes = rec.body.clone().unwrap_or_default();
                let ct = g
                    .fetch_ws
                    .headers
                    .get(&hs)
                    .and_then(|h| {
                        h.list
                            .iter()
                            .find(|(k, _)| k == "content-type")
                            .map(|(_, v)| v.clone())
                    })
                    .unwrap_or_default();
                Ok((bytes, ct))
            }
        } else {
            return;
        };

    let (bytes, ct) = match bytes_and_ct {
        Ok(x) => x,
        Err(m) => {
            rv.set(reject_promise_type_error(scope, m).into());
            return;
        }
    };

    match mode {
        BodyConsumeMode::Text => {
            let s = String::from_utf8_lossy(&bytes).into_owned();
            let sv = v8_str(scope, &s).into();
            rv.set(resolve_promise_val(scope, sv).into());
        }
        BodyConsumeMode::Json => {
            let s = String::from_utf8_lossy(&bytes).into_owned();
            let sv = v8_str(scope, &s);
            let r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
            if let Some(parsed) = v8::json::parse(scope, sv) {
                r.resolve(scope, parsed);
            } else {
                let err_m = v8_str(scope, "Unexpected end or invalid JSON in response body");
                let err = v8::Exception::syntax_error(scope, err_m);
                r.reject(scope, err);
            }
            rv.set(r.get_promise(scope).into());
        }
        BodyConsumeMode::ArrayBuffer => {
            let u8 = create_uint8_array_from_slice(scope, &bytes).expect("u8arr");
            let ab: v8::Local<v8::Value> = u8.buffer(scope).unwrap().into();
            rv.set(resolve_promise_val(scope, ab).into());
        }
        BodyConsumeMode::Bytes => {
            let u8: v8::Local<v8::Value> = create_uint8_array_from_slice(scope, &bytes)
                .expect("u8arr")
                .into();
            rv.set(resolve_promise_val(scope, u8).into());
        }
        BodyConsumeMode::Blob => {
            let b: v8::Local<v8::Value> = spawn_blob_obj(
                scope,
                BlobRecord {
                    bytes,
                    content_type: normalize_mime_type(&ct),
                    file_name: None,
                    last_modified: 0,
                },
            )
            .into();
            rv.set(resolve_promise_val(scope, b).into());
        }
    }
}

fn body_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    consume_body_common(scope, args.this(), rv, BodyConsumeMode::Text);
}
fn body_json(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    consume_body_common(scope, args.this(), rv, BodyConsumeMode::Json);
}
fn body_ab(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    consume_body_common(scope, args.this(), rv, BodyConsumeMode::ArrayBuffer);
}
fn body_bytes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    consume_body_common(scope, args.this(), rv, BodyConsumeMode::Bytes);
}
fn body_blob(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    consume_body_common(scope, args.this(), rv, BodyConsumeMode::Blob);
}

fn req_prop_method(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_request_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let m = handle
            .0
            .borrow()
            .fetch_ws
            .requests
            .get(&slot)
            .map(|r| r.method.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &m).into());
    }
}

fn req_prop_url(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_request_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = handle
            .0
            .borrow()
            .fetch_ws
            .requests
            .get(&slot)
            .map(|r| r.url.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &u).into());
    }
}

fn req_prop_headers(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_request_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        if let Some(r) = g.fetch_ws.requests.get(&slot) {
            rv.set(v8::Local::new(scope, &r.headers_js).into());
        }
    }
}

fn req_prop_body_used(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_request_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let used = handle
            .0
            .borrow()
            .fetch_ws
            .requests
            .get(&slot)
            .is_some_and(|r| r.body_used);
        rv.set(v8::Boolean::new(scope, used).into());
    }
}

fn req_clone(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    match build_request_record(scope, args.this().into(), None) {
        Ok(rec) => {
            let (_, obj) = spawn_request_obj(scope, rec);
            rv.set(obj.into());
        }
        Err(m) => throw_type_error(scope, m),
    }
}

fn resp_prop_status(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let st = handle
            .0
            .borrow()
            .fetch_ws
            .responses
            .get(&slot)
            .map(|r| r.status)
            .unwrap_or(0);
        rv.set(v8::Integer::new_from_unsigned(scope, u32::from(st)).into());
    }
}

fn resp_prop_ok(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let ok = handle
            .0
            .borrow()
            .fetch_ws
            .responses
            .get(&slot)
            .is_some_and(|r| (200..=299).contains(&r.status));
        rv.set(v8::Boolean::new(scope, ok).into());
    }
}

fn resp_prop_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let t = handle
            .0
            .borrow()
            .fetch_ws
            .responses
            .get(&slot)
            .map(|r| r.resp_type.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &t).into());
    }
}

fn resp_prop_url(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = handle
            .0
            .borrow()
            .fetch_ws
            .responses
            .get(&slot)
            .map(|r| r.url.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &u).into());
    }
}

fn resp_prop_headers(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        if let Some(r) = g.fetch_ws.responses.get(&slot) {
            rv.set(v8::Local::new(scope, &r.headers_js).into());
        }
    }
}

fn resp_prop_body(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let body = {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            let g = handle.0.borrow();
            g.fetch_ws
                .responses
                .get(&slot)
                .filter(|r| r.has_body)
                .map(|r| r.body.clone())
        };
        match body {
            Some(b) => rv.set(create_readable_stream_for_bytes(scope, &b)),
            None => rv.set(v8::null(scope).into()),
        }
    }
}

fn resp_prop_body_used(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let used = handle
            .0
            .borrow()
            .fetch_ws
            .responses
            .get(&slot)
            .is_some_and(|r| r.body_used);
        rv.set(v8::Boolean::new(scope, used).into());
    }
}

fn resp_clone(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(slot) = with_response_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let rec = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle.0.borrow().fetch_ws.responses.get(&slot).cloned()
    };
    let Some(rec) = rec else {
        return;
    };
    if rec.body_used {
        throw_type_error(scope, "Cannot clone Response whose body is already used");
        return;
    }
    let list = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .headers
            .get(&rec.headers_slot)
            .map(|h| h.list.clone())
            .unwrap_or_default()
    };
    let (h_slot, h_obj) = spawn_headers_obj(
        scope,
        HeadersRecord {
            guard: HeadersGuard::None,
            list,
        },
    );
    let (_, obj) = spawn_response_obj(
        scope,
        ResponseRecord {
            headers_slot: h_slot,
            headers_js: v8::Global::new(scope, h_obj),
            ..rec
        },
    );
    rv.set(obj.into());
}

fn fetch_fn(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        rv.set(reject_promise_type_error(scope, "fetch requires 1 argument").into());
        return;
    }
    let init = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let req_rec = match build_request_record(scope, args.get(0), init) {
        Ok(r) => r,
        Err(m) => {
            rv.set(reject_promise_type_error(scope, m).into());
            return;
        }
    };

    // Check AbortSignal state fail-closed.
    if let Some(sig_g) = &req_rec.signal_js {
        let sig_v = v8::Local::new(scope, sig_g);
        if let Ok(sig_o) = v8::Local::<v8::Object>::try_from(sig_v)
            && get_obj_prop_bool(scope, sig_o, "aborted").unwrap_or(false)
        {
            rv.set(reject_promise_dom_exc(scope, "AbortError", "The operation was aborted").into());
            return;
        }
    }

    let hdr_list = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        handle
            .0
            .borrow()
            .fetch_ws
            .headers
            .get(&req_rec.headers_slot)
            .map(|h| h.list.clone())
            .unwrap_or_default()
    };
    let mut fetch_req = FetchRequest {
        url: req_rec.url.clone(),
        method: req_rec.method,
        destination: FetchDestination::Fetch,
        headers: hdr_list,
        body: req_rec.body,
        solid_content_negotiation: false,
    };

    let (sink, caller, _, _) = current_host_context(scope);
    let verdict = sink.borrow().evaluate_security_policy(&caller, &fetch_req);
    match verdict {
        SecurityPolicyVerdict::Allow => {}
        SecurityPolicyVerdict::UpgradeToHttps => {
            if let Some(rest) = fetch_req.url.strip_prefix("http://") {
                fetch_req.url = format!("https://{rest}");
            }
        }
        SecurityPolicyVerdict::Block(reason) => {
            rv.set(
                reject_promise_type_error(
                    scope,
                    &format!("Blocked by host security policy: {reason}"),
                )
                .into(),
            );
            return;
        }
    }

    let final_url = fetch_req.url.clone();
    let resp_res = sink.borrow_mut().fetch(&caller, fetch_req);
    match resp_res {
        Ok(resp) => {
            let taint_str = match resp.tainting {
                ResponseTainting::Basic => "basic",
                ResponseTainting::Cors => "cors",
                ResponseTainting::Opaque => "opaque",
            };
            let normalized_headers: Vec<(String, String)> = resp
                .headers
                .into_iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect();
            let (h_slot, h_obj) = spawn_headers_obj(
                scope,
                HeadersRecord {
                    guard: HeadersGuard::None,
                    list: normalized_headers,
                },
            );
            let has_body = !resp.body.is_empty() || resp.status != 204;
            let (_, resp_obj) = spawn_response_obj(
                scope,
                ResponseRecord {
                    resp_type: taint_str.to_string(),
                    url: final_url,
                    redirected: false,
                    status: resp.status,
                    status_text: String::new(),
                    headers_slot: h_slot,
                    headers_js: v8::Global::new(scope, h_obj),
                    body: resp.body,
                    has_body,
                    body_used: false,
                },
            );
            rv.set(resolve_promise_val(scope, resp_obj.into()).into());
        }
        Err(e) => {
            rv.set(reject_promise_type_error(scope, &format!("Network fetch error: {e}")).into());
        }
    }
}

// ============================================================================
// CloseEvent, WebSocket, WebTransport
// ============================================================================

fn close_event_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "CloseEvent requires type");
        return;
    }
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let tmpl = get_graphics_template(scope, "CloseEvent").expect("CloseEvent template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let (was_clean, code, reason) = if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1))
    {
        (
            get_obj_prop_bool(scope, init, "wasClean").unwrap_or(false),
            get_obj_prop_u64(scope, init, "code").unwrap_or(0) as u16,
            get_obj_prop_string(scope, init, "reason").unwrap_or_default(),
        )
    } else {
        (false, 0, String::new())
    };
    let obj = wrap_new_close_event_with_template(
        scope,
        tmpl,
        CloseEventState {
            gc_slot_id: slot_id,
            was_clean,
            code,
            reason: reason.clone(),
            ..Default::default()
        },
        None,
    );
    let tk = v8_str(scope, "type");
    let tv = v8_str(scope, &ev_type);
    let _ = obj.create_data_property(scope, tk.into(), tv.into());
    let wk = v8_str(scope, "wasClean");
    let wv = v8::Boolean::new(scope, was_clean);
    let _ = obj.create_data_property(scope, wk.into(), wv.into());
    let ck = v8_str(scope, "code");
    let cv = v8::Integer::new_from_unsigned(scope, u32::from(code));
    let _ = obj.create_data_property(scope, ck.into(), cv.into());
    let rk = v8_str(scope, "reason");
    let rv_s = v8_str(scope, &reason);
    let _ = obj.create_data_property(scope, rk.into(), rv_s.into());
    rv.set(obj.into());
}

fn ws_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "WebSocket constructor requires url");
        return;
    }
    let raw_url = args.get(0).to_rust_string_lossy(scope);
    let Ok(parsed) = url::Url::parse(&raw_url) else {
        throw_dom_exception(scope, "SyntaxError", "Invalid WebSocket URL");
        return;
    };
    if !matches!(parsed.scheme(), "ws" | "wss" | "http" | "https") {
        throw_dom_exception(scope, "SyntaxError", "Invalid WebSocket URL scheme");
        return;
    }
    let mut protocols = Vec::new();
    if args.length() > 1 && !args.get(1).is_undefined() {
        let p = args.get(1);
        if p.is_string() {
            protocols.push(p.to_rust_string_lossy(scope));
        } else if let Ok(arr) = v8::Local::<v8::Array>::try_from(p) {
            for i in 0..arr.length() {
                if let Some(el) = arr.get_index(scope, i) {
                    protocols.push(el.to_rust_string_lossy(scope));
                }
            }
        }
    }

    let (sink, caller, _, _) = current_host_context(scope);
    let open_res = sink
        .borrow_mut()
        .ws_open(&caller, parsed.as_str(), &protocols);

    let tmpl = get_graphics_template(scope, "WebSocket").expect("WebSocket template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let (socket_id, ready_state, proto) = match open_res {
        Ok(id) => (
            Some(id),
            1u16,
            protocols.first().cloned().unwrap_or_default(),
        ),
        Err(_) => (None, 3u16, String::new()),
    };
    handle.0.borrow_mut().fetch_ws.websockets.insert(
        slot_id,
        WebSocketRecord {
            url: parsed.to_string(),
            socket_id,
            ready_state,
            buffered_amount: 0,
            extensions: String::new(),
            protocol: proto,
            binary_type: "blob".to_string(),
        },
    );
    let obj = wrap_new_web_socket_with_template(
        scope,
        tmpl,
        WebSocketState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn ws_send(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (ready_state, socket_id) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let g = handle.0.borrow();
        let Some(ws) = g.fetch_ws.websockets.get(&slot) else {
            return;
        };
        (ws.ready_state, ws.socket_id)
    };
    if ready_state == 0 {
        throw_dom_exception(scope, "InvalidStateError", "WebSocket is still CONNECTING");
        return;
    }
    if ready_state != 1 {
        return;
    }
    let val = args.get(0);
    let (payload, is_binary) = if let Ok(obj) = v8::Local::<v8::Object>::try_from(val)
        && let Some(bslot) = blob_slot_of(scope, obj)
    {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let b = handle
            .0
            .borrow()
            .fetch_ws
            .blobs
            .get(&bslot)
            .map(|r| r.bytes.clone())
            .unwrap_or_default();
        (b, true)
    } else if (val.is_array_buffer() || val.is_array_buffer_view())
        && let Some(b) = read_array_buffer_view_bytes(scope, val)
    {
        (b, true)
    } else {
        (val.to_rust_string_lossy(scope).into_bytes(), false)
    };
    if let Some(sid) = socket_id {
        let (sink, _, _, _) = current_host_context(scope);
        let _ = sink.borrow_mut().ws_send(sid, &payload, is_binary);
    }
}

fn ws_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let code = if args.length() > 0 && !args.get(0).is_undefined() {
        let c = args.get(0).uint32_value(scope).unwrap_or(0) as u16;
        if c != 1000 && !(3000..=4999).contains(&c) {
            throw_dom_exception(scope, "InvalidAccessError", "Invalid WebSocket close code");
            return;
        }
        c
    } else {
        1000
    };
    let reason = if args.length() > 1 && !args.get(1).is_undefined() {
        let r = args.get(1).to_rust_string_lossy(scope);
        if r.len() > 123 {
            throw_dom_exception(
                scope,
                "SyntaxError",
                "WebSocket close reason exceeds 123 bytes",
            );
            return;
        }
        r
    } else {
        String::new()
    };

    let socket_id = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(ws) = g.fetch_ws.websockets.get_mut(&slot) else {
            return;
        };
        ws.ready_state = 3;
        ws.socket_id
    };
    if let Some(sid) = socket_id {
        let (sink, _, _, _) = current_host_context(scope);
        let _ = sink.borrow_mut().ws_close(sid, code, &reason);
    }
    let cw = v8::Boolean::new(scope, true).into();
    let cc = v8::Integer::new_from_unsigned(scope, u32::from(code)).into();
    let cr = v8_str(scope, &reason).into();
    let ev = create_event_object(
        scope,
        "close",
        &[("wasClean", cw), ("code", cc), ("reason", cr)],
    );
    dispatch_event_on_object(scope, args.this(), ev);
}

fn ws_prop_url(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = handle
            .0
            .borrow()
            .fetch_ws
            .websockets
            .get(&slot)
            .map(|w| w.url.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &u).into());
    }
}

fn ws_prop_ready_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let rs = handle
            .0
            .borrow()
            .fetch_ws
            .websockets
            .get(&slot)
            .map(|w| w.ready_state)
            .unwrap_or(3);
        rv.set(v8::Integer::new_from_unsigned(scope, u32::from(rs)).into());
    }
}

fn ws_prop_protocol(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let p = handle
            .0
            .borrow()
            .fetch_ws
            .websockets
            .get(&slot)
            .map(|w| w.protocol.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &p).into());
    }
}

fn ws_prop_bin_type_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let bt = handle
            .0
            .borrow()
            .fetch_ws
            .websockets
            .get(&slot)
            .map(|w| w.binary_type.clone())
            .unwrap_or_else(|| "blob".to_string());
        rv.set(v8_str(scope, &bt).into());
    }
}

fn ws_prop_bin_type_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(slot) = with_web_socket_state(scope, args.this(), |s| s.gc_slot_id) {
        let v = args.get(0).to_rust_string_lossy(scope);
        if v == "blob" || v == "arraybuffer" {
            let handle = GraphicsHostRegistryHandle::get_or_init(scope);
            if let Some(w) = handle.0.borrow_mut().fetch_ws.websockets.get_mut(&slot) {
                w.binary_type = v;
            }
        }
    }
}

fn wt_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "WebTransport requires url");
        return;
    }
    let raw_url = args.get(0).to_rust_string_lossy(scope);
    let Ok(parsed) = url::Url::parse(&raw_url) else {
        throw_dom_exception(scope, "SyntaxError", "Invalid WebTransport URL");
        return;
    };
    if parsed.scheme() != "https" {
        throw_dom_exception(scope, "SyntaxError", "WebTransport requires https:// URL");
        return;
    }
    let (sink, caller, _, _) = current_host_context(scope);
    let open_res = sink.borrow_mut().wt_open(&caller, parsed.as_str());
    let tmpl = get_graphics_template(scope, "WebTransport").expect("WebTransport template");
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = handle.0.borrow_mut().alloc_slot_id();
    let closed_r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let draining_r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let ready_p: v8::Local<v8::Value> = match &open_res {
        Ok(_) => {
            let r = v8::PromiseResolver::new(scope).expect("PromiseResolver");
            let u = v8::undefined(scope);
            r.resolve(scope, u.into());
            r.get_promise(scope).into()
        }
        Err(e) => reject_promise_dom_exc(scope, "WebTransportError", &e.to_string()).into(),
    };
    let closed_p: v8::Local<v8::Value> = closed_r.get_promise(scope).into();
    let draining_p: v8::Local<v8::Value> = draining_r.get_promise(scope).into();
    handle.0.borrow_mut().fetch_ws.webtransports.insert(
        slot_id,
        WebTransportRecord {
            url: parsed.to_string(),
            session_id: open_res.ok(),
            closed: false,
            closed_resolver: Some(v8::Global::new(scope, closed_r)),
            draining_resolver: Some(v8::Global::new(scope, draining_r)),
        },
    );
    let obj = wrap_new_web_transport_with_template(
        scope,
        tmpl,
        WebTransportState {
            gc_slot_id: slot_id,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, slot_id);
    for (k, v) in [
        ("ready", ready_p),
        ("closed", closed_p),
        ("draining", draining_p),
    ] {
        let kk = v8_str(scope, k);
        obj.set(scope, kk.into(), v);
    }
    rv.set(obj.into());
}

fn wt_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(slot) = with_web_transport_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (sid, cr) = {
        let handle = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut g = handle.0.borrow_mut();
        let Some(wt) = g.fetch_ws.webtransports.get_mut(&slot) else {
            return;
        };
        if wt.closed {
            return;
        }
        wt.closed = true;
        (wt.session_id, wt.closed_resolver.take())
    };
    if let Some(id) = sid {
        let (sink, _, _, _) = current_host_context(scope);
        let _ = sink.borrow_mut().wt_close(id);
    }
    if let Some(cr_g) = cr {
        let resolver = v8::Local::new(scope, &cr_g);
        let info = v8::Object::new(scope);
        resolver.resolve(scope, info.into());
    }
}

// ============================================================================
// Registration & Global Installation
// ============================================================================

pub fn install(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    let event_target_tmpl = reg.get(scope, "EventTarget");
    let event_tmpl = reg.get(scope, "Event");

    // 1. Blob
    let blob_tmpl = {
        let tmpl = v8::FunctionTemplate::new(scope, blob_ctor);
        let cn = v8_str(scope, "Blob");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "size", blob_size_get);
        set_accessor_ro(scope, proto, "type", blob_type_get);
        set_method(scope, proto, "slice", blob_slice);
        set_method(scope, proto, "text", blob_text);
        set_method(scope, proto, "arrayBuffer", blob_ab);
        set_method(scope, proto, "bytes", blob_bytes);
        set_method(scope, proto, "stream", blob_stream);
        reg.register(scope, "Blob", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "Blob");
            global.set(scope, k.into(), ctor.into());
        }
        tmpl
    };

    // 2. File : Blob
    {
        let tmpl = v8::FunctionTemplate::new(scope, file_ctor);
        let cn = v8_str(scope, "File");
        tmpl.set_class_name(cn);
        tmpl.inherit(blob_tmpl);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "name", file_name_get);
        set_accessor_ro(scope, proto, "lastModified", file_last_mod_get);
        reg.register(scope, "File", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "File");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 3. FormData
    {
        let tmpl = v8::FunctionTemplate::new(scope, form_data_ctor);
        let cn = v8_str(scope, "FormData");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_method(scope, proto, "append", fd_append);
        set_method(scope, proto, "set", fd_set);
        set_method(scope, proto, "delete", fd_delete);
        set_method(scope, proto, "get", fd_get);
        set_method(scope, proto, "getAll", fd_get_all);
        set_method(scope, proto, "has", fd_has);
        set_method(scope, proto, "entries", fd_entries_arr);
        reg.register(scope, "FormData", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "FormData");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 4. Headers
    {
        let tmpl = v8::FunctionTemplate::new(scope, headers_ctor);
        let cn = v8_str(scope, "Headers");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_method(scope, proto, "append", headers_append);
        set_method(scope, proto, "set", headers_set);
        set_method(scope, proto, "delete", headers_delete);
        set_method(scope, proto, "get", headers_get);
        set_method(scope, proto, "has", headers_has);
        set_method(scope, proto, "getSetCookie", headers_get_set_cookie);
        set_method(scope, proto, "forEach", headers_for_each);
        set_method(scope, proto, "keys", headers_keys);
        set_method(scope, proto, "values", headers_values);
        set_method(scope, proto, "entries", headers_entries);
        let sym_iter = v8::Symbol::get_iterator(scope);
        let entries_tmpl = v8::FunctionTemplate::new(scope, headers_entries);
        proto.set(sym_iter.into(), entries_tmpl.into());
        reg.register(scope, "Headers", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "Headers");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 5. Request
    {
        let tmpl = v8::FunctionTemplate::new(scope, request_ctor);
        let cn = v8_str(scope, "Request");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "method", req_prop_method);
        set_accessor_ro(scope, proto, "url", req_prop_url);
        set_accessor_ro(scope, proto, "headers", req_prop_headers);
        set_accessor_ro(scope, proto, "bodyUsed", req_prop_body_used);
        set_method(scope, proto, "clone", req_clone);
        set_method(scope, proto, "text", body_text);
        set_method(scope, proto, "json", body_json);
        set_method(scope, proto, "arrayBuffer", body_ab);
        set_method(scope, proto, "bytes", body_bytes);
        set_method(scope, proto, "blob", body_blob);
        reg.register(scope, "Request", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "Request");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 6. Response
    {
        let tmpl = v8::FunctionTemplate::new(scope, response_ctor);
        let cn = v8_str(scope, "Response");
        tmpl.set_class_name(cn);
        set_static_method(scope, tmpl, "error", response_static_error);
        set_static_method(scope, tmpl, "redirect", response_static_redirect);
        set_static_method(scope, tmpl, "json", response_static_json);
        let proto = tmpl.prototype_template(scope);
        set_accessor_ro(scope, proto, "status", resp_prop_status);
        set_accessor_ro(scope, proto, "ok", resp_prop_ok);
        set_accessor_ro(scope, proto, "type", resp_prop_type);
        set_accessor_ro(scope, proto, "url", resp_prop_url);
        set_accessor_ro(scope, proto, "headers", resp_prop_headers);
        set_accessor_ro(scope, proto, "body", resp_prop_body);
        set_accessor_ro(scope, proto, "bodyUsed", resp_prop_body_used);
        set_method(scope, proto, "clone", resp_clone);
        set_method(scope, proto, "text", body_text);
        set_method(scope, proto, "json", body_json);
        set_method(scope, proto, "arrayBuffer", body_ab);
        set_method(scope, proto, "bytes", body_bytes);
        set_method(scope, proto, "blob", body_blob);
        reg.register(scope, "Response", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "Response");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 7. CloseEvent
    {
        let tmpl = v8::FunctionTemplate::new(scope, close_event_ctor);
        let cn = v8_str(scope, "CloseEvent");
        tmpl.set_class_name(cn);
        if let Some(et) = event_tmpl {
            tmpl.inherit(et);
        }
        reg.register(scope, "CloseEvent", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "CloseEvent");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 8. WebSocket : EventTarget
    {
        let tmpl = v8::FunctionTemplate::new(scope, ws_ctor);
        let cn = v8_str(scope, "WebSocket");
        tmpl.set_class_name(cn);
        if let Some(et) = event_target_tmpl {
            tmpl.inherit(et);
        }
        let proto = tmpl.prototype_template(scope);
        install_event_target_methods(scope, proto);
        for (name, val) in [
            ("CONNECTING", 0),
            ("OPEN", 1),
            ("CLOSING", 2),
            ("CLOSED", 3),
        ] {
            let k = v8_str(scope, name);
            let v = v8::Integer::new(scope, val);
            tmpl.set(k.into(), v.into());
            proto.set(k.into(), v.into());
        }
        set_accessor_ro(scope, proto, "url", ws_prop_url);
        set_accessor_ro(scope, proto, "readyState", ws_prop_ready_state);
        set_accessor_ro(scope, proto, "protocol", ws_prop_protocol);
        set_accessor_rw(
            scope,
            proto,
            "binaryType",
            ws_prop_bin_type_get,
            ws_prop_bin_type_set,
        );
        set_method(scope, proto, "send", ws_send);
        set_method(scope, proto, "close", ws_close);
        reg.register(scope, "WebSocket", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "WebSocket");
            global.set(scope, k.into(), ctor.into());
        }
    }

    // 9. WebTransport
    {
        let tmpl = v8::FunctionTemplate::new(scope, wt_ctor);
        let cn = v8_str(scope, "WebTransport");
        tmpl.set_class_name(cn);
        let proto = tmpl.prototype_template(scope);
        set_method(scope, proto, "close", wt_close);
        reg.register(scope, "WebTransport", tmpl);
        if let Some(ctor) = tmpl.get_function(scope) {
            let k = v8_str(scope, "WebTransport");
            global.set(scope, k.into(), ctor.into());
        }
    }

    register_graphics_templates(scope, reg);

    // Global `fetch(input, init)`
    if let Some(ft) = v8::Function::new(scope, fetch_fn) {
        let fk = v8_str(scope, "fetch");
        global.set(scope, fk.into(), ft.into());
    }
}
