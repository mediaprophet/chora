//! Shared safe runtime registry, `v8::Weak` finalizer cleanup, `EventTarget` listener
//! dispatch, and V8 value/DOMException helpers for `graphics_host` (`Worker 9C`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use browser_abi::ipc::{CallerContext, RouteStamp};
use url::Url;

use crate::bridge::{HostDispatchSink, NullHostDispatchSink, RealmRuntimeHandle};

/// Safe per-Isolate registry holding rich Rust state for `graphics_host` `cppgc` wrappers.
///
/// Entries are keyed by a monotonic `slot_id: u64` stored inside each generated `<Iface>State.gc_slot_id`
/// and paired with a `v8::Weak::with_finalizer` guard so V8 garbage collection automatically
/// reclaims Rust state when the JS wrapper becomes unreachable.
pub type SlotDropCallback = Box<dyn FnOnce(&mut GraphicsHostRegistry)>;

pub struct GraphicsHostRegistry {
    next_slot_id: u64,
    pub weak_guards: BTreeMap<u64, v8::Weak<v8::Object>>,
    pub drop_callbacks: BTreeMap<u64, SlotDropCallback>,
    pub templates: BTreeMap<&'static str, v8::Global<v8::FunctionTemplate>>,
    pub canvas2d: BTreeMap<u64, crate::graphics_host::canvas2d::Canvas2DContextState>,
    pub path2d: BTreeMap<u64, crate::graphics_host::canvas2d::Path2DData>,
    pub image_data: BTreeMap<u64, crate::graphics_host::canvas2d::ImageDataRecord>,
    pub gradients: BTreeMap<u64, crate::graphics_host::canvas2d::CanvasGradientData>,
    pub patterns: BTreeMap<u64, crate::graphics_host::canvas2d::CanvasPatternData>,
    pub html_canvases: BTreeMap<u64, crate::graphics_host::canvas2d::HtmlCanvasState>,
    pub gpu: crate::graphics_host::webgpu::GpuHostState,
    pub crypto_keys: BTreeMap<u64, crate::graphics_host::webcrypto::CryptoKeyRecord>,
    pub storage: crate::graphics_host::storage::StorageHostState,
    pub fetch_ws: crate::graphics_host::fetch_ws::FetchWsHostState,
    pub fallback_sink: Rc<RefCell<dyn HostDispatchSink>>,
    pub fallback_caller: CallerContext,
    pub fallback_url: Url,
    pub fallback_stamp: RouteStamp,
    pub disposed_slots: AtomicUsize,
}

impl Default for GraphicsHostRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphicsHostRegistry {
    pub fn new() -> Self {
        Self {
            next_slot_id: 1,
            weak_guards: BTreeMap::new(),
            drop_callbacks: BTreeMap::new(),
            templates: BTreeMap::new(),
            canvas2d: BTreeMap::new(),
            path2d: BTreeMap::new(),
            image_data: BTreeMap::new(),
            gradients: BTreeMap::new(),
            patterns: BTreeMap::new(),
            html_canvases: BTreeMap::new(),
            gpu: crate::graphics_host::webgpu::GpuHostState::new(),
            crypto_keys: BTreeMap::new(),
            storage: crate::graphics_host::storage::StorageHostState::default(),
            fetch_ws: crate::graphics_host::fetch_ws::FetchWsHostState::default(),
            fallback_sink: Rc::new(RefCell::new(NullHostDispatchSink)),
            fallback_caller: CallerContext {
                engine_instance: [1; 16],
                webview: "standalone-webview".to_string(),
                pipeline: "standalone-pipeline".to_string(),
                navigation_epoch: [1; 16],
                origin: "https://localhost".to_string(),
                private_browsing: false,
            },
            fallback_url: Url::parse("https://localhost/").expect("valid fallback URL"),
            fallback_stamp: RouteStamp {
                session: [1; 16],
                view: 1,
                generation: 1,
                document: 1,
                viewport: 1,
            },
            disposed_slots: AtomicUsize::new(0),
        }
    }

    pub fn alloc_slot_id(&mut self) -> u64 {
        let id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.wrapping_add(1).max(1);
        id
    }

    pub fn release_slot(&mut self, slot_id: u64) {
        self.weak_guards.remove(&slot_id);
        if let Some(cb) = self.drop_callbacks.remove(&slot_id) {
            cb(self);
        }
        self.canvas2d.remove(&slot_id);
        self.path2d.remove(&slot_id);
        self.image_data.remove(&slot_id);
        self.gradients.remove(&slot_id);
        self.patterns.remove(&slot_id);
        self.html_canvases.remove(&slot_id);
        self.gpu.release_slot(slot_id);
        self.crypto_keys.remove(&slot_id);
        self.storage.release_slot(slot_id);
        self.fetch_ws.release_slot(slot_id);
        self.disposed_slots.fetch_add(1, Ordering::SeqCst);
    }
}

pub fn register_graphics_templates(
    scope: &mut v8::PinScope<'_, '_>,
    reg: &crate::bridge::TemplateRegistry,
) {
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut g = handle.0.borrow_mut();
    for name in reg.names() {
        if let Some(t) = reg.get(scope, name) {
            let global = v8::Global::new(scope, t);
            g.templates.insert(name, global);
        }
    }
}

pub fn get_graphics_template<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
) -> Option<v8::Local<'s, v8::FunctionTemplate>> {
    let handle = GraphicsHostRegistryHandle::get_or_init(scope);
    let g = handle.0.borrow();
    g.templates.get(name).map(|t| v8::Local::new(scope, t))
}

/// Safe `Isolate::set_slot` handle wrapping `Rc<RefCell<GraphicsHostRegistry>>`.
#[derive(Clone)]
pub struct GraphicsHostRegistryHandle(pub Rc<RefCell<GraphicsHostRegistry>>);

impl GraphicsHostRegistryHandle {
    pub fn get_or_init(isolate: &mut v8::Isolate) -> Self {
        if let Some(existing) = isolate.get_slot::<Self>() {
            return existing.clone();
        }
        let handle = Self(Rc::new(RefCell::new(GraphicsHostRegistry::new())));
        isolate.set_slot(handle.clone());
        handle
    }
}

/// Registers a `v8::Weak::with_finalizer` on `obj` so `slot_id` is released from
/// `GraphicsHostRegistry` when `obj` is garbage-collected.
pub fn register_weak_slot(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    slot_id: u64,
) {
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let weak = v8::Weak::with_finalizer(
        scope,
        obj,
        Box::new(move |isolate: &mut v8::Isolate| {
            if let Some(handle) = isolate.get_slot::<GraphicsHostRegistryHandle>().cloned() {
                handle.0.borrow_mut().release_slot(slot_id);
            }
        }),
    );
    reg.0.borrow_mut().weak_guards.insert(slot_id, weak);
}

/// Registers a `v8::Weak::with_finalizer` with a custom cleanup closure executed when `obj` is GC'd.
pub fn register_weak_slot_with_cleanup(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    slot_id: u64,
    cleanup: impl FnOnce(&mut GraphicsHostRegistry) + 'static,
) {
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    reg.0
        .borrow_mut()
        .drop_callbacks
        .insert(slot_id, Box::new(cleanup));
    register_weak_slot(scope, obj, slot_id);
}

/// Resolves the active `(HostDispatchSink, CallerContext, Url, RouteStamp)` from `RealmRuntimeHandle`
/// if attached, or falls back to `GraphicsHostRegistry`'s standalone fail-closed defaults.
pub fn current_host_context(
    isolate: &mut v8::Isolate,
) -> (
    Rc<RefCell<dyn HostDispatchSink>>,
    CallerContext,
    Url,
    RouteStamp,
) {
    if let Some(rt) = RealmRuntimeHandle::from_isolate(isolate) {
        let borrow = rt.0.borrow();
        return (
            Rc::clone(&borrow.capability_sink),
            borrow.caller.clone(),
            borrow.document_url.clone(),
            borrow.route_stamp,
        );
    }
    let reg = GraphicsHostRegistryHandle::get_or_init(isolate);
    let borrow = reg.0.borrow();
    (
        Rc::clone(&borrow.fallback_sink),
        borrow.fallback_caller.clone(),
        borrow.fallback_url.clone(),
        borrow.fallback_stamp,
    )
}

pub fn v8_str<'s>(scope: &mut v8::PinScope<'s, '_>, s: &str) -> v8::Local<'s, v8::String> {
    v8::String::new(scope, s).unwrap_or_else(|| v8::String::empty(scope))
}

pub fn throw_type_error(scope: &mut v8::PinScope<'_, '_>, message: &str) {
    let msg = v8_str(scope, message);
    let err = v8::Exception::type_error(scope, msg);
    scope.throw_exception(err);
}

pub fn throw_range_error(scope: &mut v8::PinScope<'_, '_>, message: &str) {
    let msg = v8_str(scope, message);
    let err = v8::Exception::range_error(scope, msg);
    scope.throw_exception(err);
}

/// Throws a DOMException-shaped Error object with `.name` and `.message` (and `.code`).
pub fn make_dom_exception<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    message: &str,
) -> v8::Local<'s, v8::Value> {
    let global = scope.get_current_context().global(scope);
    let ctor_key = v8_str(scope, "DOMException");
    if let Some(ctor_val) = global.get(scope, ctor_key.into())
        && let Ok(ctor_fn) = v8::Local::<v8::Function>::try_from(ctor_val)
    {
        let msg_v = v8_str(scope, message).into();
        let name_v = v8_str(scope, name).into();
        if let Some(instance) = ctor_fn.new_instance(scope, &[msg_v, name_v]) {
            return instance.into();
        }
    }
    let msg = v8_str(scope, message);
    let err = v8::Exception::error(scope, msg);
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(err) {
        let name_k = v8_str(scope, "name");
        let name_v = v8_str(scope, name);
        obj.set(scope, name_k.into(), name_v.into());
        let code = match name {
            "IndexSizeError" => 1,
            "HierarchyRequestError" => 3,
            "WrongDocumentError" => 4,
            "InvalidCharacterError" => 5,
            "NotFoundError" => 8,
            "NotSupportedError" => 9,
            "InvalidStateError" => 11,
            "SyntaxError" => 12,
            "InvalidAccessError" => 15,
            "SecurityError" => 18,
            "NetworkError" => 19,
            "AbortError" => 20,
            "QuotaExceededError" => 22,
            "DataCloneError" => 25,
            "ReadOnlyError" => 0,
            "DataError" => 0,
            "ConstraintError" => 0,
            "OperationError" => 0,
            _ => 0,
        };
        let code_k = v8_str(scope, "code");
        let code_v = v8::Integer::new(scope, code);
        obj.set(scope, code_k.into(), code_v.into());
    }
    err
}

pub fn throw_dom_exception(scope: &mut v8::PinScope<'_, '_>, name: &str, message: &str) {
    let err = make_dom_exception(scope, name, message);
    scope.throw_exception(err);
}

pub fn reject_with_dom_exception<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    message: &str,
) -> v8::Local<'s, v8::Promise> {
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let err = make_dom_exception(scope, name, message);
    resolver.reject(scope, err);
    resolver.get_promise(scope)
}

pub fn reject_with_type_error<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    message: &str,
) -> v8::Local<'s, v8::Promise> {
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let msg = v8_str(scope, message);
    let err = v8::Exception::type_error(scope, msg);
    resolver.reject(scope, err);
    resolver.get_promise(scope)
}

pub fn illegal_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    throw_type_error(scope, "Illegal constructor");
}

pub fn set_method(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let key = v8_str(scope, name);
    let fn_tmpl = v8::FunctionTemplate::new(scope, cb);
    proto.set(key.into(), fn_tmpl.into());
}

pub fn set_static_method(
    scope: &mut v8::PinScope<'_, '_>,
    tmpl: v8::Local<'_, v8::FunctionTemplate>,
    name: &str,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let key = v8_str(scope, name);
    let fn_tmpl = v8::FunctionTemplate::new(scope, cb);
    tmpl.set(key.into(), fn_tmpl.into());
}

pub fn set_accessor_ro(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    getter: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let key = v8_str(scope, name);
    let g = v8::FunctionTemplate::new(scope, getter);
    proto.set_accessor_property(key.into(), Some(g), None, v8::PropertyAttribute::NONE);
}

pub fn set_accessor_rw(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    getter: impl v8::MapFnTo<v8::FunctionCallback>,
    setter: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let key = v8_str(scope, name);
    let g = v8::FunctionTemplate::new(scope, getter);
    let s = v8::FunctionTemplate::new(scope, setter);
    proto.set_accessor_property(key.into(), Some(g), Some(s), v8::PropertyAttribute::NONE);
}

pub fn get_obj_prop<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<v8::Local<'s, v8::Value>> {
    let key = v8_str(scope, name);
    obj.get(scope, key.into()).filter(|v| !v.is_undefined())
}

pub fn get_obj_prop_string(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<String> {
    let val = get_obj_prop(scope, obj, name)?;
    if val.is_null() {
        return None;
    }
    Some(val.to_rust_string_lossy(scope))
}

pub fn get_obj_prop_u64(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<u64> {
    let val = get_obj_prop(scope, obj, name)?;
    val.integer_value(scope).and_then(|n| u64::try_from(n).ok())
}

pub fn get_obj_prop_bool(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<bool> {
    let val = get_obj_prop(scope, obj, name)?;
    Some(val.boolean_value(scope))
}

/// Installs lightweight `EventTarget` methods (`addEventListener`, `removeEventListener`,
/// `dispatchEvent`) backed by a `v8::Private` listener map on `this` so `GPUDevice`,
/// `WebSocket`, `IDBRequest`, `IDBOpenDBRequest`, `IDBTransaction`, and `IDBDatabase`
/// work identically both with `core_dom` and standalone.
pub fn install_event_target_methods(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
) {
    set_method(scope, proto, "addEventListener", et_add_event_listener);
    set_method(
        scope,
        proto,
        "removeEventListener",
        et_remove_event_listener,
    );
    set_method(scope, proto, "dispatchEvent", et_dispatch_event);
}

fn listeners_private_key<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Private> {
    let name = v8_str(scope, "__graphics_host_event_listeners__");
    v8::Private::for_api(scope, Some(name))
}

fn handler_private_key<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    event_type: &str,
) -> v8::Local<'s, v8::Private> {
    let name = v8_str(scope, &format!("__graphics_host_on_{event_type}__"));
    v8::Private::for_api(scope, Some(name))
}

pub fn get_event_handler_prop<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    this: v8::Local<'_, v8::Object>,
    event_type: &str,
) -> v8::Local<'s, v8::Value> {
    let pk = handler_private_key(scope, event_type);
    this.get_private(scope, pk)
        .unwrap_or_else(|| v8::null(scope).into())
}

pub fn set_event_handler_prop(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    event_type: &str,
    val: v8::Local<'_, v8::Value>,
) {
    let pk = handler_private_key(scope, event_type);
    if val.is_function() || val.is_object() {
        this.set_private(scope, pk, val);
    } else {
        let null = v8::null(scope).into();
        this.set_private(scope, pk, null);
    }
}

fn get_or_create_listener_map<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    this: v8::Local<'_, v8::Object>,
) -> v8::Local<'s, v8::Object> {
    let pk = listeners_private_key(scope);
    if let Some(existing) = this.get_private(scope, pk)
        && let Ok(obj) = v8::Local::<v8::Object>::try_from(existing)
    {
        return obj;
    }
    let map = v8::Object::new(scope);
    this.set_private(scope, pk, map.into());
    map
}

fn et_add_event_listener(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if args.length() < 2 {
        return;
    }
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let callback = args.get(1);
    if !callback.is_function() && !callback.is_object() {
        return;
    }
    let once = if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(2)) {
        get_obj_prop_bool(scope, opts, "once").unwrap_or(false)
    } else {
        false
    };

    let map = get_or_create_listener_map(scope, this);
    let key = v8_str(scope, &ev_type);
    let arr = if let Some(v) = map.get(scope, key.into())
        && let Ok(a) = v8::Local::<v8::Array>::try_from(v)
    {
        a
    } else {
        let a = v8::Array::new(scope, 0);
        map.set(scope, key.into(), a.into());
        a
    };

    let len = arr.length();
    for i in 0..len {
        if let Some(entry_val) = arr.get_index(scope, i)
            && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
            && let Some(cb) = get_obj_prop(scope, entry, "cb")
            && cb.strict_equals(callback)
        {
            return;
        }
    }

    let entry = v8::Object::new(scope);
    let cb_k = v8_str(scope, "cb");
    entry.set(scope, cb_k.into(), callback);
    let once_k = v8_str(scope, "once");
    let once_v = v8::Boolean::new(scope, once);
    entry.set(scope, once_k.into(), once_v.into());
    arr.set_index(scope, len, entry.into());
}

fn et_remove_event_listener(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if args.length() < 2 {
        return;
    }
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let callback = args.get(1);
    let map = get_or_create_listener_map(scope, this);
    let key = v8_str(scope, &ev_type);
    let Some(v) = map.get(scope, key.into()) else {
        return;
    };
    let Ok(arr) = v8::Local::<v8::Array>::try_from(v) else {
        return;
    };
    let new_arr = v8::Array::new(scope, 0);
    let mut out_idx = 0;
    for i in 0..arr.length() {
        if let Some(entry_val) = arr.get_index(scope, i)
            && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
            && let Some(cb) = get_obj_prop(scope, entry, "cb")
            && cb.strict_equals(callback)
        {
            continue;
        }
        if let Some(entry_val) = arr.get_index(scope, i) {
            new_arr.set_index(scope, out_idx, entry_val);
            out_idx += 1;
        }
    }
    map.set(scope, key.into(), new_arr.into());
}

fn et_dispatch_event(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let event = args.get(0);
    let Ok(event_obj) = v8::Local::<v8::Object>::try_from(event) else {
        throw_type_error(
            scope,
            "Failed to execute 'dispatchEvent': parameter 1 is not of type 'Event'.",
        );
        return;
    };
    let ok = dispatch_event_on_object(scope, this, event_obj);
    rv.set(v8::Boolean::new(scope, ok).into());
}

/// Dispatches `event_obj` to `on<type>` and `addEventListener` listeners on `target`.
pub fn dispatch_event_on_object(
    scope: &mut v8::PinScope<'_, '_>,
    target: v8::Local<'_, v8::Object>,
    event_obj: v8::Local<'_, v8::Object>,
) -> bool {
    let ev_type = get_obj_prop_string(scope, event_obj, "type").unwrap_or_default();
    let target_k = v8_str(scope, "target");
    let current_target_k = v8_str(scope, "currentTarget");
    let _ = event_obj.create_data_property(scope, target_k.into(), target.into());
    let _ = event_obj.create_data_property(scope, current_target_k.into(), target.into());

    // Invoke `on<type>` IDL handler first if registered.
    let pk = handler_private_key(scope, &ev_type);
    if let Some(handler_val) = target.get_private(scope, pk)
        && let Ok(handler_fn) = v8::Local::<v8::Function>::try_from(handler_val)
    {
        let _ = handler_fn.call(scope, target.into(), &[event_obj.into()]);
    }

    let map = get_or_create_listener_map(scope, target);
    let key = v8_str(scope, &ev_type);
    if let Some(v) = map.get(scope, key.into())
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(v)
    {
        let len = arr.length();
        let mut kept = Vec::new();
        let mut to_call = Vec::new();
        for i in 0..len {
            if let Some(entry_val) = arr.get_index(scope, i)
                && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
            {
                let once = get_obj_prop_bool(scope, entry, "once").unwrap_or(false);
                if !once {
                    kept.push(entry_val);
                }
                if let Some(cb) = get_obj_prop(scope, entry, "cb") {
                    to_call.push(cb);
                }
            }
        }
        let next_arr = v8::Array::new(scope, kept.len() as i32);
        for (idx, item) in kept.into_iter().enumerate() {
            next_arr.set_index(scope, idx as u32, item);
        }
        map.set(scope, key.into(), next_arr.into());

        for cb in to_call {
            if let Ok(f) = v8::Local::<v8::Function>::try_from(cb) {
                let _ = f.call(scope, target.into(), &[event_obj.into()]);
            } else if let Ok(obj) = v8::Local::<v8::Object>::try_from(cb)
                && let Some(he) = get_obj_prop(scope, obj, "handleEvent")
                && let Ok(f) = v8::Local::<v8::Function>::try_from(he)
            {
                let _ = f.call(scope, obj.into(), &[event_obj.into()]);
            }
            if get_obj_prop_bool(scope, event_obj, "__stop_immediate__").unwrap_or(false) {
                break;
            }
        }
    }

    !get_obj_prop_bool(scope, event_obj, "defaultPrevented").unwrap_or(false)
}

/// Creates a standard `Event` (using `globalThis.Event` if `core_dom` installed it, or a fallback object).
pub fn create_event_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    event_type: &str,
    extra_props: &[(&str, v8::Local<'s, v8::Value>)],
) -> v8::Local<'s, v8::Object> {
    let global = scope.get_current_context().global(scope);
    let ev_key = v8_str(scope, "Event");
    let obj = if let Some(ev_ctor_val) = global.get(scope, ev_key.into())
        && let Ok(ev_ctor) = v8::Local::<v8::Function>::try_from(ev_ctor_val)
    {
        let t = v8_str(scope, event_type).into();
        ev_ctor
            .new_instance(scope, &[t])
            .unwrap_or_else(|| v8::Object::new(scope))
    } else {
        let o = v8::Object::new(scope);
        let tk = v8_str(scope, "type");
        let tv = v8_str(scope, event_type);
        o.set(scope, tk.into(), tv.into());
        let dpk = v8_str(scope, "defaultPrevented");
        let dpv = v8::Boolean::new(scope, false);
        o.set(scope, dpk.into(), dpv.into());
        o
    };
    for (k, v) in extra_props {
        let key = v8_str(scope, k);
        obj.set(scope, key.into(), *v);
    }
    obj
}

pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
