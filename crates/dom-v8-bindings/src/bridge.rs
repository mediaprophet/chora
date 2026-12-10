//! Frozen intra-crate and `js-v8-host` bridge contracts (`ATP-9-0`).
//!
//! Only this module (plus `webidl-codegen` generated `$OUT_DIR/*.rs`) may use
//! `#[allow(unsafe_code)]`, strictly for `v8::cppgc` wrapper/downcast helpers
//! and bounds-checked `ArrayBuffer`/`BackingStore` slice copies.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use browser_abi::dom::NodeId;
use browser_abi::gpu::{SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{CallerContext, Nonce, ReplyError, RouteStamp};
use dom_core::{DocumentStyleHost, DocumentTree};
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{HostKeyHandle, KeyUsage, WebCryptoAlgorithm};
use host_capabilities::messaging::{HostMessagingEligibility, validate_host_messaging_eligibility};
use host_capabilities::net_storage::{
    FetchRequest, FetchResponse, PermissionDecision, PermissionKind, SecurityPolicyVerdict,
    StorageAreaKind,
};

/// Registry of `v8::FunctionTemplate`s shared across `core_dom` and `graphics_host`
/// within a single V8 `Isolate` / `Context`.
#[derive(Default)]
pub struct TemplateRegistry {
    templates: BTreeMap<&'static str, v8::Global<v8::FunctionTemplate>>,
}

impl TemplateRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        scope: &mut v8::PinScope<'_, '_>,
        name: &'static str,
        tmpl: v8::Local<'_, v8::FunctionTemplate>,
    ) {
        let global = v8::Global::new(scope, tmpl);
        self.templates.insert(name, global);
    }

    pub fn get<'s>(
        &self,
        scope: &mut v8::PinScope<'s, '_>,
        name: &str,
    ) -> Option<v8::Local<'s, v8::FunctionTemplate>> {
        self.templates.get(name).map(|g| v8::Local::new(scope, g))
    }

    /// Calls `v8::FunctionTemplate::inherit` so `child` inherits `parent`'s prototype chain.
    pub fn inherit(&self, scope: &mut v8::PinScope<'_, '_>, child: &str, parent: &str) -> bool {
        let Some(child_tmpl) = self.get(scope, child) else {
            return false;
        };
        let Some(parent_tmpl) = self.get(scope, parent) else {
            return false;
        };
        child_tmpl.inherit(parent_tmpl);
        true
    }

    pub fn contains(&self, name: &str) -> bool {
        self.templates.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.templates.keys().copied()
    }

    pub fn clear(&mut self) {
        self.templates.clear();
    }
}

/// Safe atomic lifecycle counters shared with `spa_gc_soak` and `cppgc` wrapper tests.
#[derive(Clone, Debug, Default)]
pub struct WrapperLifecycleCounters {
    pub trace_calls: Arc<AtomicUsize>,
    pub drop_calls: Arc<AtomicUsize>,
    pub spawned_count: Arc<AtomicUsize>,
}

impl WrapperLifecycleCounters {
    pub fn record_spawn(&self) {
        self.spawned_count.fetch_add(1, Ordering::SeqCst);
    }

    pub fn record_trace(&self) {
        self.trace_calls.fetch_add(1, Ordering::SeqCst);
    }

    pub fn record_drop(&self) {
        self.drop_calls.fetch_add(1, Ordering::SeqCst);
    }

    pub fn leaked_count(&self) -> usize {
        let spawned = self.spawned_count.load(Ordering::SeqCst);
        let dropped = self.drop_calls.load(Ordering::SeqCst);
        spawned.saturating_sub(dropped)
    }
}

/// Scheduled browser event-loop task category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduledTaskKind {
    Timeout,
    Interval,
    AnimationFrame,
    Microtask,
}

/// Queued timer, animation frame, or microtask callback bound to a realm epoch generation.
pub struct ScheduledTask {
    pub id: u64,
    pub kind: ScheduledTaskKind,
    pub epoch_generation: u64,
    pub delay_ms: u64,
    pub due_at: Instant,
    pub interval_ms: u64,
    pub callback: v8::Global<v8::Function>,
    pub args: Vec<v8::Global<v8::Value>>,
    pub cancelled: bool,
}

/// Recorded Promise rejection event tracked by `HostPromiseRejectionTracker`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromiseRejectionRecord {
    pub id: u64,
    pub reason: String,
    pub handled: bool,
}

/// Outcome of submitting a `HostMessaging` request to the host boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostMessagingAdmission {
    Pending { request_id: Nonce },
    Immediate(Result<String, ReplyError>),
}

/// Host capability dispatch boundary implemented by `js-v8-host::HostCapabilityRouter`.
pub trait HostDispatchSink {
    fn host_messaging_submit(
        &mut self,
        request_id: Nonce,
        caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
    ) -> Result<HostMessagingAdmission, ReplyError> {
        let _ = (request_id, caller, eligibility, channel, payload);
        Err(ReplyError::Unavailable)
    }

    fn host_messaging_poll_replies(&mut self) -> Vec<(Nonce, Result<String, ReplyError>)> {
        Vec::new()
    }

    fn host_messaging_pending_count(&self) -> usize {
        0
    }

    fn on_navigation_epoch_changed(
        &mut self,
        caller: &CallerContext,
        new_url: &str,
    ) -> Vec<(Nonce, ReplyError)> {
        let _ = (caller, new_url);
        Vec::new()
    }

    fn fetch(
        &mut self,
        caller: &CallerContext,
        request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError> {
        let _ = (caller, request);
        Err(CapabilityError::Unavailable)
    }

    fn evaluate_security_policy(
        &self,
        caller: &CallerContext,
        request: &FetchRequest,
    ) -> SecurityPolicyVerdict {
        let _ = (caller, request);
        SecurityPolicyVerdict::Block("host capability unavailable".to_string())
    }

    fn ws_open(
        &mut self,
        caller: &CallerContext,
        url: &str,
        protocols: &[String],
    ) -> Result<u64, CapabilityError> {
        let _ = (caller, url, protocols);
        Err(CapabilityError::Unavailable)
    }

    fn ws_send(
        &mut self,
        socket_id: u64,
        payload: &[u8],
        is_binary: bool,
    ) -> Result<(), CapabilityError> {
        let _ = (socket_id, payload, is_binary);
        Err(CapabilityError::Unavailable)
    }

    fn ws_close(&mut self, socket_id: u64, code: u16, reason: &str) -> Result<(), CapabilityError> {
        let _ = (socket_id, code, reason);
        Err(CapabilityError::Unavailable)
    }

    fn wt_open(&mut self, caller: &CallerContext, url: &str) -> Result<u64, CapabilityError> {
        let _ = (caller, url);
        Err(CapabilityError::Unavailable)
    }

    fn wt_close(&mut self, session_id: u64) -> Result<(), CapabilityError> {
        let _ = session_id;
        Err(CapabilityError::Unavailable)
    }

    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError> {
        let _ = (caller, key_id, algorithm, allowed_usages);
        Err(CapabilityError::NotSupported)
    }

    fn keystore_sign(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        let _ = (handle, caller, data);
        Err(CapabilityError::NotSupported)
    }

    fn keystore_verify(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        let _ = (handle, caller, data, signature);
        Err(CapabilityError::NotSupported)
    }

    fn keystore_encapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        let _ = (handle, caller);
        Err(CapabilityError::NotSupported)
    }

    fn keystore_decapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        let _ = (handle, caller, ciphertext);
        Err(CapabilityError::NotSupported)
    }

    fn revoke_keystore_epoch(&mut self, webview: &str, navigation_epoch: Nonce) {
        let _ = (webview, navigation_epoch);
    }

    fn storage_get(
        &self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError> {
        let _ = (caller, area, key);
        Err(CapabilityError::Unavailable)
    }

    fn storage_set(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError> {
        let _ = (caller, area, key, value);
        Err(CapabilityError::Unavailable)
    }

    fn storage_remove(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError> {
        let _ = (caller, area, key);
        Err(CapabilityError::Unavailable)
    }

    fn storage_clear(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError> {
        let _ = (caller, area);
        Err(CapabilityError::Unavailable)
    }

    fn query_permission(&self, caller: &CallerContext, kind: PermissionKind) -> PermissionDecision {
        let _ = (caller, kind);
        PermissionDecision::Denied
    }

    fn request_permission(
        &mut self,
        caller: &CallerContext,
        kind: PermissionKind,
    ) -> Result<PermissionDecision, CapabilityError> {
        let _ = (caller, kind);
        Ok(PermissionDecision::Denied)
    }

    fn gpu_register_surface(
        &mut self,
        stamp: RouteStamp,
        format: SurfacePixelFormat,
    ) -> Result<u64, CapabilityError> {
        let _ = (stamp, format);
        Err(CapabilityError::Unavailable)
    }

    fn gpu_present_surface(
        &mut self,
        surface_id: u64,
        stamp: RouteStamp,
        handle: ZeroCopyGpuHandle,
    ) -> Result<(), CapabilityError> {
        let _ = (surface_id, stamp, handle);
        Err(CapabilityError::Unavailable)
    }

    fn gpu_retire_surface(&mut self, surface_id: u64) -> Result<(), CapabilityError> {
        let _ = surface_id;
        Err(CapabilityError::Unavailable)
    }
}

/// Fail-closed default sink used when no host capability router is attached.
#[derive(Default)]
pub struct NullHostDispatchSink;

impl HostDispatchSink for NullHostDispatchSink {}

/// Microtask checkpoint hook registered by DOM subsystems (e.g. `MutationObserver`).
pub type MicrotaskFlushHook = Rc<RefCell<dyn FnMut(&mut v8::PinScope<'_, '_>)>>;

/// Shared per-realm runtime state attached to a `v8::Isolate` via `Isolate::set_slot::<RealmRuntimeHandle>`.
pub struct RealmRuntime {
    pub dom: DocumentTree,
    pub styles: DocumentStyleHost,
    pub caller: CallerContext,
    pub eligibility: HostMessagingEligibility,
    pub document_url: url::Url,
    pub route_stamp: RouteStamp,
    pub capability_sink: Rc<RefCell<dyn HostDispatchSink>>,
    pub pending_timers: VecDeque<ScheduledTask>,
    pub next_timer_id: u64,
    pub microtask_dirty: bool,
    pub lifecycle_counters: WrapperLifecycleCounters,
    pub node_wrapper_cache: BTreeMap<NodeId, v8::Weak<v8::Object>>,
    pub pending_host_promises: BTreeMap<Nonce, v8::Global<v8::PromiseResolver>>,
    pub microtask_flush_hooks: Vec<MicrotaskFlushHook>,
    pub promise_rejections: Vec<PromiseRejectionRecord>,
    pub epoch_generation: u64,
}

impl RealmRuntime {
    pub fn new(
        caller: CallerContext,
        document_url: url::Url,
        route_stamp: RouteStamp,
        capability_sink: Rc<RefCell<dyn HostDispatchSink>>,
    ) -> Self {
        let origin_str = document_url.origin().ascii_serialization();
        let url_scheme = document_url.scheme().to_string();
        let eligibility = HostMessagingEligibility {
            is_window: true,
            is_top_level: true,
            is_fully_active: true,
            sandboxing_flags_empty: true,
            url_scheme: url_scheme.clone(),
            origin_scheme: url_scheme,
            script_reported_origin: origin_str,
            authoritative_origin: caller.origin.clone(),
        };
        Self {
            dom: DocumentTree::new(),
            styles: DocumentStyleHost::new(),
            caller,
            eligibility,
            document_url,
            route_stamp,
            capability_sink,
            pending_timers: VecDeque::new(),
            next_timer_id: 1,
            microtask_dirty: false,
            lifecycle_counters: WrapperLifecycleCounters::default(),
            node_wrapper_cache: BTreeMap::new(),
            pending_host_promises: BTreeMap::new(),
            microtask_flush_hooks: Vec::new(),
            promise_rejections: Vec::new(),
            epoch_generation: 1,
        }
    }

    pub fn validate_host_messaging(&self) -> Result<(), ReplyError> {
        validate_host_messaging_eligibility(&self.eligibility)
    }

    pub fn schedule_task(&mut self, mut task: ScheduledTask) -> u64 {
        let id = self.next_timer_id;
        self.next_timer_id = self.next_timer_id.wrapping_add(1).max(1);
        task.id = id;
        task.epoch_generation = self.epoch_generation;
        self.pending_timers.push_back(task);
        id
    }

    pub fn cancel_task(&mut self, id: u64) -> bool {
        let mut found = false;
        for task in &mut self.pending_timers {
            if task.id == id && !task.cancelled {
                task.cancelled = true;
                found = true;
            }
        }
        self.pending_timers.retain(|t| !t.cancelled);
        found
    }

    pub fn prune_dead_wrappers(&mut self) {
        self.node_wrapper_cache.retain(|_, weak| !weak.is_empty());
    }

    /// Rotates navigation epoch, cancels stale timers/wrappers, and clears expired host state.
    pub fn rotate_navigation_epoch(
        &mut self,
        new_epoch: Nonce,
        new_url: Option<url::Url>,
    ) -> Vec<(Nonce, ReplyError)> {
        let old_epoch = self.caller.navigation_epoch;
        let webview = self.caller.webview.clone();
        self.caller.navigation_epoch = new_epoch;
        if let Some(url) = new_url {
            let origin_str = url.origin().ascii_serialization();
            let scheme = url.scheme().to_string();
            self.document_url = url;
            self.eligibility.url_scheme = scheme.clone();
            self.eligibility.origin_scheme = scheme;
            self.eligibility.script_reported_origin = origin_str;
            self.eligibility.authoritative_origin = self.caller.origin.clone();
        }
        self.epoch_generation = self.epoch_generation.wrapping_add(1).max(1);
        self.pending_timers.clear();
        self.microtask_dirty = false;
        self.node_wrapper_cache.clear();
        self.promise_rejections.clear();

        let mut sink = self.capability_sink.borrow_mut();
        sink.revoke_keystore_epoch(&webview, old_epoch);
        sink.on_navigation_epoch_changed(&self.caller, self.document_url.as_str())
    }

    /// Drops all V8 handles before the owning `v8::Isolate` is disposed.
    pub fn clear_v8_handles(&mut self) {
        self.pending_timers.clear();
        self.node_wrapper_cache.clear();
        self.pending_host_promises.clear();
        self.microtask_flush_hooks.clear();
        self.promise_rejections.clear();
    }
}

/// Safe `Isolate::set_slot` handle wrapping `Rc<RefCell<RealmRuntime>>`.
#[derive(Clone)]
pub struct RealmRuntimeHandle(pub Rc<RefCell<RealmRuntime>>);

impl RealmRuntimeHandle {
    pub fn new(runtime: RealmRuntime) -> Self {
        Self(Rc::new(RefCell::new(runtime)))
    }

    pub fn from_isolate(isolate: &v8::Isolate) -> Option<Self> {
        isolate.get_slot::<Self>().cloned()
    }
}

/// Reads bytes from a V8 `ArrayBufferView` or `ArrayBuffer` (`byte_offset..byte_offset+byte_length`)
/// bounds-checked against `BackingStore::byte_length()`.
pub fn read_array_buffer_view_bytes(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Option<Vec<u8>> {
    if let Ok(view) = v8::Local::<v8::ArrayBufferView>::try_from(val) {
        if view.has_buffer()
            && let Some(ab) = view.buffer(scope)
            && ab.was_detached()
        {
            return None;
        }
        let len = view.byte_length();
        if len == 0 {
            return Some(Vec::new());
        }
        let offset = view.byte_offset();
        let store = view.get_backing_store()?;
        let store_len = store.byte_length();
        let end = offset.checked_add(len)?;
        if end > store_len {
            return None;
        }
        let data = store.data()?;
        #[allow(unsafe_code)]
        // SAFETY: `store` is a valid V8 `BackingStore` of `store_len` bytes, and we verified
        // `offset + len <= store_len` and `len > 0` with non-null `data`.
        let bytes = unsafe {
            let ptr = data.as_ptr().cast::<u8>().add(offset);
            std::slice::from_raw_parts(ptr, len).to_vec()
        };
        return Some(bytes);
    }

    if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(val) {
        if ab.was_detached() {
            return None;
        }
        let len = ab.byte_length();
        if len == 0 {
            return Some(Vec::new());
        }
        let store = ab.get_backing_store();
        let store_len = store.byte_length();
        if len > store_len {
            return None;
        }
        let data = store.data()?;
        #[allow(unsafe_code)]
        // SAFETY: `store` is a valid non-detached V8 `BackingStore` of `store_len >= len` bytes
        // with non-null `data`.
        let bytes = unsafe {
            let ptr = data.as_ptr().cast::<u8>();
            std::slice::from_raw_parts(ptr, len).to_vec()
        };
        return Some(bytes);
    }

    None
}

/// Allocates a new `v8::Uint8Array` backed by a fresh `v8::ArrayBuffer` containing `bytes`.
pub fn create_uint8_array_from_slice<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    bytes: &[u8],
) -> Option<v8::Local<'s, v8::Uint8Array>> {
    let backing = v8::ArrayBuffer::new_backing_store_from_vec(bytes.to_vec()).make_shared();
    let ab = v8::ArrayBuffer::with_backing_store(scope, &backing);
    v8::Uint8Array::new(scope, ab, 0, bytes.len())
}

/// Allocates a `v8::cppgc::GarbageCollected` value on the isolate's `CppHeap` and wraps `obj`.
pub fn allocate_and_wrap<const TAG: u16, T: v8::cppgc::GarbageCollected + 'static>(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    value: T,
) -> bool {
    if !obj.is_api_wrapper() {
        return false;
    }
    let Some(cpp_heap) = scope.get_cpp_heap() else {
        return false;
    };
    #[allow(unsafe_code)]
    {
        // SAFETY: `member` is immediately attached to `obj` via `v8::Object::wrap::<TAG, T>`.
        let member = unsafe { v8::cppgc::make_garbage_collected(cpp_heap, value) };
        // SAFETY: Caller supplies a unique `TAG` matching `T` within this `CppHeap`.
        unsafe { v8::Object::wrap::<TAG, T>(scope, obj, &member) };
    }
    true
}

/// Safely borrows a wrapped `cppgc` object matching `TAG` and `T`.
pub fn with_wrapped<const TAG: u16, T: v8::cppgc::GarbageCollected, R>(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    f: impl FnOnce(&T) -> R,
) -> Option<R> {
    #[allow(unsafe_code)]
    {
        // SAFETY: `unwrap` checks `TAG` and returns `None` on tag mismatch.
        let ptr = unsafe { v8::Object::unwrap::<TAG, T>(scope, obj) }?;
        // SAFETY: `ptr` remains pinned on stack for the duration of `f` within `PinScope`.
        let wrapper = unsafe { ptr.as_ref() };
        Some(f(wrapper))
    }
}
