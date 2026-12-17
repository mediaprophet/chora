//! One-time V8 platform / `cppgc` initialization and `near_heap_limit` FFI trampolines.
//!
//! This is the ONLY module in `js-v8-host` permitted to contain `#[allow(unsafe_code)]`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};

static V8_INIT_ONCE: Once = Once::new();
static V8_PROCESS_LOCK: Mutex<()> = Mutex::new(());
static V8_PLATFORM: std::sync::OnceLock<v8::SharedRef<v8::Platform>> = std::sync::OnceLock::new();

/// Initializes the global V8 platform, `v8::cppgc`, and V8 runtime exactly once per process.
///
/// Always configures `--no_freeze_flags_after_init --expose_gc` before platform initialization.
/// Safe to invoke concurrently from multiple threads.
pub fn ensure_v8_initialized() {
    V8_INIT_ONCE.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        let _ = V8_PLATFORM.set(platform.clone());
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

/// Pumps pending V8 foreground platform tasks (such as async WebAssembly compilation completions).
pub fn pump_v8_platform(isolate: &mut v8::Isolate) -> bool {
    if let Some(platform) = V8_PLATFORM.get() {
        v8::Platform::pump_message_loop(platform, isolate, false)
    } else {
        false
    }
}

/// Acquires a process-wide coordination lock after ensuring V8 is initialized.
pub fn acquire_v8_guard() -> std::sync::MutexGuard<'static, ()> {
    ensure_v8_initialized();
    V8_PROCESS_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Exits `isolate` immediately after `v8::Isolate::new` so multiple per-origin isolates
/// can coexist on the same thread and be dropped in any order.
pub fn exit_newly_created_isolate(isolate: &v8::Isolate) {
    #[allow(unsafe_code)]
    // SAFETY: `v8::Isolate::new` enters the isolate upon creation; exiting it immediately
    // balances that initial entry so `EnteredIsolateGuard` controls active isolate scope.
    unsafe {
        isolate.exit();
    }
}

/// Re-enters `isolate` immediately before `OwnedIsolate` drops so `OwnedIsolate::drop`
/// observes `Isolate::GetCurrent() == self` and disposes cleanly.
pub fn enter_isolate_for_drop(isolate: &v8::Isolate) {
    #[allow(unsafe_code)]
    // SAFETY: Balances `exit_newly_created_isolate` immediately prior to `OwnedIsolate::drop`.
    unsafe {
        isolate.enter();
    }
}

/// RAII guard entering an unentered `v8::OwnedIsolate` for the duration of a scoped operation.
pub struct EnteredIsolateGuard<'a> {
    isolate: &'a mut v8::OwnedIsolate,
}

impl<'a> EnteredIsolateGuard<'a> {
    pub fn enter(isolate: &'a mut v8::OwnedIsolate) -> Self {
        #[allow(unsafe_code)]
        // SAFETY: `isolate` is valid for `'a` and unentered while idle; `Drop` calls `exit()`.
        unsafe {
            isolate.enter();
        }
        Self { isolate }
    }

    pub fn isolate_mut(&mut self) -> &mut v8::OwnedIsolate {
        self.isolate
    }
}

impl Drop for EnteredIsolateGuard<'_> {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Balances `isolate.enter()` in `EnteredIsolateGuard::enter`.
        unsafe {
            self.isolate.exit();
        }
    }
}

/// Shared atomic state updated when V8 approaches an isolate's configured heap limit.
pub struct NearHeapLimitState {
    pub hit_count: AtomicUsize,
    pub exceeded: AtomicBool,
    pub last_current_limit: AtomicUsize,
    pub last_initial_limit: AtomicUsize,
    pub max_heap_bytes: usize,
    pub grace_bytes: usize,
    isolate_handle: Mutex<Option<v8::IsolateHandle>>,
}

impl NearHeapLimitState {
    pub fn new(max_heap_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            hit_count: AtomicUsize::new(0),
            exceeded: AtomicBool::new(false),
            last_current_limit: AtomicUsize::new(0),
            last_initial_limit: AtomicUsize::new(0),
            max_heap_bytes,
            grace_bytes: 16 * 1024 * 1024,
            isolate_handle: Mutex::new(None),
        })
    }

    pub fn bind_isolate_handle(&self, handle: v8::IsolateHandle) {
        let mut guard = self
            .isolate_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(handle);
    }

    pub fn reset_exceeded(&self) {
        self.exceeded.store(false, Ordering::SeqCst);
    }

    pub fn is_exceeded(&self) -> bool {
        self.exceeded.load(Ordering::SeqCst)
    }

    pub fn hits(&self) -> usize {
        self.hit_count.load(Ordering::SeqCst)
    }
}

/// RAII token tracking a registered `near_heap_limit` callback pointer on an `Isolate`.
pub struct NearHeapLimitRegistration {
    state_ptr: *const NearHeapLimitState,
    active: bool,
}

impl NearHeapLimitRegistration {
    /// Registers `near_heap_limit_trampoline` on `isolate` and retains an `Arc` refcount
    /// until [`Self::unregister`] is called before `isolate` is disposed.
    pub fn register(isolate: &mut v8::Isolate, state: Arc<NearHeapLimitState>) -> Self {
        state.bind_isolate_handle(isolate.thread_safe_handle());
        let state_ptr = Arc::into_raw(state);
        #[allow(unsafe_code)]
        {
            // SAFETY: `state_ptr` was created via `Arc::into_raw` and remains valid and pinned on
            // the heap until `unregister` reclaims it after removing the callback from `isolate`.
            isolate
                .add_near_heap_limit_callback(near_heap_limit_trampoline, state_ptr as *mut c_void);
        }
        Self {
            state_ptr,
            active: true,
        }
    }

    /// Removes the callback from `isolate` and reclaims the `Arc<NearHeapLimitState>` reference.
    pub fn unregister(&mut self, isolate: &mut v8::Isolate, restore_limit: usize) {
        if self.active {
            self.active = false;
            isolate.remove_near_heap_limit_callback(near_heap_limit_trampoline, restore_limit);
            #[allow(unsafe_code)]
            // SAFETY: The callback was removed from `isolate` above, so V8 will no longer invoke
            // `near_heap_limit_trampoline` with `self.state_ptr`; reclaim the matching `Arc`.
            unsafe {
                drop(Arc::from_raw(self.state_ptr));
            }
        }
    }
}

impl Drop for NearHeapLimitRegistration {
    fn drop(&mut self) {
        // Fallback cleanup if the isolate was already disposed without calling `unregister`.
        if self.active {
            self.active = false;
            #[allow(unsafe_code)]
            // SAFETY: `self.state_ptr` came from `Arc::into_raw`; reclaiming it on drop prevents
            // leaking the `Arc` once the owner is tearing down.
            unsafe {
                drop(Arc::from_raw(self.state_ptr));
            }
        }
    }
}

/// Safe function-pointer slot stored on an `Isolate` for promise rejection tracking.
#[derive(Clone, Copy)]
pub struct PromiseRejectHook(pub fn(&mut v8::PinScope<'_, '_>, v8::PromiseRejectMessage<'_>));

/// Installs a safe promise rejection callback on `isolate` via `Isolate::set_slot`.
pub fn register_promise_reject_hook(
    isolate: &mut v8::Isolate,
    hook: fn(&mut v8::PinScope<'_, '_>, v8::PromiseRejectMessage<'_>),
) {
    isolate.set_slot(PromiseRejectHook(hook));
    isolate.set_promise_reject_callback(promise_reject_trampoline);
}

#[allow(unsafe_code)]
// SAFETY: V8 invokes `promise_reject_trampoline` on the isolate's active thread with a valid
// `PromiseRejectMessage`; `v8::callback_scope!` creates a matching `CallbackScope` whose
// `Isolate` slot holds the `PromiseRejectHook` registered above.
unsafe extern "C" fn promise_reject_trampoline(msg: v8::PromiseRejectMessage<'_>) {
    v8::callback_scope!(unsafe scope, &msg);
    let hook = scope.as_ref().get_slot::<PromiseRejectHook>().map(|h| h.0);
    if let Some(cb) = hook {
        cb(scope, msg);
    }
}

/// Directory base stored on an `Isolate` for resolving relative `./` ES module specifiers.
pub struct ModuleResolverDirSlot(pub std::path::PathBuf);

/// Resolves relative `./` Test262 module imports against `ModuleResolverDirSlot`.
pub fn module_resolve_relative_trampoline<'s>(
    context: v8::Local<'s, v8::Context>,
    specifier: v8::Local<'s, v8::String>,
    _import_attributes: v8::Local<'s, v8::FixedArray>,
    _referrer: v8::Local<'s, v8::Module>,
) -> Option<v8::Local<'s, v8::Module>> {
    #[allow(unsafe_code)]
    // SAFETY: `context` is valid for `'s`, and `CallbackScope::new(context)` has
    // `NEEDS_SCOPE == false`, so `compiled` belongs to the caller's enclosing `'s` HandleScope.
    unsafe {
        v8::callback_scope!(unsafe scope, context);
        let spec_str = specifier.to_rust_string_lossy(scope);
        let base_dir = scope
            .as_ref()
            .get_slot::<ModuleResolverDirSlot>()
            .map(|s| s.0.clone())?;
        let target_path = base_dir.join(spec_str.trim_start_matches("./"));
        let src_text = std::fs::read_to_string(&target_path).ok()?;
        let code = v8::String::new(scope, &src_text)?;
        let name = v8::String::new(scope, &spec_str)?;
        let origin = v8::ScriptOrigin::new(
            scope,
            name.into(),
            0,
            0,
            false,
            -1,
            None,
            false,
            false,
            true,
            None,
        );
        let mut source = v8::script_compiler::Source::new(code, Some(&origin));
        let compiled = v8::script_compiler::compile_module(scope, &mut source)?;
        Some(v8::Local::extend_lifetime_unchecked::<
            v8::Local<'s, v8::Module>,
        >(compiled))
    }
}

/// URL-backed ES module graph state stored on an `Isolate` for `<script type="module">` execution.
#[derive(Default)]
pub struct ModuleGraphSlot {
    pub base_url: String,
    pub sources: std::collections::BTreeMap<String, String>,
    pub url_by_identity_hash: std::collections::BTreeMap<i32, String>,
    pub compiled: std::collections::BTreeMap<String, v8::Global<v8::Module>>,
}

/// Resolves an ES module `specifier` against `referrer_url` using WHATWG URL joining.
pub fn resolve_module_specifier(referrer_url: &str, specifier: &str) -> String {
    if let Ok(base) = url::Url::parse(referrer_url)
        && let Ok(joined) = base.join(specifier)
    {
        return joined.to_string();
    }
    specifier.to_string()
}

/// Installs the `import.meta` initializer callback on `isolate` so `import.meta.url`
/// reflects the resolved module URL from [`ModuleGraphSlot`].
pub fn register_import_meta_hook(isolate: &mut v8::Isolate) {
    isolate.set_host_initialize_import_meta_object_callback(import_meta_init_trampoline);
}

#[allow(unsafe_code)]
// SAFETY: V8 invokes `import_meta_init_trampoline` on the active isolate thread with valid
// `context`, `module`, and `meta` handles.
extern "C" fn import_meta_init_trampoline(
    context: v8::Local<'_, v8::Context>,
    module: v8::Local<'_, v8::Module>,
    meta: v8::Local<'_, v8::Object>,
) {
    v8::callback_scope!(unsafe scope, context);
    let hash = module.get_identity_hash().get();
    let resolved_url = scope
        .as_ref()
        .get_slot::<ModuleGraphSlot>()
        .and_then(|slot| {
            slot.url_by_identity_hash
                .get(&hash)
                .cloned()
                .or_else(|| (!slot.base_url.is_empty()).then(|| slot.base_url.clone()))
        })
        .unwrap_or_else(|| "about:blank".to_string());
    if let (Some(k), Some(v)) = (
        v8::String::new(scope, "url"),
        v8::String::new(scope, &resolved_url),
    ) {
        let _ = meta.create_data_property(scope, k.into(), v.into());
    }
}

/// Resolves static ES module imports against [`ModuleGraphSlot`] (with diamond/cycle deduplication).
pub fn module_resolve_graph_trampoline<'s>(
    context: v8::Local<'s, v8::Context>,
    specifier: v8::Local<'s, v8::String>,
    _import_attributes: v8::Local<'s, v8::FixedArray>,
    referrer: v8::Local<'s, v8::Module>,
) -> Option<v8::Local<'s, v8::Module>> {
    #[allow(unsafe_code)]
    // SAFETY: `context` is valid for `'s`, and `CallbackScope::new(context)` has
    // `NEEDS_SCOPE == false`, so the returned `Module` belongs to the caller's `'s` HandleScope.
    unsafe {
        v8::callback_scope!(unsafe scope, context);
        let spec_str = specifier.to_rust_string_lossy(scope);
        let ref_hash = referrer.get_identity_hash().get();
        let (resolved_url, existing, src_opt) = {
            let slot = scope.as_ref().get_slot::<ModuleGraphSlot>()?;
            let referrer_url = slot
                .url_by_identity_hash
                .get(&ref_hash)
                .map(String::as_str)
                .unwrap_or(slot.base_url.as_str());
            let resolved = resolve_module_specifier(referrer_url, &spec_str);
            if let Some(cached) = slot.compiled.get(&resolved).or_else(|| slot.compiled.get(&spec_str)) {
                (resolved, Some(cached.clone()), None)
            } else {
                let src = slot
                    .sources
                    .get(&resolved)
                    .or_else(|| slot.sources.get(&spec_str))
                    .cloned();
                (resolved, None, src)
            }
        };

        if let Some(cached_global) = existing {
            let local = v8::Local::new(scope, &cached_global);
            return Some(v8::Local::extend_lifetime_unchecked::<
                v8::Local<'s, v8::Module>,
            >(local));
        }

        let src_text = src_opt?;
        let code = v8::String::new(scope, &src_text)?;
        let name = v8::String::new(scope, &resolved_url)?;
        let origin = v8::ScriptOrigin::new(
            scope,
            name.into(),
            0,
            0,
            false,
            -1,
            None,
            false,
            false,
            true,
            None,
        );
        let mut source = v8::script_compiler::Source::new(code, Some(&origin));
        let compiled = v8::script_compiler::compile_module(scope, &mut source)?;
        let compiled_hash = compiled.get_identity_hash().get();
        let compiled_global = v8::Global::new(scope, compiled);
        if let Some(slot) = scope.as_mut().get_slot_mut::<ModuleGraphSlot>() {
            slot.url_by_identity_hash
                .insert(compiled_hash, resolved_url.clone());
            slot.compiled.insert(resolved_url, compiled_global);
        }
        Some(v8::Local::extend_lifetime_unchecked::<
            v8::Local<'s, v8::Module>,
        >(compiled))
    }
}

#[allow(unsafe_code)]
// SAFETY: `data` is the `Arc::into_raw` pointer registered by `NearHeapLimitRegistration::register`,
// which outlives the callback registration. `NearHeapLimitState` only uses atomics and a `Mutex`,
// and `IsolateHandle::terminate_execution` is thread-safe and reentrant-safe from the GC callback.
unsafe extern "C" fn near_heap_limit_trampoline(
    data: *mut c_void,
    current_heap_limit: usize,
    initial_heap_limit: usize,
) -> usize {
    if data.is_null() {
        return current_heap_limit;
    }
    let state = unsafe { &*(data as *const NearHeapLimitState) };
    state.hit_count.fetch_add(1, Ordering::SeqCst);
    state
        .last_current_limit
        .store(current_heap_limit, Ordering::SeqCst);
    state
        .last_initial_limit
        .store(initial_heap_limit, Ordering::SeqCst);
    state.exceeded.store(true, Ordering::SeqCst);

    if let Ok(guard) = state.isolate_handle.lock()
        && let Some(ref handle) = *guard
    {
        handle.terminate_execution();
    }

    // Grant bounded temporary headroom so V8 unwinds via execution termination instead of aborting
    // the host process with FatalProcessOutOfMemory.
    current_heap_limit.saturating_add(state.grace_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multithreaded_v8_init_and_expose_gc_work() {
        ensure_v8_initialized();
        let handles: Vec<_> = (0..4)
            .map(|idx| {
                std::thread::spawn(move || {
                    ensure_v8_initialized();
                    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
                    v8::scope!(handle_scope, &mut isolate);
                    let context = v8::Context::new(handle_scope, Default::default());
                    let scope = &mut v8::ContextScope::new(handle_scope, context);
                    let src =
                        v8::String::new(scope, &format!("typeof gc === 'function' ? {idx} : -1"))
                            .unwrap();
                    let script = v8::Script::compile(scope, src, None).unwrap();
                    let val = script.run(scope).unwrap();
                    assert_eq!(val.int32_value(scope), Some(idx));
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker thread must join cleanly");
        }
    }

    #[test]
    fn near_heap_limit_hook_fires_and_terminates_without_oom_abort() {
        ensure_v8_initialized();
        let max_bytes = 4 * 1024 * 1024;
        let params = v8::CreateParams::default().heap_limits(0, max_bytes);
        let mut isolate = v8::Isolate::new(params);

        let state = NearHeapLimitState::new(max_bytes);
        let mut reg = NearHeapLimitRegistration::register(&mut isolate, Arc::clone(&state));

        {
            v8::scope!(handle_scope, &mut isolate);
            let context = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, context);
            v8::tc_scope!(try_catch, scope);

            let code = v8::String::new(
                try_catch,
                "const a = []; while (true) { a.push(new Array(1024).fill('x')); }",
            )
            .unwrap();
            let script = v8::Script::compile(try_catch, code, None).unwrap();
            let res = script.run(try_catch);
            assert!(res.is_none());
            assert!(state.hits() >= 1);
            assert!(state.is_exceeded());
            assert!(try_catch.has_terminated());
        }

        isolate.cancel_terminate_execution();
        reg.unregister(&mut isolate, max_bytes);
    }
}
