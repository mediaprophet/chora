//! Frozen `browser_abi::script::{ScriptHost, GcControl}` implementation over `V8IsolateOwner`
//! and `dom-v8-bindings`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Duration;

use browser_abi::gc::{GcHeapStats, GcStackState};
use browser_abi::ipc::{CallerContext, Nonce, ReplyError, RouteStamp};
use browser_abi::script::{
    GcControl, ScriptEngineKind, ScriptEvalOutcome, ScriptEvalRequest, ScriptHost, ScriptHostError,
    ScriptRealmConfig, ScriptRealmId,
};
use dom_v8_bindings::{
    HostDispatchSink, RealmRuntime, RealmRuntimeHandle, TemplateRegistry,
    install_core_dom_bindings, install_graphics_host_bindings,
};

use crate::event_loop::{
    EventLoopDriver, clear_promise_rejection_handles, install_event_loop_globals,
    install_promise_rejection_tracker,
};
use crate::ipc_router::HostCapabilityRouter;
use crate::isolate::V8IsolateOwner;

struct RealmEntry {
    owner: V8IsolateOwner,
    context: Option<v8::Global<v8::Context>>,
    runtime: RealmRuntimeHandle,
    config: ScriptRealmConfig,
}

impl RealmEntry {
    fn teardown(&mut self) {
        let runtime = self.runtime.clone();
        let context = &mut self.context;
        self.owner.with_entered(|isolate| {
            runtime.0.borrow_mut().clear_v8_handles();
            clear_promise_rejection_handles(isolate);
            let _ = isolate.remove_slot::<TemplateRegistry>();
            let _ = isolate.remove_slot::<crate::v8_ffi::ModuleGraphSlot>();
            *context = None;
            let _ = isolate.remove_slot::<RealmRuntimeHandle>();
        });
    }
}

impl Drop for RealmEntry {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Multi-realm V8 host implementing frozen `ScriptHost` and `GcControl` contracts.
///
/// Always reports `ScriptEngineKind::V8JavaScript` (`allows_vibescript_host_namespaces() == false`)
/// and isolates each realm into its own per-origin `v8::Isolate` + `CppHeap`.
pub struct JsV8Host {
    engine_instance: Nonce,
    next_realm_id: u64,
    realms: BTreeMap<ScriptRealmId, RealmEntry>,
}

impl Default for JsV8Host {
    fn default() -> Self {
        Self::new()
    }
}

impl JsV8Host {
    pub fn new() -> Self {
        Self {
            engine_instance: [0x56; 16],
            next_realm_id: 1,
            realms: BTreeMap::new(),
        }
    }

    /// Creates a new V8 realm wired to a caller-supplied `HostDispatchSink`
    /// (such as a configured `HostCapabilityRouter`).
    pub fn create_realm_with_sink(
        &mut self,
        config: ScriptRealmConfig,
        sink: Rc<RefCell<dyn HostDispatchSink>>,
    ) -> Result<ScriptRealmId, ScriptHostError> {
        let mut owner =
            V8IsolateOwner::new(&config.origin, config.max_heap_bytes, config.max_ticks)?;

        let doc_url = parse_origin_url(&config.origin)?;
        let realm_num = self.next_realm_id;
        self.next_realm_id = self.next_realm_id.wrapping_add(1).max(1);
        let realm_id = ScriptRealmId(realm_num);

        let caller = CallerContext {
            engine_instance: self.engine_instance,
            webview: format!("wv-{realm_num}"),
            pipeline: format!("pipe-{realm_num}"),
            navigation_epoch: config.navigation_epoch,
            origin: doc_url.origin().ascii_serialization(),
            private_browsing: config.private_browsing,
        };
        let stamp = RouteStamp {
            session: self.engine_instance,
            view: realm_num,
            generation: 1,
            document: 1,
            viewport: 1,
        };

        let runtime = RealmRuntime::new(caller, doc_url, stamp, sink);
        let rt_handle = RealmRuntimeHandle::new(runtime);

        let global_ctx = owner.with_entered(|isolate| {
            install_promise_rejection_tracker(isolate);
            crate::v8_ffi::register_import_meta_hook(isolate);
            isolate.set_slot(rt_handle.clone());
            v8::scope!(handle_scope, isolate);
            let context = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, context);
            let global = context.global(scope);
            let mut reg = TemplateRegistry::new();
            install_core_dom_bindings(scope, global, &mut reg);
            install_graphics_host_bindings(scope, global, &mut reg);
            install_event_loop_globals(scope, global);
            scope.as_mut().set_slot(reg);
            v8::Global::new(scope, context)
        });

        self.realms.insert(
            realm_id,
            RealmEntry {
                owner,
                context: Some(global_ctx),
                runtime: rt_handle,
                config,
            },
        );

        Ok(realm_id)
    }

    pub fn realm_config(&self, realm: ScriptRealmId) -> Option<&ScriptRealmConfig> {
        self.realms.get(&realm).map(|r| &r.config)
    }

    pub fn realm_runtime(&self, realm: ScriptRealmId) -> Option<RealmRuntimeHandle> {
        self.realms.get(&realm).map(|r| r.runtime.clone())
    }

    pub fn v8_heap_statistics(
        &mut self,
        realm: ScriptRealmId,
    ) -> Result<v8::HeapStatistics, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(entry.owner.heap_statistics())
    }

    /// Runs `f` inside `realm`'s active `v8::ContextScope`.
    pub fn with_realm_scope<R>(
        &mut self,
        realm: ScriptRealmId,
        f: impl FnOnce(&mut v8::PinScope<'_, '_>, v8::Local<'_, v8::Context>) -> R,
    ) -> Result<R, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        let ctx_global = entry
            .context
            .as_ref()
            .ok_or(ScriptHostError::UnknownRealm(realm))?
            .clone();
        Ok(entry.owner.with_entered(|isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Local::new(handle_scope, &ctx_global);
            let scope = &mut v8::ContextScope::new(handle_scope, ctx);
            f(scope, ctx)
        }))
    }

    /// Drives the browser event loop for `realm` until idle or `max_turns`.
    pub fn run_event_loop_until_idle(
        &mut self,
        realm: ScriptRealmId,
        max_turns: usize,
        virtual_advance: Duration,
    ) -> Result<usize, ScriptHostError> {
        self.with_realm_scope(realm, |scope, _| {
            EventLoopDriver::run_until_idle(scope, max_turns, virtual_advance)
        })
    }

    /// Compiles, links, and evaluates an ES module (`<script type="module">`) with
    /// `preloaded_modules` keyed by resolved URL (or bare specifier) and full `import.meta.url`
    /// and top-level `await` support.
    pub fn eval_module(
        &mut self,
        realm: ScriptRealmId,
        module_url: &str,
        source_utf8: &str,
        preloaded_modules: BTreeMap<String, String>,
    ) -> Result<ScriptEvalOutcome, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        let ctx_global = entry
            .context
            .as_ref()
            .ok_or(ScriptHostError::UnknownRealm(realm))?
            .clone();

        let root_url = module_url.to_string();
        let src_owned = source_utf8.to_string();

        let (eval_res, ticks_used) = entry.owner.run_with_watchdog(None, |isolate| {
            isolate.set_slot(crate::v8_ffi::ModuleGraphSlot {
                base_url: root_url.clone(),
                sources: preloaded_modules,
                url_by_identity_hash: BTreeMap::new(),
                compiled: BTreeMap::new(),
            });

            v8::scope!(handle_scope, isolate);
            let ctx = v8::Local::new(handle_scope, &ctx_global);
            let ctx_scope = &mut v8::ContextScope::new(handle_scope, ctx);
            v8::tc_scope!(try_catch, ctx_scope);

            let Some(code) = v8::String::new(try_catch, &src_owned) else {
                return (None, Some("failed to allocate module source".to_string()));
            };
            let res_name = v8::String::new(try_catch, &root_url)
                .unwrap_or_else(|| v8::String::empty(try_catch));
            let origin = v8::ScriptOrigin::new(
                try_catch,
                res_name.into(),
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
            let Some(module) = v8::script_compiler::compile_module(try_catch, &mut source) else {
                return (None, Some(extract_try_catch_error(try_catch)));
            };

            let root_hash = module.get_identity_hash().get();
            let root_global = v8::Global::new(try_catch, module);
            if let Some(slot) = try_catch
                .as_mut()
                .get_slot_mut::<crate::v8_ffi::ModuleGraphSlot>()
            {
                slot.url_by_identity_hash.insert(root_hash, root_url.clone());
                slot.compiled.insert(root_url.clone(), root_global);
            }

            if !module
                .instantiate_module(try_catch, crate::v8_ffi::module_resolve_graph_trampoline)
                .unwrap_or(false)
            {
                return (None, Some(extract_try_catch_error(try_catch)));
            }

            let Some(val) = module.evaluate(try_catch) else {
                return (None, Some(extract_try_catch_error(try_catch)));
            };

            EventLoopDriver::perform_microtask_checkpoint(try_catch);
            let _ = EventLoopDriver::run_until_idle(try_catch, 32, Duration::from_millis(16));
            EventLoopDriver::perform_microtask_checkpoint(try_catch);

            if let Ok(promise) = v8::Local::<v8::Promise>::try_from(val) {
                for _ in 0..500 {
                    if promise.state() != v8::PromiseState::Pending {
                        break;
                    }
                    while crate::v8_ffi::pump_v8_platform(try_catch) {}
                    EventLoopDriver::perform_microtask_checkpoint(try_catch);
                    let _ = EventLoopDriver::run_until_idle(try_catch, 4, Duration::from_millis(4));
                    if promise.state() == v8::PromiseState::Pending {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                if promise.state() == v8::PromiseState::Rejected {
                    let err_val = promise.result(try_catch);
                    return (None, Some(err_val.to_rust_string_lossy(try_catch)));
                }
            }

            let value_json = if val.is_undefined() || val.is_promise() {
                None
            } else if let Some(json_str) = v8::json::stringify(try_catch, val) {
                Some(json_str.to_rust_string_lossy(try_catch))
            } else {
                Some(val.to_rust_string_lossy(try_catch))
            };
            (value_json, None)
        })?;

        Ok(ScriptEvalOutcome {
            value_json: eval_res.0,
            exception: eval_res.1,
            ticks_used,
        })
    }

    /// Rotates navigation epoch for `realm` with an optional updated document URL
    /// (e.g., `history.pushState` / navigation) and rejects any cancelled pending host promises.
    pub fn notify_navigation_epoch_with_url(
        &mut self,
        realm: ScriptRealmId,
        new_epoch: Nonce,
        new_url: Option<url::Url>,
    ) -> Result<Vec<(Nonce, ReplyError)>, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        entry.config.navigation_epoch = new_epoch;

        let cancelled = entry
            .runtime
            .0
            .borrow_mut()
            .rotate_navigation_epoch(new_epoch, new_url);

        let pending_resolvers = {
            let mut rt = entry.runtime.0.borrow_mut();
            let mut drained = Vec::with_capacity(rt.pending_host_promises.len());
            for (id, resolver) in std::mem::take(&mut rt.pending_host_promises) {
                drained.push((id, resolver));
            }
            drained
        };

        if !pending_resolvers.is_empty()
            && let Some(ref ctx_global) = entry.context
        {
            entry.owner.with_entered(|isolate| {
                v8::scope!(handle_scope, isolate);
                let ctx = v8::Local::new(handle_scope, ctx_global);
                let scope = &mut v8::ContextScope::new(handle_scope, ctx);
                for (_id, resolver_global) in pending_resolvers {
                    let resolver = v8::Local::new(scope, &resolver_global);
                    if let Some(msg) =
                        v8::String::new(scope, ReplyError::Cancelled.canonical_message())
                    {
                        let err = v8::Exception::error(scope, msg);
                        resolver.reject(scope, err);
                    }
                }
                EventLoopDriver::perform_microtask_checkpoint(scope);
            });
        }

        Ok(cancelled)
    }

    fn compute_combined_stats(entry: &mut RealmEntry) -> GcHeapStats {
        let dom_stats = entry.runtime.0.borrow().dom.heap().stats();
        let v8_stats = entry.owner.heap_statistics();
        GcHeapStats {
            used_bytes: dom_stats.used_bytes + v8_stats.used_heap_size(),
            allocated_bytes: dom_stats.allocated_bytes + v8_stats.total_heap_size(),
            object_count: dom_stats.object_count,
        }
    }
}

impl ScriptHost for JsV8Host {
    fn engine_kind(&self) -> ScriptEngineKind {
        ScriptEngineKind::V8JavaScript
    }

    fn create_realm(
        &mut self,
        config: ScriptRealmConfig,
    ) -> Result<ScriptRealmId, ScriptHostError> {
        let router = Rc::new(RefCell::new(HostCapabilityRouter::new()));
        self.create_realm_with_sink(config, router)
    }

    fn eval_source(
        &mut self,
        request: ScriptEvalRequest,
    ) -> Result<ScriptEvalOutcome, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&request.realm)
            .ok_or(ScriptHostError::UnknownRealm(request.realm))?;
        let ctx_global = entry
            .context
            .as_ref()
            .ok_or(ScriptHostError::UnknownRealm(request.realm))?
            .clone();

        let source_name = request.source_name.clone();
        let source_utf8 = request.source_utf8.clone();

        let (eval_res, ticks_used) = entry.owner.run_with_watchdog(None, |isolate| {
            v8::scope!(handle_scope, isolate);
            let ctx = v8::Local::new(handle_scope, &ctx_global);
            let ctx_scope = &mut v8::ContextScope::new(handle_scope, ctx);
            v8::tc_scope!(try_catch, ctx_scope);

            let Some(code) = v8::String::new(try_catch, &source_utf8) else {
                return (None, Some("failed to allocate source string".to_string()));
            };
            let res_name = v8::String::new(try_catch, &source_name)
                .unwrap_or_else(|| v8::String::empty(try_catch));
            let origin = v8::ScriptOrigin::new(
                try_catch,
                res_name.into(),
                0,
                0,
                false,
                -1,
                None,
                false,
                false,
                false,
                None,
            );

            let Some(script) = v8::Script::compile(try_catch, code, Some(&origin)) else {
                return (None, Some(extract_try_catch_error(try_catch)));
            };
            let Some(val) = script.run(try_catch) else {
                return (None, Some(extract_try_catch_error(try_catch)));
            };

            EventLoopDriver::perform_microtask_checkpoint(try_catch);

            let value_json = if val.is_undefined() {
                None
            } else if let Some(json_str) = v8::json::stringify(try_catch, val) {
                Some(json_str.to_rust_string_lossy(try_catch))
            } else {
                Some(val.to_rust_string_lossy(try_catch))
            };
            (value_json, None)
        })?;

        Ok(ScriptEvalOutcome {
            value_json: eval_res.0,
            exception: eval_res.1,
            ticks_used,
        })
    }

    fn notify_navigation_epoch(
        &mut self,
        realm: ScriptRealmId,
        new_epoch: Nonce,
    ) -> Result<(), ScriptHostError> {
        self.notify_navigation_epoch_with_url(realm, new_epoch, None)
            .map(|_| ())
    }

    fn teardown_realm(&mut self, realm: ScriptRealmId) -> Result<(), ScriptHostError> {
        let mut entry = self
            .realms
            .remove(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        entry.teardown();
        Ok(())
    }

    fn gc_collect(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        entry.owner.gc_collect_full();
        let dom_stats = {
            let mut rt = entry.runtime.0.borrow_mut();
            rt.prune_dead_wrappers();
            rt.dom.collect_garbage(GcStackState::NoHeapPointers)
        };
        let v8_stats = entry.owner.heap_statistics();
        Ok(GcHeapStats {
            used_bytes: dom_stats.used_bytes + v8_stats.used_heap_size(),
            allocated_bytes: dom_stats.allocated_bytes + v8_stats.total_heap_size(),
            object_count: dom_stats.object_count,
        })
    }
}

impl GcControl for JsV8Host {
    fn collect_garbage(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        self.gc_collect(realm)
    }

    fn heap_stats(&self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let entry = self
            .realms
            .get(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(entry.runtime.0.borrow().dom.heap().stats())
    }
}

impl JsV8Host {
    /// Collects garbage and returns combined V8 + `OilpanDomHeap` stats.
    pub fn combined_heap_stats(
        &mut self,
        realm: ScriptRealmId,
    ) -> Result<GcHeapStats, ScriptHostError> {
        let entry = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(Self::compute_combined_stats(entry))
    }
}

fn parse_origin_url(raw: &str) -> Result<url::Url, ScriptHostError> {
    url::Url::parse(raw).map_err(|_| ScriptHostError::CapabilityDenied)
}

fn extract_try_catch_error(
    scope: &mut v8::PinnedRef<'_, v8::TryCatch<'_, '_, v8::HandleScope<'_>>>,
) -> String {
    scope
        .stack_trace()
        .or_else(|| scope.exception())
        .map_or_else(
            || "unknown JS exception".to_string(),
            |v| v.to_rust_string_lossy(scope),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(origin: &str) -> ScriptRealmConfig {
        ScriptRealmConfig {
            origin: origin.to_string(),
            private_browsing: false,
            navigation_epoch: [1; 16],
            max_heap_bytes: 32 * 1024 * 1024,
            max_ticks: 500_000,
        }
    }

    #[test]
    fn script_host_and_gc_control_contracts_and_vibescript_isolation() {
        let mut host = JsV8Host::new();
        assert_eq!(host.engine_kind(), ScriptEngineKind::V8JavaScript);
        assert!(!host.allows_vibescript_host_namespaces());

        let r1 = host.create_realm(test_config("https://a.example")).unwrap();
        let r2 = host.create_realm(test_config("https://b.example")).unwrap();

        let ok = host
            .eval_source(ScriptEvalRequest {
                realm: r1,
                source_name: "math.js".to_string(),
                source_utf8: "40 + 2".to_string(),
            })
            .unwrap();
        assert_eq!(ok.value_json.as_deref(), Some("42"));
        assert!(ok.exception.is_none());

        // VibeScript host namespaces MUST NOT exist in V8JavaScript realms.
        let vibe_access = host
            .eval_source(ScriptEvalRequest {
                realm: r1,
                source_name: "vibe_probe.js".to_string(),
                source_utf8: "qualia.invoke('fs.read')".to_string(),
            })
            .unwrap();
        assert!(vibe_access.value_json.is_none());
        assert!(
            vibe_access
                .exception
                .as_deref()
                .is_some_and(|e| e.contains("ReferenceError")),
            "expected ReferenceError, got {:?}",
            vibe_access.exception
        );

        // Cross-realm state isolation: global set in r1 is undefined in r2.
        host.eval_source(ScriptEvalRequest {
            realm: r1,
            source_name: "set_secret.js".to_string(),
            source_utf8: "globalThis.realmSecret = 'only-in-a';".to_string(),
        })
        .unwrap();
        let cross = host
            .eval_source(ScriptEvalRequest {
                realm: r2,
                source_name: "read_secret.js".to_string(),
                source_utf8: "typeof globalThis.realmSecret".to_string(),
            })
            .unwrap();
        assert_eq!(cross.value_json.as_deref(), Some("\"undefined\""));

        // Epoch rotation + GC control + teardown.
        host.notify_navigation_epoch(r1, [2; 16]).unwrap();
        let gc_stats = GcControl::collect_garbage(&mut host, r1).unwrap();
        assert!(gc_stats.allocated_bytes > 0);
        assert!(GcControl::heap_stats(&host, r1).is_ok());

        host.teardown_realm(r1).unwrap();
        assert_eq!(host.gc_collect(r1), Err(ScriptHostError::UnknownRealm(r1)));
        host.teardown_realm(r2).unwrap();
    }

    #[test]
    fn es_module_graph_import_meta_and_wasm_streaming_work() {
        let mut host = JsV8Host::new();
        let realm = host
            .create_realm(test_config("https://webizen.au/index.html"))
            .unwrap();

        let mut modules = BTreeMap::new();
        modules.insert(
            "https://webizen.au/pkg/helper.js".to_string(),
            r#"
            export const metaUrl = import.meta.url;
            export async function runWasmAdd() {
                // Minimal valid WASM binary exporting add(i32, i32) -> i32
                const wasmBytes = new Uint8Array([
                    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
                    0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
                    0x03, 0x02, 0x01, 0x00,
                    0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
                    0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b
                ]);
                const resp = new Response(wasmBytes, {
                    status: 200,
                    headers: { 'Content-Type': 'application/wasm' }
                });
                const { instance } = await WebAssembly.instantiateStreaming(Promise.resolve(resp), {});
                return instance.exports.add(40, 2);
            }
            "#
            .to_string(),
        );

        let entry_src = r#"
            import { metaUrl, runWasmAdd } from '/pkg/helper.js';
            const sum = await runWasmAdd();
            globalThis.__modResult = { metaUrl, sum };
        "#;

        let outcome = host
            .eval_module(realm, "https://webizen.au/index.html", entry_src, modules)
            .unwrap();
        assert!(
            outcome.exception.is_none(),
            "unexpected ES module exception: {:?}",
            outcome.exception
        );

        let check = host
            .eval_source(ScriptEvalRequest {
                realm,
                source_name: "check.js".to_string(),
                source_utf8: "globalThis.__modResult".to_string(),
            })
            .unwrap();
        assert!(check.exception.is_none());
        let json = check.value_json.expect("expected __modResult JSON");
        assert!(
            json.contains("https://webizen.au/pkg/helper.js") && json.contains("\"sum\":42"),
            "unexpected __modResult: {json}"
        );

        host.teardown_realm(realm).unwrap();
    }
}
