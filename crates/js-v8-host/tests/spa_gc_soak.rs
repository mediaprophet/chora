#![deny(unsafe_code)]

use std::cell::RefCell;
use std::rc::Rc;

use browser_abi::dom::{EventTargetId, NodeId};
use browser_abi::gc::GcStackState;
use browser_abi::ipc::Nonce;
use browser_abi::script::{GcControl, ScriptEvalRequest, ScriptHost, ScriptRealmConfig};
use dom_core::gc_heap::{ListenerSlot, StrongMember, WeakMember};
use dom_core::{DomNode, ElementData, NodeKind};
use dom_v8_bindings::HostDispatchSink;
use dom_v8_bindings::core_webidl::{
    CoreDomSeedState, WrapperLifecycleCounters as CoreCounters, install_core_dom_seed_template,
    wrap_new_core_dom_seed_with_template,
};
use dom_v8_bindings::graphics_host_webidl::{
    GraphicsHostSeedState, WrapperLifecycleCounters as GfxCounters,
    install_graphics_host_seed_template, wrap_new_graphics_host_seed_with_template,
};
use host_capabilities::messaging::{ActiveRouteSnapshot, HostMessagingService};
use ipc_broker::HostMessagingBroker;
use js_v8_host::ipc_router::HostCapabilityRouter;
use js_v8_host::realm::JsV8Host;

const SOAK_CYCLES: usize = 1_000;

fn next_epoch_nonce(cycle: usize) -> Nonce {
    ((cycle as u128) + 1).to_le_bytes()
}

fn next_request_nonce(cycle: usize) -> Nonce {
    let mut bytes = [0u8; 16];
    let val = (cycle as u64).wrapping_add(1).to_le_bytes();
    bytes[..8].copy_from_slice(&val);
    bytes[8] = 0xA5;
    bytes
}

#[test]
fn spa_navigation_1000_cycle_gc_soak_has_zero_leaks_and_flat_memory() {
    let mut broker = HostMessagingBroker::new();
    broker.sync_routes(&[ActiveRouteSnapshot {
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        url: "https://spa.example/cycle/0".to_string(),
    }]);
    let initial_epoch = broker.active_epoch("wv-1").unwrap();

    let router = Rc::new(RefCell::new(
        HostCapabilityRouter::new().with_messaging_service(Box::new(broker)),
    ));
    let router_sink: Rc<RefCell<dyn HostDispatchSink>> = router.clone();

    let mut host = JsV8Host::new();
    let realm = host
        .create_realm_with_sink(
            ScriptRealmConfig {
                origin: "https://spa.example".to_string(),
                private_browsing: false,
                navigation_epoch: initial_epoch,
                max_heap_bytes: 64 * 1024 * 1024,
                max_ticks: 1_000_000,
            },
            router_sink,
        )
        .expect("realm creation");

    let baseline_objects = host
        .realm_runtime(realm)
        .unwrap()
        .0
        .borrow()
        .dom
        .heap()
        .stats()
        .object_count;
    assert!(
        (1..=8).contains(&baseline_objects),
        "unexpected baseline Oilpan objects: {baseline_objects}"
    );

    let core_counters = CoreCounters::default();
    let gfx_counters = GfxCounters::default();
    let mut spawned_core = 0usize;
    let mut spawned_gfx = 0usize;

    let mut v8_used_at_100 = 0usize;
    let mut v8_used_at_1000 = 0usize;

    for cycle in 1..=SOAK_CYCLES {
        let rt_handle = host.realm_runtime(realm).unwrap();

        // 1. Mount cyclic DOM tree + ListenerSlot island in OilpanDomHeap.
        {
            let mut rt = rt_handle.0.borrow_mut();
            let base_id = (cycle as u64) * 10;
            let parent_id = NodeId(base_id + 1);
            let child_id = NodeId(base_id + 2);
            let slot_id = base_id + 3;

            let mut parent = DomNode::new(
                parent_id,
                NodeKind::Element(ElementData::new(
                    "div",
                    "http://www.w3.org/1999/xhtml",
                    None,
                )),
            );
            parent.children_ids.push(child_id);

            let mut child = DomNode::new(
                child_id,
                NodeKind::Element(ElementData::new(
                    "button",
                    "http://www.w3.org/1999/xhtml",
                    None,
                )),
            );
            child.parent = WeakMember::new(parent_id);
            child.listener_slots.push(slot_id);

            let mut listener =
                ListenerSlot::new(slot_id, EventTargetId(child_id.0), "click", false);
            listener.captured_nodes.push(StrongMember(parent_id));

            let heap = rt.dom.heap_mut();
            heap.insert_node(parent);
            heap.insert_node(child);
            heap.insert_listener(listener);
        }

        // 2. Spawn cppgc core + graphics wrappers attached to JS closures/cycles.
        host.with_realm_scope(realm, |scope, ctx| {
            let core_tmpl = install_core_dom_seed_template(scope);
            let core_obj = wrap_new_core_dom_seed_with_template(
                scope,
                core_tmpl,
                CoreDomSeedState::default(),
                Some(core_counters.clone()),
            );
            spawned_core += 1;

            let gfx_tmpl = install_graphics_host_seed_template(scope);
            let gfx_obj = wrap_new_graphics_host_seed_with_template(
                scope,
                gfx_tmpl,
                GraphicsHostSeedState::default(),
                Some(gfx_counters.clone()),
            );
            spawned_gfx += 1;

            let global = ctx.global(scope);
            if let Some(k1) = v8::String::new(scope, "__spaCore") {
                global.set(scope, k1.into(), core_obj.into());
            }
            if let Some(k2) = v8::String::new(scope, "__spaGfx") {
                global.set(scope, k2.into(), gfx_obj.into());
            }
        })
        .unwrap();

        // 3. Create JS closure + circular reference and queue a pending HostMessaging request.
        host.eval_source(ScriptEvalRequest {
            realm,
            source_name: "spa_cycle.js".to_string(),
            source_utf8: r#"
                (function() {
                    const cycleNode = { core: globalThis.__spaCore, gfx: globalThis.__spaGfx };
                    cycleNode.onEvent = function() { return cycleNode.core; };
                    globalThis.__spaActive = cycleNode;
                })();
            "#
            .to_string(),
        })
        .unwrap();

        {
            let rt = rt_handle.0.borrow();
            let req_id = next_request_nonce(cycle);
            let caller = rt.caller.clone();
            let elig = rt.eligibility.clone();
            let admission = rt
                .capability_sink
                .borrow_mut()
                .host_messaging_submit(req_id, &caller, &elig, "spa.nav", "{}")
                .expect("HostMessaging request must admit before rotation");
            assert!(matches!(
                admission,
                dom_v8_bindings::HostMessagingAdmission::Pending { .. }
            ));
            assert_eq!(router.borrow().pending_host_request_count(), 1);
        }

        // 4. Simulate SPA navigation (`history.pushState` URL rotation + epoch change) & clear JS root.
        host.eval_source(ScriptEvalRequest {
            realm,
            source_name: "spa_teardown.js".to_string(),
            source_utf8:
                "globalThis.__spaActive = undefined; globalThis.__spaCore = undefined; globalThis.__spaGfx = undefined;"
                    .to_string(),
        })
        .unwrap();

        let next_url =
            url::Url::parse(&format!("https://spa.example/cycle/{cycle}")).expect("valid SPA URL");
        let cancelled = host
            .notify_navigation_epoch_with_url(realm, next_epoch_nonce(cycle), Some(next_url))
            .unwrap();
        assert_eq!(cancelled.len(), 1);
        assert_eq!(router.borrow().pending_host_request_count(), 0);

        // 5. Trigger V8 Full GC + OilpanDomHeap cycle collection.
        let dom_stats = host.gc_collect(realm).unwrap();
        let _ = GcControl::heap_stats(&host, realm).unwrap();
        let _ = GcStackState::NoHeapPointers;

        assert_eq!(
            rt_handle.0.borrow().dom.heap().stats().object_count,
            baseline_objects,
            "OilpanDomHeap leaked objects at cycle {cycle}"
        );
        assert!(dom_stats.allocated_bytes > 0);

        if cycle == 100 {
            v8_used_at_100 = host.v8_heap_statistics(realm).unwrap().used_heap_size();
        } else if cycle == SOAK_CYCLES {
            v8_used_at_1000 = host.v8_heap_statistics(realm).unwrap().used_heap_size();
        }
    }

    // Extra full GC sweep to guarantee finalizers/sweeping of last cycle wrappers.
    let _ = host.gc_collect(realm).unwrap();

    assert_eq!(
        core_counters
            .drop_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        spawned_core,
        "leaked CoreDomSeedWrapper instances"
    );
    assert_eq!(
        gfx_counters
            .drop_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        spawned_gfx,
        "leaked GraphicsHostSeedWrapper instances"
    );
    assert_eq!(router.borrow().pending_host_request_count(), 0);

    // Verify flat memory slope across cycles 100..1000 (within <= 4 MiB steady-state noise band).
    let growth = v8_used_at_1000.saturating_sub(v8_used_at_100);
    assert!(
        growth <= 4 * 1024 * 1024,
        "V8 heap grew excessively between cycle 100 ({v8_used_at_100}) and 1000 ({v8_used_at_1000}): delta={growth}"
    );

    host.teardown_realm(realm).unwrap();
}
