#![deny(unsafe_code)]

use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, Once};

use browser_abi::gc::{GcObject, GcSlotKind, GcTraced, GcVisitor, GcWrapperTag};

#[rustfmt::skip]
#[path = "generated/host_messaging_and_dom.rs"]
mod generated_bindings;

use generated_bindings::{
    AbortSignalState, EVENT_TARGET_GC_TAG, EventState, EventTargetState, HOST_MESSAGING_GC_TAG,
    HostMessagingState, NAVIGATOR_GC_TAG, NavigatorState, WrapperLifecycleCounters,
    install_abort_signal_template, install_event_target_template, install_event_template,
    install_host_messaging_template, install_navigator_template, link_event_target,
    link_navigator_host, with_event_state_mut, wrap_new_abort_signal_with_template,
    wrap_new_event_target_with_template, wrap_new_event_with_template,
    wrap_new_host_messaging_with_template, wrap_new_navigator_with_template,
};

static V8_LOCK: Mutex<()> = Mutex::new(());

fn acquire_v8() -> MutexGuard<'static, ()> {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
    V8_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline(never)]
fn spawn_ephemeral_host_messaging(
    scope: &mut v8::ContextScope<v8::HandleScope>,
    hm_tmpl: v8::Local<v8::FunctionTemplate>,
    counters: WrapperLifecycleCounters,
) {
    v8::scope!(inner_scope, scope);
    let _ephemeral = wrap_new_host_messaging_with_template(
        inner_scope,
        hm_tmpl,
        HostMessagingState::default(),
        Some(counters),
    );
}

#[inline(never)]
fn attach_navigator_and_host(
    scope: &mut v8::ContextScope<v8::HandleScope>,
    hm_tmpl: v8::Local<v8::FunctionTemplate>,
    nav_tmpl: v8::Local<v8::FunctionTemplate>,
    hm_counters: WrapperLifecycleCounters,
    nav_counters: WrapperLifecycleCounters,
) {
    v8::scope!(inner_scope, scope);
    let hm_obj = wrap_new_host_messaging_with_template(
        inner_scope,
        hm_tmpl,
        HostMessagingState::default(),
        Some(hm_counters),
    );
    let nav_obj = wrap_new_navigator_with_template(
        inner_scope,
        nav_tmpl,
        NavigatorState::default(),
        Some(nav_counters),
    );
    assert!(link_navigator_host(inner_scope, nav_obj, hm_obj));

    let global = inner_scope.get_current_context().global(inner_scope);
    let key = v8::String::new(inner_scope, "navigator").unwrap();
    global.set(inner_scope, key.into(), nav_obj.into()).unwrap();
}

#[inline(never)]
fn attach_active_event_and_target(
    scope: &mut v8::ContextScope<v8::HandleScope>,
    et_tmpl: v8::Local<v8::FunctionTemplate>,
    ev_tmpl: v8::Local<v8::FunctionTemplate>,
    et_counters: WrapperLifecycleCounters,
    ev_counters: WrapperLifecycleCounters,
) {
    v8::scope!(inner_scope, scope);
    let et_obj = wrap_new_event_target_with_template(
        inner_scope,
        et_tmpl,
        EventTargetState::default(),
        Some(et_counters),
    );
    let ev_obj = wrap_new_event_with_template(
        inner_scope,
        ev_tmpl,
        EventState::default(),
        Some(ev_counters),
    );
    with_event_state_mut(inner_scope, ev_obj, |state| {
        state.r#type = "click".to_string();
        state.bubbles = true;
    })
    .expect("EventState unwrap succeeds");
    assert!(link_event_target(inner_scope, ev_obj, et_obj));

    let global = inner_scope.get_current_context().global(inner_scope);
    let ev_key = v8::String::new(inner_scope, "activeEvent").unwrap();
    global
        .set(inner_scope, ev_key.into(), ev_obj.into())
        .unwrap();
}

#[inline(never)]
fn attach_abort_signal(
    scope: &mut v8::ContextScope<v8::HandleScope>,
    signal_tmpl: v8::Local<v8::FunctionTemplate>,
    signal_counters: WrapperLifecycleCounters,
) {
    v8::scope!(inner_scope, scope);
    let signal_obj = wrap_new_abort_signal_with_template(
        inner_scope,
        signal_tmpl,
        AbortSignalState {
            aborted: true,
            ..Default::default()
        },
        Some(signal_counters),
    );
    let global = inner_scope.get_current_context().global(inner_scope);
    let key = v8::String::new(inner_scope, "signal").unwrap();
    global
        .set(inner_scope, key.into(), signal_obj.into())
        .unwrap();
}

fn eval_script(scope: &mut v8::ContextScope<v8::HandleScope>, source: &str) {
    v8::scope!(let handle_scope, scope);
    v8::tc_scope!(let try_catch, handle_scope);
    let code = v8::String::new(try_catch, source).expect("valid script string");
    let script = v8::Script::compile(try_catch, code, None).expect("script must compile");
    if script.run(try_catch).is_none() {
        let msg = try_catch
            .stack_trace()
            .or_else(|| try_catch.exception())
            .map_or_else(
                || "unknown JS exception".to_string(),
                |v| v.to_rust_string_lossy(try_catch),
            );
        panic!("JS execution failed: {msg}");
    }
}

#[derive(Default)]
struct RecordingGcVisitor {
    slots: Vec<(GcWrapperTag, u64, GcSlotKind)>,
}

impl GcVisitor for RecordingGcVisitor {
    fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind) {
        self.slots.push((tag, slot_id, kind));
    }
}

#[test]
fn safe_state_structs_delegate_to_browser_abi_gc_traced() {
    let hm = HostMessagingState {
        gc_slot_id: 11,
        ..Default::default()
    };
    let mut visitor = RecordingGcVisitor::default();
    hm.trace(&mut visitor);
    assert_eq!(hm.gc_type_name(), c"HostMessagingState");
    assert_eq!(
        visitor.slots,
        vec![(
            GcWrapperTag(HOST_MESSAGING_GC_TAG),
            11,
            GcSlotKind::TracedReference
        )]
    );

    let nav = NavigatorState {
        gc_slot_id: 22,
        ..Default::default()
    };
    let mut nav_visitor = RecordingGcVisitor::default();
    nav.trace(&mut nav_visitor);
    assert_eq!(nav.gc_type_name(), c"NavigatorState");
    assert_eq!(
        nav_visitor.slots,
        vec![
            (
                GcWrapperTag(NAVIGATOR_GC_TAG),
                22,
                GcSlotKind::TracedReference
            ),
            (GcWrapperTag(NAVIGATOR_GC_TAG), 22, GcSlotKind::StrongMember),
        ]
    );

    let et = EventTargetState {
        gc_slot_id: 33,
        ..Default::default()
    };
    assert_eq!(et.gc_type_name(), c"EventTargetState");
    assert_eq!(et.gc_tag, GcWrapperTag(EVENT_TARGET_GC_TAG));
}

#[test]
fn host_messaging_and_navigator_cppgc_trace_and_drop_lifecycle() {
    let _guard = acquire_v8();

    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let unreachable_hm_counters = WrapperLifecycleCounters::default();
    let linked_hm_counters = WrapperLifecycleCounters::default();
    let nav_counters = WrapperLifecycleCounters::default();

    {
        v8::scope!(handle_scope, isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);

        // Install HostMessaging & Navigator constructors/prototypes on globalThis.
        let hm_tmpl = install_host_messaging_template(scope);
        let hm_ctor = hm_tmpl.get_function(scope).unwrap();
        let hm_name = v8::String::new(scope, "HostMessaging").unwrap();
        global.set(scope, hm_name.into(), hm_ctor.into()).unwrap();

        let nav_tmpl = install_navigator_template(scope);
        let nav_ctor = nav_tmpl.get_function(scope).unwrap();
        let nav_name = v8::String::new(scope, "Navigator").unwrap();
        global.set(scope, nav_name.into(), nav_ctor.into()).unwrap();

        // Scope-local unreachable wrapper in its own stack frame: should be swept on first full GC.
        spawn_ephemeral_host_messaging(scope, hm_tmpl, unreachable_hm_counters.clone());

        // Reachable Navigator -> Member<HostMessagingWrapper> graph rooted only via globalThis.navigator.
        attach_navigator_and_host(
            scope,
            hm_tmpl,
            nav_tmpl,
            linked_hm_counters.clone(),
            nav_counters.clone(),
        );

        eval_script(
            scope,
            r#"
            if (globalThis.navigator.host !== globalThis.navigator.host) {
                throw new Error('Navigator.host [SameObject] mismatch');
            }
            const p = globalThis.navigator.host.request('ping', '{}');
            if (!(p instanceof Promise)) {
                throw new Error('HostMessaging.request did not return a Promise');
            }
            "#,
        );

        assert_eq!(unreachable_hm_counters.drop_calls.load(Ordering::SeqCst), 0);
        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);

        // Unreachable wrapper was collected; Navigator + Member<HostMessagingWrapper> survived and were traced.
        assert_eq!(unreachable_hm_counters.drop_calls.load(Ordering::SeqCst), 1);
        assert!(nav_counters.trace_calls.load(Ordering::SeqCst) > 0);
        assert!(linked_hm_counters.trace_calls.load(Ordering::SeqCst) > 0);
        assert_eq!(nav_counters.drop_calls.load(Ordering::SeqCst), 0);
        assert_eq!(linked_hm_counters.drop_calls.load(Ordering::SeqCst), 0);

        // Drop the JS root and sweep again; both Navigator and its Member<HostMessagingWrapper> must drop.
        eval_script(scope, "globalThis.navigator = undefined;");
        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);

        assert_eq!(nav_counters.drop_calls.load(Ordering::SeqCst), 1);
        assert_eq!(linked_hm_counters.drop_calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn event_target_and_event_dom_wrappers_compile_and_sweep() {
    let _guard = acquire_v8();

    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let et_counters = WrapperLifecycleCounters::default();
    let event_counters = WrapperLifecycleCounters::default();

    {
        v8::scope!(handle_scope, isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);

        let et_tmpl = install_event_target_template(scope);
        let et_ctor = et_tmpl.get_function(scope).unwrap();
        let et_name = v8::String::new(scope, "EventTarget").unwrap();
        global.set(scope, et_name.into(), et_ctor.into()).unwrap();

        let ev_tmpl = install_event_template(scope);
        let ev_ctor = ev_tmpl.get_function(scope).unwrap();
        let ev_name = v8::String::new(scope, "Event").unwrap();
        global.set(scope, ev_name.into(), ev_ctor.into()).unwrap();

        attach_active_event_and_target(
            scope,
            et_tmpl,
            ev_tmpl,
            et_counters.clone(),
            event_counters.clone(),
        );

        eval_script(
            scope,
            r#"
            if (Event.NONE !== 0 || Event.BUBBLING_PHASE !== 3) {
                throw new Error('Event phase constants mismatch');
            }
            if (globalThis.activeEvent.type !== 'click' || globalThis.activeEvent.bubbles !== true) {
                throw new Error('Event attribute getters mismatch');
            }
            if (!(globalThis.activeEvent.target instanceof EventTarget)) {
                throw new Error('Event.target should be an EventTarget instance');
            }
            const jsTarget = new EventTarget();
            if (jsTarget.dispatchEvent(globalThis.activeEvent) !== false) {
                throw new Error('dispatchEvent stub should return boolean');
            }
            "#,
        );

        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        assert!(event_counters.trace_calls.load(Ordering::SeqCst) > 0);
        assert!(et_counters.trace_calls.load(Ordering::SeqCst) > 0);
        assert_eq!(event_counters.drop_calls.load(Ordering::SeqCst), 0);
        assert_eq!(et_counters.drop_calls.load(Ordering::SeqCst), 0);

        eval_script(scope, "globalThis.activeEvent = undefined;");
        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        assert_eq!(event_counters.drop_calls.load(Ordering::SeqCst), 1);
        assert_eq!(et_counters.drop_calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn writable_v8_traced_ref_attribute_sets_gets_and_traces() {
    let _guard = acquire_v8();

    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let signal_counters = WrapperLifecycleCounters::default();

    {
        v8::scope!(handle_scope, isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);

        let signal_tmpl = install_abort_signal_template(scope);
        let signal_ctor = signal_tmpl.get_function(scope).unwrap();
        let signal_name = v8::String::new(scope, "AbortSignal").unwrap();
        global
            .set(scope, signal_name.into(), signal_ctor.into())
            .unwrap();

        attach_abort_signal(scope, signal_tmpl, signal_counters.clone());

        eval_script(
            scope,
            r#"
            if (globalThis.signal.aborted !== true) {
                throw new Error('AbortSignal.aborted getter mismatch');
            }
            if (globalThis.signal.onabort !== null) {
                throw new Error('AbortSignal.onabort should initially be null');
            }
            globalThis.signal.onabort = { fired: true, tag: 42 };
            if (!globalThis.signal.onabort || globalThis.signal.onabort.fired !== true || globalThis.signal.onabort.tag !== 42) {
                throw new Error('AbortSignal.onabort setter/getter roundtrip failed');
            }
            "#,
        );

        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        assert!(signal_counters.trace_calls.load(Ordering::SeqCst) > 0);
        assert_eq!(signal_counters.drop_calls.load(Ordering::SeqCst), 0);

        eval_script(
            scope,
            r#"
            if (!globalThis.signal.onabort || globalThis.signal.onabort.tag !== 42) {
                throw new Error('AbortSignal.onabort was not kept alive across GC');
            }
            globalThis.signal = undefined;
            "#,
        );

        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        assert_eq!(signal_counters.drop_calls.load(Ordering::SeqCst), 1);
    }
}
