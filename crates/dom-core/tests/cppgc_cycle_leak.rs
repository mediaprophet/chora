#![deny(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once};

use browser_abi::dom::{EventDispatch, EventTargetId, NodeId};
use browser_abi::gc::{GcObject, GcSlotKind, GcTraced, GcVisitor, GcWrapperTag};
use dom_core::DocumentTree;

const DOM_NODE_WRAPPER_TAG: u16 = 101;
const LISTENER_WRAPPER_TAG: u16 = 102;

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

#[derive(Clone, Debug, Default)]
struct LifecycleCounters {
    trace_calls: Arc<AtomicUsize>,
    drop_calls: Arc<AtomicUsize>,
}

struct CppgcListenerState {
    gc_tag: GcWrapperTag,
    slot_id: u64,
    js_callback: v8::TracedReference<v8::Value>,
    owner_dom: v8::cppgc::Member<CppgcDomNodeWrapper>,
}

impl Default for CppgcListenerState {
    fn default() -> Self {
        Self {
            gc_tag: GcWrapperTag(LISTENER_WRAPPER_TAG),
            slot_id: 0,
            js_callback: v8::TracedReference::empty(),
            owner_dom: v8::cppgc::Member::empty(),
        }
    }
}

impl GcTraced for CppgcListenerState {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        visitor.visit_slot(self.gc_tag, self.slot_id, GcSlotKind::TracedReference);
        visitor.visit_slot(
            GcWrapperTag(DOM_NODE_WRAPPER_TAG),
            self.slot_id,
            GcSlotKind::StrongMember,
        );
    }
}

impl GcObject for CppgcListenerState {
    fn gc_type_name(&self) -> &'static core::ffi::CStr {
        c"CppgcListenerState"
    }
}

impl v8::cppgc::Traced for CppgcListenerState {
    fn trace(&self, visitor: &mut v8::cppgc::Visitor) {
        visitor.trace(&self.js_callback);
        visitor.trace(&self.owner_dom);
    }
}

struct CppgcListenerWrapper {
    inner: v8::cppgc::GcCell<CppgcListenerState>,
    counters: LifecycleCounters,
}

impl Drop for CppgcListenerWrapper {
    fn drop(&mut self) {
        self.counters.drop_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[allow(unsafe_code)]
// SAFETY: Every `v8::cppgc::Member` and `v8::TracedReference` inside `self.inner` is traced via
// `visitor.trace(&self.inner)`, delegating to `<CppgcListenerState as v8::cppgc::Traced>::trace`.
unsafe impl v8::cppgc::GarbageCollected for CppgcListenerWrapper {
    fn trace(&self, visitor: &mut v8::cppgc::Visitor) {
        self.counters.trace_calls.fetch_add(1, Ordering::SeqCst);
        visitor.trace(&self.inner);
    }

    fn get_name(&self) -> &'static std::ffi::CStr {
        c"CppgcListenerWrapper"
    }
}

struct CppgcDomNodeState {
    gc_tag: GcWrapperTag,
    node_id: NodeId,
    js_wrapper: v8::TracedReference<v8::Value>,
    weak_parent: v8::cppgc::WeakMember<CppgcDomNodeWrapper>,
    listeners: Vec<v8::cppgc::Member<CppgcListenerWrapper>>,
}

impl Default for CppgcDomNodeState {
    fn default() -> Self {
        Self {
            gc_tag: GcWrapperTag(DOM_NODE_WRAPPER_TAG),
            node_id: NodeId(0),
            js_wrapper: v8::TracedReference::empty(),
            weak_parent: v8::cppgc::WeakMember::empty(),
            listeners: Vec::new(),
        }
    }
}

impl GcTraced for CppgcDomNodeState {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        visitor.visit_slot(self.gc_tag, self.node_id.0, GcSlotKind::TracedReference);
        visitor.visit_slot(self.gc_tag, self.node_id.0, GcSlotKind::WeakMember);
        for idx in 0..self.listeners.len() {
            visitor.visit_slot(
                GcWrapperTag(LISTENER_WRAPPER_TAG),
                self.node_id.0 + idx as u64,
                GcSlotKind::StrongMember,
            );
        }
    }
}

impl GcObject for CppgcDomNodeState {
    fn gc_type_name(&self) -> &'static core::ffi::CStr {
        c"CppgcDomNodeState"
    }
}

impl v8::cppgc::Traced for CppgcDomNodeState {
    fn trace(&self, visitor: &mut v8::cppgc::Visitor) {
        visitor.trace(&self.js_wrapper);
        visitor.trace(&self.weak_parent);
        for listener in &self.listeners {
            visitor.trace(listener);
        }
    }
}

struct CppgcDomNodeWrapper {
    inner: v8::cppgc::GcCell<CppgcDomNodeState>,
    counters: LifecycleCounters,
}

impl Drop for CppgcDomNodeWrapper {
    fn drop(&mut self) {
        self.counters.drop_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[allow(unsafe_code)]
// SAFETY: Every `v8::cppgc::Member`, `WeakMember`, and `TracedReference` inside `self.inner` is
// traced via `visitor.trace(&self.inner)`, delegating to `<CppgcDomNodeState as v8::cppgc::Traced>::trace`.
unsafe impl v8::cppgc::GarbageCollected for CppgcDomNodeWrapper {
    fn trace(&self, visitor: &mut v8::cppgc::Visitor) {
        self.counters.trace_calls.fetch_add(1, Ordering::SeqCst);
        visitor.trace(&self.inner);
    }

    fn get_name(&self) -> &'static std::ffi::CStr {
        c"CppgcDomNodeWrapper"
    }
}

fn dom_node_ctor_stub(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

#[inline(never)]
fn create_500_js_dom_listener_cycles(
    scope: &mut v8::ContextScope<v8::HandleScope>,
    tmpl: v8::Local<v8::FunctionTemplate>,
    dom_counters: &LifecycleCounters,
    listener_counters: &LifecycleCounters,
) {
    v8::scope!(inner_scope, scope);
    let mut tree = DocumentTree::new();
    let holders = v8::Array::new(inner_scope, 500);
    let prop_cb = v8::String::new(inner_scope, "__listenerCb").unwrap();
    let prop_target = v8::String::new(inner_scope, "targetNode").unwrap();

    for i in 0..500u32 {
        let dom_node_id = tree.create_element("div", None);
        let slot_id = tree.add_listener_slot(EventTargetId(dom_node_id.0), "click", false);

        let js_dom_obj = tmpl
            .instance_template(inner_scope)
            .new_instance(inner_scope)
            .expect("instance_template new_instance");
        debug_assert!(js_dom_obj.is_api_wrapper());

        // JS listener callback object holding a strong JS reference back to `js_dom_obj`.
        let js_cb_obj = v8::Object::new(inner_scope);
        js_cb_obj
            .set(inner_scope, prop_target.into(), js_dom_obj.into())
            .unwrap();
        js_dom_obj
            .set(inner_scope, prop_cb.into(), js_cb_obj.into())
            .unwrap();

        let mut dom_state = CppgcDomNodeState {
            node_id: dom_node_id,
            ..Default::default()
        };
        dom_state
            .js_wrapper
            .reset(inner_scope, Some(js_dom_obj.into()));

        let mut listener_state = CppgcListenerState {
            slot_id,
            ..Default::default()
        };
        listener_state
            .js_callback
            .reset(inner_scope, Some(js_cb_obj.into()));

        #[allow(unsafe_code)]
        {
            let cpp_heap = inner_scope
                .get_cpp_heap()
                .expect("isolate must have CppHeap");
            // SAFETY: Both `dom_member` and `listener_member` are allocated on `cpp_heap` and
            // wired via `Object::wrap` + traced `Member` edges before leaving this HandleScope.
            let dom_member = unsafe {
                v8::cppgc::make_garbage_collected(
                    cpp_heap,
                    CppgcDomNodeWrapper {
                        inner: v8::cppgc::GcCell::new(dom_state),
                        counters: dom_counters.clone(),
                    },
                )
            };
            let listener_member = unsafe {
                v8::cppgc::make_garbage_collected(
                    cpp_heap,
                    CppgcListenerWrapper {
                        inner: v8::cppgc::GcCell::new(listener_state),
                        counters: listener_counters.clone(),
                    },
                )
            };

            // SAFETY: `dom_member` and `listener_member` were just allocated on `cpp_heap` inside
            // this `PinScope`, and `Member::set` establishes traced cppgc edges between them.
            unsafe {
                let dom_ref = dom_member.as_ref();
                let listener_ref = listener_member.as_ref();
                let mut m = v8::cppgc::Member::empty();
                m.set(&listener_member);
                dom_ref.inner.get_mut(inner_scope).listeners.push(m);
                listener_ref
                    .inner
                    .get_mut(inner_scope)
                    .owner_dom
                    .set(&dom_member);
                v8::Object::wrap::<DOM_NODE_WRAPPER_TAG, CppgcDomNodeWrapper>(
                    inner_scope,
                    js_dom_obj,
                    &dom_member,
                );
            }
        }

        holders
            .set_index(inner_scope, i, js_dom_obj.into())
            .unwrap();
    }

    let global = inner_scope.get_current_context().global(inner_scope);
    let key = v8::String::new(inner_scope, "__domCycleHolders").unwrap();
    global.set(inner_scope, key.into(), holders.into()).unwrap();
}

#[derive(Default)]
struct RecordingGcVisitor {
    visited: Vec<(GcWrapperTag, u64, GcSlotKind)>,
}

impl GcVisitor for RecordingGcVisitor {
    fn visit_slot(&mut self, tag: GcWrapperTag, slot_id: u64, kind: GcSlotKind) {
        self.visited.push((tag, slot_id, kind));
    }
}

#[test]
fn cppgc_visitor_edges_and_500_cross_heap_cycles_collect_with_zero_leaks() {
    let _guard = acquire_v8();

    // 1. Verify `GcVisitor` edge reporting on safe wrapper state types and `DocumentTree` nodes.
    let mut tree = DocumentTree::new();
    let parent = tree.create_element("div", None);
    let child = tree.create_element("span", None);
    tree.append_child(tree.root_node_id(), parent).unwrap();
    tree.append_child(parent, child).unwrap();
    let slot_id = tree.add_listener_slot(EventTargetId(child.0), "click", false);

    let mut dom_visitor = RecordingGcVisitor::default();
    tree.node(child).unwrap().trace(&mut dom_visitor);
    assert_eq!(tree.node(child).unwrap().gc_type_name(), c"DomNode");
    assert!(
        dom_visitor
            .visited
            .iter()
            .any(|(_, id, kind)| { *id == slot_id && *kind == GcSlotKind::StrongMember })
    );
    assert!(
        dom_visitor
            .visited
            .iter()
            .any(|(_, id, kind)| { *id == parent.0 && *kind == GcSlotKind::WeakMember })
    );

    let wrapper_state = CppgcDomNodeState {
        node_id: child,
        ..Default::default()
    };
    let mut wrapper_visitor = RecordingGcVisitor::default();
    wrapper_state.trace(&mut wrapper_visitor);
    assert_eq!(wrapper_state.gc_type_name(), c"CppgcDomNodeState");
    assert_eq!(
        wrapper_visitor.visited,
        vec![
            (
                GcWrapperTag(DOM_NODE_WRAPPER_TAG),
                child.0,
                GcSlotKind::TracedReference
            ),
            (
                GcWrapperTag(DOM_NODE_WRAPPER_TAG),
                child.0,
                GcSlotKind::WeakMember
            ),
        ]
    );

    // 2. Construct 500 JS <-> DOM <-> Listener cycles in V8 + cppgc and verify full GC reclaims all 500.
    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let dom_counters = LifecycleCounters::default();
    let listener_counters = LifecycleCounters::default();

    {
        v8::scope!(handle_scope, isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);

        let tmpl = v8::FunctionTemplate::new(scope, dom_node_ctor_stub);
        let class_name = v8::String::new(scope, "CleanRoomDomNode").unwrap();
        tmpl.set_class_name(class_name);

        create_500_js_dom_listener_cycles(scope, tmpl, &dom_counters, &listener_counters);

        // While rooted, full GC must trace all 500 wrappers and drop 0.
        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
        assert_eq!(dom_counters.drop_calls.load(Ordering::SeqCst), 0);
        assert_eq!(listener_counters.drop_calls.load(Ordering::SeqCst), 0);
        assert!(dom_counters.trace_calls.load(Ordering::SeqCst) >= 500);
        assert!(listener_counters.trace_calls.load(Ordering::SeqCst) >= 500);

        // Sever JS root and trigger full GC; all 500 JS<->DOM<->Listener cycles must drop.
        {
            v8::scope!(eval_scope, scope);
            let code =
                v8::String::new(eval_scope, "globalThis.__domCycleHolders = undefined;").unwrap();
            let script = v8::Script::compile(eval_scope, code, None).unwrap();
            script.run(eval_scope).unwrap();
        }
        scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);

        assert_eq!(dom_counters.drop_calls.load(Ordering::SeqCst), 500);
        assert_eq!(listener_counters.drop_calls.load(Ordering::SeqCst), 500);
    }
}
