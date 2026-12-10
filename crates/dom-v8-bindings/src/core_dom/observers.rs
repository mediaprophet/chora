//! W3C `MutationObserver` (microtask-delivered via `DomMutationSink` + `MicrotaskFlushHook`),
//! `ResizeObserver`, and `IntersectionObserver` (`ATP-9B-7`).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use browser_abi::dom::{DomMutation, DomMutationSink, NodeId};

use crate::bridge::{TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    get_obj_prop, get_private_val, get_runtime, illegal_constructor_callback, next_object_id,
    set_obj_prop, set_private_str, set_private_val, set_proto_accessor, set_proto_method,
    take_core_lifecycle, throw_type_error, to_rust_string, unwrap_element_id, unwrap_node_id,
    v8_str,
};
use crate::core_dom::dom_tree::{
    compute_element_bounding_rect, create_dom_rect, create_static_node_list,
    get_or_create_node_wrapper, is_node_connected,
};
use crate::core_webidl;

#[derive(Clone, Debug)]
struct MutationTargetConfig {
    target: NodeId,
    child_list: bool,
    attributes: bool,
    character_data: bool,
    subtree: bool,
    attribute_old_value: bool,
    character_data_old_value: bool,
    attribute_filter: Option<BTreeSet<String>>,
}

#[derive(Clone)]
struct RegisteredMutationObserver {
    id: u64,
    observer: v8::Weak<v8::Object>,
    targets: Vec<MutationTargetConfig>,
}

type ResizeTargetEntry = (NodeId, String, Option<(f64, f64)>);

#[derive(Clone)]
struct RegisteredResizeObserver {
    id: u64,
    observer: v8::Weak<v8::Object>,
    targets: Vec<ResizeTargetEntry>,
}

#[derive(Clone)]
struct RegisteredIntersectionObserver {
    id: u64,
    observer: v8::Weak<v8::Object>,
    root: Option<NodeId>,
    #[allow(dead_code)]
    root_margin: String,
    #[allow(dead_code)]
    thresholds: Vec<f64>,
    targets: Vec<(NodeId, Option<bool>)>, // (el, last_is_intersecting)
}

#[derive(Default)]
pub struct ObserverRegistry {
    mutation_observers: Vec<RegisteredMutationObserver>,
    resize_observers: Vec<RegisteredResizeObserver>,
    intersection_observers: Vec<RegisteredIntersectionObserver>,
}

#[derive(Clone)]
pub struct ObserverRegistryHandle(pub Rc<RefCell<ObserverRegistry>>);

impl ObserverRegistryHandle {
    pub fn ensure(scope: &mut v8::PinScope<'_, '_>) -> Self {
        if let Some(existing) = scope.get_slot::<Self>().cloned() {
            return existing;
        }
        let handle = Self(Rc::new(RefCell::new(ObserverRegistry::default())));
        scope.set_slot(handle.clone());
        handle
    }
}

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    ObserverRegistryHandle::ensure(scope);

    // MutationRecord
    let mr_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    mr_tmpl.set_class_name(v8_str(scope, "MutationRecord"));
    let mr_proto = mr_tmpl.prototype_template(scope);
    set_proto_accessor(scope, mr_proto, "type", mr_get_type);
    set_proto_accessor(scope, mr_proto, "target", mr_get_target);
    set_proto_accessor(scope, mr_proto, "addedNodes", mr_get_added_nodes);
    set_proto_accessor(scope, mr_proto, "removedNodes", mr_get_removed_nodes);
    set_proto_accessor(scope, mr_proto, "previousSibling", mr_get_previous_sibling);
    set_proto_accessor(scope, mr_proto, "nextSibling", mr_get_next_sibling);
    set_proto_accessor(scope, mr_proto, "attributeName", mr_get_attribute_name);
    set_proto_accessor(scope, mr_proto, "attributeNamespace", mr_get_attribute_ns);
    set_proto_accessor(scope, mr_proto, "oldValue", mr_get_old_value);
    reg.register(scope, "MutationRecord", mr_tmpl);

    // MutationObserver
    let mo_tmpl = v8::FunctionTemplate::new(scope, mutation_observer_constructor_callback);
    mo_tmpl.set_class_name(v8_str(scope, "MutationObserver"));
    let mo_proto = mo_tmpl.prototype_template(scope);
    set_proto_method(scope, mo_proto, "observe", mo_observe);
    set_proto_method(scope, mo_proto, "disconnect", mo_disconnect);
    set_proto_method(scope, mo_proto, "takeRecords", mo_take_records);
    reg.register(scope, "MutationObserver", mo_tmpl);

    // ResizeObserverSize
    let ros_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ros_tmpl.set_class_name(v8_str(scope, "ResizeObserverSize"));
    let ros_proto = ros_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ros_proto, "inlineSize", ros_get_inline_size);
    set_proto_accessor(scope, ros_proto, "blockSize", ros_get_block_size);
    reg.register(scope, "ResizeObserverSize", ros_tmpl);

    // ResizeObserverEntry
    let roe_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    roe_tmpl.set_class_name(v8_str(scope, "ResizeObserverEntry"));
    let roe_proto = roe_tmpl.prototype_template(scope);
    set_proto_accessor(scope, roe_proto, "target", roe_get_target);
    set_proto_accessor(scope, roe_proto, "contentRect", roe_get_content_rect);
    set_proto_accessor(scope, roe_proto, "borderBoxSize", roe_get_border_box_size);
    set_proto_accessor(scope, roe_proto, "contentBoxSize", roe_get_content_box_size);
    reg.register(scope, "ResizeObserverEntry", roe_tmpl);

    // ResizeObserver
    let ro_tmpl = v8::FunctionTemplate::new(scope, resize_observer_constructor_callback);
    ro_tmpl.set_class_name(v8_str(scope, "ResizeObserver"));
    let ro_proto = ro_tmpl.prototype_template(scope);
    set_proto_method(scope, ro_proto, "observe", ro_observe);
    set_proto_method(scope, ro_proto, "unobserve", ro_unobserve);
    set_proto_method(scope, ro_proto, "disconnect", ro_disconnect);
    reg.register(scope, "ResizeObserver", ro_tmpl);

    // IntersectionObserverEntry
    let ioe_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ioe_tmpl.set_class_name(v8_str(scope, "IntersectionObserverEntry"));
    let ioe_proto = ioe_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ioe_proto, "time", ioe_get_time);
    set_proto_accessor(scope, ioe_proto, "rootBounds", ioe_get_root_bounds);
    set_proto_accessor(
        scope,
        ioe_proto,
        "boundingClientRect",
        ioe_get_bounding_client_rect,
    );
    set_proto_accessor(
        scope,
        ioe_proto,
        "intersectionRect",
        ioe_get_intersection_rect,
    );
    set_proto_accessor(scope, ioe_proto, "isIntersecting", ioe_get_is_intersecting);
    set_proto_accessor(
        scope,
        ioe_proto,
        "intersectionRatio",
        ioe_get_intersection_ratio,
    );
    set_proto_accessor(scope, ioe_proto, "target", ioe_get_target);
    reg.register(scope, "IntersectionObserverEntry", ioe_tmpl);

    // IntersectionObserver
    let io_tmpl = v8::FunctionTemplate::new(scope, intersection_observer_constructor_callback);
    io_tmpl.set_class_name(v8_str(scope, "IntersectionObserver"));
    let io_proto = io_tmpl.prototype_template(scope);
    set_proto_accessor(scope, io_proto, "root", io_get_root);
    set_proto_accessor(scope, io_proto, "rootMargin", io_get_root_margin);
    set_proto_accessor(scope, io_proto, "thresholds", io_get_thresholds);
    set_proto_method(scope, io_proto, "observe", io_observe);
    set_proto_method(scope, io_proto, "unobserve", io_unobserve);
    set_proto_method(scope, io_proto, "disconnect", io_disconnect);
    set_proto_method(scope, io_proto, "takeRecords", io_take_records);
    reg.register(scope, "IntersectionObserver", io_tmpl);

    // Register MicrotaskFlushHook on RealmRuntime to deliver MutationRecords on microtask checkpoint.
    if let Some(rt) = get_runtime(scope) {
        let hook = Rc::new(RefCell::new(|s: &mut v8::PinScope<'_, '_>| {
            flush_mutation_observers(s);
        }));
        rt.0.borrow_mut().microtask_flush_hooks.push(hook);
    }
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "MutationRecord",
        "MutationObserver",
        "ResizeObserverSize",
        "ResizeObserverEntry",
        "ResizeObserver",
        "IntersectionObserverEntry",
        "IntersectionObserver",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }
}

// --- MutationObserver & MutationRecord ---

fn mutation_observer_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to construct 'MutationObserver': parameter 1 is not of type 'Function'.",
        );
        return;
    };
    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::MutationObserverState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::MUTATION_OBSERVER_GC_TAG },
        core_webidl::MutationObserverWrapper,
    >(
        scope,
        this,
        core_webidl::MutationObserverWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, this, "__mo_id__", id);
    set_private_val(scope, this, "__mo_cb__", cb.into());
    let records = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__mo_records__", records.into());

    let reg = ObserverRegistryHandle::ensure(scope);
    reg.0
        .borrow_mut()
        .mutation_observers
        .retain(|o| !o.observer.is_empty());
    reg.0
        .borrow_mut()
        .mutation_observers
        .push(RegisteredMutationObserver {
            id,
            observer: v8::Weak::new(scope, this),
            targets: Vec::new(),
        });
    rv.set(this.into());
}

fn mo_observe(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(mo_id) = crate::core_dom::common::get_private_u64(scope, this, "__mo_id__") else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Ok(target_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'observe': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let Some(target) = unwrap_node_id(scope, target_obj) else {
        throw_type_error(
            scope,
            "Failed to execute 'observe': parameter 1 is not of type 'Node'.",
        );
        return;
    };

    let opt_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let mut child_list = false;
    let mut attributes: Option<bool> = None;
    let mut character_data: Option<bool> = None;
    let mut subtree = false;
    let mut attribute_old_value = false;
    let mut character_data_old_value = false;
    let mut attribute_filter: Option<BTreeSet<String>> = None;

    if let Some(opts) = opt_obj {
        child_list = get_obj_prop(scope, opts, "childList").is_some_and(|v| v.boolean_value(scope));
        subtree = get_obj_prop(scope, opts, "subtree").is_some_and(|v| v.boolean_value(scope));
        if let Some(v) = get_obj_prop(scope, opts, "attributes") {
            attributes = Some(v.boolean_value(scope));
        }
        if let Some(v) = get_obj_prop(scope, opts, "characterData") {
            character_data = Some(v.boolean_value(scope));
        }
        if let Some(v) = get_obj_prop(scope, opts, "attributeOldValue") {
            attribute_old_value = v.boolean_value(scope);
            if attributes.is_none() && attribute_old_value {
                attributes = Some(true);
            }
        }
        if let Some(v) = get_obj_prop(scope, opts, "characterDataOldValue") {
            character_data_old_value = v.boolean_value(scope);
            if character_data.is_none() && character_data_old_value {
                character_data = Some(true);
            }
        }
        if let Some(fv) = get_obj_prop(scope, opts, "attributeFilter")
            && let Ok(arr) = v8::Local::<v8::Array>::try_from(fv)
        {
            let mut set = BTreeSet::new();
            for i in 0..arr.length() {
                if let Some(item) = arr.get_index(scope, i) {
                    set.insert(to_rust_string(scope, item));
                }
            }
            attribute_filter = Some(set);
            if attributes.is_none() {
                attributes = Some(true);
            }
        }
    }

    let attr_final = attributes.unwrap_or(false);
    let char_final = character_data.unwrap_or(false);
    if !child_list && !attr_final && !char_final {
        throw_type_error(
            scope,
            "Failed to execute 'observe': The options object must set at least one of 'attributes', 'characterData', or 'childList' to true.",
        );
        return;
    }

    route_pending_dom_mutations(scope);

    let cfg = MutationTargetConfig {
        target,
        child_list,
        attributes: attr_final,
        character_data: char_final,
        subtree,
        attribute_old_value,
        character_data_old_value,
        attribute_filter,
    };

    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(mo) = r.mutation_observers.iter_mut().find(|o| o.id == mo_id) {
        if let Some(existing) = mo.targets.iter_mut().find(|t| t.target == target) {
            *existing = cfg;
        } else {
            mo.targets.push(cfg);
        }
    }
}

fn mo_disconnect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(mo_id) = crate::core_dom::common::get_private_u64(scope, this, "__mo_id__") else {
        return;
    };
    let empty = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__mo_records__", empty.into());
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(mo) = r.mutation_observers.iter_mut().find(|o| o.id == mo_id) {
        mo.targets.clear();
    }
    r.mutation_observers.retain(|o| !o.observer.is_empty());
}

fn mo_take_records(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    // Drain pending DOM mutations into observer queues first so synchronous takeRecords() sees them.
    route_pending_dom_mutations(scope);
    let this = args.this();
    let arr = get_private_val(scope, this, "__mo_records__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .unwrap_or_else(|| v8::Array::new(scope, 0));
    let empty = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__mo_records__", empty.into());
    rv.set(arr.into());
}

struct MutationRecordSpec<'a> {
    rec_type: &'a str,
    target: NodeId,
    added: &'a [NodeId],
    removed: &'a [NodeId],
    prev_sib: Option<NodeId>,
    next_sib: Option<NodeId>,
    attr_name: Option<&'a str>,
    attr_ns: Option<&'a str>,
    old_value: Option<&'a str>,
}

impl<'a> MutationRecordSpec<'a> {
    fn new(rec_type: &'a str, target: NodeId) -> Self {
        Self {
            rec_type,
            target,
            added: &[],
            removed: &[],
            prev_sib: None,
            next_sib: None,
            attr_name: None,
            attr_ns: None,
            old_value: None,
        }
    }
}

fn create_mutation_record<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    spec: MutationRecordSpec<'_>,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "MutationRecord")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::MutationRecordState {
        gc_slot_id: id,
        r#type: spec.rec_type.to_string(),
        attribute_name: spec.attr_name.map(str::to_string),
        attribute_namespace: spec.attr_ns.map(str::to_string),
        old_value: spec.old_value.map(str::to_string),
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::MUTATION_RECORD_GC_TAG }, core_webidl::MutationRecordWrapper>(
        scope,
        obj,
        core_webidl::MutationRecordWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    set_private_str(scope, obj, "__mr_type__", spec.rec_type);
    if let Some(t) = get_or_create_node_wrapper(scope, spec.target) {
        set_private_val(scope, obj, "__mr_target__", t.into());
    }
    if let Some(al) = create_static_node_list(scope, spec.added) {
        set_private_val(scope, obj, "__mr_added__", al.into());
    }
    if let Some(rl) = create_static_node_list(scope, spec.removed) {
        set_private_val(scope, obj, "__mr_removed__", rl.into());
    }
    if let Some(ps) = spec
        .prev_sib
        .and_then(|id| get_or_create_node_wrapper(scope, id))
    {
        set_private_val(scope, obj, "__mr_prev__", ps.into());
    }
    if let Some(ns) = spec
        .next_sib
        .and_then(|id| get_or_create_node_wrapper(scope, id))
    {
        set_private_val(scope, obj, "__mr_next__", ns.into());
    }
    if let Some(an) = spec.attr_name {
        set_private_str(scope, obj, "__mr_attr_name__", an);
    }
    if let Some(ans) = spec.attr_ns {
        set_private_str(scope, obj, "__mr_attr_ns__", ans);
    }
    if let Some(ov) = spec.old_value {
        set_private_str(scope, obj, "__mr_old_val__", ov);
    }
    Some(obj)
}

fn mr_get_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = crate::core_dom::common::get_private_str(scope, args.this(), "__mr_type__")
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn mr_get_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mr_target__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn mr_get_added_nodes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mr_added__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn mr_get_removed_nodes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mr_removed__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn mr_get_previous_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mr_prev__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn mr_get_next_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mr_next__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn mr_get_attribute_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    match crate::core_dom::common::get_private_str(scope, args.this(), "__mr_attr_name__") {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}
fn mr_get_attribute_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    match crate::core_dom::common::get_private_str(scope, args.this(), "__mr_attr_ns__") {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}
fn mr_get_old_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    match crate::core_dom::common::get_private_str(scope, args.this(), "__mr_old_val__") {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_or_ancestor_matches(
    dom: &dom_core::DocumentTree,
    mut node: NodeId,
    target: NodeId,
    subtree: bool,
) -> bool {
    if node == target {
        return true;
    }
    if !subtree {
        return false;
    }
    let mut depth = 0usize;
    while depth < 65_536 {
        let Some(p) = dom.parent(node) else {
            return false;
        };
        if p == target {
            return true;
        }
        node = p;
        depth += 1;
    }
    false
}

/// Drains `dom.flush_mutations()`, forwards them to `DocumentStyleHost::record_mutations`,
/// and enqueues matching `MutationRecord`s into registered `MutationObserver`s.
pub fn route_pending_dom_mutations(scope: &mut v8::PinScope<'_, '_>) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mutations = {
        let mut r = rt.0.borrow_mut();
        let ms = r.dom.flush_mutations();
        if !ms.is_empty() {
            let crate::bridge::RealmRuntime {
                ref dom,
                ref mut styles,
                ..
            } = *r;
            styles.record_mutations(dom, &ms);
        }
        ms
    };
    if mutations.is_empty() {
        return;
    }

    let reg = ObserverRegistryHandle::ensure(scope);
    let observers_snapshot = {
        let mut r = reg.0.borrow_mut();
        r.mutation_observers.retain(|o| !o.observer.is_empty());
        r.mutation_observers.clone()
    };

    for m in &mutations {
        for mo in &observers_snapshot {
            let Some(mo_obj) = mo.observer.to_local(scope) else {
                continue;
            };
            let dom_ref = rt.0.borrow();
            let matching_cfg = match m {
                DomMutation::ChildListAdded { parent, .. }
                | DomMutation::ChildListRemoved { parent, .. } => mo.targets.iter().find(|cfg| {
                    cfg.child_list
                        && node_or_ancestor_matches(&dom_ref.dom, *parent, cfg.target, cfg.subtree)
                }),
                DomMutation::AttributeChanged { element, name, .. } => {
                    mo.targets.iter().find(|cfg| {
                        cfg.attributes
                            && cfg
                                .attribute_filter
                                .as_ref()
                                .is_none_or(|f| f.contains(name))
                            && node_or_ancestor_matches(
                                &dom_ref.dom,
                                *element,
                                cfg.target,
                                cfg.subtree,
                            )
                    })
                }
                DomMutation::CharacterDataChanged { node, .. } => mo.targets.iter().find(|cfg| {
                    cfg.character_data
                        && node_or_ancestor_matches(&dom_ref.dom, *node, cfg.target, cfg.subtree)
                }),
                DomMutation::StateChanged { .. } => None,
            };
            let Some(cfg) = matching_cfg else {
                continue;
            };
            let attr_old = cfg.attribute_old_value;
            let char_old = cfg.character_data_old_value;
            drop(dom_ref);

            let record = match m {
                DomMutation::ChildListAdded {
                    parent,
                    node,
                    previous_sibling,
                    next_sibling,
                } => create_mutation_record(
                    scope,
                    MutationRecordSpec {
                        added: std::slice::from_ref(node),
                        prev_sib: *previous_sibling,
                        next_sib: *next_sibling,
                        ..MutationRecordSpec::new("childList", *parent)
                    },
                ),
                DomMutation::ChildListRemoved {
                    parent,
                    node,
                    previous_sibling,
                    next_sibling,
                } => create_mutation_record(
                    scope,
                    MutationRecordSpec {
                        removed: std::slice::from_ref(node),
                        prev_sib: *previous_sibling,
                        next_sib: *next_sibling,
                        ..MutationRecordSpec::new("childList", *parent)
                    },
                ),
                DomMutation::AttributeChanged {
                    element,
                    name,
                    namespace_uri,
                    old_value,
                    ..
                } => create_mutation_record(
                    scope,
                    MutationRecordSpec {
                        attr_name: Some(name),
                        attr_ns: namespace_uri.as_deref(),
                        old_value: if attr_old { old_value.as_deref() } else { None },
                        ..MutationRecordSpec::new("attributes", *element)
                    },
                ),
                DomMutation::CharacterDataChanged {
                    node, old_value, ..
                } => create_mutation_record(
                    scope,
                    MutationRecordSpec {
                        old_value: if char_old { old_value.as_deref() } else { None },
                        ..MutationRecordSpec::new("characterData", *node)
                    },
                ),
                DomMutation::StateChanged { .. } => None,
            };

            if let Some(rec) = record
                && let Some(arr_v) = get_private_val(scope, mo_obj, "__mo_records__")
                && let Ok(arr) = v8::Local::<v8::Array>::try_from(arr_v)
            {
                let idx = arr.length();
                let _ = arr.set_index(scope, idx, rec.into());
            }
        }
    }
}

/// Flushes pending DOM mutations and delivers queued `MutationRecord` batches at microtask checkpoint.
pub fn flush_mutation_observers(scope: &mut v8::PinScope<'_, '_>) {
    route_pending_dom_mutations(scope);

    let reg = ObserverRegistryHandle::ensure(scope);
    let observers = {
        let mut r = reg.0.borrow_mut();
        r.mutation_observers.retain(|o| !o.observer.is_empty());
        r.mutation_observers.clone()
    };

    for mo in observers {
        let Some(mo_obj) = mo.observer.to_local(scope) else {
            continue;
        };
        let Some(arr_v) = get_private_val(scope, mo_obj, "__mo_records__") else {
            continue;
        };
        let Ok(arr) = v8::Local::<v8::Array>::try_from(arr_v) else {
            continue;
        };
        if arr.length() == 0 {
            continue;
        }
        let empty = v8::Array::new(scope, 0);
        set_private_val(scope, mo_obj, "__mo_records__", empty.into());
        if let Some(cb_v) = get_private_val(scope, mo_obj, "__mo_cb__")
            && let Ok(cb) = v8::Local::<v8::Function>::try_from(cb_v)
        {
            let _ = cb.call(scope, mo_obj.into(), &[arr.into(), mo_obj.into()]);
        }
    }
}

// --- ResizeObserver ---

fn resize_observer_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        throw_type_error(scope, "ResizeObserver requires a callback function.");
        return;
    };
    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::ResizeObserverState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::RESIZE_OBSERVER_GC_TAG }, core_webidl::ResizeObserverWrapper>(
        scope,
        this,
        core_webidl::ResizeObserverWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, this, "__ro_id__", id);
    set_private_val(scope, this, "__ro_cb__", cb.into());
    let reg = ObserverRegistryHandle::ensure(scope);
    reg.0
        .borrow_mut()
        .resize_observers
        .retain(|o| !o.observer.is_empty());
    reg.0
        .borrow_mut()
        .resize_observers
        .push(RegisteredResizeObserver {
            id,
            observer: v8::Weak::new(scope, this),
            targets: Vec::new(),
        });
    rv.set(this.into());
}

fn ro_observe(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(ro_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__ro_id__")
    else {
        return;
    };
    let Ok(el_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "ResizeObserver.observe requires an Element.");
        return;
    };
    let Some(nid) = unwrap_element_id(scope, el_obj) else {
        throw_type_error(scope, "ResizeObserver.observe requires an Element.");
        return;
    };
    let box_opt = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "box"))
        .map(|v| to_rust_string(scope, v))
        .unwrap_or_else(|| "content-box".to_string());
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(ro) = r.resize_observers.iter_mut().find(|o| o.id == ro_id)
        && !ro.targets.iter().any(|(id, _, _)| *id == nid)
    {
        ro.targets.push((nid, box_opt, None));
    }
}

fn ro_unobserve(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(ro_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__ro_id__")
    else {
        return;
    };
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_element_id(scope, o))
    else {
        return;
    };
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(ro) = r.resize_observers.iter_mut().find(|o| o.id == ro_id) {
        ro.targets.retain(|(id, _, _)| *id != nid);
    }
}

fn ro_disconnect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(ro_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__ro_id__")
    else {
        return;
    };
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(ro) = r.resize_observers.iter_mut().find(|o| o.id == ro_id) {
        ro.targets.clear();
    }
    r.resize_observers.retain(|o| !o.observer.is_empty());
}

fn create_resize_observer_size<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    inline_size: f64,
    block_size: f64,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "ResizeObserverSize")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::ResizeObserverSizeState {
        gc_slot_id: id,
        inline_size,
        block_size,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::RESIZE_OBSERVER_SIZE_GC_TAG },
        core_webidl::ResizeObserverSizeWrapper,
    >(
        scope,
        obj,
        core_webidl::ResizeObserverSizeWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    let iv = v8::Number::new(scope, inline_size).into();
    let bv = v8::Number::new(scope, block_size).into();
    set_private_val(scope, obj, "__ros_inline__", iv);
    set_private_val(scope, obj, "__ros_block__", bv);
    Some(obj)
}

fn ros_get_inline_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let n = get_private_val(scope, args.this(), "__ros_inline__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    rv.set(v8::Number::new(scope, n).into());
}
fn ros_get_block_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let n = get_private_val(scope, args.this(), "__ros_block__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    rv.set(v8::Number::new(scope, n).into());
}

fn create_resize_observer_entry<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    target: NodeId,
    w: f64,
    h: f64,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "ResizeObserverEntry")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::ResizeObserverEntryState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::RESIZE_OBSERVER_ENTRY_GC_TAG },
        core_webidl::ResizeObserverEntryWrapper,
    >(
        scope,
        obj,
        core_webidl::ResizeObserverEntryWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    if let Some(el_w) = get_or_create_node_wrapper(scope, target) {
        set_private_val(scope, obj, "__roe_target__", el_w.into());
    }
    if let Some(rect) = create_dom_rect(scope, 0.0, 0.0, w, h) {
        set_private_val(scope, obj, "__roe_rect__", rect.into());
    }
    if let Some(sz) = create_resize_observer_size(scope, w, h) {
        let arr = v8::Array::new(scope, 1);
        let _ = arr.set_index(scope, 0, sz.into());
        set_private_val(scope, obj, "__roe_box_sizes__", arr.into());
    }
    Some(obj)
}

fn roe_get_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__roe_target__") {
        rv.set(v);
    }
}
fn roe_get_content_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__roe_rect__") {
        rv.set(v);
    }
}
fn roe_get_border_box_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__roe_box_sizes__")
        .unwrap_or_else(|| v8::Array::new(scope, 0).into());
    rv.set(v);
}
fn roe_get_content_box_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__roe_box_sizes__")
        .unwrap_or_else(|| v8::Array::new(scope, 0).into());
    rv.set(v);
}

pub fn flush_resize_observers(scope: &mut v8::PinScope<'_, '_>) {
    route_pending_dom_mutations(scope);
    let reg = ObserverRegistryHandle::ensure(scope);
    let observers = {
        let mut r = reg.0.borrow_mut();
        r.resize_observers.retain(|o| !o.observer.is_empty());
        r.resize_observers.clone()
    };

    for ro in observers {
        let Some(ro_obj) = ro.observer.to_local(scope) else {
            continue;
        };
        let mut entries = Vec::new();
        for (idx, (nid, _box_opt, last)) in ro.targets.iter().enumerate() {
            let (_, _, w, h) = compute_element_bounding_rect(scope, *nid);
            if *last != Some((w, h)) {
                if let Some(entry) = create_resize_observer_entry(scope, *nid, w, h) {
                    entries.push(entry);
                }
                if let Some(reg_ro) = reg
                    .0
                    .borrow_mut()
                    .resize_observers
                    .iter_mut()
                    .find(|o| o.id == ro.id)
                    && let Some(slot) = reg_ro.targets.get_mut(idx)
                {
                    slot.2 = Some((w, h));
                }
            }
        }
        if !entries.is_empty()
            && let Some(cb_v) = get_private_val(scope, ro_obj, "__ro_cb__")
            && let Ok(cb) = v8::Local::<v8::Function>::try_from(cb_v)
        {
            let arr = v8::Array::new(scope, entries.len() as i32);
            for (i, e) in entries.into_iter().enumerate() {
                let _ = arr.set_index(scope, i as u32, e.into());
            }
            let _ = cb.call(scope, ro_obj.into(), &[arr.into(), ro_obj.into()]);
        }
    }
}

// --- IntersectionObserver ---

fn intersection_observer_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        throw_type_error(scope, "IntersectionObserver requires a callback function.");
        return;
    };
    let this = args.this();
    let id = next_object_id();
    let mut root_id: Option<NodeId> = None;
    let mut root_margin = "0px 0px 0px 0px".to_string();
    let mut thresholds = vec![0.0];

    if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        if let Some(rv_val) = get_obj_prop(scope, opts, "root")
            && !rv_val.is_null()
        {
            set_private_val(scope, this, "__io_root__", rv_val);
            root_id = v8::Local::<v8::Object>::try_from(rv_val)
                .ok()
                .and_then(|o| unwrap_node_id(scope, o));
        }
        if let Some(rm) = get_obj_prop(scope, opts, "rootMargin") {
            root_margin = to_rust_string(scope, rm);
        }
        if let Some(th) = get_obj_prop(scope, opts, "threshold") {
            if let Ok(arr) = v8::Local::<v8::Array>::try_from(th) {
                thresholds.clear();
                for i in 0..arr.length() {
                    if let Some(n) = arr.get_index(scope, i).and_then(|v| v.number_value(scope)) {
                        thresholds.push(n);
                    }
                }
                if thresholds.is_empty() {
                    thresholds.push(0.0);
                }
            } else if let Some(n) = th.number_value(scope) {
                thresholds = vec![n];
            }
        }
    }

    let mut s = core_webidl::IntersectionObserverState {
        gc_slot_id: id,
        root_margin: root_margin.clone(),
        thresholds: thresholds.clone(),
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::INTERSECTION_OBSERVER_GC_TAG },
        core_webidl::IntersectionObserverWrapper,
    >(
        scope,
        this,
        core_webidl::IntersectionObserverWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, this, "__io_id__", id);
    set_private_val(scope, this, "__io_cb__", cb.into());
    set_private_str(scope, this, "__io_margin__", &root_margin);
    let th_arr = v8::Array::new(scope, thresholds.len() as i32);
    for (i, &t) in thresholds.iter().enumerate() {
        let nv = v8::Number::new(scope, t).into();
        let _ = th_arr.set_index(scope, i as u32, nv);
    }
    set_private_val(scope, this, "__io_thresholds__", th_arr.into());
    let records = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__io_records__", records.into());

    let reg = ObserverRegistryHandle::ensure(scope);
    reg.0
        .borrow_mut()
        .intersection_observers
        .retain(|o| !o.observer.is_empty());
    reg.0
        .borrow_mut()
        .intersection_observers
        .push(RegisteredIntersectionObserver {
            id,
            observer: v8::Weak::new(scope, this),
            root: root_id,
            root_margin,
            thresholds,
            targets: Vec::new(),
        });
    rv.set(this.into());
}

fn io_get_root(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__io_root__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn io_get_root_margin(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = crate::core_dom::common::get_private_str(scope, args.this(), "__io_margin__")
        .unwrap_or_else(|| "0px 0px 0px 0px".to_string());
    rv.set(v8_str(scope, &s).into());
}
fn io_get_thresholds(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__io_thresholds__")
        .unwrap_or_else(|| v8::Array::new(scope, 0).into());
    rv.set(v);
}

fn io_observe(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(io_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__io_id__")
    else {
        return;
    };
    let Ok(el_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "IntersectionObserver.observe requires an Element.");
        return;
    };
    let Some(nid) = unwrap_element_id(scope, el_obj) else {
        throw_type_error(scope, "IntersectionObserver.observe requires an Element.");
        return;
    };
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(io) = r.intersection_observers.iter_mut().find(|o| o.id == io_id)
        && !io.targets.iter().any(|(id, _)| *id == nid)
    {
        io.targets.push((nid, None));
    }
}

fn io_unobserve(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(io_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__io_id__")
    else {
        return;
    };
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_element_id(scope, o))
    else {
        return;
    };
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(io) = r.intersection_observers.iter_mut().find(|o| o.id == io_id) {
        io.targets.retain(|(id, _)| *id != nid);
    }
}

fn io_disconnect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(io_id) = crate::core_dom::common::get_private_u64(scope, args.this(), "__io_id__")
    else {
        return;
    };
    let reg = ObserverRegistryHandle::ensure(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(io) = r.intersection_observers.iter_mut().find(|o| o.id == io_id) {
        io.targets.clear();
    }
    r.intersection_observers.retain(|o| !o.observer.is_empty());
}

fn io_take_records(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let arr = get_private_val(scope, this, "__io_records__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .unwrap_or_else(|| v8::Array::new(scope, 0));
    let empty = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__io_records__", empty.into());
    rv.set(arr.into());
}

fn create_intersection_entry<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    target: NodeId,
    root_bounds: (f64, f64, f64, f64),
    target_rect: (f64, f64, f64, f64),
    inter_rect: (f64, f64, f64, f64),
    is_intersecting: bool,
    ratio: f64,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "IntersectionObserverEntry")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::IntersectionObserverEntryState {
        gc_slot_id: id,
        is_intersecting,
        intersection_ratio: ratio,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::INTERSECTION_OBSERVER_ENTRY_GC_TAG },
        core_webidl::IntersectionObserverEntryWrapper,
    >(
        scope,
        obj,
        core_webidl::IntersectionObserverEntryWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    if let Some(el_w) = get_or_create_node_wrapper(scope, target) {
        set_private_val(scope, obj, "__ioe_target__", el_w.into());
    }
    if let Some(rb) = create_dom_rect(
        scope,
        root_bounds.0,
        root_bounds.1,
        root_bounds.2,
        root_bounds.3,
    ) {
        set_private_val(scope, obj, "__ioe_root_bounds__", rb.into());
    }
    if let Some(tr) = create_dom_rect(
        scope,
        target_rect.0,
        target_rect.1,
        target_rect.2,
        target_rect.3,
    ) {
        set_private_val(scope, obj, "__ioe_bcr__", tr.into());
    }
    if let Some(ir) = create_dom_rect(
        scope,
        inter_rect.0,
        inter_rect.1,
        inter_rect.2,
        inter_rect.3,
    ) {
        set_private_val(scope, obj, "__ioe_ir__", ir.into());
    }
    let ii_v = v8::Boolean::new(scope, is_intersecting).into();
    let r_v = v8::Number::new(scope, ratio).into();
    set_private_val(scope, obj, "__ioe_ii__", ii_v);
    set_private_val(scope, obj, "__ioe_ratio__", r_v);
    Some(obj)
}

fn ioe_get_time(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Number::new(scope, 0.0).into());
}
fn ioe_get_root_bounds(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__ioe_root_bounds__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}
fn ioe_get_bounding_client_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ioe_bcr__") {
        rv.set(v);
    }
}
fn ioe_get_intersection_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ioe_ir__") {
        rv.set(v);
    }
}
fn ioe_get_is_intersecting(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b =
        get_private_val(scope, args.this(), "__ioe_ii__").is_some_and(|v| v.boolean_value(scope));
    rv.set(v8::Boolean::new(scope, b).into());
}
fn ioe_get_intersection_ratio(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let n = get_private_val(scope, args.this(), "__ioe_ratio__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    rv.set(v8::Number::new(scope, n).into());
}
fn ioe_get_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ioe_target__") {
        rv.set(v);
    }
}

pub fn flush_intersection_observers(scope: &mut v8::PinScope<'_, '_>) {
    route_pending_dom_mutations(scope);
    let reg = ObserverRegistryHandle::ensure(scope);
    let observers = {
        let mut r = reg.0.borrow_mut();
        r.intersection_observers.retain(|o| !o.observer.is_empty());
        r.intersection_observers.clone()
    };

    for io in observers {
        let Some(io_obj) = io.observer.to_local(scope) else {
            continue;
        };
        let root_bounds = match io.root {
            Some(rid) => compute_element_bounding_rect(scope, rid),
            None => (0.0, 0.0, 1024.0, 768.0),
        };
        let mut entries = Vec::new();
        for (idx, (nid, last)) in io.targets.iter().enumerate() {
            let conn = get_runtime(scope).is_some_and(|rt| {
                let r = rt.0.borrow();
                is_node_connected(&r.dom, r.dom.root_node_id(), *nid)
            });
            let tr = if conn {
                compute_element_bounding_rect(scope, *nid)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let ix0 = root_bounds.0.max(tr.0);
            let iy0 = root_bounds.1.max(tr.1);
            let ix1 = (root_bounds.0 + root_bounds.2).min(tr.0 + tr.2);
            let iy1 = (root_bounds.1 + root_bounds.3).min(tr.1 + tr.3);
            let iw = (ix1 - ix0).max(0.0);
            let ih = (iy1 - iy0).max(0.0);
            let is_intersecting = conn
                && ix1 >= ix0
                && iy1 >= iy0
                && (iw > 0.0 || ih > 0.0 || tr.2 == 0.0 || tr.3 == 0.0);
            let target_area = tr.2 * tr.3;
            let ratio = if !conn {
                0.0
            } else if target_area > 0.0 {
                ((iw * ih) / target_area).clamp(0.0, 1.0)
            } else if is_intersecting {
                1.0
            } else {
                0.0
            };

            if *last != Some(is_intersecting) {
                if let Some(entry) = create_intersection_entry(
                    scope,
                    *nid,
                    root_bounds,
                    tr,
                    (ix0, iy0, iw, ih),
                    is_intersecting,
                    ratio,
                ) {
                    entries.push(entry);
                }
                if let Some(reg_io) = reg
                    .0
                    .borrow_mut()
                    .intersection_observers
                    .iter_mut()
                    .find(|o| o.id == io.id)
                    && let Some(slot) = reg_io.targets.get_mut(idx)
                {
                    slot.1 = Some(is_intersecting);
                }
            }
        }
        if !entries.is_empty()
            && let Some(cb_v) = get_private_val(scope, io_obj, "__io_cb__")
            && let Ok(cb) = v8::Local::<v8::Function>::try_from(cb_v)
        {
            let arr = v8::Array::new(scope, entries.len() as i32);
            for (i, e) in entries.into_iter().enumerate() {
                let _ = arr.set_index(scope, i as u32, e.into());
            }
            let _ = cb.call(scope, io_obj.into(), &[arr.into(), io_obj.into()]);
        }
    }
}

// Keep unused imports silent if any
#[allow(dead_code)]
fn _unused_guard() {
    let _ = set_obj_prop;
}
