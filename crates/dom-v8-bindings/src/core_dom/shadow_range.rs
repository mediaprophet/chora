//! W3C DOM `ShadowRoot`, `DOMImplementation`, `AbstractRange`, `Range`, `NodeFilter`,
//! `NodeIterator`, `TreeWalker`, and `DOMException` (`ATP-9B-5`).

use browser_abi::dom::NodeId;
use dom_core::{DocumentTree, DomNode, NodeKind};

use crate::bridge::{TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    DomWrapperKind, dom_exception_code, get_obj_prop, get_private_bool, get_private_str,
    get_private_u32, get_private_u64, get_private_val, get_runtime, illegal_constructor_callback,
    next_object_id, set_const_u32, set_private_bool, set_private_str, set_private_u32,
    set_private_u64, set_private_val, set_proto_accessor, set_proto_accessor_rw, set_proto_method,
    stamp_wrapper, take_core_lifecycle, throw_dom_exception, throw_type_error, to_rust_string,
    unwrap_node_id, v8_str,
};
use crate::core_dom::dom_tree::{
    DomAuxState, DomAuxStateHandle, get_or_create_node_wrapper, serialize_inner_html,
    set_inner_html_on_node, wrap_node_object,
};
use crate::core_webidl;

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    // DOMException
    let exc_tmpl = v8::FunctionTemplate::new(scope, dom_exception_constructor_callback);
    exc_tmpl.set_class_name(v8_str(scope, "DOMException"));
    let exc_proto = exc_tmpl.prototype_template(scope);
    for (name, code) in [
        ("INDEX_SIZE_ERR", 1u32),
        ("HIERARCHY_REQUEST_ERR", 3),
        ("WRONG_DOCUMENT_ERR", 4),
        ("INVALID_CHARACTER_ERR", 5),
        ("NO_MODIFICATION_ALLOWED_ERR", 7),
        ("NOT_FOUND_ERR", 8),
        ("NOT_SUPPORTED_ERR", 9),
        ("INVALID_STATE_ERR", 11),
        ("SYNTAX_ERR", 12),
        ("INVALID_MODIFICATION_ERR", 13),
        ("NAMESPACE_ERR", 14),
        ("INVALID_ACCESS_ERR", 15),
        ("TYPE_MISMATCH_ERR", 17),
        ("SECURITY_ERR", 18),
        ("NETWORK_ERR", 19),
        ("ABORT_ERR", 20),
        ("DATA_CLONE_ERR", 25),
    ] {
        set_const_u32(scope, exc_tmpl, exc_proto, name, code);
    }
    set_proto_accessor(scope, exc_proto, "name", dom_exception_get_name);
    set_proto_accessor(scope, exc_proto, "message", dom_exception_get_message);
    set_proto_accessor(scope, exc_proto, "code", dom_exception_get_code);
    reg.register(scope, "DOMException", exc_tmpl);

    // ShadowRoot : DocumentFragment
    let sr_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    sr_tmpl.set_class_name(v8_str(scope, "ShadowRoot"));
    let sr_proto = sr_tmpl.prototype_template(scope);
    set_proto_accessor(scope, sr_proto, "mode", shadow_root_get_mode);
    set_proto_accessor(
        scope,
        sr_proto,
        "delegatesFocus",
        shadow_root_get_delegates_focus,
    );
    set_proto_accessor(
        scope,
        sr_proto,
        "slotAssignment",
        shadow_root_get_slot_assignment,
    );
    set_proto_accessor(scope, sr_proto, "host", shadow_root_get_host);
    set_proto_accessor_rw(
        scope,
        sr_proto,
        "innerHTML",
        shadow_root_get_inner_html,
        shadow_root_set_inner_html,
    );
    reg.register(scope, "ShadowRoot", sr_tmpl);

    // DOMImplementation
    let di_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    di_tmpl.set_class_name(v8_str(scope, "DOMImplementation"));
    let di_proto = di_tmpl.prototype_template(scope);
    set_proto_method(
        scope,
        di_proto,
        "createDocumentType",
        dom_impl_create_document_type,
    );
    set_proto_method(
        scope,
        di_proto,
        "createHTMLDocument",
        dom_impl_create_html_document,
    );
    reg.register(scope, "DOMImplementation", di_tmpl);

    // AbstractRange
    let ar_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ar_tmpl.set_class_name(v8_str(scope, "AbstractRange"));
    let ar_proto = ar_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ar_proto, "startContainer", range_get_start_container);
    set_proto_accessor(scope, ar_proto, "startOffset", range_get_start_offset);
    set_proto_accessor(scope, ar_proto, "endContainer", range_get_end_container);
    set_proto_accessor(scope, ar_proto, "endOffset", range_get_end_offset);
    set_proto_accessor(scope, ar_proto, "collapsed", range_get_collapsed);
    reg.register(scope, "AbstractRange", ar_tmpl);

    // Range : AbstractRange
    let range_tmpl = v8::FunctionTemplate::new(scope, range_constructor_callback);
    range_tmpl.set_class_name(v8_str(scope, "Range"));
    let range_proto = range_tmpl.prototype_template(scope);
    set_const_u32(scope, range_tmpl, range_proto, "START_TO_START", 0);
    set_const_u32(scope, range_tmpl, range_proto, "START_TO_END", 1);
    set_const_u32(scope, range_tmpl, range_proto, "END_TO_END", 2);
    set_const_u32(scope, range_tmpl, range_proto, "END_TO_START", 3);
    set_proto_accessor(
        scope,
        range_proto,
        "commonAncestorContainer",
        range_get_common_ancestor,
    );
    set_proto_method(scope, range_proto, "setStart", range_set_start);
    set_proto_method(scope, range_proto, "setEnd", range_set_end);
    set_proto_method(scope, range_proto, "setStartBefore", range_set_start_before);
    set_proto_method(scope, range_proto, "setStartAfter", range_set_start_after);
    set_proto_method(scope, range_proto, "setEndBefore", range_set_end_before);
    set_proto_method(scope, range_proto, "setEndAfter", range_set_end_after);
    set_proto_method(scope, range_proto, "collapse", range_collapse);
    set_proto_method(scope, range_proto, "selectNode", range_select_node);
    set_proto_method(
        scope,
        range_proto,
        "selectNodeContents",
        range_select_node_contents,
    );
    set_proto_method(
        scope,
        range_proto,
        "compareBoundaryPoints",
        range_compare_boundary_points,
    );
    set_proto_method(scope, range_proto, "deleteContents", range_delete_contents);
    set_proto_method(
        scope,
        range_proto,
        "extractContents",
        range_extract_contents,
    );
    set_proto_method(scope, range_proto, "cloneContents", range_clone_contents);
    set_proto_method(scope, range_proto, "insertNode", range_insert_node);
    set_proto_method(
        scope,
        range_proto,
        "surroundContents",
        range_surround_contents,
    );
    set_proto_method(scope, range_proto, "cloneRange", range_clone_range);
    set_proto_method(scope, range_proto, "detach", range_detach);
    set_proto_method(scope, range_proto, "toString", range_to_string);
    reg.register(scope, "Range", range_tmpl);

    // NodeIterator
    let ni_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ni_tmpl.set_class_name(v8_str(scope, "NodeIterator"));
    let ni_proto = ni_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ni_proto, "root", trav_get_root);
    set_proto_accessor(scope, ni_proto, "referenceNode", ni_get_reference_node);
    set_proto_accessor(
        scope,
        ni_proto,
        "pointerBeforeReferenceNode",
        ni_get_pointer_before,
    );
    set_proto_accessor(scope, ni_proto, "whatToShow", trav_get_what_to_show);
    set_proto_accessor(scope, ni_proto, "filter", trav_get_filter);
    set_proto_method(scope, ni_proto, "nextNode", ni_next_node);
    set_proto_method(scope, ni_proto, "previousNode", ni_previous_node);
    set_proto_method(scope, ni_proto, "detach", ni_detach);
    reg.register(scope, "NodeIterator", ni_tmpl);

    // TreeWalker
    let tw_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    tw_tmpl.set_class_name(v8_str(scope, "TreeWalker"));
    let tw_proto = tw_tmpl.prototype_template(scope);
    set_proto_accessor(scope, tw_proto, "root", trav_get_root);
    set_proto_accessor(scope, tw_proto, "whatToShow", trav_get_what_to_show);
    set_proto_accessor(scope, tw_proto, "filter", trav_get_filter);
    set_proto_accessor_rw(
        scope,
        tw_proto,
        "currentNode",
        tw_get_current_node,
        tw_set_current_node,
    );
    set_proto_method(scope, tw_proto, "parentNode", tw_parent_node);
    set_proto_method(scope, tw_proto, "firstChild", tw_first_child);
    set_proto_method(scope, tw_proto, "lastChild", tw_last_child);
    set_proto_method(scope, tw_proto, "previousSibling", tw_previous_sibling);
    set_proto_method(scope, tw_proto, "nextSibling", tw_next_sibling);
    set_proto_method(scope, tw_proto, "previousNode", tw_previous_node);
    set_proto_method(scope, tw_proto, "nextNode", tw_next_node);
    reg.register(scope, "TreeWalker", tw_tmpl);
}

pub fn wire_inheritance(scope: &mut v8::PinScope<'_, '_>, reg: &TemplateRegistry) {
    reg.inherit(scope, "ShadowRoot", "DocumentFragment");
    reg.inherit(scope, "Range", "AbstractRange");
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "DOMException",
        "ShadowRoot",
        "DOMImplementation",
        "AbstractRange",
        "Range",
        "NodeIterator",
        "TreeWalker",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }

    // Make `DOMException.prototype` inherit from `Error.prototype` so `e instanceof Error` is true.
    let err_k = v8_str(scope, "Error");
    let exc_k = v8_str(scope, "DOMException");
    if let (Some(err_v), Some(exc_v)) = (
        global.get(scope, err_k.into()),
        global.get(scope, exc_k.into()),
    ) && let (Ok(err_obj), Ok(exc_obj)) = (
        v8::Local::<v8::Object>::try_from(err_v),
        v8::Local::<v8::Object>::try_from(exc_v),
    ) {
        let pk = v8_str(scope, "prototype");
        if let (Some(err_proto), Some(exc_proto_v)) =
            (err_obj.get(scope, pk.into()), exc_obj.get(scope, pk.into()))
            && let Ok(exc_proto) = v8::Local::<v8::Object>::try_from(exc_proto_v)
        {
            let _ = exc_proto.set_prototype(scope, err_proto);
        }
    }

    // NodeFilter namespace object
    let nf = v8::Object::new(scope);
    for (k, v) in [
        ("FILTER_ACCEPT", 1u32),
        ("FILTER_REJECT", 2),
        ("FILTER_SKIP", 3),
        ("SHOW_ALL", 0xFFFF_FFFF),
        ("SHOW_ELEMENT", 0x1),
        ("SHOW_ATTRIBUTE", 0x2),
        ("SHOW_TEXT", 0x4),
        ("SHOW_CDATA_SECTION", 0x8),
        ("SHOW_PROCESSING_INSTRUCTION", 0x40),
        ("SHOW_COMMENT", 0x80),
        ("SHOW_DOCUMENT", 0x100),
        ("SHOW_DOCUMENT_TYPE", 0x200),
        ("SHOW_DOCUMENT_FRAGMENT", 0x400),
    ] {
        let ks = v8_str(scope, k);
        let vv = v8::Integer::new_from_unsigned(scope, v);
        let _ = nf.set(scope, ks.into(), vv.into());
    }
    let nf_k = v8_str(scope, "NodeFilter");
    let _ = global.set(scope, nf_k.into(), nf.into());
}

// --- DOMException ---

fn dom_exception_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let message = if args.length() >= 1 && !args.get(0).is_undefined() {
        to_rust_string(scope, args.get(0))
    } else {
        String::new()
    };
    let name = if args.length() >= 2 && !args.get(1).is_undefined() {
        to_rust_string(scope, args.get(1))
    } else {
        "Error".to_string()
    };
    let code = dom_exception_code(&name);
    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::DOMExceptionState {
        gc_slot_id: id,
        name: name.clone(),
        message: message.clone(),
        code,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::DOM_EXCEPTION_GC_TAG }, core_webidl::DOMExceptionWrapper>(
        scope,
        this,
        core_webidl::DOMExceptionWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, this, DomWrapperKind::DomException, id);
    set_private_str(scope, this, "__dom_exc_name__", &name);
    set_private_str(scope, this, "__dom_exc_msg__", &message);
    set_private_u32(scope, this, "__dom_exc_code__", u32::from(code));
    rv.set(this.into());
}

fn dom_exception_get_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_private_str(scope, args.this(), "__dom_exc_name__")
        .unwrap_or_else(|| "Error".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn dom_exception_get_message(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_private_str(scope, args.this(), "__dom_exc_msg__").unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn dom_exception_get_code(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let c = get_private_u32(scope, args.this(), "__dom_exc_code__").unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, c).into());
}

// --- ShadowRoot ---

fn shadow_root_get_mode(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let mode = aux
        .0
        .borrow()
        .shadow_roots
        .get(&sr_id)
        .map(|m| m.mode.clone())
        .unwrap_or_else(|| "open".to_string());
    rv.set(v8_str(scope, &mode).into());
}

fn shadow_root_get_delegates_focus(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let df = aux
        .0
        .borrow()
        .shadow_roots
        .get(&sr_id)
        .is_some_and(|m| m.delegates_focus);
    rv.set(v8::Boolean::new(scope, df).into());
}

fn shadow_root_get_slot_assignment(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let sa = aux
        .0
        .borrow()
        .shadow_roots
        .get(&sr_id)
        .map(|m| m.slot_assignment.clone())
        .unwrap_or_else(|| "named".to_string());
    rv.set(v8_str(scope, &sa).into());
}

fn shadow_root_get_host(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let host_id = aux.0.borrow().shadow_roots.get(&sr_id).map(|m| m.host);
    if let Some(hid) = host_id
        && let Some(obj) = get_or_create_node_wrapper(scope, hid)
    {
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn shadow_root_get_inner_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut out = String::new();
    serialize_inner_html(&rt.0.borrow().dom, sr_id, &mut out);
    rv.set(v8_str(scope, &out).into());
}

fn shadow_root_set_inner_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(sr_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let html = to_rust_string(scope, args.get(0));
    set_inner_html_on_node(scope, sr_id, &html);
}

// --- DOMImplementation ---

pub fn create_dom_implementation<'s>(
    scope: &mut v8::PinScope<'s, '_>,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "DOMImplementation")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::DOMImplementationState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::DOM_IMPLEMENTATION_GC_TAG },
        core_webidl::DOMImplementationWrapper,
    >(
        scope,
        obj,
        core_webidl::DOMImplementationWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    Some(obj)
}

fn dom_impl_create_document_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 3 {
        throw_type_error(scope, "createDocumentType requires 3 arguments.");
        return;
    }
    let qname = to_rust_string(scope, args.get(0));
    if qname.is_empty() || qname.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(scope, "InvalidCharacterError", "Invalid qualified name.");
        return;
    }
    let public_id = to_rust_string(scope, args.get(1));
    let system_id = to_rust_string(scope, args.get(2));
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid =
        rt.0.borrow_mut()
            .dom
            .create_doctype(&qname, &public_id, &system_id);
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn dom_impl_create_html_document(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let title = if args.length() >= 1 && !args.get(0).is_undefined() {
        Some(to_rust_string(scope, args.get(0)))
    } else {
        None
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let doc_id = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().document_nodes.insert(doc_id);
    if let Some(ref t) = title {
        aux.0.borrow_mut().document_titles.insert(doc_id, t.clone());
    }
    {
        let mut r = rt.0.borrow_mut();
        r.dom
            .heap_mut()
            .insert_node(DomNode::new(doc_id, NodeKind::Document));
        let dt = r.dom.create_doctype("html", "", "");
        let html = r.dom.create_element("html", None);
        let head = r.dom.create_element("head", None);
        let body = r.dom.create_element("body", None);
        let _ = r.dom.append_child(doc_id, dt);
        let _ = r.dom.append_child(doc_id, html);
        let _ = r.dom.append_child(html, head);
        if let Some(t) = title {
            let title_el = r.dom.create_element("title", None);
            let txt = r.dom.create_text(&t);
            let _ = r.dom.append_child(title_el, txt);
            let _ = r.dom.append_child(head, title_el);
        }
        let _ = r.dom.append_child(html, body);
    }
    if let Some(obj) = get_or_create_node_wrapper(scope, doc_id) {
        rv.set(obj.into());
    }
}

// --- Range ---

fn create_range_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    start_node: NodeId,
    start_offset: u32,
    end_node: NodeId,
    end_offset: u32,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "Range")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    init_range_instance(scope, obj, start_node, start_offset, end_node, end_offset);
    Some(obj)
}

fn init_range_instance(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    start_node: NodeId,
    start_offset: u32,
    end_node: NodeId,
    end_offset: u32,
) {
    let id = next_object_id();
    let mut s = core_webidl::RangeState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::RANGE_GC_TAG }, core_webidl::RangeWrapper>(
        scope,
        obj,
        core_webidl::RangeWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, obj, DomWrapperKind::Range, id);
    set_private_u64(scope, obj, "__rng_start_node__", start_node.0);
    set_private_u32(scope, obj, "__rng_start_off__", start_offset);
    set_private_u64(scope, obj, "__rng_end_node__", end_node.0);
    set_private_u32(scope, obj, "__rng_end_off__", end_offset);
}

pub fn doc_create_range(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let root_id = rt.0.borrow().dom.root_node_id();
    if let Some(obj) = create_range_object(scope, root_id, 0, root_id, 0) {
        rv.set(obj.into());
    }
}

fn range_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let root_id = rt.0.borrow().dom.root_node_id();
    let this = args.this();
    init_range_instance(scope, this, root_id, 0, root_id, 0);
    rv.set(this.into());
}

fn read_range_endpoints(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<(NodeId, u32, NodeId, u32)> {
    let sn = NodeId(get_private_u64(scope, obj, "__rng_start_node__")?);
    let so = get_private_u32(scope, obj, "__rng_start_off__")?;
    let en = NodeId(get_private_u64(scope, obj, "__rng_end_node__")?);
    let eo = get_private_u32(scope, obj, "__rng_end_off__")?;
    Some((sn, so, en, eo))
}

fn node_max_offset(dom: &DocumentTree, nid: NodeId) -> u32 {
    match dom.node(nid).map(|n| &n.kind) {
        Some(NodeKind::Text(s)) | Some(NodeKind::Comment(s)) => s.encode_utf16().count() as u32,
        Some(_) => dom.children(nid).len() as u32,
        None => 0,
    }
}

fn ancestors_list(dom: &DocumentTree, mut nid: NodeId) -> Vec<NodeId> {
    let mut v = Vec::new();
    let mut depth = 0usize;
    while depth < 65_536 {
        v.push(nid);
        let Some(p) = dom.parent(nid) else {
            break;
        };
        nid = p;
        depth += 1;
    }
    v.reverse();
    v
}

fn common_ancestor(dom: &DocumentTree, a: NodeId, b: NodeId) -> Option<NodeId> {
    let aa = ancestors_list(dom, a);
    let bb = ancestors_list(dom, b);
    let mut common = None;
    for (x, y) in aa.iter().zip(bb.iter()) {
        if x == y {
            common = Some(*x);
        } else {
            break;
        }
    }
    common
}

fn compare_positions(dom: &DocumentTree, n1: NodeId, o1: u32, n2: NodeId, o2: u32) -> i32 {
    if n1 == n2 {
        return match o1.cmp(&o2) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
    }
    let a1 = ancestors_list(dom, n1);
    let a2 = ancestors_list(dom, n2);
    let mut i = 0;
    while i < a1.len() && i < a2.len() && a1[i] == a2[i] {
        i += 1;
    }
    if i == a1.len() {
        // n1 is an ancestor of n2: child `a2[i]` sits at index `idx` inside `n1`.
        let child_idx = dom
            .children(n1)
            .iter()
            .position(|&c| c == a2[i])
            .unwrap_or(0) as u32;
        return if o1 <= child_idx { -1 } else { 1 };
    }
    if i == a2.len() {
        let child_idx = dom
            .children(n2)
            .iter()
            .position(|&c| c == a1[i])
            .unwrap_or(0) as u32;
        return if child_idx < o2 { -1 } else { 1 };
    }
    if i == 0 {
        return 0;
    }
    let parent = a1[i - 1];
    let p1 = dom.children(parent).iter().position(|&c| c == a1[i]);
    let p2 = dom.children(parent).iter().position(|&c| c == a2[i]);
    match p1.cmp(&p2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn range_get_start_container(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((sn, _, _, _)) = read_range_endpoints(scope, args.this())
        && let Some(obj) = get_or_create_node_wrapper(scope, sn)
    {
        rv.set(obj.into());
    }
}

fn range_get_start_offset(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((_, so, _, _)) = read_range_endpoints(scope, args.this()) {
        rv.set(v8::Integer::new_from_unsigned(scope, so).into());
    }
}

fn range_get_end_container(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((_, _, en, _)) = read_range_endpoints(scope, args.this())
        && let Some(obj) = get_or_create_node_wrapper(scope, en)
    {
        rv.set(obj.into());
    }
}

fn range_get_end_offset(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((_, _, _, eo)) = read_range_endpoints(scope, args.this()) {
        rv.set(v8::Integer::new_from_unsigned(scope, eo).into());
    }
}

fn range_get_collapsed(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let collapsed = read_range_endpoints(scope, args.this())
        .is_some_and(|(sn, so, en, eo)| sn == en && so == eo);
    rv.set(v8::Boolean::new(scope, collapsed).into());
}

fn range_get_common_ancestor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((sn, _, en, _)) = read_range_endpoints(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let ca = common_ancestor(&rt.0.borrow().dom, sn, en).unwrap_or(sn);
    if let Some(obj) = get_or_create_node_wrapper(scope, ca) {
        rv.set(obj.into());
    }
}

fn range_set_start(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(node_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let Some(nid) = unwrap_node_id(scope, node_obj) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let offset = args.get(1).uint32_value(scope).unwrap_or(0);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let max_off = node_max_offset(&rt.0.borrow().dom, nid);
    if offset > max_off {
        throw_dom_exception(scope, "IndexSizeError", "Offset exceeds node length.");
        return;
    }
    let this = args.this();
    set_private_u64(scope, this, "__rng_start_node__", nid.0);
    set_private_u32(scope, this, "__rng_start_off__", offset);
    if let Some((_, _, en, eo)) = read_range_endpoints(scope, this)
        && compare_positions(&rt.0.borrow().dom, nid, offset, en, eo) > 0
    {
        set_private_u64(scope, this, "__rng_end_node__", nid.0);
        set_private_u32(scope, this, "__rng_end_off__", offset);
    }
}

fn range_set_end(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(node_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let Some(nid) = unwrap_node_id(scope, node_obj) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let offset = args.get(1).uint32_value(scope).unwrap_or(0);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let max_off = node_max_offset(&rt.0.borrow().dom, nid);
    if offset > max_off {
        throw_dom_exception(scope, "IndexSizeError", "Offset exceeds node length.");
        return;
    }
    let this = args.this();
    set_private_u64(scope, this, "__rng_end_node__", nid.0);
    set_private_u32(scope, this, "__rng_end_off__", offset);
    if let Some((sn, so, _, _)) = read_range_endpoints(scope, this)
        && compare_positions(&rt.0.borrow().dom, sn, so, nid, offset) > 0
    {
        set_private_u64(scope, this, "__rng_start_node__", nid.0);
        set_private_u32(scope, this, "__rng_start_off__", offset);
    }
}

fn node_index_in_parent(dom: &DocumentTree, nid: NodeId) -> Option<(NodeId, u32)> {
    let p = dom.parent(nid)?;
    let idx = dom.children(p).iter().position(|&c| c == nid)? as u32;
    Some((p, idx))
}

fn range_set_start_before(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let Some((p, idx)) = node_index_in_parent(&rt.0.borrow().dom, nid) else {
        throw_dom_exception(scope, "InvalidNodeTypeError", "Node has no parent.");
        return;
    };
    set_private_u64(scope, args.this(), "__rng_start_node__", p.0);
    set_private_u32(scope, args.this(), "__rng_start_off__", idx);
}

fn range_set_start_after(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let Some((p, idx)) = node_index_in_parent(&rt.0.borrow().dom, nid) else {
        throw_dom_exception(scope, "InvalidNodeTypeError", "Node has no parent.");
        return;
    };
    set_private_u64(scope, args.this(), "__rng_start_node__", p.0);
    set_private_u32(scope, args.this(), "__rng_start_off__", idx + 1);
}

fn range_set_end_before(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let Some((p, idx)) = node_index_in_parent(&rt.0.borrow().dom, nid) else {
        throw_dom_exception(scope, "InvalidNodeTypeError", "Node has no parent.");
        return;
    };
    set_private_u64(scope, args.this(), "__rng_end_node__", p.0);
    set_private_u32(scope, args.this(), "__rng_end_off__", idx);
}

fn range_set_end_after(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let Some((p, idx)) = node_index_in_parent(&rt.0.borrow().dom, nid) else {
        throw_dom_exception(scope, "InvalidNodeTypeError", "Node has no parent.");
        return;
    };
    set_private_u64(scope, args.this(), "__rng_end_node__", p.0);
    set_private_u32(scope, args.this(), "__rng_end_off__", idx + 1);
}

fn range_collapse(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let to_start = args.get(0).boolean_value(scope);
    let this = args.this();
    let Some((sn, so, en, eo)) = read_range_endpoints(scope, this) else {
        return;
    };
    if to_start {
        set_private_u64(scope, this, "__rng_end_node__", sn.0);
        set_private_u32(scope, this, "__rng_end_off__", so);
    } else {
        set_private_u64(scope, this, "__rng_start_node__", en.0);
        set_private_u32(scope, this, "__rng_start_off__", eo);
    }
}

fn range_select_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let Some((p, idx)) = node_index_in_parent(&rt.0.borrow().dom, nid) else {
        throw_dom_exception(scope, "InvalidNodeTypeError", "Node has no parent.");
        return;
    };
    let this = args.this();
    set_private_u64(scope, this, "__rng_start_node__", p.0);
    set_private_u32(scope, this, "__rng_start_off__", idx);
    set_private_u64(scope, this, "__rng_end_node__", p.0);
    set_private_u32(scope, this, "__rng_end_off__", idx + 1);
}

fn range_select_node_contents(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let max_off = node_max_offset(&rt.0.borrow().dom, nid);
    let this = args.this();
    set_private_u64(scope, this, "__rng_start_node__", nid.0);
    set_private_u32(scope, this, "__rng_start_off__", 0);
    set_private_u64(scope, this, "__rng_end_node__", nid.0);
    set_private_u32(scope, this, "__rng_end_off__", max_off);
}

fn range_compare_boundary_points(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let how = args.get(0).uint32_value(scope).unwrap_or(0);
    if how > 3 {
        throw_dom_exception(scope, "NotSupportedError", "Invalid comparison mode.");
        return;
    }
    let Ok(other) = v8::Local::<v8::Object>::try_from(args.get(1)) else {
        throw_type_error(scope, "Parameter 2 is not of type 'Range'.");
        return;
    };
    let (Some((s1, so1, e1, eo1)), Some((s2, so2, e2, eo2))) = (
        read_range_endpoints(scope, args.this()),
        read_range_endpoints(scope, other),
    ) else {
        return;
    };
    let (n1, o1, n2, o2) = match how {
        0 => (s1, so1, s2, so2), // START_TO_START
        1 => (s1, so1, e2, eo2), // START_TO_END
        2 => (e1, eo1, e2, eo2), // END_TO_END
        _ => (e1, eo1, s2, so2), // END_TO_START
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let res = compare_positions(&rt.0.borrow().dom, n1, o1, n2, o2);
    rv.set(v8::Integer::new(scope, res).into());
}

fn new_empty_fragment(
    scope: &mut v8::PinScope<'_, '_>,
    rt: &crate::bridge::RealmRuntimeHandle,
) -> NodeId {
    let aux = DomAuxStateHandle::ensure(scope);
    let frag_id = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().fragment_nodes.insert(frag_id);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(frag_id, NodeKind::Document));
    frag_id
}

fn range_delete_contents(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let _ = execute_range_op(scope, args.this(), true, false);
}

fn range_extract_contents(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(frag) = execute_range_op(scope, args.this(), true, true)
        && let Some(obj) = get_or_create_node_wrapper(scope, frag)
    {
        rv.set(obj.into());
    }
}

fn range_clone_contents(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(frag) = execute_range_op(scope, args.this(), false, true)
        && let Some(obj) = get_or_create_node_wrapper(scope, frag)
    {
        rv.set(obj.into());
    }
}

fn execute_range_op(
    scope: &mut v8::PinScope<'_, '_>,
    range_obj: v8::Local<'_, v8::Object>,
    delete: bool,
    collect_frag: bool,
) -> Option<NodeId> {
    let (sn, so, en, eo) = read_range_endpoints(scope, range_obj)?;
    let rt = get_runtime(scope)?;
    let frag_opt = collect_frag.then(|| new_empty_fragment(scope, &rt));

    if sn == en {
        if so == eo {
            return frag_opt;
        }
        let kind_opt = rt.0.borrow().dom.node(sn).map(|n| n.kind.clone());
        match kind_opt {
            Some(NodeKind::Text(s)) => {
                let u16s: Vec<u16> = s.encode_utf16().collect();
                let start = (so as usize).min(u16s.len());
                let end = (eo as usize).min(u16s.len());
                let mid = String::from_utf16_lossy(&u16s[start..end]);
                if let Some(frag) = frag_opt {
                    let mut r = rt.0.borrow_mut();
                    let t = r.dom.create_text(&mid);
                    let _ = r.dom.append_child(frag, t);
                }
                if delete {
                    let mut updated = Vec::with_capacity(u16s.len() - (end - start));
                    updated.extend_from_slice(&u16s[..start]);
                    updated.extend_from_slice(&u16s[end..]);
                    let new_s = String::from_utf16_lossy(&updated);
                    rt.0.borrow_mut().dom.set_text(sn, &new_s);
                    set_private_u32(scope, range_obj, "__rng_end_off__", so);
                }
            }
            Some(_) => {
                let children = rt.0.borrow().dom.children(sn).to_vec();
                let start = (so as usize).min(children.len());
                let end = (eo as usize).min(children.len());
                let slice = children[start..end].to_vec();
                let mut r = rt.0.borrow_mut();
                for cid in slice {
                    if let Some(frag) = frag_opt {
                        if delete {
                            let _ = r.dom.append_child(frag, cid);
                        } else {
                            let cloned = r.dom.deep_clone(cid);
                            let _ = r.dom.append_child(frag, cloned);
                        }
                    } else if delete {
                        let _ = r.dom.remove_child(sn, cid);
                    }
                }
                if delete {
                    set_private_u32(scope, range_obj, "__rng_end_off__", so);
                }
            }
            None => {}
        }
        return frag_opt;
    }

    // Multi-container range: handle nodes under common ancestor.
    let ca = common_ancestor(&rt.0.borrow().dom, sn, en).unwrap_or(sn);
    let ca_children = rt.0.borrow().dom.children(ca).to_vec();
    let mut in_range = Vec::new();
    for cid in ca_children {
        let cmp_start = compare_positions(&rt.0.borrow().dom, sn, so, cid, 0);
        let cmp_end = compare_positions(&rt.0.borrow().dom, cid, 0, en, eo);
        if cmp_start <= 0 && cmp_end < 0 {
            in_range.push(cid);
        }
    }
    let mut r = rt.0.borrow_mut();
    for cid in in_range {
        if let Some(frag) = frag_opt {
            if delete {
                let _ = r.dom.append_child(frag, cid);
            } else {
                let cloned = r.dom.deep_clone(cid);
                let _ = r.dom.append_child(frag, cloned);
            }
        } else if delete {
            let _ = r.dom.remove_child(ca, cid);
        }
    }
    if delete {
        set_private_u64(scope, range_obj, "__rng_start_node__", ca.0);
        set_private_u32(scope, range_obj, "__rng_start_off__", 0);
        set_private_u64(scope, range_obj, "__rng_end_node__", ca.0);
        set_private_u32(scope, range_obj, "__rng_end_off__", 0);
    }
    frag_opt
}

fn range_insert_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some((sn, so, _, _)) = read_range_endpoints(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut r = rt.0.borrow_mut();
    let is_text = matches!(r.dom.node(sn).map(|n| &n.kind), Some(NodeKind::Text(_)));
    if is_text {
        let Some(parent) = r.dom.parent(sn) else {
            return;
        };
        let txt = r.dom.text_content(sn).unwrap_or("").to_string();
        let u16s: Vec<u16> = txt.encode_utf16().collect();
        let split = (so as usize).min(u16s.len());
        let left = String::from_utf16_lossy(&u16s[..split]);
        let right = String::from_utf16_lossy(&u16s[split..]);
        r.dom.set_text(sn, &left);
        let right_id = r.dom.create_text(&right);
        let next = r.dom.node(sn).and_then(|n| n.next_sibling);
        let _ = r.dom.insert_before(parent, right_id, next);
        let _ = r.dom.insert_before(parent, nid, Some(right_id));
    } else {
        let ref_child = r.dom.children(sn).get(so as usize).copied();
        let _ = r.dom.insert_before(sn, nid, ref_child);
    }
}

fn range_surround_contents(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(new_parent) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let this = args.this();
    let Some(frag) = execute_range_op(scope, this, true, true) else {
        return;
    };
    let Some((sn, so, _, _)) = read_range_endpoints(scope, this) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    {
        let mut r = rt.0.borrow_mut();
        let ref_child = r.dom.children(sn).get(so as usize).copied();
        let _ = r.dom.insert_before(sn, new_parent, ref_child);
        let frag_children = r.dom.children(frag).to_vec();
        for cid in frag_children {
            let _ = r.dom.append_child(new_parent, cid);
        }
    }
    set_private_u64(scope, this, "__rng_start_node__", sn.0);
    set_private_u32(scope, this, "__rng_start_off__", so);
    set_private_u64(scope, this, "__rng_end_node__", sn.0);
    set_private_u32(scope, this, "__rng_end_off__", so + 1);
}

fn range_clone_range(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some((sn, so, en, eo)) = read_range_endpoints(scope, args.this())
        && let Some(cloned) = create_range_object(scope, sn, so, en, eo)
    {
        rv.set(cloned.into());
    }
}

fn range_detach(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    // Per W3C DOM, Range.detach() is a no-op.
}

fn range_to_string(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((sn, so, en, eo)) = read_range_endpoints(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    if sn == en
        && let Some(NodeKind::Text(s)) = r.dom.node(sn).map(|n| &n.kind)
    {
        let u16s: Vec<u16> = s.encode_utf16().collect();
        let a = (so as usize).min(u16s.len());
        let b = (eo as usize).min(u16s.len());
        let sub = String::from_utf16_lossy(&u16s[a..b]);
        rv.set(v8_str(scope, &sub).into());
        return;
    }
    let Some(frag) = execute_range_op(scope, args.this(), false, true) else {
        return;
    };
    let mut out = String::new();
    let r = rt.0.borrow();
    fn collect_text(dom: &DocumentTree, nid: NodeId, out: &mut String) {
        if let Some(n) = dom.node(nid) {
            match &n.kind {
                NodeKind::Text(s) => out.push_str(s),
                _ => {
                    for &cid in &n.children_ids {
                        collect_text(dom, cid, out);
                    }
                }
            }
        }
    }
    collect_text(&r.dom, frag, &mut out);
    rv.set(v8_str(scope, &out).into());
}

// --- NodeIterator & TreeWalker ---

fn instantiate_traversal_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ctor_name: &str,
    root: v8::Local<'_, v8::Object>,
    what_to_show: u32,
    filter: v8::Local<'_, v8::Value>,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, ctor_name)?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let lc = take_core_lifecycle(scope);
    if ctor_name == "NodeIterator" {
        let mut s = core_webidl::NodeIteratorState {
            gc_slot_id: id,
            what_to_show,
            ..Default::default()
        };
        s.js_wrapper.reset(scope, Some(obj.into()));
        allocate_and_wrap::<{ core_webidl::NODE_ITERATOR_GC_TAG }, core_webidl::NodeIteratorWrapper>(
            scope,
            obj,
            core_webidl::NodeIteratorWrapper {
                inner: v8::cppgc::GcCell::new(s),
                lifecycle: lc,
            },
        );
    } else {
        let mut s = core_webidl::TreeWalkerState {
            gc_slot_id: id,
            what_to_show,
            ..Default::default()
        };
        s.js_wrapper.reset(scope, Some(obj.into()));
        allocate_and_wrap::<{ core_webidl::TREE_WALKER_GC_TAG }, core_webidl::TreeWalkerWrapper>(
            scope,
            obj,
            core_webidl::TreeWalkerWrapper {
                inner: v8::cppgc::GcCell::new(s),
                lifecycle: lc,
            },
        );
    }
    set_private_val(scope, obj, "__trav_root__", root.into());
    set_private_u32(scope, obj, "__trav_what__", what_to_show);
    set_private_val(scope, obj, "__trav_filter__", filter);
    Some(obj)
}

pub fn doc_create_node_iterator(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(root) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    if unwrap_node_id(scope, root).is_none() {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    }
    let what = if args.length() >= 2 && !args.get(1).is_undefined() {
        args.get(1).uint32_value(scope).unwrap_or(0xFFFF_FFFF)
    } else {
        0xFFFF_FFFF
    };
    let filter = if args.length() >= 3 && !args.get(2).is_undefined() {
        args.get(2)
    } else {
        v8::null(scope).into()
    };
    if let Some(obj) = instantiate_traversal_obj(scope, "NodeIterator", root, what, filter) {
        set_private_val(scope, obj, "__ni_ref__", root.into());
        set_private_bool(scope, obj, "__ni_before__", true);
        rv.set(obj.into());
    }
}

pub fn doc_create_tree_walker(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(root) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    if unwrap_node_id(scope, root).is_none() {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    }
    let what = if args.length() >= 2 && !args.get(1).is_undefined() {
        args.get(1).uint32_value(scope).unwrap_or(0xFFFF_FFFF)
    } else {
        0xFFFF_FFFF
    };
    let filter = if args.length() >= 3 && !args.get(2).is_undefined() {
        args.get(2)
    } else {
        v8::null(scope).into()
    };
    if let Some(obj) = instantiate_traversal_obj(scope, "TreeWalker", root, what, filter) {
        set_private_val(scope, obj, "__tw_cur__", root.into());
        rv.set(obj.into());
    }
}

fn trav_get_root(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__trav_root__") {
        rv.set(v);
    }
}

fn trav_get_what_to_show(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let w = get_private_u32(scope, args.this(), "__trav_what__").unwrap_or(0xFFFF_FFFF);
    rv.set(v8::Integer::new_from_unsigned(scope, w).into());
}

fn trav_get_filter(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__trav_filter__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn node_filter_bit(dom: &DocumentTree, aux: &DomAuxState, nid: NodeId) -> u32 {
    let Some(node) = dom.node(nid) else {
        return 0;
    };
    match &node.kind {
        NodeKind::Element(_) => 0x1,
        NodeKind::Text(_) => 0x4,
        NodeKind::Comment(_) => 0x80,
        NodeKind::Doctype { .. } => 0x200,
        NodeKind::Document => {
            if aux.is_fragment(nid) || aux.is_shadow_root(nid) {
                0x400
            } else {
                0x100
            }
        }
    }
}

fn accept_node(
    scope: &mut v8::PinScope<'_, '_>,
    trav_obj: v8::Local<'_, v8::Object>,
    nid: NodeId,
) -> u32 {
    let what = get_private_u32(scope, trav_obj, "__trav_what__").unwrap_or(0xFFFF_FFFF);
    let Some(rt) = get_runtime(scope) else {
        return 2;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let bit = node_filter_bit(&rt.0.borrow().dom, &aux.0.borrow(), nid);
    if (what & bit) == 0 {
        return 3; // FILTER_SKIP
    }
    let Some(filter_v) = get_private_val(scope, trav_obj, "__trav_filter__") else {
        return 1; // FILTER_ACCEPT
    };
    if filter_v.is_null() || filter_v.is_undefined() {
        return 1;
    }
    let Some(node_obj) = get_or_create_node_wrapper(scope, nid) else {
        return 2;
    };
    if let Ok(func) = v8::Local::<v8::Function>::try_from(filter_v) {
        return func
            .call(scope, v8::undefined(scope).into(), &[node_obj.into()])
            .and_then(|v| v.uint32_value(scope))
            .unwrap_or(2);
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(filter_v)
        && let Some(m_v) = get_obj_prop(scope, obj, "acceptNode")
        && let Ok(func) = v8::Local::<v8::Function>::try_from(m_v)
    {
        return func
            .call(scope, obj.into(), &[node_obj.into()])
            .and_then(|v| v.uint32_value(scope))
            .unwrap_or(2);
    }
    1
}

fn preorder_nodes(dom: &DocumentTree, root: NodeId, out: &mut Vec<NodeId>) {
    out.push(root);
    for &cid in dom.children(root) {
        preorder_nodes(dom, cid, out);
    }
}

fn ni_get_reference_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ni_ref__") {
        rv.set(v);
    }
}

fn ni_get_pointer_before(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__ni_before__").unwrap_or(true);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn ni_next_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(root_id) = get_private_val(scope, this, "__trav_root__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(ref_id) = get_private_val(scope, this, "__ni_ref__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let before = get_private_bool(scope, this, "__ni_before__").unwrap_or(true);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut nodes = Vec::new();
    preorder_nodes(&rt.0.borrow().dom, root_id, &mut nodes);
    let pos = nodes.iter().position(|&id| id == ref_id).unwrap_or(0);
    let start_idx = if before { pos } else { pos + 1 };
    for &cand in &nodes[start_idx..] {
        if accept_node(scope, this, cand) == 1
            && let Some(obj) = get_or_create_node_wrapper(scope, cand)
        {
            set_private_val(scope, this, "__ni_ref__", obj.into());
            set_private_bool(scope, this, "__ni_before__", false);
            rv.set(obj.into());
            return;
        }
    }
    rv.set(v8::null(scope).into());
}

fn ni_previous_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(root_id) = get_private_val(scope, this, "__trav_root__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let Some(ref_id) = get_private_val(scope, this, "__ni_ref__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        return;
    };
    let before = get_private_bool(scope, this, "__ni_before__").unwrap_or(true);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut nodes = Vec::new();
    preorder_nodes(&rt.0.borrow().dom, root_id, &mut nodes);
    let pos = nodes.iter().position(|&id| id == ref_id).unwrap_or(0);
    let end_idx = if before { pos } else { pos + 1 };
    for &cand in nodes[..end_idx].iter().rev() {
        if accept_node(scope, this, cand) == 1
            && let Some(obj) = get_or_create_node_wrapper(scope, cand)
        {
            set_private_val(scope, this, "__ni_ref__", obj.into());
            set_private_bool(scope, this, "__ni_before__", true);
            rv.set(obj.into());
            return;
        }
    }
    rv.set(v8::null(scope).into());
}

fn ni_detach(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

fn tw_get_current_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__tw_cur__") {
        rv.set(v);
    }
}

fn tw_set_current_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "currentNode must be a Node.");
        return;
    };
    if unwrap_node_id(scope, obj).is_none() {
        throw_type_error(scope, "currentNode must be a Node.");
        return;
    }
    set_private_val(scope, args.this(), "__tw_cur__", obj.into());
}

fn tw_ids(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Option<(NodeId, NodeId)> {
    let root_id = get_private_val(scope, this, "__trav_root__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))?;
    let cur_id = get_private_val(scope, this, "__tw_cur__")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .and_then(|o| unwrap_node_id(scope, o))?;
    Some((root_id, cur_id))
}

fn tw_parent_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((root_id, mut cur)) = tw_ids(scope, this) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    while cur != root_id {
        let parent = rt.0.borrow().dom.parent(cur);
        let Some(pid) = parent else { break };
        cur = pid;
        if accept_node(scope, this, cur) == 1
            && let Some(obj) = get_or_create_node_wrapper(scope, cur)
        {
            set_private_val(scope, this, "__tw_cur__", obj.into());
            rv.set(obj.into());
            return;
        }
    }
    rv.set(v8::null(scope).into());
}

fn tw_traverse_children(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    first: bool,
) -> Option<NodeId> {
    let rt = get_runtime(scope)?;
    let (_, cur) = tw_ids(scope, this)?;
    let mut node_opt = {
        let r = rt.0.borrow();
        let children = r.dom.children(cur);
        if first {
            children.first().copied()
        } else {
            children.last().copied()
        }
    };
    while let Some(node) = node_opt {
        let res = accept_node(scope, this, node);
        if res == 1 {
            return Some(node);
        }
        if res == 3 {
            let child = {
                let r = rt.0.borrow();
                let children = r.dom.children(node);
                if first {
                    children.first().copied()
                } else {
                    children.last().copied()
                }
            };
            if child.is_some() {
                node_opt = child;
                continue;
            }
        }
        let mut sibling_cand = Some(node);
        while let Some(s) = sibling_cand {
            let sib = {
                let r = rt.0.borrow();
                if first {
                    r.dom.node(s).and_then(|n| n.next_sibling)
                } else {
                    r.dom.node(s).and_then(|n| n.prev_sibling.get())
                }
            };
            if sib.is_some() {
                node_opt = sib;
                break;
            }
            let parent = rt.0.borrow().dom.parent(s);
            if parent.is_none() || parent == Some(cur) {
                return None;
            }
            sibling_cand = parent;
        }
    }
    None
}

fn tw_first_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(nid) = tw_traverse_children(scope, this, true)
        && let Some(obj) = get_or_create_node_wrapper(scope, nid)
    {
        set_private_val(scope, this, "__tw_cur__", obj.into());
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn tw_last_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(nid) = tw_traverse_children(scope, this, false)
        && let Some(obj) = get_or_create_node_wrapper(scope, nid)
    {
        set_private_val(scope, this, "__tw_cur__", obj.into());
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn tw_traverse_siblings(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    next: bool,
) -> Option<NodeId> {
    let rt = get_runtime(scope)?;
    let (root_id, mut node) = tw_ids(scope, this)?;
    if node == root_id {
        return None;
    }
    loop {
        let mut sibling = {
            let r = rt.0.borrow();
            if next {
                r.dom.node(node).and_then(|n| n.next_sibling)
            } else {
                r.dom.node(node).and_then(|n| n.prev_sibling.get())
            }
        };
        while let Some(sib) = sibling {
            node = sib;
            let res = accept_node(scope, this, node);
            if res == 1 {
                return Some(node);
            }
            let child = {
                let r = rt.0.borrow();
                let ch = r.dom.children(node);
                if next {
                    ch.first().copied()
                } else {
                    ch.last().copied()
                }
            };
            if res == 2 || child.is_none() {
                sibling = {
                    let r = rt.0.borrow();
                    if next {
                        r.dom.node(node).and_then(|n| n.next_sibling)
                    } else {
                        r.dom.node(node).and_then(|n| n.prev_sibling.get())
                    }
                };
            } else {
                sibling = child;
            }
        }
        let parent = rt.0.borrow().dom.parent(node)?;
        if parent == root_id {
            return None;
        }
        if accept_node(scope, this, parent) == 1 {
            return None;
        }
        node = parent;
    }
}

fn tw_next_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(nid) = tw_traverse_siblings(scope, this, true)
        && let Some(obj) = get_or_create_node_wrapper(scope, nid)
    {
        set_private_val(scope, this, "__tw_cur__", obj.into());
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn tw_previous_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(nid) = tw_traverse_siblings(scope, this, false)
        && let Some(obj) = get_or_create_node_wrapper(scope, nid)
    {
        set_private_val(scope, this, "__tw_cur__", obj.into());
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn tw_next_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((root_id, cur_id)) = tw_ids(scope, this) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut nodes = Vec::new();
    preorder_nodes(&rt.0.borrow().dom, root_id, &mut nodes);
    let pos = nodes.iter().position(|&id| id == cur_id).unwrap_or(0);
    let mut i = pos + 1;
    while i < nodes.len() {
        let cand = nodes[i];
        let res = accept_node(scope, this, cand);
        if res == 1
            && let Some(obj) = get_or_create_node_wrapper(scope, cand)
        {
            set_private_val(scope, this, "__tw_cur__", obj.into());
            rv.set(obj.into());
            return;
        }
        if res == 2 {
            // FILTER_REJECT skips subtree
            let sub_count = {
                let mut sub = Vec::new();
                preorder_nodes(&rt.0.borrow().dom, cand, &mut sub);
                sub.len()
            };
            i += sub_count.max(1);
        } else {
            i += 1;
        }
    }
    rv.set(v8::null(scope).into());
}

fn tw_previous_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((root_id, cur_id)) = tw_ids(scope, this) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut nodes = Vec::new();
    preorder_nodes(&rt.0.borrow().dom, root_id, &mut nodes);
    let pos = nodes.iter().position(|&id| id == cur_id).unwrap_or(0);
    for &cand in nodes[..pos].iter().rev() {
        if accept_node(scope, this, cand) == 1
            && let Some(obj) = get_or_create_node_wrapper(scope, cand)
        {
            set_private_val(scope, this, "__tw_cur__", obj.into());
            rv.set(obj.into());
            return;
        }
    }
    rv.set(v8::null(scope).into());
}

// Unused helper guard for clippy
#[allow(dead_code)]
fn _keep_wrap_node_object_in_scope() {
    let _ = wrap_node_object;
}
