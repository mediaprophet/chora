//! W3C DOM Nodes, `Node`, `DocumentFragment`, `CharacterData`, `Text`, `Comment`, `DocumentType`,
//! `Attr`, `NamedNodeMap`, `DOMTokenList`, `NodeList`, `HTMLCollection`, `Element`, `HTMLElement`,
//! `HTMLTemplateElement`, `HTMLSlotElement`, `Document`, `DOMRectReadOnly`, and `DOMRect`
//! (`ATP-9B-3` & `ATP-9B-4`).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use browser_abi::dom::NodeId;
use css_layout_bridge::layout_and_paint_document;
use css_selectors::{
    MatchContext, closest, matches, parse_selector_list, query_selector, query_selector_all,
    query_selector_all_document, query_selector_document,
};
use dom_core::tree::{HTML_NAMESPACE, QuirksMode};
use dom_core::{DocumentTree, DomAttribute, DomNode, ElementData, NodeKind, parse_html_fragment};

use crate::bridge::{TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    DomWrapperKind, get_private_str, get_private_u32, get_private_u64, get_private_val,
    get_runtime, illegal_constructor_callback, next_object_id, set_const_u32, set_private_str,
    set_private_val, set_proto_accessor, set_proto_accessor_rw, set_proto_method, stamp_wrapper,
    take_core_lifecycle, throw_dom_exception, throw_type_error, to_rust_string, unwrap_element_id,
    unwrap_node_id, v8_str, verify_wrapper_kind,
};
use crate::core_webidl;

/// Metadata for an attached `ShadowRoot`.
#[derive(Clone, Debug)]
pub struct ShadowRootMeta {
    pub host: NodeId,
    pub mode: String, // "open" | "closed"
    pub delegates_focus: bool,
    pub slot_assignment: String, // "named" | "manual"
}

/// Auxiliary DOM metadata stored safely in `v8::Isolate::set_slot::<DomAuxStateHandle>`.
#[derive(Default)]
pub struct DomAuxState {
    pub next_aux_node_id: u64,
    pub fragment_nodes: BTreeSet<NodeId>,
    pub shadow_roots: BTreeMap<NodeId, ShadowRootMeta>,
    pub element_shadows: BTreeMap<NodeId, NodeId>,
    pub document_nodes: BTreeSet<NodeId>,
    pub document_titles: BTreeMap<NodeId, String>,
    pub attr_owners: BTreeMap<NodeId, (Option<NodeId>, String, Option<String>)>,
}

impl DomAuxState {
    pub fn new() -> Self {
        Self {
            next_aux_node_id: 1u64 << 60,
            ..Default::default()
        }
    }

    pub fn alloc_aux_node_id(&mut self) -> NodeId {
        let id = self.next_aux_node_id;
        self.next_aux_node_id = self.next_aux_node_id.saturating_add(1);
        NodeId(id)
    }

    pub fn is_fragment(&self, id: NodeId) -> bool {
        self.fragment_nodes.contains(&id)
    }

    pub fn is_shadow_root(&self, id: NodeId) -> bool {
        self.shadow_roots.contains_key(&id)
    }

    pub fn is_document(&self, id: NodeId, root_id: NodeId) -> bool {
        id == root_id || self.document_nodes.contains(&id)
    }
}

#[derive(Clone)]
pub struct DomAuxStateHandle(pub Rc<RefCell<DomAuxState>>);

impl DomAuxStateHandle {
    pub fn ensure(scope: &mut v8::PinScope<'_, '_>) -> Self {
        if let Some(existing) = scope.get_slot::<Self>().cloned() {
            return existing;
        }
        let handle = Self(Rc::new(RefCell::new(DomAuxState::new())));
        scope.set_slot(handle.clone());
        handle
    }
}

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    DomAuxStateHandle::ensure(scope);

    // Node : EventTarget
    let node_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    node_tmpl.set_class_name(v8_str(scope, "Node"));
    let node_proto = node_tmpl.prototype_template(scope);
    set_const_u32(scope, node_tmpl, node_proto, "ELEMENT_NODE", 1);
    set_const_u32(scope, node_tmpl, node_proto, "ATTRIBUTE_NODE", 2);
    set_const_u32(scope, node_tmpl, node_proto, "TEXT_NODE", 3);
    set_const_u32(scope, node_tmpl, node_proto, "COMMENT_NODE", 8);
    set_const_u32(scope, node_tmpl, node_proto, "DOCUMENT_NODE", 9);
    set_const_u32(scope, node_tmpl, node_proto, "DOCUMENT_TYPE_NODE", 10);
    set_const_u32(scope, node_tmpl, node_proto, "DOCUMENT_FRAGMENT_NODE", 11);
    set_proto_accessor(scope, node_proto, "nodeType", node_get_node_type);
    set_proto_accessor(scope, node_proto, "nodeName", node_get_node_name);
    set_proto_accessor(scope, node_proto, "isConnected", node_get_is_connected);
    set_proto_accessor(scope, node_proto, "ownerDocument", node_get_owner_document);
    set_proto_accessor(scope, node_proto, "parentNode", node_get_parent_node);
    set_proto_accessor(scope, node_proto, "parentElement", node_get_parent_element);
    set_proto_accessor(scope, node_proto, "childNodes", node_get_child_nodes);
    set_proto_accessor(scope, node_proto, "firstChild", node_get_first_child);
    set_proto_accessor(scope, node_proto, "lastChild", node_get_last_child);
    set_proto_accessor(
        scope,
        node_proto,
        "previousSibling",
        node_get_previous_sibling,
    );
    set_proto_accessor(scope, node_proto, "nextSibling", node_get_next_sibling);
    set_proto_accessor_rw(
        scope,
        node_proto,
        "nodeValue",
        node_get_node_value,
        node_set_node_value,
    );
    set_proto_accessor_rw(
        scope,
        node_proto,
        "textContent",
        node_get_text_content,
        node_set_text_content,
    );
    set_proto_method(scope, node_proto, "hasChildNodes", node_has_child_nodes);
    set_proto_method(scope, node_proto, "getRootNode", node_get_root_node);
    set_proto_method(scope, node_proto, "normalize", node_normalize);
    set_proto_method(scope, node_proto, "cloneNode", node_clone_node);
    set_proto_method(scope, node_proto, "isEqualNode", node_is_equal_node);
    set_proto_method(scope, node_proto, "isSameNode", node_is_same_node);
    set_proto_method(scope, node_proto, "contains", node_contains);
    set_proto_method(scope, node_proto, "insertBefore", node_insert_before);
    set_proto_method(scope, node_proto, "appendChild", node_append_child);
    set_proto_method(scope, node_proto, "replaceChild", node_replace_child);
    set_proto_method(scope, node_proto, "removeChild", node_remove_child);
    reg.register(scope, "Node", node_tmpl);

    // DocumentFragment : Node
    let df_tmpl = v8::FunctionTemplate::new(scope, document_fragment_constructor_callback);
    df_tmpl.set_class_name(v8_str(scope, "DocumentFragment"));
    let df_proto = df_tmpl.prototype_template(scope);
    install_parent_node_methods(scope, df_proto);
    reg.register(scope, "DocumentFragment", df_tmpl);

    // CharacterData : Node
    let cd_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    cd_tmpl.set_class_name(v8_str(scope, "CharacterData"));
    let cd_proto = cd_tmpl.prototype_template(scope);
    set_proto_accessor_rw(scope, cd_proto, "data", cd_get_data, cd_set_data);
    set_proto_accessor(scope, cd_proto, "length", cd_get_length);
    set_proto_method(scope, cd_proto, "substringData", cd_substring_data);
    set_proto_method(scope, cd_proto, "appendData", cd_append_data);
    set_proto_method(scope, cd_proto, "insertData", cd_insert_data);
    set_proto_method(scope, cd_proto, "deleteData", cd_delete_data);
    set_proto_method(scope, cd_proto, "replaceData", cd_replace_data);
    install_child_node_methods(scope, cd_proto);
    install_non_doctype_child_node_accessors(scope, cd_proto);
    reg.register(scope, "CharacterData", cd_tmpl);

    // Text : CharacterData
    let text_tmpl = v8::FunctionTemplate::new(scope, text_constructor_callback);
    text_tmpl.set_class_name(v8_str(scope, "Text"));
    let text_proto = text_tmpl.prototype_template(scope);
    set_proto_method(scope, text_proto, "splitText", text_split_text);
    set_proto_accessor(scope, text_proto, "wholeText", text_get_whole_text);
    set_proto_accessor(
        scope,
        text_proto,
        "assignedSlot",
        slottable_get_assigned_slot,
    );
    reg.register(scope, "Text", text_tmpl);

    // Comment : CharacterData
    let comment_tmpl = v8::FunctionTemplate::new(scope, comment_constructor_callback);
    comment_tmpl.set_class_name(v8_str(scope, "Comment"));
    reg.register(scope, "Comment", comment_tmpl);

    // DocumentType : Node
    let dt_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    dt_tmpl.set_class_name(v8_str(scope, "DocumentType"));
    let dt_proto = dt_tmpl.prototype_template(scope);
    set_proto_accessor(scope, dt_proto, "name", doctype_get_name);
    set_proto_accessor(scope, dt_proto, "publicId", doctype_get_public_id);
    set_proto_accessor(scope, dt_proto, "systemId", doctype_get_system_id);
    install_child_node_methods(scope, dt_proto);
    reg.register(scope, "DocumentType", dt_tmpl);

    // Attr : Node
    let attr_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    attr_tmpl.set_class_name(v8_str(scope, "Attr"));
    let attr_proto = attr_tmpl.prototype_template(scope);
    set_proto_accessor(scope, attr_proto, "namespaceURI", attr_get_ns);
    set_proto_accessor(scope, attr_proto, "prefix", attr_get_prefix);
    set_proto_accessor(scope, attr_proto, "localName", attr_get_local_name);
    set_proto_accessor(scope, attr_proto, "name", attr_get_local_name);
    set_proto_accessor_rw(scope, attr_proto, "value", attr_get_value, attr_set_value);
    set_proto_accessor(scope, attr_proto, "ownerElement", attr_get_owner_element);
    set_proto_accessor(scope, attr_proto, "specified", attr_get_specified);
    reg.register(scope, "Attr", attr_tmpl);

    // NodeList
    let nl_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    nl_tmpl.set_class_name(v8_str(scope, "NodeList"));
    nl_tmpl
        .instance_template(scope)
        .set_indexed_property_handler(
            v8::IndexedPropertyHandlerConfiguration::new().getter(nodelist_indexed_getter),
        );
    let nl_proto = nl_tmpl.prototype_template(scope);
    set_proto_accessor(scope, nl_proto, "length", nodelist_get_length);
    set_proto_method(scope, nl_proto, "item", nodelist_item);
    set_proto_method(scope, nl_proto, "forEach", nodelist_for_each);
    reg.register(scope, "NodeList", nl_tmpl);

    // HTMLCollection
    let hc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    hc_tmpl.set_class_name(v8_str(scope, "HTMLCollection"));
    hc_tmpl
        .instance_template(scope)
        .set_indexed_property_handler(
            v8::IndexedPropertyHandlerConfiguration::new().getter(htmlcol_indexed_getter),
        );
    let hc_proto = hc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, hc_proto, "length", htmlcol_get_length);
    set_proto_method(scope, hc_proto, "item", htmlcol_item);
    set_proto_method(scope, hc_proto, "namedItem", htmlcol_named_item);
    reg.register(scope, "HTMLCollection", hc_tmpl);

    // DOMTokenList
    let dtl_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    dtl_tmpl.set_class_name(v8_str(scope, "DOMTokenList"));
    dtl_tmpl
        .instance_template(scope)
        .set_indexed_property_handler(
            v8::IndexedPropertyHandlerConfiguration::new().getter(domtokenlist_indexed_getter),
        );
    let dtl_proto = dtl_tmpl.prototype_template(scope);
    set_proto_accessor(scope, dtl_proto, "length", domtokenlist_get_length);
    set_proto_accessor_rw(
        scope,
        dtl_proto,
        "value",
        domtokenlist_get_value,
        domtokenlist_set_value,
    );
    set_proto_method(scope, dtl_proto, "item", domtokenlist_item);
    set_proto_method(scope, dtl_proto, "contains", domtokenlist_contains);
    set_proto_method(scope, dtl_proto, "add", domtokenlist_add);
    set_proto_method(scope, dtl_proto, "remove", domtokenlist_remove);
    set_proto_method(scope, dtl_proto, "toggle", domtokenlist_toggle);
    set_proto_method(scope, dtl_proto, "replace", domtokenlist_replace);
    set_proto_method(scope, dtl_proto, "toString", domtokenlist_get_value);
    reg.register(scope, "DOMTokenList", dtl_tmpl);

    // NamedNodeMap
    let nnm_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    nnm_tmpl.set_class_name(v8_str(scope, "NamedNodeMap"));
    nnm_tmpl
        .instance_template(scope)
        .set_indexed_property_handler(
            v8::IndexedPropertyHandlerConfiguration::new().getter(namednodemap_indexed_getter),
        );
    let nnm_proto = nnm_tmpl.prototype_template(scope);
    set_proto_accessor(scope, nnm_proto, "length", namednodemap_get_length);
    set_proto_method(scope, nnm_proto, "item", namednodemap_item);
    set_proto_method(
        scope,
        nnm_proto,
        "getNamedItem",
        namednodemap_get_named_item,
    );
    set_proto_method(
        scope,
        nnm_proto,
        "getNamedItemNS",
        namednodemap_get_named_item_ns,
    );
    set_proto_method(
        scope,
        nnm_proto,
        "setNamedItem",
        namednodemap_set_named_item,
    );
    set_proto_method(
        scope,
        nnm_proto,
        "removeNamedItem",
        namednodemap_remove_named_item,
    );
    reg.register(scope, "NamedNodeMap", nnm_tmpl);

    // DOMRectReadOnly & DOMRect
    let rect_ro_tmpl = v8::FunctionTemplate::new(scope, dom_rect_ro_constructor_callback);
    rect_ro_tmpl.set_class_name(v8_str(scope, "DOMRectReadOnly"));
    let rect_ro_proto = rect_ro_tmpl.prototype_template(scope);
    set_proto_accessor(scope, rect_ro_proto, "x", rect_get_x);
    set_proto_accessor(scope, rect_ro_proto, "y", rect_get_y);
    set_proto_accessor(scope, rect_ro_proto, "width", rect_get_width);
    set_proto_accessor(scope, rect_ro_proto, "height", rect_get_height);
    set_proto_accessor(scope, rect_ro_proto, "top", rect_get_top);
    set_proto_accessor(scope, rect_ro_proto, "right", rect_get_right);
    set_proto_accessor(scope, rect_ro_proto, "bottom", rect_get_bottom);
    set_proto_accessor(scope, rect_ro_proto, "left", rect_get_left);
    reg.register(scope, "DOMRectReadOnly", rect_ro_tmpl);

    let rect_tmpl = v8::FunctionTemplate::new(scope, dom_rect_constructor_callback);
    rect_tmpl.set_class_name(v8_str(scope, "DOMRect"));
    reg.register(scope, "DOMRect", rect_tmpl);

    // Element : Node
    let el_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    el_tmpl.set_class_name(v8_str(scope, "Element"));
    let el_proto = el_tmpl.prototype_template(scope);
    set_proto_accessor(scope, el_proto, "namespaceURI", el_get_namespace_uri);
    set_proto_accessor(scope, el_proto, "prefix", el_get_prefix);
    set_proto_accessor(scope, el_proto, "localName", el_get_local_name);
    set_proto_accessor(scope, el_proto, "tagName", el_get_tag_name);
    set_proto_accessor_rw(scope, el_proto, "id", el_get_id, el_set_id);
    set_proto_accessor_rw(
        scope,
        el_proto,
        "className",
        el_get_class_name,
        el_set_class_name,
    );
    set_proto_accessor(scope, el_proto, "classList", el_get_class_list);
    set_proto_accessor_rw(scope, el_proto, "slot", el_get_slot, el_set_slot);
    set_proto_accessor(scope, el_proto, "assignedSlot", slottable_get_assigned_slot);
    set_proto_accessor(scope, el_proto, "attributes", el_get_attributes);
    set_proto_accessor(scope, el_proto, "shadowRoot", el_get_shadow_root);
    set_proto_accessor_rw(
        scope,
        el_proto,
        "innerHTML",
        el_get_inner_html,
        el_set_inner_html,
    );
    set_proto_accessor_rw(
        scope,
        el_proto,
        "outerHTML",
        el_get_outer_html,
        el_set_outer_html,
    );
    set_proto_method(scope, el_proto, "hasAttributes", el_has_attributes);
    set_proto_method(scope, el_proto, "getAttributeNames", el_get_attribute_names);
    set_proto_method(scope, el_proto, "getAttribute", el_get_attribute);
    set_proto_method(scope, el_proto, "getAttributeNS", el_get_attribute_ns);
    set_proto_method(scope, el_proto, "setAttribute", el_set_attribute);
    set_proto_method(scope, el_proto, "setAttributeNS", el_set_attribute_ns);
    set_proto_method(scope, el_proto, "removeAttribute", el_remove_attribute);
    set_proto_method(scope, el_proto, "removeAttributeNS", el_remove_attribute_ns);
    set_proto_method(scope, el_proto, "toggleAttribute", el_toggle_attribute);
    set_proto_method(scope, el_proto, "hasAttribute", el_has_attribute);
    set_proto_method(scope, el_proto, "hasAttributeNS", el_has_attribute_ns);
    set_proto_method(scope, el_proto, "closest", el_closest);
    set_proto_method(scope, el_proto, "matches", el_matches);
    set_proto_method(
        scope,
        el_proto,
        "getElementsByTagName",
        el_get_elements_by_tag_name,
    );
    set_proto_method(
        scope,
        el_proto,
        "getElementsByClassName",
        el_get_elements_by_class_name,
    );
    set_proto_method(scope, el_proto, "attachShadow", el_attach_shadow);
    set_proto_method(
        scope,
        el_proto,
        "getBoundingClientRect",
        el_get_bounding_client_rect,
    );
    install_parent_node_methods(scope, el_proto);
    install_child_node_methods(scope, el_proto);
    install_non_doctype_child_node_accessors(scope, el_proto);
    reg.register(scope, "Element", el_tmpl);

    // HTMLElement : Element
    let html_el_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    html_el_tmpl.set_class_name(v8_str(scope, "HTMLElement"));
    let html_el_proto = html_el_tmpl.prototype_template(scope);
    set_proto_accessor_rw(
        scope,
        html_el_proto,
        "title",
        html_el_get_title,
        html_el_set_title,
    );
    set_proto_accessor_rw(
        scope,
        html_el_proto,
        "hidden",
        html_el_get_hidden,
        html_el_set_hidden,
    );
    set_proto_accessor(scope, html_el_proto, "style", html_el_get_style);
    set_proto_method(scope, html_el_proto, "click", html_el_click);
    set_proto_method(scope, html_el_proto, "focus", html_el_focus);
    set_proto_method(scope, html_el_proto, "blur", html_el_blur);
    reg.register(scope, "HTMLElement", html_el_tmpl);

    // HTMLTemplateElement : HTMLElement
    let tpl_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    tpl_tmpl.set_class_name(v8_str(scope, "HTMLTemplateElement"));
    let tpl_proto = tpl_tmpl.prototype_template(scope);
    set_proto_accessor(scope, tpl_proto, "content", tpl_get_content);
    reg.register(scope, "HTMLTemplateElement", tpl_tmpl);

    // HTMLSlotElement : HTMLElement
    let slot_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    slot_tmpl.set_class_name(v8_str(scope, "HTMLSlotElement"));
    let slot_proto = slot_tmpl.prototype_template(scope);
    set_proto_accessor_rw(scope, slot_proto, "name", slot_get_name, slot_set_name);
    set_proto_method(scope, slot_proto, "assignedNodes", slot_assigned_nodes);
    set_proto_method(
        scope,
        slot_proto,
        "assignedElements",
        slot_assigned_elements,
    );
    reg.register(scope, "HTMLSlotElement", slot_tmpl);

    // Document : Node
    let doc_tmpl = v8::FunctionTemplate::new(scope, document_constructor_callback);
    doc_tmpl.set_class_name(v8_str(scope, "Document"));
    let doc_proto = doc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, doc_proto, "implementation", doc_get_implementation);
    set_proto_accessor(scope, doc_proto, "URL", doc_get_url);
    set_proto_accessor(scope, doc_proto, "documentURI", doc_get_url);
    set_proto_accessor(scope, doc_proto, "compatMode", doc_get_compat_mode);
    set_proto_accessor(scope, doc_proto, "characterSet", doc_get_charset);
    set_proto_accessor(scope, doc_proto, "contentType", doc_get_content_type);
    set_proto_accessor(scope, doc_proto, "doctype", doc_get_doctype);
    set_proto_accessor(
        scope,
        doc_proto,
        "documentElement",
        doc_get_document_element,
    );
    set_proto_accessor_rw(scope, doc_proto, "title", doc_get_title, doc_set_title);
    set_proto_accessor(scope, doc_proto, "head", doc_get_head);
    set_proto_accessor_rw(scope, doc_proto, "body", doc_get_body, doc_set_body);
    set_proto_method(
        scope,
        doc_proto,
        "getElementsByTagName",
        el_get_elements_by_tag_name,
    );
    set_proto_method(
        scope,
        doc_proto,
        "getElementsByClassName",
        el_get_elements_by_class_name,
    );
    set_proto_method(scope, doc_proto, "getElementById", doc_get_element_by_id);
    set_proto_method(scope, doc_proto, "createElement", doc_create_element);
    set_proto_method(scope, doc_proto, "createElementNS", doc_create_element_ns);
    set_proto_method(
        scope,
        doc_proto,
        "createDocumentFragment",
        doc_create_document_fragment,
    );
    set_proto_method(scope, doc_proto, "createTextNode", doc_create_text_node);
    set_proto_method(scope, doc_proto, "createComment", doc_create_comment);
    set_proto_method(scope, doc_proto, "createAttribute", doc_create_attribute);
    set_proto_method(scope, doc_proto, "importNode", doc_import_node);
    set_proto_method(scope, doc_proto, "adoptNode", doc_adopt_node);
    set_proto_method(
        scope,
        doc_proto,
        "createRange",
        crate::core_dom::shadow_range::doc_create_range,
    );
    set_proto_method(
        scope,
        doc_proto,
        "createNodeIterator",
        crate::core_dom::shadow_range::doc_create_node_iterator,
    );
    set_proto_method(
        scope,
        doc_proto,
        "createTreeWalker",
        crate::core_dom::shadow_range::doc_create_tree_walker,
    );
    install_parent_node_methods(scope, doc_proto);
    reg.register(scope, "Document", doc_tmpl);
}

fn install_parent_node_methods(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
) {
    set_proto_accessor(scope, proto, "children", parent_get_children);
    set_proto_accessor(
        scope,
        proto,
        "firstElementChild",
        parent_get_first_element_child,
    );
    set_proto_accessor(
        scope,
        proto,
        "lastElementChild",
        parent_get_last_element_child,
    );
    set_proto_accessor(
        scope,
        proto,
        "childElementCount",
        parent_get_child_element_count,
    );
    set_proto_method(scope, proto, "prepend", parent_prepend);
    set_proto_method(scope, proto, "append", parent_append);
    set_proto_method(scope, proto, "replaceChildren", parent_replace_children);
    set_proto_method(scope, proto, "querySelector", parent_query_selector);
    set_proto_method(scope, proto, "querySelectorAll", parent_query_selector_all);
}

fn install_child_node_methods(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
) {
    set_proto_method(scope, proto, "before", child_before);
    set_proto_method(scope, proto, "after", child_after);
    set_proto_method(scope, proto, "replaceWith", child_replace_with);
    set_proto_method(scope, proto, "remove", child_remove);
}

fn install_non_doctype_child_node_accessors(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
) {
    set_proto_accessor(
        scope,
        proto,
        "previousElementSibling",
        non_doctype_prev_el_sibling,
    );
    set_proto_accessor(
        scope,
        proto,
        "nextElementSibling",
        non_doctype_next_el_sibling,
    );
}

pub fn wire_inheritance(scope: &mut v8::PinScope<'_, '_>, reg: &TemplateRegistry) {
    reg.inherit(scope, "Node", "EventTarget");
    reg.inherit(scope, "DocumentFragment", "Node");
    reg.inherit(scope, "CharacterData", "Node");
    reg.inherit(scope, "Text", "CharacterData");
    reg.inherit(scope, "Comment", "CharacterData");
    reg.inherit(scope, "DocumentType", "Node");
    reg.inherit(scope, "Attr", "Node");
    reg.inherit(scope, "Element", "Node");
    reg.inherit(scope, "HTMLElement", "Element");
    reg.inherit(scope, "HTMLTemplateElement", "HTMLElement");
    reg.inherit(scope, "HTMLSlotElement", "HTMLElement");
    reg.inherit(scope, "Document", "Node");
    reg.inherit(scope, "DOMRect", "DOMRectReadOnly");
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "Node",
        "DocumentFragment",
        "CharacterData",
        "Text",
        "Comment",
        "DocumentType",
        "Attr",
        "NodeList",
        "HTMLCollection",
        "DOMTokenList",
        "NamedNodeMap",
        "DOMRectReadOnly",
        "DOMRect",
        "Element",
        "HTMLElement",
        "HTMLTemplateElement",
        "HTMLSlotElement",
        "Document",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }
}

/// Gets or creates the canonical JS wrapper for `node_id` using `RealmRuntime.node_wrapper_cache`
/// so `[SameObject]` / `===` wrapper identity is preserved across traversals.
pub fn get_or_create_node_wrapper<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    node_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let rt = get_runtime(scope)?;
    // Check weak cache first.
    {
        let mut r = rt.0.borrow_mut();
        r.prune_dead_wrappers();
        if let Some(weak) = r.node_wrapper_cache.get(&node_id)
            && let Some(local) = weak.to_local(scope)
        {
            return Some(local);
        }
    }

    let aux = DomAuxStateHandle::ensure(scope);
    let aux_b = aux.0.borrow();
    let (kind, tmpl_name) = {
        let r = rt.0.borrow();
        let node = r.dom.node(node_id)?;
        match &node.kind {
            NodeKind::Document => {
                if aux_b.is_shadow_root(node_id) {
                    (DomWrapperKind::ShadowRoot, "ShadowRoot")
                } else if aux_b.is_fragment(node_id) {
                    (DomWrapperKind::DocumentFragment, "DocumentFragment")
                } else {
                    (DomWrapperKind::Document, "Document")
                }
            }
            NodeKind::Doctype { .. } => (DomWrapperKind::DocumentType, "DocumentType"),
            NodeKind::Text(_) => (DomWrapperKind::Text, "Text"),
            NodeKind::Comment(_) => (DomWrapperKind::Comment, "Comment"),
            NodeKind::Element(data) => {
                if data.namespace_uri == HTML_NAMESPACE {
                    if data.tag_name.eq_ignore_ascii_case("template") {
                        (DomWrapperKind::HtmlTemplateElement, "HTMLTemplateElement")
                    } else if data.tag_name.eq_ignore_ascii_case("slot") {
                        (DomWrapperKind::HtmlSlotElement, "HTMLSlotElement")
                    } else {
                        (DomWrapperKind::HtmlElement, "HTMLElement")
                    }
                } else {
                    (DomWrapperKind::Element, "Element")
                }
            }
        }
    };
    drop(aux_b);

    let obj = create_node_wrapper_from_global_ctor(scope, tmpl_name, kind, node_id)?;
    let weak = v8::Weak::new(scope, obj);
    rt.0.borrow_mut().node_wrapper_cache.insert(node_id, weak);
    Some(obj)
}

fn create_node_wrapper_from_global_ctor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ctor_name: &str,
    kind: DomWrapperKind,
    node_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    // Prefer TemplateRegistryWrapper if slotted, else synthesize from global[ctor_name].prototype.
    let obj = if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(tmpl) = reg_w.0.get(scope, ctor_name)
    {
        tmpl.instance_template(scope).new_instance(scope)?
    } else {
        let tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
        let obj = tmpl.instance_template(scope).new_instance(scope)?;
        let global = scope.get_current_context().global(scope);
        let k = v8_str(scope, ctor_name);
        if let Some(ctor_v) = global.get(scope, k.into())
            && let Ok(ctor) = v8::Local::<v8::Object>::try_from(ctor_v)
        {
            let pk = v8_str(scope, "prototype");
            if let Some(proto_v) = ctor.get(scope, pk.into()) {
                let _ = obj.set_prototype(scope, proto_v);
            }
        }
        obj
    };

    wrap_node_object(scope, obj, kind, node_id);
    Some(obj)
}

pub fn wrap_node_object(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    kind: DomWrapperKind,
    node_id: NodeId,
) {
    let lc = take_core_lifecycle(scope);
    let id = node_id.0;
    match kind {
        DomWrapperKind::Document => {
            let mut s = core_webidl::DocumentState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::DOCUMENT_GC_TAG }, core_webidl::DocumentWrapper>(
                scope,
                obj,
                core_webidl::DocumentWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::DocumentFragment => {
            let mut s = core_webidl::DocumentFragmentState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<
                { core_webidl::DOCUMENT_FRAGMENT_GC_TAG },
                core_webidl::DocumentFragmentWrapper,
            >(
                scope,
                obj,
                core_webidl::DocumentFragmentWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::ShadowRoot => {
            let mut s = core_webidl::ShadowRootState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::SHADOW_ROOT_GC_TAG }, core_webidl::ShadowRootWrapper>(
                scope,
                obj,
                core_webidl::ShadowRootWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::Element => {
            let mut s = core_webidl::ElementState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::ELEMENT_GC_TAG }, core_webidl::ElementWrapper>(
                scope,
                obj,
                core_webidl::ElementWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::HtmlElement => {
            let mut s = core_webidl::HTMLElementState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<
                { core_webidl::HTML_ELEMENT_GC_TAG },
                core_webidl::HTMLElementWrapper,
            >(
                scope,
                obj,
                core_webidl::HTMLElementWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::HtmlTemplateElement => {
            let mut s = core_webidl::HTMLTemplateElementState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<
                { core_webidl::HTML_TEMPLATE_ELEMENT_GC_TAG },
                core_webidl::HTMLTemplateElementWrapper,
            >(
                scope,
                obj,
                core_webidl::HTMLTemplateElementWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::HtmlSlotElement => {
            let mut s = core_webidl::HTMLSlotElementState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<
                { core_webidl::HTML_SLOT_ELEMENT_GC_TAG },
                core_webidl::HTMLSlotElementWrapper,
            >(
                scope,
                obj,
                core_webidl::HTMLSlotElementWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::Text => {
            let mut s = core_webidl::TextState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::TEXT_GC_TAG }, core_webidl::TextWrapper>(
                scope,
                obj,
                core_webidl::TextWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::Comment => {
            let mut s = core_webidl::CommentState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::COMMENT_GC_TAG }, core_webidl::CommentWrapper>(
                scope,
                obj,
                core_webidl::CommentWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::DocumentType => {
            let mut s = core_webidl::DocumentTypeState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<
                { core_webidl::DOCUMENT_TYPE_GC_TAG },
                core_webidl::DocumentTypeWrapper,
            >(
                scope,
                obj,
                core_webidl::DocumentTypeWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        DomWrapperKind::Attr => {
            let mut s = core_webidl::AttrState {
                gc_slot_id: id,
                ..Default::default()
            };
            s.js_wrapper.reset(scope, Some(obj.into()));
            allocate_and_wrap::<{ core_webidl::ATTR_GC_TAG }, core_webidl::AttrWrapper>(
                scope,
                obj,
                core_webidl::AttrWrapper {
                    inner: v8::cppgc::GcCell::new(s),
                    lifecycle: lc,
                },
            );
        }
        _ => {}
    }
    stamp_wrapper(scope, obj, kind, id);
}

/// Maintains strong JS wrapper references on the main `Document` wrapper ONLY while nodes
/// are connected to the document tree, so connected node wrappers + listeners survive GC
/// while detached cyclic islands (`Document -> Element -> Listener -> Document` after detach
/// or epoch clear) are fully collected.
fn sync_connected_wrapper_pin(scope: &mut v8::PinScope<'_, '_>, node_id: NodeId) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let root_id = rt.0.borrow().dom.root_node_id();
    let is_conn = is_node_connected(&rt.0.borrow().dom, root_id, node_id);
    let Some(doc_obj) = get_or_create_node_wrapper(scope, root_id) else {
        return;
    };
    let map = if let Some(v) = get_private_val(scope, doc_obj, "__doc_connected_map__")
        && let Ok(m) = v8::Local::<v8::Map>::try_from(v)
    {
        m
    } else {
        let m = v8::Map::new(scope);
        set_private_val(scope, doc_obj, "__doc_connected_map__", m.into());
        m
    };

    // Recursively update subtree
    let subtree = collect_subtree_ids(&rt.0.borrow().dom, node_id);
    for nid in subtree {
        let k: v8::Local<v8::Value> = v8::BigInt::new_from_u64(scope, nid.0).into();
        if is_conn {
            if let Some(w) = r_cached_wrapper(scope, nid) {
                let _ = map.set(scope, k, w.into());
            }
        } else {
            let _ = map.delete(scope, k);
        }
    }
}

fn r_cached_wrapper<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    node_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let rt = get_runtime(scope)?;
    let r = rt.0.borrow();
    r.node_wrapper_cache
        .get(&node_id)
        .and_then(|w| w.to_local(scope))
}

fn collect_subtree_ids(dom: &DocumentTree, root: NodeId) -> Vec<NodeId> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(nid) = stack.pop() {
        out.push(nid);
        for &cid in dom.children(nid) {
            stack.push(cid);
        }
    }
    out
}

pub fn is_node_connected(dom: &DocumentTree, root_id: NodeId, mut nid: NodeId) -> bool {
    let mut depth = 0usize;
    while depth < 65_536 {
        if nid == root_id {
            return true;
        }
        let Some(p) = dom.parent(nid) else {
            return false;
        };
        nid = p;
        depth += 1;
    }
    false
}

// --- Constructors ---

fn document_fragment_constructor_callback(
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
    let aux = DomAuxStateHandle::ensure(scope);
    let nid = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().fragment_nodes.insert(nid);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(nid, NodeKind::Document));
    let this = args.this();
    wrap_node_object(scope, this, DomWrapperKind::DocumentFragment, nid);
    let weak = v8::Weak::new(scope, this);
    rt.0.borrow_mut().node_wrapper_cache.insert(nid, weak);
    rv.set(this.into());
}

fn text_constructor_callback(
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
    let data = if args.length() >= 1 && !args.get(0).is_undefined() {
        to_rust_string(scope, args.get(0))
    } else {
        String::new()
    };
    let nid = rt.0.borrow_mut().dom.create_text(&data);
    let this = args.this();
    wrap_node_object(scope, this, DomWrapperKind::Text, nid);
    let weak = v8::Weak::new(scope, this);
    rt.0.borrow_mut().node_wrapper_cache.insert(nid, weak);
    rv.set(this.into());
}

fn comment_constructor_callback(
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
    let data = if args.length() >= 1 && !args.get(0).is_undefined() {
        to_rust_string(scope, args.get(0))
    } else {
        String::new()
    };
    let nid = rt.0.borrow_mut().dom.create_comment(&data);
    let this = args.this();
    wrap_node_object(scope, this, DomWrapperKind::Comment, nid);
    let weak = v8::Weak::new(scope, this);
    rt.0.borrow_mut().node_wrapper_cache.insert(nid, weak);
    rv.set(this.into());
}

fn document_constructor_callback(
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
    let aux = DomAuxStateHandle::ensure(scope);
    let nid = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().document_nodes.insert(nid);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(nid, NodeKind::Document));
    let this = args.this();
    wrap_node_object(scope, this, DomWrapperKind::Document, nid);
    let weak = v8::Weak::new(scope, this);
    rt.0.borrow_mut().node_wrapper_cache.insert(nid, weak);
    rv.set(this.into());
}

// --- Node getters/setters/methods ---

fn node_get_node_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, _)) = verify_wrapper_kind(scope, this) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let nt: u32 = match kind {
        k if k.is_element() => 1,
        DomWrapperKind::Attr => 2,
        DomWrapperKind::Text => 3,
        DomWrapperKind::Comment => 8,
        DomWrapperKind::Document => 9,
        DomWrapperKind::DocumentType => 10,
        DomWrapperKind::DocumentFragment | DomWrapperKind::ShadowRoot => 11,
        _ => {
            throw_type_error(scope, "Illegal invocation");
            return;
        }
    };
    rv.set(v8::Integer::new_from_unsigned(scope, nt).into());
}

fn node_get_node_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, id)) = verify_wrapper_kind(scope, this) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = NodeId(id);
    let name = match kind {
        DomWrapperKind::Document => "#document".to_string(),
        DomWrapperKind::DocumentFragment | DomWrapperKind::ShadowRoot => {
            "#document-fragment".to_string()
        }
        DomWrapperKind::Text => "#text".to_string(),
        DomWrapperKind::Comment => "#comment".to_string(),
        DomWrapperKind::DocumentType => {
            rt.0.borrow()
                .dom
                .node(nid)
                .and_then(|n| match &n.kind {
                    NodeKind::Doctype { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .unwrap_or_default()
        }
        DomWrapperKind::Attr => get_private_str(scope, this, "__attr_name__").unwrap_or_default(),
        k if k.is_element() => element_tag_name_upper(&rt.0.borrow().dom, nid),
        _ => return,
    };
    rv.set(v8_str(scope, &name).into());
}

fn element_tag_name_upper(dom: &DocumentTree, nid: NodeId) -> String {
    dom.node(nid)
        .and_then(|n| n.as_element_data())
        .map(|d| {
            let qualified = match &d.prefix {
                Some(p) if !p.is_empty() => format!("{p}:{}", d.tag_name),
                _ => d.tag_name.clone(),
            };
            if d.namespace_uri == HTML_NAMESPACE {
                qualified.to_ascii_uppercase()
            } else {
                qualified
            }
        })
        .unwrap_or_default()
}

fn node_get_is_connected(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    let conn = is_node_connected(&r.dom, r.dom.root_node_id(), nid);
    rv.set(v8::Boolean::new(scope, conn).into());
}

fn node_get_owner_document(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((kind, _)) = verify_wrapper_kind(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    if kind == DomWrapperKind::Document {
        rv.set(v8::null(scope).into());
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let root_id = rt.0.borrow().dom.root_node_id();
    if let Some(doc) = get_or_create_node_wrapper(scope, root_id) {
        rv.set(doc.into());
    } else {
        rv.set(v8::null(scope).into());
    }
}

fn node_get_parent_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let parent = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.parent(nid));
    match parent.and_then(|pid| get_or_create_node_wrapper(scope, pid)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_parent_element(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let parent_el = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        let pid = r.dom.parent(nid)?;
        r.dom.node(pid)?.is_element().then_some(pid)
    });
    match parent_el.and_then(|pid| get_or_create_node_wrapper(scope, pid)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_child_nodes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    if let Some(nl) = create_live_node_list(scope, nid) {
        rv.set(nl.into());
    }
}

fn node_get_first_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let first = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.children(nid).first().copied());
    match first.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_last_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let last = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.children(nid).last().copied());
    match last.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_previous_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let prev = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.node(nid)?.prev_sibling.get());
    match prev.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_next_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let next = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.node(nid)?.next_sibling);
    match next.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn node_get_node_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, id)) = verify_wrapper_kind(scope, this) else {
        return;
    };
    if kind == DomWrapperKind::Attr {
        let v = get_private_str(scope, this, "__attr_value__").unwrap_or_default();
        rv.set(v8_str(scope, &v).into());
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    match r.dom.node(NodeId(id)).map(|n| &n.kind) {
        Some(NodeKind::Text(s)) | Some(NodeKind::Comment(s)) => rv.set(v8_str(scope, s).into()),
        _ => rv.set(v8::null(scope).into()),
    }
}

fn node_set_node_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, id)) = verify_wrapper_kind(scope, this) else {
        return;
    };
    let val = if args.get(0).is_null() {
        String::new()
    } else {
        to_rust_string(scope, args.get(0))
    };
    if kind == DomWrapperKind::Attr {
        set_private_str(scope, this, "__attr_value__", &val);
        return;
    }
    if matches!(kind, DomWrapperKind::Text | DomWrapperKind::Comment)
        && let Some(rt) = get_runtime(scope)
    {
        rt.0.borrow_mut().dom.set_text(NodeId(id), &val);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn collect_descendant_text(dom: &DocumentTree, nid: NodeId, out: &mut String) {
    let Some(node) = dom.node(nid) else {
        return;
    };
    match &node.kind {
        NodeKind::Text(s) => out.push_str(s),
        NodeKind::Element(_) | NodeKind::Document => {
            for &cid in &node.children_ids {
                collect_descendant_text(dom, cid, out);
            }
        }
        _ => {}
    }
}

fn node_get_text_content(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, id)) = verify_wrapper_kind(scope, this) else {
        return;
    };
    if kind == DomWrapperKind::Document || kind == DomWrapperKind::DocumentType {
        // Per W3C DOM, Document.textContent and DocumentType.textContent are null
        // (unless DocumentFragment / ShadowRoot).
        let aux = DomAuxStateHandle::ensure(scope);
        let aux_b = aux.0.borrow();
        let nid = NodeId(id);
        if !aux_b.is_fragment(nid) && !aux_b.is_shadow_root(nid) {
            rv.set(v8::null(scope).into());
            return;
        }
    }
    if kind == DomWrapperKind::Attr {
        let v = get_private_str(scope, this, "__attr_value__").unwrap_or_default();
        rv.set(v8_str(scope, &v).into());
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    let nid = NodeId(id);
    let mut out = String::new();
    match r.dom.node(nid).map(|n| &n.kind) {
        Some(NodeKind::Text(s)) | Some(NodeKind::Comment(s)) => out.push_str(s),
        Some(NodeKind::Element(_)) | Some(NodeKind::Document) => {
            for &cid in r.dom.children(nid) {
                collect_descendant_text(&r.dom, cid, &mut out);
            }
        }
        _ => {
            rv.set(v8::null(scope).into());
            return;
        }
    }
    rv.set(v8_str(scope, &out).into());
}

fn node_set_text_content(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some((kind, id)) = verify_wrapper_kind(scope, this) else {
        return;
    };
    let val = if args.get(0).is_null() {
        String::new()
    } else {
        to_rust_string(scope, args.get(0))
    };
    if kind == DomWrapperKind::Document {
        let aux = DomAuxStateHandle::ensure(scope);
        let aux_b = aux.0.borrow();
        if !aux_b.is_fragment(NodeId(id)) && !aux_b.is_shadow_root(NodeId(id)) {
            return;
        }
    }
    if kind == DomWrapperKind::DocumentType {
        return;
    }
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut().dom.set_text(NodeId(id), &val);
        rt.0.borrow_mut().microtask_dirty = true;
    }
    sync_connected_wrapper_pin(scope, NodeId(id));
}

fn node_has_child_nodes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let has = get_runtime(scope).is_some_and(|rt| !rt.0.borrow().dom.children(nid).is_empty());
    rv.set(v8::Boolean::new(scope, has).into());
}

fn node_get_root_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let composed = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| crate::core_dom::common::get_obj_prop(scope, o, "composed"))
        .is_some_and(|v| v.boolean_value(scope));
    let mut cur = nid;
    let aux = DomAuxStateHandle::ensure(scope);
    let aux_b = aux.0.borrow();
    if let Some(rt) = get_runtime(scope) {
        let r = rt.0.borrow();
        let mut depth = 0usize;
        while depth < 65_536 {
            if let Some(p) = r.dom.parent(cur) {
                cur = p;
            } else if composed && let Some(meta) = aux_b.shadow_roots.get(&cur) {
                cur = meta.host;
            } else {
                break;
            }
            depth += 1;
        }
    }
    drop(aux_b);
    if let Some(obj) = get_or_create_node_wrapper(scope, cur) {
        rv.set(obj.into());
    }
}

fn node_normalize(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut r = rt.0.borrow_mut();
    normalize_subtree(&mut r.dom, nid);
    r.microtask_dirty = true;
}

fn normalize_subtree(dom: &mut DocumentTree, nid: NodeId) {
    let children = dom.children(nid).to_vec();
    let mut prev_text: Option<(NodeId, String)> = None;
    for cid in children {
        let kind_opt = dom.node(cid).map(|n| n.kind.clone());
        match kind_opt {
            Some(NodeKind::Text(txt)) => {
                if txt.is_empty() {
                    let _ = dom.remove_child(nid, cid);
                } else if let Some((prev_id, ref mut acc)) = prev_text {
                    acc.push_str(&txt);
                    dom.set_text(prev_id, acc);
                    let _ = dom.remove_child(nid, cid);
                } else {
                    prev_text = Some((cid, txt));
                }
            }
            _ => {
                prev_text = None;
                normalize_subtree(dom, cid);
            }
        }
    }
}

fn node_clone_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((kind, id)) = verify_wrapper_kind(scope, args.this()) else {
        return;
    };
    if kind == DomWrapperKind::ShadowRoot {
        throw_dom_exception(
            scope,
            "NotSupportedError",
            "ShadowRoot nodes cannot be cloned.",
        );
        return;
    }
    let subtree = args.get(0).boolean_value(scope);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = NodeId(id);
    let aux = DomAuxStateHandle::ensure(scope);
    let was_fragment = aux.0.borrow().is_fragment(nid);
    let was_doc = kind == DomWrapperKind::Document && !was_fragment;

    let cloned_id = if subtree {
        rt.0.borrow_mut().dom.deep_clone(nid)
    } else {
        let mut r = rt.0.borrow_mut();
        let src = r.dom.node(nid).cloned();
        match src.map(|s| s.kind) {
            Some(NodeKind::Element(data)) => r.dom.create_element_with_attrs(
                &data.tag_name,
                Some(&data.namespace_uri),
                data.prefix.as_deref(),
                data.attrs,
                data.template_contents.is_some(),
            ),
            Some(NodeKind::Text(t)) => r.dom.create_text(&t),
            Some(NodeKind::Comment(c)) => r.dom.create_comment(&c),
            Some(NodeKind::Doctype {
                name,
                public_id,
                system_id,
            }) => r.dom.create_doctype(&name, &public_id, &system_id),
            Some(NodeKind::Document) => {
                let id = aux.0.borrow_mut().alloc_aux_node_id();
                r.dom
                    .heap_mut()
                    .insert_node(DomNode::new(id, NodeKind::Document));
                id
            }
            None => return,
        }
    };

    if was_fragment {
        aux.0.borrow_mut().fragment_nodes.insert(cloned_id);
    } else if was_doc {
        aux.0.borrow_mut().document_nodes.insert(cloned_id);
    }

    if let Some(obj) = get_or_create_node_wrapper(scope, cloned_id) {
        rv.set(obj.into());
    }
}

fn node_is_same_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let a = unwrap_node_id(scope, args.this());
    let b = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o));
    rv.set(v8::Boolean::new(scope, a.is_some() && a == b).into());
}

fn node_is_equal_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(a) = unwrap_node_id(scope, args.this()) else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    let Some(b) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let eq = nodes_equal(&rt.0.borrow().dom, a, b);
    rv.set(v8::Boolean::new(scope, eq).into());
}

fn nodes_equal(dom: &DocumentTree, a: NodeId, b: NodeId) -> bool {
    if a == b {
        return true;
    }
    let (Some(na), Some(nb)) = (dom.node(a), dom.node(b)) else {
        return false;
    };
    if na.children_ids.len() != nb.children_ids.len() {
        return false;
    }
    let same_kind = match (&na.kind, &nb.kind) {
        (NodeKind::Document, NodeKind::Document) => true,
        (NodeKind::Text(x), NodeKind::Text(y)) => x == y,
        (NodeKind::Comment(x), NodeKind::Comment(y)) => x == y,
        (
            NodeKind::Doctype {
                name: n1,
                public_id: p1,
                system_id: s1,
            },
            NodeKind::Doctype {
                name: n2,
                public_id: p2,
                system_id: s2,
            },
        ) => n1 == n2 && p1 == p2 && s1 == s2,
        (NodeKind::Element(e1), NodeKind::Element(e2)) => {
            e1.tag_name == e2.tag_name
                && e1.namespace_uri == e2.namespace_uri
                && e1.prefix == e2.prefix
                && e1.attrs == e2.attrs
        }
        _ => false,
    };
    if !same_kind {
        return false;
    }
    na.children_ids
        .iter()
        .zip(nb.children_ids.iter())
        .all(|(&ca, &cb)| nodes_equal(dom, ca, cb))
}

fn node_contains(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(a) = unwrap_node_id(scope, args.this()) else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    let Some(b) = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| unwrap_node_id(scope, o))
    else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    let mut cur = Some(b);
    let mut found = false;
    let mut depth = 0usize;
    while let Some(nid) = cur {
        if depth > 65_536 {
            break;
        }
        if nid == a {
            found = true;
            break;
        }
        cur = r.dom.parent(nid);
        depth += 1;
    }
    rv.set(v8::Boolean::new(scope, found).into());
}

fn throw_dom_tree_err(scope: &mut v8::PinScope<'_, '_>, err: dom_core::DomError) {
    match err {
        dom_core::DomError::HierarchyRequest(msg) => {
            throw_dom_exception(scope, "HierarchyRequestError", &msg);
        }
        dom_core::DomError::NotFound(msg) => {
            throw_dom_exception(scope, "NotFoundError", &msg);
        }
        dom_core::DomError::NodeNotFound(id) => {
            throw_dom_exception(scope, "NotFoundError", &format!("Node {id:?} not found"));
        }
    }
}

fn pre_insert_node(
    scope: &mut v8::PinScope<'_, '_>,
    parent: NodeId,
    new_child: NodeId,
    ref_child: Option<NodeId>,
) -> bool {
    let Some(rt) = get_runtime(scope) else {
        return false;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let is_frag = aux.0.borrow().is_fragment(new_child);
    let is_shadow = aux.0.borrow().is_shadow_root(new_child);
    if is_shadow {
        throw_dom_exception(
            scope,
            "HierarchyRequestError",
            "ShadowRoot cannot be inserted as a child node.",
        );
        return false;
    }

    if is_frag {
        // Validate parent accepts children and ref_child is valid before moving fragment children.
        let check_err = {
            let r = rt.0.borrow();
            if let Some(p_node) = r.dom.node(parent) {
                if !matches!(p_node.kind, NodeKind::Document | NodeKind::Element(_)) {
                    Some((
                        "HierarchyRequestError",
                        "Parent node cannot accept children.",
                    ))
                } else if let Some(rc) = ref_child
                    && !p_node.children_ids.contains(&rc)
                {
                    Some((
                        "NotFoundError",
                        "Reference child is not a child of this node.",
                    ))
                } else {
                    None
                }
            } else {
                Some(("NotFoundError", "Parent node not found"))
            }
        };
        if let Some((name, msg)) = check_err {
            throw_dom_exception(scope, name, msg);
            return false;
        }
        let frag_children = rt.0.borrow().dom.children(new_child).to_vec();
        for cid in frag_children {
            let res = rt.0.borrow_mut().dom.insert_before(parent, cid, ref_child);
            if let Err(err) = res {
                throw_dom_tree_err(scope, err);
                return false;
            }
            sync_connected_wrapper_pin(scope, cid);
        }
        rt.0.borrow_mut().microtask_dirty = true;
        return true;
    }

    let res =
        rt.0.borrow_mut()
            .dom
            .insert_before(parent, new_child, ref_child);
    if let Err(err) = res {
        throw_dom_tree_err(scope, err);
        return false;
    }
    rt.0.borrow_mut().microtask_dirty = true;
    sync_connected_wrapper_pin(scope, new_child);
    true
}

fn node_append_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Ok(child_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'appendChild': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let Some(child) = unwrap_node_id(scope, child_obj) else {
        throw_type_error(
            scope,
            "Failed to execute 'appendChild': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    if pre_insert_node(scope, parent, child, None) {
        rv.set(child_obj.into());
    }
}

fn node_insert_before(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Ok(new_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'insertBefore': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let Some(new_child) = unwrap_node_id(scope, new_obj) else {
        throw_type_error(
            scope,
            "Failed to execute 'insertBefore': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let ref_val = args.get(1);
    let ref_child = if ref_val.is_null() || ref_val.is_undefined() {
        None
    } else if let Ok(ro) = v8::Local::<v8::Object>::try_from(ref_val)
        && let Some(rid) = unwrap_node_id(scope, ro)
    {
        Some(rid)
    } else {
        throw_type_error(
            scope,
            "Failed to execute 'insertBefore': parameter 2 is not of type 'Node'.",
        );
        return;
    };

    if pre_insert_node(scope, parent, new_child, ref_child) {
        rv.set(new_obj.into());
    }
}

fn node_remove_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Ok(child_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'removeChild': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let Some(child) = unwrap_node_id(scope, child_obj) else {
        throw_type_error(
            scope,
            "Failed to execute 'removeChild': parameter 1 is not of type 'Node'.",
        );
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let res = rt.0.borrow_mut().dom.remove_child(parent, child);
    if let Err(err) = res {
        throw_dom_tree_err(scope, err);
        return;
    }
    rt.0.borrow_mut().microtask_dirty = true;
    sync_connected_wrapper_pin(scope, child);
    rv.set(child_obj.into());
}

fn node_replace_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let (Ok(new_obj), Ok(old_obj)) = (
        v8::Local::<v8::Object>::try_from(args.get(0)),
        v8::Local::<v8::Object>::try_from(args.get(1)),
    ) else {
        throw_type_error(
            scope,
            "Failed to execute 'replaceChild': invalid Node arguments.",
        );
        return;
    };
    let (Some(new_child), Some(old_child)) = (
        unwrap_node_id(scope, new_obj),
        unwrap_node_id(scope, old_obj),
    ) else {
        throw_type_error(
            scope,
            "Failed to execute 'replaceChild': invalid Node arguments.",
        );
        return;
    };
    if new_child == old_child {
        rv.set(old_obj.into());
        return;
    }
    if pre_insert_node(scope, parent, new_child, Some(old_child)) {
        let Some(rt) = get_runtime(scope) else {
            return;
        };
        let res = rt.0.borrow_mut().dom.remove_child(parent, old_child);
        if let Err(err) = res {
            throw_dom_tree_err(scope, err);
            return;
        }
        sync_connected_wrapper_pin(scope, old_child);
        rv.set(old_obj.into());
    }
}

// --- CharacterData / Text / Comment / DocumentType / Attr ---

fn cd_get_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let s = match rt.0.borrow().dom.node(nid).map(|n| &n.kind) {
        Some(NodeKind::Text(t)) | Some(NodeKind::Comment(t)) => t.clone(),
        _ => String::new(),
    };
    rv.set(v8_str(scope, &s).into());
}

fn cd_set_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut().dom.set_text(nid, &val);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn cd_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let len = get_runtime(scope)
        .and_then(|rt| match &rt.0.borrow().dom.node(nid)?.kind {
            NodeKind::Text(t) | NodeKind::Comment(t) => Some(t.encode_utf16().count() as u32),
            _ => None,
        })
        .unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, len).into());
}

fn cd_read_text(scope: &mut v8::PinScope<'_, '_>, nid: NodeId) -> Option<String> {
    let rt = get_runtime(scope)?;
    match &rt.0.borrow().dom.node(nid)?.kind {
        NodeKind::Text(t) | NodeKind::Comment(t) => Some(t.clone()),
        _ => None,
    }
}

fn cd_substring_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(txt) = cd_read_text(scope, nid) else {
        return;
    };
    let u16s: Vec<u16> = txt.encode_utf16().collect();
    let offset = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let count = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    if offset > u16s.len() {
        throw_dom_exception(
            scope,
            "IndexSizeError",
            "Offset exceeds CharacterData length.",
        );
        return;
    }
    let end = offset.saturating_add(count).min(u16s.len());
    let sub = String::from_utf16_lossy(&u16s[offset..end]);
    rv.set(v8_str(scope, &sub).into());
}

fn cd_append_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(mut txt) = cd_read_text(scope, nid) else {
        return;
    };
    txt.push_str(&to_rust_string(scope, args.get(0)));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut().dom.set_text(nid, &txt);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn cd_replace_data_impl(
    scope: &mut v8::PinScope<'_, '_>,
    nid: NodeId,
    offset: usize,
    count: usize,
    replacement: &str,
) {
    let Some(txt) = cd_read_text(scope, nid) else {
        return;
    };
    let mut u16s: Vec<u16> = txt.encode_utf16().collect();
    if offset > u16s.len() {
        throw_dom_exception(
            scope,
            "IndexSizeError",
            "Offset exceeds CharacterData length.",
        );
        return;
    }
    let end = offset.saturating_add(count).min(u16s.len());
    let rep_u16: Vec<u16> = replacement.encode_utf16().collect();
    u16s.splice(offset..end, rep_u16);
    let updated = String::from_utf16_lossy(&u16s);
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut().dom.set_text(nid, &updated);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn cd_insert_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let offset = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let data = to_rust_string(scope, args.get(1));
    cd_replace_data_impl(scope, nid, offset, 0, &data);
}

fn cd_delete_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let offset = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let count = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    cd_replace_data_impl(scope, nid, offset, count, "");
}

fn cd_replace_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let offset = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let count = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    let data = to_rust_string(scope, args.get(2));
    cd_replace_data_impl(scope, nid, offset, count, &data);
}

fn text_split_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(txt) = cd_read_text(scope, nid) else {
        return;
    };
    let u16s: Vec<u16> = txt.encode_utf16().collect();
    let offset = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    if offset > u16s.len() {
        throw_dom_exception(scope, "IndexSizeError", "Offset exceeds Text length.");
        return;
    }
    let left = String::from_utf16_lossy(&u16s[..offset]);
    let right = String::from_utf16_lossy(&u16s[offset..]);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let new_id = {
        let mut r = rt.0.borrow_mut();
        r.dom.set_text(nid, &left);
        let new_id = r.dom.create_text(&right);
        if let Some(parent) = r.dom.parent(nid) {
            let next_sib = r.dom.node(nid).and_then(|n| n.next_sibling);
            let _ = r.dom.insert_before(parent, new_id, next_sib);
        }
        new_id
    };
    sync_connected_wrapper_pin(scope, new_id);
    if let Some(obj) = get_or_create_node_wrapper(scope, new_id) {
        rv.set(obj.into());
    }
}

fn text_get_whole_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    let mut first = nid;
    while let Some(prev) = r.dom.node(first).and_then(|n| n.prev_sibling.get()) {
        if matches!(r.dom.node(prev).map(|n| &n.kind), Some(NodeKind::Text(_))) {
            first = prev;
        } else {
            break;
        }
    }
    let mut out = String::new();
    let mut cur = Some(first);
    while let Some(cid) = cur {
        if let Some(NodeKind::Text(s)) = r.dom.node(cid).map(|n| &n.kind) {
            out.push_str(s);
            cur = r.dom.node(cid).and_then(|n| n.next_sibling);
        } else {
            break;
        }
    }
    rv.set(v8_str(scope, &out).into());
}

fn doctype_get_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let val = get_runtime(scope)
        .and_then(|rt| match &rt.0.borrow().dom.node(nid)?.kind {
            NodeKind::Doctype { name, .. } => Some(name.clone()),
            _ => None,
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &val).into());
}

fn doctype_get_public_id(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let val = get_runtime(scope)
        .and_then(|rt| match &rt.0.borrow().dom.node(nid)?.kind {
            NodeKind::Doctype { public_id, .. } => Some(public_id.clone()),
            _ => None,
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &val).into());
}

fn doctype_get_system_id(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let val = get_runtime(scope)
        .and_then(|rt| match &rt.0.borrow().dom.node(nid)?.kind {
            NodeKind::Doctype { system_id, .. } => Some(system_id.clone()),
            _ => None,
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &val).into());
}

// --- Attr ---

pub fn create_attr_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    owner: Option<NodeId>,
    ns: Option<&str>,
    name: &str,
    value: &str,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let global = scope.get_current_context().global(scope);
    let k = v8_str(scope, "Attr");
    if let Some(ctor_v) = global.get(scope, k.into())
        && let Ok(ctor) = v8::Local::<v8::Object>::try_from(ctor_v)
    {
        let pk = v8_str(scope, "prototype");
        if let Some(proto_v) = ctor.get(scope, pk.into()) {
            let _ = obj.set_prototype(scope, proto_v);
        }
    }
    let id = next_object_id();
    let mut s = core_webidl::AttrState {
        gc_slot_id: id,
        namespace_uri: ns.map(str::to_string),
        local_name: name.to_string(),
        name: name.to_string(),
        value: value.to_string(),
        specified: true,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::ATTR_GC_TAG }, core_webidl::AttrWrapper>(
        scope,
        obj,
        core_webidl::AttrWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, obj, DomWrapperKind::Attr, id);
    set_private_str(scope, obj, "__attr_name__", name);
    set_private_str(scope, obj, "__attr_value__", value);
    if let Some(ns_s) = ns {
        set_private_str(scope, obj, "__attr_ns__", ns_s);
    }
    if let Some(o) = owner {
        crate::core_dom::common::set_private_u64(scope, obj, "__attr_owner__", o.0);
    }
    Some(obj)
}

fn attr_get_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    match get_private_str(scope, args.this(), "__attr_ns__") {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn attr_get_prefix(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::null(scope).into());
}

fn attr_get_local_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let n = get_private_str(scope, args.this(), "__attr_name__").unwrap_or_default();
    rv.set(v8_str(scope, &n).into());
}

fn attr_get_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let name = get_private_str(scope, this, "__attr_name__").unwrap_or_default();
    let ns = get_private_str(scope, this, "__attr_ns__");
    if let Some(owner_id) = get_private_u64(scope, this, "__attr_owner__")
        && let Some(rt) = get_runtime(scope)
        && let Some(val) =
            rt.0.borrow()
                .dom
                .node(NodeId(owner_id))
                .and_then(|n| n.as_element_data())
                .and_then(|d| d.attr_ns(ns.as_deref(), &name))
    {
        rv.set(v8_str(scope, val).into());
        return;
    }
    let v = get_private_str(scope, this, "__attr_value__").unwrap_or_default();
    rv.set(v8_str(scope, &v).into());
}

fn attr_set_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let val = to_rust_string(scope, args.get(0));
    set_private_str(scope, this, "__attr_value__", &val);
    let name = get_private_str(scope, this, "__attr_name__").unwrap_or_default();
    let ns = get_private_str(scope, this, "__attr_ns__");
    if let Some(owner_id) = get_private_u64(scope, this, "__attr_owner__")
        && let Some(rt) = get_runtime(scope)
    {
        rt.0.borrow_mut()
            .dom
            .set_attribute(NodeId(owner_id), &name, ns.as_deref(), Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn attr_get_owner_element(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(owner_id) = get_private_u64(scope, args.this(), "__attr_owner__")
        && let Some(el) = get_or_create_node_wrapper(scope, NodeId(owner_id))
    {
        rv.set(el.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn attr_get_specified(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Boolean::new(scope, true).into());
}

// --- NodeList / HTMLCollection / DOMTokenList / NamedNodeMap ---

fn instantiate_from_global<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ctor_name: &str,
) -> Option<v8::Local<'s, v8::Object>> {
    if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(tmpl) = reg_w.0.get(scope, ctor_name)
    {
        return tmpl.instance_template(scope).new_instance(scope);
    }
    None
}

pub fn create_live_node_list<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    parent_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "NodeList")?;
    let id = next_object_id();
    let mut s = core_webidl::NodeListState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::NODE_LIST_GC_TAG }, core_webidl::NodeListWrapper>(
        scope,
        obj,
        core_webidl::NodeListWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__nl_parent__", parent_id.0);
    Some(obj)
}

pub fn create_static_node_list<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    nodes: &[NodeId],
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "NodeList")?;
    let id = next_object_id();
    let mut s = core_webidl::NodeListState {
        gc_slot_id: id,
        length: nodes.len() as u32,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::NODE_LIST_GC_TAG }, core_webidl::NodeListWrapper>(
        scope,
        obj,
        core_webidl::NodeListWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    let arr = v8::Array::new(scope, nodes.len() as i32);
    for (idx, &nid) in nodes.iter().enumerate() {
        if let Some(w) = get_or_create_node_wrapper(scope, nid) {
            let _ = arr.set_index(scope, idx as u32, w.into());
        }
    }
    set_private_val(scope, obj, "__nl_static__", arr.into());
    Some(obj)
}

fn nodelist_items<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Vec<v8::Local<'s, v8::Value>> {
    if let Some(val) = get_private_val(scope, this, "__nl_static__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        let mut out = Vec::with_capacity(arr.length() as usize);
        for i in 0..arr.length() {
            if let Some(v) = arr.get_index(scope, i) {
                out.push(v);
            }
        }
        return out;
    }
    if let Some(pid) = get_private_u64(scope, this, "__nl_parent__")
        && let Some(rt) = get_runtime(scope)
    {
        let ids = rt.0.borrow().dom.children(NodeId(pid)).to_vec();
        return ids
            .into_iter()
            .filter_map(|id| get_or_create_node_wrapper(scope, id).map(Into::into))
            .collect();
    }
    Vec::new()
}

fn nodelist_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let items = nodelist_items(scope, args.this());
    rv.set(v8::Integer::new_from_unsigned(scope, items.len() as u32).into());
}

fn nodelist_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let idx = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let items = nodelist_items(scope, args.this());
    rv.set(
        items
            .get(idx)
            .copied()
            .unwrap_or_else(|| v8::null(scope).into()),
    );
}

fn nodelist_indexed_getter(
    scope: &mut v8::PinScope<'_, '_>,
    index: u32,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    let items = nodelist_items(scope, args.holder());
    if let Some(v) = items.get(index as usize) {
        rv.set(*v);
        v8::Intercepted::kYes
    } else {
        v8::Intercepted::kNo
    }
}

fn nodelist_for_each(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        return;
    };
    let this_arg = if args.length() >= 2 && !args.get(1).is_undefined() {
        args.get(1)
    } else {
        v8::undefined(scope).into()
    };
    let this = args.this();
    let items = nodelist_items(scope, this);
    for (idx, item) in items.into_iter().enumerate() {
        let i_v = v8::Integer::new_from_unsigned(scope, idx as u32).into();
        let _ = cb.call(scope, this_arg, &[item, i_v, this.into()]);
    }
}

fn create_html_collection<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    parent_id: NodeId,
    mode: &str,
    filter: &str,
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "HTMLCollection")?;
    let id = next_object_id();
    let mut s = core_webidl::HTMLCollectionState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::HTML_COLLECTION_GC_TAG }, core_webidl::HTMLCollectionWrapper>(
        scope,
        obj,
        core_webidl::HTMLCollectionWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__hc_root__", parent_id.0);
    set_private_str(scope, obj, "__hc_mode__", mode);
    set_private_str(scope, obj, "__hc_filter__", filter);
    Some(obj)
}

fn collect_html_collection_ids(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Vec<NodeId> {
    let Some(root_u64) = get_private_u64(scope, this, "__hc_root__") else {
        return Vec::new();
    };
    let mode = get_private_str(scope, this, "__hc_mode__").unwrap_or_default();
    let filter = get_private_str(scope, this, "__hc_filter__").unwrap_or_default();
    let Some(rt) = get_runtime(scope) else {
        return Vec::new();
    };
    let r = rt.0.borrow();
    let root = NodeId(root_u64);
    match mode.as_str() {
        "children" => r
            .dom
            .children(root)
            .iter()
            .copied()
            .filter(|&cid| r.dom.node(cid).is_some_and(DomNode::is_element))
            .collect(),
        "tag" => {
            let mut out = Vec::new();
            let wildcard = filter == "*";
            collect_matching_elements_dfs(&r.dom, root, &mut out, |data| {
                wildcard || data.tag_name.eq_ignore_ascii_case(&filter)
            });
            out
        }
        "class" => {
            let want: Vec<&str> = filter.split_ascii_whitespace().collect();
            let mut out = Vec::new();
            if want.is_empty() {
                return out;
            }
            collect_matching_elements_dfs(&r.dom, root, &mut out, |data| {
                want.iter()
                    .all(|cls| data.classes().iter().any(|c| c == cls))
            });
            out
        }
        _ => Vec::new(),
    }
}

fn collect_matching_elements_dfs(
    dom: &DocumentTree,
    root: NodeId,
    out: &mut Vec<NodeId>,
    pred: impl Fn(&ElementData) -> bool + Copy,
) {
    for &cid in dom.children(root) {
        if let Some(node) = dom.node(cid)
            && let Some(data) = node.as_element_data()
        {
            if pred(data) {
                out.push(cid);
            }
            collect_matching_elements_dfs(dom, cid, out, pred);
        }
    }
}

fn htmlcol_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let ids = collect_html_collection_ids(scope, args.this());
    rv.set(v8::Integer::new_from_unsigned(scope, ids.len() as u32).into());
}

fn htmlcol_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let idx = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let ids = collect_html_collection_ids(scope, args.this());
    match ids
        .get(idx)
        .copied()
        .and_then(|nid| get_or_create_node_wrapper(scope, nid))
    {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn htmlcol_indexed_getter(
    scope: &mut v8::PinScope<'_, '_>,
    index: u32,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    let ids = collect_html_collection_ids(scope, args.holder());
    if let Some(&nid) = ids.get(index as usize)
        && let Some(obj) = get_or_create_node_wrapper(scope, nid)
    {
        rv.set(obj.into());
        v8::Intercepted::kYes
    } else {
        v8::Intercepted::kNo
    }
}

fn htmlcol_named_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let name = to_rust_string(scope, args.get(0));
    if name.is_empty() {
        rv.set(v8::null(scope).into());
        return;
    }
    let ids = collect_html_collection_ids(scope, args.this());
    let matched = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        ids.into_iter().find(|&nid| {
            r.dom
                .node(nid)
                .and_then(|n| n.as_element_data())
                .is_some_and(|d| {
                    d.id() == Some(name.as_str()) || d.attr("name") == Some(name.as_str())
                })
        })
    });
    match matched.and_then(|nid| get_or_create_node_wrapper(scope, nid)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

// --- DOMTokenList ---

fn create_dom_token_list<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    el_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "DOMTokenList")?;
    let id = next_object_id();
    let mut s = core_webidl::DOMTokenListState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::DOM_TOKEN_LIST_GC_TAG }, core_webidl::DOMTokenListWrapper>(
        scope,
        obj,
        core_webidl::DOMTokenListWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__dtl_el__", el_id.0);
    Some(obj)
}

fn dtl_tokens(scope: &mut v8::PinScope<'_, '_>, this: v8::Local<'_, v8::Object>) -> Vec<String> {
    let Some(el) = get_private_u64(scope, this, "__dtl_el__") else {
        return Vec::new();
    };
    let Some(rt) = get_runtime(scope) else {
        return Vec::new();
    };
    let r = rt.0.borrow();
    let raw = r
        .dom
        .node(NodeId(el))
        .and_then(|n| n.as_element_data())
        .and_then(|d| d.attr("class"))
        .unwrap_or("");
    let mut out = Vec::new();
    for tok in raw.split_ascii_whitespace() {
        if !tok.is_empty() && !out.iter().any(|x| x == tok) {
            out.push(tok.to_string());
        }
    }
    out
}

fn dtl_write_tokens(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    tokens: &[String],
) {
    let Some(el) = get_private_u64(scope, this, "__dtl_el__") else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let joined = tokens.join(" ");
    rt.0.borrow_mut()
        .dom
        .set_attribute(NodeId(el), "class", None, Some(&joined));
    rt.0.borrow_mut().microtask_dirty = true;
}

fn validate_token(scope: &mut v8::PinScope<'_, '_>, tok: &str) -> bool {
    if tok.is_empty() {
        throw_dom_exception(
            scope,
            "SyntaxError",
            "The token provided must not be empty.",
        );
        return false;
    }
    if tok.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(
            scope,
            "InvalidCharacterError",
            "The token provided contains HTML space characters, which are not valid in tokens.",
        );
        return false;
    }
    true
}

fn domtokenlist_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let toks = dtl_tokens(scope, args.this());
    rv.set(v8::Integer::new_from_unsigned(scope, toks.len() as u32).into());
}

fn domtokenlist_get_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(el) = get_private_u64(scope, args.this(), "__dtl_el__") else {
        return;
    };
    let val = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(NodeId(el))?
                .as_element_data()?
                .attr("class")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &val).into());
}

fn domtokenlist_set_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(el) = get_private_u64(scope, args.this(), "__dtl_el__") else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(NodeId(el), "class", None, Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn domtokenlist_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let idx = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let toks = dtl_tokens(scope, args.this());
    match toks.get(idx) {
        Some(t) => rv.set(v8_str(scope, t).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn domtokenlist_indexed_getter(
    scope: &mut v8::PinScope<'_, '_>,
    index: u32,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    let toks = dtl_tokens(scope, args.holder());
    if let Some(t) = toks.get(index as usize) {
        rv.set(v8_str(scope, t).into());
        v8::Intercepted::kYes
    } else {
        v8::Intercepted::kNo
    }
}

fn domtokenlist_contains(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tok = to_rust_string(scope, args.get(0));
    let toks = dtl_tokens(scope, args.this());
    rv.set(v8::Boolean::new(scope, toks.iter().any(|t| t == &tok)).into());
}

fn domtokenlist_add(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let mut new_toks = Vec::new();
    for i in 0..args.length() {
        let t = to_rust_string(scope, args.get(i));
        if !validate_token(scope, &t) {
            return;
        }
        new_toks.push(t);
    }
    let mut toks = dtl_tokens(scope, args.this());
    for t in new_toks {
        if !toks.iter().any(|x| x == &t) {
            toks.push(t);
        }
    }
    dtl_write_tokens(scope, args.this(), &toks);
}

fn domtokenlist_remove(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let mut rem_toks = Vec::new();
    for i in 0..args.length() {
        let t = to_rust_string(scope, args.get(i));
        if !validate_token(scope, &t) {
            return;
        }
        rem_toks.push(t);
    }
    let mut toks = dtl_tokens(scope, args.this());
    toks.retain(|t| !rem_toks.iter().any(|r| r == t));
    dtl_write_tokens(scope, args.this(), &toks);
}

fn domtokenlist_toggle(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let t = to_rust_string(scope, args.get(0));
    if !validate_token(scope, &t) {
        return;
    }
    let force = if args.length() >= 2 && !args.get(1).is_undefined() {
        Some(args.get(1).boolean_value(scope))
    } else {
        None
    };
    let mut toks = dtl_tokens(scope, args.this());
    let has = toks.iter().any(|x| x == &t);
    let result = match force {
        Some(true) => {
            if !has {
                toks.push(t);
            }
            true
        }
        Some(false) => {
            toks.retain(|x| x != &t);
            false
        }
        None => {
            if has {
                toks.retain(|x| x != &t);
                false
            } else {
                toks.push(t);
                true
            }
        }
    };
    dtl_write_tokens(scope, args.this(), &toks);
    rv.set(v8::Boolean::new(scope, result).into());
}

fn domtokenlist_replace(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let old_t = to_rust_string(scope, args.get(0));
    let new_t = to_rust_string(scope, args.get(1));
    if !validate_token(scope, &old_t) || !validate_token(scope, &new_t) {
        return;
    }
    let mut toks = dtl_tokens(scope, args.this());
    let Some(pos) = toks.iter().position(|x| x == &old_t) else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    toks[pos] = new_t;
    // Deduplicate preserving first position.
    let mut dedup = Vec::with_capacity(toks.len());
    for t in toks {
        if !dedup.iter().any(|x| x == &t) {
            dedup.push(t);
        }
    }
    dtl_write_tokens(scope, args.this(), &dedup);
    rv.set(v8::Boolean::new(scope, true).into());
}

// --- NamedNodeMap ---

fn create_named_node_map<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    el_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "NamedNodeMap")?;
    let id = next_object_id();
    let mut s = core_webidl::NamedNodeMapState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::NAMED_NODE_MAP_GC_TAG }, core_webidl::NamedNodeMapWrapper>(
        scope,
        obj,
        core_webidl::NamedNodeMapWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__nnm_el__", el_id.0);
    Some(obj)
}

fn nnm_attrs(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
) -> Option<(NodeId, Vec<DomAttribute>)> {
    let el = NodeId(get_private_u64(scope, this, "__nnm_el__")?);
    let rt = get_runtime(scope)?;
    let r = rt.0.borrow();
    let attrs = r.dom.node(el)?.as_element_data()?.attrs.clone();
    Some((el, attrs))
}

fn namednodemap_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let len = nnm_attrs(scope, args.this())
        .map(|(_, a)| a.len() as u32)
        .unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, len).into());
}

fn namednodemap_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let idx = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    if let Some((el, attrs)) = nnm_attrs(scope, args.this())
        && let Some(a) = attrs.get(idx)
        && let Some(obj) = create_attr_object(
            scope,
            Some(el),
            a.namespace_uri.as_deref(),
            &a.local_name,
            &a.value,
        )
    {
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn namednodemap_indexed_getter(
    scope: &mut v8::PinScope<'_, '_>,
    index: u32,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    if let Some((el, attrs)) = nnm_attrs(scope, args.holder())
        && let Some(a) = attrs.get(index as usize)
        && let Some(obj) = create_attr_object(
            scope,
            Some(el),
            a.namespace_uri.as_deref(),
            &a.local_name,
            &a.value,
        )
    {
        rv.set(obj.into());
        v8::Intercepted::kYes
    } else {
        v8::Intercepted::kNo
    }
}

fn namednodemap_get_named_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let name = to_rust_string(scope, args.get(0));
    if let Some((el, attrs)) = nnm_attrs(scope, args.this())
        && let Some(a) = attrs
            .iter()
            .find(|a| a.namespace_uri.is_none() && a.local_name.eq_ignore_ascii_case(&name))
        && let Some(obj) = create_attr_object(scope, Some(el), None, &a.local_name, &a.value)
    {
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn namednodemap_get_named_item_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        None
    } else {
        Some(to_rust_string(scope, ns_v))
    };
    let name = to_rust_string(scope, args.get(1));
    if let Some((el, attrs)) = nnm_attrs(scope, args.this())
        && let Some(a) = attrs
            .iter()
            .find(|a| a.namespace_uri.as_deref() == ns.as_deref() && a.local_name == name)
        && let Some(obj) = create_attr_object(
            scope,
            Some(el),
            a.namespace_uri.as_deref(),
            &a.local_name,
            &a.value,
        )
    {
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn namednodemap_set_named_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(attr_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Attr'.");
        return;
    };
    if get_private_u32(scope, attr_obj, "__core_dom_kind__") != Some(DomWrapperKind::Attr as u32) {
        throw_type_error(scope, "Parameter 1 is not of type 'Attr'.");
        return;
    }
    let Some(el) = get_private_u64(scope, args.this(), "__nnm_el__").map(NodeId) else {
        return;
    };
    let name = get_private_str(scope, attr_obj, "__attr_name__").unwrap_or_default();
    let val = get_private_str(scope, attr_obj, "__attr_value__").unwrap_or_default();
    let ns = get_private_str(scope, attr_obj, "__attr_ns__");
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(el, &name, ns.as_deref(), Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
    crate::core_dom::common::set_private_u64(scope, attr_obj, "__attr_owner__", el.0);
    rv.set(v8::null(scope).into());
}

fn namednodemap_remove_named_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let name = to_rust_string(scope, args.get(0));
    let Some((el, attrs)) = nnm_attrs(scope, args.this()) else {
        return;
    };
    let Some(found) = attrs
        .into_iter()
        .find(|a| a.namespace_uri.is_none() && a.local_name.eq_ignore_ascii_case(&name))
    else {
        throw_dom_exception(scope, "NotFoundError", "Attribute not found.");
        return;
    };
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(el, &found.local_name, None, None);
        rt.0.borrow_mut().microtask_dirty = true;
    }
    if let Some(obj) = create_attr_object(scope, None, None, &found.local_name, &found.value) {
        rv.set(obj.into());
    }
}

// --- DOMRectReadOnly & DOMRect ---

pub fn create_dom_rect<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> Option<v8::Local<'s, v8::Object>> {
    let obj = instantiate_from_global(scope, "DOMRect")?;
    let id = next_object_id();
    let mut s = core_webidl::DOMRectState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::DOM_RECT_GC_TAG }, core_webidl::DOMRectWrapper>(
        scope,
        obj,
        core_webidl::DOMRectWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, obj, DomWrapperKind::DomRect, id);
    store_rect_coords(scope, obj, x, y, width, height);
    Some(obj)
}

fn store_rect_coords(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) {
    let vx = v8::Number::new(scope, x).into();
    let vy = v8::Number::new(scope, y).into();
    let vw = v8::Number::new(scope, width).into();
    let vh = v8::Number::new(scope, height).into();
    set_private_val(scope, obj, "__rect_x__", vx);
    set_private_val(scope, obj, "__rect_y__", vy);
    set_private_val(scope, obj, "__rect_w__", vw);
    set_private_val(scope, obj, "__rect_h__", vh);
}

fn read_rect_coords(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> (f64, f64, f64, f64) {
    let x = get_private_val(scope, obj, "__rect_x__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    let y = get_private_val(scope, obj, "__rect_y__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    let w = get_private_val(scope, obj, "__rect_w__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    let h = get_private_val(scope, obj, "__rect_h__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(0.0);
    (x, y, w, h)
}

fn dom_rect_ro_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let this = args.this();
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    let id = next_object_id();
    let mut s = core_webidl::DOMRectReadOnlyState {
        gc_slot_id: id,
        x,
        y,
        width: w,
        height: h,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::DOM_RECT_READ_ONLY_GC_TAG },
        core_webidl::DOMRectReadOnlyWrapper,
    >(
        scope,
        this,
        core_webidl::DOMRectReadOnlyWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, this, DomWrapperKind::DomRectReadOnly, id);
    store_rect_coords(scope, this, x, y, w, h);
    rv.set(this.into());
}

fn dom_rect_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let this = args.this();
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    let w = args.get(2).number_value(scope).unwrap_or(0.0);
    let h = args.get(3).number_value(scope).unwrap_or(0.0);
    let id = next_object_id();
    let mut s = core_webidl::DOMRectState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::DOM_RECT_GC_TAG }, core_webidl::DOMRectWrapper>(
        scope,
        this,
        core_webidl::DOMRectWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, this, DomWrapperKind::DomRect, id);
    store_rect_coords(scope, this, x, y, w, h);
    rv.set(this.into());
}

fn rect_get_x(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (x, _, _, _) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, x).into());
}
fn rect_get_y(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, y, _, _) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, y).into());
}
fn rect_get_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, _, w, _) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, w).into());
}
fn rect_get_height(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, _, _, h) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, h).into());
}
fn rect_get_top(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, y, _, h) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, y.min(y + h)).into());
}
fn rect_get_right(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (x, _, w, _) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, x.max(x + w)).into());
}
fn rect_get_bottom(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (_, y, _, h) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, y.max(y + h)).into());
}
fn rect_get_left(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let (x, _, w, _) = read_rect_coords(scope, args.this());
    rv.set(v8::Number::new(scope, x.min(x + w)).into());
}

// --- Element / HTMLElement / HTMLTemplateElement / HTMLSlotElement ---

fn el_get_namespace_uri(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let ns = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        let d = r.dom.node(nid)?.as_element_data()?;
        (!d.namespace_uri.is_empty()).then(|| d.namespace_uri.clone())
    });
    match ns {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_get_prefix(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let prefix = get_runtime(scope).and_then(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)?
            .as_element_data()?
            .prefix
            .clone()
    });
    match prefix {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_get_local_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()
                .map(|d| d.tag_name.clone())
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn el_get_tag_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .map(|rt| element_tag_name_upper(&rt.0.borrow().dom, nid))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn el_get_id(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()?
                .attr("id")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn el_set_id(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "id", None, Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_get_class_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()?
                .attr("class")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn el_set_class_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "class", None, Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_get_class_list(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(nid) = unwrap_element_id(scope, this) else {
        return;
    };
    if let Some(cached) = get_private_val(scope, this, "__el_class_list__") {
        rv.set(cached);
        return;
    }
    if let Some(dtl) = create_dom_token_list(scope, nid) {
        set_private_val(scope, this, "__el_class_list__", dtl.into());
        rv.set(dtl.into());
    }
}

fn el_get_slot(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()?
                .attr("slot")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn el_set_slot(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "slot", None, Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn slottable_get_assigned_slot(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let slot_id = {
        let r = rt.0.borrow();
        let aux_b = aux.0.borrow();
        let parent_id = r.dom.parent(nid);
        parent_id.and_then(|pid| {
            let sr_id = *aux_b.element_shadows.get(&pid)?;
            let slot_name = r
                .dom
                .node(nid)
                .and_then(|n| n.as_element_data())
                .and_then(|d| d.attr("slot"))
                .unwrap_or("");
            let mut found = None;
            let mut stack = vec![sr_id];
            while let Some(cur) = stack.pop() {
                if let Some(node) = r.dom.node(cur)
                    && let Some(data) = node.as_element_data()
                    && data.tag_name.eq_ignore_ascii_case("slot")
                {
                    let sn = data.attr("name").unwrap_or("");
                    if sn == slot_name {
                        found = Some(cur);
                        break;
                    }
                }
                for &cid in r.dom.children(cur).iter().rev() {
                    stack.push(cid);
                }
            }
            found
        })
    };
    match slot_id.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_get_attributes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(nid) = unwrap_element_id(scope, this) else {
        return;
    };
    if let Some(cached) = get_private_val(scope, this, "__el_attrs__") {
        rv.set(cached);
        return;
    }
    if let Some(nnm) = create_named_node_map(scope, nid) {
        set_private_val(scope, this, "__el_attrs__", nnm.into());
        rv.set(nnm.into());
    }
}

fn el_has_attributes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let has = get_runtime(scope).is_some_and(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| !d.attrs.is_empty())
    });
    rv.set(v8::Boolean::new(scope, has).into());
}

fn el_get_attribute_names(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let names: Vec<String> = get_runtime(scope)
        .and_then(|rt| {
            Some(
                rt.0.borrow()
                    .dom
                    .node(nid)?
                    .as_element_data()?
                    .attrs
                    .iter()
                    .map(|a| a.local_name.clone())
                    .collect(),
            )
        })
        .unwrap_or_default();
    let arr = v8::Array::new(scope, names.len() as i32);
    for (idx, n) in names.iter().enumerate() {
        let s = v8_str(scope, n).into();
        let _ = arr.set_index(scope, idx as u32, s);
    }
    rv.set(arr.into());
}

fn el_get_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let name = to_rust_string(scope, args.get(0));
    let val = get_runtime(scope).and_then(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)?
            .as_element_data()?
            .attr(&name)
            .map(str::to_string)
    });
    match val {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_get_attribute_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        None
    } else {
        Some(to_rust_string(scope, ns_v))
    };
    let name = to_rust_string(scope, args.get(1));
    let val = get_runtime(scope).and_then(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)?
            .as_element_data()?
            .attr_ns(ns.as_deref(), &name)
            .map(str::to_string)
    });
    match val {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_set_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let name = to_rust_string(scope, args.get(0));
    if name.is_empty() || name.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(scope, "InvalidCharacterError", "Invalid attribute name.");
        return;
    }
    let val = to_rust_string(scope, args.get(1));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, &name, None, Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_set_attribute_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        None
    } else {
        Some(to_rust_string(scope, ns_v))
    };
    let qname = to_rust_string(scope, args.get(1));
    let local_name = qname.rsplit(':').next().unwrap_or(&qname).to_string();
    let val = to_rust_string(scope, args.get(2));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, &local_name, ns.as_deref(), Some(&val));
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_remove_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let name = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut().dom.set_attribute(nid, &name, None, None);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_remove_attribute_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        None
    } else {
        Some(to_rust_string(scope, ns_v))
    };
    let local_name = to_rust_string(scope, args.get(1));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, &local_name, ns.as_deref(), None);
        rt.0.borrow_mut().microtask_dirty = true;
    }
}

fn el_toggle_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let name = to_rust_string(scope, args.get(0));
    let force = if args.length() >= 2 && !args.get(1).is_undefined() {
        Some(args.get(1).boolean_value(scope))
    } else {
        None
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let has =
        rt.0.borrow()
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| d.attr(&name).is_some());
    let next = match force {
        Some(true) => {
            if !has {
                rt.0.borrow_mut()
                    .dom
                    .set_attribute(nid, &name, None, Some(""));
            }
            true
        }
        Some(false) => {
            if has {
                rt.0.borrow_mut().dom.set_attribute(nid, &name, None, None);
            }
            false
        }
        None => {
            if has {
                rt.0.borrow_mut().dom.set_attribute(nid, &name, None, None);
                false
            } else {
                rt.0.borrow_mut()
                    .dom
                    .set_attribute(nid, &name, None, Some(""));
                true
            }
        }
    };
    rt.0.borrow_mut().microtask_dirty = true;
    rv.set(v8::Boolean::new(scope, next).into());
}

fn el_has_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let name = to_rust_string(scope, args.get(0));
    let has = get_runtime(scope).is_some_and(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| d.attr(&name).is_some())
    });
    rv.set(v8::Boolean::new(scope, has).into());
}

fn el_has_attribute_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        None
    } else {
        Some(to_rust_string(scope, ns_v))
    };
    let name = to_rust_string(scope, args.get(1));
    let has = get_runtime(scope).is_some_and(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| d.attr_ns(ns.as_deref(), &name).is_some())
    });
    rv.set(v8::Boolean::new(scope, has).into());
}

fn el_matches(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let sel_str = to_rust_string(scope, args.get(0));
    let Ok(list) = parse_selector_list(&sel_str) else {
        throw_dom_exception(
            scope,
            "SyntaxError",
            &format!("Invalid selector: {sel_str}"),
        );
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let r = rt.0.borrow();
    let matched = matches(&r.dom, nid, &list, &MatchContext::new());
    rv.set(v8::Boolean::new(scope, matched).into());
}

fn el_closest(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let sel_str = to_rust_string(scope, args.get(0));
    let Ok(list) = parse_selector_list(&sel_str) else {
        throw_dom_exception(
            scope,
            "SyntaxError",
            &format!("Invalid selector: {sel_str}"),
        );
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let found = closest(&rt.0.borrow().dom, nid, &list, &MatchContext::new());
    match found.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn el_get_elements_by_tag_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let qname = to_rust_string(scope, args.get(0));
    if let Some(col) = create_html_collection(scope, nid, "tag", &qname) {
        rv.set(col.into());
    }
}

fn el_get_elements_by_class_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let cls = to_rust_string(scope, args.get(0));
    if let Some(col) = create_html_collection(scope, nid, "class", &cls) {
        rv.set(col.into());
    }
}

fn el_attach_shadow(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(host_id) = unwrap_element_id(scope, this) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let Ok(init_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'attachShadow': 1 argument required.",
        );
        return;
    };
    let Some(mode_val) = crate::core_dom::common::get_obj_prop(scope, init_obj, "mode") else {
        throw_type_error(
            scope,
            "Failed to execute 'attachShadow': 'mode' is required.",
        );
        return;
    };
    let mode = to_rust_string(scope, mode_val);
    if mode != "open" && mode != "closed" {
        throw_type_error(scope, &format!("Invalid ShadowRootMode '{mode}'"));
        return;
    }
    let delegates_focus = crate::core_dom::common::get_obj_prop(scope, init_obj, "delegatesFocus")
        .is_some_and(|v| v.boolean_value(scope));
    let slot_assignment = crate::core_dom::common::get_obj_prop(scope, init_obj, "slotAssignment")
        .map(|v| to_rust_string(scope, v))
        .unwrap_or_else(|| "named".to_string());

    let aux = DomAuxStateHandle::ensure(scope);
    if aux.0.borrow().element_shadows.contains_key(&host_id) {
        throw_dom_exception(
            scope,
            "NotSupportedError",
            "Element already has an attached ShadowRoot.",
        );
        return;
    }

    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let sr_id = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().shadow_roots.insert(
        sr_id,
        ShadowRootMeta {
            host: host_id,
            mode: mode.clone(),
            delegates_focus,
            slot_assignment: slot_assignment.clone(),
        },
    );
    aux.0.borrow_mut().element_shadows.insert(host_id, sr_id);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(sr_id, NodeKind::Document));

    if let Some(sr_obj) = get_or_create_node_wrapper(scope, sr_id) {
        set_private_val(scope, sr_obj, "__shadow_host__", this.into());
        set_private_val(scope, this, "__host_shadow_root__", sr_obj.into());
        rv.set(sr_obj.into());
    }
}

fn el_get_shadow_root(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(host_id) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let sr_opt = {
        let aux_b = aux.0.borrow();
        aux_b
            .element_shadows
            .get(&host_id)
            .copied()
            .filter(|sr_id| {
                aux_b
                    .shadow_roots
                    .get(sr_id)
                    .is_some_and(|m| m.mode == "open")
            })
    };
    match sr_opt.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

// --- HTML serialization & fragment parsing (`innerHTML` / `outerHTML`) ---

fn is_void_html_element(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn escape_html_text(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn escape_html_attr(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
}

pub fn serialize_inner_html(dom: &DocumentTree, nid: NodeId, out: &mut String) {
    let children = dom.children(nid);
    for &cid in children {
        serialize_outer_html(dom, cid, out);
    }
}

pub fn serialize_outer_html(dom: &DocumentTree, nid: NodeId, out: &mut String) {
    let Some(node) = dom.node(nid) else {
        return;
    };
    match &node.kind {
        NodeKind::Text(s) => escape_html_text(s, out),
        NodeKind::Comment(s) => {
            out.push_str("<!--");
            out.push_str(s);
            out.push_str("-->");
        }
        NodeKind::Doctype { name, .. } => {
            out.push_str("<!DOCTYPE ");
            out.push_str(name);
            out.push('>');
        }
        NodeKind::Document => serialize_inner_html(dom, nid, out),
        NodeKind::Element(data) => {
            out.push('<');
            out.push_str(&data.tag_name);
            for attr in &data.attrs {
                out.push(' ');
                out.push_str(&attr.local_name);
                out.push_str("=\"");
                escape_html_attr(&attr.value, out);
                out.push('"');
            }
            out.push('>');
            if data.namespace_uri == HTML_NAMESPACE && is_void_html_element(&data.tag_name) {
                return;
            }
            if let Some(tmpl_doc) = data.template_contents {
                serialize_inner_html(dom, tmpl_doc, out);
            } else {
                serialize_inner_html(dom, nid, out);
            }
            out.push_str("</");
            out.push_str(&data.tag_name);
            out.push('>');
        }
    }
}

/// Imports a parsed node subtree from `src` into `dst` (used by `innerHTML` and `importNode`).
pub fn import_subtree(
    src: &DocumentTree,
    src_id: NodeId,
    dst: &mut DocumentTree,
) -> Option<NodeId> {
    let node = src.node(src_id)?.clone();
    let new_id = match node.kind {
        NodeKind::Text(s) => dst.create_text(&s),
        NodeKind::Comment(s) => dst.create_comment(&s),
        NodeKind::Doctype {
            name,
            public_id,
            system_id,
        } => dst.create_doctype(&name, &public_id, &system_id),
        NodeKind::Element(data) => {
            let is_tmpl = data.template_contents.is_some();
            let eid = dst.create_element_with_attrs(
                &data.tag_name,
                Some(&data.namespace_uri),
                data.prefix.as_deref(),
                data.attrs,
                is_tmpl,
            );
            if let Some(src_tmpl_doc) = data.template_contents
                && let Some(dst_tmpl_doc) = dst.template_contents(eid)
            {
                for &cid in src.children(src_tmpl_doc) {
                    if let Some(imp) = import_subtree(src, cid, dst) {
                        let _ = dst.append_child(dst_tmpl_doc, imp);
                    }
                }
            }
            eid
        }
        NodeKind::Document => return None,
    };
    for &cid in src.children(src_id) {
        if let Some(imp) = import_subtree(src, cid, dst) {
            let _ = dst.append_child(new_id, imp);
        }
    }
    Some(new_id)
}

pub fn set_inner_html_on_node(scope: &mut v8::PinScope<'_, '_>, nid: NodeId, html: &str) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let context_tag = {
        let r = rt.0.borrow();
        r.dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .map(|d| d.tag_name.clone())
            .unwrap_or_else(|| "div".to_string())
    };
    let frag_tree = parse_html_fragment(html, &context_tag);
    // html5ever `parse_fragment` wraps parsed children inside an implicit `<html>` root element.
    let frag_roots: Vec<NodeId> = match frag_tree.document_element() {
        Some(html_el) => frag_tree.children(html_el).to_vec(),
        None => frag_tree.children(frag_tree.root_node_id()).to_vec(),
    };

    let old_children = rt.0.borrow().dom.children(nid).to_vec();
    for old in old_children {
        let _ = rt.0.borrow_mut().dom.remove_child(nid, old);
        sync_connected_wrapper_pin(scope, old);
    }
    let mut new_ids = Vec::new();
    {
        let mut r = rt.0.borrow_mut();
        for src_cid in frag_roots {
            if let Some(imported) = import_subtree(&frag_tree, src_cid, &mut r.dom)
                && r.dom.append_child(nid, imported).is_ok()
            {
                new_ids.push(imported);
            }
        }
        r.microtask_dirty = true;
    }
    for id in new_ids {
        sync_connected_wrapper_pin(scope, id);
    }
}

fn el_get_inner_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut out = String::new();
    serialize_inner_html(&rt.0.borrow().dom, nid, &mut out);
    rv.set(v8_str(scope, &out).into());
}

fn el_set_inner_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let html = to_rust_string(scope, args.get(0));
    set_inner_html_on_node(scope, nid, &html);
}

fn el_get_outer_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let mut out = String::new();
    serialize_outer_html(&rt.0.borrow().dom, nid, &mut out);
    rv.set(v8_str(scope, &out).into());
}

fn el_set_outer_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let html = to_rust_string(scope, args.get(0));
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let (parent_opt, context_tag) = {
        let r = rt.0.borrow();
        let p = r.dom.parent(nid);
        let tag = p
            .and_then(|pid| {
                r.dom
                    .node(pid)?
                    .as_element_data()
                    .map(|d| d.tag_name.clone())
            })
            .unwrap_or_else(|| "body".to_string());
        (p, tag)
    };
    let Some(parent) = parent_opt else {
        return;
    };
    let frag_tree = parse_html_fragment(&html, &context_tag);
    let frag_roots: Vec<NodeId> = match frag_tree.document_element() {
        Some(html_el) => frag_tree.children(html_el).to_vec(),
        None => frag_tree.children(frag_tree.root_node_id()).to_vec(),
    };
    let mut inserted = Vec::new();
    {
        let mut r = rt.0.borrow_mut();
        for src_cid in frag_roots {
            if let Some(imp) = import_subtree(&frag_tree, src_cid, &mut r.dom)
                && r.dom.insert_before(parent, imp, Some(nid)).is_ok()
            {
                inserted.push(imp);
            }
        }
        let _ = r.dom.remove_child(parent, nid);
        r.microtask_dirty = true;
    }
    sync_connected_wrapper_pin(scope, nid);
    for id in inserted {
        sync_connected_wrapper_pin(scope, id);
    }
}

pub fn compute_element_bounding_rect(
    scope: &mut v8::PinScope<'_, '_>,
    nid: NodeId,
) -> (f64, f64, f64, f64) {
    crate::core_dom::observers::route_pending_dom_mutations(scope);
    let Some(rt) = get_runtime(scope) else {
        return (0.0, 0.0, 0.0, 0.0);
    };
    let mut r = rt.0.borrow_mut();
    let conn = is_node_connected(&r.dom, r.dom.root_node_id(), nid);
    if !conn {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let frame = {
        let crate::bridge::RealmRuntime {
            ref mut dom,
            ref mut styles,
            ..
        } = *r;
        styles.resolve_styles(dom, &[]);
        let mut measurer = layout_fc::text::ParleyTextMeasurer::new();
        layout_and_paint_document(
            dom,
            styles,
            browser_abi::layout::LayoutSize {
                width: 1024.0,
                height: 768.0,
            },
            &mut measurer,
        )
    };
    if let Some(b) = find_layout_box(&frame.root_box, nid) {
        let rect = b.border_box;
        (
            f64::from(rect.origin.x),
            f64::from(rect.origin.y),
            f64::from(rect.size.width),
            f64::from(rect.size.height),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}

fn find_layout_box(
    b: &browser_abi::layout::LayoutBox,
    nid: NodeId,
) -> Option<&browser_abi::layout::LayoutBox> {
    if b.node == nid {
        return Some(b);
    }
    for child in &b.children {
        if let Some(found) = find_layout_box(child, nid) {
            return Some(found);
        }
    }
    None
}

fn el_get_bounding_client_rect(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let (x, y, w, h) = compute_element_bounding_rect(scope, nid);
    if let Some(rect) = create_dom_rect(scope, x, y, w, h) {
        rv.set(rect.into());
    }
}

// --- HTMLElement / HTMLTemplateElement / HTMLSlotElement ---

fn html_el_get_title(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()?
                .attr("title")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn html_el_set_title(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "title", None, Some(&val));
    }
}

fn html_el_get_hidden(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let hidden = get_runtime(scope).is_some_and(|rt| {
        rt.0.borrow()
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| d.attr("hidden").is_some())
    });
    rv.set(v8::Boolean::new(scope, hidden).into());
}

fn html_el_set_hidden(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let b = args.get(0).boolean_value(scope);
    if let Some(rt) = get_runtime(scope) {
        let val = if b { Some("") } else { None };
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "hidden", None, val);
    }
}

fn html_el_get_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(nid) = unwrap_element_id(scope, this) else {
        return;
    };
    if let Some(cached) = get_private_val(scope, this, "__el_style__") {
        rv.set(cached);
        return;
    }
    if let Some(decl) = crate::core_dom::window::create_inline_style_declaration(scope, nid) {
        set_private_val(scope, this, "__el_style__", decl.into());
        rv.set(decl.into());
    }
}

fn html_el_click(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if unwrap_element_id(scope, this).is_none() {
        return;
    }
    if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(ev) = crate::core_dom::event_target::create_event_instance(
            scope, &reg_w.0, "click", true, true, true, false,
        )
    {
        let _ = crate::core_dom::event_target::dispatch_event_on_target(scope, this, ev);
    }
}

fn html_el_focus(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    if let Some(rt) = get_runtime(scope) {
        let mut r = rt.0.borrow_mut();
        let cur = r
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .map(|d| d.state)
            .unwrap_or_default();
        r.dom
            .set_element_state(nid, cur | browser_abi::dom::ElementState::FOCUS);
    }
}

fn html_el_blur(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    if let Some(rt) = get_runtime(scope) {
        let mut r = rt.0.borrow_mut();
        let cur = r
            .dom
            .node(nid)
            .and_then(|n| n.as_element_data())
            .map(|d| d.state)
            .unwrap_or_default();
        r.dom
            .set_element_state(nid, cur - browser_abi::dom::ElementState::FOCUS);
    }
}

fn tpl_get_content(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let tmpl_doc = rt.0.borrow().dom.template_contents(nid);
    if let Some(doc_id) = tmpl_doc {
        let aux = DomAuxStateHandle::ensure(scope);
        aux.0.borrow_mut().fragment_nodes.insert(doc_id);
        if let Some(obj) = get_or_create_node_wrapper(scope, doc_id) {
            rv.set(obj.into());
            return;
        }
    }
    rv.set(v8::null(scope).into());
}

fn slot_get_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(nid)?
                .as_element_data()?
                .attr("name")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn slot_set_name(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(nid, "name", None, Some(&val));
    }
}

fn collect_assigned_nodes_for_slot(
    scope: &mut v8::PinScope<'_, '_>,
    slot_id: NodeId,
    elements_only: bool,
) -> Vec<NodeId> {
    let Some(rt) = get_runtime(scope) else {
        return Vec::new();
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let r = rt.0.borrow();
    let aux_b = aux.0.borrow();
    let slot_name = r
        .dom
        .node(slot_id)
        .and_then(|n| n.as_element_data())
        .and_then(|d| d.attr("name"))
        .unwrap_or("");
    // Find enclosing ShadowRoot.
    let mut cur = Some(slot_id);
    let mut sr_id = None;
    while let Some(cid) = cur {
        if aux_b.shadow_roots.contains_key(&cid) {
            sr_id = Some(cid);
            break;
        }
        cur = r.dom.parent(cid);
    }
    let Some(sr) = sr_id else {
        return Vec::new();
    };
    let Some(meta) = aux_b.shadow_roots.get(&sr) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &host_child in r.dom.children(meta.host) {
        let Some(node) = r.dom.node(host_child) else {
            continue;
        };
        if let Some(data) = node.as_element_data() {
            let child_slot = data.attr("slot").unwrap_or("");
            if child_slot == slot_name {
                out.push(host_child);
            }
        } else if !elements_only && slot_name.is_empty() && matches!(node.kind, NodeKind::Text(_)) {
            out.push(host_child);
        }
    }
    out
}

fn slot_assigned_nodes(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let nodes = collect_assigned_nodes_for_slot(scope, nid, false);
    let arr = v8::Array::new(scope, nodes.len() as i32);
    for (i, id) in nodes.into_iter().enumerate() {
        if let Some(w) = get_or_create_node_wrapper(scope, id) {
            let _ = arr.set_index(scope, i as u32, w.into());
        }
    }
    rv.set(arr.into());
}

fn slot_assigned_elements(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_element_id(scope, args.this()) else {
        return;
    };
    let nodes = collect_assigned_nodes_for_slot(scope, nid, true);
    let arr = v8::Array::new(scope, nodes.len() as i32);
    for (i, id) in nodes.into_iter().enumerate() {
        if let Some(w) = get_or_create_node_wrapper(scope, id) {
            let _ = arr.set_index(scope, i as u32, w.into());
        }
    }
    rv.set(arr.into());
}

// --- ParentNode / ChildNode / NonDocumentTypeChildNode ---

fn parent_get_children(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    if let Some(col) = create_html_collection(scope, nid, "children", "") {
        rv.set(col.into());
    }
}

fn parent_get_first_element_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let first = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        r.dom
            .children(nid)
            .iter()
            .copied()
            .find(|&cid| r.dom.node(cid).is_some_and(DomNode::is_element))
    });
    match first.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn parent_get_last_element_child(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let last = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        r.dom
            .children(nid)
            .iter()
            .copied()
            .rev()
            .find(|&cid| r.dom.node(cid).is_some_and(DomNode::is_element))
    });
    match last.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn parent_get_child_element_count(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let count = get_runtime(scope)
        .map(|rt| {
            let r = rt.0.borrow();
            r.dom
                .children(nid)
                .iter()
                .filter(|&&cid| r.dom.node(cid).is_some_and(DomNode::is_element))
                .count() as u32
        })
        .unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, count).into());
}

fn convert_nodes_or_strings(
    scope: &mut v8::PinScope<'_, '_>,
    args: &v8::FunctionCallbackArguments,
) -> Option<NodeId> {
    let rt = get_runtime(scope)?;
    let aux = DomAuxStateHandle::ensure(scope);
    let frag_id = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().fragment_nodes.insert(frag_id);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(frag_id, NodeKind::Document));
    for i in 0..args.length() {
        let v = args.get(i);
        let child_id = if let Ok(obj) = v8::Local::<v8::Object>::try_from(v)
            && let Some(nid) = unwrap_node_id(scope, obj)
        {
            nid
        } else {
            let txt = to_rust_string(scope, v);
            rt.0.borrow_mut().dom.create_text(&txt)
        };
        if aux.0.borrow().is_fragment(child_id) {
            let sub = rt.0.borrow().dom.children(child_id).to_vec();
            for s in sub {
                let _ = rt.0.borrow_mut().dom.append_child(frag_id, s);
            }
        } else {
            let _ = rt.0.borrow_mut().dom.append_child(frag_id, child_id);
        }
    }
    Some(frag_id)
}

fn parent_prepend(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(frag) = convert_nodes_or_strings(scope, &args) else {
        return;
    };
    let first =
        get_runtime(scope).and_then(|rt| rt.0.borrow().dom.children(parent).first().copied());
    let _ = pre_insert_node(scope, parent, frag, first);
}

fn parent_append(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(frag) = convert_nodes_or_strings(scope, &args) else {
        return;
    };
    let _ = pre_insert_node(scope, parent, frag, None);
}

fn parent_replace_children(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(parent) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(frag) = convert_nodes_or_strings(scope, &args) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let old = rt.0.borrow().dom.children(parent).to_vec();
    for cid in old {
        let _ = rt.0.borrow_mut().dom.remove_child(parent, cid);
        sync_connected_wrapper_pin(scope, cid);
    }
    let _ = pre_insert_node(scope, parent, frag, None);
}

fn parent_query_selector(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((kind, id)) = verify_wrapper_kind(scope, args.this()) else {
        return;
    };
    if !kind.is_node() {
        return;
    }
    let sel_str = to_rust_string(scope, args.get(0));
    let Ok(list) = parse_selector_list(&sel_str) else {
        throw_dom_exception(
            scope,
            "SyntaxError",
            &format!("Invalid selector: {sel_str}"),
        );
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = NodeId(id);
    let found = {
        let r = rt.0.borrow();
        if nid == r.dom.root_node_id() {
            query_selector_document(&r.dom, &list, &MatchContext::new())
        } else {
            query_selector(&r.dom, nid, &list, &MatchContext::new())
        }
    };
    match found.and_then(|eid| get_or_create_node_wrapper(scope, eid)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn parent_query_selector_all(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some((kind, id)) = verify_wrapper_kind(scope, args.this()) else {
        return;
    };
    if !kind.is_node() {
        return;
    }
    let sel_str = to_rust_string(scope, args.get(0));
    let Ok(list) = parse_selector_list(&sel_str) else {
        throw_dom_exception(
            scope,
            "SyntaxError",
            &format!("Invalid selector: {sel_str}"),
        );
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = NodeId(id);
    let found = {
        let r = rt.0.borrow();
        if nid == r.dom.root_node_id() {
            query_selector_all_document(&r.dom, &list, &MatchContext::new())
        } else {
            query_selector_all(&r.dom, nid, &list, &MatchContext::new())
        }
    };
    if let Some(nl) = create_static_node_list(scope, &found) {
        rv.set(nl.into());
    }
}

fn child_before(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(parent) = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.parent(nid)) else {
        return;
    };
    if let Some(frag) = convert_nodes_or_strings(scope, &args) {
        let _ = pre_insert_node(scope, parent, frag, Some(nid));
    }
}

fn child_after(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some((parent, next)) = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        Some((r.dom.parent(nid)?, r.dom.node(nid)?.next_sibling))
    }) else {
        return;
    };
    if let Some(frag) = convert_nodes_or_strings(scope, &args) {
        let _ = pre_insert_node(scope, parent, frag, next);
    }
}

fn child_replace_with(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(parent) = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.parent(nid)) else {
        return;
    };
    if let Some(frag) = convert_nodes_or_strings(scope, &args)
        && pre_insert_node(scope, parent, frag, Some(nid))
        && let Some(rt) = get_runtime(scope)
    {
        let _ = rt.0.borrow_mut().dom.remove_child(parent, nid);
        sync_connected_wrapper_pin(scope, nid);
    }
}

fn child_remove(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let parent = rt.0.borrow().dom.parent(nid);
    if let Some(p) = parent {
        let _ = rt.0.borrow_mut().dom.remove_child(p, nid);
        rt.0.borrow_mut().microtask_dirty = true;
        sync_connected_wrapper_pin(scope, nid);
    }
}

fn non_doctype_prev_el_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let prev = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        let mut cur = r.dom.node(nid)?.prev_sibling.get();
        while let Some(id) = cur {
            if r.dom.node(id)?.is_element() {
                return Some(id);
            }
            cur = r.dom.node(id)?.prev_sibling.get();
        }
        None
    });
    match prev.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn non_doctype_next_el_sibling(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(nid) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let next = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        let mut cur = r.dom.node(nid)?.next_sibling;
        while let Some(id) = cur {
            if r.dom.node(id)?.is_element() {
                return Some(id);
            }
            cur = r.dom.node(id)?.next_sibling;
        }
        None
    });
    match next.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

// --- Document methods & properties ---

fn doc_get_implementation(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(cached) = get_private_val(scope, this, "__doc_impl__") {
        rv.set(cached);
        return;
    }
    if let Some(obj) = crate::core_dom::shadow_range::create_dom_implementation(scope) {
        set_private_val(scope, this, "__doc_impl__", obj.into());
        rv.set(obj.into());
    }
}

fn doc_get_url(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let url = get_runtime(scope)
        .map(|rt| rt.0.borrow().document_url.to_string())
        .unwrap_or_else(|| "about:blank".to_string());
    rv.set(v8_str(scope, &url).into());
}

fn doc_get_compat_mode(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let mode = get_runtime(scope)
        .map(|rt| match rt.0.borrow().dom.quirks_mode() {
            QuirksMode::Quirks => "BackCompat",
            _ => "CSS1Compat",
        })
        .unwrap_or("CSS1Compat");
    rv.set(v8_str(scope, mode).into());
}

fn doc_get_charset(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "UTF-8").into());
}

fn doc_get_content_type(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "text/html").into());
}

fn doc_get_doctype(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let dt = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        r.dom.children(doc_id).iter().copied().find(|&cid| {
            matches!(
                r.dom.node(cid).map(|n| &n.kind),
                Some(NodeKind::Doctype { .. })
            )
        })
    });
    match dt.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn doc_get_document_element(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let doc_el = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        r.dom
            .children(doc_id)
            .iter()
            .copied()
            .find(|&cid| r.dom.node(cid).is_some_and(DomNode::is_element))
    });
    match doc_el.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn find_first_element_by_tag(dom: &DocumentTree, root: NodeId, tag: &str) -> Option<NodeId> {
    let mut out = Vec::new();
    collect_matching_elements_dfs(dom, root, &mut out, |d| {
        d.tag_name.eq_ignore_ascii_case(tag)
    });
    out.into_iter().next()
}

fn doc_get_title(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    if let Some(t) = aux.0.borrow().document_titles.get(&doc_id) {
        rv.set(v8_str(scope, t).into());
        return;
    }
    let title = get_runtime(scope)
        .and_then(|rt| {
            let r = rt.0.borrow();
            let tid = find_first_element_by_tag(&r.dom, doc_id, "title")?;
            let mut s = String::new();
            collect_descendant_text(&r.dom, tid, &mut s);
            Some(s.trim().to_string())
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &title).into());
}

fn doc_set_title(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    let aux = DomAuxStateHandle::ensure(scope);
    aux.0
        .borrow_mut()
        .document_titles
        .insert(doc_id, val.clone());
    if let Some(rt) = get_runtime(scope) {
        let tid = {
            let r = rt.0.borrow();
            find_first_element_by_tag(&r.dom, doc_id, "title")
        };
        if let Some(tid) = tid {
            rt.0.borrow_mut().dom.set_text(tid, &val);
        }
    }
}

fn doc_get_head(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let head = get_runtime(scope)
        .and_then(|rt| find_first_element_by_tag(&rt.0.borrow().dom, doc_id, "head"));
    match head.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn doc_get_body(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let body = get_runtime(scope)
        .and_then(|rt| find_first_element_by_tag(&rt.0.borrow().dom, doc_id, "body"));
    match body.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn doc_set_body(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let Ok(new_body_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Failed to set 'body': value is not an Element.");
        return;
    };
    let Some(new_body) = unwrap_element_id(scope, new_body_obj) else {
        throw_type_error(scope, "Failed to set 'body': value is not an Element.");
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let (doc_el, old_body) = {
        let r = rt.0.borrow();
        let de = r
            .dom
            .children(doc_id)
            .iter()
            .copied()
            .find(|&cid| r.dom.node(cid).is_some_and(DomNode::is_element));
        let ob = find_first_element_by_tag(&r.dom, doc_id, "body");
        (de, ob)
    };
    let Some(html_id) = doc_el else {
        throw_dom_exception(scope, "HierarchyRequestError", "No documentElement.");
        return;
    };
    if let Some(ob) = old_body {
        let _ =
            rt.0.borrow_mut()
                .dom
                .insert_before(html_id, new_body, Some(ob));
        let _ = rt.0.borrow_mut().dom.remove_child(html_id, ob);
    } else {
        let _ = rt.0.borrow_mut().dom.append_child(html_id, new_body);
    }
    sync_connected_wrapper_pin(scope, new_body);
}

fn doc_get_element_by_id(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(doc_id) = unwrap_node_id(scope, args.this()) else {
        return;
    };
    let target_id = to_rust_string(scope, args.get(0));
    if target_id.is_empty() {
        rv.set(v8::null(scope).into());
        return;
    }
    let found = get_runtime(scope).and_then(|rt| {
        let r = rt.0.borrow();
        let mut out = Vec::new();
        collect_matching_elements_dfs(&r.dom, doc_id, &mut out, |d| {
            d.id() == Some(target_id.as_str())
        });
        out.into_iter().next()
    });
    match found.and_then(|id| get_or_create_node_wrapper(scope, id)) {
        Some(obj) => rv.set(obj.into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn doc_create_element(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to execute 'createElement': 1 argument required.",
        );
        return;
    }
    let tag = to_rust_string(scope, args.get(0));
    if tag.is_empty() || tag.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(scope, "InvalidCharacterError", "Invalid element tag name.");
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = rt.0.borrow_mut().dom.create_element(&tag, None);
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn doc_create_element_ns(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 2 {
        throw_type_error(
            scope,
            "Failed to execute 'createElementNS': 2 arguments required.",
        );
        return;
    }
    let ns_v = args.get(0);
    let ns = if ns_v.is_null() || ns_v.is_undefined() {
        ""
    } else {
        &to_rust_string(scope, ns_v)
    };
    let qname = to_rust_string(scope, args.get(1));
    if qname.is_empty() || qname.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(scope, "InvalidCharacterError", "Invalid qualified name.");
        return;
    }
    let (prefix, local) = match qname.split_once(':') {
        Some((p, l)) => (Some(p), l),
        None => (None, qname.as_str()),
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let is_tmpl = ns == HTML_NAMESPACE && local.eq_ignore_ascii_case("template");
    let nid = rt.0.borrow_mut().dom.create_element_with_attrs(
        local,
        Some(ns),
        prefix,
        Vec::new(),
        is_tmpl,
    );
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn doc_create_document_fragment(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let aux = DomAuxStateHandle::ensure(scope);
    let nid = aux.0.borrow_mut().alloc_aux_node_id();
    aux.0.borrow_mut().fragment_nodes.insert(nid);
    rt.0.borrow_mut()
        .dom
        .heap_mut()
        .insert_node(DomNode::new(nid, NodeKind::Document));
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn doc_create_text_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let data = to_rust_string(scope, args.get(0));
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = rt.0.borrow_mut().dom.create_text(&data);
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn doc_create_comment(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let data = to_rust_string(scope, args.get(0));
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = rt.0.borrow_mut().dom.create_comment(&data);
    if let Some(obj) = get_or_create_node_wrapper(scope, nid) {
        rv.set(obj.into());
    }
}

fn doc_create_attribute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let name = to_rust_string(scope, args.get(0)).to_ascii_lowercase();
    if name.is_empty() || name.chars().any(|c| c.is_ascii_whitespace()) {
        throw_dom_exception(scope, "InvalidCharacterError", "Invalid attribute name.");
        return;
    }
    if let Some(obj) = create_attr_object(scope, None, None, &name, "") {
        rv.set(obj.into());
    }
}

fn doc_import_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(node_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let Some((kind, id)) = verify_wrapper_kind(scope, node_obj) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    if kind == DomWrapperKind::Document || kind == DomWrapperKind::ShadowRoot {
        throw_dom_exception(
            scope,
            "NotSupportedError",
            "Document and ShadowRoot nodes cannot be imported.",
        );
        return;
    }
    let subtree = args.get(1).boolean_value(scope);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let nid = NodeId(id);
    let cloned = if subtree {
        rt.0.borrow_mut().dom.deep_clone(nid)
    } else {
        let mut r = rt.0.borrow_mut();
        match r.dom.node(nid).cloned().map(|n| n.kind) {
            Some(NodeKind::Element(d)) => r.dom.create_element_with_attrs(
                &d.tag_name,
                Some(&d.namespace_uri),
                d.prefix.as_deref(),
                d.attrs,
                d.template_contents.is_some(),
            ),
            Some(NodeKind::Text(t)) => r.dom.create_text(&t),
            Some(NodeKind::Comment(c)) => r.dom.create_comment(&c),
            Some(NodeKind::Doctype {
                name,
                public_id,
                system_id,
            }) => r.dom.create_doctype(&name, &public_id, &system_id),
            _ => return,
        }
    };
    if let Some(obj) = get_or_create_node_wrapper(scope, cloned) {
        rv.set(obj.into());
    }
}

fn doc_adopt_node(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Ok(node_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    let Some((kind, id)) = verify_wrapper_kind(scope, node_obj) else {
        throw_type_error(scope, "Parameter 1 is not of type 'Node'.");
        return;
    };
    if kind == DomWrapperKind::Document || kind == DomWrapperKind::ShadowRoot {
        throw_dom_exception(
            scope,
            "NotSupportedError",
            "Document and ShadowRoot nodes cannot be adopted.",
        );
        return;
    }
    let nid = NodeId(id);
    if let Some(rt) = get_runtime(scope) {
        let p = rt.0.borrow().dom.parent(nid);
        if let Some(pid) = p {
            let _ = rt.0.borrow_mut().dom.remove_child(pid, nid);
            sync_connected_wrapper_pin(scope, nid);
        }
    }
    rv.set(node_obj.into());
}
