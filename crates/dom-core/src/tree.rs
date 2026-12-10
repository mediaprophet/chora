//! Clean-room Oilpan-backed DOM tree, `DomElement`, `DomTreeView`, and `DomMutationSink`.

use core::ffi::CStr;
use std::fmt;
use std::mem::size_of;

use browser_abi::dom::{
    DispatchEvent, DocumentId, DomElement, DomMutation, DomMutationSink, ElementState,
    EventDispatch, EventTargetId, NodeId,
};
use browser_abi::gc::{
    GcHeapStats, GcObject, GcSlotKind, GcStackState, GcTraced, GcVisitor, GcWrapperTag,
};
use css_selectors::DomTreeView;

use crate::events::{EventDispatchState, EventHandler};
use crate::gc_heap::{DOM_NODE_GC_TAG, LISTENER_SLOT_GC_TAG, OilpanDomHeap, WeakMember};

pub const HTML_NAMESPACE: &str = "http://www.w3.org/1999/xhtml";

/// Document quirks mode determined during HTML parsing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuirksMode {
    #[default]
    NoQuirks,
    LimitedQuirks,
    Quirks,
}

/// Errors returned by DOM tree structural mutations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DomError {
    NodeNotFound(NodeId),
    HierarchyRequest(String),
    NotFound(String),
}

impl fmt::Display for DomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NodeNotFound(id) => write!(f, "DOM node {id:?} not found"),
            Self::HierarchyRequest(msg) => write!(f, "HierarchyRequestError: {msg}"),
            Self::NotFound(msg) => write!(f, "NotFoundError: {msg}"),
        }
    }
}

impl std::error::Error for DomError {}

/// Single DOM attribute on an element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomAttribute {
    pub namespace_uri: Option<String>,
    pub local_name: String,
    pub value: String,
}

/// Element metadata stored inside `NodeKind::Element`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementData {
    pub tag_name: String,
    pub namespace_uri: String,
    pub prefix: Option<String>,
    pub attrs: Vec<DomAttribute>,
    pub state: ElementState,
    pub template_contents: Option<NodeId>,
    pub mathml_annotation_xml_integration_point: bool,
    pub(crate) id_cache: Option<String>,
    pub(crate) classes_cache: Vec<String>,
}

impl ElementData {
    pub fn new(
        tag_name: impl Into<String>,
        namespace_uri: impl Into<String>,
        prefix: Option<String>,
    ) -> Self {
        Self {
            tag_name: tag_name.into(),
            namespace_uri: namespace_uri.into(),
            prefix,
            attrs: Vec::new(),
            state: ElementState::empty(),
            template_contents: None,
            mathml_annotation_xml_integration_point: false,
            id_cache: None,
            classes_cache: Vec::new(),
        }
    }

    pub fn rebuild_caches(&mut self) {
        self.id_cache = None;
        self.classes_cache.clear();
        for attr in &self.attrs {
            if attr.namespace_uri.is_none() {
                if attr.local_name.eq_ignore_ascii_case("id") {
                    if !attr.value.is_empty() {
                        self.id_cache = Some(attr.value.clone());
                    }
                } else if attr.local_name.eq_ignore_ascii_case("class") {
                    for cls in attr
                        .value
                        .split(is_ascii_whitespace)
                        .filter(|s| !s.is_empty())
                    {
                        self.classes_cache.push(cls.to_string());
                    }
                }
            }
        }
    }

    #[inline]
    pub fn id(&self) -> Option<&str> {
        self.id_cache.as_deref()
    }

    #[inline]
    pub fn classes(&self) -> &[String] {
        &self.classes_cache
    }

    pub fn attr(&self, name: &str) -> Option<&str> {
        let is_html = self.namespace_uri == HTML_NAMESPACE;
        self.attrs
            .iter()
            .find(|a| {
                a.namespace_uri.is_none()
                    && if is_html {
                        a.local_name.eq_ignore_ascii_case(name)
                    } else {
                        a.local_name == name
                    }
            })
            .map(|a| a.value.as_str())
    }

    pub fn attr_ns(&self, ns: Option<&str>, local_name: &str) -> Option<&str> {
        let is_html = self.namespace_uri == HTML_NAMESPACE && ns.is_none();
        self.attrs
            .iter()
            .find(|a| {
                a.namespace_uri.as_deref() == ns
                    && if is_html {
                        a.local_name.eq_ignore_ascii_case(local_name)
                    } else {
                        a.local_name == local_name
                    }
            })
            .map(|a| a.value.as_str())
    }

    pub fn attr_values_any_ns(&self, local_name: &str) -> Vec<&str> {
        let is_html = self.namespace_uri == HTML_NAMESPACE;
        self.attrs
            .iter()
            .filter(|a| {
                if is_html && a.namespace_uri.is_none() {
                    a.local_name.eq_ignore_ascii_case(local_name)
                } else {
                    a.local_name == local_name
                }
            })
            .map(|a| a.value.as_str())
            .collect()
    }
}

#[inline]
fn is_ascii_whitespace(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0C')
}

/// Discriminated node payload stored inside `DomNode`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Document,
    Doctype {
        name: String,
        public_id: String,
        system_id: String,
    },
    Element(ElementData),
    Text(String),
    Comment(String),
}

/// Read-only cached element view implementing frozen `browser_abi::dom::DomElement`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementNodeView {
    pub node_id: NodeId,
    pub tag_name: String,
    pub namespace_uri: String,
    pub id_cache: Option<String>,
    pub classes_cache: Vec<String>,
    pub attrs: Vec<DomAttribute>,
    pub parent_element: Option<NodeId>,
    pub prev_sibling_element: Option<NodeId>,
    pub next_sibling_element: Option<NodeId>,
    pub first_child_element: Option<NodeId>,
    pub last_child_element: Option<NodeId>,
    pub is_empty_element: bool,
    pub state: ElementState,
}

impl DomElement for ElementNodeView {
    #[inline]
    fn node_id(&self) -> NodeId {
        self.node_id
    }

    #[inline]
    fn tag_name(&self) -> &str {
        &self.tag_name
    }

    #[inline]
    fn namespace_uri(&self) -> Option<&str> {
        if self.namespace_uri.is_empty() {
            None
        } else {
            Some(&self.namespace_uri)
        }
    }

    #[inline]
    fn id(&self) -> Option<&str> {
        self.id_cache.as_deref()
    }

    #[inline]
    fn has_class(&self, class_name: &str) -> bool {
        self.classes_cache.iter().any(|c| c == class_name)
    }

    #[inline]
    fn class_list(&self) -> Vec<&str> {
        self.classes_cache.iter().map(String::as_str).collect()
    }

    fn attr(&self, name: &str) -> Option<&str> {
        let is_html = self.namespace_uri == HTML_NAMESPACE;
        self.attrs
            .iter()
            .find(|a| {
                a.namespace_uri.is_none()
                    && if is_html {
                        a.local_name.eq_ignore_ascii_case(name)
                    } else {
                        a.local_name == name
                    }
            })
            .map(|a| a.value.as_str())
    }

    #[inline]
    fn parent_element(&self) -> Option<NodeId> {
        self.parent_element
    }

    #[inline]
    fn prev_sibling_element(&self) -> Option<NodeId> {
        self.prev_sibling_element
    }

    #[inline]
    fn next_sibling_element(&self) -> Option<NodeId> {
        self.next_sibling_element
    }

    #[inline]
    fn first_child_element(&self) -> Option<NodeId> {
        self.first_child_element
    }

    #[inline]
    fn last_child_element(&self) -> Option<NodeId> {
        self.last_child_element
    }

    #[inline]
    fn is_empty_element(&self) -> bool {
        self.is_empty_element
    }

    #[inline]
    fn element_state(&self) -> ElementState {
        self.state
    }
}

/// Heap-managed DOM node participating in Oilpan tracing (`GcTraced` + `GcObject`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomNode {
    pub id: NodeId,
    pub kind: NodeKind,
    pub parent: WeakMember,
    pub prev_sibling: WeakMember,
    pub next_sibling: Option<NodeId>,
    pub children_ids: Vec<NodeId>,
    pub listener_slots: Vec<u64>,
    pub(crate) element_view: Option<ElementNodeView>,
}

impl DomNode {
    pub fn new(id: NodeId, kind: NodeKind) -> Self {
        let element_view = match &kind {
            NodeKind::Element(data) => Some(ElementNodeView {
                node_id: id,
                tag_name: data.tag_name.clone(),
                namespace_uri: data.namespace_uri.clone(),
                id_cache: data.id_cache.clone(),
                classes_cache: data.classes_cache.clone(),
                attrs: data.attrs.clone(),
                parent_element: None,
                prev_sibling_element: None,
                next_sibling_element: None,
                first_child_element: None,
                last_child_element: None,
                is_empty_element: true,
                state: data.state,
            }),
            _ => None,
        };
        Self {
            id,
            kind,
            parent: WeakMember::empty(),
            prev_sibling: WeakMember::empty(),
            next_sibling: None,
            children_ids: Vec::new(),
            listener_slots: Vec::new(),
            element_view,
        }
    }

    #[inline]
    pub fn is_element(&self) -> bool {
        matches!(self.kind, NodeKind::Element(_))
    }

    #[inline]
    pub fn as_element_data(&self) -> Option<&ElementData> {
        match &self.kind {
            NodeKind::Element(data) => Some(data),
            _ => None,
        }
    }

    #[inline]
    pub fn as_element_data_mut(&mut self) -> Option<&mut ElementData> {
        match &mut self.kind {
            NodeKind::Element(data) => Some(data),
            _ => None,
        }
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        let payload = match &self.kind {
            NodeKind::Document => 0,
            NodeKind::Doctype {
                name,
                public_id,
                system_id,
            } => name.capacity() + public_id.capacity() + system_id.capacity(),
            NodeKind::Text(s) | NodeKind::Comment(s) => s.capacity(),
            NodeKind::Element(data) => {
                data.tag_name.capacity()
                    + data.namespace_uri.capacity()
                    + data
                        .attrs
                        .iter()
                        .map(|a| a.local_name.capacity() + a.value.capacity())
                        .sum::<usize>()
            }
        };
        size_of::<Self>()
            + payload
            + self.children_ids.capacity() * size_of::<NodeId>()
            + self.listener_slots.capacity() * size_of::<u64>()
    }
}

impl GcTraced for DomNode {
    fn trace(&self, visitor: &mut dyn GcVisitor) {
        for &child in &self.children_ids {
            visitor.visit_slot(
                GcWrapperTag(DOM_NODE_GC_TAG),
                child.0,
                GcSlotKind::StrongMember,
            );
        }
        if let NodeKind::Element(data) = &self.kind
            && let Some(template_doc) = data.template_contents
        {
            visitor.visit_slot(
                GcWrapperTag(DOM_NODE_GC_TAG),
                template_doc.0,
                GcSlotKind::StrongMember,
            );
        }
        for &slot_id in &self.listener_slots {
            visitor.visit_slot(
                GcWrapperTag(LISTENER_SLOT_GC_TAG),
                slot_id,
                GcSlotKind::StrongMember,
            );
        }
        self.parent.trace(visitor);
        self.prev_sibling.trace(visitor);
    }
}

impl GcObject for DomNode {
    fn gc_type_name(&self) -> &'static CStr {
        c"DomNode"
    }
}

/// Primary Oilpan-backed DOM document tree.
pub struct DocumentTree {
    document_id: DocumentId,
    root_node_id: NodeId,
    next_node_id: u64,
    heap: OilpanDomHeap,
    mutations: Vec<DomMutation>,
    events: EventDispatchState,
    quirks_mode: QuirksMode,
    is_html: bool,
}

impl Default for DocumentTree {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DocumentTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DocumentTree")
            .field("document_id", &self.document_id)
            .field("root_node_id", &self.root_node_id)
            .field("quirks_mode", &self.quirks_mode)
            .field("heap", &self.heap)
            .field("pending_mutations", &self.mutations.len())
            .finish()
    }
}

impl DocumentTree {
    pub fn new() -> Self {
        let doc_id = DocumentId(1);
        let root_id = NodeId(1);
        let mut heap = OilpanDomHeap::new();
        heap.insert_node(DomNode::new(root_id, NodeKind::Document));
        heap.add_root(root_id);
        Self {
            document_id: doc_id,
            root_node_id: root_id,
            next_node_id: 2,
            heap,
            mutations: Vec::new(),
            events: EventDispatchState::new(),
            quirks_mode: QuirksMode::NoQuirks,
            is_html: true,
        }
    }

    #[inline]
    pub fn document_id(&self) -> DocumentId {
        self.document_id
    }

    #[inline]
    pub fn root_node_id(&self) -> NodeId {
        self.root_node_id
    }

    pub fn document_element(&self) -> Option<NodeId> {
        let root = self.heap.get_node(self.root_node_id)?;
        root.children_ids
            .iter()
            .copied()
            .find(|&cid| self.heap.get_node(cid).is_some_and(DomNode::is_element))
    }

    #[inline]
    pub fn node(&self, id: NodeId) -> Option<&DomNode> {
        self.heap.get_node(id)
    }

    #[inline]
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut DomNode> {
        self.heap.get_node_mut(id)
    }

    pub fn children(&self, id: NodeId) -> &[NodeId] {
        self.heap
            .get_node(id)
            .map(|n| n.children_ids.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.heap.get_node(id).and_then(|n| n.parent.get())
    }

    pub fn text_content(&self, id: NodeId) -> Option<&str> {
        match &self.heap.get_node(id)?.kind {
            NodeKind::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn create_element(&mut self, tag: &str, ns: Option<&str>) -> NodeId {
        let is_template =
            ns.unwrap_or(HTML_NAMESPACE) == HTML_NAMESPACE && tag.eq_ignore_ascii_case("template");
        self.create_element_with_attrs(tag, ns, None, Vec::new(), is_template)
    }

    pub fn create_element_with_attrs(
        &mut self,
        tag: &str,
        ns: Option<&str>,
        prefix: Option<&str>,
        attrs: Vec<DomAttribute>,
        is_template: bool,
    ) -> NodeId {
        let id = self.alloc_node_id();
        let namespace_uri = ns.unwrap_or(HTML_NAMESPACE).to_string();
        let normalized_tag = if namespace_uri == HTML_NAMESPACE {
            tag.to_ascii_lowercase()
        } else {
            tag.to_string()
        };
        let mut data = ElementData::new(normalized_tag, namespace_uri, prefix.map(str::to_string));
        data.attrs = attrs;
        data.rebuild_caches();

        if is_template {
            let tmpl_root = self.alloc_node_id();
            self.heap
                .insert_node(DomNode::new(tmpl_root, NodeKind::Document));
            data.template_contents = Some(tmpl_root);
        }

        self.heap
            .insert_node(DomNode::new(id, NodeKind::Element(data)));
        self.sync_element_view(id);
        id
    }

    pub fn create_text(&mut self, text: &str) -> NodeId {
        let id = self.alloc_node_id();
        self.heap
            .insert_node(DomNode::new(id, NodeKind::Text(text.to_string())));
        id
    }

    pub fn create_comment(&mut self, text: &str) -> NodeId {
        let id = self.alloc_node_id();
        self.heap
            .insert_node(DomNode::new(id, NodeKind::Comment(text.to_string())));
        id
    }

    pub fn create_doctype(&mut self, name: &str, public_id: &str, system_id: &str) -> NodeId {
        let id = self.alloc_node_id();
        self.heap.insert_node(DomNode::new(
            id,
            NodeKind::Doctype {
                name: name.to_string(),
                public_id: public_id.to_string(),
                system_id: system_id.to_string(),
            },
        ));
        id
    }

    pub fn deep_clone(&mut self, node: NodeId) -> NodeId {
        let Some(src) = self.heap.get_node(node).cloned() else {
            return NodeId(0);
        };
        let cloned_kind = match src.kind {
            NodeKind::Document => NodeKind::Document,
            NodeKind::Doctype {
                name,
                public_id,
                system_id,
            } => NodeKind::Doctype {
                name,
                public_id,
                system_id,
            },
            NodeKind::Text(s) => NodeKind::Text(s),
            NodeKind::Comment(s) => NodeKind::Comment(s),
            NodeKind::Element(mut data) => {
                if let Some(tmpl_doc) = data.template_contents {
                    data.template_contents = Some(self.deep_clone(tmpl_doc));
                }
                NodeKind::Element(data)
            }
        };
        let new_id = self.alloc_node_id();
        self.heap.insert_node(DomNode::new(new_id, cloned_kind));
        for child_id in src.children_ids {
            let cloned_child = self.deep_clone(child_id);
            if cloned_child != NodeId(0) {
                let _ = self.append_child_internal(new_id, cloned_child, false);
            }
        }
        self.sync_element_view(new_id);
        new_id
    }

    pub fn append_child(&mut self, parent: NodeId, child: NodeId) -> Result<(), DomError> {
        self.insert_before(parent, child, None)
    }

    pub fn insert_before(
        &mut self,
        parent: NodeId,
        new_child: NodeId,
        ref_child: Option<NodeId>,
    ) -> Result<(), DomError> {
        self.insert_before_internal(parent, new_child, ref_child, true)
    }

    pub fn remove_child(&mut self, parent: NodeId, child: NodeId) -> Result<(), DomError> {
        let Some(parent_node) = self.heap.get_node(parent) else {
            return Err(DomError::NodeNotFound(parent));
        };
        if !self.heap.contains_node(child) {
            return Err(DomError::NodeNotFound(child));
        }
        let Some(pos) = parent_node.children_ids.iter().position(|&id| id == child) else {
            return Err(DomError::NotFound(format!(
                "{child:?} is not a child of {parent:?}"
            )));
        };

        let prev_sib = if pos > 0 {
            Some(parent_node.children_ids[pos - 1])
        } else {
            None
        };
        let next_sib = parent_node.children_ids.get(pos + 1).copied();

        if let Some(p_mut) = self.heap.get_node_mut(parent) {
            p_mut.children_ids.remove(pos);
        }
        if let Some(prev_id) = prev_sib
            && let Some(prev_node) = self.heap.get_node_mut(prev_id)
        {
            prev_node.next_sibling = next_sib;
        }
        if let Some(next_id) = next_sib
            && let Some(next_node) = self.heap.get_node_mut(next_id)
        {
            next_node.prev_sibling = WeakMember(prev_sib);
        }
        if let Some(c_mut) = self.heap.get_node_mut(child) {
            c_mut.parent.clear();
            c_mut.prev_sibling.clear();
            c_mut.next_sibling = None;
        }

        self.sync_element_view(parent);
        self.sync_element_view(child);
        if let Some(p) = prev_sib {
            self.sync_element_view_and_adjacent_elements(p);
        }
        if let Some(n) = next_sib {
            self.sync_element_view_and_adjacent_elements(n);
        }

        self.record_mutation(DomMutation::ChildListRemoved {
            parent,
            node: child,
            previous_sibling: prev_sib,
            next_sibling: next_sib,
        });
        Ok(())
    }

    pub fn set_attribute(&mut self, el: NodeId, name: &str, ns: Option<&str>, value: Option<&str>) {
        let Some(node) = self.heap.get_node_mut(el) else {
            return;
        };
        let Some(data) = node.as_element_data_mut() else {
            return;
        };
        let is_html = data.namespace_uri == HTML_NAMESPACE && ns.is_none();
        let canonical_name = if is_html {
            name.to_ascii_lowercase()
        } else {
            name.to_string()
        };

        let existing_idx = data.attrs.iter().position(|a| {
            a.namespace_uri.as_deref() == ns
                && if is_html {
                    a.local_name.eq_ignore_ascii_case(&canonical_name)
                } else {
                    a.local_name == canonical_name
                }
        });

        let old_value = existing_idx.map(|i| data.attrs[i].value.clone());
        let new_value = value.map(str::to_string);

        match (existing_idx, value) {
            (Some(i), Some(v)) => {
                if data.attrs[i].value == v {
                    return;
                }
                data.attrs[i].value = v.to_string();
            }
            (None, Some(v)) => {
                data.attrs.push(DomAttribute {
                    namespace_uri: ns.map(str::to_string),
                    local_name: canonical_name.clone(),
                    value: v.to_string(),
                });
            }
            (Some(i), None) => {
                data.attrs.remove(i);
            }
            (None, None) => return,
        }

        data.rebuild_caches();
        self.sync_element_view(el);
        self.record_mutation(DomMutation::AttributeChanged {
            element: el,
            name: canonical_name,
            namespace_uri: ns.map(str::to_string),
            old_value,
            new_value,
        });
    }

    pub fn set_text(&mut self, node: NodeId, value: &str) {
        let Some(existing) = self.heap.get_node(node) else {
            return;
        };
        match &existing.kind {
            NodeKind::Text(old) => {
                let old_val = old.clone();
                if old_val == value {
                    return;
                }
                let parent = existing.parent.get();
                if let Some(n_mut) = self.heap.get_node_mut(node) {
                    n_mut.kind = NodeKind::Text(value.to_string());
                }
                if let Some(pid) = parent {
                    self.sync_element_view(pid);
                }
                self.record_mutation(DomMutation::CharacterDataChanged {
                    node,
                    old_value: Some(old_val),
                    new_value: value.to_string(),
                });
            }
            NodeKind::Comment(old) => {
                let old_val = old.clone();
                if let Some(n_mut) = self.heap.get_node_mut(node) {
                    n_mut.kind = NodeKind::Comment(value.to_string());
                }
                self.record_mutation(DomMutation::CharacterDataChanged {
                    node,
                    old_value: Some(old_val),
                    new_value: value.to_string(),
                });
            }
            NodeKind::Element(_) | NodeKind::Document => {
                let old_children = existing.children_ids.clone();
                for child in old_children {
                    let _ = self.remove_child(node, child);
                }
                if !value.is_empty() {
                    let txt = self.create_text(value);
                    let _ = self.append_child(node, txt);
                }
            }
            NodeKind::Doctype { .. } => {}
        }
    }

    pub fn set_element_state(&mut self, el: NodeId, state: ElementState) {
        let Some(node) = self.heap.get_node_mut(el) else {
            return;
        };
        let Some(data) = node.as_element_data_mut() else {
            return;
        };
        let old_state = data.state;
        if old_state == state {
            return;
        }
        data.state = state;
        self.sync_element_view(el);
        self.record_mutation(DomMutation::StateChanged {
            element: el,
            old_state,
            new_state: state,
        });
    }

    /// Collects CSS text from all `<style>` elements in document tree order (excluding `<template>` contents).
    pub fn collect_style_elements_css(&self) -> Vec<String> {
        let mut sheets = Vec::new();
        let mut stack = vec![self.root_node_id];
        while let Some(nid) = stack.pop() {
            let Some(node) = self.heap.get_node(nid) else {
                continue;
            };
            if let NodeKind::Element(data) = &node.kind
                && data.namespace_uri == HTML_NAMESPACE
                && data.tag_name.eq_ignore_ascii_case("style")
            {
                let mut css = String::new();
                for &cid in &node.children_ids {
                    if let Some(text) = self.text_content(cid) {
                        css.push_str(text);
                    }
                }
                if !css.trim().is_empty() {
                    sheets.push(css);
                }
                continue;
            }
            for &cid in node.children_ids.iter().rev() {
                stack.push(cid);
            }
        }
        sheets
    }

    pub fn collect_garbage(&mut self, stack_state: GcStackState) -> GcHeapStats {
        self.heap.collect_garbage(stack_state)
    }

    pub fn set_quirks_mode(&mut self, mode: QuirksMode) {
        self.quirks_mode = mode;
    }

    #[inline]
    pub fn quirks_mode(&self) -> QuirksMode {
        self.quirks_mode
    }

    #[inline]
    pub fn template_contents(&self, template: NodeId) -> Option<NodeId> {
        self.heap
            .get_node(template)?
            .as_element_data()?
            .template_contents
    }

    #[inline]
    pub fn heap(&self) -> &OilpanDomHeap {
        &self.heap
    }

    #[inline]
    pub fn heap_mut(&mut self) -> &mut OilpanDomHeap {
        &mut self.heap
    }

    pub fn set_event_handler(&mut self, slot_id: u64, handler: EventHandler) {
        self.events.set_handler(slot_id, handler);
    }

    pub fn set_listener_once(&mut self, slot_id: u64, once: bool) {
        self.events.set_once(&mut self.heap, slot_id, once);
    }

    pub fn attach_listener_captured_node(&mut self, slot_id: u64, node: NodeId) {
        self.events
            .attach_captured_node(&mut self.heap, slot_id, node);
    }

    pub(crate) fn append_text_coalescing(&mut self, parent: NodeId, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(last_id) = self.children(parent).last().copied()
            && let Some(n_mut) = self.heap.get_node_mut(last_id)
            && let NodeKind::Text(ref mut buf) = n_mut.kind
        {
            let old = buf.clone();
            buf.push_str(text);
            let new_val = buf.clone();
            self.sync_element_view(parent);
            self.record_mutation(DomMutation::CharacterDataChanged {
                node: last_id,
                old_value: Some(old),
                new_value: new_val,
            });
            return;
        }
        let txt = self.create_text(text);
        let _ = self.append_child(parent, txt);
    }

    pub(crate) fn insert_text_before_coalescing(
        &mut self,
        parent: NodeId,
        sibling: NodeId,
        text: &str,
    ) {
        if text.is_empty() {
            return;
        }
        if let Some(sib_node) = self.heap.get_node(sibling)
            && let Some(prev_id) = sib_node.prev_sibling.get()
            && let Some(prev_node) = self.heap.get_node_mut(prev_id)
            && let NodeKind::Text(ref mut buf) = prev_node.kind
        {
            let old = buf.clone();
            buf.push_str(text);
            let new_val = buf.clone();
            self.sync_element_view(parent);
            self.record_mutation(DomMutation::CharacterDataChanged {
                node: prev_id,
                old_value: Some(old),
                new_value: new_val,
            });
            return;
        }
        let txt = self.create_text(text);
        let _ = self.insert_before(parent, txt, Some(sibling));
    }

    fn alloc_node_id(&mut self) -> NodeId {
        let id = NodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.saturating_add(1);
        id
    }

    fn append_child_internal(
        &mut self,
        parent: NodeId,
        child: NodeId,
        emit_mutation: bool,
    ) -> Result<(), DomError> {
        self.insert_before_internal(parent, child, None, emit_mutation)
    }

    fn insert_before_internal(
        &mut self,
        parent: NodeId,
        new_child: NodeId,
        ref_child: Option<NodeId>,
        emit_mutation: bool,
    ) -> Result<(), DomError> {
        let Some(p_node) = self.heap.get_node(parent) else {
            return Err(DomError::NodeNotFound(parent));
        };
        if !matches!(p_node.kind, NodeKind::Document | NodeKind::Element(_)) {
            return Err(DomError::HierarchyRequest(
                "parent node cannot accept children".to_string(),
            ));
        }
        if !self.heap.contains_node(new_child) {
            return Err(DomError::NodeNotFound(new_child));
        }
        if parent == new_child || self.is_ancestor_of(new_child, parent) {
            return Err(DomError::HierarchyRequest(
                "cannot insert ancestor into its own descendant".to_string(),
            ));
        }
        if let Some(rc) = ref_child {
            if rc == new_child {
                return Ok(());
            }
            if !p_node.children_ids.contains(&rc) {
                return Err(DomError::NotFound(format!(
                    "reference child {rc:?} is not a child of {parent:?}"
                )));
            }
        }

        // Detach `new_child` from its old parent first if attached.
        if let Some(old_parent) = self.parent(new_child) {
            self.remove_child(old_parent, new_child)?;
        }

        let insert_pos = match ref_child {
            None => self
                .heap
                .get_node(parent)
                .map(|n| n.children_ids.len())
                .unwrap_or(0),
            Some(rc) => self
                .heap
                .get_node(parent)
                .and_then(|n| n.children_ids.iter().position(|&id| id == rc))
                .ok_or_else(|| DomError::NotFound(format!("reference child {rc:?} vanished")))?,
        };

        let (prev_sib, next_sib) = {
            let p_mut = self
                .heap
                .get_node_mut(parent)
                .ok_or(DomError::NodeNotFound(parent))?;
            let prev = if insert_pos > 0 {
                Some(p_mut.children_ids[insert_pos - 1])
            } else {
                None
            };
            let next = p_mut.children_ids.get(insert_pos).copied();
            p_mut.children_ids.insert(insert_pos, new_child);
            (prev, next)
        };

        if let Some(c_mut) = self.heap.get_node_mut(new_child) {
            c_mut.parent = WeakMember::new(parent);
            c_mut.prev_sibling = WeakMember(prev_sib);
            c_mut.next_sibling = next_sib;
        }
        if let Some(prev_id) = prev_sib
            && let Some(prev_mut) = self.heap.get_node_mut(prev_id)
        {
            prev_mut.next_sibling = Some(new_child);
        }
        if let Some(next_id) = next_sib
            && let Some(next_mut) = self.heap.get_node_mut(next_id)
        {
            next_mut.prev_sibling = WeakMember::new(new_child);
        }

        self.sync_element_view(parent);
        self.sync_element_view(new_child);
        if let Some(p) = prev_sib {
            self.sync_element_view_and_adjacent_elements(p);
        }
        if let Some(n) = next_sib {
            self.sync_element_view_and_adjacent_elements(n);
        }

        if emit_mutation {
            self.record_mutation(DomMutation::ChildListAdded {
                parent,
                node: new_child,
                previous_sibling: prev_sib,
                next_sibling: next_sib,
            });
        }
        Ok(())
    }

    fn is_ancestor_of(&self, potential_ancestor: NodeId, node: NodeId) -> bool {
        let mut cur = self.parent(node);
        while let Some(pid) = cur {
            if pid == potential_ancestor {
                return true;
            }
            cur = self.parent(pid);
        }
        false
    }

    fn sync_element_view_and_adjacent_elements(&mut self, node_id: NodeId) {
        self.sync_element_view(node_id);
        // If `node_id` is a non-element (e.g. text/comment), its neighboring elements may have changed links
        // if an element was inserted/removed around it. Sync nearest element left and right.
        if let Some(left_el) = self.find_prev_element_sibling(node_id) {
            self.sync_element_view(left_el);
        }
        if let Some(right_el) = self.find_next_element_sibling(node_id) {
            self.sync_element_view(right_el);
        }
    }

    fn find_prev_element_sibling(&self, mut node_id: NodeId) -> Option<NodeId> {
        while let Some(prev) = self
            .heap
            .get_node(node_id)
            .and_then(|n| n.prev_sibling.get())
        {
            if self.heap.get_node(prev).is_some_and(DomNode::is_element) {
                return Some(prev);
            }
            node_id = prev;
        }
        None
    }

    fn find_next_element_sibling(&self, mut node_id: NodeId) -> Option<NodeId> {
        while let Some(next) = self.heap.get_node(node_id).and_then(|n| n.next_sibling) {
            if self.heap.get_node(next).is_some_and(DomNode::is_element) {
                return Some(next);
            }
            node_id = next;
        }
        None
    }

    fn sync_element_view(&mut self, node_id: NodeId) {
        let Some(node) = self.heap.get_node(node_id) else {
            return;
        };
        let NodeKind::Element(data) = &node.kind else {
            return;
        };

        let parent_element = node
            .parent
            .get()
            .filter(|&pid| self.heap.get_node(pid).is_some_and(DomNode::is_element));
        let prev_sibling_element = self.find_prev_element_sibling(node_id);
        let next_sibling_element = self.find_next_element_sibling(node_id);

        let mut first_child_element = None;
        let mut last_child_element = None;
        let mut is_empty_element = true;
        for &cid in &node.children_ids {
            if let Some(child) = self.heap.get_node(cid) {
                match &child.kind {
                    NodeKind::Element(_) => {
                        is_empty_element = false;
                        if first_child_element.is_none() {
                            first_child_element = Some(cid);
                        }
                        last_child_element = Some(cid);
                    }
                    NodeKind::Text(t) if !t.is_empty() => {
                        is_empty_element = false;
                    }
                    _ => {}
                }
            }
        }

        let view = ElementNodeView {
            node_id,
            tag_name: data.tag_name.clone(),
            namespace_uri: data.namespace_uri.clone(),
            id_cache: data.id_cache.clone(),
            classes_cache: data.classes_cache.clone(),
            attrs: data.attrs.clone(),
            parent_element,
            prev_sibling_element,
            next_sibling_element,
            first_child_element,
            last_child_element,
            is_empty_element,
            state: data.state,
        };

        if let Some(n_mut) = self.heap.get_node_mut(node_id) {
            n_mut.element_view = Some(view);
        }
    }
}

impl DomTreeView for DocumentTree {
    type Element = ElementNodeView;

    #[inline]
    fn element(&self, id: NodeId) -> Option<&Self::Element> {
        self.heap.get_node(id)?.element_view.as_ref()
    }

    #[inline]
    fn document_element(&self) -> Option<NodeId> {
        DocumentTree::document_element(self)
    }

    #[inline]
    fn is_html_document(&self) -> bool {
        self.is_html
    }

    #[inline]
    fn is_quirks_mode(&self) -> bool {
        matches!(self.quirks_mode, QuirksMode::Quirks)
    }

    fn attr_with_namespace(&self, id: NodeId, ns: Option<&str>, local_name: &str) -> Option<&str> {
        self.heap
            .get_node(id)?
            .as_element_data()?
            .attr_ns(ns, local_name)
    }

    fn attr_values_any_namespace<'a>(&'a self, id: NodeId, local_name: &str) -> Vec<&'a str> {
        self.heap
            .get_node(id)
            .and_then(DomNode::as_element_data)
            .map(|d| d.attr_values_any_ns(local_name))
            .unwrap_or_default()
    }
}

impl DomMutationSink for DocumentTree {
    #[inline]
    fn record_mutation(&mut self, mutation: DomMutation) {
        self.mutations.push(mutation);
    }

    #[inline]
    fn flush_mutations(&mut self) -> Vec<DomMutation> {
        core::mem::take(&mut self.mutations)
    }
}

impl EventDispatch for DocumentTree {
    fn dispatch_event(&mut self, event: &mut DispatchEvent) -> bool {
        self.events.dispatch_event(&mut self.heap, event)
    }

    fn add_listener_slot(&mut self, target: EventTargetId, event_type: &str, capture: bool) -> u64 {
        self.events
            .add_listener_slot(&mut self.heap, target, event_type, capture)
    }

    fn remove_listener_slot(&mut self, target: EventTargetId, slot_id: u64) -> bool {
        self.events
            .remove_listener_slot(&mut self.heap, target, slot_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_selectors::{
        MatchContext, parse_selector_list, query_selector_all, query_selector_all_document,
    };

    #[test]
    fn element_crud_parent_sibling_links_and_mutation_flush() {
        let mut tree = DocumentTree::new();
        let html = tree.create_element("html", None);
        let body = tree.create_element("body", None);
        let header = tree.create_element("header", None);
        let main = tree.create_element("main", None);
        let txt = tree.create_text("hello");

        tree.append_child(tree.root_node_id(), html).unwrap();
        tree.append_child(html, body).unwrap();
        tree.append_child(body, header).unwrap();
        tree.append_child(body, txt).unwrap();
        tree.append_child(body, main).unwrap();

        assert_eq!(tree.document_element(), Some(html));
        assert_eq!(tree.parent(html), Some(tree.root_node_id()));
        assert_eq!(tree.children(body), &[header, txt, main]);
        assert_eq!(tree.text_content(txt), Some("hello"));
        assert_eq!(tree.text_content(body), None);

        // Element view skips non-element siblings (`txt`) and Document parent (`html`).
        let html_view = tree.element(html).unwrap();
        assert_eq!(html_view.parent_element(), None);
        assert_eq!(html_view.first_child_element(), Some(body));

        let header_view = tree.element(header).unwrap();
        assert_eq!(header_view.next_sibling_element(), Some(main));
        assert!(header_view.is_empty_element());

        let main_view = tree.element(main).unwrap();
        assert_eq!(main_view.prev_sibling_element(), Some(header));

        let body_view = tree.element(body).unwrap();
        assert_eq!(body_view.first_child_element(), Some(header));
        assert_eq!(body_view.last_child_element(), Some(main));
        assert!(!body_view.is_empty_element());

        // Attributes + cached id/classes.
        tree.set_attribute(main, "id", None, Some("content"));
        tree.set_attribute(main, "class", None, Some("card  primary"));
        tree.set_attribute(main, "data-kind", None, Some("article"));
        tree.set_element_state(main, ElementState::HOVER | ElementState::FOCUS);

        let main_view = tree.element(main).unwrap();
        assert_eq!(main_view.id(), Some("content"));
        assert!(main_view.has_class("card"));
        assert!(main_view.has_class("primary"));
        assert_eq!(main_view.class_list(), vec!["card", "primary"]);
        assert_eq!(main_view.attr("data-kind"), Some("article"));
        assert!(main_view.element_state().contains(ElementState::HOVER));

        // Cycle rejection.
        assert!(matches!(
            tree.append_child(main, body),
            Err(DomError::HierarchyRequest(_))
        ));
        assert!(matches!(
            tree.append_child(txt, header),
            Err(DomError::HierarchyRequest(_))
        ));

        // Mutation buffer flush.
        let mutations = tree.flush_mutations();
        assert!(mutations.len() >= 8);
        assert!(matches!(
            mutations.last(),
            Some(DomMutation::StateChanged { element, .. }) if *element == main
        ));
        assert!(tree.flush_mutations().is_empty());

        // Remove child and verify sibling links rewire.
        tree.remove_child(body, header).unwrap();
        assert_eq!(
            tree.element(body).unwrap().first_child_element(),
            Some(main)
        );
        assert_eq!(tree.element(main).unwrap().prev_sibling_element(), None);

        // Deep clone.
        let cloned_body = tree.deep_clone(body);
        assert_ne!(cloned_body, body);
        assert_eq!(tree.parent(cloned_body), None);
        assert_eq!(tree.children(cloned_body).len(), 2);
    }

    #[test]
    fn css_selectors_query_selector_all_matches_tree() {
        let mut tree = DocumentTree::new();
        let html = tree.create_element("html", None);
        let body = tree.create_element("body", None);
        let nav = tree.create_element("nav", None);
        let ul = tree.create_element("ul", None);
        let li1 = tree.create_element("li", None);
        let li2 = tree.create_element("li", None);
        let li3 = tree.create_element("li", None);

        tree.append_child(tree.root_node_id(), html).unwrap();
        tree.append_child(html, body).unwrap();
        tree.append_child(body, nav).unwrap();
        tree.append_child(nav, ul).unwrap();
        tree.append_child(ul, li1).unwrap();
        tree.append_child(ul, li2).unwrap();
        tree.append_child(ul, li3).unwrap();

        tree.set_attribute(nav, "id", None, Some("top-nav"));
        tree.set_attribute(li1, "class", None, Some("item active"));
        tree.set_attribute(li2, "class", None, Some("item"));
        tree.set_attribute(li3, "class", None, Some("item disabled"));
        tree.set_element_state(li2, ElementState::HOVER);

        let sel = parse_selector_list("#top-nav > ul li.item:not(.disabled)").unwrap();
        let matches = query_selector_all(&tree, body, &sel, &MatchContext::new());
        assert_eq!(matches, vec![li1, li2]);

        let hover_sel = parse_selector_list("li:hover").unwrap();
        let hovered = query_selector_all_document(&tree, &hover_sel, &MatchContext::new());
        assert_eq!(hovered, vec![li2]);
    }
}
