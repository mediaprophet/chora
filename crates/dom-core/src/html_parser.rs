//! Clean-room `html5ever 0.40.1` `TreeSink` integration producing `DocumentTree`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::marker::PhantomData;

use browser_abi::dom::NodeId;
use html5ever::interface::tree_builder::{
    ElemName, ElementFlags, NodeOrText, QuirksMode as HtmlQuirks, TreeSink,
};
use html5ever::tendril::{StrTendril, TendrilSink};
use html5ever::{
    Attribute, LocalName, Namespace, ParseOpts, QualName, ns, parse_document, parse_fragment,
};

use crate::tree::{DocumentTree, DomAttribute, NodeKind, QuirksMode};

/// Parses a full HTML5 document string into a `DocumentTree`.
pub fn parse_html_document(html: &str) -> DocumentTree {
    let sink = HtmlTreeSink::new();
    let mut tree = parse_document(sink, ParseOpts::default()).one(html);
    // Flush parser construction mutations so incremental listeners/observers start clean.
    let _ = browser_abi::dom::DomMutationSink::flush_mutations(&mut tree);
    tree
}

/// Parses an HTML5 fragment in the context of `context_tag` into a `DocumentTree`.
pub fn parse_html_fragment(html: &str, context_tag: &str) -> DocumentTree {
    let sink = HtmlTreeSink::new();
    let context_name = QualName::new(None, ns!(html), LocalName::from(context_tag));
    let mut tree =
        parse_fragment(sink, ParseOpts::default(), context_name, Vec::new(), false).one(html);
    let _ = browser_abi::dom::DomMutationSink::flush_mutations(&mut tree);
    tree
}

#[doc(hidden)]
pub struct HtmlElemName<'a> {
    ns: Namespace,
    local: LocalName,
    _marker: PhantomData<&'a ()>,
}

impl std::fmt::Debug for HtmlElemName<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HtmlElemName")
            .field("ns", &self.ns)
            .field("local", &self.local)
            .finish()
    }
}

impl ElemName for HtmlElemName<'_> {
    #[inline]
    fn ns(&self) -> &Namespace {
        &self.ns
    }

    #[inline]
    fn local_name(&self) -> &LocalName {
        &self.local
    }
}

struct HtmlTreeSink {
    tree: RefCell<DocumentTree>,
    parse_errors: RefCell<Vec<String>>,
}

impl HtmlTreeSink {
    fn new() -> Self {
        Self {
            tree: RefCell::new(DocumentTree::new()),
            parse_errors: RefCell::new(Vec::new()),
        }
    }

    fn convert_attrs(attrs: Vec<Attribute>) -> Vec<DomAttribute> {
        attrs
            .into_iter()
            .map(|a| {
                let ns_str: &str = &a.name.ns;
                DomAttribute {
                    namespace_uri: if ns_str.is_empty() {
                        None
                    } else {
                        Some(ns_str.to_string())
                    },
                    local_name: a.name.local.to_string(),
                    value: a.value.to_string(),
                }
            })
            .collect()
    }
}

impl TreeSink for HtmlTreeSink {
    type Handle = NodeId;
    type Output = DocumentTree;
    type ElemName<'a>
        = HtmlElemName<'a>
    where
        Self: 'a;

    fn finish(self) -> Self::Output {
        self.tree.into_inner()
    }

    fn parse_error(&self, msg: Cow<'static, str>) {
        self.parse_errors.borrow_mut().push(msg.into_owned());
    }

    fn get_document(&self) -> Self::Handle {
        self.tree.borrow().root_node_id()
    }

    fn elem_name<'a>(&'a self, target: &'a Self::Handle) -> Self::ElemName<'a> {
        let tree = self.tree.borrow();
        let node = tree
            .node(*target)
            .expect("TreeSink::elem_name called on missing node");
        let data = node
            .as_element_data()
            .expect("TreeSink::elem_name called on non-element node");
        HtmlElemName {
            ns: Namespace::from(data.namespace_uri.as_str()),
            local: LocalName::from(data.tag_name.as_str()),
            _marker: PhantomData,
        }
    }

    fn create_element(
        &self,
        name: QualName,
        attrs: Vec<Attribute>,
        flags: ElementFlags,
    ) -> Self::Handle {
        let mut tree = self.tree.borrow_mut();
        let ns_str: &str = &name.ns;
        let prefix = name.prefix.as_ref().map(|p| p.to_string());
        let dom_attrs = Self::convert_attrs(attrs);
        let id = tree.create_element_with_attrs(
            &name.local,
            Some(ns_str),
            prefix.as_deref(),
            dom_attrs,
            flags.template,
        );
        if flags.mathml_annotation_xml_integration_point
            && let Some(node) = tree.node_mut(id)
            && let Some(data) = node.as_element_data_mut()
        {
            data.mathml_annotation_xml_integration_point = true;
        }
        id
    }

    fn create_comment(&self, text: StrTendril) -> Self::Handle {
        self.tree.borrow_mut().create_comment(&text)
    }

    fn create_pi(&self, target: StrTendril, data: StrTendril) -> Self::Handle {
        self.tree
            .borrow_mut()
            .create_comment(&format!("?{target} {data}?"))
    }

    fn append(&self, parent: &Self::Handle, child: NodeOrText<Self::Handle>) {
        let mut tree = self.tree.borrow_mut();
        match child {
            NodeOrText::AppendNode(cid) => {
                let _ = tree.append_child(*parent, cid);
            }
            NodeOrText::AppendText(text) => {
                tree.append_text_coalescing(*parent, &text);
            }
        }
    }

    fn append_based_on_parent_node(
        &self,
        element: &Self::Handle,
        prev_element: &Self::Handle,
        child: NodeOrText<Self::Handle>,
    ) {
        let has_parent = self.tree.borrow().parent(*element).is_some();
        if has_parent {
            self.append_before_sibling(element, child);
        } else {
            self.append(prev_element, child);
        }
    }

    fn append_doctype_to_document(
        &self,
        name: StrTendril,
        public_id: StrTendril,
        system_id: StrTendril,
    ) {
        let mut tree = self.tree.borrow_mut();
        let doc_id = tree.root_node_id();
        let doctype = tree.create_doctype(&name, &public_id, &system_id);
        let _ = tree.append_child(doc_id, doctype);
    }

    fn get_template_contents(&self, target: &Self::Handle) -> Self::Handle {
        self.tree
            .borrow()
            .template_contents(*target)
            .expect("TreeSink::get_template_contents called on non-template node")
    }

    fn same_node(&self, x: &Self::Handle, y: &Self::Handle) -> bool {
        x == y
    }

    fn set_quirks_mode(&self, mode: HtmlQuirks) {
        let mapped = match mode {
            HtmlQuirks::NoQuirks => QuirksMode::NoQuirks,
            HtmlQuirks::LimitedQuirks => QuirksMode::LimitedQuirks,
            HtmlQuirks::Quirks => QuirksMode::Quirks,
        };
        self.tree.borrow_mut().set_quirks_mode(mapped);
    }

    fn append_before_sibling(&self, sibling: &Self::Handle, new_node: NodeOrText<Self::Handle>) {
        let mut tree = self.tree.borrow_mut();
        let Some(parent) = tree.parent(*sibling) else {
            return;
        };
        match new_node {
            NodeOrText::AppendNode(nid) => {
                let is_text = tree
                    .node(nid)
                    .is_some_and(|n| matches!(n.kind, NodeKind::Text(_)));
                if is_text
                    && let Some(prev_id) = tree.node(*sibling).and_then(|s| s.prev_sibling.get())
                    && tree
                        .node(prev_id)
                        .is_some_and(|p| matches!(p.kind, NodeKind::Text(_)))
                {
                    let extra = tree.text_content(nid).unwrap_or("").to_string();
                    if let Some(old_p) = tree.parent(nid) {
                        let _ = tree.remove_child(old_p, nid);
                    }
                    tree.insert_text_before_coalescing(parent, *sibling, &extra);
                    return;
                }
                let _ = tree.insert_before(parent, nid, Some(*sibling));
            }
            NodeOrText::AppendText(text) => {
                tree.insert_text_before_coalescing(parent, *sibling, &text);
            }
        }
    }

    fn add_attrs_if_missing(&self, target: &Self::Handle, attrs: Vec<Attribute>) {
        let mut tree = self.tree.borrow_mut();
        let converted = Self::convert_attrs(attrs);
        for attr in converted {
            let already_has = tree
                .node(*target)
                .and_then(|n| n.as_element_data())
                .is_some_and(|d| {
                    d.attr_ns(attr.namespace_uri.as_deref(), &attr.local_name)
                        .is_some()
                });
            if !already_has {
                tree.set_attribute(
                    *target,
                    &attr.local_name,
                    attr.namespace_uri.as_deref(),
                    Some(&attr.value),
                );
            }
        }
    }

    fn remove_from_parent(&self, target: &Self::Handle) {
        let mut tree = self.tree.borrow_mut();
        if let Some(parent) = tree.parent(*target) {
            let _ = tree.remove_child(parent, *target);
        }
    }

    fn reparent_children(&self, node: &Self::Handle, new_parent: &Self::Handle) {
        let mut tree = self.tree.borrow_mut();
        let children = tree.children(*node).to_vec();
        for cid in children {
            let _ = tree.append_child(*new_parent, cid);
        }
    }

    fn is_mathml_annotation_xml_integration_point(&self, handle: &Self::Handle) -> bool {
        self.tree
            .borrow()
            .node(*handle)
            .and_then(|n| n.as_element_data())
            .is_some_and(|d| d.mathml_annotation_xml_integration_point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::dom::DomElement;
    use css_selectors::{
        DomTreeView, MatchContext, parse_selector_list, query_selector_all_document,
    };

    #[test]
    fn parses_malformed_adoption_agency_and_tables() {
        // Classic HTML5 adoption agency + implicit table <tbody> insertion + quirks mode (no doctype).
        let html = "<p><b>one<i>two</b>three</i></p><table><tr><td>cell</table>";
        let tree = parse_html_document(html);
        assert_eq!(tree.quirks_mode(), QuirksMode::Quirks);

        let b_sel = parse_selector_list("p b").unwrap();
        let b_nodes = query_selector_all_document(&tree, &b_sel, &MatchContext::new());
        assert!(!b_nodes.is_empty());

        let td_sel = parse_selector_list("table > tbody > tr > td").unwrap();
        let td_nodes = query_selector_all_document(&tree, &td_sel, &MatchContext::new());
        assert_eq!(td_nodes.len(), 1);
        let td_children = tree.children(td_nodes[0]);
        assert_eq!(tree.text_content(td_children[0]), Some("cell"));
    }

    #[test]
    fn parses_template_contents_separately_and_ignores_template_styles() {
        let html = r#"<!DOCTYPE html>
<html>
<head><style>body { color: navy; }</style></head>
<body>
  <template id="tpl"><style>.inert { color: red; }</style><div class="inside">Hi</div></template>
  <main><section><h1>Title</h1><p>Body</p></section></main>
</body>
</html>"#;
        let tree = parse_html_document(html);
        assert_eq!(tree.quirks_mode(), QuirksMode::NoQuirks);

        // Only document <style> is collected; <template>'s inert <style> is NOT.
        let styles = tree.collect_style_elements_css();
        assert_eq!(styles, vec!["body { color: navy; }".to_string()]);

        // Template contents are stored in `template_contents` document root.
        let tpl_sel = parse_selector_list("#tpl").unwrap();
        let tpl_id = query_selector_all_document(&tree, &tpl_sel, &MatchContext::new())[0];
        let contents_root = tree.template_contents(tpl_id).expect("template contents");
        let content_children = tree.children(contents_root);
        assert_eq!(content_children.len(), 2);
        assert_eq!(tree.element(content_children[1]).unwrap().tag_name(), "div");
        assert!(
            tree.element(content_children[1])
                .unwrap()
                .has_class("inside")
        );
    }

    #[test]
    fn parses_wikipedia_style_nested_sections_and_fragment() {
        let html = r#"<!doctype html>
<html lang="en">
<head><style>.infobox { float: right; width: 280px; }</style></head>
<body>
  <nav id="mw-navigation"><ul><li><a href="/wiki/Main">Main</a></li></ul></nav>
  <main id="content">
    <table class="infobox"><tr><th>Fact</th><td>Value</td></tr></table>
    <section><h2>History</h2><p>Paragraph 1.</p><p>Paragraph 2.</p></section>
  </main>
</body>
</html>"#;
        let tree = parse_html_document(html);
        let nav_links = query_selector_all_document(
            &tree,
            &parse_selector_list("nav#mw-navigation ul li a[href]").unwrap(),
            &MatchContext::new(),
        );
        assert_eq!(nav_links.len(), 1);
        assert_eq!(
            tree.element(nav_links[0]).unwrap().attr("href"),
            Some("/wiki/Main")
        );

        let frag = parse_html_fragment("<span class='badge'>42</span><em>ok</em>", "div");
        let spans = query_selector_all_document(
            &frag,
            &parse_selector_list("span.badge").unwrap(),
            &MatchContext::new(),
        );
        assert_eq!(spans.len(), 1);
    }
}
