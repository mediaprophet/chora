#![forbid(unsafe_code)]
//! Pure-Rust WPT harness for `suites/wpt/css/css-cascade/`.

use browser_abi::dom::{DomElement, ElementState, NodeId};
use browser_abi::style::{OverflowMode, PositionMode, RgbaColor, StyleResolver};
use css_cascade::Origin;
use css_cascade::computed::DocumentStyleCache;
use css_cascade::media_supports::{MediaEnvironment, NoContainerContext};
use css_cascade::stylesheet::{
    CollectedStylesheet, DataUrlImportResolver, ImportResolver, ImportedStylesheet,
    NoImportResolver,
};
use css_cascade::values::VisibilityMode;
use css_selectors::DomTreeView;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const GREEN: RgbaColor = RgbaColor::new(0, 128, 0, 255);

fn wpt_cascade_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../suites/wpt/css/css-cascade")
}

fn read_wpt(rel: &str) -> String {
    let path = wpt_cascade_dir().join(rel);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read WPT fixture {}: {}", path.display(), e))
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust Mock DOM & HTML Fixture Extractor
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MockElement {
    id: NodeId,
    tag: String,
    dom_id: Option<String>,
    classes: Vec<String>,
    attrs: BTreeMap<String, String>,
    parent: Option<NodeId>,
    prev_sibling: Option<NodeId>,
    next_sibling: Option<NodeId>,
    first_child: Option<NodeId>,
    last_child: Option<NodeId>,
}

impl DomElement for MockElement {
    fn node_id(&self) -> NodeId {
        self.id
    }
    fn tag_name(&self) -> &str {
        &self.tag
    }
    fn namespace_uri(&self) -> Option<&str> {
        Some("http://www.w3.org/1999/xhtml")
    }
    fn id(&self) -> Option<&str> {
        self.dom_id.as_deref()
    }
    fn has_class(&self, class_name: &str) -> bool {
        self.classes.iter().any(|c| c == class_name)
    }
    fn class_list(&self) -> Vec<&str> {
        self.classes.iter().map(String::as_str).collect()
    }
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.get(name).map(String::as_str)
    }
    fn parent_element(&self) -> Option<NodeId> {
        self.parent
    }
    fn prev_sibling_element(&self) -> Option<NodeId> {
        self.prev_sibling
    }
    fn next_sibling_element(&self) -> Option<NodeId> {
        self.next_sibling
    }
    fn first_child_element(&self) -> Option<NodeId> {
        self.first_child
    }
    fn last_child_element(&self) -> Option<NodeId> {
        self.last_child
    }
    fn is_empty_element(&self) -> bool {
        self.first_child.is_none()
    }
    fn element_state(&self) -> ElementState {
        ElementState::empty()
    }
}

struct MockDomTree {
    elements: BTreeMap<NodeId, MockElement>,
    root: NodeId,
    next_id: u64,
}

impl MockDomTree {
    fn new_html_document() -> Self {
        let mut elements = BTreeMap::new();
        elements.insert(
            NodeId(1),
            MockElement {
                id: NodeId(1),
                tag: "html".to_string(),
                dom_id: None,
                classes: Vec::new(),
                attrs: BTreeMap::new(),
                parent: None,
                prev_sibling: None,
                next_sibling: None,
                first_child: None,
                last_child: None,
            },
        );
        Self {
            elements,
            root: NodeId(1),
            next_id: 2,
        }
    }

    fn append_element(
        &mut self,
        parent: NodeId,
        tag: &str,
        dom_id: Option<&str>,
        classes: &[&str],
        style: Option<&str>,
    ) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        let mut attrs = BTreeMap::new();
        if let Some(id_val) = dom_id {
            attrs.insert("id".to_string(), id_val.to_string());
        }
        if !classes.is_empty() {
            attrs.insert("class".to_string(), classes.join(" "));
        }
        if let Some(st) = style {
            attrs.insert("style".to_string(), st.to_string());
        }
        let prev = self.elements.get(&parent).and_then(|p| p.last_child);
        self.elements.insert(
            id,
            MockElement {
                id,
                tag: tag.to_ascii_lowercase(),
                dom_id: dom_id.map(str::to_string),
                classes: classes.iter().map(|s| (*s).to_string()).collect(),
                attrs,
                parent: Some(parent),
                prev_sibling: prev,
                next_sibling: None,
                first_child: None,
                last_child: None,
            },
        );
        if let Some(prev_id) = prev
            && let Some(prev_el) = self.elements.get_mut(&prev_id)
        {
            prev_el.next_sibling = Some(id);
        }
        if let Some(parent_el) = self.elements.get_mut(&parent) {
            if parent_el.first_child.is_none() {
                parent_el.first_child = Some(id);
            }
            parent_el.last_child = Some(id);
        }
        id
    }

    fn set_style(&mut self, id: NodeId, style: &str) {
        if let Some(el) = self.elements.get_mut(&id) {
            el.attrs.insert("style".to_string(), style.to_string());
        }
    }

    fn find_by_id(&self, dom_id: &str) -> Option<NodeId> {
        self.elements
            .values()
            .find(|e| e.dom_id.as_deref() == Some(dom_id))
            .map(|e| e.id)
    }

    fn find_all_by_tag(&self, tag: &str) -> Vec<NodeId> {
        self.elements
            .values()
            .filter(|e| e.tag.eq_ignore_ascii_case(tag))
            .map(|e| e.id)
            .collect()
    }
}

impl DomTreeView for MockDomTree {
    type Element = MockElement;
    fn element(&self, id: NodeId) -> Option<&Self::Element> {
        self.elements.get(&id)
    }
    fn document_element(&self) -> Option<NodeId> {
        Some(self.root)
    }
}

fn extract_style_blocks(html: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let lower = html.to_ascii_lowercase();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("<style") {
        let start_tag = pos + rel;
        let Some(gt_rel) = lower[start_tag..].find('>') else {
            break;
        };
        let content_start = start_tag + gt_rel + 1;
        let Some(end_rel) = lower[content_start..].find("</style>") else {
            break;
        };
        blocks.push(html[content_start..content_start + end_rel].to_string());
        pos = content_start + end_rel + "</style>".len();
    }
    blocks
}

fn extract_js_backtick_fields(html: &str, field_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let needle = format!("{}: `", field_name);
    let mut pos = 0;
    while let Some(rel) = html[pos..].find(&needle) {
        let start = pos + rel + needle.len();
        let Some(end_rel) = html[start..].find('`') else {
            break;
        };
        out.push(html[start..start + end_rel].to_string());
        pos = start + end_rel + 1;
    }
    out
}

struct WptCascadeImportResolver {
    imports_map: BTreeMap<String, String>,
    support_dir: PathBuf,
}

impl ImportResolver for WptCascadeImportResolver {
    fn resolve_import(&mut self, url: &str) -> Option<ImportedStylesheet> {
        if let Some(css) = self.imports_map.get(url) {
            return Some(ImportedStylesheet {
                url: url.to_string(),
                css_text: css.clone(),
            });
        }
        if let Some(data_css) = DataUrlImportResolver.resolve_import(url) {
            return Some(data_css);
        }
        let candidate = self.support_dir.join(url);
        if candidate.is_file()
            && let Ok(css_text) = std::fs::read_to_string(&candidate)
        {
            return Some(ImportedStylesheet {
                url: url.to_string(),
                css_text,
            });
        }
        None
    }
}

fn eval_single_sheet(
    dom: &MockDomTree,
    css: &str,
    resolver: &mut impl ImportResolver,
) -> DocumentStyleCache {
    let sheet = CollectedStylesheet::collect_from_str(
        css,
        Origin::Author,
        &MediaEnvironment::default(),
        resolver,
    );
    let mut cache = DocumentStyleCache::new();
    cache.resolve_document(
        dom,
        &[&sheet],
        &MediaEnvironment::default(),
        &NoContainerContext,
        None,
    );
    cache
}

// ---------------------------------------------------------------------------
// WPT `css-cascade` Tests
// ---------------------------------------------------------------------------

#[test]
fn wpt_layer_basic() {
    let html = read_wpt("layer-basic.html");
    let styles = extract_js_backtick_fields(&html, "style");
    assert!(
        styles.len() >= 30,
        "expected >= 30 testCases in layer-basic.html"
    );

    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let t1 = dom.append_element(body, "target", None, &["first"], None);
    let t2 = dom.append_element(body, "target", None, &["second"], None);

    let mut passed = 0usize;
    for (idx, css) in styles.iter().enumerate() {
        let cache = eval_single_sheet(&dom, css, &mut NoImportResolver);
        let s1 = cache.resolve_element_style(t1).unwrap();
        let s2 = cache.resolve_element_style(t2).unwrap();
        assert_eq!(s1.color, GREEN, "layer-basic case {} target.first", idx + 1);
        assert_eq!(
            s2.color,
            GREEN,
            "layer-basic case {} target.second",
            idx + 1
        );
        passed += 2;
    }
    assert!(passed >= 60);
}

#[test]
fn wpt_layer_important() {
    let html = read_wpt("layer-important.html");
    let styles = extract_js_backtick_fields(&html, "style");
    assert!(styles.len() >= 9);

    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let t1 = dom.append_element(body, "target", None, &["first"], None);
    let t2 = dom.append_element(body, "target", None, &["second"], None);

    for (idx, css) in styles.iter().enumerate() {
        let cache = eval_single_sheet(&dom, css, &mut NoImportResolver);
        assert_eq!(
            cache.resolve_element_style(t1).unwrap().color,
            GREEN,
            "layer-important case {} target.first",
            idx + 1
        );
        assert_eq!(
            cache.resolve_element_style(t2).unwrap().color,
            GREEN,
            "layer-important case {} target.second",
            idx + 1
        );
    }
}

#[test]
fn wpt_layer_import() {
    let html = read_wpt("layer-import.html");
    let mut imports_map = BTreeMap::new();
    for (name, css) in [
        ("basic-green.css", "target { color: green; }"),
        ("basic-red.css", "target { color: red; }"),
        ("layer-green.css", "@layer { target { color: green; } }"),
        ("layer-red.css", "@layer { target { color: red; } }"),
        ("layer-A-green.css", "@layer A { target { color: green; } }"),
        ("layer-A-red.css", "@layer A { target { color: red; } }"),
        ("layer-B-green.css", "@layer B { target { color: green; } }"),
        ("layer-B-red.css", "@layer B { target { color: red; } }"),
    ] {
        imports_map.insert(name.to_string(), css.to_string());
    }
    let mut resolver = WptCascadeImportResolver {
        imports_map,
        support_dir: wpt_cascade_dir(),
    };

    let styles = extract_js_backtick_fields(&html, "style");
    assert!(styles.len() >= 20);

    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let t1 = dom.append_element(body, "target", None, &["first"], None);

    for (idx, css) in styles.iter().enumerate() {
        let cache = eval_single_sheet(&dom, css, &mut resolver);
        assert_eq!(
            cache.resolve_element_style(t1).unwrap().color,
            GREEN,
            "layer-import case {}",
            idx + 1
        );
    }
}

#[test]
fn wpt_layer_vs_inline_style_and_statement_before_import_and_invalid_name() {
    // 1. layer-vs-inline-style.html
    let html_inline = read_wpt("layer-vs-inline-style.html");
    assert!(html_inline.contains("Normal inline style > normal layered style"));
    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let target = dom.append_element(body, "div", Some("target"), &[], None);

    for (style, inline_st) in [
        (
            "@layer { #target { background-color: red; }}",
            "background-color: green",
        ),
        (
            "@layer { #target { background-color: green !important; }}",
            "background-color: red",
        ),
        (
            "@layer { #target { background-color: red; }}",
            "background-color: green !important",
        ),
        (
            "@layer { #target { background-color: red !important; }}",
            "background-color: green !important",
        ),
    ] {
        dom.set_style(target, inline_st);
        let cache = eval_single_sheet(&dom, style, &mut NoImportResolver);
        assert_eq!(
            cache
                .resolve_element_style(target)
                .unwrap()
                .background_color,
            GREEN
        );
    }

    // 2. layer-statement-before-import.html
    let html_stmt = read_wpt("layer-statement-before-import.html");
    assert!(html_stmt.contains("@layer first, second;"));
    dom.set_style(target, "");
    let stmt_css = r#"
        @layer first, second;
        @import url(data:text/css,);
        @layer second { #target { color: green; } }
        @layer first { #target { color: red; } }
    "#;
    let cache_stmt = eval_single_sheet(&dom, stmt_css, &mut DataUrlImportResolver);
    assert_eq!(
        cache_stmt.resolve_element_style(target).unwrap().color,
        GREEN
    );

    // 3. layer-rule-invalid-name.html
    let html_invalid = read_wpt("layer-rule-invalid-name.html");
    let blocks = extract_style_blocks(&html_invalid);
    assert_eq!(blocks.len(), 4);
    for (i, css) in blocks.iter().enumerate() {
        let sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        if i < 3 {
            assert_eq!(sheet.rules.len(), 0, "invalid layer block {} must drop", i);
        } else {
            assert_eq!(sheet.rules.len(), 1, "valid layer block must collect");
        }
    }
}

#[test]
fn wpt_layer_property_and_keyframes_override() {
    let html_prop = read_wpt("layer-property-override.html");
    let prop_styles = extract_js_backtick_fields(&html_prop, "style");
    assert!(prop_styles.len() >= 4);

    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let target = dom.append_element(body, "div", Some("target"), &[], None);

    // Cases 0 & 1 are standalone; cases 2 & 3 append `@layer base` / `@layer override`
    let prop_append_2 = r#"
        @layer base {
            @property --foo { syntax: '<color>'; inherits: false; initial-value: red; }
        }
    "#;
    let prop_append_3 = r#"
        @layer override {
            @property --foo { syntax: '<color>'; inherits: false; initial-value: green; }
        }
    "#;

    for (idx, css) in prop_styles.iter().enumerate() {
        let mut sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        if idx == 2 {
            sheet.append_stylesheet_str(
                prop_append_2,
                None,
                &MediaEnvironment::default(),
                &mut NoImportResolver,
            );
            sheet.finalize();
        } else if idx == 3 {
            sheet.append_stylesheet_str(
                prop_append_3,
                None,
                &MediaEnvironment::default(),
                &mut NoImportResolver,
            );
            sheet.finalize();
        }
        let mut cache = DocumentStyleCache::new();
        cache.resolve_document(
            &dom,
            &[&sheet],
            &MediaEnvironment::default(),
            &NoContainerContext,
            None,
        );
        assert_eq!(
            cache
                .resolve_element_style(target)
                .unwrap()
                .background_color,
            GREEN,
            "layer-property-override case {}",
            idx + 1
        );
    }

    let html_kf = read_wpt("layer-keyframes-override.html");
    let kf_styles = extract_js_backtick_fields(&html_kf, "style");
    assert!(kf_styles.len() >= 4);
    let kf_append_2 = "@layer base { @keyframes anim { from { background-color: red; } } }";
    let kf_append_3 = "@layer override { @keyframes anim { from { background-color: green; } } }";

    for (idx, css) in kf_styles.iter().enumerate() {
        let mut sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        if idx == 2 {
            sheet.append_stylesheet_str(
                kf_append_2,
                None,
                &MediaEnvironment::default(),
                &mut NoImportResolver,
            );
            sheet.finalize();
        } else if idx == 3 {
            sheet.append_stylesheet_str(
                kf_append_3,
                None,
                &MediaEnvironment::default(),
                &mut NoImportResolver,
            );
            sheet.finalize();
        }
        let mut cache = DocumentStyleCache::new();
        cache.resolve_document(
            &dom,
            &[&sheet],
            &MediaEnvironment::default(),
            &NoContainerContext,
            None,
        );
        assert_eq!(
            cache
                .resolve_element_style(target)
                .unwrap()
                .background_color,
            GREEN,
            "layer-keyframes-override case {}",
            idx + 1
        );
    }
}

#[test]
fn wpt_important_vs_inline_and_important_prop_keyframes() {
    // important-vs-inline-001.html
    let html1 = read_wpt("important-vs-inline-001.html");
    let css1 = extract_style_blocks(&html1).join("\n");
    let mut dom = MockDomTree::new_html_document();
    let body = dom.append_element(NodeId(1), "body", None, &[], None);
    let el = dom.append_element(body, "p", Some("el"), &["outer"], None);
    let cache1 = eval_single_sheet(&dom, &css1, &mut NoImportResolver);
    assert!((cache1.resolve_element_style(el).unwrap().opacity - 0.5).abs() < 1e-5);
    dom.set_style(el, "opacity: 0.75;");
    let cache1b = eval_single_sheet(&dom, &css1, &mut NoImportResolver);
    assert!((cache1b.resolve_element_style(el).unwrap().opacity - 0.5).abs() < 1e-5);

    // important-vs-inline-002.html
    let html2 = read_wpt("important-vs-inline-002.html");
    let css2 = extract_style_blocks(&html2).join("\n");
    dom.set_style(el, "font-size: 24px;");
    let cache2 = eval_single_sheet(&dom, &css2, &mut NoImportResolver);
    let st2 = cache2.resolve_element_style(el).unwrap();
    assert!((st2.font_size_px - 18.0).abs() < 1e-4);
    assert!((st2.line_height_px - 36.0).abs() < 1e-4);

    // important-vs-inline-003.html
    let html3 = read_wpt("important-vs-inline-003.html");
    let css3 = extract_style_blocks(&html3).join("\n");
    let mut dom3 = MockDomTree::new_html_document();
    let b3 = dom3.append_element(NodeId(1), "body", None, &[], None);
    let div3 = dom3.append_element(
        b3,
        "div",
        Some("el"),
        &["cls"],
        Some("visibility: hidden; height: 400px;"),
    );
    let cache3 = eval_single_sheet(&dom3, &css3, &mut NoImportResolver);
    assert_eq!(
        cache3.resolved_style(div3).unwrap().visibility,
        VisibilityMode::Visible
    );

    // important-prop.html
    let html_imp = read_wpt("important-prop.html");
    let css_imp = extract_style_blocks(&html_imp).join("\n");
    let mut dom_imp = MockDomTree::new_html_document();
    let b_imp = dom_imp.append_element(NodeId(1), "body", None, &[], None);
    let sq = dom_imp.append_element(b_imp, "div", None, &["square", "green"], None);
    let cache_imp = eval_single_sheet(&dom_imp, &css_imp, &mut NoImportResolver);
    let st_imp = cache_imp.resolve_element_style(sq).unwrap();
    assert_eq!(st_imp.background_color, GREEN);
    assert_eq!(st_imp.color, GREEN);
    assert_eq!(st_imp.border_color.top, GREEN);
}

#[test]
fn wpt_inherit_initial_and_all_prop_and_import_conditions() {
    // inherit-initial.html
    let html_inh = read_wpt("inherit-initial.html");
    let css_inh = extract_style_blocks(&html_inh).join("\n");
    let mut dom_inh = MockDomTree::new_html_document();
    let _body = dom_inh.append_element(NodeId(1), "body", None, &[], None);
    let cache_inh = eval_single_sheet(&dom_inh, &css_inh, &mut NoImportResolver);
    let root_st = cache_inh.resolve_element_style(NodeId(1)).unwrap();
    assert_eq!(root_st.z_index, None);
    assert_eq!(root_st.position, PositionMode::Static);
    assert_eq!(root_st.overflow_x, OverflowMode::Visible);
    assert_eq!(root_st.background_color, RgbaColor::TRANSPARENT);

    // initial-background-color.html
    let html_init_bg = read_wpt("initial-background-color.html");
    let css_init_bg = extract_style_blocks(&html_init_bg).join("\n");
    let mut dom_bg = MockDomTree::new_html_document();
    let b_bg = dom_bg.append_element(NodeId(1), "body", None, &[], None);
    let outer = dom_bg.append_element(b_bg, "div", Some("outer"), &[], None);
    let cache_bg = eval_single_sheet(&dom_bg, &css_init_bg, &mut NoImportResolver);
    assert_eq!(
        cache_bg
            .resolve_element_style(NodeId(1))
            .unwrap()
            .background_color,
        GREEN
    );
    assert_eq!(
        cache_bg
            .resolve_element_style(outer)
            .unwrap()
            .background_color,
        RgbaColor::TRANSPARENT
    );

    // all-prop-{initial,inherit,unset,revert}-color.html
    for file in [
        "all-prop-initial-color.html",
        "all-prop-inherit-color.html",
        "all-prop-unset-color.html",
        "all-prop-revert-color.html",
    ] {
        let html = read_wpt(file);
        let css = extract_style_blocks(&html).join("\n");
        let mut dom = MockDomTree::new_html_document();
        let b = dom.append_element(NodeId(1), "body", None, &[], None);
        let p = dom.append_element(b, "p", None, &["outer"], None);
        let span = dom.append_element(p, "span", None, &["inner"], None);
        let cache = eval_single_sheet(&dom, &css, &mut NoImportResolver);
        assert_eq!(
            cache.resolve_element_style(span).unwrap().color,
            GREEN,
            "{}",
            file
        );
    }

    // all-prop-revert-layer.html (core rollback verification)
    let _html_rl = read_wpt("all-prop-revert-layer.html");
    let mut dom_rl = MockDomTree::new_html_document();
    let b_rl = dom_rl.append_element(NodeId(1), "body", None, &[], None);
    let target_rl = dom_rl.append_element(b_rl, "foo-bar", Some("target"), &["rollback"], None);
    let rl_css = r#"
        @layer layer1 { #target { all: initial; } }
        @layer layer2 { #target { color: green; opacity: 0.4; } }
        @layer layer3 { #target.rollback { all: revert-layer; } }
    "#;
    let cache_rl = eval_single_sheet(&dom_rl, rl_css, &mut NoImportResolver);
    let st_rl = cache_rl.resolve_element_style(target_rl).unwrap();
    assert_eq!(st_rl.color, GREEN);
    assert!((st_rl.opacity - 0.4).abs() < 1e-5);

    // import-conditional-001.html & import-conditional-002.html
    let mut resolver = WptCascadeImportResolver {
        imports_map: BTreeMap::new(),
        support_dir: wpt_cascade_dir(),
    };
    for file in ["import-conditional-001.html", "import-conditional-002.html"] {
        let html = read_wpt(file);
        let css = extract_style_blocks(&html).join("\n");
        let mut dom = MockDomTree::new_html_document();
        let b = dom.append_element(NodeId(1), "body", None, &[], None);
        let d = dom.append_element(b, "div", None, &["test"], None);
        let cache = eval_single_sheet(&dom, &css, &mut resolver);
        assert_eq!(
            cache.resolve_element_style(d).unwrap().background_color,
            GREEN,
            "{}",
            file
        );
    }

    // inline-style-revert-layer-crash.html
    let _html_crash = read_wpt("inline-style-revert-layer-crash.html");
    let mut dom_crash = MockDomTree::new_html_document();
    let b_crash = dom_crash.append_element(NodeId(1), "body", None, &[], None);
    let d_crash =
        dom_crash.append_element(b_crash, "div", Some("d"), &[], Some("color: revert-layer;"));
    let cache_crash = eval_single_sheet(&dom_crash, "", &mut NoImportResolver);
    assert_eq!(
        cache_crash.resolve_element_style(d_crash).unwrap().color,
        RgbaColor::BLACK
    );

    // import-conditions.html (subset of importCondition cases)
    let _html_ic = read_wpt("import-conditions.html");
    let mut ic_dom = MockDomTree::new_html_document();
    let ic_b = ic_dom.append_element(NodeId(1), "body", None, &[], None);
    let ic_t = ic_dom.append_element(ic_b, "div", Some("target"), &["target"], None);
    let mut ic_resolver = DataUrlImportResolver;
    for (cond, expect_match) in [
        ("supports(display:block)", true),
        ("supports((display:flex))", true),
        ("supports((display:block) and (display:flex))", true),
        ("supports((display:block) and (foo:bar))", false),
        ("supports((display:block) or (foo:bar))", true),
        ("supports(not (display: flex))", false),
        ("supports(display: block !important)", true),
        ("supports(foo:bar)", false),
        ("supports(supports(display:block))", false),
        ("supports(())", false),
        ("supports()", false),
        ("supports(display:block) (width >= 0px)", true),
        ("(width >= 0px) supports(foo:bar)", false),
        ("(width >= 0px) supports(display:block)", false),
        ("supports(selector(a))", true),
        ("supports(selector(p > a))", true),
        ("supports(font-tech(color-COLRv1))", true),
        ("supports(font-tech(invalid))", false),
        ("supports(font-format(opentype))", true),
        ("supports(font-format(invalid))", false),
        ("supports(at-rule(@import))", true),
        ("supports(at-rule(@doesnotexist))", false),
        ("layer(A.B) supports(font-format(opentype))", true),
        ("layer supports(selector(a))", true),
    ] {
        let base_css = "@layer { .target { color: red; } }";
        let import_css = format!(
            "@import url(data:text/css,.target{{color:green}}) {};",
            cond
        );
        let mut sheet = CollectedStylesheet::collect_from_str(
            base_css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut ic_resolver,
        );
        sheet.append_stylesheet_str(
            &import_css,
            None,
            &MediaEnvironment::default(),
            &mut ic_resolver,
        );
        sheet.finalize();
        let mut cache = DocumentStyleCache::new();
        cache.resolve_document(
            &ic_dom,
            &[&sheet],
            &MediaEnvironment::default(),
            &NoContainerContext,
            None,
        );
        let expected = if expect_match {
            GREEN
        } else {
            RgbaColor::new(255, 0, 0, 255)
        };
        assert_eq!(
            cache.resolve_element_style(ic_t).unwrap().color,
            expected,
            "import condition `{}`",
            cond
        );
    }

    let _ = ic_dom.find_by_id("target");
    let _ = ic_dom.find_all_by_tag("div");
}
