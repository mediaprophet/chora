#![forbid(unsafe_code)]
//! Pure-Rust WPT harness for `suites/wpt/css/mediaqueries/` and `suites/wpt/css/css-conditional/`.

use browser_abi::dom::{DomElement, ElementState, NodeId};
use browser_abi::style::{RgbaColor, StyleResolver};
use css_cascade::Origin;
use css_cascade::computed::DocumentStyleCache;
use css_cascade::custom_props::{CustomPropertyMap, CustomPropertyValue};
use css_cascade::media_supports::{
    ColorSchemePreference, ContainerMetrics, ContainerQueryContext, MediaEnvironment, MediaType,
    NoContainerContext, ReducedMotionPreference, parse_container_condition, parse_media_query_list,
};
use css_cascade::stylesheet::{CollectedStylesheet, NoImportResolver};
use css_cascade::values::ContainerType;
use css_selectors::DomTreeView;
use css_syntax::{ComponentValue, parse_list_of_component_values};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const GREEN: RgbaColor = RgbaColor::new(0, 128, 0, 255);

fn wpt_dir(subdir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../suites/wpt/css")
        .join(subdir)
}

fn read_wpt(subdir: &str, rel: &str) -> String {
    let path = wpt_dir(subdir).join(rel);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read WPT fixture {}: {}", path.display(), e))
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

fn extract_js_call_single_quoted_args(html: &str, fn_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let needle = format!("{}(", fn_name);
    let mut pos = 0;
    while let Some(rel) = html[pos..].find(&needle) {
        let start = pos + rel + needle.len();
        let rest = &html[start..];
        if let Some(q_start) = rest.find('\'')
            && let Some(q_end) = rest[q_start + 1..].find('\'')
        {
            out.push(rest[q_start + 1..q_start + 1 + q_end].to_string());
            pos = start + q_start + 1 + q_end + 1;
            continue;
        }
        pos = start;
    }
    out
}

#[derive(Clone, Debug)]
struct MockElem {
    id: NodeId,
    tag: &'static str,
    dom_id: Option<&'static str>,
    classes: Vec<&'static str>,
    parent: Option<NodeId>,
    first_child: Option<NodeId>,
    next_sibling: Option<NodeId>,
}

impl DomElement for MockElem {
    fn node_id(&self) -> NodeId {
        self.id
    }
    fn tag_name(&self) -> &str {
        self.tag
    }
    fn namespace_uri(&self) -> Option<&str> {
        Some("http://www.w3.org/1999/xhtml")
    }
    fn id(&self) -> Option<&str> {
        self.dom_id
    }
    fn has_class(&self, class_name: &str) -> bool {
        self.classes.contains(&class_name)
    }
    fn class_list(&self) -> Vec<&str> {
        self.classes.clone()
    }
    fn attr(&self, _: &str) -> Option<&str> {
        None
    }
    fn parent_element(&self) -> Option<NodeId> {
        self.parent
    }
    fn prev_sibling_element(&self) -> Option<NodeId> {
        None
    }
    fn next_sibling_element(&self) -> Option<NodeId> {
        self.next_sibling
    }
    fn first_child_element(&self) -> Option<NodeId> {
        self.first_child
    }
    fn last_child_element(&self) -> Option<NodeId> {
        None
    }
    fn is_empty_element(&self) -> bool {
        self.first_child.is_none()
    }
    fn element_state(&self) -> ElementState {
        ElementState::empty()
    }
}

struct MockTree {
    elems: BTreeMap<NodeId, MockElem>,
    root: NodeId,
}

impl DomTreeView for MockTree {
    type Element = MockElem;
    fn element(&self, id: NodeId) -> Option<&Self::Element> {
        self.elems.get(&id)
    }
    fn document_element(&self) -> Option<NodeId> {
        Some(self.root)
    }
}

fn eval_html_divs(
    css: &str,
    classes_per_div: &[&'static str],
    env: &MediaEnvironment,
    container_ctx: &dyn ContainerQueryContext,
) -> Vec<RgbaColor> {
    let mut elems = BTreeMap::new();
    let first_div = if classes_per_div.is_empty() {
        None
    } else {
        Some(NodeId(3))
    };
    elems.insert(
        NodeId(1),
        MockElem {
            id: NodeId(1),
            tag: "html",
            dom_id: None,
            classes: Vec::new(),
            parent: None,
            first_child: Some(NodeId(2)),
            next_sibling: None,
        },
    );
    elems.insert(
        NodeId(2),
        MockElem {
            id: NodeId(2),
            tag: "body",
            dom_id: None,
            classes: Vec::new(),
            parent: Some(NodeId(1)),
            first_child: first_div,
            next_sibling: None,
        },
    );
    for (i, &cls) in classes_per_div.iter().enumerate() {
        let id = NodeId(3 + i as u64);
        let next = if i + 1 < classes_per_div.len() {
            Some(NodeId(4 + i as u64))
        } else {
            None
        };
        let classes = if cls.is_empty() { vec![] } else { vec![cls] };
        elems.insert(
            id,
            MockElem {
                id,
                tag: "div",
                dom_id: Some("target"),
                classes,
                parent: Some(NodeId(2)),
                first_child: None,
                next_sibling: next,
            },
        );
    }
    let tree = MockTree {
        elems,
        root: NodeId(1),
    };
    let sheet =
        CollectedStylesheet::collect_from_str(css, Origin::Author, env, &mut NoImportResolver);
    let mut cache = DocumentStyleCache::new();
    cache.resolve_document(&tree, &[&sheet], env, container_ctx, None);
    (0..classes_per_div.len())
        .map(|i| {
            cache
                .resolve_element_style(NodeId(3 + i as u64))
                .unwrap()
                .background_color
        })
        .collect()
}

// ---------------------------------------------------------------------------
// WPT `css-conditional` (`@supports` & `@media`)
// ---------------------------------------------------------------------------

#[test]
fn wpt_at_supports_and_at_media_suite() {
    let env = MediaEnvironment::default();

    // at-media-001.html (has 4 test divs: .test1 .. .test4)
    let html_m1 = read_wpt("css-conditional", "at-media-001.html");
    let css_m1 = extract_style_blocks(&html_m1).join("\n");
    let colors_m1 = eval_html_divs(
        &css_m1,
        &["test1", "test2", "test3", "test4"],
        &env,
        &NoContainerContext,
    );
    assert_eq!(colors_m1, vec![GREEN; 4], "at-media-001.html");

    // at-supports-001.html (2 divs: .test1, .test2)
    let html_s1 = read_wpt("css-conditional", "at-supports-001.html");
    let css_s1 = extract_style_blocks(&html_s1).join("\n");
    let colors_s1 = eval_html_divs(&css_s1, &["test1", "test2"], &env, &NoContainerContext);
    assert_eq!(colors_s1, vec![GREEN, GREEN], "at-supports-001.html");

    // at-supports-002..010.html (single div)
    for file in [
        "at-supports-002.html",
        "at-supports-003.html",
        "at-supports-004.html",
        "at-supports-005.html",
        "at-supports-006.html",
        "at-supports-007.html",
        "at-supports-008.html",
        "at-supports-009.html",
        "at-supports-010.html",
    ] {
        let html = read_wpt("css-conditional", file);
        let css = extract_style_blocks(&html).join("\n");
        let colors = eval_html_divs(&css, &[""], &env, &NoContainerContext);
        assert_eq!(colors, vec![GREEN], "{}", file);
    }
}

#[test]
fn wpt_mediaqueries_calc_and_profiles() {
    let desktop = MediaEnvironment::default();

    // mq-calc-001..006
    for file in [
        "mq-calc-001.html",
        "mq-calc-002.html",
        "mq-calc-004.html",
        "mq-calc-005.html",
        "mq-calc-006.html",
    ] {
        let html = read_wpt("mediaqueries", file);
        let css = extract_style_blocks(&html).join("\n");
        let colors = eval_html_divs(&css, &[""], &desktop, &NoContainerContext);
        assert_eq!(colors, vec![GREEN], "{}", file);
    }

    // Multi-profile evaluation across Desktop, Mobile Dark, and Print
    let mobile_dark = MediaEnvironment {
        media_type: MediaType::Screen,
        viewport_width_px: 375.0,
        viewport_height_px: 812.0,
        device_pixel_ratio: 3.0,
        prefers_color_scheme: ColorSchemePreference::Dark,
        prefers_reduced_motion: ReducedMotionPreference::Reduce,
        hover_capable: false,
        pointer_fine: false,
        ..MediaEnvironment::default()
    };
    let print_env = MediaEnvironment {
        media_type: MediaType::Print,
        ..MediaEnvironment::default()
    };

    let css = r#"
        div { background-color: red; }
        @media screen and (width >= 1024px) and (prefers-color-scheme: light) {
            div { background-color: rgb(0, 128, 0); }
        }
        @media screen and (orientation: portrait) and (prefers-color-scheme: dark) and (prefers-reduced-motion: reduce) {
            div { background-color: rgb(0, 0, 255); }
        }
        @media print {
            div { background-color: rgb(255, 255, 255); }
        }
    "#;

    assert_eq!(
        eval_html_divs(css, &[""], &desktop, &NoContainerContext)[0],
        GREEN
    );
    assert_eq!(
        eval_html_divs(css, &[""], &mobile_dark, &NoContainerContext)[0],
        RgbaColor::new(0, 0, 255, 255)
    );
    assert_eq!(
        eval_html_divs(css, &[""], &print_env, &NoContainerContext)[0],
        RgbaColor::WHITE
    );

    // aspect-ratio queries
    assert!(
        parse_media_query_list(&parse_list_of_component_values("(aspect-ratio: 16 / 9)")).matches(
            &MediaEnvironment {
                viewport_width_px: 1920.0,
                viewport_height_px: 1080.0,
                ..MediaEnvironment::default()
            }
        )
    );
    assert!(
        !parse_media_query_list(&parse_list_of_component_values("(aspect-ratio: -1 / 2)"))
            .matches(&desktop)
    );
}

#[test]
fn wpt_container_queries_parsing_and_runtime_filtering() {
    // Verify real WPT `at-container-parsing.html` known/unknown conditions!
    let html_cq = read_wpt(
        "css-conditional",
        "container-queries/at-container-parsing.html",
    );
    let known = extract_js_call_single_quoted_args(&html_cq, "test_cq_condition_known");
    let unknown = extract_js_call_single_quoted_args(&html_cq, "test_cq_condition_unknown");
    assert!(known.len() >= 30);
    assert!(unknown.len() >= 10);

    let metrics_100 = ContainerMetrics {
        names: vec!["name".to_string()],
        container_type: ContainerType::Size,
        width_px: 100.0,
        height_px: 100.0,
        inline_size_px: 100.0,
        block_size_px: 100.0,
        custom_properties: CustomPropertyMap::new(),
    };

    for expr in &known {
        let parsed = parse_container_condition(&parse_list_of_component_values(expr));
        assert!(
            parsed.is_ok(),
            "known container query failed to parse: {}",
            expr
        );
    }

    for expr in &unknown {
        let eval_res = parse_container_condition(&parse_list_of_component_values(expr))
            .map(|c| c.evaluate(Some(&metrics_100)))
            .unwrap_or(false);
        assert!(
            !eval_res,
            "unknown container query `{}` must not evaluate to true",
            expr
        );
    }

    // End-to-end `@container` filtering inside `DocumentStyleCache`
    struct MockContainerCtx {
        metrics: ContainerMetrics,
    }
    impl ContainerQueryContext for MockContainerCtx {
        fn query_container(
            &self,
            _element: NodeId,
            name: Option<&str>,
        ) -> Option<ContainerMetrics> {
            match name {
                None => Some(self.metrics.clone()),
                Some(n) if self.metrics.names.iter().any(|x| x == n) => Some(self.metrics.clone()),
                Some(_) => None,
            }
        }
    }

    let mut custom = CustomPropertyMap::new();
    let val_toks: Vec<ComponentValue<'static>> = parse_list_of_component_values("compact")
        .into_iter()
        .map(|cv| match cv {
            ComponentValue::PreservedToken(t) => ComponentValue::PreservedToken(t.into_owned()),
            other => panic!("unexpected component value: {:?}", other),
        })
        .collect();
    custom.insert("--mode".to_string(), CustomPropertyValue::Tokens(val_toks));

    let ctx = MockContainerCtx {
        metrics: ContainerMetrics {
            names: vec!["card".to_string()],
            container_type: ContainerType::InlineSize,
            width_px: 500.0,
            height_px: 300.0,
            inline_size_px: 500.0,
            block_size_px: 300.0,
            custom_properties: custom,
        },
    };

    let css = r#"
        div { background-color: red; }
        @container card (inline-size >= 400px) and style(--mode: compact) {
            div { background-color: green; }
        }
        @container card (inline-size >= 600px) {
            div { background-color: blue; }
        }
    "#;
    let colors = eval_html_divs(css, &[""], &MediaEnvironment::default(), &ctx);
    assert_eq!(colors, vec![GREEN]);
}
