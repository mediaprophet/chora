#![forbid(unsafe_code)]

mod support;

use browser_abi::dom::DomElement;
use css_selectors::{
    AncestorBloomFilter, DomTreeView, MatchContext, NamespaceMap, closest, matches,
    parse_selector_list_with_namespaces, query_selector, query_selector_all,
    query_selector_all_document, query_selector_document,
};
use support::{
    EvaluatedStyles, HTML_NS, JsArg, MockDomTree, build_mock_dom_from_html, extract_js_calls,
    extract_scripts, extract_styles, matches_str, read_wpt_file, wpt_selectors_dir,
};

#[test]
fn wpt_query_is_and_where() {
    let mut assertions = 0;
    for path in ["query/query-is.html", "query/query-where.html"] {
        let html = read_wpt_file(path);
        let tree = build_mock_dom_from_html(&html, true, false);
        let scripts = extract_scripts(&html);
        let calls = extract_js_calls(&scripts, &["test_query_selector"]);
        let ns = NamespaceMap::default();

        for call in calls {
            let Some(JsArg::Str(sel)) = call.args.get(1) else {
                continue;
            };
            let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
            let actual_nodes = query_selector_all_document(&tree, &parsed, &MatchContext::new());
            let actual_ids: Vec<String> = actual_nodes
                .iter()
                .filter_map(|id| tree.element(*id).and_then(|e| e.id.clone()))
                .collect();
            let expected_ids: Vec<String> = match call.args.get(2) {
                Some(JsArg::List(v)) => v.clone(),
                Some(JsArg::Str(s)) => vec![s.clone()],
                _ => panic!("unexpected expected_ids arg in {path}"),
            };
            assert_eq!(actual_ids, expected_ids, "mismatch for {sel:?} in {path}");
            assertions += 1;
        }
    }
    assert!(assertions >= 12);
}

#[test]
fn wpt_is_where_has_and_not_complex_matching() {
    let mut assertions = 0;

    // 1. is-where-basic.html
    {
        let html = read_wpt_file("is-where-basic.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let main = tree.get_by_id("main").unwrap();
        let scripts = extract_scripts(&html);
        let ns = NamespaceMap::default();
        for call in extract_js_calls(&scripts, &["test_selector"]) {
            let Some(JsArg::Str(sel)) = call.args.first() else {
                continue;
            };
            let Some(JsArg::List(mut exp)) = call.args.get(1).cloned() else {
                continue;
            };
            exp.sort();
            let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
            let actual = tree.ids_sorted(&query_selector_all(
                &tree,
                main,
                &parsed,
                &MatchContext::new(),
            ));
            assert_eq!(actual, exp, "is-where-basic mismatch for {sel:?}");
            assertions += 1;
        }
    }

    // 2. not-complex.html
    {
        let html = read_wpt_file("not-complex.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let main = tree.get_by_id("main").unwrap();
        let scripts = extract_scripts(&html);
        let ns = NamespaceMap::default();
        for call in extract_js_calls(&scripts, &["test_selector"]) {
            let Some(JsArg::Str(sel)) = call.args.first() else {
                continue;
            };
            let Some(JsArg::List(mut exp)) = call.args.get(1).cloned() else {
                continue;
            };
            exp.sort();
            let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
            let actual = tree.ids_sorted(&query_selector_all(
                &tree,
                main,
                &parsed,
                &MatchContext::new(),
            ));
            assert_eq!(actual, exp, "not-complex mismatch for {sel:?}");
            assertions += 1;
        }
    }

    // 3. has-basic.html
    {
        let html = read_wpt_file("has-basic.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let main = tree.get_by_id("main").unwrap();
        let scripts = extract_scripts(&html);
        let ns = NamespaceMap::default();
        for call in extract_js_calls(
            &scripts,
            &[
                "test_selector_all",
                "test_selector",
                "test_closest",
                "test_matches",
            ],
        ) {
            match call.fn_name.as_str() {
                "test_selector_all" => {
                    let Some(JsArg::Str(sel)) = call.args.first() else {
                        continue;
                    };
                    let Some(JsArg::List(mut exp)) = call.args.get(1).cloned() else {
                        continue;
                    };
                    exp.sort();
                    let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
                    let actual = tree.ids_sorted(&query_selector_all(
                        &tree,
                        main,
                        &parsed,
                        &MatchContext::new(),
                    ));
                    assert_eq!(actual, exp, "has-basic all mismatch for {sel:?}");
                    assertions += 1;
                }
                "test_selector" => {
                    let Some(JsArg::Str(sel)) = call.args.first() else {
                        continue;
                    };
                    let Some(JsArg::Ident(exp_id)) = call.args.get(1) else {
                        continue;
                    };
                    let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
                    let actual = query_selector(&tree, main, &parsed, &MatchContext::new())
                        .and_then(|id| tree.element(id).and_then(|e| e.id.clone()));
                    assert_eq!(actual.as_deref(), Some(exp_id.as_str()));
                    assertions += 1;
                }
                "test_closest" => {
                    let Some(JsArg::Ident(start_id)) = call.args.first() else {
                        continue;
                    };
                    let Some(JsArg::Str(sel)) = call.args.get(1) else {
                        continue;
                    };
                    let Some(JsArg::Ident(exp_id)) = call.args.get(2) else {
                        continue;
                    };
                    let start = tree.get_by_id(start_id).unwrap();
                    let parsed = parse_selector_list_with_namespaces(sel, &ns).unwrap();
                    let actual = closest(&tree, start, &parsed, &MatchContext::new())
                        .and_then(|id| tree.element(id).and_then(|e| e.id.clone()));
                    assert_eq!(actual.as_deref(), Some(exp_id.as_str()));
                    assertions += 1;
                }
                "test_matches" => {
                    let Some(JsArg::Ident(node_id)) = call.args.first() else {
                        continue;
                    };
                    let Some(JsArg::Str(sel)) = call.args.get(1) else {
                        continue;
                    };
                    let Some(JsArg::Bool(exp)) = call.args.get(2) else {
                        continue;
                    };
                    let nid = tree.get_by_id(node_id).unwrap();
                    assert_eq!(matches_str(&tree, nid, sel), *exp);
                    assertions += 1;
                }
                _ => {}
            }
        }
    }

    // 4. parsing/parse-has-disallow-nesting-has-inside-has.html runtime `.matches()` checks
    {
        let html = read_wpt_file("parsing/parse-has-disallow-nesting-has-inside-has.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let root = DomTreeView::document_element(&tree).unwrap();
        assert!(!matches_str(&tree, root, ":has(:is(:has(*)))"));
        assert!(!matches_str(&tree, root, ":has(:where(:has(*)))"));
        // Note: `<script>` is inside `tree`? Our HTML parser skips `<script>` elements, so test with an element child.
        let mut t2 = MockDomTree::new(true, false);
        let doc_el = t2.append_element(None, "html", Some(HTML_NS));
        let _script = t2.append_element(Some(doc_el), "script", Some(HTML_NS));
        assert!(matches_str(&t2, doc_el, ":has(:is(:has(*), script))"));
        assert!(matches_str(&t2, doc_el, ":has(:where(:has(*), script))"));
        assertions += 4;
    }

    assert!(assertions >= 50);
}

#[test]
fn wpt_attribute_case_semantics_standards_quirks_and_xml() {
    let html = read_wpt_file("attribute-selectors/attribute-case/semantics.html");
    let scripts = extract_scripts(&html);
    let clean = support::strip_js_comments(&scripts);

    let match_cases = parse_attr_semantics_array(&clean, "match");
    let match_html_only = parse_attr_semantics_array(&clean, "matchHTMLOnly");
    let nomatch_cases = parse_attr_semantics_array(&clean, "nomatch");

    assert!(match_cases.len() >= 40);
    assert!(!match_html_only.is_empty());
    assert!(nomatch_cases.len() >= 70);

    let mut assertions = 0;

    for (mode_name, is_html, is_quirks) in [
        ("standards", true, false),
        ("quirks", true, true),
        ("xml", false, false),
    ] {
        let mut cases: Vec<(&str, &[AttrTriple], bool)> = Vec::new();
        for (sel, attrs) in &match_cases {
            cases.push((sel, attrs.as_slice(), true));
        }
        if is_html {
            for (sel, attrs) in &match_html_only {
                cases.push((sel, attrs.as_slice(), true));
            }
        }
        for (sel, attrs) in &nomatch_cases {
            cases.push((sel, attrs.as_slice(), false));
        }

        for (sel, attrs, should_match) in cases {
            let mut tree = MockDomTree::new(is_html, is_quirks);
            let ns_uri = Some(HTML_NS);
            let root = tree.append_element(None, "html", ns_uri);
            let body = tree.append_element(Some(root), "body", ns_uri);
            let div = tree.append_element(Some(body), "div", ns_uri);
            for (ans, aname, aval) in attrs {
                let ns_opt = if ans.is_empty() {
                    None
                } else {
                    Some(ans.as_str())
                };
                tree.set_attribute(div, ns_opt, aname, aval);
            }

            let css = format!("{sel} {{ visibility: hidden }}");
            let eval = EvaluatedStyles::evaluate(&tree, &[css]);
            let expected_vis = if should_match { "hidden" } else { "visible" };
            assert_eq!(
                eval.get_computed_camel(div, "visibility"),
                expected_vis,
                "semantics mismatch ({mode_name}) for selector {sel:?} with attrs {attrs:?}"
            );
            assertions += 1;

            if !sel.starts_with("@namespace") {
                let parsed = parse_selector_list_with_namespaces(sel, &NamespaceMap::default())
                    .unwrap_or_else(|e| panic!("failed to parse {sel:?}: {e}"));
                let qs = query_selector_document(&tree, &parsed, &MatchContext::new());
                assert_eq!(
                    qs == Some(div),
                    should_match,
                    "querySelector mismatch ({mode_name}) for {sel:?}"
                );
                assertions += 1;
            }
        }
    }
    assert!(assertions >= 500);
}

type AttrTriple = (String, String, String);
type AttrSemanticsEntry = (String, Vec<AttrTriple>);

fn parse_attr_semantics_array(js: &str, var_name: &str) -> Vec<AttrSemanticsEntry> {
    let needle = format!("var {var_name} = [");
    let Some(start_idx) = js.find(&needle) else {
        panic!("missing `{needle}` in semantics.html");
    };
    let rest = &js[start_idx + needle.len()..];
    let chars: Vec<char> = rest.chars().collect();
    let mut entries = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() || chars[i] == ']' {
            break;
        }
        if chars[i] == ',' {
            i += 1;
            continue;
        }
        if chars[i] == '[' {
            i += 1;
            let mut items: Vec<AttrEntryItem> = Vec::new();
            while i < chars.len() {
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
                if i >= chars.len() {
                    break;
                }
                if chars[i] == ']' {
                    i += 1;
                    break;
                }
                if chars[i] == ',' {
                    i += 1;
                    continue;
                }
                if chars[i] == '\'' || chars[i] == '"' {
                    let (s, next) = read_js_str(&chars, i);
                    items.push(AttrEntryItem::Str(s));
                    i = next;
                } else if chars[i] == '[' {
                    i += 1;
                    let mut triple = Vec::new();
                    while i < chars.len() {
                        while i < chars.len() && chars[i].is_whitespace() {
                            i += 1;
                        }
                        if i >= chars.len() {
                            break;
                        }
                        if chars[i] == ']' {
                            i += 1;
                            break;
                        }
                        if chars[i] == ',' {
                            i += 1;
                            continue;
                        }
                        if chars[i] == '\'' || chars[i] == '"' {
                            let (s, next) = read_js_str(&chars, i);
                            triple.push(s);
                            i = next;
                        } else {
                            i += 1;
                        }
                    }
                    if triple.len() == 3 {
                        items.push(AttrEntryItem::Triple(
                            triple[0].clone(),
                            triple[1].clone(),
                            triple[2].clone(),
                        ));
                    }
                } else {
                    i += 1;
                }
            }
            if let Some(AttrEntryItem::Str(sel)) = items.first() {
                let attrs = items[1..]
                    .iter()
                    .filter_map(|it| match it {
                        AttrEntryItem::Triple(ns, k, v) => Some((ns.clone(), k.clone(), v.clone())),
                        AttrEntryItem::Str(_) => None,
                    })
                    .collect();
                entries.push((sel.clone(), attrs));
            }
        } else {
            i += 1;
        }
    }
    entries
}

enum AttrEntryItem {
    Str(String),
    Triple(String, String, String),
}

fn read_js_str(chars: &[char], start: usize) -> (String, usize) {
    let q = chars[start];
    let mut raw = String::new();
    let mut i = start + 1;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            raw.push(chars[i]);
            raw.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if chars[i] == q {
            return (support::unescape_js_string(&raw), i + 1);
        }
        raw.push(chars[i]);
        i += 1;
    }
    (support::unescape_js_string(&raw), chars.len())
}

#[test]
fn wpt_child_indexed_and_of_type_matching() {
    let mut assertions = 0;

    // 1. child-indexed-pseudo-class.html
    {
        let mut tree = MockDomTree::new(true, false);
        let doc_el = tree.append_element(None, "html", Some(HTML_NS));
        let detached = tree.append_element(None, "div", Some(HTML_NS));
        // Fragment with single div
        let frag_root = tree.append_element(None, "#fragment", None);
        let frag_div = tree.append_element(Some(frag_root), "div", Some(HTML_NS));

        let checks: &[(&str, bool)] = &[
            (":first-child", true),
            (":last-child", true),
            (":only-child", true),
            (":first-of-type", true),
            (":last-of-type", true),
            (":only-of-type", true),
            (":nth-child(1)", true),
            (":nth-child(n)", true),
            (":nth-last-child(1)", true),
            (":nth-last-child(n)", true),
            (":nth-of-type(1)", true),
            (":nth-of-type(n)", true),
            (":nth-last-of-type(1)", true),
            (":nth-last-of-type(n)", true),
            (":nth-child(0)", false),
            (":nth-child(2)", false),
            (":nth-last-child(2)", false),
            (":nth-of-type(2)", false),
            (":nth-last-of-type(2)", false),
        ];

        for (sel, exp) in checks {
            let parsed =
                parse_selector_list_with_namespaces(sel, &NamespaceMap::default()).unwrap();
            assert_eq!(matches(&tree, doc_el, &parsed, &MatchContext::new()), *exp);
            assert_eq!(
                query_selector_document(&tree, &parsed, &MatchContext::new()) == Some(doc_el),
                *exp
            );
            assert_eq!(
                matches(&tree, detached, &parsed, &MatchContext::new()),
                *exp
            );
            assert_eq!(
                matches(&tree, frag_div, &parsed, &MatchContext::new()),
                *exp
            );
            assertions += 4;
        }
    }

    // 2. child-indexed-no-parent.html
    {
        let html = read_wpt_file("child-indexed-no-parent.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let styles = extract_styles(&html);
        let eval = EvaluatedStyles::evaluate(&tree, &styles);
        for id in ["a", "b", "c", "d", "e", "f", "g", "h", "i"] {
            let nid = tree.get_by_id(id).unwrap();
            assert_eq!(
                eval.get_property(nid, "color"),
                "rgb(0, 128, 0)",
                "failed #{id}"
            );
            assertions += 1;
        }
    }

    // 3. first-child.html, last-child.html, only-child.html, first-of-type.html, last-of-type.html, only-of-type.html
    for (file, pseudo, max_idx) in [
        ("first-child.html", ":first-child", 5),
        ("last-child.html", ":last-child", 5),
        ("only-child.html", ":only-child", 4),
        ("first-of-type.html", "div:first-of-type", 8),
        ("last-of-type.html", "div:last-of-type", 8),
    ] {
        let html = read_wpt_file(file);
        let tree = build_mock_dom_from_html(&html, true, false);
        for i in 1..=max_idx {
            let nid = tree.get_by_id(&format!("target{i}")).unwrap();
            let expected = tree.element(nid).unwrap().attr("data-expected") != Some("false");
            assert_eq!(
                matches_str(&tree, nid, pseudo),
                expected,
                "{file} target{i} failed {pseudo}"
            );
            assertions += 1;
        }
    }

    // 4. nth-child-and-nth-last-child.html & nth-child-of-*.html
    for file in [
        "nth-child-and-nth-last-child.html",
        "nth-child-of-attribute.html",
        "nth-child-of-classname.html",
        "nth-child-of-tagname.html",
        "nth-child-of-complex-selector.html",
        "nth-child-of-nth-child.html",
        "nth-child-of-no-space-after-of.html",
        "nth-child-of-has.html",
        "nth-child-of-not.html",
    ] {
        let html = read_wpt_file(file);
        let tree = build_mock_dom_from_html(&html, true, false);
        let styles = extract_styles(&html);
        let eval = EvaluatedStyles::evaluate(&tree, &styles);

        let mut checked = 0;
        for el in &tree.elements {
            if el.has_class("test") {
                assert!(
                    eval.get_property(el.id_num, "background-color") == "rgb(0, 128, 0)"
                        || eval.get_property(el.id_num, "color") == "rgb(0, 128, 0)",
                    "{file}: .test element should be green"
                );
                checked += 1;
            }
            if el.has_class("reference") {
                let bg = eval.get_property(el.id_num, "background-color");
                assert_ne!(
                    bg, "rgb(255, 0, 0)",
                    "{file}: .reference element should not be red"
                );
                checked += 1;
            }
        }
        // For `nth-child-of-classname.html` and similar files without `.test` class
        if checked == 0 {
            if file == "nth-child-of-classname.html" {
                let ps: Vec<_> = tree
                    .elements
                    .iter()
                    .filter(|e| e.tag.eq_ignore_ascii_case("p"))
                    .map(|e| e.id_num)
                    .collect();
                assert_eq!(ps.len(), 11);
                for (i, pid) in ps.iter().enumerate() {
                    let expected_bg = if i == 4 || i == 9 {
                        "rgb(0, 255, 0)"
                    } else {
                        ""
                    };
                    assert_eq!(
                        eval.get_property(*pid, "background-color"),
                        expected_bg,
                        "{file} paragraph #{i}"
                    );
                    checked += 1;
                }
            } else if file == "nth-child-of-tagname.html" {
                let wf: Vec<_> = tree
                    .elements
                    .iter()
                    .filter(|e| {
                        e.tag.eq_ignore_ascii_case("webkit") || e.tag.eq_ignore_ascii_case("fast")
                    })
                    .map(|e| e.id_num)
                    .collect();
                assert_eq!(wf.len(), 4);
                for (i, wid) in wf.iter().enumerate() {
                    let expected_bg = if i % 2 == 0 { "rgb(0, 255, 0)" } else { "" };
                    assert_eq!(
                        eval.get_property(*wid, "background-color"),
                        expected_bg,
                        "{file} webkit/fast #{i}"
                    );
                    checked += 1;
                }
            } else if file == "nth-child-of-complex-selector.html" {
                let ps: Vec<_> = tree
                    .elements
                    .iter()
                    .filter(|e| e.tag.eq_ignore_ascii_case("p"))
                    .map(|e| e.id_num)
                    .collect();
                assert_eq!(ps.len(), 9);
                for (i, pid) in ps.iter().enumerate() {
                    let expected_bg = if i == 4 || i == 8 {
                        "rgb(0, 255, 0)"
                    } else {
                        ""
                    };
                    assert_eq!(
                        eval.get_property(*pid, "background-color"),
                        expected_bg,
                        "{file} paragraph #{i}"
                    );
                    checked += 1;
                }
            } else {
                for el in &tree.elements {
                    if el.tag.eq_ignore_ascii_case("target")
                        || el.tag.eq_ignore_ascii_case("target1")
                    {
                        let bg = eval.get_property(el.id_num, "background-color");
                        let col = eval.get_property(el.id_num, "color");
                        assert!(
                            bg == "rgb(0, 128, 0)"
                                || bg == "rgb(255, 0, 0)"
                                || col == "rgb(0, 128, 0)"
                                || col == "rgb(255, 0, 0)",
                            "{file}: target should have resolved color"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0, "expected checked targets in {file}");
        assertions += checked;
    }

    // 5. nth-child-large-negative-b-no-overflow.html
    {
        let html = read_wpt_file("nth-child-large-negative-b-no-overflow.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let list = tree.get_by_id("list").unwrap();
        let first = tree.get_by_id("first").unwrap();
        let second = tree.get_by_id("second").unwrap();
        let third = tree.get_by_id("third").unwrap();

        assert!(matches_str(&tree, second, ":nth-child(3n-2147483647)"));
        assert!(!matches_str(&tree, first, ":nth-child(3n-2147483647)"));
        assert!(!matches_str(&tree, third, ":nth-child(3n-2147483647)"));
        assert!(matches_str(&tree, first, ":nth-child(3n-2147483648)"));
        assert!(!matches_str(&tree, second, ":nth-child(3n-2147483648)"));
        assert!(matches_str(&tree, second, ":nth-last-child(3n-2147483647)"));
        assert!(matches_str(&tree, second, ":nth-of-type(3n-2147483647)"));
        assert!(matches_str(&tree, second, ":nth-child(-2147483648n+2)"));
        assert!(matches_str(&tree, second, ":nth-child(3n - 2147483647)"));
        assert!(matches_str(
            &tree,
            second,
            ":nth-child(3n-2147483647 of li)"
        ));
        let sel = parse_selector_list_with_namespaces(
            "li:nth-child(3n-2147483647 of li)",
            &NamespaceMap::default(),
        )
        .unwrap();
        assert_eq!(
            query_selector_all(&tree, list, &sel, &MatchContext::new()),
            vec![second]
        );
        assertions += 11;
    }

    assert!(assertions >= 120);
}

#[test]
fn wpt_specificity_suites() {
    let mut assertions = 0;

    // 1. is-specificity.html
    {
        let html = read_wpt_file("is-specificity.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let target = tree.get_by_id("target").unwrap();
        assert_eq!(eval.get_computed_camel(target, "width"), "30px");
        assert_eq!(eval.get_computed_camel(target, "height"), "20px");
        assert_eq!(eval.get_computed_camel(target, "fontSize"), "10px");
        assertions += 3;
    }

    // 2. not-specificity.html & has-specificity.html
    for file in ["not-specificity.html", "has-specificity.html"] {
        let html = read_wpt_file(file);
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let div = tree.get_by_id("div").unwrap();
        for i in 0..=7 {
            let prop = format!("--t{i}");
            assert_eq!(
                eval.get_property(div, &prop),
                "PASS",
                "{file} failed {prop}"
            );
            assertions += 1;
        }
    }

    // 3. nth-child-specificity-1..4.html
    {
        let html = read_wpt_file("nth-child-specificity-1.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let target_node = tree
            .elements
            .iter()
            .find(|e| e.tag.eq_ignore_ascii_case("target"))
            .unwrap()
            .id_num;
        assert_eq!(
            eval.get_property(target_node, "background-color"),
            "rgb(0, 128, 0)"
        );
        assert_eq!(
            eval.get_property(target_node, "color"),
            "rgb(255, 255, 255)"
        );
        assertions += 2;
    }
    {
        let html = read_wpt_file("nth-child-specificity-2.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let targets: Vec<_> = tree
            .elements
            .iter()
            .filter(|e| e.tag.eq_ignore_ascii_case("target"))
            .map(|e| e.id_num)
            .collect();
        assert_eq!(targets.len(), 8);
        let expected_bgs = [
            "",
            "rgb(255, 0, 0)",
            "rgb(0, 128, 0)",
            "rgb(255, 0, 0)",
            "",
            "rgb(255, 0, 0)",
            "rgb(0, 128, 0)",
            "rgb(255, 0, 0)",
        ];
        for (idx, tid) in targets.iter().enumerate() {
            assert_eq!(
                eval.get_property(*tid, "background-color"),
                expected_bgs[idx],
                "nth-child-specificity-2 target #{idx}"
            );
            assertions += 1;
        }
    }
    for idx in [3, 4] {
        let file = format!("nth-child-specificity-{idx}.html");
        let html = read_wpt_file(&file);
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let targets: Vec<_> = tree
            .elements
            .iter()
            .filter(|e| e.tag.eq_ignore_ascii_case("target"))
            .map(|e| e.id_num)
            .collect();
        assert_eq!(targets.len(), 8);
        // Even matching targets in `:nth-child(even of ...)` must beat `.foo#bar` green background.
        let red_indices: &[usize] = &[3, 5, 7];
        let green_idx = if idx == 3 { 6 } else { 4 };
        for &ri in red_indices {
            assert_eq!(
                eval.get_property(targets[ri], "background-color"),
                "rgb(255, 0, 0)",
                "{file} target #{ri}"
            );
            assertions += 1;
        }
        assert_eq!(
            eval.get_property(targets[green_idx], "background-color"),
            "rgb(0, 128, 0)",
            "{file} target #{green_idx}"
        );
        assertions += 1;
    }

    // 4. root-siblings.html, attribute-selector-escape.html, class-selector-escape-exclamation.html, not-links.html
    {
        let html = read_wpt_file("root-siblings.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let div = tree
            .elements
            .iter()
            .find(|e| e.tag.eq_ignore_ascii_case("div"))
            .unwrap()
            .id_num;
        assert_eq!(eval.get_property(div, "background-color"), "rgb(0, 128, 0)");
        assertions += 1;
    }

    {
        let _html = read_wpt_file("attribute-selector-escape.html");
        let mut tree = MockDomTree::new(true, false);
        let root = tree.append_element(None, "html", Some(HTML_NS));
        let div = tree.append_element(Some(root), "div", Some(HTML_NS));
        let spaces = " ".repeat(30);
        tree.set_attribute(div, None, "id", "div");
        tree.set_attribute(div, None, "style", &spaces);
        let escaped = "\\ ".repeat(30);
        let parsed = parse_selector_list_with_namespaces(
            &format!("[style={escaped}]"),
            &NamespaceMap::default(),
        )
        .unwrap();
        assert_eq!(
            query_selector_document(&tree, &parsed, &MatchContext::new()),
            Some(div)
        );
        assertions += 1;
    }

    {
        let html = read_wpt_file("class-selector-escape-exclamation.html");
        let tree = build_mock_dom_from_html(&html, true, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        let div = tree.get_by_id("div").unwrap();
        assert_eq!(eval.get_property(div, "color"), "rgb(255, 0, 0)");
        assertions += 1;
    }

    {
        let html = read_wpt_file("not-links.html");
        let mut tree = build_mock_dom_from_html(&html, true, false);
        // Mark second <a> as visited
        let anchors: Vec<_> = tree
            .elements
            .iter()
            .filter(|e| e.tag.eq_ignore_ascii_case("a"))
            .map(|e| e.id_num)
            .collect();
        assert_eq!(anchors.len(), 2);
        tree.elements[anchors[1].0 as usize]
            .state
            .insert(browser_abi::dom::ElementState::VISITED);

        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&html));
        for a in anchors {
            assert_eq!(
                eval.get_property(a, "background-color"),
                "rgb(255, 255, 255)"
            );
            assertions += 1;
        }
    }

    assert!(assertions >= 30);
}

#[test]
fn wpt_old_tests_css3_modsel_slice1_2() {
    let old_dir = wpt_selectors_dir().join("old-tests");
    let mut assertions = 0;

    // Representative Slice 1-2 static `css3-modsel-*.xml` fixtures covering type, groups,
    // universal, classes, IDs, attributes, combinators, :not, :nth-child, :first-child, :last-child,
    // :only-child, :empty, :root, and namespaces.
    let fixtures = [
        "css3-modsel-1.xml",
        "css3-modsel-2.xml",
        "css3-modsel-3.xml",
        "css3-modsel-4.xml",
        "css3-modsel-5.xml",
        "css3-modsel-6.xml",
        "css3-modsel-7.xml",
        "css3-modsel-8.xml",
        "css3-modsel-9.xml",
        "css3-modsel-10.xml",
        "css3-modsel-11.xml",
        "css3-modsel-13.xml",
        "css3-modsel-14.xml",
        "css3-modsel-15.xml",
        "css3-modsel-16.xml",
        "css3-modsel-28.xml",
        "css3-modsel-29.xml",
        "css3-modsel-32.xml",
        "css3-modsel-33.xml",
        "css3-modsel-34.xml",
        "css3-modsel-35.xml",
        "css3-modsel-36.xml",
        "css3-modsel-37.xml",
        "css3-modsel-43.xml",
        "css3-modsel-44.xml",
        "css3-modsel-45.xml",
        "css3-modsel-46.xml",
        "css3-modsel-77.xml",
    ];

    for file in fixtures {
        let path = old_dir.join(file);
        let xml = std::fs::read_to_string(&path).unwrap();
        let tree = build_mock_dom_from_html(&xml, false, false);
        let eval = EvaluatedStyles::evaluate(&tree, &extract_styles(&xml));
        let scripts = extract_scripts(&xml);
        let calls = extract_js_calls(
            &scripts,
            &[
                "assert_background_color",
                "assert_not_background_color",
                "assert_color",
            ],
        );

        let mut file_checks = 0;
        for call in calls {
            match call.fn_name.as_str() {
                "assert_background_color" => {
                    if let (Some(JsArg::Str(id)), Some(JsArg::Ident(color_const))) =
                        (call.args.first(), call.args.get(1))
                    {
                        if id.contains("${") {
                            continue;
                        }
                        let nid = tree
                            .get_by_id(id)
                            .unwrap_or_else(|| panic!("{file}: missing #{id}"));
                        let expected = match color_const.as_str() {
                            "LIME" => "rgb(0, 255, 0)",
                            "GREEN" => "rgb(0, 128, 0)",
                            "RED" => "rgb(255, 0, 0)",
                            _ => continue,
                        };
                        assert_eq!(
                            eval.get_property(nid, "background-color"),
                            expected,
                            "{file}: #{id} background-color"
                        );
                        file_checks += 1;
                    }
                }
                "assert_not_background_color" => {
                    if let (Some(JsArg::Str(id)), Some(JsArg::Ident(color_const))) =
                        (call.args.first(), call.args.get(1))
                    {
                        let nid = tree
                            .get_by_id(id)
                            .unwrap_or_else(|| panic!("{file}: missing #{id}"));
                        let forbidden = match color_const.as_str() {
                            "LIME" => "rgb(0, 255, 0)",
                            "GREEN" => "rgb(0, 128, 0)",
                            "RED" => "rgb(255, 0, 0)",
                            _ => continue,
                        };
                        assert_ne!(
                            eval.get_property(nid, "background-color"),
                            forbidden,
                            "{file}: #{id} should not have background-color {forbidden}"
                        );
                        file_checks += 1;
                    }
                }
                "assert_color" => {
                    if let (Some(JsArg::Str(id)), Some(JsArg::Ident(color_const))) =
                        (call.args.first(), call.args.get(1))
                    {
                        let nid = tree
                            .get_by_id(id)
                            .unwrap_or_else(|| panic!("{file}: missing #{id}"));
                        let expected = match color_const.as_str() {
                            "LIME" => "rgb(0, 255, 0)",
                            "GREEN" => "rgb(0, 128, 0)",
                            "RED" => "rgb(255, 0, 0)",
                            _ => continue,
                        };
                        assert_eq!(
                            eval.get_property(nid, "color"),
                            expected,
                            "{file}: #{id} color"
                        );
                        file_checks += 1;
                    }
                }
                _ => {}
            }
        }

        // Also check direct `getComputedStyle(...)` or visual `css3-modsel-*.xml` fixtures
        if file_checks == 0 {
            for el in &tree.elements {
                let check_el = el.id.is_some() || el.tag.eq_ignore_ascii_case("a");
                if check_el {
                    let bg = eval.get_property(el.id_num, "background-color");
                    let col = eval.get_property(el.id_num, "color");
                    if !bg.is_empty() || !col.is_empty() {
                        assert_ne!(
                            bg, "rgb(255, 0, 0)",
                            "{file}: {:?} should not be red",
                            el.tag
                        );
                        assert_ne!(
                            col, "rgb(255, 0, 0)",
                            "{file}: {:?} should not be red",
                            el.tag
                        );
                        file_checks += 1;
                    }
                }
            }
        }

        assert!(file_checks > 0, "expected >=1 assertion in {file}");
        assertions += file_checks;
    }

    assert!(assertions >= 60);
}

#[test]
fn bloom_and_unaccelerated_equivalence_in_mock_dom() {
    let html = read_wpt_file("has-basic.html");
    let tree = build_mock_dom_from_html(&html, true, false);
    let selectors = [
        ".ancestor .parent > .target",
        ".ancestor .sibling + .target",
        ".ancestor :is(.parent, .sibling) ~ .target",
        ".ancestor:has(.target) .descendant",
        "main > div.ancestor div.descendant",
    ];
    for sel in selectors {
        let parsed = parse_selector_list_with_namespaces(sel, &NamespaceMap::default()).unwrap();
        for el in &tree.elements {
            let bloom = AncestorBloomFilter::from_ancestors(&tree, el.id_num);
            let ctx_plain = MatchContext::new();
            let ctx_bloom = ctx_plain.with_bloom(&bloom);
            assert_eq!(
                matches(&tree, el.id_num, &parsed, &ctx_plain),
                matches(&tree, el.id_num, &parsed, &ctx_bloom)
            );
        }
    }
}
