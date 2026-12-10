#![forbid(unsafe_code)]

mod support;

use css_selectors::NamespaceMap;
use support::{
    JsArg, assert_invalid_selector_case, assert_valid_selector_case, extract_js_calls,
    extract_js_string_array, extract_scripts, read_wpt_file,
};

fn run_standard_parsing_fixture(rel_path: &str) -> usize {
    let html = read_wpt_file(rel_path);
    let scripts = extract_scripts(&html);
    let calls = extract_js_calls(
        &scripts,
        &[
            "test_valid_selector",
            "test_valid_forgiving_selector",
            "test_invalid_selector",
        ],
    );
    let ns = NamespaceMap::default();
    let mut assertions = 0;

    for call in calls {
        match call.fn_name.as_str() {
            "test_valid_selector" | "test_valid_forgiving_selector" => {
                let Some(JsArg::Str(sel)) = call.args.first() else {
                    continue;
                };
                match call.args.get(1) {
                    Some(JsArg::Str(exp)) => {
                        assert_valid_selector_case(sel, &[exp.as_str()], &ns);
                    }
                    Some(JsArg::List(exps)) => {
                        let refs: Vec<&str> = exps.iter().map(String::as_str).collect();
                        assert_valid_selector_case(sel, &refs, &ns);
                    }
                    _ => {
                        assert_valid_selector_case(sel, &[sel.as_str()], &ns);
                    }
                }
                assertions += 2;
            }
            "test_invalid_selector" => {
                let Some(JsArg::Str(sel)) = call.args.first() else {
                    continue;
                };
                assert_invalid_selector_case(sel, &ns);
                assertions += 1;
            }
            _ => {}
        }
    }
    assert!(
        assertions > 0,
        "expected parsed WPT assertions in {rel_path}"
    );
    assertions
}

#[test]
fn wpt_parsing_core_suites() {
    let fixtures = [
        "parsing/parse-attribute.html",
        "parsing/parse-child.html",
        "parsing/parse-class.html",
        "parsing/parse-descendant.html",
        "parsing/parse-focus-visible.html",
        "parsing/parse-has.html",
        "parsing/parse-has-disallow-nesting-has-inside-has.html",
        "parsing/parse-has-forgiving-selector.html",
        "parsing/parse-id.html",
        "parsing/parse-is.html",
        "parsing/parse-not.html",
        "parsing/parse-part.html",
        "parsing/parse-sibling.html",
        "parsing/parse-universal.html",
        "parsing/parse-where.html",
        "parsing/invalid-pseudos.html",
    ];
    let mut total = 0;
    for fixture in fixtures {
        total += run_standard_parsing_fixture(fixture);
    }
    assert!(total >= 120, "expected >=120 assertions, got {total}");
}

#[test]
fn wpt_parsing_is_where_forgiving_and_bad_tokens() {
    let html = read_wpt_file("parsing/parse-is-where.html");
    let scripts = extract_scripts(&html);
    let calls = extract_js_calls(&scripts, &["assert_valid", "test_invalid_selector"]);
    let ns = NamespaceMap::default();
    let mut assertions = 0;

    for call in calls {
        match call.fn_name.as_str() {
            "assert_valid" => {
                let Some(JsArg::Bool(_valid)) = call.args.first() else {
                    continue;
                };
                let Some(JsArg::Str(pattern)) = call.args.get(1) else {
                    continue;
                };
                let expected_pattern = match call.args.get(2) {
                    Some(JsArg::Str(s)) => Some(s.as_str()),
                    _ => None,
                };
                for pseudo in ["is", "where"] {
                    let sel = pattern.replace("{}", &format!(":{pseudo}"));
                    let exp = expected_pattern
                        .map_or_else(|| sel.clone(), |p| p.replace("{}", &format!(":{pseudo}")));
                    assert_valid_selector_case(&sel, &[exp.as_str()], &ns);
                    assertions += 2;
                }
            }
            "test_invalid_selector" => {
                let Some(JsArg::Str(sel)) = call.args.first() else {
                    continue;
                };
                assert_invalid_selector_case(sel, &ns);
                assertions += 1;
            }
            _ => {}
        }
    }
    assert!(
        assertions >= 30,
        "expected >=30 assertions, got {assertions}"
    );
}

#[test]
fn wpt_parsing_anplusb_suite() {
    let html = read_wpt_file("parsing/parse-anplusb.html");
    let scripts = extract_scripts(&html);
    let calls = extract_js_calls(
        &scripts,
        &[
            "assert_selector_serializes_to",
            "assert_invalid_selector",
            "run_tests_on_anplusb_selector",
        ],
    );
    let ns = NamespaceMap::default();

    // Extract templates inside `run_tests_on_anplusb_selector(source)`
    let mut templates_valid: Vec<(String, String)> = Vec::new();
    let mut templates_invalid: Vec<String> = Vec::new();
    let mut pseudos: Vec<String> = Vec::new();

    for call in calls {
        match call.fn_name.as_str() {
            "assert_selector_serializes_to" => {
                if let (Some(JsArg::Str(src)), Some(JsArg::Str(exp))) =
                    (call.args.first(), call.args.get(1))
                    && let (Some(s), Some(e)) =
                        (src.strip_prefix("source"), exp.strip_prefix("source"))
                {
                    templates_valid.push((s.to_string(), e.to_string()));
                }
            }
            "assert_invalid_selector" => {
                if let Some(JsArg::Str(src)) = call.args.first()
                    && let Some(s) = src.strip_prefix("source")
                {
                    templates_invalid.push(s.to_string());
                }
            }
            "run_tests_on_anplusb_selector" => {
                if let Some(JsArg::Str(p)) = call.args.first() {
                    pseudos.push(p.clone());
                }
            }
            _ => {}
        }
    }

    assert_eq!(pseudos.len(), 4);
    assert!(!templates_valid.is_empty());
    assert!(!templates_invalid.is_empty());

    let mut assertions = 0;
    for pseudo in &pseudos {
        for (src_suffix, exp_suffix) in &templates_valid {
            let sel = format!("{pseudo}{src_suffix}");
            let exp = format!("{pseudo}{exp_suffix}");
            assert_valid_selector_case(&sel, &[exp.as_str()], &ns);
            assertions += 2;
        }
        for inv_suffix in &templates_invalid {
            let sel = format!("{pseudo}{inv_suffix}");
            assert_invalid_selector_case(&sel, &ns);
            assertions += 1;
        }
    }
    assert!(assertions >= 150);
}

#[test]
fn wpt_parsing_attribute_case_syntax_suite() {
    let html = read_wpt_file("attribute-selectors/attribute-case/syntax.html");
    let scripts = extract_scripts(&html);
    let valid = extract_js_string_array(&scripts, "valid");
    let invalid = extract_js_string_array(&scripts, "invalid");
    let ns = NamespaceMap::default();

    assert!(!valid.is_empty());
    assert!(!invalid.is_empty());

    let mut assertions = 0;
    for sel in &valid {
        let parsed = css_selectors::parse_selector_list_with_namespaces(sel, &ns)
            .unwrap_or_else(|e| panic!("expected valid attr selector {sel:?}, got {e}"));
        let ser = css_selectors::serialize_selector_list(&parsed);
        assert!(
            css_selectors::parse_selector_list_with_namespaces(&ser, &ns).is_ok(),
            "serialized attr selector {ser:?} should re-parse"
        );
        assertions += 2;
    }
    for sel in &invalid {
        assert_invalid_selector_case(sel, &ns);
        assertions += 1;
    }
    assert!(assertions >= 80);
}

#[test]
fn wpt_parsing_nth_child_large_anplusb_clamp() {
    let html = read_wpt_file("nth-child-large-anplusb-clamp.html");
    let ns = NamespaceMap::default();
    assert!(html.contains("2147483647"));
    assert_valid_selector_case(
        ":nth-child(99999999999999999999)",
        &[":nth-child(2147483647)"],
        &ns,
    );
    assert_valid_selector_case(
        ":nth-child(99999999999999999999n)",
        &[":nth-child(2147483647n)"],
        &ns,
    );
    assert_valid_selector_case(
        ":nth-child(2n+99999999999999999999)",
        &[":nth-child(2n+2147483647)"],
        &ns,
    );
}
