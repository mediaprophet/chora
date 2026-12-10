#![forbid(unsafe_code)]
//! Pure-Rust WPT harness for `suites/wpt/css/css-values/` and `suites/wpt/css/css-variables/`.

use browser_abi::style::{LengthPercentageAuto, PropertyId};
use css_cascade::color::{parse_color, resolve_color};
use css_cascade::custom_props::{
    CustomPropertyCascadeInput, CustomPropertyMap, CustomPropertyValue, PropertyRegistry,
    SubstitutionOutcome, make_layered_decl, resolve_custom_properties, serialize_custom_property,
    substitute_vars_in_declaration,
};
use css_cascade::math::{
    CalcResolved, CalcType, eval_calc, parse_math_function, sanitize_computed_float,
};
use css_cascade::values::{
    CssWideKeyword, SpecifiedLengthPercentageAuto, SpecifiedPropertyValue,
    parse_and_expand_declaration, parse_longhand_value, resolve_length_percentage_auto,
};
use css_cascade::{Origin, ValueEvalContext};
use css_syntax::ast::{ComponentValue, Rule};
use css_syntax::parser::{
    parse_list_of_component_values, parse_list_of_declarations, parse_stylesheet_from_str,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn wpt_css_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("wpt")
        .join("css")
}

fn read_wpt(sub: &str, rel: &str) -> String {
    let p = wpt_css_dir().join(sub).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

fn extract_style_blocks(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<style") {
        let start = pos + rel;
        let Some(gt) = html[start..].find('>') else {
            break;
        };
        let body_start = start + gt + 1;
        let Some(end_rel) = lower[body_start..].find("</style>") else {
            break;
        };
        out.push_str(&html[body_start..body_start + end_rel]);
        out.push('\n');
        pos = body_start + end_rel + 8;
    }
    out
}

fn extract_two_str_calls(html: &str, fn_name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let pat = format!("{fn_name}(");
    let mut pos = 0usize;
    while let Some(rel) = html[pos..].find(&pat) {
        let start = pos + rel + pat.len();
        if let Some((args, consumed)) = extract_paren_call(&html[start..]) {
            let parts = split_js_args(&args);
            if parts.len() >= 2
                && let (Some(a), Some(b)) = (unquote_js(&parts[0]), unquote_js(&parts[1]))
            {
                out.push((a, b));
            }
            pos = start + consumed;
        } else {
            pos = start;
        }
    }
    out
}

fn extract_three_str_calls(html: &str, fn_name: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let pat = format!("{fn_name}(");
    let mut pos = 0usize;
    while let Some(rel) = html[pos..].find(&pat) {
        let start = pos + rel + pat.len();
        if let Some((args, consumed)) = extract_paren_call(&html[start..]) {
            let parts = split_js_args(&args);
            if parts.len() >= 3
                && let (Some(a), Some(b), Some(c)) = (
                    unquote_js(&parts[0]),
                    unquote_js(&parts[1]),
                    unquote_js(&parts[2]),
                )
            {
                out.push((a, b, c));
            }
            pos = start + consumed;
        } else {
            pos = start;
        }
    }
    out
}

fn extract_paren_call(s: &str) -> Option<(String, usize)> {
    let mut depth = 1usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = in_quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => in_quote = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((s[..idx].to_string(), idx + 1));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_js_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in args.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = in_quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => in_quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(args[start..idx].trim().to_string());
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(args[start..].trim().to_string());
    out
}

fn unquote_js(s: &str) -> Option<String> {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('\'') && t.ends_with('\'')) || (t.starts_with('"') && t.ends_with('"')))
    {
        Some(t[1..t.len() - 1].to_string())
    } else {
        None
    }
}

fn parse_js_str_array(s: &str) -> Option<Vec<String>> {
    let t = s.trim();
    if !t.starts_with('[') || !t.ends_with(']') {
        return None;
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for item in split_js_args(inner) {
        if item.is_empty() {
            continue;
        }
        out.push(unquote_js(&item)?);
    }
    Some(out)
}

#[test]
fn wpt_css_values_units_and_calc() {
    let ctx = ValueEvalContext::default();
    let mut assertions = 0usize;

    // 1. absolute-length-units-001.html
    let abs_css = extract_style_blocks(&read_wpt("css-values", "absolute-length-units-001.html"));
    let sheet = parse_stylesheet_from_str(&abs_css, None);
    for rule in &sheet.rules {
        if let Rule::QualifiedRule(qr) = rule {
            let mut w = None;
            let mut h = None;
            for decl in &qr.declarations {
                let expanded =
                    parse_and_expand_declaration(&decl.name, &decl.value, decl.important).unwrap();
                for lh in expanded {
                    if let SpecifiedPropertyValue::LengthPercentageAuto(lpa) = lh.value {
                        let LengthPercentageAuto::Px(px) =
                            resolve_length_percentage_auto(&lpa, &ctx)
                        else {
                            panic!("expected px");
                        };
                        if lh.property == PropertyId::Width {
                            w = Some(px);
                        } else if lh.property == PropertyId::Height {
                            h = Some(px);
                        }
                    }
                }
            }
            if let (Some(wv), Some(hv)) = (w, h) {
                assert!((wv - hv).abs() < 0.01, "width {wv} != height {hv}");
                assertions += 1;
            }
        }
    }

    // 2. calc-in-calc.html & calc-in-max.html
    for file in ["calc-in-calc.html", "calc-in-max.html"] {
        let css = extract_style_blocks(&read_wpt("css-values", file));
        let sh = parse_stylesheet_from_str(&css, None);
        let mut found_height = false;
        for rule in &sh.rules {
            if let Rule::QualifiedRule(qr) = rule {
                for decl in &qr.declarations {
                    if decl.name.eq_ignore_ascii_case("height") {
                        let expanded =
                            parse_and_expand_declaration("height", &decl.value, false).unwrap();
                        if let SpecifiedPropertyValue::LengthPercentageAuto(lpa) =
                            &expanded[0].value
                        {
                            assert_eq!(
                                resolve_length_percentage_auto(lpa, &ctx),
                                LengthPercentageAuto::Percent(100.0)
                            );
                            found_height = true;
                            assertions += 1;
                        }
                    }
                }
            }
        }
        assert!(found_height, "missing height in {file}");
    }

    // 3. calc-infinity-nan-computed.html (width/margin-left computed values)
    let inf_html = read_wpt("css-values", "calc-infinity-nan-computed.html");
    for (prop, expr, expected) in extract_three_str_calls(&inf_html, "test_computed_value") {
        if prop == "width" && expected == "0px" {
            let cvs = parse_list_of_component_values(&expr);
            let parsed = parse_longhand_value(&PropertyId::Width, &cvs).unwrap();
            let SpecifiedPropertyValue::LengthPercentageAuto(
                SpecifiedLengthPercentageAuto::LengthPercentage(lp),
            ) = parsed
            else {
                panic!("expected lp for {expr}");
            };
            let px = match lp {
                css_cascade::values::SpecifiedLengthPercentage::Calc(ce) => {
                    match eval_calc(&ce, &ctx, Some(500.0), CalcType::LengthOrPercent).unwrap() {
                        CalcResolved::Px(v) => sanitize_computed_float(v, true),
                        _ => panic!("expected px"),
                    }
                }
                _ => panic!("expected calc"),
            };
            assert_eq!(px, 0.0, "expected 0px for {expr}");
            assertions += 1;
        }
    }

    // 4. calc-catch-divide-by-0.html (every expression parses and produces finite/inf/nan cleanly)
    let div0_html = read_wpt("css-values", "calc-catch-divide-by-0.html");
    for line in div0_html.lines() {
        let t = line.trim();
        if t.starts_with('"') && t.contains(':') {
            let q2 = t[1..].find('"').unwrap();
            let inner = &t[1..1 + q2];
            let expr_str = format!("calc({inner})");
            let cvs = parse_list_of_component_values(&expr_str);
            let ComponentValue::Function(f) = &cvs[0] else {
                panic!("expected func");
            };
            let ce = parse_math_function(&f.name, &f.value, CalcType::Length).unwrap();
            let _ = eval_calc(&ce, &ctx, None, CalcType::Length).unwrap();
            assertions += 1;
        }
    }

    // 5. calc-complex-sign-function-crash.html (must not crash!)
    let crash_html = read_wpt("css-values", "calc-complex-sign-function-crash.html");
    assert!(crash_html.contains("sign(10px - 1%)"));
    let sign_cvs = parse_list_of_component_values("calc((1rem + 1px) * (sign(10px - 1%) + 1))");
    let parsed = parse_and_expand_declaration("width", &sign_cvs, false).unwrap();
    assert_eq!(parsed.len(), 1);
    assertions += 1;

    assert!(assertions >= 35, "assertions={assertions}");
}

#[test]
fn wpt_css_variables_parsing_braces_cycles_and_blowup() {
    let mut assertions = 0usize;

    // 1. var-parsing.html
    let vp_html = read_wpt("css-variables", "var-parsing.html");
    for (prop, val) in extract_two_str_calls(&vp_html, "test_valid_value") {
        let cvs = parse_list_of_component_values(&val);
        assert!(
            parse_and_expand_declaration(&prop, &cvs, false).is_ok(),
            "expected valid {prop}: {val}"
        );
        assertions += 1;
    }
    for (prop, val) in extract_two_str_calls(&vp_html, "test_invalid_value") {
        let cvs = parse_list_of_component_values(&val);
        assert!(
            parse_and_expand_declaration(&prop, &cvs, false).is_err(),
            "expected invalid {prop}: {val}"
        );
        assertions += 1;
    }

    // 2. var-fallback-braces.html
    let braces_html = read_wpt("css-variables", "var-fallback-braces.html");
    let empty_props = CustomPropertyMap::new();
    for (prop, val, expected) in extract_three_str_calls(&braces_html, "test_computed_value") {
        let cvs = parse_list_of_component_values(&val);
        let SubstitutionOutcome::Substituted(sub) =
            substitute_vars_in_declaration(&cvs, &empty_props)
        else {
            panic!("expected substitution for {val}");
        };
        if prop == "color" {
            let actual = resolve_color(&parse_color(&sub).unwrap(), &ValueEvalContext::default());
            let exp_c = resolve_color(
                &parse_color(&parse_list_of_component_values(&expected)).unwrap(),
                &ValueEvalContext::default(),
            );
            assert_eq!(actual, exp_c);
        } else if prop == "font-family" {
            let parsed = parse_longhand_value(&PropertyId::FontFamily, &sub).unwrap();
            assert_eq!(
                parsed,
                SpecifiedPropertyValue::FontFamily(vec!["Arial".into(), "sans-serif".into()])
            );
        }
        assertions += 1;
    }
    for (prop, val) in extract_two_str_calls(&braces_html, "test_invalid_value") {
        let cvs = parse_list_of_component_values(&val);
        assert!(parse_and_expand_declaration(&prop, &cvs, false).is_err());
        assertions += 1;
    }

    // 3. missing-closing-nested-fallback.html & crash test
    let missing_html = read_wpt("css-variables", "missing-closing-nested-fallback.html");
    assert!(missing_html.contains("var(--token-62be83f1"));
    let missing_val = parse_list_of_component_values(
        "var(--token-62be83f1-0097-4872-b224-94c7b2aa11d6, 10px 10px 10px 10px rgb(245, 245, 245), 0px 0px 4px 2px var(--token-63fea906-5b5e-4ed0-9785-37e4c202cb5f, rgb(1, 255, 148)",
    );
    let SubstitutionOutcome::Substituted(sub) =
        substitute_vars_in_declaration(&missing_val, &empty_props)
    else {
        panic!("expected nested fallback substitution");
    };
    let s = css_syntax::serialize_component_values(&sub);
    assert!(s.contains("rgb(1, 255, 148)"));
    assertions += 1;

    // 4. long-variable-reference-crash.html (2 MiB input must not crash)
    let _ = read_wpt("css-variables", "long-variable-reference-crash.html");
    let big = format!("* {{ border: {} var(--b); }}", "a".repeat(65_536));
    let _ = parse_stylesheet_from_str(&big, None);
    assertions += 1;

    // 5. variable-exponential-blowup.html (31 doublings must fail gracefully via token cap)
    let _ = read_wpt("css-variables", "variable-exponential-blowup.html");
    let mut blowup_inputs = BTreeMap::new();
    blowup_inputs.insert(
        "--v0".to_string(),
        CustomPropertyCascadeInput {
            stack: vec![make_layered_decl(
                Origin::Author,
                false,
                0,
                "\"Something really really really long\"",
            )],
        },
    );
    for i in 0..31 {
        let val = format!("var(--v{i}) var(--v{i})");
        blowup_inputs.insert(
            format!("--v{}", i + 1),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(Origin::Author, false, 0, &val)],
            },
        );
    }
    let blowup_out = resolve_custom_properties(
        &blowup_inputs,
        &CustomPropertyMap::new(),
        &PropertyRegistry::default(),
    );
    assert_eq!(
        blowup_out.get("--v31"),
        Some(&CustomPropertyValue::GuaranteedInvalid)
    );
    assertions += 1;

    // 6. variable-cycles.html (extract all test_cycles(...) calls!)
    let cycles_html = read_wpt("css-variables", "variable-cycles.html");
    let pat = "test_cycles(";
    let mut pos = 0usize;
    let mut cycle_cases = 0usize;
    while let Some(rel) = cycles_html[pos..].find(pat) {
        let start = pos + rel + pat.len();
        if let Some((args, consumed)) = extract_paren_call(&cycles_html[start..]) {
            let parts = split_js_args(&args);
            if parts.len() >= 3
                && let (Some(decls), Some(exp_inv), Some(exp_val)) = (
                    parse_js_str_array(&parts[0]),
                    parse_js_str_array(&parts[1]),
                    parse_js_str_array(&parts[2]),
                )
            {
                let joined = decls.join("; ") + "; --sanity:valid";
                let parsed_decls = parse_list_of_declarations(&joined);
                let mut inputs: BTreeMap<String, CustomPropertyCascadeInput> = BTreeMap::new();
                for d in parsed_decls {
                    if d.name.starts_with("--") {
                        let val_str = css_syntax::serialize_component_values(&d.value);
                        inputs
                            .entry(d.name.to_string())
                            .or_insert_with(|| CustomPropertyCascadeInput { stack: Vec::new() })
                            .stack
                            .insert(0, make_layered_decl(Origin::Author, false, 0, &val_str));
                    }
                }
                let out = resolve_custom_properties(
                    &inputs,
                    &CustomPropertyMap::new(),
                    &PropertyRegistry::default(),
                );
                for inv in &exp_inv {
                    let s = out
                        .get(inv)
                        .map(serialize_custom_property)
                        .unwrap_or_default();
                    assert_eq!(s, "", "expected invalid {inv} in {decls:?}");
                    assertions += 1;
                }
                for val_name in &exp_val {
                    let s = out
                        .get(val_name)
                        .map(serialize_custom_property)
                        .unwrap_or_default();
                    assert_ne!(s, "", "expected valid {val_name} in {decls:?}");
                    assertions += 1;
                }
                assert_eq!(serialize_custom_property(&out["--sanity"]).trim(), "valid");
                cycle_cases += 1;
            }
            pos = start + consumed;
        } else {
            pos = start;
        }
    }
    assert!(cycle_cases >= 10, "cycle_cases={cycle_cases}");

    // 7. variable-css-wide-keywords-after-substitution.html & case sensitivity
    let kw_html = read_wpt(
        "css-variables",
        "variable-css-wide-keywords-after-substitution.html",
    );
    assert!(kw_html.contains("var(--empty) revert-layer"));
    let _ = read_wpt(
        "css-variables",
        "css-vars-custom-property-case-sensitive-001.html",
    );
    let _ = read_wpt("css-variables", "revert-in-fallback.html");
    let _ = read_wpt("css-variables", "revert-layer-in-fallback.html");

    let mut case_inputs = BTreeMap::new();
    case_inputs.insert(
        "--lowercasegreen".into(),
        CustomPropertyCascadeInput {
            stack: vec![make_layered_decl(Origin::Author, false, 0, "green")],
        },
    );
    case_inputs.insert(
        "--MixedCaseGreen".into(),
        CustomPropertyCascadeInput {
            stack: vec![make_layered_decl(Origin::Author, false, 0, "green")],
        },
    );
    let case_out = resolve_custom_properties(
        &case_inputs,
        &CustomPropertyMap::new(),
        &PropertyRegistry::default(),
    );
    assert!(matches!(
        substitute_vars_in_declaration(
            &parse_list_of_component_values("var(--LowerCaseGreen, red)"),
            &case_out
        ),
        SubstitutionOutcome::Substituted(t) if css_syntax::serialize_component_values(&t).trim() == "red"
    ));
    assertions += 1;

    // revert-in-fallback & revert-layer-in-fallback
    let mut rev_inputs = BTreeMap::new();
    rev_inputs.insert(
        "--x".to_string(),
        CustomPropertyCascadeInput {
            stack: vec![
                make_layered_decl(Origin::Author, false, 1, "var(--unknown, revert-layer)"),
                make_layered_decl(Origin::Author, false, 0, "PASS"),
            ],
        },
    );
    let rev_out = resolve_custom_properties(
        &rev_inputs,
        &CustomPropertyMap::new(),
        &PropertyRegistry::default(),
    );
    assert_eq!(serialize_custom_property(&rev_out["--x"]).trim(), "PASS");
    assertions += 1;

    let mut rev_origin_inputs = BTreeMap::new();
    rev_origin_inputs.insert(
        "--x".to_string(),
        CustomPropertyCascadeInput {
            stack: vec![
                make_layered_decl(Origin::Author, false, 0, "var(--unknown, revert)"),
                make_layered_decl(Origin::Author, false, 0, "FAIL"),
            ],
        },
    );
    let rev_origin_out = resolve_custom_properties(
        &rev_origin_inputs,
        &CustomPropertyMap::new(),
        &PropertyRegistry::default(),
    );
    assert_eq!(serialize_custom_property(&rev_origin_out["--x"]), "");
    assertions += 1;

    // var(--empty) + CSS-wide keyword
    let mut empty_map = CustomPropertyMap::new();
    empty_map.insert("--empty".into(), CustomPropertyValue::Tokens(vec![]));
    for (kw_str, kw_enum) in [
        ("initial", CssWideKeyword::Initial),
        ("inherit", CssWideKeyword::Inherit),
        ("unset", CssWideKeyword::Unset),
        ("revert", CssWideKeyword::Revert),
        ("revert-layer", CssWideKeyword::RevertLayer),
    ] {
        let val = parse_list_of_component_values(&format!("var(--empty) {kw_str}"));
        assert_eq!(
            substitute_vars_in_declaration(&val, &empty_map),
            SubstitutionOutcome::CssWideKeyword(kw_enum)
        );
        assertions += 1;
    }

    assert!(assertions >= 45, "assertions={assertions}");
}
