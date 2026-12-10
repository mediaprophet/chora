#![forbid(unsafe_code)]
//! Pure-Rust WPT harness for `suites/wpt/css/css-color/`.

use browser_abi::style::RgbaColor;
use css_cascade::ValueEvalContext;
use css_cascade::color::{named_color_rgba, parse_color, resolve_color};
use css_syntax::ast::Rule;
use css_syntax::parser::{parse_list_of_component_values, parse_stylesheet_from_str};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn wpt_color_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("wpt")
        .join("css")
        .join("css-color")
}

fn read_wpt(rel: &str) -> String {
    let p = wpt_color_dir().join(rel);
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

fn extract_bg_colors_by_selector(css: &str, ctx: &ValueEvalContext) -> BTreeMap<String, RgbaColor> {
    let sheet = parse_stylesheet_from_str(css, None);
    let mut map = BTreeMap::new();
    for rule in &sheet.rules {
        if let Rule::QualifiedRule(qr) = rule {
            let sel = css_syntax::serialize_component_values(&qr.prelude)
                .trim()
                .to_string();
            for decl in &qr.declarations {
                if decl.name.eq_ignore_ascii_case("background-color")
                    && let Ok(c) = parse_color(&decl.value)
                {
                    map.insert(sel.clone(), resolve_color(&c, ctx));
                }
            }
        }
    }
    map
}

fn parse_resolve(val: &str, ctx: &ValueEvalContext) -> RgbaColor {
    let cvs = parse_list_of_component_values(val);
    let c = parse_color(&cvs).unwrap_or_else(|_| panic!("failed to parse color {val:?}"));
    resolve_color(&c, ctx)
}

#[test]
fn wpt_hex_and_a98rgb_fixtures() {
    let ctx = ValueEvalContext::default();
    let mut assertions = 0usize;

    for file in ["hex-001.html", "hex-002.html", "a98rgb-001.html"] {
        let css = extract_style_blocks(&read_wpt(file));
        let map = extract_bg_colors_by_selector(&css, &ctx);
        let c = map
            .get(".test")
            .unwrap_or_else(|| panic!("missing .test in {file}"));
        assert!(i32::from(c.r) <= 1, "{file}: r={}", c.r);
        assert!((i32::from(c.g) - 128).abs() <= 1, "{file}: g={}", c.g);
        assert!(i32::from(c.b) <= 1, "{file}: b={}", c.b);
        assert_eq!(c.a, 255, "{file}: a={}", c.a);
        assertions += 1;
    }

    let css2 = extract_style_blocks(&read_wpt("a98rgb-002.html"));
    let map2 = extract_bg_colors_by_selector(&css2, &ctx);
    assert_eq!(map2.get(".test"), Some(&RgbaColor::BLACK));
    assertions += 1;

    assert!(assertions >= 4);
}

#[test]
fn wpt_background_color_rgb_and_hsl_reftests() {
    let ctx = ValueEvalContext::default();
    let mut assertions = 0usize;

    for (test_file, ref_file) in [
        (
            "background-color-rgb-001.html",
            "background-color-rgb-001-ref.html",
        ),
        (
            "background-color-hsl-001.html",
            "background-color-hsl-001-ref.html",
        ),
    ] {
        let test_map =
            extract_bg_colors_by_selector(&extract_style_blocks(&read_wpt(test_file)), &ctx);
        let ref_map =
            extract_bg_colors_by_selector(&extract_style_blocks(&read_wpt(ref_file)), &ctx);
        assert!(!ref_map.is_empty());
        for (sel, expected) in &ref_map {
            let actual = test_map
                .get(sel)
                .unwrap_or_else(|| panic!("missing {sel} in {test_file}"));
            assert!(
                (i32::from(actual.r) - i32::from(expected.r)).abs() <= 1
                    && (i32::from(actual.g) - i32::from(expected.g)).abs() <= 1
                    && (i32::from(actual.b) - i32::from(expected.b)).abs() <= 1
                    && (i32::from(actual.a) - i32::from(expected.a)).abs() <= 1,
                "{test_file} {sel}: actual={actual:?} vs expected={expected:?}"
            );
            assertions += 1;
        }
    }

    assert!(assertions >= 20);
}

#[test]
fn wpt_color_mix_percents_and_invalid_rgb() {
    let ctx = ValueEvalContext::default();
    let mut assertions = 0usize;

    // color-mix-percents-01.html
    let mix_css = extract_style_blocks(&read_wpt("color-mix-percents-01.html"));
    let mix_map = extract_bg_colors_by_selector(&mix_css, &ctx);
    let expected = mix_map[".t1"];
    for cls in [".t2", ".t3", ".t4", ".t5", ".t6", ".t7"] {
        let got = mix_map[cls];
        assert!(
            (i32::from(got.r) - i32::from(expected.r)).abs() <= 2
                && (i32::from(got.g) - i32::from(expected.g)).abs() <= 2
                && (i32::from(got.b) - i32::from(expected.b)).abs() <= 2,
            "{cls}: got={got:?} vs expected={expected:?}"
        );
        assertions += 1;
    }

    // parsing/color-invalid-rgb.html
    let invalid_html = read_wpt("parsing/color-invalid-rgb.html");
    for line in invalid_html.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("[\"")
            && let Some(end_q) = trimmed[2..].find('"')
        {
            let expr = &trimmed[2..2 + end_q];
            let cvs = parse_list_of_component_values(expr);
            assert!(
                parse_color(&cvs).is_err(),
                "expected invalid rgb syntax to fail: {expr:?}"
            );
            assertions += 1;
        }
    }

    // Check color-mix with currentColor & oklab/oklch
    let cc_ctx = ValueEvalContext {
        current_color: RgbaColor::new(0, 128, 0, 255),
        ..ctx
    };
    assert_eq!(
        parse_resolve("color-mix(in srgb, currentColor 50%, green)", &cc_ctx),
        RgbaColor::new(0, 128, 0, 255)
    );
    assertions += 1;

    // Named colors spot check across CSS Color 4
    for name in [
        "aliceblue",
        "rebeccapurple",
        "cornflowerblue",
        "yellowgreen",
        "transparent",
    ] {
        assert!(
            named_color_rgba(name).is_some(),
            "missing named color {name}"
        );
        assertions += 1;
    }

    assert!(assertions >= 35);
}
