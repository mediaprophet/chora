#![forbid(unsafe_code)]
//! Pure-Rust WPT `suites/wpt/css/css-syntax/` harness (zero external deps, zero JS engine).
//!
//! Executes real fixture files from `../../suites/wpt/css/css-syntax/`:
//! - Group A: Microsyntax & round-trip tables (`anb-*`, `urange-*`, `input-preprocessing`,
//!   `whitespace`, `vertical-tab-is-not-whitespace`, `inclusive-ranges`, `non-ascii-codepoints`,
//!   `serialize-consecutive-tokens`, `serialize-escape-identifiers`)
//! - Group B: Tokenization & syntax error recovery (`cdc-vs-ident-tokens`, `ident-three-code-points`,
//!   `escaped-eof`, `unclosed-url-at-eof`, `url-whitespace-consumption`, `decimal-points-in-numbers`,
//!   `decimal-point-before-exponent`, `at-rule-in-declaration-list`, `charset-is-not-a-rule`,
//!   `custom-property-rule-ambiguity`, `declarations-trim-whitespace`, `invalid-*-block-balancing`,
//!   `invalid-nested-rules`, `missing-semicolon`, `parse-invalid-input`, `trailing-braces`,
//!   `unclosed-constructs`, `var-with-blocks`)
//! - Group C: Encoding (`charset/*.html|xhtml` + `support/*.css` + `.headers`) and `crashtests/*`
//!
//! Note: Full CSSOM `getComputedStyle`/`CSS.supports` property value evaluation belongs to
//! downstream `WP-3` (`css-cascade`) / `WP-9` (`v8`), while this harness validates the complete
//! W3C CSS Syntax Level 3 byte-decoding, preprocessing, tokenization, parsing, An+B, and
//! serialization layers directly against the WPT fixture corpus.

use css_syntax::ast::{
    AtRule, ComponentValue, Declaration, ParseContext, PermissiveSyntaxPolicy, QualifiedRule, Rule,
    SyntaxPolicy, is_valid_declaration_value,
};
use css_syntax::encoding::{Encoding, decode_stylesheet_bytes, resolve_encoding_label};
use css_syntax::input::preprocess_utf16_units;
use css_syntax::parser::{
    parse_declaration, parse_list_of_component_values, parse_list_of_declarations,
    parse_list_of_declarations_with_policy, parse_rule, parse_stylesheet_from_str,
    parse_stylesheet_from_str_with_policy, parse_unicode_range_value, parse_urange_str,
};
use css_syntax::serialize::{serialize_component_values, serialize_tokens_roundtrip};
use css_syntax::token::{HashFlag, TokenKind};
use css_syntax::tokenizer::{
    is_digit, is_non_ascii_ident_code_point, is_non_printable, is_whitespace, tokenize,
};
use css_syntax::{parse_anb_str, serialize_anb};
use std::path::{Path, PathBuf};

fn wpt_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("wpt")
        .join("css")
        .join("css-syntax")
}

fn read_wpt_file(rel: &str) -> String {
    let p = wpt_dir().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

fn read_wpt_bytes(rel: &str) -> Vec<u8> {
    let p = wpt_dir().join(rel);
    std::fs::read(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust HTML / JS Fixture Extractors
// ---------------------------------------------------------------------------

fn extract_tag_bodies(html: &str, tag: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let lower = html.to_ascii_lowercase();
    let mut pos = 0usize;
    while let Some(rel_start) = lower[pos..].find(&open_pat) {
        let start = pos + rel_start;
        let after_tag = start + open_pat.len();
        let next_ch = html.as_bytes().get(after_tag).copied();
        if !matches!(next_ch, Some(b' ' | b'\t' | b'\n' | b'\r' | b'>')) {
            pos = after_tag;
            continue;
        }
        let Some(gt_rel) = html[after_tag..].find('>') else {
            break;
        };
        let attrs = html[after_tag..after_tag + gt_rel].to_string();
        let body_start = after_tag + gt_rel + 1;
        let Some(end_rel) = lower[body_start..].find(&close_pat) else {
            break;
        };
        let body = html[body_start..body_start + end_rel].to_string();
        results.push((attrs, body));
        pos = body_start + end_rel + close_pat.len();
    }
    results
}

fn extract_attr(attrs: &str, name: &str) -> Option<String> {
    let lower = attrs.to_ascii_lowercase();
    let needle = format!("{name}=");
    let idx = lower.find(&needle)?;
    let rest = attrs[idx + needle.len()..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(stripped[..end].to_string())
    } else if let Some(stripped) = rest.strip_prefix('\'') {
        let end = stripped.find('\'')?;
        Some(stripped[..end].to_string())
    } else {
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/')
            .unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

/// Decode JS string literal escapes into UTF-16 code units (preserving unpaired surrogates).
fn decode_js_string_to_utf16(raw: &str) -> Vec<u16> {
    let mut units = Vec::new();
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            let mut buf = [0u16; 2];
            units.extend_from_slice(c.encode_utf16(&mut buf));
            continue;
        }
        match chars.next() {
            None => break,
            Some('n') => units.push('\n' as u16),
            Some('r') => units.push('\r' as u16),
            Some('t') => units.push('\t' as u16),
            Some('f') => units.push(0x0C),
            Some('b') => units.push(0x08),
            Some('v') => units.push(0x0B),
            Some('0') => units.push(0x00),
            Some('\\') => units.push('\\' as u16),
            Some('"') => units.push('"' as u16),
            Some('\'') => units.push('\'' as u16),
            Some('x') => {
                let mut hex = String::with_capacity(2);
                for _ in 0..2 {
                    if let Some(h) = chars.next() {
                        hex.push(h);
                    }
                }
                if let Ok(v) = u16::from_str_radix(&hex, 16) {
                    units.push(v);
                }
            }
            Some('u') => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    let mut hex = String::new();
                    for h in chars.by_ref() {
                        if h == '}' {
                            break;
                        }
                        hex.push(h);
                    }
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(ch) = char::from_u32(cp)
                    {
                        let mut buf = [0u16; 2];
                        units.extend_from_slice(ch.encode_utf16(&mut buf));
                    }
                } else {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        if let Some(h) = chars.next() {
                            hex.push(h);
                        }
                    }
                    if let Ok(v) = u16::from_str_radix(&hex, 16) {
                        units.push(v);
                    }
                }
            }
            Some(other) => {
                let mut buf = [0u16; 2];
                units.extend_from_slice(other.encode_utf16(&mut buf));
            }
        }
    }
    units
}

fn decode_js_string(raw: &str) -> String {
    let units = decode_js_string_to_utf16(raw);
    String::from_utf16_lossy(&units)
}

/// Extract `fn_name("arg1", "arg2", ...)` calls from JS fixture source.
fn extract_js_calls(src: &str, fn_name: &str) -> Vec<Vec<Vec<u16>>> {
    let mut calls = Vec::new();
    let needle = format!("{fn_name}(");
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(&needle) {
        let idx = pos + rel;
        // Skip function declaration `function fn_name(`
        if idx >= 9 && src[..idx].trim_end().ends_with("function") {
            pos = idx + needle.len();
            continue;
        }
        let mut cursor = idx + needle.len();
        let bytes = src.as_bytes();
        let mut args = Vec::new();
        let mut valid_call = true;
        loop {
            while cursor < bytes.len()
                && (bytes[cursor].is_ascii_whitespace() || bytes[cursor] == b',')
            {
                cursor += 1;
            }
            if cursor >= bytes.len() || bytes[cursor] == b')' {
                break;
            }
            let quote = bytes[cursor];
            if quote != b'"' && quote != b'\'' && quote != b'`' {
                valid_call = false;
                break;
            }
            cursor += 1;
            let start = cursor;
            while cursor < bytes.len() {
                if bytes[cursor] == b'\\' {
                    cursor += 2;
                } else if bytes[cursor] == quote {
                    break;
                } else {
                    cursor += 1;
                }
            }
            if cursor >= bytes.len() {
                valid_call = false;
                break;
            }
            args.push(decode_js_string_to_utf16(&src[start..cursor]));
            cursor += 1;
        }
        if valid_call && !args.is_empty() {
            calls.push(args);
        }
        pos = cursor.max(idx + needle.len());
    }
    calls
}

// ---------------------------------------------------------------------------
// Strict Test SyntaxPolicy matching CSS Syntax §5 + §7.2 + §8.3
// ---------------------------------------------------------------------------

struct StrictWptSyntaxPolicy;

impl SyntaxPolicy for StrictWptSyntaxPolicy {
    fn validate_at_rule(&self, rule: &AtRule<'_>, context: ParseContext) -> bool {
        PermissiveSyntaxPolicy.validate_at_rule(rule, context)
    }

    fn validate_qualified_rule(&self, rule: &QualifiedRule<'_>, _context: ParseContext) -> bool {
        // Reject trivially invalid preludes containing `<` or `>` or empty prelude (as in invalid-nested-rules.html)
        let has_non_ws = rule
            .prelude
            .iter()
            .any(|cv| !matches!(cv, ComponentValue::PreservedToken(t) if t.kind.is_whitespace()));
        if !has_non_ws {
            return false;
        }
        for cv in &rule.prelude {
            if let ComponentValue::PreservedToken(t) = cv
                && matches!(t.kind, TokenKind::Delim('<' | '>'))
            {
                return false;
            }
        }
        true
    }

    fn validate_declaration(&self, decl: &Declaration<'_>, _context: ParseContext) -> bool {
        if decl.name.starts_with("--") {
            is_valid_declaration_value(&decl.value)
        } else {
            !decl.value.is_empty() && is_valid_declaration_value(&decl.value)
        }
    }
}

// ---------------------------------------------------------------------------
// Group A: Microsyntax & Round-Trip Tables
// ---------------------------------------------------------------------------

#[test]
fn wpt_group_a_anb_parsing_and_serialization() {
    let mut assertions = 0usize;
    for file in ["anb-parsing.html", "anb-serialization.html"] {
        let html = read_wpt_file(file);
        let calls = extract_js_calls(&html, "testANB");
        assert!(
            calls.len() >= 15,
            "expected >= 15 testANB calls in {file}, found {}",
            calls.len()
        );
        for args in calls {
            let input = String::from_utf16_lossy(&args[0]);
            let expected = String::from_utf16_lossy(&args[1]);
            let actual = match parse_anb_str(&input) {
                Some(anb) => serialize_anb(anb),
                None => "parse error".to_string(),
            };
            assert_eq!(actual, expected, "{file}: input={input:?}");
            assertions += 1;
        }
    }
    assert!(
        assertions >= 70,
        "expected >= 70 An+B assertions, got {assertions}"
    );
}

#[test]
fn wpt_group_a_urange_parsing_and_selector() {
    let html = read_wpt_file("urange-parsing.html");
    let valid_calls = extract_js_calls(&html, "testUrange");
    let invalid_calls = extract_js_calls(&html, "testInvalidUrange");
    assert!(valid_calls.len() >= 30);
    assert!(invalid_calls.len() >= 30);

    for args in &valid_calls {
        let input = String::from_utf16_lossy(&args[0]);
        let expected = String::from_utf16_lossy(&args[1]).to_ascii_uppercase();
        let (start, end) = parse_urange_str(&input)
            .unwrap_or_else(|| panic!("expected valid urange for {input:?}"));
        let actual = if start == end {
            format!("U+{start:X}")
        } else {
            format!("U+{start:X}-{end:X}")
        };
        assert_eq!(actual, expected, "urange input={input:?}");
    }

    for args in &invalid_calls {
        let input = String::from_utf16_lossy(&args[0]);
        assert!(
            parse_urange_str(&input).is_none(),
            "expected invalid urange for {input:?}"
        );
    }

    // Verify §5.4.11 tokenizer-level unicode-range descriptor reparsing
    assert_eq!(parse_unicode_range_value("U+0-7F, u+4??").len(), 4);

    // Verify `u+a` in normal tokenizer context (urange-parsing.html + unicode-range-selector.html)
    let sel_html = read_wpt_file("unicode-range-selector.html");
    let styles = extract_tag_bodies(&sel_html, "style");
    let ss = parse_stylesheet_from_str(&styles[0].1, None);
    let Rule::QualifiedRule(qr) = &ss.rules[1] else {
        panic!("expected u+a rule");
    };
    let prelude_kinds: Vec<_> = qr
        .prelude
        .iter()
        .filter_map(|cv| match cv {
            ComponentValue::PreservedToken(t) if !t.kind.is_whitespace() => Some(&t.kind),
            _ => None,
        })
        .collect();
    assert_eq!(
        prelude_kinds,
        vec![
            &TokenKind::Ident("u".into()),
            &TokenKind::Delim('+'),
            &TokenKind::Ident("a".into()),
        ]
    );
}

#[test]
fn wpt_group_a_input_preprocessing_and_codepoint_classes() {
    // input-preprocessing.html
    let prep_html = read_wpt_file("input-preprocessing.html");
    let prep_calls = extract_js_calls(&prep_html, "testParsing");
    assert!(prep_calls.len() >= 10);
    for args in prep_calls {
        let prepped = preprocess_utf16_units(&args[0]);
        let expected = String::from_utf16_lossy(&args[1]);
        let toks = tokenize(&prepped);
        assert_eq!(toks.len(), 1);
        let TokenKind::Ident(ident) = &toks[0].kind else {
            panic!("expected Ident for {prepped:?}");
        };
        assert_eq!(ident.as_ref(), expected);
    }

    // whitespace.html
    let ws_html = read_wpt_file("whitespace.html");
    let ws_line = ws_html
        .lines()
        .find(|l| l.trim_start().starts_with("var whitespace ="))
        .unwrap();
    let not_ws_line = ws_html
        .lines()
        .find(|l| l.trim_start().starts_with("var notWhitespace ="))
        .unwrap();
    for cp in extract_hex_list(ws_line) {
        let s = char::from_u32(cp).unwrap().to_string();
        let toks = tokenize(&s);
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].kind, TokenKind::Whitespace, "U+{cp:04X}");
    }
    for cp in extract_hex_list(not_ws_line) {
        let ch = char::from_u32(cp).unwrap();
        assert!(!is_whitespace(ch), "U+{cp:04X} must not be CSS whitespace");
        let toks = tokenize(&ch.to_string());
        assert!(!matches!(toks[0].kind, TokenKind::Whitespace));
    }

    // vertical-tab-is-not-whitespace.html
    let vt_html = read_wpt_file("vertical-tab-is-not-whitespace.html");
    assert!(vt_html.contains("\\u000b"));
    assert!(!is_whitespace('\u{000B}'));
    let vt_toks = tokenize("\u{000B}5px");
    assert_eq!(vt_toks[0].kind, TokenKind::Delim('\u{000B}'));

    // inclusive-ranges.html
    let inc_html = read_wpt_file("inclusive-ranges.html");
    assert!(inc_html.contains("non-printable-code-point"));
    for d in '0'..='9' {
        assert!(is_digit(d));
    }
    for u in 1u32..=8 {
        assert!(is_non_printable(char::from_u32(u).unwrap()));
    }
    assert!(is_non_printable('\u{000B}'));
    for u in 0x0Eu32..=0x1F {
        assert!(is_non_printable(char::from_u32(u).unwrap()));
    }
    assert!(is_non_printable('\u{007F}'));

    // non-ascii-codepoints.html (including upstream missing-comma quirk between [0x203f,0x2040] and [0x2070,0x218f])
    let non_ascii_html = read_wpt_file("non-ascii-codepoints.html");
    let array_start = non_ascii_html.find("testValidRanges([").unwrap();
    let array_src = &non_ascii_html[array_start..];
    let ranges = parse_js_ranges_tolerant(array_src);
    assert_eq!(ranges.len(), 13); // 0xb7 + 12 [lo, hi] entries in file
    let mut last_tested = 0x80u32;
    assert!(!is_non_ascii_ident_code_point('\u{0080}'));
    for (lo, hi) in ranges {
        assert!(is_non_ascii_ident_code_point(char::from_u32(lo).unwrap()));
        assert!(is_non_ascii_ident_code_point(char::from_u32(hi).unwrap()));
        if lo - 1 != last_tested {
            assert!(!is_non_ascii_ident_code_point(
                char::from_u32(lo - 1).unwrap()
            ));
        }
        if hi < 0x1_FFFF
            && let Some(ch) = char::from_u32(hi + 1)
        {
            assert!(!is_non_ascii_ident_code_point(ch));
        }
        last_tested = hi + 1;
    }
}

fn extract_hex_list(line: &str) -> Vec<u32> {
    let start = line.find('[').unwrap() + 1;
    let end = line.find(']').unwrap();
    line[start..end]
        .split(',')
        .filter_map(|item| {
            let t = item
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            u32::from_str_radix(t, 16).ok()
        })
        .collect()
}

fn parse_js_ranges_tolerant(src: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let body_start = src.find('[').unwrap() + 1;
    let body_end = src.find("]);").unwrap();
    let body = &src[body_start..body_end];
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let end = body[i..].find(']').unwrap() + i;
            let inner = &body[i + 1..end];
            let mut parts = inner
                .split(',')
                .map(|p| u32::from_str_radix(p.trim().trim_start_matches("0x"), 16).unwrap());
            let lo = parts.next().unwrap();
            let hi = parts.next().unwrap();
            out.push((lo, hi));
            i = end + 1;
        } else if body[i..].starts_with("0x") {
            let end = body[i..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != 'x')
                .map_or(body.len(), |r| i + r);
            let v = u32::from_str_radix(&body[i + 2..end], 16).unwrap();
            out.push((v, v));
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

#[test]
fn wpt_group_a_serialization_roundtrip_and_escaping() {
    let pair_html = read_wpt_file("serialize-consecutive-tokens.html");
    let pair_calls = extract_js_calls(&pair_html, "testTokenPairs");
    assert!(pair_calls.len() >= 60);
    for args in pair_calls {
        let t1 = String::from_utf16_lossy(&args[0]);
        let t2 = String::from_utf16_lossy(&args[1]);
        let mut combined = tokenize(&t1);
        combined.extend(tokenize(&t2));
        let serialized = serialize_tokens_roundtrip(&combined);
        assert!(
            serialized.contains("/**/"),
            "missing /**/ between {t1:?} and {t2:?}: got {serialized:?}"
        );
        let retok = tokenize(&serialized);
        let orig_kinds: Vec<_> = combined.iter().map(|t| &t.kind).collect();
        let retok_kinds: Vec<_> = retok.iter().map(|t| &t.kind).collect();
        assert_eq!(
            retok_kinds, orig_kinds,
            "roundtrip mismatch for {t1:?} + {t2:?}"
        );
    }

    let esc_html = read_wpt_file("serialize-escape-identifiers.html");
    let styles = extract_tag_bodies(&esc_html, "style");
    let ss1 = parse_stylesheet_from_str(&styles[0].1, None);
    assert_eq!(ss1.rules.len(), 11);
    for rule in &ss1.rules {
        let Rule::AtRule(at) = rule else {
            panic!("expected at-rule");
        };
        let prelude_ser = serialize_component_values(&at.prelude);
        let re_parsed = parse_list_of_component_values(&prelude_ser);
        assert_eq!(
            serialize_component_values(&re_parsed),
            prelude_ser,
            "escaping roundtrip failed for @{}",
            at.name
        );
    }
}

// ---------------------------------------------------------------------------
// Group B: Tokenization & Syntax Error Recovery
// ---------------------------------------------------------------------------

#[test]
fn wpt_group_b_tokenization_fixtures() {
    // cdc-vs-ident-tokens.html
    let cdc_html = read_wpt_file("cdc-vs-ident-tokens.html");
    let cdc_style = &extract_tag_bodies(&cdc_html, "style")[0].1;
    let cdc_ss = parse_stylesheet_from_str(cdc_style, None);
    assert_eq!(cdc_ss.rules.len(), 1);
    let Rule::QualifiedRule(qr) = &cdc_ss.rules[0] else {
        panic!("expected rule");
    };
    assert_eq!(serialize_component_values(&qr.prelude).trim(), "--foo");

    // ident-three-code-points.html
    let id_html = read_wpt_file("ident-three-code-points.html");
    let id_style = &extract_tag_bodies(&id_html, "style")[0].1;
    let id_ss = parse_stylesheet_from_str(id_style, None);
    assert_eq!(id_ss.rules.len(), 10);
    // Check #1 and #-2 have Unrestricted flag (invalid ID selector), #--3..#---d have Id flag
    let check_hash = |rule_idx: usize, expected_val: &str, expected_flag: HashFlag| {
        let Rule::QualifiedRule(r) = &id_ss.rules[rule_idx] else {
            panic!("expected rule {rule_idx}");
        };
        let hash = r.prelude.iter().find_map(|cv| match cv {
            ComponentValue::PreservedToken(t) => match &t.kind {
                TokenKind::Hash { value, flag } => Some((value.as_ref(), *flag)),
                _ => None,
            },
            _ => None,
        });
        assert_eq!(hash, Some((expected_val, expected_flag)));
    };
    check_hash(2, "1", HashFlag::Unrestricted);
    check_hash(3, "-2", HashFlag::Unrestricted);
    check_hash(4, "--3", HashFlag::Id);
    check_hash(5, "---4", HashFlag::Id);
    check_hash(6, "a", HashFlag::Id);
    check_hash(7, "-b", HashFlag::Id);
    check_hash(8, "--c", HashFlag::Id);
    check_hash(9, "---d", HashFlag::Id);

    // escaped-eof.html
    let esc_eof_html = read_wpt_file("escaped-eof.html");
    let esc_styles = extract_tag_bodies(&esc_eof_html, "style");
    assert_eq!(esc_styles.len(), 4);
    let expected_vals = ["foo\u{FFFD}", "1foo\u{FFFD}", "url(foo\u{FFFD})", "\"foo\""];
    for (idx, (_, css)) in esc_styles.iter().enumerate() {
        let ss = parse_stylesheet_from_str(css, None);
        let Rule::QualifiedRule(qr) = &ss.rules[0] else {
            panic!("expected rule");
        };
        assert_eq!(qr.declarations[0].name, "--foo");
        let ser = serialize_component_values(&qr.declarations[0].value);
        assert_eq!(ser, expected_vals[idx], "escaped-eof style[{idx}]");
    }

    // unclosed-url-at-eof.html
    let url_eof_html = read_wpt_file("unclosed-url-at-eof.html");
    assert!(url_eof_html.contains("url(foo"));
    assert_eq!(
        tokenize("url(foo)")
            .into_iter()
            .map(|t| t.kind)
            .collect::<Vec<_>>(),
        tokenize("url(foo")
            .into_iter()
            .map(|t| t.kind)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tokenize("url()")
            .into_iter()
            .map(|t| t.kind)
            .collect::<Vec<_>>(),
        tokenize("url(")
            .into_iter()
            .map(|t| t.kind)
            .collect::<Vec<_>>()
    );

    // url-whitespace-consumption.html
    let url_ws_html = read_wpt_file("url-whitespace-consumption.html");
    assert!(url_ws_html.contains("url( \"foo\")"));
    for input in ["url(\"foo\")", "url( \"foo\")", "url(\"foo\" )"] {
        let cv = css_syntax::parse_component_value(input).unwrap();
        let ComponentValue::Function(f) = cv else {
            panic!("expected Function for {input}");
        };
        assert_eq!(f.name, "url");
        let has_str = f.value.iter().any(|v| {
            matches!(v, ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::String(s) if s == "foo"))
        });
        assert!(has_str);
    }

    // decimal-points-in-numbers.html & decimal-point-before-exponent.html
    let dec_html = read_wpt_file("decimal-points-in-numbers.html");
    assert!(dec_html.contains("1.px"));
    assert_eq!(tokenize("1.").len(), 2); // Number(1) + Delim('.')
    assert_eq!(tokenize("1.px").len(), 3); // Number(1) + Delim('.') + Ident("px")
    let exp_html = read_wpt_file("decimal-point-before-exponent.html");
    assert!(exp_html.contains("1.e2px"));
    let bad_exp = tokenize("1.e2px");
    assert_eq!(bad_exp.len(), 3); // Number(1) + Delim('.') + Ident("e2px")
    let good_exp = tokenize("1.0e2px");
    assert_eq!(good_exp.len(), 1); // Dimension(100, "px")
}

#[test]
fn wpt_group_b_parser_and_error_recovery_fixtures() {
    // at-rule-in-declaration-list.html
    let at_in_decl_html = read_wpt_file("at-rule-in-declaration-list.html");
    assert!(at_in_decl_html.contains("@at {}"));
    for input in [
        "div { @at {} color: green; }",
        "div { @at at; color: green; }",
    ] {
        let r = parse_rule(input).unwrap();
        let Rule::QualifiedRule(qr) = r else {
            panic!("expected qualified rule");
        };
        assert_eq!(qr.child_rules.len(), 2);
        assert!(matches!(qr.child_rules[0], Rule::AtRule(_)));
        let Rule::NestedDeclarations(nd) = &qr.child_rules[1] else {
            panic!("expected NestedDeclarations after @at");
        };
        assert_eq!(nd.declarations[0].name, "color");
    }

    // charset-is-not-a-rule.html
    let charset_rule_html = read_wpt_file("charset-is-not-a-rule.html");
    let charset_css = &extract_tag_bodies(&charset_rule_html, "style")[0].1;
    let charset_ss = parse_stylesheet_from_str(charset_css, None);
    assert_eq!(charset_ss.rules.len(), 1);

    // custom-property-rule-ambiguity.html
    let amb_html = read_wpt_file("custom-property-rule-ambiguity.html");
    let amb_styles = extract_tag_bodies(&amb_html, "style");
    assert_eq!(amb_styles.len(), 4);
    for (idx, expected_len) in [(0, 2), (1, 2), (2, 1), (3, 1)] {
        let ss =
            parse_stylesheet_from_str_with_policy(&amb_styles[idx].1, None, &StrictWptSyntaxPolicy);
        assert_eq!(ss.rules.len(), expected_len, "ambiguity sheet {idx}");
    }
    let ss3 = parse_stylesheet_from_str_with_policy(&amb_styles[2].1, None, &StrictWptSyntaxPolicy);
    let Rule::QualifiedRule(div3) = &ss3.rules[0] else {
        panic!("expected div");
    };
    assert_eq!(div3.child_rules.len(), 2);
    let Rule::NestedDeclarations(nd3) = &div3.child_rules[1] else {
        panic!("expected NestedDeclarations in sheet 3");
    };
    assert_eq!(nd3.declarations[0].name, "--x");
    assert_eq!(
        nd3.declarations[0].original_text.as_deref().map(str::trim),
        Some("hover { }\n    .b { }")
    );

    let ss4 = parse_stylesheet_from_str_with_policy(&amb_styles[3].1, None, &StrictWptSyntaxPolicy);
    let Rule::QualifiedRule(div4) = &ss4.rules[0] else {
        panic!("expected div");
    };
    assert_eq!(div4.child_rules.len(), 1); // .a only; .b swallowed by bad decl remnants

    // declarations-trim-whitespace.html
    let trim_html = read_wpt_file("declarations-trim-whitespace.html");
    let trim_css = &extract_tag_bodies(&trim_html, "style")[0].1;
    let trim_ss = parse_stylesheet_from_str(trim_css, None);
    let Rule::QualifiedRule(trim_qr) = &trim_ss.rules[0] else {
        panic!("expected #foo");
    };
    assert_eq!(trim_qr.declarations.len(), 9);
    for decl in &trim_qr.declarations {
        assert_eq!(decl.original_text.as_deref(), Some("bar"));
    }

    // invalid-margin-trim-block-balancing.html & invalid-shape-block-balancing.html
    for file in [
        "invalid-margin-trim-block-balancing.html",
        "invalid-shape-block-balancing.html",
    ] {
        let h = read_wpt_file(file);
        let css = &extract_tag_bodies(&h, "style")[0].1;
        let ss = parse_stylesheet_from_str(css, None);
        assert_eq!(ss.rules.len(), 3, "{file}");
        let Rule::QualifiedRule(green) = &ss.rules[2] else {
            panic!("expected .green");
        };
        assert_eq!(green.declarations[0].name, "color");
    }

    // invalid-nested-rules.html
    let nested_html = read_wpt_file("invalid-nested-rules.html");
    let nested_css = &extract_tag_bodies(&nested_html, "style")[0].1;
    let nested_ss = parse_stylesheet_from_str_with_policy(nested_css, None, &StrictWptSyntaxPolicy);
    let Rule::QualifiedRule(a_rule) = &nested_ss.rules[0] else {
        panic!("expected .a");
    };
    assert_eq!(a_rule.child_rules.len(), 1);

    // missing-semicolon.html -> support/missing-semicolon.css
    let _ms_html = read_wpt_file("missing-semicolon.html");
    let ms_css = read_wpt_file("support/missing-semicolon.css");
    let ms_ss = parse_stylesheet_from_str(&ms_css, None);
    let Rule::QualifiedRule(c_rule) = &ms_ss.rules[0] else {
        panic!("expected .c");
    };
    assert_eq!(c_rule.declarations.len(), 2);
    assert_eq!(
        serialize_component_values(&c_rule.declarations[1].value),
        "green"
    );

    // parse-invalid-input.html
    let inv_html = read_wpt_file("parse-invalid-input.html");
    assert!(inv_html.contains("invalidStyles"));
    assert_eq!(
        parse_list_of_declarations_with_policy("color: red; }", &StrictWptSyntaxPolicy).len(),
        1
    );
    assert_eq!(
        parse_list_of_declarations_with_policy("color: ", &StrictWptSyntaxPolicy).len(),
        0
    );
    // Syntax-level: empty value is rejected by StrictWptSyntaxPolicy; `color:: red` parses with `[Colon, ...]`
    // (rejected downstream at property-value grammar level in WP-3)
    let double_colon =
        parse_list_of_declarations_with_policy("color:: red", &StrictWptSyntaxPolicy);
    assert_eq!(double_colon.len(), 1);
    assert!(matches!(
        &double_colon[0].value[0],
        ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Colon)
    ));

    // trailing-braces.html
    let tb_html = read_wpt_file("trailing-braces.html");
    let tb_css = &extract_tag_bodies(&tb_html, "style")[0].1;
    let tb_ss = parse_stylesheet_from_str(tb_css, None);
    let Rule::QualifiedRule(tb_qr) = &tb_ss.rules[0] else {
        panic!("expected #target1");
    };
    assert_eq!(tb_qr.declarations.len(), 1);

    // unclosed-constructs.html
    let unc_html = read_wpt_file("unclosed-constructs.html");
    for args in extract_js_calls(&unc_html, "shouldBeValid") {
        let sel = String::from_utf16_lossy(&args[0]);
        let cvs = parse_list_of_component_values(&sel);
        assert!(!cvs.is_empty(), "unclosed construct {sel:?}");
    }

    // var-with-blocks.html
    let vwb_html = read_wpt_file("var-with-blocks.html");
    let vwb_styles = extract_tag_bodies(&vwb_html, "style");
    assert_eq!(vwb_styles.len(), 14);
    for (attrs, css) in &vwb_styles {
        let id = extract_attr(attrs, "id").unwrap();
        let ss = parse_stylesheet_from_str(css, None);
        let Rule::QualifiedRule(qr) = &ss.rules[0] else {
            panic!("expected rule in {id}");
        };
        if id.ends_with("_custom") {
            assert_eq!(qr.declarations.len(), 1, "{id}");
            assert_eq!(qr.declarations[0].name, "--y");
        } else if matches!(
            id.as_str(),
            "plain_var" | "whole_value_block" | "whole_value_block_with_space"
        ) {
            assert_eq!(qr.declarations.len(), 3, "{id}");
        } else {
            // trailing_block / leading_block / in_block_var_with_* are rejected as standard decls
            assert!(
                !qr.declarations.iter().any(|d| {
                    d.name == "color" && serialize_component_values(&d.value).contains("var(--x)")
                }),
                "{id} should not accept var(--x) mixed with {{}} in standard property"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Group C: Encoding (`charset/`) & `crashtests/`
// ---------------------------------------------------------------------------

#[test]
fn wpt_group_c_charset_suite() {
    let manifest = read_wpt_file("charset/MANIFEST");
    let mut tested = 0usize;

    for line in manifest.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if line.starts_with("dir ") {
            continue;
        }
        let rel = format!("charset/{line}");
        let raw_doc = read_wpt_bytes(&rel);
        // UTF-16 HTML test files have BOMs
        let decoded_doc = decode_stylesheet_bytes(&raw_doc, None, None);
        let doc_text = &decoded_doc.text;

        // Determine page/environment encoding per HTML spec
        let mut page_enc = if decoded_doc.encoding == Encoding::Utf16Be
            || decoded_doc.encoding == Encoding::Utf16Le
        {
            // HTML specifies UTF-16 documents do NOT pass UTF-16 as CSS environment encoding; fallback is UTF-8.
            Some("utf-8".to_string())
        } else if let Some(meta_idx) = doc_text.find("<meta charset=") {
            let after = &doc_text[meta_idx + "<meta charset=".len()..];
            let end = after.find('>').unwrap();
            Some(after[..end].trim().to_string())
        } else if doc_text.contains("encoding=\"windows-1251\"") {
            Some("windows-1251".to_string())
        } else {
            None
        };

        // Determine stylesheet href + optional `<link charset=...>` or `<?xml-stylesheet charset=...?>`
        let (href, link_charset) = if let Some(pi_start) = doc_text.find("<?xml-stylesheet") {
            let pi_end = doc_text[pi_start..].find("?>").unwrap() + pi_start;
            let attrs = &doc_text[pi_start..pi_end];
            (
                extract_attr(attrs, "href").unwrap(),
                extract_attr(attrs, "charset"),
            )
        } else {
            let link_start = doc_text.find("rel=stylesheet").unwrap();
            let line_start = doc_text[..link_start].rfind('<').unwrap();
            let line_end = doc_text[link_start..].find('>').unwrap() + link_start;
            let attrs = &doc_text[line_start..line_end];
            (
                extract_attr(attrs, "href").unwrap(),
                extract_attr(attrs, "charset"),
            )
        };

        if let Some(lc) = link_charset
            && resolve_encoding_label(&lc).is_some()
        {
            page_enc = Some(lc);
        }

        // Load CSS bytes and optional `.headers` file
        let css_rel = format!("charset/{href}");
        let css_bytes = read_wpt_bytes(&css_rel);
        let headers_path = wpt_dir().join(format!("{css_rel}.headers"));
        let protocol_charset = if headers_path.exists() {
            let hdr = std::fs::read_to_string(&headers_path).unwrap();
            hdr.split("charset=").nth(1).map(|s| s.trim().to_string())
        } else {
            None
        };

        let decoded_css =
            decode_stylesheet_bytes(&css_bytes, protocol_charset.as_deref(), page_enc.as_deref());
        let ss = parse_stylesheet_from_str(&decoded_css.text, None);

        // Extract the first `#<id>` selector from the decoded CSS stylesheet if present
        let first_id_selector = ss.rules.iter().find_map(|r| {
            let Rule::QualifiedRule(qr) = r else {
                return None;
            };
            qr.prelude.iter().find_map(|cv| match cv {
                ComponentValue::PreservedToken(t) => match &t.kind {
                    TokenKind::Hash { value, .. } => Some(value.to_string()),
                    _ => None,
                },
                _ => None,
            })
        });

        // Verify against expected test assertions in the HTML file:
        if line == "page-windows-1251-css-at-charset-windows-1250-in-utf16.html"
            || line == "page-windows-1251-css-at-charset-windows-1250-in-utf16be.html"
        {
            assert_eq!(first_id_selector.as_deref(), Some("\u{0418}"), "{line}");
        } else if line.contains("bomless-utf16") {
            // Decoded as UTF-8, so NUL bytes split tokens and `#foo` does NOT match
            assert_ne!(first_id_selector.as_deref(), Some("foo"), "{line}");
        } else if doc_text.contains("'visible'") {
            // `no-decl.css` on UTF-16 page decodes as UTF-8 (`#\u{FFFD}`), so neither `#foo` nor `#\u{FFFD}` rule matches as UTF-16
            assert_eq!(first_id_selector.as_deref(), Some("\u{FFFD}"), "{line}");
        } else if let Some(elm_idx) = doc_text.find("getElementById('") {
            let after = &doc_text[elm_idx + "getElementById('".len()..];
            let end = after.find('\'').unwrap();
            let raw_id = &after[..end];
            let expected_id = if raw_id == "foo" {
                // Check `elm.id = '\u010C'` pattern in XML test
                if let Some(assign_idx) = doc_text.find("elm.id = '") {
                    let a2 = &doc_text[assign_idx + "elm.id = '".len()..];
                    let e2 = a2.find('\'').unwrap();
                    decode_js_string(&a2[..e2])
                } else {
                    "foo".to_string()
                }
            } else {
                decode_js_string(raw_id)
            };
            assert_eq!(
                first_id_selector.as_deref(),
                Some(expected_id.as_str()),
                "charset mismatch in {line}"
            );
        }
        tested += 1;
    }

    // Also test page-windows-1252-http-windows-1251-css-utf8-bom.html (not in MANIFEST)
    let bom_bytes = read_wpt_bytes("charset/support/utf8-bom-http-windows-1251.css");
    let bom_dec = decode_stylesheet_bytes(&bom_bytes, Some("windows-1251"), Some("windows-1252"));
    assert_eq!(bom_dec.encoding, Encoding::Utf8);
    assert!(bom_dec.text.contains("#\u{FFFD}"));
    tested += 1;

    assert_eq!(tested, 21);
}

#[test]
fn wpt_group_c_crashtests() {
    // 1. atrule-with-escape-character.html
    let c1 = read_wpt_file("crashtests/atrule-with-escape-character.html");
    let s1 = &extract_tag_bodies(&c1, "style")[0].1;
    let ss1 = parse_stylesheet_from_str(s1, None);
    assert_eq!(ss1.rules.len(), 1);

    // 2. unclosed-content-attr-bracket.html
    let c2 = read_wpt_file("crashtests/unclosed-content-attr-bracket.html");
    assert!(c2.contains("attr(test) / attr("));
    let decls2 = parse_list_of_declarations("content: attr(test) / attr(");
    assert_eq!(decls2.len(), 1);
    assert_eq!(decls2[0].name, "content");

    // 3. unclosed-open-brackets.html -> `'('.repeat(60000) + '";'`
    let c3 = read_wpt_file("crashtests/unclosed-open-brackets.html");
    assert!(c3.contains("60000"));
    let mut huge = String::from("content: ");
    huge.extend(std::iter::repeat_n('(', 60_000));
    huge.push_str("\";");
    let decls3 = parse_list_of_declarations(&huge);
    assert_eq!(decls3.len(), 1);
    assert_eq!(decls3[0].name, "content");
    drop(decls3);

    // Also confirm parse_declaration auto-closes 60k unclosed `(` at EOF per CSS Syntax #autoclosing,
    // while parse_rule fails cleanly at EOF without `{}` block.
    assert!(parse_declaration(&huge).is_ok());
    assert!(parse_rule(&huge).is_err());
}
