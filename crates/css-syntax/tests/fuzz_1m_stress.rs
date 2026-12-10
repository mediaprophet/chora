#![forbid(unsafe_code)]
//! In-crate deterministic 1,000,000-input malformed CSS stress harness for Windows & CI.

use css_syntax::{
    TokenizeOptions, decode_stylesheet_bytes, parse_anb_str,
    parse_comma_separated_list_of_component_values, parse_component_value, parse_declaration,
    parse_list_of_component_values, parse_list_of_declarations, parse_rule,
    parse_style_block_contents, parse_stylesheet, parse_stylesheet_contents,
    parse_stylesheet_from_str, parse_unicode_range_value, parse_urange_str, preprocess_utf16_units,
    serialize_anb, serialize_component_values, serialize_tokens_roundtrip, tokenize,
    tokenize_with_options,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

const FRAGMENTS: &[&str] = &[
    "{",
    "}",
    "(",
    ")",
    "[",
    "]",
    "/*",
    "*/",
    "\"",
    "'",
    "\\",
    "url(",
    "@charset ",
    "@media ",
    "<!--",
    "-->",
    "--x:",
    "!important",
    "U+",
    "1e99999",
    "1.",
    "1.e+",
    "-0.0",
    "99999999999999999999n",
    "\0",
    "\r\n",
    "\x0c",
    "\u{FFFD}",
    "\u{000B}",
    ":",
    ";",
    ",",
    "+",
    "-",
    ".",
    "#",
    "@",
    "fn(",
    "2n+1",
    "odd",
    "u/**/+/**/a/**/?",
];

const CHARSETS: [Option<&str>; 6] = [
    None,
    Some("utf-8"),
    Some("windows-1250"),
    Some("windows-1251"),
    Some("windows-1252"),
    Some("utf-16le"),
];

fn generate_input(rng: &mut SplitMix64, idx: usize, str_buf: &mut String, byte_buf: &mut Vec<u8>) {
    str_buf.clear();
    byte_buf.clear();

    match idx % 5 {
        // 0: Raw arbitrary byte stream (0..=256 bytes)
        0 => {
            let len = rng.next_usize(257);
            for _ in 0..len {
                byte_buf.push(rng.next_u64() as u8);
            }
            let decoded = decode_stylesheet_bytes(
                byte_buf,
                CHARSETS[rng.next_usize(CHARSETS.len())],
                CHARSETS[rng.next_usize(CHARSETS.len())],
            );
            str_buf.push_str(&decoded.text);
        }
        // 1..=3: Structure-aware CSS fragment splice/mutation
        1..=3 => {
            let count = 1 + rng.next_usize(18);
            for _ in 0..count {
                let frag = FRAGMENTS[rng.next_usize(FRAGMENTS.len())];
                str_buf.push_str(frag);
                if rng.next_usize(4) == 0 {
                    str_buf.push(' ');
                }
            }
            byte_buf.extend_from_slice(str_buf.as_bytes());
        }
        // 4: Periodic deep-nesting burst (up to 65,000 unclosed openers on sparse intervals, or 256-1024 normally)
        _ => {
            let opener = match rng.next_usize(4) {
                0 => "(",
                1 => "[",
                2 => "{",
                _ => "fn(",
            };
            let depth = if idx.is_multiple_of(10_000) {
                10_000 + (idx % 55_001)
            } else {
                32 + rng.next_usize(256)
            };
            for _ in 0..depth {
                str_buf.push_str(opener);
            }
            str_buf.push_str("a: 1\";");
            byte_buf.extend_from_slice(str_buf.as_bytes());
        }
    }
}

fn exercise_all_entrypoints(bytes: &[u8], text: &str, selector_idx: usize) {
    let proto = CHARSETS[selector_idx % CHARSETS.len()];
    let env = CHARSETS[(selector_idx / 7) % CHARSETS.len()];

    let ss_bytes = parse_stylesheet(bytes, proto, env, None);
    drop(ss_bytes);

    let tokens = tokenize(text);
    let _ = serialize_tokens_roundtrip(&tokens);
    let _ = tokenize_with_options(
        text,
        TokenizeOptions {
            unicode_ranges_allowed: true,
        },
    );

    let _ = parse_stylesheet_from_str(text, None);
    let _ = parse_stylesheet_contents(text);
    let _ = parse_rule(text);
    let _ = parse_declaration(text);
    let _ = parse_style_block_contents(text);
    let _ = parse_list_of_declarations(text);
    let _ = parse_component_value(text);
    let cvs = parse_list_of_component_values(text);
    let _ = serialize_component_values(&cvs);
    let _ = parse_comma_separated_list_of_component_values(text);

    if let Some(anb) = parse_anb_str(text) {
        let _ = serialize_anb(anb);
    }
    let _ = parse_unicode_range_value(text);
    let _ = parse_urange_str(text);

    if bytes.len() >= 2 && selector_idx.is_multiple_of(8) {
        let units: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let prepped = preprocess_utf16_units(&units);
        let _ = tokenize(&prepped);
    }
}

fn run_stress(total_inputs: usize) {
    let start = Instant::now();
    let mut rng = SplitMix64(0x57A1_C553_0001_0001);
    let mut str_buf = String::with_capacity(1024);
    let mut byte_buf = Vec::with_capacity(1024);
    let mut panics = 0usize;

    for i in 0..total_inputs {
        generate_input(&mut rng, i, &mut str_buf, &mut byte_buf);
        let res = catch_unwind(AssertUnwindSafe(|| {
            exercise_all_entrypoints(&byte_buf, &str_buf, i);
        }));
        if res.is_err() {
            panics += 1;
        }
    }

    let elapsed = start.elapsed();
    eprintln!(
        "fuzz_1m_stress: completed total_inputs={total_inputs} panics={panics} elapsed={:.2?}",
        elapsed
    );
    assert_eq!(
        panics, 0,
        "detected {panics} panics in {total_inputs} inputs"
    );
}

#[test]
fn stress_10k_smoke() {
    run_stress(10_000);
}

#[test]
#[ignore = "1,000,000-input malformed stress gate (run with --release -- --ignored --nocapture)"]
fn stress_1m_malformed_inputs() {
    run_stress(1_000_000);
}
