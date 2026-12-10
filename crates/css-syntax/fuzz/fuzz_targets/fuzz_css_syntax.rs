#![no_main]
#![forbid(unsafe_code)]

use css_syntax::{
    TokenizeOptions, decode_stylesheet_bytes, parse_anb_str,
    parse_comma_separated_list_of_component_values, parse_component_value, parse_declaration,
    parse_list_of_component_values, parse_list_of_declarations, parse_rule,
    parse_style_block_contents, parse_stylesheet, parse_stylesheet_contents,
    parse_stylesheet_from_str, parse_unicode_range_value, parse_urange_str, preprocess_utf16_units,
    serialize_anb, serialize_component_values, serialize_tokens_roundtrip, tokenize,
    tokenize_with_options,
};
use libfuzzer_sys::fuzz_target;

const CHARSETS: [Option<&str>; 6] = [
    None,
    Some("utf-8"),
    Some("windows-1250"),
    Some("windows-1251"),
    Some("windows-1252"),
    Some("utf-16le"),
];

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let proto = CHARSETS[(data[0] as usize) % CHARSETS.len()];
    let env = CHARSETS[((data[0] >> 3) as usize) % CHARSETS.len()];
    let payload = &data[1..];

    let decoded = decode_stylesheet_bytes(payload, proto, env);
    let ss = parse_stylesheet(payload, proto, env, None);
    drop(ss);

    let s = &decoded.text;
    let tokens = tokenize(s);
    let _ = serialize_tokens_roundtrip(&tokens);
    let _ = tokenize_with_options(
        s,
        TokenizeOptions {
            unicode_ranges_allowed: true,
        },
    );

    let _ = parse_stylesheet_from_str(s, None);
    let _ = parse_stylesheet_contents(s);
    let _ = parse_rule(s);
    let _ = parse_declaration(s);
    let _ = parse_style_block_contents(s);
    let _ = parse_list_of_declarations(s);
    let _ = parse_component_value(s);
    let cvs = parse_list_of_component_values(s);
    let _ = serialize_component_values(&cvs);
    let _ = parse_comma_separated_list_of_component_values(s);

    if let Some(anb) = parse_anb_str(s) {
        let _ = serialize_anb(anb);
    }
    let _ = parse_unicode_range_value(s);
    let _ = parse_urange_str(s);

    if payload.len() >= 2 {
        let units: Vec<u16> = payload
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let prepped = preprocess_utf16_units(&units);
        let _ = tokenize(&prepped);
    }
});
