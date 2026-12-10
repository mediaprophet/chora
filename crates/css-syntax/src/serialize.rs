//! W3C CSS Syntax Level 3 §9 Serialization & 11x12 consecutive-token comment matrix.

use crate::Span;
use crate::ast::ComponentValue;
use crate::token::{HashFlag, NumericValue, Sign, SpannedToken, TokenKind};
use crate::tokenizer::is_ident_code_point;
use std::fmt::Write;

/// Serialize a CSS identifier with CSSOM-conformant escaping.
pub fn serialize_ident(ident: &str, out: &mut String) {
    if ident == "-" {
        out.push_str("\\-");
        return;
    }
    let first_is_dash = ident.starts_with('-');
    for (idx, ch) in ident.char_indices() {
        match ch {
            '\0' => out.push('\u{FFFD}'),
            '\u{0001}'..='\u{001F}' | '\u{007F}' => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            '0'..='9' if idx == 0 || (idx == 1 && first_is_dash) => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            '-' | '_' | 'a'..='z' | 'A'..='Z' | '0'..='9' => out.push(ch),
            c if (c as u32) >= 0x80 => out.push(c),
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
}

/// Serialize a CSS string token (`"..."`) with CSSOM escaping.
pub fn serialize_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\0' => out.push('\u{FFFD}'),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0001}'..='\u{001F}' | '\u{007F}' => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

/// Serialize an unquoted `url(...)` token value with round-trip escaping.
pub fn serialize_url(url: &str, out: &mut String) {
    out.push_str("url(");
    for ch in url.chars() {
        match ch {
            '\0' => out.push('\u{FFFD}'),
            '"' | '\'' | '(' | ')' | '\\' | ' ' | '\t' | '\n' => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            '\u{0001}'..='\u{001F}' | '\u{007F}' => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            other => out.push(other),
        }
    }
    out.push(')');
}

fn serialize_hash(value: &str, flag: HashFlag, out: &mut String) {
    out.push('#');
    match flag {
        HashFlag::Id => serialize_ident(value, out),
        HashFlag::Unrestricted => {
            for ch in value.chars() {
                match ch {
                    '\0' => out.push('\u{FFFD}'),
                    '\u{0001}'..='\u{001F}' | '\u{007F}' => {
                        let _ = write!(out, "\\{:x} ", ch as u32);
                    }
                    c if is_ident_code_point(c) => out.push(c),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
        }
    }
}

fn serialize_number(num: NumericValue, out: &mut String) -> bool {
    let mut emitted_sign = false;
    if let Some(sign) = num.sign {
        emitted_sign = true;
        match sign {
            Sign::Plus => out.push('+'),
            Sign::Minus => {
                if num.value == 0.0 || num.value.is_sign_negative() {
                    // `to_string()` on negative non-zero already carries `-`, so handle -0.0 carefully
                }
            }
        }
    }
    if num.is_integer
        && let Some(iv) = num.int_value
    {
        if iv == 0 && matches!(num.sign, Some(Sign::Minus)) {
            out.push_str("-0");
        } else {
            let _ = write!(out, "{iv}");
        }
        return false;
    }
    let val = num.value;
    if val == 0.0 && val.is_sign_negative() {
        out.push_str("-0");
        return false;
    }
    if val.is_finite() {
        let s = val.to_string();
        if emitted_sign && matches!(num.sign, Some(Sign::Plus)) && s.starts_with('+') {
            out.push_str(&s[1..]);
        } else {
            out.push_str(&s);
        }
        s.contains(['e', 'E'])
    } else {
        // Overflowed finite f64 during tokenization -> huge literal
        if val.is_sign_negative() {
            out.push_str("-1e500");
        } else {
            out.push_str("1e500");
        }
        true
    }
}

fn serialize_dimension(num: NumericValue, unit: &str, out: &mut String) {
    let has_exp = serialize_number(num, out);
    // Disambiguate scientific notation: e.g. `1` + `e2` or `1` + `e-2`
    let needs_sci_escape = !has_exp && starts_with_exponent_like(unit);
    if needs_sci_escape {
        let mut chars = unit.chars();
        if let Some(first) = chars.next() {
            let _ = write!(out, "\\{:x} ", first as u32);
            serialize_ident_rest(chars.as_str(), unit.starts_with('-'), out);
            return;
        }
    }
    serialize_ident(unit, out);
}

fn serialize_ident_rest(rest: &str, _first_was_dash: bool, out: &mut String) {
    for ch in rest.chars() {
        match ch {
            '\0' => out.push('\u{FFFD}'),
            '\u{0001}'..='\u{001F}' | '\u{007F}' => {
                let _ = write!(out, "\\{:x} ", ch as u32);
            }
            '-' | '_' | 'a'..='z' | 'A'..='Z' | '0'..='9' => out.push(ch),
            c if (c as u32) >= 0x80 => out.push(c),
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
}

fn starts_with_exponent_like(unit: &str) -> bool {
    let bytes = unit.as_bytes();
    if bytes.is_empty() || !matches!(bytes[0], b'e' | b'E') {
        return false;
    }
    if bytes.len() >= 2 && bytes[1].is_ascii_digit() {
        return true;
    }
    bytes.len() >= 3 && bytes[1] == b'-' && bytes[2].is_ascii_digit()
}

/// Serialize a single `TokenKind` per W3C §9.
pub fn serialize_token(kind: &TokenKind<'_>, out: &mut String) {
    match kind {
        TokenKind::Ident(s) => serialize_ident(s, out),
        TokenKind::Function(s) => {
            serialize_ident(s, out);
            out.push('(');
        }
        TokenKind::AtKeyword(s) => {
            out.push('@');
            serialize_ident(s, out);
        }
        TokenKind::Hash { value, flag } => serialize_hash(value, *flag, out),
        TokenKind::String(s) => serialize_string(s, out),
        TokenKind::BadString => out.push_str("\"\n"),
        TokenKind::Url(u) => serialize_url(u, out),
        TokenKind::BadUrl => out.push_str("url(bad )"),
        TokenKind::Delim('\\') => out.push_str("\\\n"),
        TokenKind::Delim(c) => out.push(*c),
        TokenKind::Number(n) => {
            let _ = serialize_number(*n, out);
        }
        TokenKind::Percentage(n) => {
            let _ = serialize_number(*n, out);
            out.push('%');
        }
        TokenKind::Dimension { num, unit } => serialize_dimension(*num, unit, out),
        TokenKind::UnicodeRange { start, end } => {
            if start == end {
                let _ = write!(out, "U+{start:X}");
            } else {
                let _ = write!(out, "U+{start:X}-{end:X}");
            }
        }
        TokenKind::Whitespace => out.push(' '),
        TokenKind::Cdo => out.push_str("<!--"),
        TokenKind::Cdc => out.push_str("-->"),
        TokenKind::Colon => out.push(':'),
        TokenKind::Semicolon => out.push(';'),
        TokenKind::Comma => out.push(','),
        TokenKind::OpenSquare => out.push('['),
        TokenKind::CloseSquare => out.push(']'),
        TokenKind::OpenParen => out.push('('),
        TokenKind::CloseParen => out.push(')'),
        TokenKind::OpenCurly => out.push('{'),
        TokenKind::CloseCurly => out.push('}'),
        TokenKind::Eof => {}
    }
}

// ---------------------------------------------------------------------------
// W3C §9 Exact 11x12 Consecutive-Token Comment Insertion Matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowClass {
    Ident = 0,
    AtKeyword = 1,
    Hash = 2,
    Dimension = 3,
    DelimHash = 4,
    DelimDash = 5,
    Number = 6,
    DelimAt = 7,
    DelimDot = 8,
    DelimPlus = 9,
    DelimSlash = 10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColClass {
    Ident = 0,
    Function = 1,
    Url = 2,
    BadUrl = 3,
    DelimDash = 4,
    Number = 5,
    Percentage = 6,
    Dimension = 7,
    Cdc = 8,
    OpenParen = 9,
    DelimStar = 10,
    DelimPercent = 11,
}

#[rustfmt::skip]
const COMMENT_MATRIX: [[bool; 12]; 11] = [
    //                ident  func   url   badurl   -     num    pct    dim    CDC    (      *      %
    /* ident */      [true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false],
    /* at-keyword */ [true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false],
    /* hash */       [true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false],
    /* dimension */  [true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false],
    /* # */          [true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false],
    /* - */          [true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false],
    /* number */     [true,  true,  true,  true,  false, true,  true,  true,  true,  false, false, true ],
    /* @ */          [true,  true,  true,  true,  true,  false, false, false, true,  false, false, false],
    /* . */          [false, false, false, false, false, true,  true,  true,  false, false, false, false],
    /* + */          [false, false, false, false, false, true,  true,  true,  false, false, false, false],
    /* / */          [false, false, false, false, false, false, false, false, false, false, true,  false],
];

fn row_class(kind: &TokenKind<'_>) -> Option<RowClass> {
    match kind {
        TokenKind::Ident(_) => Some(RowClass::Ident),
        TokenKind::AtKeyword(_) => Some(RowClass::AtKeyword),
        TokenKind::Hash { .. } => Some(RowClass::Hash),
        TokenKind::Dimension { .. } => Some(RowClass::Dimension),
        TokenKind::Delim('#') => Some(RowClass::DelimHash),
        TokenKind::Delim('-') => Some(RowClass::DelimDash),
        TokenKind::Number(_) => Some(RowClass::Number),
        TokenKind::Delim('@') => Some(RowClass::DelimAt),
        TokenKind::Delim('.') => Some(RowClass::DelimDot),
        TokenKind::Delim('+') => Some(RowClass::DelimPlus),
        TokenKind::Delim('/') => Some(RowClass::DelimSlash),
        _ => None,
    }
}

fn col_class(kind: &TokenKind<'_>) -> Option<ColClass> {
    match kind {
        TokenKind::Ident(_) => Some(ColClass::Ident),
        TokenKind::Function(_) => Some(ColClass::Function),
        TokenKind::Url(_) => Some(ColClass::Url),
        TokenKind::BadUrl => Some(ColClass::BadUrl),
        TokenKind::Delim('-') => Some(ColClass::DelimDash),
        TokenKind::Number(_) => Some(ColClass::Number),
        TokenKind::Percentage(_) => Some(ColClass::Percentage),
        TokenKind::Dimension { .. } => Some(ColClass::Dimension),
        TokenKind::Cdc => Some(ColClass::Cdc),
        TokenKind::OpenParen => Some(ColClass::OpenParen),
        TokenKind::Delim('*') => Some(ColClass::DelimStar),
        TokenKind::Delim('%') => Some(ColClass::DelimPercent),
        _ => None,
    }
}

/// Returns `true` if W3C §9 requires inserting `/**/` between `prev` and `next`.
#[inline]
pub fn needs_comment_between(prev: &TokenKind<'_>, next: &TokenKind<'_>) -> bool {
    if let (Some(r), Some(c)) = (row_class(prev), col_class(next)) {
        return COMMENT_MATRIX[r as usize][c as usize];
    }
    // Also handle `Number` with trailing `+`/`-`? Covered by table; handle `BadString` already emitting `\n`.
    // Handle `UnicodeRange`: `U+...` starts with ident `U` if serialized consecutively.
    false
}

/// Serialize a flat token stream for exact round-trip re-tokenization (collapsing
/// consecutive whitespace tokens into a single space).
pub fn serialize_tokens_roundtrip(tokens: &[SpannedToken<'_>]) -> String {
    let mut out = String::new();
    let mut prev_emitted: Option<&TokenKind<'_>> = None;

    for tok in tokens {
        if tok.kind.is_eof() {
            continue;
        }
        if tok.kind.is_whitespace() && matches!(prev_emitted, Some(k) if k.is_whitespace()) {
            continue;
        }
        if let Some(prev) = prev_emitted {
            if matches!(prev, TokenKind::Delim('\\')) {
                // `Delim('\\')` serializes as `"\\\n"` which already emits a newline whitespace!
                if tok.kind.is_whitespace() {
                    prev_emitted = Some(&tok.kind);
                    continue;
                }
            } else if needs_comment_between(prev, &tok.kind) {
                out.push_str("/**/");
            }
        }
        serialize_token(&tok.kind, &mut out);
        prev_emitted = Some(&tok.kind);
    }

    out
}

/// Serialize a single `ComponentValue` iteratively (safe on 60K+ depth).
pub fn serialize_component_value(cv: &ComponentValue<'_>) -> String {
    serialize_component_values(std::slice::from_ref(cv))
}

/// Serialize a slice of `ComponentValue`s iteratively with §9 `/**/` insertion.
pub fn serialize_component_values(values: &[ComponentValue<'_>]) -> String {
    enum Step<'a> {
        Visit(&'a [ComponentValue<'a>]),
        Close(TokenKind<'static>),
    }

    let mut out = String::new();
    let mut prev_tok: Option<TokenKind<'static>> = None;
    let mut stack = vec![Step::Visit(values)];

    while let Some(step) = stack.pop() {
        match step {
            Step::Close(close_tok) => {
                if let Some(ref prev) = prev_tok
                    && needs_comment_between(prev, &close_tok)
                {
                    out.push_str("/**/");
                }
                serialize_token(&close_tok, &mut out);
                prev_tok = Some(close_tok);
            }
            Step::Visit(slice) => {
                if slice.is_empty() {
                    continue;
                }
                let head = &slice[0];
                let tail = &slice[1..];
                if !tail.is_empty() {
                    stack.push(Step::Visit(tail));
                }
                match head {
                    ComponentValue::PreservedToken(tok) => {
                        if tok.kind.is_eof() {
                            continue;
                        }
                        if tok.kind.is_whitespace()
                            && matches!(prev_tok, Some(ref k) if k.is_whitespace())
                        {
                            continue;
                        }
                        if let Some(ref prev) = prev_tok {
                            if matches!(prev, TokenKind::Delim('\\')) {
                                if tok.kind.is_whitespace() {
                                    prev_tok = Some(TokenKind::Whitespace);
                                    continue;
                                }
                            } else if needs_comment_between(prev, &tok.kind) {
                                out.push_str("/**/");
                            }
                        }
                        serialize_token(&tok.kind, &mut out);
                        prev_tok = Some(tok.kind.clone().into_owned());
                    }
                    ComponentValue::SimpleBlock(block) => {
                        let open_tok = block.kind.opening_token();
                        let close_tok = block.kind.closing_token();
                        if let Some(ref prev) = prev_tok
                            && needs_comment_between(prev, &open_tok)
                        {
                            out.push_str("/**/");
                        }
                        serialize_token(&open_tok, &mut out);
                        prev_tok = Some(open_tok);
                        stack.push(Step::Close(close_tok));
                        if !block.value.is_empty() {
                            stack.push(Step::Visit(&block.value));
                        }
                    }
                    ComponentValue::Function(func) => {
                        let fn_tok = TokenKind::Function(func.name.clone());
                        if let Some(ref prev) = prev_tok
                            && needs_comment_between(prev, &fn_tok)
                        {
                            out.push_str("/**/");
                        }
                        serialize_token(&fn_tok, &mut out);
                        prev_tok = Some(fn_tok.into_owned());
                        stack.push(Step::Close(TokenKind::CloseParen));
                        if !func.value.is_empty() {
                            stack.push(Step::Visit(&func.value));
                        }
                    }
                }
            }
        }
    }

    let _ = Span::default();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_list_of_component_values;
    use crate::tokenizer::tokenize;

    #[test]
    fn consecutive_token_matrix_roundtrip() {
        let pairs = [
            ("foo", "bar"),
            ("foo", "bar()"),
            ("foo", "url(bar)"),
            ("foo", "-"),
            ("foo", "123"),
            ("foo", "123%"),
            ("foo", "123em"),
            ("foo", "-->"),
            ("foo", "()"),
            ("@foo", "bar"),
            ("#foo", "123"),
            ("123foo", "bar"),
            ("#", "bar"),
            ("-", "123"),
            ("123", "%"),
            ("@", "-"),
            (".", "123"),
            ("+", "123"),
            ("/", "*"),
        ];
        for (a, b) in pairs {
            let mut combined = tokenize(a);
            combined.extend(tokenize(b));
            let s = serialize_tokens_roundtrip(&combined);
            assert!(
                s.contains("/**/"),
                "expected /**/ between {a:?} and {b:?}, got {s:?}"
            );
            let retok = tokenize(&s);
            assert_eq!(
                retok.iter().map(|t| &t.kind).collect::<Vec<_>>(),
                combined.iter().map(|t| &t.kind).collect::<Vec<_>>(),
                "roundtrip failed for {a:?} + {b:?} -> {s:?}"
            );
        }
    }

    #[test]
    fn ident_escaping_and_dimension_scientific_disambiguation() {
        let mut out = String::new();
        serialize_ident("abc{}oops", &mut out);
        assert_eq!(out, "abc\\{\\}oops");

        out.clear();
        serialize_ident("-1abc", &mut out);
        assert_eq!(out, "-\\31 abc");

        let dim_toks = tokenize("1\\65 2");
        let ser = serialize_tokens_roundtrip(&dim_toks);
        assert_eq!(tokenize(&ser).len(), 1);
        assert!(matches!(
            tokenize(&ser)[0].kind,
            TokenKind::Dimension { .. }
        ));
    }

    #[test]
    fn deep_component_values_serialize_without_stack_overflow() {
        let s: String = std::iter::repeat_n('(', 60_000).collect();
        let cvs = parse_list_of_component_values(&s);
        let serialized = serialize_component_values(&cvs);
        assert_eq!(serialized.len(), 120_000);
    }
}
