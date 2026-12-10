//! W3C CSS Syntax Level 3 §6 & §9.1 The `An+B` microsyntax.

use crate::input::preprocess;
use crate::token::TokenKind;
use crate::token_stream::TokenStream;

/// Parsed `<a-n-plus-b>` expression representing `a * n + b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnPlusB {
    pub a: i32,
    pub b: i32,
}

impl AnPlusB {
    #[inline]
    pub const fn new(a: i32, b: i32) -> Self {
        Self { a, b }
    }
}

/// W3C §9.1 `serialize an <a-n-plus-b> value`.
pub fn serialize_anb(anb: AnPlusB) -> String {
    let AnPlusB { a, b } = anb;
    if a == 0 {
        return b.to_string();
    }
    let mut out = String::new();
    match a {
        1 => out.push('n'),
        -1 => out.push_str("-n"),
        n => {
            out.push_str(&n.to_string());
            out.push('n');
        }
    }
    if b > 0 {
        out.push('+');
        out.push_str(&b.to_string());
    } else if b < 0 {
        out.push_str(&b.to_string());
    }
    out
}

/// Parse `<a-n-plus-b>` from a string, requiring the entire input (aside from whitespace) to match.
pub fn parse_anb_str(input: &str) -> Option<AnPlusB> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    let res = parse_anb(&mut stream)?;
    stream.discard_whitespace();
    if stream.is_empty() { Some(res) } else { None }
}

/// W3C §6.2 `parse <a-n-plus-b>` from a `TokenStream`.
/// Leaves any unconsumed trailing tokens (e.g. `of <selector-list>`) in `stream`.
pub fn parse_anb(stream: &mut TokenStream<'_>) -> Option<AnPlusB> {
    stream.discard_whitespace();
    let tok = stream.consume_token();
    match tok.kind {
        TokenKind::Ident(s) => {
            if s.eq_ignore_ascii_case("odd") {
                Some(AnPlusB::new(2, 1))
            } else if s.eq_ignore_ascii_case("even") {
                Some(AnPlusB::new(2, 0))
            } else if s.eq_ignore_ascii_case("n") {
                parse_after_n(stream, 1)
            } else if s.eq_ignore_ascii_case("-n") {
                parse_after_n(stream, -1)
            } else if s.eq_ignore_ascii_case("n-") {
                parse_after_n_dash(stream, 1)
            } else if s.eq_ignore_ascii_case("-n-") {
                parse_after_n_dash(stream, -1)
            } else if let Some(neg_b) = parse_ndashdigit(&s) {
                Some(AnPlusB::new(1, neg_b))
            } else {
                parse_dashndashdigit(&s).map(|neg_b| AnPlusB::new(-1, neg_b))
            }
        }
        TokenKind::Number(num) => {
            if !num.is_integer {
                return None;
            }
            let b = i32::try_from(num.int_value?).ok()?;
            Some(AnPlusB::new(0, b))
        }
        TokenKind::Dimension { num, unit } => {
            if !num.is_integer {
                return None;
            }
            let a = i32::try_from(num.int_value?).ok()?;
            if unit.eq_ignore_ascii_case("n") {
                parse_after_n(stream, a)
            } else if unit.eq_ignore_ascii_case("n-") {
                parse_after_n_dash(stream, a)
            } else {
                parse_ndashdigit(&unit).map(|neg_b| AnPlusB::new(a, neg_b))
            }
        }
        TokenKind::Delim('+') => {
            // † No whitespace permitted between '+' and 'n*'
            let next = stream.consume_token();
            match next.kind {
                TokenKind::Ident(s) => {
                    if s.eq_ignore_ascii_case("n") {
                        parse_after_n(stream, 1)
                    } else if s.eq_ignore_ascii_case("n-") {
                        parse_after_n_dash(stream, 1)
                    } else {
                        parse_ndashdigit(&s).map(|neg_b| AnPlusB::new(1, neg_b))
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn parse_after_n(stream: &mut TokenStream<'_>, a: i32) -> Option<AnPlusB> {
    stream.mark();
    stream.discard_whitespace();
    match stream.next_kind() {
        TokenKind::Number(num) if num.is_signed_integer() => {
            let b = num.int_value.and_then(|v| i32::try_from(v).ok())?;
            stream.discard_token();
            stream.discard_mark();
            Some(AnPlusB::new(a, b))
        }
        TokenKind::Delim(op @ ('+' | '-')) => {
            let is_minus = *op == '-';
            stream.discard_token();
            stream.discard_whitespace();
            match stream.next_kind() {
                TokenKind::Number(num) if num.is_signless_integer() => {
                    let raw_b = num.int_value.and_then(|v| i32::try_from(v).ok())?;
                    let b = if is_minus {
                        raw_b.checked_neg()?
                    } else {
                        raw_b
                    };
                    stream.discard_token();
                    stream.discard_mark();
                    Some(AnPlusB::new(a, b))
                }
                _ => {
                    stream.restore_mark();
                    None
                }
            }
        }
        _ => {
            stream.restore_mark();
            Some(AnPlusB::new(a, 0))
        }
    }
}

fn parse_after_n_dash(stream: &mut TokenStream<'_>, a: i32) -> Option<AnPlusB> {
    stream.discard_whitespace();
    let tok = stream.consume_token();
    match tok.kind {
        TokenKind::Number(num) if num.is_signless_integer() => {
            let raw_b = num.int_value.and_then(|v| i32::try_from(v).ok())?;
            let b = raw_b.checked_neg()?;
            Some(AnPlusB::new(a, b))
        }
        _ => None,
    }
}

/// Match `n-<digits>` (case-insensitive `n`) and return `-digits`.
fn parse_ndashdigit(s: &str) -> Option<i32> {
    let bytes = s.as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    if !matches!(bytes[0], b'n' | b'N') || bytes[1] != b'-' {
        return None;
    }
    if !bytes[2..].iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val: i32 = s[2..].parse().ok()?;
    val.checked_neg()
}

/// Match `-n-<digits>` (case-insensitive `n`) and return `-digits`.
fn parse_dashndashdigit(s: &str) -> Option<i32> {
    let bytes = s.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    if bytes[0] != b'-' || !matches!(bytes[1], b'n' | b'N') || bytes[2] != b'-' {
        return None;
    }
    if !bytes[3..].iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val: i32 = s[3..].parse().ok()?;
    val.checked_neg()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anb_valid_and_invalid_clauses() {
        assert_eq!(
            parse_anb_str("odd").map(serialize_anb).as_deref(),
            Some("2n+1")
        );
        assert_eq!(
            parse_anb_str("even").map(serialize_anb).as_deref(),
            Some("2n")
        );
        assert_eq!(parse_anb_str("+n").map(serialize_anb).as_deref(), Some("n"));
        assert_eq!(parse_anb_str("+ n"), None);
        assert_eq!(parse_anb_str("+ n-5"), None);
        assert_eq!(parse_anb_str("+ n + 5"), None);
        assert_eq!(
            parse_anb_str("5n- 5").map(serialize_anb).as_deref(),
            Some("5n-5")
        );
        assert_eq!(parse_anb_str("5n- -5"), None);
        assert_eq!(
            parse_anb_str("-n- 5").map(serialize_anb).as_deref(),
            Some("-n-5")
        );
        assert_eq!(
            parse_anb_str("0n + 0").map(serialize_anb).as_deref(),
            Some("0")
        );
        assert_eq!(
            parse_anb_str("1n - 0").map(serialize_anb).as_deref(),
            Some("n")
        );
        assert_eq!(
            parse_anb_str("-1n + 1").map(serialize_anb).as_deref(),
            Some("-n+1")
        );
        assert_eq!(parse_anb_str("n 5"), None);
        assert_eq!(parse_anb_str("1 - n"), None);
    }

    #[test]
    fn anb_stream_leaves_of_selector() {
        let mut stream = TokenStream::from_preprocessed("2n+1 of .foo");
        let parsed = parse_anb(&mut stream);
        assert_eq!(parsed, Some(AnPlusB::new(2, 1)));
        stream.discard_whitespace();
        assert!(matches!(stream.next_kind(), TokenKind::Ident(s) if s == "of"));
    }
}
