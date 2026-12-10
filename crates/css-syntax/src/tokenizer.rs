//! W3C CSS Syntax Level 3 §4.2–§4.3 Tokenizer & Codepoint Predicates.

use crate::Span;
use crate::input::{InputCursor, preprocess};
use crate::token::{HashFlag, NumericValue, Sign, SpannedToken, TokenKind};
use std::borrow::Cow;

// ---------------------------------------------------------------------------
// §4.2 Code point classification predicates
// ---------------------------------------------------------------------------

/// W3C §4.2 `digit`: U+0030..=U+0039.
#[inline]
pub const fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

/// W3C §4.2 `hex digit`: 0-9, A-F, a-f.
#[inline]
pub const fn is_hex_digit(c: char) -> bool {
    c.is_ascii_hexdigit()
}

/// W3C §4.2 `uppercase letter`: U+0041..=U+005A.
#[inline]
pub const fn is_uppercase_letter(c: char) -> bool {
    c.is_ascii_uppercase()
}

/// W3C §4.2 `lowercase letter`: U+0061..=U+007A.
#[inline]
pub const fn is_lowercase_letter(c: char) -> bool {
    c.is_ascii_lowercase()
}

/// W3C §4.2 `letter`: uppercase or lowercase ASCII letter.
#[inline]
pub const fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// W3C §4.2 `non-ASCII ident code point`: exact 15 inclusive ranges from Overview.bs.
#[inline]
pub const fn is_non_ascii_ident_code_point(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x00B7
            | 0x00C0..=0x00D6
            | 0x00D8..=0x00F6
            | 0x00F8..=0x037D
            | 0x037F..=0x1FFF
            | 0x200C..=0x200D
            | 0x203F..=0x2040
            | 0x2070..=0x218F
            | 0x2C00..=0x2FEF
            | 0x3001..=0xD7FF
            | 0xF900..=0xFDCF
            | 0xFDF0..=0xFFFD
            | 0x10000..=0x10FFFF
    )
}

/// W3C §4.2 `ident-start code point`: letter, non-ASCII ident code point, or `_`.
#[inline]
pub const fn is_ident_start(c: char) -> bool {
    is_letter(c) || is_non_ascii_ident_code_point(c) || c == '_'
}

/// W3C §4.2 `ident code point`: ident-start code point, digit, or `-`.
#[inline]
pub const fn is_ident_code_point(c: char) -> bool {
    is_ident_start(c) || is_digit(c) || c == '-'
}

/// W3C §4.2 `non-printable code point`:
/// U+0000..=U+0008 | U+000B | U+000E..=U+001F | U+007F.
#[inline]
pub const fn is_non_printable(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x0000..=0x0008 | 0x000B | 0x000E..=0x001F | 0x007F)
}

/// W3C §4.2 `newline`: U+000A (after §3.3 preprocessing).
#[inline]
pub const fn is_newline(c: char) -> bool {
    c == '\n'
}

/// W3C §4.2 `whitespace`: U+000A (`\n`), U+0009 (`\t`), or U+0020 (` `).
/// Note: U+000B vertical tab is NOT whitespace.
#[inline]
pub const fn is_whitespace(c: char) -> bool {
    matches!(c, '\n' | '\t' | ' ')
}

// ---------------------------------------------------------------------------
// §4.3.8–§4.3.11 Two- and three-codepoint lookahead predicates
// ---------------------------------------------------------------------------

/// W3C §4.3.8: Check if two code points are a valid escape.
#[inline]
pub const fn two_code_points_are_valid_escape(first: Option<char>, second: Option<char>) -> bool {
    matches!(first, Some('\\')) && !matches!(second, Some('\n'))
}

/// W3C §4.3.9: Check if three code points would start an ident sequence.
#[inline]
pub const fn three_code_points_would_start_ident_sequence(
    c1: Option<char>,
    c2: Option<char>,
    c3: Option<char>,
) -> bool {
    match c1 {
        Some('-') => {
            matches!(c2, Some(ch) if is_ident_start(ch) || ch == '-')
                || two_code_points_are_valid_escape(c2, c3)
        }
        Some(ch) if is_ident_start(ch) => true,
        Some('\\') => two_code_points_are_valid_escape(c1, c2),
        _ => false,
    }
}

/// W3C §4.3.10: Check if three code points would start a number.
#[inline]
pub const fn three_code_points_would_start_number(
    c1: Option<char>,
    c2: Option<char>,
    c3: Option<char>,
) -> bool {
    match c1 {
        Some('+' | '-') => match c2 {
            Some(d) if is_digit(d) => true,
            Some('.') => matches!(c3, Some(d) if is_digit(d)),
            _ => false,
        },
        Some('.') => matches!(c2, Some(d) if is_digit(d)),
        Some(d) if is_digit(d) => true,
        _ => false,
    }
}

/// W3C §4.3.11: Check if three code points would start a unicode-range.
#[inline]
pub const fn three_code_points_would_start_unicode_range(
    c1: Option<char>,
    c2: Option<char>,
    c3: Option<char>,
) -> bool {
    matches!(c1, Some('U' | 'u'))
        && matches!(c2, Some('+'))
        && matches!(c3, Some('?') | Some(_) if matches!(c3, Some(ch) if ch == '?' || is_hex_digit(ch)))
}

// ---------------------------------------------------------------------------
// Options & Tokenizer
// ---------------------------------------------------------------------------

/// Options controlling tokenization behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenizeOptions {
    /// Only `true` when reparsing `@font-face`'s `unicode-range` descriptor value (§5.4.11).
    pub unicode_ranges_allowed: bool,
}

/// Tokenize a CSS string (applying §3.3 preprocessing first) into a `Vec<SpannedToken>`.
/// Does not include a trailing `Eof` token.
pub fn tokenize(input: &str) -> Vec<SpannedToken<'static>> {
    tokenize_with_options(input, TokenizeOptions::default())
}

/// Tokenize a CSS string with explicit options (e.g. `unicode_ranges_allowed = true`).
pub fn tokenize_with_options(input: &str, options: TokenizeOptions) -> Vec<SpannedToken<'static>> {
    let preprocessed = preprocess(input);
    let mut tokenizer = Tokenizer::new(preprocessed.as_ref());
    let mut tokens = Vec::new();
    loop {
        let tok = tokenizer.consume_token(options.unicode_ranges_allowed);
        if tok.kind.is_eof() {
            break;
        }
        tokens.push(tok.into_owned());
    }
    tokens
}

/// Tokenize an already-preprocessed `&str` preserving zero-copy borrows where possible.
pub fn tokenize_preprocessed<'a>(
    preprocessed: &'a str,
    options: TokenizeOptions,
) -> Vec<SpannedToken<'a>> {
    let mut tokenizer = Tokenizer::new(preprocessed);
    let mut tokens = Vec::new();
    loop {
        let tok = tokenizer.consume_token(options.unicode_ranges_allowed);
        if tok.kind.is_eof() {
            break;
        }
        tokens.push(tok);
    }
    tokens
}

/// Streaming W3C CSS Syntax Level 3 §4.3 tokenizer over preprocessed UTF-8 input.
#[derive(Clone, Debug)]
pub struct Tokenizer<'a> {
    cursor: InputCursor<'a>,
    pub parse_error_count: usize,
}

impl<'a> Tokenizer<'a> {
    #[inline]
    pub fn new(preprocessed_src: &'a str) -> Self {
        Self {
            cursor: InputCursor::new(preprocessed_src),
            parse_error_count: 0,
        }
    }

    #[inline]
    pub fn source(&self) -> &'a str {
        self.cursor.source()
    }

    #[inline]
    pub fn byte_pos(&self) -> usize {
        self.cursor.byte_pos()
    }

    #[inline]
    fn record_error(&mut self) {
        self.parse_error_count = self.parse_error_count.saturating_add(1);
    }

    #[inline]
    fn span_from(&self, start: usize) -> Span {
        let end = self.cursor.byte_pos();
        Span::new(
            u32::try_from(start).unwrap_or(u32::MAX),
            u32::try_from(end).unwrap_or(u32::MAX),
        )
    }

    #[inline]
    fn starts_with_valid_escape(&self) -> bool {
        two_code_points_are_valid_escape(self.cursor.current(), self.cursor.peek(0))
    }

    #[inline]
    fn next_two_are_valid_escape(&self) -> bool {
        two_code_points_are_valid_escape(self.cursor.peek(0), self.cursor.peek(1))
    }

    #[inline]
    fn would_start_ident_sequence(&self) -> bool {
        three_code_points_would_start_ident_sequence(
            self.cursor.current(),
            self.cursor.peek(0),
            self.cursor.peek(1),
        )
    }

    #[inline]
    fn next_three_would_start_ident_sequence(&self) -> bool {
        three_code_points_would_start_ident_sequence(
            self.cursor.peek(0),
            self.cursor.peek(1),
            self.cursor.peek(2),
        )
    }

    #[inline]
    fn starts_with_number(&self) -> bool {
        three_code_points_would_start_number(
            self.cursor.current(),
            self.cursor.peek(0),
            self.cursor.peek(1),
        )
    }

    #[inline]
    fn would_start_unicode_range(&self) -> bool {
        three_code_points_would_start_unicode_range(
            self.cursor.current(),
            self.cursor.peek(0),
            self.cursor.peek(1),
        )
    }

    /// W3C §4.3.2 `consume comments`.
    pub fn consume_comments(&mut self) {
        while self.cursor.peek(0) == Some('/') && self.cursor.peek(1) == Some('*') {
            self.cursor.next_char(); // '/'
            self.cursor.next_char(); // '*'
            let mut closed = false;
            while let Some(c) = self.cursor.next_char() {
                if c == '*' && self.cursor.peek(0) == Some('/') {
                    self.cursor.next_char();
                    closed = true;
                    break;
                }
            }
            if !closed {
                self.record_error();
                break;
            }
        }
    }

    /// W3C §4.3.1 `consume a token`.
    pub fn consume_token(&mut self, unicode_ranges_allowed: bool) -> SpannedToken<'a> {
        self.consume_comments();
        let start = self.cursor.byte_pos();
        let Some(c) = self.cursor.next_char() else {
            return SpannedToken::new(TokenKind::Eof, self.span_from(start));
        };

        if is_whitespace(c) {
            while matches!(self.cursor.peek(0), Some(w) if is_whitespace(w)) {
                self.cursor.next_char();
            }
            return SpannedToken::new(TokenKind::Whitespace, self.span_from(start));
        }

        match c {
            '"' => self.consume_string_token('"', start),
            '#' => {
                let next_is_ident =
                    matches!(self.cursor.peek(0), Some(n) if is_ident_code_point(n));
                if next_is_ident || self.next_two_are_valid_escape() {
                    let flag = if self.next_three_would_start_ident_sequence() {
                        HashFlag::Id
                    } else {
                        HashFlag::Unrestricted
                    };
                    let value = self.consume_ident_sequence();
                    SpannedToken::new(TokenKind::Hash { value, flag }, self.span_from(start))
                } else {
                    SpannedToken::new(TokenKind::Delim('#'), self.span_from(start))
                }
            }
            '\'' => self.consume_string_token('\'', start),
            '(' => SpannedToken::new(TokenKind::OpenParen, self.span_from(start)),
            ')' => SpannedToken::new(TokenKind::CloseParen, self.span_from(start)),
            '+' => {
                if self.starts_with_number() {
                    self.cursor.reconsume();
                    self.consume_numeric_token(start)
                } else {
                    SpannedToken::new(TokenKind::Delim('+'), self.span_from(start))
                }
            }
            ',' => SpannedToken::new(TokenKind::Comma, self.span_from(start)),
            '-' => {
                if self.starts_with_number() {
                    self.cursor.reconsume();
                    self.consume_numeric_token(start)
                } else if self.cursor.peek(0) == Some('-') && self.cursor.peek(1) == Some('>') {
                    self.cursor.next_char();
                    self.cursor.next_char();
                    SpannedToken::new(TokenKind::Cdc, self.span_from(start))
                } else if self.would_start_ident_sequence() {
                    self.cursor.reconsume();
                    self.consume_ident_like_token(start)
                } else {
                    SpannedToken::new(TokenKind::Delim('-'), self.span_from(start))
                }
            }
            '.' => {
                if self.starts_with_number() {
                    self.cursor.reconsume();
                    self.consume_numeric_token(start)
                } else {
                    SpannedToken::new(TokenKind::Delim('.'), self.span_from(start))
                }
            }
            ':' => SpannedToken::new(TokenKind::Colon, self.span_from(start)),
            ';' => SpannedToken::new(TokenKind::Semicolon, self.span_from(start)),
            '<' => {
                if self.cursor.peek(0) == Some('!')
                    && self.cursor.peek(1) == Some('-')
                    && self.cursor.peek(2) == Some('-')
                {
                    self.cursor.next_char();
                    self.cursor.next_char();
                    self.cursor.next_char();
                    SpannedToken::new(TokenKind::Cdo, self.span_from(start))
                } else {
                    SpannedToken::new(TokenKind::Delim('<'), self.span_from(start))
                }
            }
            '@' => {
                if self.next_three_would_start_ident_sequence() {
                    let name = self.consume_ident_sequence();
                    SpannedToken::new(TokenKind::AtKeyword(name), self.span_from(start))
                } else {
                    SpannedToken::new(TokenKind::Delim('@'), self.span_from(start))
                }
            }
            '[' => SpannedToken::new(TokenKind::OpenSquare, self.span_from(start)),
            '\\' => {
                if self.starts_with_valid_escape() {
                    self.cursor.reconsume();
                    self.consume_ident_like_token(start)
                } else {
                    self.record_error();
                    SpannedToken::new(TokenKind::Delim('\\'), self.span_from(start))
                }
            }
            ']' => SpannedToken::new(TokenKind::CloseSquare, self.span_from(start)),
            '{' => SpannedToken::new(TokenKind::OpenCurly, self.span_from(start)),
            '}' => SpannedToken::new(TokenKind::CloseCurly, self.span_from(start)),
            d if is_digit(d) => {
                self.cursor.reconsume();
                self.consume_numeric_token(start)
            }
            'U' | 'u' => {
                if unicode_ranges_allowed && self.would_start_unicode_range() {
                    self.cursor.reconsume();
                    self.consume_unicode_range_token(start)
                } else {
                    self.cursor.reconsume();
                    self.consume_ident_like_token(start)
                }
            }
            ch if is_ident_start(ch) => {
                self.cursor.reconsume();
                self.consume_ident_like_token(start)
            }
            other => SpannedToken::new(TokenKind::Delim(other), self.span_from(start)),
        }
    }

    /// W3C §4.3.3 `consume a numeric token`.
    fn consume_numeric_token(&mut self, start: usize) -> SpannedToken<'a> {
        let num = self.consume_number();
        if self.next_three_would_start_ident_sequence() {
            let unit = self.consume_ident_sequence();
            SpannedToken::new(TokenKind::Dimension { num, unit }, self.span_from(start))
        } else if self.cursor.peek(0) == Some('%') {
            self.cursor.next_char();
            SpannedToken::new(TokenKind::Percentage(num), self.span_from(start))
        } else {
            SpannedToken::new(TokenKind::Number(num), self.span_from(start))
        }
    }

    /// W3C §4.3.4 `consume an ident-like token`.
    fn consume_ident_like_token(&mut self, start: usize) -> SpannedToken<'a> {
        let ident = self.consume_ident_sequence();
        if ident.eq_ignore_ascii_case("url") && self.cursor.peek(0) == Some('(') {
            self.cursor.next_char(); // '('
            let after_paren = self.cursor.byte_pos();
            while matches!(self.cursor.peek(0), Some(a) if is_whitespace(a))
                && matches!(self.cursor.peek(1), Some(b) if is_whitespace(b))
            {
                self.cursor.next_char();
            }
            let p0 = self.cursor.peek(0);
            let p1 = self.cursor.peek(1);
            let is_quoted = matches!(p0, Some('"' | '\''))
                || (matches!(p0, Some(w) if is_whitespace(w)) && matches!(p1, Some('"' | '\'')));
            if is_quoted {
                let end = u32::try_from(after_paren).unwrap_or(u32::MAX);
                let start_u32 = u32::try_from(start).unwrap_or(u32::MAX);
                return SpannedToken::new(TokenKind::Function(ident), Span::new(start_u32, end));
            } else {
                return self.consume_url_token(start);
            }
        }
        if self.cursor.peek(0) == Some('(') {
            self.cursor.next_char();
            SpannedToken::new(TokenKind::Function(ident), self.span_from(start))
        } else {
            SpannedToken::new(TokenKind::Ident(ident), self.span_from(start))
        }
    }

    /// W3C §4.3.5 `consume a string token`.
    fn consume_string_token(&mut self, ending: char, start: usize) -> SpannedToken<'a> {
        let content_start = self.cursor.byte_pos();
        let mut owned: Option<String> = None;

        loop {
            let before_char = self.cursor.byte_pos();
            match self.cursor.next_char() {
                None => {
                    self.record_error();
                    let val = match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                    return SpannedToken::new(TokenKind::String(val), self.span_from(start));
                }
                Some(ch) if ch == ending => {
                    let val = match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                    return SpannedToken::new(TokenKind::String(val), self.span_from(start));
                }
                Some('\n') => {
                    self.record_error();
                    self.cursor.reconsume();
                    return SpannedToken::new(TokenKind::BadString, self.span_from(start));
                }
                Some('\\') => {
                    let s = owned.get_or_insert_with(|| {
                        self.cursor.source()[content_start..before_char].to_owned()
                    });
                    match self.cursor.peek(0) {
                        None => {
                            // EOF after backslash: do nothing (spec §4.3.5)
                        }
                        Some('\n') => {
                            self.cursor.next_char();
                        }
                        Some(_) => {
                            let escaped = self.consume_escaped_code_point();
                            s.push(escaped);
                        }
                    }
                }
                Some(other) => {
                    if let Some(ref mut s) = owned {
                        s.push(other);
                    }
                }
            }
        }
    }

    /// W3C §4.3.6 `consume a url token`.
    fn consume_url_token(&mut self, start: usize) -> SpannedToken<'a> {
        while matches!(self.cursor.peek(0), Some(w) if is_whitespace(w)) {
            self.cursor.next_char();
        }
        let content_start = self.cursor.byte_pos();
        let mut owned: Option<String> = None;

        loop {
            let before_char = self.cursor.byte_pos();
            match self.cursor.next_char() {
                Some(')') => {
                    let val = match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                    return SpannedToken::new(TokenKind::Url(val), self.span_from(start));
                }
                None => {
                    self.record_error();
                    let val = match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                    return SpannedToken::new(TokenKind::Url(val), self.span_from(start));
                }
                Some(w) if is_whitespace(w) => {
                    let end_slice = before_char;
                    while matches!(self.cursor.peek(0), Some(w2) if is_whitespace(w2)) {
                        self.cursor.next_char();
                    }
                    match self.cursor.peek(0) {
                        Some(')') => {
                            self.cursor.next_char();
                            let val = match owned {
                                Some(s) => Cow::Owned(s),
                                None => {
                                    Cow::Borrowed(&self.cursor.source()[content_start..end_slice])
                                }
                            };
                            return SpannedToken::new(TokenKind::Url(val), self.span_from(start));
                        }
                        None => {
                            self.record_error();
                            let val = match owned {
                                Some(s) => Cow::Owned(s),
                                None => {
                                    Cow::Borrowed(&self.cursor.source()[content_start..end_slice])
                                }
                            };
                            return SpannedToken::new(TokenKind::Url(val), self.span_from(start));
                        }
                        Some(_) => {
                            self.record_error();
                            self.consume_remnants_of_bad_url();
                            return SpannedToken::new(TokenKind::BadUrl, self.span_from(start));
                        }
                    }
                }
                Some('"' | '\'' | '(') => {
                    self.record_error();
                    self.consume_remnants_of_bad_url();
                    return SpannedToken::new(TokenKind::BadUrl, self.span_from(start));
                }
                Some(np) if is_non_printable(np) => {
                    self.record_error();
                    self.consume_remnants_of_bad_url();
                    return SpannedToken::new(TokenKind::BadUrl, self.span_from(start));
                }
                Some('\\') => {
                    if self.starts_with_valid_escape() {
                        let s = owned.get_or_insert_with(|| {
                            self.cursor.source()[content_start..before_char].to_owned()
                        });
                        let escaped = self.consume_escaped_code_point();
                        s.push(escaped);
                    } else {
                        self.record_error();
                        self.consume_remnants_of_bad_url();
                        return SpannedToken::new(TokenKind::BadUrl, self.span_from(start));
                    }
                }
                Some(other) => {
                    if let Some(ref mut s) = owned {
                        s.push(other);
                    }
                }
            }
        }
    }

    /// W3C §4.3.7 `consume an escaped code point`.
    /// Assumes `\` has already been consumed.
    pub fn consume_escaped_code_point(&mut self) -> char {
        let Some(c) = self.cursor.next_char() else {
            self.record_error();
            return '\u{FFFD}';
        };
        if is_hex_digit(c) {
            let mut val: u32 = c.to_digit(16).unwrap_or(0);
            for _ in 0..5 {
                if let Some(h) = self.cursor.peek(0)
                    && is_hex_digit(h)
                {
                    self.cursor.next_char();
                    val = (val << 4) | h.to_digit(16).unwrap_or(0);
                } else {
                    break;
                }
            }
            if let Some(w) = self.cursor.peek(0)
                && is_whitespace(w)
            {
                self.cursor.next_char();
            }
            if val == 0 || (0xD800..=0xDFFF).contains(&val) || val > 0x10_FFFF {
                '\u{FFFD}'
            } else {
                char::from_u32(val).unwrap_or('\u{FFFD}')
            }
        } else {
            c
        }
    }

    /// W3C §4.3.12 `consume an ident sequence`.
    pub fn consume_ident_sequence(&mut self) -> Cow<'a, str> {
        let content_start = self.cursor.byte_pos();
        let mut owned: Option<String> = None;

        loop {
            let before_char = self.cursor.byte_pos();
            match self.cursor.next_char() {
                Some(ch) if is_ident_code_point(ch) => {
                    if let Some(ref mut s) = owned {
                        s.push(ch);
                    }
                }
                Some('\\') if self.starts_with_valid_escape() => {
                    let s = owned.get_or_insert_with(|| {
                        self.cursor.source()[content_start..before_char].to_owned()
                    });
                    let escaped = self.consume_escaped_code_point();
                    s.push(escaped);
                }
                Some(_) => {
                    self.cursor.reconsume();
                    return match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                }
                None => {
                    return match owned {
                        Some(s) => Cow::Owned(s),
                        None => Cow::Borrowed(&self.cursor.source()[content_start..before_char]),
                    };
                }
            }
        }
    }

    /// W3C §4.3.13 `consume a number`.
    pub fn consume_number(&mut self) -> NumericValue {
        let num_start = self.cursor.byte_pos();
        let mut is_integer = true;
        let mut sign = None;

        if let Some(s @ ('+' | '-')) = self.cursor.peek(0) {
            self.cursor.next_char();
            sign = Some(if s == '+' { Sign::Plus } else { Sign::Minus });
        }

        while matches!(self.cursor.peek(0), Some(d) if is_digit(d)) {
            self.cursor.next_char();
        }

        if self.cursor.peek(0) == Some('.') && matches!(self.cursor.peek(1), Some(d) if is_digit(d))
        {
            self.cursor.next_char(); // '.'
            while matches!(self.cursor.peek(0), Some(d) if is_digit(d)) {
                self.cursor.next_char();
            }
            is_integer = false;
        }

        if matches!(self.cursor.peek(0), Some('e' | 'E')) {
            let has_exp = match self.cursor.peek(1) {
                Some(d) if is_digit(d) => true,
                Some('+' | '-') => matches!(self.cursor.peek(2), Some(d) if is_digit(d)),
                _ => false,
            };
            if has_exp {
                self.cursor.next_char(); // 'e' | 'E'
                if matches!(self.cursor.peek(0), Some('+' | '-')) {
                    self.cursor.next_char();
                }
                while matches!(self.cursor.peek(0), Some(d) if is_digit(d)) {
                    self.cursor.next_char();
                }
                is_integer = false;
            }
        }

        let num_end = self.cursor.byte_pos();
        let slice = &self.cursor.source()[num_start..num_end];
        let value = slice.parse::<f64>().unwrap_or(0.0);
        let int_value = if is_integer {
            slice.parse::<i64>().ok()
        } else {
            None
        };

        NumericValue {
            value,
            int_value,
            is_integer,
            sign,
        }
    }

    /// W3C §4.3.14 `consume a unicode-range token`.
    fn consume_unicode_range_token(&mut self, start: usize) -> SpannedToken<'a> {
        self.cursor.next_char(); // 'U' | 'u'
        self.cursor.next_char(); // '+'

        let mut hex_count = 0usize;
        let mut q_count = 0usize;
        let mut start_val: u32 = 0;
        let mut end_val: u32 = 0;

        while hex_count < 6 {
            if let Some(h) = self.cursor.peek(0)
                && is_hex_digit(h)
            {
                self.cursor.next_char();
                let d = h.to_digit(16).unwrap_or(0);
                start_val = (start_val << 4) | d;
                end_val = (end_val << 4) | d;
                hex_count += 1;
            } else {
                break;
            }
        }

        while hex_count + q_count < 6 {
            if self.cursor.peek(0) == Some('?') {
                self.cursor.next_char();
                start_val <<= 4;
                end_val = (end_val << 4) | 0xF;
                q_count += 1;
            } else {
                break;
            }
        }

        if q_count > 0 {
            return SpannedToken::new(
                TokenKind::UnicodeRange {
                    start: start_val,
                    end: end_val,
                },
                self.span_from(start),
            );
        }

        if self.cursor.peek(0) == Some('-')
            && matches!(self.cursor.peek(1), Some(h) if is_hex_digit(h))
        {
            self.cursor.next_char(); // '-'
            let mut range_end: u32 = 0;
            let mut end_hex = 0usize;
            while end_hex < 6 {
                if let Some(h) = self.cursor.peek(0)
                    && is_hex_digit(h)
                {
                    self.cursor.next_char();
                    range_end = (range_end << 4) | h.to_digit(16).unwrap_or(0);
                    end_hex += 1;
                } else {
                    break;
                }
            }
            SpannedToken::new(
                TokenKind::UnicodeRange {
                    start: start_val,
                    end: range_end,
                },
                self.span_from(start),
            )
        } else {
            SpannedToken::new(
                TokenKind::UnicodeRange {
                    start: start_val,
                    end: start_val,
                },
                self.span_from(start),
            )
        }
    }

    /// W3C §4.3.15 `consume the remnants of a bad url`.
    fn consume_remnants_of_bad_url(&mut self) {
        loop {
            match self.cursor.next_char() {
                None | Some(')') => return,
                Some('\\') if self.starts_with_valid_escape() => {
                    let _ = self.consume_escaped_code_point();
                }
                Some(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(s: &str) -> Vec<TokenKind<'static>> {
        tokenize(s).into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn predicates_whitespace_non_printable_non_ascii() {
        assert!(is_whitespace(' '));
        assert!(is_whitespace('\t'));
        assert!(is_whitespace('\n'));
        assert!(!is_whitespace('\x0B')); // VT is NOT whitespace
        assert!(is_non_printable('\x0B'));
        assert!(is_non_printable('\x00'));
        assert!(is_non_printable('\x08'));
        assert!(!is_non_printable('\t'));
        assert!(!is_non_printable('\n'));
        assert!(is_non_printable('\x1F'));
        assert!(is_non_printable('\x7F'));
        assert!(is_non_ascii_ident_code_point('\u{00B7}'));
        assert!(!is_non_ascii_ident_code_point('\u{00B6}'));
        assert!(!is_non_ascii_ident_code_point('\u{00D7}'));
        assert!(!is_non_ascii_ident_code_point('\u{037E}'));
        assert!(is_non_ascii_ident_code_point('\u{10000}'));
    }

    #[test]
    fn escaped_eof_and_unclosed_url() {
        assert_eq!(
            kinds("\\\n"),
            vec![TokenKind::Delim('\\'), TokenKind::Whitespace]
        );
        assert_eq!(
            kinds("\\"),
            vec![TokenKind::Ident(Cow::Borrowed("\u{FFFD}"))]
        );
        assert_eq!(
            kinds("\"abc\\"),
            vec![TokenKind::String(Cow::Borrowed("abc"))]
        );
        assert_eq!(
            kinds("ident\\"),
            vec![TokenKind::Ident(Cow::Borrowed("ident\u{FFFD}"))]
        );
        assert_eq!(kinds("url(foo"), vec![TokenKind::Url(Cow::Borrowed("foo"))]);
        assert_eq!(
            kinds("url(foo   "),
            vec![TokenKind::Url(Cow::Borrowed("foo"))]
        );
        assert_eq!(kinds("url(foo bar)"), vec![TokenKind::BadUrl]);
        assert_eq!(
            kinds("url(  \"foo\" )"),
            vec![
                TokenKind::Function(Cow::Borrowed("url")),
                TokenKind::Whitespace,
                TokenKind::String(Cow::Borrowed("foo")),
                TokenKind::Whitespace,
                TokenKind::CloseParen,
            ]
        );
    }

    #[test]
    fn cdc_cdo_and_ident_three_code_points() {
        assert_eq!(
            kinds("<!-- --> --foo -\\20  -0 -a"),
            vec![
                TokenKind::Cdo,
                TokenKind::Whitespace,
                TokenKind::Cdc,
                TokenKind::Whitespace,
                TokenKind::Ident(Cow::Borrowed("--foo")),
                TokenKind::Whitespace,
                TokenKind::Ident(Cow::Borrowed("- ")),
                TokenKind::Whitespace,
                TokenKind::Number(NumericValue {
                    value: -0.0,
                    int_value: Some(0),
                    is_integer: true,
                    sign: Some(Sign::Minus),
                }),
                TokenKind::Whitespace,
                TokenKind::Ident(Cow::Borrowed("-a")),
            ]
        );
    }

    #[test]
    fn numbers_decimal_points_and_exponents() {
        assert_eq!(
            kinds("1.px 1.2px 1.e2 1e2"),
            vec![
                TokenKind::Number(NumericValue {
                    value: 1.0,
                    int_value: Some(1),
                    is_integer: true,
                    sign: None,
                }),
                TokenKind::Delim('.'),
                TokenKind::Ident(Cow::Borrowed("px")),
                TokenKind::Whitespace,
                TokenKind::Dimension {
                    num: NumericValue {
                        value: 1.2,
                        int_value: None,
                        is_integer: false,
                        sign: None,
                    },
                    unit: Cow::Borrowed("px"),
                },
                TokenKind::Whitespace,
                TokenKind::Number(NumericValue {
                    value: 1.0,
                    int_value: Some(1),
                    is_integer: true,
                    sign: None,
                }),
                TokenKind::Delim('.'),
                TokenKind::Ident(Cow::Borrowed("e2")),
                TokenKind::Whitespace,
                TokenKind::Number(NumericValue {
                    value: 100.0,
                    int_value: None,
                    is_integer: false,
                    sign: None,
                }),
            ]
        );
    }

    #[test]
    fn unicode_range_only_when_allowed() {
        assert_eq!(
            kinds("u+1234"),
            vec![
                TokenKind::Ident(Cow::Borrowed("u")),
                TokenKind::Number(NumericValue {
                    value: 1234.0,
                    int_value: Some(1234),
                    is_integer: true,
                    sign: Some(Sign::Plus),
                }),
            ]
        );
        let ur = tokenize_with_options(
            "U+0-7F, u+4??, U+10FFFF-10",
            TokenizeOptions {
                unicode_ranges_allowed: true,
            },
        );
        let ur_kinds: Vec<_> = ur.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            ur_kinds,
            vec![
                TokenKind::UnicodeRange {
                    start: 0x0,
                    end: 0x7F
                },
                TokenKind::Comma,
                TokenKind::Whitespace,
                TokenKind::UnicodeRange {
                    start: 0x400,
                    end: 0x4FF
                },
                TokenKind::Comma,
                TokenKind::Whitespace,
                TokenKind::UnicodeRange {
                    start: 0x10FFFF,
                    end: 0x10
                },
            ]
        );
    }

    #[test]
    fn hex_escapes_and_hash_flags() {
        assert_eq!(
            kinds("\\26 B \\000026B #123 #abc"),
            vec![
                TokenKind::Ident(Cow::Borrowed("&B")),
                TokenKind::Whitespace,
                TokenKind::Ident(Cow::Borrowed("&B")),
                TokenKind::Whitespace,
                TokenKind::Hash {
                    value: Cow::Borrowed("123"),
                    flag: HashFlag::Unrestricted
                },
                TokenKind::Whitespace,
                TokenKind::Hash {
                    value: Cow::Borrowed("abc"),
                    flag: HashFlag::Id
                },
            ]
        );
    }
}
