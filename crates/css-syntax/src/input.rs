//! W3C CSS Syntax Level 3 §3.3 Input Preprocessing and lookahead cursor.

use std::borrow::Cow;

/// W3C CSS Syntax §3.3 `filter code points`:
/// - `\r\n`, `\r`, `\x0c` -> `\n`
/// - `\0` -> `U+FFFD`
///
/// Zero-allocation `Cow::Borrowed` when none of those code points appear.
pub fn preprocess(input: &str) -> Cow<'_, str> {
    if !input.bytes().any(|b| matches!(b, b'\r' | 0x0C | 0x00)) {
        return Cow::Borrowed(input);
    }

    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                out.push('\n');
            }
            '\x0C' => out.push('\n'),
            '\0' => out.push('\u{FFFD}'),
            other => out.push(other),
        }
    }
    Cow::Owned(out)
}

/// Preprocess raw UTF-16 code units (for DOMString / WPT parity where unpaired surrogates exist):
/// - `\r\n`, `\r`, `\x0c` -> `\n`
/// - `\0` and unpaired surrogates -> `U+FFFD`
/// - valid surrogate pairs -> supplementary scalar `char`
pub fn preprocess_utf16_units(units: &[u16]) -> String {
    let mut out = String::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        match u {
            0x000D => {
                if i + 1 < units.len() && units[i + 1] == 0x000A {
                    i += 1;
                }
                out.push('\n');
            }
            0x000C => out.push('\n'),
            0x0000 => out.push('\u{FFFD}'),
            0xD800..=0xDBFF => {
                if i + 1 < units.len() && (0xDC00..=0xDFFF).contains(&units[i + 1]) {
                    let low = units[i + 1];
                    let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    i += 1;
                } else {
                    out.push('\u{FFFD}');
                }
            }
            0xDC00..=0xDFFF => out.push('\u{FFFD}'),
            bmp => out.push(char::from_u32(bmp as u32).unwrap_or('\u{FFFD}')),
        }
        i += 1;
    }
    out
}

/// Codepoint stream cursor over preprocessed UTF-8 source text with O(1) `reconsume`
/// and up to 3-codepoint lookahead (`peek(0..=3)`).
#[derive(Clone, Debug)]
pub struct InputCursor<'a> {
    src: &'a str,
    pos: usize,
    prev_pos: usize,
    current: Option<char>,
}

impl<'a> InputCursor<'a> {
    #[inline]
    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            prev_pos: 0,
            current: None,
        }
    }

    #[inline]
    pub fn source(&self) -> &'a str {
        self.src
    }

    /// Current byte offset of the next unconsumed code point.
    #[inline]
    pub fn byte_pos(&self) -> usize {
        self.pos
    }

    /// Byte offset where the most recently consumed code point started.
    #[inline]
    pub fn current_start_pos(&self) -> usize {
        self.prev_pos
    }

    /// The last code point consumed (`None` before first consume or at EOF after consume).
    #[inline]
    pub fn current(&self) -> Option<char> {
        self.current
    }

    /// Consume and return the next input code point, or `None` at EOF.
    #[inline]
    pub fn next_char(&mut self) -> Option<char> {
        self.prev_pos = self.pos;
        if self.pos >= self.src.len() {
            self.current = None;
            return None;
        }
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        self.current = Some(ch);
        Some(ch)
    }

    /// Push the current input code point back onto the front of the input stream.
    #[inline]
    pub fn reconsume(&mut self) {
        self.pos = self.prev_pos;
    }

    /// Peek the k-th next input code point (`peek(0)` is the next unconsumed code point).
    #[inline]
    pub fn peek(&self, index: usize) -> Option<char> {
        self.src[self.pos..].chars().nth(index)
    }

    /// Slice of remaining unconsumed source text.
    #[inline]
    pub fn remaining(&self) -> &'a str {
        &self.src[self.pos..]
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_fast_path_borrows() {
        let s = "div { color: red; }\n\t";
        let out = preprocess(s);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), s);
    }

    #[test]
    fn preprocess_crlf_cr_ff_and_nul() {
        let s = "a\r\nb\rc\x0Cd\0e\0\0";
        let out = preprocess(s);
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out.as_ref(), "a\nb\nc\nd\u{FFFD}e\u{FFFD}\u{FFFD}");
    }

    #[test]
    fn preprocess_utf16_surrogates_and_pairs() {
        let units = [
            0xD83D, 0xDE00, // valid pair 😀
            0x0000, // nul -> FFFD
            0xD800, // unpaired high -> FFFD (followed by 'x')
            0x0078, // 'x'
            0xDC00, // unpaired low -> FFFD
            0x000D, 0x000A, // CRLF -> LF
            0x000C, // FF -> LF
            0x0061, // 'a'
            0xD800, 0xDC00, // valid pair U+10000
        ];
        assert_eq!(
            preprocess_utf16_units(&units),
            "\u{1F600}\u{FFFD}\u{FFFD}x\u{FFFD}\n\na\u{10000}"
        );
    }

    #[test]
    fn cursor_peek_consume_reconsume() {
        let mut c = InputCursor::new("a\u{1F600}bc");
        assert_eq!(c.peek(0), Some('a'));
        assert_eq!(c.peek(1), Some('\u{1F600}'));
        assert_eq!(c.peek(2), Some('b'));
        assert_eq!(c.peek(3), Some('c'));
        assert_eq!(c.peek(4), None);

        assert_eq!(c.next_char(), Some('a'));
        assert_eq!(c.next_char(), Some('\u{1F600}'));
        assert_eq!(c.current(), Some('\u{1F600}'));
        assert_eq!(c.byte_pos(), 5);
        c.reconsume();
        assert_eq!(c.byte_pos(), 1);
        assert_eq!(c.next_char(), Some('\u{1F600}'));
        assert_eq!(c.next_char(), Some('b'));
        assert_eq!(c.next_char(), Some('c'));
        assert_eq!(c.next_char(), None);
        assert!(c.is_eof());
    }
}
