//! W3C CSS Syntax Level 3 §5.2 Token Streams.

use crate::Span;
use crate::input::preprocess;
use crate::token::{SpannedToken, TokenKind};
use crate::tokenizer::{TokenizeOptions, tokenize_preprocessed};
use std::borrow::Cow;

static EOF_TOKEN_KIND: TokenKind<'static> = TokenKind::Eof;

/// Token stream over preprocessed CSS source text with mark/restore support and
/// byte-span `original_text` extraction.
#[derive(Clone, Debug)]
pub struct TokenStream<'a> {
    source: &'a str,
    tokens: Vec<SpannedToken<'a>>,
    index: usize,
    marked_indexes: Vec<usize>,
    eof_pos: u32,
}

impl<'a> TokenStream<'a> {
    /// Construct a `TokenStream` from preprocessed source and its token list.
    pub fn new(source: &'a str, tokens: Vec<SpannedToken<'a>>) -> Self {
        let eof_pos = u32::try_from(source.len()).unwrap_or(u32::MAX);
        Self {
            source,
            tokens,
            index: 0,
            marked_indexes: Vec::new(),
            eof_pos,
        }
    }

    /// Construct a `TokenStream` from an owned token list without source text.
    pub fn from_tokens(tokens: Vec<SpannedToken<'a>>) -> Self {
        let eof_pos = tokens.last().map_or(0, |t| t.span.end);
        Self {
            source: "",
            tokens,
            index: 0,
            marked_indexes: Vec::new(),
            eof_pos,
        }
    }

    /// Preprocess and tokenize an input string into an owned `TokenStream<'static>`.
    /// Note: `source` is stored via `Cow` only if callers hold the preprocessed string;
    /// for zero-copy borrowing use `TokenStream::from_preprocessed`.
    pub fn from_preprocessed(preprocessed: &'a str) -> Self {
        let tokens = tokenize_preprocessed(preprocessed, TokenizeOptions::default());
        Self::new(preprocessed, tokens)
    }

    /// Preprocess `input` into an owned buffer if needed and tokenize with `options`.
    pub fn tokenize_cow(
        input: &'a str,
        options: TokenizeOptions,
    ) -> (Cow<'a, str>, Vec<SpannedToken<'static>>) {
        let prep = preprocess(input);
        let tokens = tokenize_preprocessed(prep.as_ref(), options)
            .into_iter()
            .map(SpannedToken::into_owned)
            .collect();
        (prep, tokens)
    }

    #[inline]
    pub fn source(&self) -> &'a str {
        self.source
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Reference to the `next token` (or `&TokenKind::Eof` when past end).
    #[inline]
    pub fn next_kind(&self) -> &TokenKind<'a> {
        self.tokens
            .get(self.index)
            .map_or(&EOF_TOKEN_KIND, |t| &t.kind)
    }

    /// Span of the `next token` (or empty EOF span).
    #[inline]
    pub fn next_span(&self) -> Span {
        self.tokens
            .get(self.index)
            .map_or_else(|| Span::empty(self.eof_pos), |t| t.span)
    }

    /// Clone of the `next token` (`Eof` if exhausted).
    #[inline]
    pub fn next_token(&self) -> SpannedToken<'a> {
        self.tokens
            .get(self.index)
            .cloned()
            .unwrap_or_else(|| SpannedToken::new(TokenKind::Eof, Span::empty(self.eof_pos)))
    }

    /// W3C §5.2 `empty`: true iff `next token` is `<eof-token>`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index >= self.tokens.len()
    }

    /// W3C §5.2 `consume a token`.
    #[inline]
    pub fn consume_token(&mut self) -> SpannedToken<'a> {
        if let Some(tok) = self.tokens.get(self.index).cloned() {
            self.index += 1;
            tok
        } else {
            SpannedToken::new(TokenKind::Eof, Span::empty(self.eof_pos))
        }
    }

    /// W3C §5.2 `discard a token`.
    #[inline]
    pub fn discard_token(&mut self) {
        if self.index < self.tokens.len() {
            self.index += 1;
        }
    }

    /// W3C §5.2 `mark`.
    #[inline]
    pub fn mark(&mut self) {
        self.marked_indexes.push(self.index);
    }

    /// W3C §5.2 `restore a mark`.
    #[inline]
    pub fn restore_mark(&mut self) {
        if let Some(idx) = self.marked_indexes.pop() {
            self.index = idx;
        }
    }

    /// W3C §5.2 `discard a mark`.
    #[inline]
    pub fn discard_mark(&mut self) {
        let _ = self.marked_indexes.pop();
    }

    /// W3C §5.2 `discard whitespace`.
    #[inline]
    pub fn discard_whitespace(&mut self) {
        while self.next_kind().is_whitespace() {
            self.discard_token();
        }
    }

    /// Slice original preprocessed source text between `[start_byte..end_byte]`.
    pub fn original_text(&self, start_byte: u32, end_byte: u32) -> &'a str {
        let len = self.source.len();
        let s = (start_byte as usize).min(len);
        let e = (end_byte as usize).min(len);
        if s >= e || !self.source.is_char_boundary(s) || !self.source.is_char_boundary(e) {
            return "";
        }
        &self.source[s..e]
    }
}
