#![forbid(unsafe_code)]
//! Clean-room W3C CSS Syntax Module Level 3 implementation.

pub mod anb;
pub mod ast;
pub mod encoding;
pub mod input;
pub mod parser;
pub mod serialize;
pub mod token;
pub mod token_stream;
pub mod tokenizer;

pub use anb::{AnPlusB, parse_anb, parse_anb_str, serialize_anb};
pub use ast::{
    AtRule, BlockItem, BlockKind, ComponentValue, Declaration, Function, NestedDeclarationsRule,
    ParseContext, PermissiveSyntaxPolicy, QualifiedRule, Rule, SimpleBlock, Stylesheet,
    SyntaxPolicy, drop_component_values, is_valid_declaration_value,
};
pub use encoding::{DecodedStylesheet, Encoding, decode_stylesheet_bytes, resolve_encoding_label};
pub use input::{InputCursor, preprocess, preprocess_utf16_units};
pub use parser::{
    consume_block_contents, consume_list_of_declarations, consume_stylesheet_contents,
    parse_comma_separated_list_of_component_values, parse_component_value, parse_declaration,
    parse_declaration_with_policy, parse_list_of_component_values, parse_list_of_declarations,
    parse_list_of_declarations_with_policy, parse_list_of_rules, parse_rule,
    parse_rule_with_policy, parse_style_block_contents, parse_style_block_contents_with_policy,
    parse_stylesheet, parse_stylesheet_contents, parse_stylesheet_contents_with_policy,
    parse_stylesheet_from_str, parse_stylesheet_from_str_with_policy, parse_stylesheet_with_policy,
    parse_unicode_range_value, parse_urange_str,
};
pub use serialize::{
    needs_comment_between, serialize_component_value, serialize_component_values, serialize_ident,
    serialize_string, serialize_token, serialize_tokens_roundtrip, serialize_url,
};
pub use token::{HashFlag, NumericValue, Sign, SpannedToken, TokenKind};
pub use token_stream::TokenStream;
pub use tokenizer::{
    TokenizeOptions, Tokenizer, tokenize, tokenize_preprocessed, tokenize_with_options,
};

/// Byte-offset span into preprocessed UTF-8 CSS source text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    #[inline]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn empty(pos: u32) -> Self {
        Self {
            start: pos,
            end: pos,
        }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Self { start, end }
    }
}

/// Syntax error returned by strict single-construct parser entry points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ParseErrorKind,
    pub span: Span,
}

impl ParseError {
    #[inline]
    pub const fn new(kind: ParseErrorKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Classification of CSS Syntax Level 3 parse error conditions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParseErrorKind {
    EmptyInput,
    UnexpectedTrailingTokens,
    InvalidRule,
    InvalidDeclaration,
    UnexpectedToken,
    UnclosedConstruct,
    InvalidEscape,
    BadString,
    BadUrl,
}

impl core::fmt::Display for ParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "CSS parse error ({:?}) at {}..{}",
            self.kind, self.span.start, self.span.end
        )
    }
}

impl std::error::Error for ParseError {}
