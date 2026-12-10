//! W3C CSS Syntax Level 3 §4.1–§4.2 Token Model.

use crate::Span;
use std::borrow::Cow;

/// Optional numeric sign preserved on numeric tokens (used for `<a-n-plus-b>` `<signed-integer>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sign {
    Plus,
    Minus,
}

/// Type flag on a CSS `<hash-token>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HashFlag {
    Id,
    Unrestricted,
}

/// Numeric payload shared by `<number-token>`, `<percentage-token>`, and `<dimension-token>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericValue {
    pub value: f64,
    pub int_value: Option<i64>,
    pub is_integer: bool,
    pub sign: Option<Sign>,
}

impl NumericValue {
    /// Returns true if `is_integer` is set and `sign` is `Some(_)`.
    #[inline]
    pub const fn is_signed_integer(&self) -> bool {
        self.is_integer && self.sign.is_some()
    }

    /// Returns true if `is_integer` is set and `sign` is `None`.
    #[inline]
    pub const fn is_signless_integer(&self) -> bool {
        self.is_integer && self.sign.is_none()
    }
}

/// All 25 W3C CSS Syntax Level 3 tokens plus `Eof`.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind<'a> {
    Ident(Cow<'a, str>),
    Function(Cow<'a, str>),
    AtKeyword(Cow<'a, str>),
    Hash {
        value: Cow<'a, str>,
        flag: HashFlag,
    },
    String(Cow<'a, str>),
    BadString,
    Url(Cow<'a, str>),
    BadUrl,
    Delim(char),
    Number(NumericValue),
    Percentage(NumericValue),
    Dimension {
        num: NumericValue,
        unit: Cow<'a, str>,
    },
    UnicodeRange {
        start: u32,
        end: u32,
    },
    Whitespace,
    Cdo,
    Cdc,
    Colon,
    Semicolon,
    Comma,
    OpenSquare,
    CloseSquare,
    OpenParen,
    CloseParen,
    OpenCurly,
    CloseCurly,
    Eof,
}

impl<'a> TokenKind<'a> {
    /// Convert any borrowed `Cow::Borrowed` strings into `Cow::Owned` for `'static` storage.
    pub fn into_owned(self) -> TokenKind<'static> {
        match self {
            Self::Ident(s) => TokenKind::Ident(Cow::Owned(s.into_owned())),
            Self::Function(s) => TokenKind::Function(Cow::Owned(s.into_owned())),
            Self::AtKeyword(s) => TokenKind::AtKeyword(Cow::Owned(s.into_owned())),
            Self::Hash { value, flag } => TokenKind::Hash {
                value: Cow::Owned(value.into_owned()),
                flag,
            },
            Self::String(s) => TokenKind::String(Cow::Owned(s.into_owned())),
            Self::BadString => TokenKind::BadString,
            Self::Url(s) => TokenKind::Url(Cow::Owned(s.into_owned())),
            Self::BadUrl => TokenKind::BadUrl,
            Self::Delim(c) => TokenKind::Delim(c),
            Self::Number(n) => TokenKind::Number(n),
            Self::Percentage(n) => TokenKind::Percentage(n),
            Self::Dimension { num, unit } => TokenKind::Dimension {
                num,
                unit: Cow::Owned(unit.into_owned()),
            },
            Self::UnicodeRange { start, end } => TokenKind::UnicodeRange { start, end },
            Self::Whitespace => TokenKind::Whitespace,
            Self::Cdo => TokenKind::Cdo,
            Self::Cdc => TokenKind::Cdc,
            Self::Colon => TokenKind::Colon,
            Self::Semicolon => TokenKind::Semicolon,
            Self::Comma => TokenKind::Comma,
            Self::OpenSquare => TokenKind::OpenSquare,
            Self::CloseSquare => TokenKind::CloseSquare,
            Self::OpenParen => TokenKind::OpenParen,
            Self::CloseParen => TokenKind::CloseParen,
            Self::OpenCurly => TokenKind::OpenCurly,
            Self::CloseCurly => TokenKind::CloseCurly,
            Self::Eof => TokenKind::Eof,
        }
    }

    #[inline]
    pub const fn is_eof(&self) -> bool {
        matches!(self, Self::Eof)
    }

    #[inline]
    pub const fn is_whitespace(&self) -> bool {
        matches!(self, Self::Whitespace)
    }
}

/// Token paired with its byte-offset `Span` in the preprocessed source string.
#[derive(Clone, Debug, PartialEq)]
pub struct SpannedToken<'a> {
    pub kind: TokenKind<'a>,
    pub span: Span,
}

impl<'a> SpannedToken<'a> {
    #[inline]
    pub const fn new(kind: TokenKind<'a>, span: Span) -> Self {
        Self { kind, span }
    }

    #[inline]
    pub fn into_owned(self) -> SpannedToken<'static> {
        SpannedToken {
            kind: self.kind.into_owned(),
            span: self.span,
        }
    }
}
