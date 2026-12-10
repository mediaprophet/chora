//! W3C CSS Syntax Level 3 §5.3–§5.4 Iterative Heap-Stack Parser.

use crate::ast::{
    AtRule, BlockItem, BlockKind, ComponentValue, Declaration, Function, NestedDeclarationsRule,
    ParseContext, PermissiveSyntaxPolicy, QualifiedRule, Rule, SimpleBlock, Stylesheet,
    SyntaxPolicy,
};
use crate::encoding::decode_stylesheet_bytes;
use crate::input::preprocess;
use crate::token::{SpannedToken, TokenKind};
use crate::token_stream::TokenStream;
use crate::tokenizer::{TokenizeOptions, tokenize_preprocessed};
use crate::{ParseError, ParseErrorKind, Span};
use std::borrow::Cow;

// ---------------------------------------------------------------------------
// Public Entry Points (§5.3)
// ---------------------------------------------------------------------------

/// Parse a stylesheet from raw bytes per W3C §3.2 + §5.3.3.
pub fn parse_stylesheet(
    bytes: &[u8],
    protocol_charset: Option<&str>,
    env_encoding: Option<&str>,
    location: Option<String>,
) -> Stylesheet<'static> {
    parse_stylesheet_with_policy(
        bytes,
        protocol_charset,
        env_encoding,
        location,
        &PermissiveSyntaxPolicy,
    )
}

/// Parse a stylesheet from raw bytes using a custom `SyntaxPolicy`.
pub fn parse_stylesheet_with_policy(
    bytes: &[u8],
    protocol_charset: Option<&str>,
    env_encoding: Option<&str>,
    location: Option<String>,
    policy: &dyn SyntaxPolicy,
) -> Stylesheet<'static> {
    let decoded = decode_stylesheet_bytes(bytes, protocol_charset, env_encoding);
    let prep = preprocess(&decoded.text);
    let tokens = tokenize_preprocessed(prep.as_ref(), TokenizeOptions::default())
        .into_iter()
        .map(SpannedToken::into_owned)
        .collect();
    let mut stream = TokenStream::new(prep.as_ref(), tokens);
    let rules = consume_stylesheet_contents(&mut stream, policy)
        .into_iter()
        .map(rule_into_owned)
        .collect();
    Stylesheet { location, rules }
}

/// Parse a stylesheet from a UTF-8 string (§5.3.3).
pub fn parse_stylesheet_from_str(input: &str, location: Option<String>) -> Stylesheet<'static> {
    parse_stylesheet_from_str_with_policy(input, location, &PermissiveSyntaxPolicy)
}

/// Parse a stylesheet from a UTF-8 string using a custom `SyntaxPolicy`.
pub fn parse_stylesheet_from_str_with_policy(
    input: &str,
    location: Option<String>,
    policy: &dyn SyntaxPolicy,
) -> Stylesheet<'static> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    let rules = consume_stylesheet_contents(&mut stream, policy)
        .into_iter()
        .map(rule_into_owned)
        .collect();
    Stylesheet { location, rules }
}

/// W3C §5.3.4 `parse a stylesheet's contents` (also historically `parse a list of rules`).
pub fn parse_stylesheet_contents(input: &str) -> Vec<Rule<'static>> {
    parse_stylesheet_contents_with_policy(input, &PermissiveSyntaxPolicy)
}

/// Alias for `parse_stylesheet_contents` matching older CSS Syntax drafts.
#[inline]
pub fn parse_list_of_rules(input: &str) -> Vec<Rule<'static>> {
    parse_stylesheet_contents(input)
}

/// `parse_stylesheet_contents` with a custom `SyntaxPolicy`.
pub fn parse_stylesheet_contents_with_policy(
    input: &str,
    policy: &dyn SyntaxPolicy,
) -> Vec<Rule<'static>> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    consume_stylesheet_contents(&mut stream, policy)
        .into_iter()
        .map(rule_into_owned)
        .collect()
}

/// W3C §5.3.5 `parse a list of declarations`.
pub fn parse_list_of_declarations(input: &str) -> Vec<Declaration<'static>> {
    parse_list_of_declarations_with_policy(input, &PermissiveSyntaxPolicy)
}

/// `parse_list_of_declarations` with a custom `SyntaxPolicy`.
pub fn parse_list_of_declarations_with_policy(
    input: &str,
    policy: &dyn SyntaxPolicy,
) -> Vec<Declaration<'static>> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    consume_list_of_declarations(&mut stream, policy, ParseContext::DeclarationListEntry)
        .into_iter()
        .map(decl_into_owned)
        .collect()
}

/// Parse the contents of a style block directly (`consume a block's contents`, §5.4.5).
pub fn parse_style_block_contents(input: &str) -> Vec<BlockItem<'static>> {
    parse_style_block_contents_with_policy(input, &PermissiveSyntaxPolicy)
}

/// `parse_style_block_contents` with a custom `SyntaxPolicy`.
pub fn parse_style_block_contents_with_policy(
    input: &str,
    policy: &dyn SyntaxPolicy,
) -> Vec<BlockItem<'static>> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    consume_block_contents(&mut stream, policy, ParseContext::StyleBlockEntry)
        .into_iter()
        .map(block_item_into_owned)
        .collect()
}

/// W3C §5.3.6 `parse a rule`.
pub fn parse_rule(input: &str) -> Result<Rule<'static>, ParseError> {
    parse_rule_with_policy(input, &PermissiveSyntaxPolicy)
}

/// `parse_rule` with a custom `SyntaxPolicy`.
pub fn parse_rule_with_policy(
    input: &str,
    policy: &dyn SyntaxPolicy,
) -> Result<Rule<'static>, ParseError> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    stream.discard_whitespace();
    if stream.is_empty() {
        return Err(ParseError::new(
            ParseErrorKind::EmptyInput,
            stream.next_span(),
        ));
    }
    let rule = if matches!(stream.next_kind(), TokenKind::AtKeyword(_)) {
        consume_at_rule(&mut stream, false, policy, ParseContext::StylesheetTopLevel)
            .map(Rule::AtRule)
    } else {
        match consume_qualified_rule(
            &mut stream,
            false,
            false,
            policy,
            ParseContext::StylesheetTopLevel,
        ) {
            QualifiedRuleOutcome::Rule(qr) => Some(Rule::QualifiedRule(qr)),
            QualifiedRuleOutcome::InvalidRuleError | QualifiedRuleOutcome::Nothing => None,
        }
    };
    let Some(rule) = rule else {
        return Err(ParseError::new(
            ParseErrorKind::InvalidRule,
            stream.next_span(),
        ));
    };
    stream.discard_whitespace();
    if stream.is_empty() {
        Ok(rule_into_owned(rule))
    } else {
        Err(ParseError::new(
            ParseErrorKind::UnexpectedTrailingTokens,
            stream.next_span(),
        ))
    }
}

/// W3C §5.3.7 `parse a declaration`.
pub fn parse_declaration(input: &str) -> Result<Declaration<'static>, ParseError> {
    parse_declaration_with_policy(input, &PermissiveSyntaxPolicy)
}

/// `parse_declaration` with a custom `SyntaxPolicy`.
pub fn parse_declaration_with_policy(
    input: &str,
    policy: &dyn SyntaxPolicy,
) -> Result<Declaration<'static>, ParseError> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    stream.discard_whitespace();
    if stream.is_empty() {
        return Err(ParseError::new(
            ParseErrorKind::EmptyInput,
            stream.next_span(),
        ));
    }
    let Some(decl) = consume_declaration(
        &mut stream,
        false,
        false,
        policy,
        ParseContext::DeclarationListEntry,
    ) else {
        return Err(ParseError::new(
            ParseErrorKind::InvalidDeclaration,
            stream.next_span(),
        ));
    };
    stream.discard_whitespace();
    if stream.is_empty() {
        Ok(decl_into_owned(decl))
    } else {
        Err(ParseError::new(
            ParseErrorKind::UnexpectedTrailingTokens,
            stream.next_span(),
        ))
    }
}

/// W3C §5.3.8 `parse a component value`.
pub fn parse_component_value(input: &str) -> Result<ComponentValue<'static>, ParseError> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    stream.discard_whitespace();
    if stream.is_empty() {
        return Err(ParseError::new(
            ParseErrorKind::EmptyInput,
            stream.next_span(),
        ));
    }
    let cv = consume_component_value(&mut stream);
    stream.discard_whitespace();
    if stream.is_empty() {
        Ok(component_value_into_owned(cv))
    } else {
        Err(ParseError::new(
            ParseErrorKind::UnexpectedTrailingTokens,
            stream.next_span(),
        ))
    }
}

/// W3C §5.3.9 `parse a list of component values`.
pub fn parse_list_of_component_values(input: &str) -> Vec<ComponentValue<'static>> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    consume_list_of_component_values(&mut stream, false, false, false)
        .into_iter()
        .map(component_value_into_owned)
        .collect()
}

/// W3C §5.3.10 `parse a comma-separated list of component values`.
pub fn parse_comma_separated_list_of_component_values(
    input: &str,
) -> Vec<Vec<ComponentValue<'static>>> {
    let prep = preprocess(input);
    let mut stream = TokenStream::from_preprocessed(prep.as_ref());
    let mut groups = Vec::new();
    while !stream.is_empty() {
        let group = consume_list_of_component_values(&mut stream, false, true, false)
            .into_iter()
            .map(component_value_into_owned)
            .collect();
        groups.push(group);
        stream.discard_token();
    }
    groups
}

/// W3C §5.4.11 `consume the value of a unicode-range descriptor`.
pub fn parse_unicode_range_value(input: &str) -> Vec<ComponentValue<'static>> {
    let prep = preprocess(input);
    let tokens = tokenize_preprocessed(
        prep.as_ref(),
        TokenizeOptions {
            unicode_ranges_allowed: true,
        },
    );
    let mut stream = TokenStream::new(prep.as_ref(), tokens);
    consume_list_of_component_values(&mut stream, false, false, false)
        .into_iter()
        .map(component_value_into_owned)
        .collect()
}

/// Parse modern CSS `<urange>` token production (CSS Syntax / CSS Fonts 4) from a string,
/// returning `(start, end)` inclusive code points within `0..=0x10FFFF`.
pub fn parse_urange_str(input: &str) -> Option<(u32, u32)> {
    let prep = preprocess(input);
    let src = prep.as_ref();
    let tokens = tokenize_preprocessed(src, TokenizeOptions::default());

    let mut first = 0usize;
    let mut last = tokens.len();
    while first < last && tokens[first].kind.is_whitespace() {
        first += 1;
    }
    while last > first && tokens[last - 1].kind.is_whitespace() {
        last -= 1;
    }
    let slice = &tokens[first..last];
    if slice.is_empty() || slice.iter().any(|t| t.kind.is_whitespace()) {
        return None;
    }

    if !matches!(&slice[0].kind, TokenKind::Ident(u) if u.eq_ignore_ascii_case("u")) {
        return None;
    }
    let rest = &slice[1..];
    if rest.is_empty() {
        return None;
    }

    let raw_of = |tok: &SpannedToken<'_>| -> &str {
        let s = tok.span.start as usize;
        let e = tok.span.end as usize;
        src.get(s..e).unwrap_or("")
    };

    let (start, end) = match &rest[0].kind {
        TokenKind::Delim('+') => {
            let tail = &rest[1..];
            if tail.is_empty() {
                return None;
            }
            if let TokenKind::Ident(hex_ident) = &tail[0].kind {
                if !hex_ident.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                let q_slice = &tail[1..];
                if !q_slice
                    .iter()
                    .all(|t| matches!(t.kind, TokenKind::Delim('?')))
                {
                    return None;
                }
                let total = hex_ident.len() + q_slice.len();
                if total == 0 || total > 6 {
                    return None;
                }
                let base = u32::from_str_radix(hex_ident, 16).ok()?;
                let q = q_slice.len() as u32;
                let s = base << (4 * q);
                let e = s | ((1u32 << (4 * q)) - 1);
                (s, e)
            } else if tail.iter().all(|t| matches!(t.kind, TokenKind::Delim('?'))) {
                let q = tail.len() as u32;
                if q == 0 || q > 6 {
                    return None;
                }
                (0, (1u32 << (4 * q)) - 1)
            } else {
                return None;
            }
        }
        TokenKind::Number(_) | TokenKind::Dimension { .. } => {
            let raw0 = raw_of(&rest[0]);
            let body0 = raw0.strip_prefix('+')?;
            let tail = &rest[1..];
            if tail.is_empty() {
                if let Some((p1, p2)) = body0.split_once('-') {
                    if !is_1_to_6_hex(p1) || !is_1_to_6_hex(p2) {
                        return None;
                    }
                    (
                        u32::from_str_radix(p1, 16).ok()?,
                        u32::from_str_radix(p2, 16).ok()?,
                    )
                } else {
                    if !is_1_to_6_hex(body0) {
                        return None;
                    }
                    let v = u32::from_str_radix(body0, 16).ok()?;
                    (v, v)
                }
            } else if tail.iter().all(|t| matches!(t.kind, TokenKind::Delim('?'))) {
                if !is_1_to_6_hex(body0) || body0.len() + tail.len() > 6 {
                    return None;
                }
                let base = u32::from_str_radix(body0, 16).ok()?;
                let q = tail.len() as u32;
                let s = base << (4 * q);
                let e = s | ((1u32 << (4 * q)) - 1);
                (s, e)
            } else if tail.len() == 1
                && matches!(
                    tail[0].kind,
                    TokenKind::Number(_) | TokenKind::Dimension { .. }
                )
            {
                if !is_1_to_6_hex(body0) {
                    return None;
                }
                let raw1 = raw_of(&tail[0]);
                let p2 = raw1.strip_prefix('-')?;
                if !is_1_to_6_hex(p2) {
                    return None;
                }
                (
                    u32::from_str_radix(body0, 16).ok()?,
                    u32::from_str_radix(p2, 16).ok()?,
                )
            } else {
                return None;
            }
        }
        _ => return None,
    };

    if start > 0x10_FFFF || end > 0x10_FFFF {
        return None;
    }
    Some((start, end))
}

#[inline]
fn is_1_to_6_hex(s: &str) -> bool {
    !s.is_empty() && s.len() <= 6 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

// ---------------------------------------------------------------------------
// Stream-level entry functions & Iterative Heap-Stack Engine (§5.4)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum QualifiedRuleOutcome<'a> {
    Rule(QualifiedRule<'a>),
    InvalidRuleError,
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockPhase {
    NextItem,
    WaitingAtRule,
    WaitingDeclaration,
    WaitingQualifiedRule,
}

enum Frame<'a> {
    Stylesheet {
        rules: Vec<Rule<'a>>,
        waiting_rule: WaitingRuleKind,
    },
    AtRulePrelude {
        name: Cow<'a, str>,
        prelude: Vec<ComponentValue<'a>>,
        start_pos: u32,
        nested: bool,
        context: ParseContext,
    },
    AtRuleBlock {
        name: Cow<'a, str>,
        prelude: Vec<ComponentValue<'a>>,
        start_pos: u32,
        context: ParseContext,
    },
    QualifiedRulePrelude {
        prelude: Vec<ComponentValue<'a>>,
        start_pos: u32,
        stop_at_semicolon: bool,
        nested: bool,
        context: ParseContext,
    },
    QualifiedRuleBlock {
        prelude: Vec<ComponentValue<'a>>,
        start_pos: u32,
        is_custom_prop_skip: bool,
        context: ParseContext,
    },
    BlockContents {
        items: Vec<BlockItem<'a>>,
        pending_decls: Vec<Declaration<'a>>,
        context: ParseContext,
        phase: BlockPhase,
    },
    Declaration {
        name: Cow<'a, str>,
        start_pos: u32,
        context: ParseContext,
    },
    BadDeclarationRemnants {
        nested: bool,
        as_qualified_rule_nothing: bool,
        waiting_discard: bool,
    },
    ComponentValueList {
        values: Vec<ComponentValue<'a>>,
        stop_at_semicolon: bool,
        stop_at_comma: bool,
        nested: bool,
    },
    SimpleBlock {
        kind: BlockKind,
        value: Vec<ComponentValue<'a>>,
        start_pos: u32,
    },
    Function {
        name: Cow<'a, str>,
        value: Vec<ComponentValue<'a>>,
        start_pos: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitingRuleKind {
    None,
    AtRule,
    QualifiedRule,
}

enum Completed<'a> {
    Stylesheet(Vec<Rule<'a>>),
    AtRule(Option<AtRule<'a>>),
    QualifiedRule(QualifiedRuleOutcome<'a>),
    BlockItems(Vec<BlockItem<'a>>),
    Declaration(Option<Declaration<'a>>),
    ComponentList(Vec<ComponentValue<'a>>),
    Component(ComponentValue<'a>),
    Discarded,
}

/// W3C §5.4.1 `consume a stylesheet's contents`.
pub fn consume_stylesheet_contents<'a>(
    stream: &mut TokenStream<'a>,
    policy: &dyn SyntaxPolicy,
) -> Vec<Rule<'a>> {
    let mut stack = vec![Frame::Stylesheet {
        rules: Vec::new(),
        waiting_rule: WaitingRuleKind::None,
    }];
    match run_engine(stream, &mut stack, policy) {
        Completed::Stylesheet(rules) => rules,
        _ => Vec::new(),
    }
}

/// W3C §5.4.5 `consume a block's contents`.
pub fn consume_block_contents<'a>(
    stream: &mut TokenStream<'a>,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> Vec<BlockItem<'a>> {
    let mut stack = vec![Frame::BlockContents {
        items: Vec::new(),
        pending_decls: Vec::new(),
        context,
        phase: BlockPhase::NextItem,
    }];
    match run_engine(stream, &mut stack, policy) {
        Completed::BlockItems(items) => items,
        _ => Vec::new(),
    }
}

/// W3C §5.3.5 `parse a list of declarations` loop over a `TokenStream`.
pub fn consume_list_of_declarations<'a>(
    stream: &mut TokenStream<'a>,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> Vec<Declaration<'a>> {
    let mut decls = Vec::new();
    while !stream.is_empty() {
        stream.discard_whitespace();
        if stream.is_empty() {
            break;
        }
        match stream.next_kind() {
            TokenKind::Semicolon => stream.discard_token(),
            TokenKind::AtKeyword(_) => {
                let _ = consume_at_rule(stream, false, policy, context);
            }
            _ => {
                if let Some(decl) = consume_declaration(stream, false, false, policy, context) {
                    decls.push(decl);
                }
            }
        }
    }
    decls
}

fn consume_at_rule<'a>(
    stream: &mut TokenStream<'a>,
    nested: bool,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> Option<AtRule<'a>> {
    let start_pos = stream.next_span().start;
    let tok = stream.consume_token();
    let TokenKind::AtKeyword(name) = tok.kind else {
        return None;
    };
    let mut stack = vec![Frame::AtRulePrelude {
        name,
        prelude: Vec::new(),
        start_pos,
        nested,
        context,
    }];
    match run_engine(stream, &mut stack, policy) {
        Completed::AtRule(r) => r,
        _ => None,
    }
}

fn consume_qualified_rule<'a>(
    stream: &mut TokenStream<'a>,
    stop_at_semicolon: bool,
    nested: bool,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> QualifiedRuleOutcome<'a> {
    let start_pos = stream.next_span().start;
    let mut stack = vec![Frame::QualifiedRulePrelude {
        prelude: Vec::new(),
        start_pos,
        stop_at_semicolon,
        nested,
        context,
    }];
    match run_engine(stream, &mut stack, policy) {
        Completed::QualifiedRule(o) => o,
        _ => QualifiedRuleOutcome::Nothing,
    }
}

fn consume_declaration<'a>(
    stream: &mut TokenStream<'a>,
    nested: bool,
    skip_remnants_on_early_fail: bool,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> Option<Declaration<'a>> {
    let start_pos = stream.next_span().start;
    let name = match stream.next_kind() {
        TokenKind::Ident(_) => match stream.consume_token().kind {
            TokenKind::Ident(n) => n,
            _ => unreachable!(),
        },
        _ => {
            if !skip_remnants_on_early_fail {
                consume_remnants_of_bad_declaration(stream, nested, policy);
            }
            return None;
        }
    };
    stream.discard_whitespace();
    if !matches!(stream.next_kind(), TokenKind::Colon) {
        if !skip_remnants_on_early_fail {
            consume_remnants_of_bad_declaration(stream, nested, policy);
        }
        return None;
    }
    stream.discard_token();
    stream.discard_whitespace();

    let mut stack = vec![Frame::Declaration {
        name,
        start_pos,
        context,
    }];
    let mut inner = vec![Frame::ComponentValueList {
        values: Vec::new(),
        stop_at_semicolon: true,
        stop_at_comma: false,
        nested,
    }];
    stack.append(&mut inner);
    match run_engine(stream, &mut stack, policy) {
        Completed::Declaration(d) => d,
        _ => None,
    }
}

fn consume_remnants_of_bad_declaration<'a>(
    stream: &mut TokenStream<'a>,
    nested: bool,
    policy: &dyn SyntaxPolicy,
) {
    let mut stack = vec![Frame::BadDeclarationRemnants {
        nested,
        as_qualified_rule_nothing: false,
        waiting_discard: false,
    }];
    let _ = run_engine(stream, &mut stack, policy);
}

fn consume_component_value<'a>(stream: &mut TokenStream<'a>) -> ComponentValue<'a> {
    let mut stack = Vec::new();
    push_component_value_frame(stream, &mut stack);
    if stack.is_empty() {
        return ComponentValue::PreservedToken(stream.consume_token());
    }
    match run_engine(stream, &mut stack, &PermissiveSyntaxPolicy) {
        Completed::Component(cv) => cv,
        _ => ComponentValue::PreservedToken(stream.consume_token()),
    }
}

fn consume_list_of_component_values<'a>(
    stream: &mut TokenStream<'a>,
    stop_at_semicolon: bool,
    stop_at_comma: bool,
    nested: bool,
) -> Vec<ComponentValue<'a>> {
    let mut stack = vec![Frame::ComponentValueList {
        values: Vec::new(),
        stop_at_semicolon,
        stop_at_comma,
        nested,
    }];
    match run_engine(stream, &mut stack, &PermissiveSyntaxPolicy) {
        Completed::ComponentList(v) => v,
        _ => Vec::new(),
    }
}

fn push_component_value_frame<'a>(
    stream: &mut TokenStream<'a>,
    stack: &mut Vec<Frame<'a>>,
) -> bool {
    match stream.next_kind() {
        TokenKind::OpenCurly => {
            let start_pos = stream.next_span().start;
            stream.discard_token();
            stack.push(Frame::SimpleBlock {
                kind: BlockKind::Curly,
                value: Vec::new(),
                start_pos,
            });
            true
        }
        TokenKind::OpenSquare => {
            let start_pos = stream.next_span().start;
            stream.discard_token();
            stack.push(Frame::SimpleBlock {
                kind: BlockKind::Square,
                value: Vec::new(),
                start_pos,
            });
            true
        }
        TokenKind::OpenParen => {
            let start_pos = stream.next_span().start;
            stream.discard_token();
            stack.push(Frame::SimpleBlock {
                kind: BlockKind::Paren,
                value: Vec::new(),
                start_pos,
            });
            true
        }
        TokenKind::Function(_) => {
            let tok = stream.consume_token();
            let start_pos = tok.span.start;
            let name = match tok.kind {
                TokenKind::Function(n) => n,
                _ => unreachable!(),
            };
            stack.push(Frame::Function {
                name,
                value: Vec::new(),
                start_pos,
            });
            true
        }
        _ => false,
    }
}

fn run_engine<'a>(
    stream: &mut TokenStream<'a>,
    stack: &mut Vec<Frame<'a>>,
    policy: &dyn SyntaxPolicy,
) -> Completed<'a> {
    let mut pending: Option<Completed<'a>> = None;

    loop {
        if let Some(result) = pending.take() {
            let Some(top) = stack.last_mut() else {
                return result;
            };
            match (top, result) {
                (
                    Frame::Stylesheet {
                        rules,
                        waiting_rule,
                    },
                    Completed::AtRule(opt_at),
                ) => {
                    *waiting_rule = WaitingRuleKind::None;
                    if let Some(at) = opt_at {
                        rules.push(Rule::AtRule(at));
                    }
                }
                (
                    Frame::Stylesheet {
                        rules,
                        waiting_rule,
                    },
                    Completed::QualifiedRule(outcome),
                ) => {
                    *waiting_rule = WaitingRuleKind::None;
                    if let QualifiedRuleOutcome::Rule(qr) = outcome {
                        rules.push(Rule::QualifiedRule(qr));
                    }
                }
                (Frame::AtRulePrelude { prelude, .. }, Completed::Component(cv)) => {
                    prelude.push(cv);
                }
                (
                    Frame::AtRuleBlock {
                        name,
                        prelude,
                        start_pos,
                        context,
                    },
                    Completed::BlockItems(items),
                ) => {
                    let end_pos = if matches!(stream.next_kind(), TokenKind::CloseCurly) {
                        let e = stream.next_span().end;
                        stream.discard_token();
                        e
                    } else {
                        stream.next_span().end
                    };
                    let rule = AtRule {
                        name: std::mem::take(name),
                        prelude: std::mem::take(prelude),
                        block: Some(items),
                        span: Span::new(*start_pos, end_pos),
                    };
                    let ctx = *context;
                    stack.pop();
                    let valid = policy.validate_at_rule(&rule, ctx);
                    pending = Some(Completed::AtRule(if valid { Some(rule) } else { None }));
                }
                (Frame::QualifiedRulePrelude { prelude, .. }, Completed::Component(cv)) => {
                    prelude.push(cv);
                }
                (
                    Frame::QualifiedRuleBlock {
                        prelude,
                        start_pos,
                        is_custom_prop_skip,
                        context,
                    },
                    Completed::BlockItems(items),
                ) => {
                    let end_pos = if matches!(stream.next_kind(), TokenKind::CloseCurly) {
                        let e = stream.next_span().end;
                        stream.discard_token();
                        e
                    } else {
                        stream.next_span().end
                    };
                    let skip = *is_custom_prop_skip;
                    let ctx = *context;
                    let sp = Span::new(*start_pos, end_pos);
                    let prel = std::mem::take(prelude);
                    stack.pop();
                    if skip {
                        pending = Some(Completed::QualifiedRule(QualifiedRuleOutcome::Nothing));
                    } else {
                        let rule = build_qualified_rule(prel, items, sp);
                        let valid = policy.validate_qualified_rule(&rule, ctx);
                        pending = Some(Completed::QualifiedRule(if valid {
                            QualifiedRuleOutcome::Rule(rule)
                        } else {
                            QualifiedRuleOutcome::InvalidRuleError
                        }));
                    }
                }
                (
                    Frame::BlockContents {
                        items,
                        pending_decls: _,
                        phase,
                        ..
                    },
                    Completed::AtRule(opt_at),
                ) => {
                    debug_assert_eq!(*phase, BlockPhase::WaitingAtRule);
                    *phase = BlockPhase::NextItem;
                    if let Some(at) = opt_at {
                        items.push(BlockItem::Rule(Rule::AtRule(at)));
                    }
                }
                (
                    Frame::BlockContents {
                        items: _,
                        pending_decls,
                        context,
                        phase,
                    },
                    Completed::Declaration(opt_decl),
                ) => {
                    debug_assert_eq!(*phase, BlockPhase::WaitingDeclaration);
                    if let Some(decl) = opt_decl {
                        pending_decls.push(decl);
                        stream.discard_mark();
                        *phase = BlockPhase::NextItem;
                    } else {
                        stream.restore_mark();
                        *phase = BlockPhase::WaitingQualifiedRule;
                        let start_pos = stream.next_span().start;
                        let ctx = *context;
                        stack.push(Frame::QualifiedRulePrelude {
                            prelude: Vec::new(),
                            start_pos,
                            stop_at_semicolon: true,
                            nested: true,
                            context: ctx,
                        });
                    }
                }
                (
                    Frame::BlockContents {
                        items,
                        pending_decls,
                        phase,
                        ..
                    },
                    Completed::QualifiedRule(outcome),
                ) => {
                    debug_assert_eq!(*phase, BlockPhase::WaitingQualifiedRule);
                    *phase = BlockPhase::NextItem;
                    match outcome {
                        QualifiedRuleOutcome::Nothing => {}
                        QualifiedRuleOutcome::InvalidRuleError => {
                            flush_decls(pending_decls, items);
                        }
                        QualifiedRuleOutcome::Rule(qr) => {
                            flush_decls(pending_decls, items);
                            items.push(BlockItem::Rule(Rule::QualifiedRule(qr)));
                        }
                    }
                }
                (
                    Frame::Declaration {
                        name,
                        start_pos,
                        context,
                    },
                    Completed::ComponentList(values),
                ) => {
                    let name_taken = std::mem::take(name);
                    let sp = *start_pos;
                    let ctx = *context;
                    stack.pop();
                    let decl = finalize_declaration(stream, name_taken, values, sp, policy, ctx);
                    pending = Some(Completed::Declaration(decl));
                }
                (
                    Frame::BadDeclarationRemnants {
                        waiting_discard, ..
                    },
                    Completed::Component(_),
                ) => {
                    *waiting_discard = false;
                }
                (Frame::ComponentValueList { values, .. }, Completed::Component(cv)) => {
                    values.push(cv);
                }
                (Frame::SimpleBlock { value, .. }, Completed::Component(cv)) => {
                    value.push(cv);
                }
                (Frame::Function { value, .. }, Completed::Component(cv)) => {
                    value.push(cv);
                }
                _ => unreachable!("mismatched parser frame and completion"),
            }
            continue;
        }

        let Some(top) = stack.last_mut() else {
            unreachable!("empty stack without completion");
        };

        match top {
            Frame::Stylesheet {
                rules,
                waiting_rule,
            } => {
                debug_assert_eq!(*waiting_rule, WaitingRuleKind::None);
                match stream.next_kind() {
                    TokenKind::Whitespace | TokenKind::Cdo | TokenKind::Cdc => {
                        stream.discard_token();
                    }
                    TokenKind::Eof => {
                        let out = std::mem::take(rules);
                        stack.pop();
                        pending = Some(Completed::Stylesheet(out));
                    }
                    TokenKind::AtKeyword(_) => {
                        let start_pos = stream.next_span().start;
                        let tok = stream.consume_token();
                        let TokenKind::AtKeyword(name) = tok.kind else {
                            unreachable!();
                        };
                        *waiting_rule = WaitingRuleKind::AtRule;
                        stack.push(Frame::AtRulePrelude {
                            name,
                            prelude: Vec::new(),
                            start_pos,
                            nested: false,
                            context: ParseContext::StylesheetTopLevel,
                        });
                    }
                    _ => {
                        let start_pos = stream.next_span().start;
                        *waiting_rule = WaitingRuleKind::QualifiedRule;
                        stack.push(Frame::QualifiedRulePrelude {
                            prelude: Vec::new(),
                            start_pos,
                            stop_at_semicolon: false,
                            nested: false,
                            context: ParseContext::StylesheetTopLevel,
                        });
                    }
                }
            }

            Frame::AtRulePrelude {
                name,
                prelude,
                start_pos,
                nested,
                context,
            } => match stream.next_kind() {
                TokenKind::Semicolon | TokenKind::Eof => {
                    let end_pos = stream.next_span().end;
                    stream.discard_token();
                    let rule = AtRule {
                        name: std::mem::take(name),
                        prelude: std::mem::take(prelude),
                        block: None,
                        span: Span::new(*start_pos, end_pos),
                    };
                    let ctx = *context;
                    stack.pop();
                    let valid = policy.validate_at_rule(&rule, ctx);
                    pending = Some(Completed::AtRule(if valid { Some(rule) } else { None }));
                }
                TokenKind::CloseCurly if *nested => {
                    let end_pos = stream.next_span().start;
                    let rule = AtRule {
                        name: std::mem::take(name),
                        prelude: std::mem::take(prelude),
                        block: None,
                        span: Span::new(*start_pos, end_pos),
                    };
                    let ctx = *context;
                    stack.pop();
                    let valid = policy.validate_at_rule(&rule, ctx);
                    pending = Some(Completed::AtRule(if valid { Some(rule) } else { None }));
                }
                TokenKind::OpenCurly => {
                    stream.discard_token();
                    let n = std::mem::take(name);
                    let p = std::mem::take(prelude);
                    let sp = *start_pos;
                    let ctx = *context;
                    stack.pop();
                    stack.push(Frame::AtRuleBlock {
                        name: n,
                        prelude: p,
                        start_pos: sp,
                        context: ctx,
                    });
                    stack.push(Frame::BlockContents {
                        items: Vec::new(),
                        pending_decls: Vec::new(),
                        context: ParseContext::NestedRuleBlock,
                        phase: BlockPhase::NextItem,
                    });
                }
                _ => {
                    if !push_component_value_frame(stream, stack) {
                        let tok = stream.consume_token();
                        if let Some(Frame::AtRulePrelude { prelude, .. }) = stack.last_mut() {
                            prelude.push(ComponentValue::PreservedToken(tok));
                        }
                    }
                }
            },

            Frame::AtRuleBlock { .. } | Frame::QualifiedRuleBlock { .. } => {
                unreachable!("Block frame should only resume with BlockItems completion");
            }

            Frame::QualifiedRulePrelude {
                prelude,
                start_pos,
                stop_at_semicolon,
                nested,
                context,
            } => match stream.next_kind() {
                TokenKind::Eof => {
                    stack.pop();
                    pending = Some(Completed::QualifiedRule(QualifiedRuleOutcome::Nothing));
                }
                TokenKind::Semicolon if *stop_at_semicolon => {
                    stack.pop();
                    pending = Some(Completed::QualifiedRule(QualifiedRuleOutcome::Nothing));
                }
                TokenKind::CloseCurly if *nested => {
                    stack.pop();
                    pending = Some(Completed::QualifiedRule(QualifiedRuleOutcome::Nothing));
                }
                TokenKind::OpenCurly => {
                    let is_custom = looks_like_custom_property_prelude(prelude);
                    let is_nested = *nested;
                    if is_custom && is_nested {
                        stack.pop();
                        stack.push(Frame::BadDeclarationRemnants {
                            nested: true,
                            as_qualified_rule_nothing: true,
                            waiting_discard: false,
                        });
                    } else {
                        stream.discard_token();
                        let p = std::mem::take(prelude);
                        let sp = *start_pos;
                        let ctx = *context;
                        stack.pop();
                        stack.push(Frame::QualifiedRuleBlock {
                            prelude: p,
                            start_pos: sp,
                            is_custom_prop_skip: is_custom,
                            context: ctx,
                        });
                        stack.push(Frame::BlockContents {
                            items: Vec::new(),
                            pending_decls: Vec::new(),
                            context: ParseContext::NestedRuleBlock,
                            phase: BlockPhase::NextItem,
                        });
                    }
                }
                _ => {
                    if !push_component_value_frame(stream, stack) {
                        let tok = stream.consume_token();
                        if let Some(Frame::QualifiedRulePrelude { prelude, .. }) = stack.last_mut()
                        {
                            prelude.push(ComponentValue::PreservedToken(tok));
                        }
                    }
                }
            },

            Frame::BlockContents {
                items,
                pending_decls,
                context,
                phase,
            } => {
                debug_assert_eq!(*phase, BlockPhase::NextItem);
                match stream.next_kind() {
                    TokenKind::Whitespace | TokenKind::Semicolon => {
                        stream.discard_token();
                    }
                    TokenKind::Eof | TokenKind::CloseCurly => {
                        flush_decls(pending_decls, items);
                        let out = std::mem::take(items);
                        stack.pop();
                        pending = Some(Completed::BlockItems(out));
                    }
                    TokenKind::AtKeyword(_) => {
                        flush_decls(pending_decls, items);
                        let start_pos = stream.next_span().start;
                        let tok = stream.consume_token();
                        let TokenKind::AtKeyword(name) = tok.kind else {
                            unreachable!();
                        };
                        let ctx = *context;
                        *phase = BlockPhase::WaitingAtRule;
                        stack.push(Frame::AtRulePrelude {
                            name,
                            prelude: Vec::new(),
                            start_pos,
                            nested: true,
                            context: ctx,
                        });
                    }
                    _ => {
                        stream.mark();
                        let ctx = *context;
                        *phase = BlockPhase::WaitingDeclaration;
                        let start_pos = stream.next_span().start;
                        let name = match stream.next_kind() {
                            TokenKind::Ident(_) => match stream.consume_token().kind {
                                TokenKind::Ident(n) => Some(n),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(decl_name) = name {
                            stream.discard_whitespace();
                            if matches!(stream.next_kind(), TokenKind::Colon) {
                                stream.discard_token();
                                stream.discard_whitespace();
                                stack.push(Frame::Declaration {
                                    name: decl_name,
                                    start_pos,
                                    context: ctx,
                                });
                                stack.push(Frame::ComponentValueList {
                                    values: Vec::new(),
                                    stop_at_semicolon: true,
                                    stop_at_comma: false,
                                    nested: true,
                                });
                                continue;
                            }
                        }
                        // Early failure in BlockContents: BlockContents will immediately restore_mark().
                        pending = Some(Completed::Declaration(None));
                    }
                }
            }

            Frame::Declaration { .. } => {
                unreachable!("Declaration frame should only resume with ComponentList completion");
            }

            Frame::BadDeclarationRemnants {
                nested,
                as_qualified_rule_nothing,
                waiting_discard,
            } => {
                debug_assert!(!*waiting_discard);
                match stream.next_kind() {
                    TokenKind::Eof | TokenKind::Semicolon => {
                        stream.discard_token();
                        let qr_nothing = *as_qualified_rule_nothing;
                        stack.pop();
                        pending = Some(if qr_nothing {
                            Completed::QualifiedRule(QualifiedRuleOutcome::Nothing)
                        } else {
                            Completed::Discarded
                        });
                    }
                    TokenKind::CloseCurly => {
                        if *nested {
                            let qr_nothing = *as_qualified_rule_nothing;
                            stack.pop();
                            pending = Some(if qr_nothing {
                                Completed::QualifiedRule(QualifiedRuleOutcome::Nothing)
                            } else {
                                Completed::Discarded
                            });
                        } else {
                            stream.discard_token();
                        }
                    }
                    _ => {
                        *waiting_discard = true;
                        if !push_component_value_frame(stream, stack) {
                            stream.discard_token();
                            if let Some(Frame::BadDeclarationRemnants {
                                waiting_discard, ..
                            }) = stack.last_mut()
                            {
                                *waiting_discard = false;
                            }
                        }
                    }
                }
            }

            Frame::ComponentValueList {
                values,
                stop_at_semicolon,
                stop_at_comma,
                nested,
            } => match stream.next_kind() {
                TokenKind::Eof => {
                    let out = std::mem::take(values);
                    stack.pop();
                    pending = Some(Completed::ComponentList(out));
                }
                TokenKind::Semicolon if *stop_at_semicolon => {
                    let out = std::mem::take(values);
                    stack.pop();
                    pending = Some(Completed::ComponentList(out));
                }
                TokenKind::Comma if *stop_at_comma => {
                    let out = std::mem::take(values);
                    stack.pop();
                    pending = Some(Completed::ComponentList(out));
                }
                TokenKind::CloseCurly if *nested => {
                    let out = std::mem::take(values);
                    stack.pop();
                    pending = Some(Completed::ComponentList(out));
                }
                _ => {
                    if !push_component_value_frame(stream, stack) {
                        let tok = stream.consume_token();
                        if let Some(Frame::ComponentValueList { values, .. }) = stack.last_mut() {
                            values.push(ComponentValue::PreservedToken(tok));
                        }
                    }
                }
            },

            Frame::SimpleBlock {
                kind,
                value,
                start_pos,
            } => {
                let closing = kind.closing_token();
                let next = stream.next_kind();
                if matches!(next, TokenKind::Eof) || *next == closing {
                    let end_pos = stream.next_span().end;
                    stream.discard_token();
                    let block = SimpleBlock {
                        kind: *kind,
                        value: std::mem::take(value),
                        span: Span::new(*start_pos, end_pos),
                    };
                    stack.pop();
                    pending = Some(Completed::Component(ComponentValue::SimpleBlock(block)));
                } else if !push_component_value_frame(stream, stack) {
                    let tok = stream.consume_token();
                    if let Some(Frame::SimpleBlock { value, .. }) = stack.last_mut() {
                        value.push(ComponentValue::PreservedToken(tok));
                    }
                }
            }

            Frame::Function {
                name,
                value,
                start_pos,
            } => match stream.next_kind() {
                TokenKind::Eof | TokenKind::CloseParen => {
                    let end_pos = stream.next_span().end;
                    stream.discard_token();
                    let func = Function {
                        name: std::mem::take(name),
                        value: std::mem::take(value),
                        span: Span::new(*start_pos, end_pos),
                    };
                    stack.pop();
                    pending = Some(Completed::Component(ComponentValue::Function(func)));
                }
                _ => {
                    if !push_component_value_frame(stream, stack) {
                        let tok = stream.consume_token();
                        if let Some(Frame::Function { value, .. }) = stack.last_mut() {
                            value.push(ComponentValue::PreservedToken(tok));
                        }
                    }
                }
            },
        }
    }
}

fn flush_decls<'a>(pending_decls: &mut Vec<Declaration<'a>>, items: &mut Vec<BlockItem<'a>>) {
    if !pending_decls.is_empty() {
        items.push(BlockItem::Declarations(std::mem::take(pending_decls)));
    }
}

fn looks_like_custom_property_prelude(prelude: &[ComponentValue<'_>]) -> bool {
    let mut non_ws = prelude.iter().filter(|cv| {
        !matches!(
            cv,
            ComponentValue::PreservedToken(t) if t.kind.is_whitespace()
        )
    });
    let Some(ComponentValue::PreservedToken(first)) = non_ws.next() else {
        return false;
    };
    let TokenKind::Ident(name) = &first.kind else {
        return false;
    };
    if !name.starts_with("--") {
        return false;
    }
    matches!(
        non_ws.next(),
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Colon,
            ..
        }))
    )
}

fn build_qualified_rule<'a>(
    prelude: Vec<ComponentValue<'a>>,
    items: Vec<BlockItem<'a>>,
    span: Span,
) -> QualifiedRule<'a> {
    let mut declarations = Vec::new();
    let mut child_rules = Vec::new();
    let mut iter = items.into_iter();
    if let Some(first) = iter.next() {
        match first {
            BlockItem::Declarations(decls) => declarations = decls,
            BlockItem::Rule(r) => child_rules.push(r),
        }
    }
    for item in iter {
        match item {
            BlockItem::Rule(r) => child_rules.push(r),
            BlockItem::Declarations(decls) => {
                let nd_span = match (decls.first(), decls.last()) {
                    (Some(a), Some(b)) => a.span.merge(b.span),
                    _ => span,
                };
                child_rules.push(Rule::NestedDeclarations(NestedDeclarationsRule {
                    declarations: decls,
                    span: nd_span,
                }));
            }
        }
    }
    QualifiedRule {
        prelude,
        declarations,
        child_rules,
        span,
    }
}

/// W3C §5.4.6 steps 6–9.
fn finalize_declaration<'a>(
    stream: &TokenStream<'a>,
    name: Cow<'a, str>,
    mut value: Vec<ComponentValue<'a>>,
    start_pos: u32,
    policy: &dyn SyntaxPolicy,
    context: ParseContext,
) -> Option<Declaration<'a>> {
    // Capture raw span of tokens returned by `consume a list of component values` for unicode-range
    let raw_before_important = span_slice(stream, &value);

    // Step 6: strip trailing `!important`
    let important = strip_trailing_important(&mut value);

    // Step 7: trim trailing whitespace tokens
    while matches!(
        value.last(),
        Some(ComponentValue::PreservedToken(t)) if t.kind.is_whitespace()
    ) {
        value.pop();
    }

    let end_pos = value.last().map_or(start_pos, |v| v.span().end);
    let span = Span::new(start_pos, end_pos);

    let mut original_text = None;
    if name.starts_with("--") {
        let slice = span_slice(stream, &value);
        original_text = Some(Cow::Borrowed(slice));
    } else {
        // Step 8: top-level `{}`-block is only allowed as the sole non-whitespace value
        let mut has_curly = false;
        let mut has_other_non_ws = false;
        for cv in &value {
            match cv {
                ComponentValue::SimpleBlock(b) if b.kind == BlockKind::Curly => has_curly = true,
                ComponentValue::PreservedToken(t) if t.kind.is_whitespace() => {}
                _ => has_other_non_ws = true,
            }
        }
        if has_curly && has_other_non_ws {
            return None;
        }
        if name.eq_ignore_ascii_case("unicode-range") {
            let reparsed: Vec<ComponentValue<'a>> = parse_unicode_range_value(raw_before_important)
                .into_iter()
                .map(component_value_cast_owned)
                .collect();
            value = reparsed;
            original_text = Some(Cow::Borrowed(raw_before_important));
        }
    }

    let decl = Declaration {
        name,
        value,
        important,
        original_text,
        span,
    };

    if policy.validate_declaration(&decl, context) {
        Some(decl)
    } else {
        None
    }
}

fn span_slice<'a>(stream: &TokenStream<'a>, values: &[ComponentValue<'_>]) -> &'a str {
    match (values.first(), values.last()) {
        (Some(first), Some(last)) => stream.original_text(first.span().start, last.span().end),
        _ => "",
    }
}

fn strip_trailing_important(values: &mut Vec<ComponentValue<'_>>) -> bool {
    let mut non_ws_indices = [None, None];
    let mut count = 0usize;
    for (idx, cv) in values.iter().enumerate().rev() {
        let is_ws = matches!(
            cv,
            ComponentValue::PreservedToken(t) if t.kind.is_whitespace()
        );
        if !is_ws {
            non_ws_indices[count] = Some(idx);
            count += 1;
            if count == 2 {
                break;
            }
        }
    }
    if let (Some(ident_idx), Some(bang_idx)) = (non_ws_indices[0], non_ws_indices[1]) {
        let is_bang = matches!(
            &values[bang_idx],
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('!'))
        );
        let is_important = matches!(
            &values[ident_idx],
            ComponentValue::PreservedToken(t)
                if matches!(&t.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("important"))
        );
        if is_bang && is_important {
            // Remove from ident_idx..values.len() then bang_idx.. (keeping anything between? there are only ws tokens between!)
            values.truncate(ident_idx);
            values.remove(bang_idx);
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Iterative owned conversions (zero recursion on 60K+ depth)
// ---------------------------------------------------------------------------

fn component_value_cast_owned<'a>(cv: ComponentValue<'static>) -> ComponentValue<'a> {
    cv
}

fn component_value_into_owned<'a>(cv: ComponentValue<'a>) -> ComponentValue<'static> {
    enum Work<'a> {
        Enter(ComponentValue<'a>),
        FinishBlock {
            kind: BlockKind,
            count: usize,
            span: Span,
        },
        FinishFunc {
            name: String,
            count: usize,
            span: Span,
        },
    }

    let mut todo = vec![Work::Enter(cv)];
    let mut out: Vec<ComponentValue<'static>> = Vec::new();
    while let Some(item) = todo.pop() {
        match item {
            Work::Enter(ComponentValue::PreservedToken(t)) => {
                out.push(ComponentValue::PreservedToken(t.into_owned()));
            }
            Work::Enter(ComponentValue::SimpleBlock(mut b)) => {
                let children = std::mem::take(&mut b.value);
                let count = children.len();
                todo.push(Work::FinishBlock {
                    kind: b.kind,
                    count,
                    span: b.span,
                });
                for c in children.into_iter().rev() {
                    todo.push(Work::Enter(c));
                }
            }
            Work::Enter(ComponentValue::Function(mut f)) => {
                let children = std::mem::take(&mut f.value);
                let count = children.len();
                todo.push(Work::FinishFunc {
                    name: f.name.clone().into_owned(),
                    count,
                    span: f.span,
                });
                for c in children.into_iter().rev() {
                    todo.push(Work::Enter(c));
                }
            }
            Work::FinishBlock { kind, count, span } => {
                let start = out.len() - count;
                let value = out.split_off(start);
                out.push(ComponentValue::SimpleBlock(SimpleBlock {
                    kind,
                    value,
                    span,
                }));
            }
            Work::FinishFunc { name, count, span } => {
                let start = out.len() - count;
                let value = out.split_off(start);
                out.push(ComponentValue::Function(Function {
                    name: Cow::Owned(name),
                    value,
                    span,
                }));
            }
        }
    }
    out.pop().expect("single component value output")
}

fn decl_into_owned<'a>(mut d: Declaration<'a>) -> Declaration<'static> {
    let value = std::mem::take(&mut d.value)
        .into_iter()
        .map(component_value_into_owned)
        .collect();
    Declaration {
        name: Cow::Owned(d.name.clone().into_owned()),
        value,
        important: d.important,
        original_text: d.original_text.take().map(|c| Cow::Owned(c.into_owned())),
        span: d.span,
    }
}

fn block_item_into_owned<'a>(item: BlockItem<'a>) -> BlockItem<'static> {
    match item {
        BlockItem::Declarations(decls) => {
            BlockItem::Declarations(decls.into_iter().map(decl_into_owned).collect())
        }
        BlockItem::Rule(r) => BlockItem::Rule(rule_into_owned(r)),
    }
}

fn rule_into_owned<'a>(rule: Rule<'a>) -> Rule<'static> {
    enum Work<'a> {
        EnterRule(Rule<'a>),
        FinishQualified {
            prelude: Vec<ComponentValue<'static>>,
            declarations: Vec<Declaration<'static>>,
            child_count: usize,
            span: Span,
        },
        FinishAt {
            name: String,
            prelude: Vec<ComponentValue<'static>>,
            block_plan: Vec<BlockPlan>,
            span: Span,
        },
    }
    enum BlockPlan {
        Decls(Vec<Declaration<'static>>),
        RuleSlot,
    }

    let mut todo = vec![Work::EnterRule(rule)];
    let mut out_rules: Vec<Rule<'static>> = Vec::new();
    while let Some(w) = todo.pop() {
        match w {
            Work::EnterRule(Rule::NestedDeclarations(mut nd)) => {
                let decls = std::mem::take(&mut nd.declarations)
                    .into_iter()
                    .map(decl_into_owned)
                    .collect();
                out_rules.push(Rule::NestedDeclarations(NestedDeclarationsRule {
                    declarations: decls,
                    span: nd.span,
                }));
            }
            Work::EnterRule(Rule::QualifiedRule(mut qr)) => {
                let prelude = std::mem::take(&mut qr.prelude)
                    .into_iter()
                    .map(component_value_into_owned)
                    .collect();
                let declarations = std::mem::take(&mut qr.declarations)
                    .into_iter()
                    .map(decl_into_owned)
                    .collect();
                let children = std::mem::take(&mut qr.child_rules);
                let child_count = children.len();
                todo.push(Work::FinishQualified {
                    prelude,
                    declarations,
                    child_count,
                    span: qr.span,
                });
                for c in children.into_iter().rev() {
                    todo.push(Work::EnterRule(c));
                }
            }
            Work::EnterRule(Rule::AtRule(mut at)) => {
                let name = at.name.clone().into_owned();
                let prelude = std::mem::take(&mut at.prelude)
                    .into_iter()
                    .map(component_value_into_owned)
                    .collect();
                let Some(items) = at.block.take() else {
                    out_rules.push(Rule::AtRule(AtRule {
                        name: Cow::Owned(name),
                        prelude,
                        block: None,
                        span: at.span,
                    }));
                    continue;
                };
                let mut plan = Vec::with_capacity(items.len());
                let mut child_rules = Vec::new();
                for item in items {
                    match item {
                        BlockItem::Declarations(ds) => {
                            plan.push(BlockPlan::Decls(
                                ds.into_iter().map(decl_into_owned).collect(),
                            ));
                        }
                        BlockItem::Rule(r) => {
                            plan.push(BlockPlan::RuleSlot);
                            child_rules.push(r);
                        }
                    }
                }
                todo.push(Work::FinishAt {
                    name,
                    prelude,
                    block_plan: plan,
                    span: at.span,
                });
                for r in child_rules.into_iter().rev() {
                    todo.push(Work::EnterRule(r));
                }
            }
            Work::FinishQualified {
                prelude,
                declarations,
                child_count,
                span,
            } => {
                let start = out_rules.len() - child_count;
                let child_rules = out_rules.split_off(start);
                out_rules.push(Rule::QualifiedRule(QualifiedRule {
                    prelude,
                    declarations,
                    child_rules,
                    span,
                }));
            }
            Work::FinishAt {
                name,
                prelude,
                block_plan,
                span,
            } => {
                let rule_slots = block_plan
                    .iter()
                    .filter(|p| matches!(p, BlockPlan::RuleSlot))
                    .count();
                let start = out_rules.len() - rule_slots;
                let mut rules_iter = out_rules.split_off(start).into_iter();
                let mut block = Vec::with_capacity(block_plan.len());
                for slot in block_plan {
                    match slot {
                        BlockPlan::Decls(ds) => block.push(BlockItem::Declarations(ds)),
                        BlockPlan::RuleSlot => {
                            if let Some(r) = rules_iter.next() {
                                block.push(BlockItem::Rule(r));
                            }
                        }
                    }
                }
                out_rules.push(Rule::AtRule(AtRule {
                    name: Cow::Owned(name),
                    prelude,
                    block: Some(block),
                    span,
                }));
            }
        }
    }
    out_rules.pop().expect("single rule output")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::is_valid_declaration_value;

    struct StrictDeclPolicy;

    impl SyntaxPolicy for StrictDeclPolicy {
        fn validate_at_rule(&self, rule: &AtRule<'_>, context: ParseContext) -> bool {
            PermissiveSyntaxPolicy.validate_at_rule(rule, context)
        }

        fn validate_qualified_rule(
            &self,
            _rule: &QualifiedRule<'_>,
            _context: ParseContext,
        ) -> bool {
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

    #[test]
    fn sixty_thousand_unclosed_parens_no_stack_overflow() {
        let mut s = String::with_capacity(60_005);
        s.extend(std::iter::repeat_n('(', 60_000));
        s.push_str("\";");
        let ss = parse_stylesheet_from_str(&s, None);
        assert_eq!(ss.rules.len(), 0);

        let cvs = parse_list_of_component_values(&s);
        assert_eq!(cvs.len(), 1);
        drop(cvs);
    }

    #[test]
    fn sixty_thousand_nested_rules_no_stack_overflow() {
        let mut s = String::with_capacity(180_000);
        for _ in 0..30_000 {
            s.push_str("a { ");
        }
        s.push_str("color: red;");
        for _ in 0..30_000 {
            s.push_str(" }");
        }
        let ss = parse_stylesheet_from_str(&s, None);
        assert_eq!(ss.rules.len(), 1);
        drop(ss);
    }

    #[test]
    fn custom_property_ambiguity_and_nested_declarations() {
        let css = r#"
            .a { }
            --x:hover { }
            .b { }
            div {
                .a { }
                --x:hover { ] }
                .b { }
            }
            section {
                color: green;
                .nested { margin: 0; }
                --tail: 1;
            }
        "#;
        let ss = parse_stylesheet_from_str_with_policy(css, None, &StrictDeclPolicy);
        assert_eq!(ss.rules.len(), 4);
        let Rule::QualifiedRule(div) = &ss.rules[2] else {
            panic!("expected div");
        };
        assert_eq!(div.child_rules.len(), 1); // .a only; --x:hover { ] } .b { } consumed as bad decl

        let Rule::QualifiedRule(sec) = &ss.rules[3] else {
            panic!("expected section");
        };
        assert_eq!(sec.declarations.len(), 1);
        assert_eq!(sec.declarations[0].name, "color");
        assert_eq!(sec.child_rules.len(), 2);
        assert!(matches!(sec.child_rules[1], Rule::NestedDeclarations(_)));
    }

    #[test]
    fn charset_dropped_and_important_and_curly_whole_value() {
        let css = r#"
            @charset "utf-8";
            a {
                color: green;
                color: red {};
                background: { var(--x) };
                border: blue !important ;
            }
        "#;
        let ss = parse_stylesheet_from_str(css, None);
        assert_eq!(ss.rules.len(), 1);
        let Rule::QualifiedRule(qr) = &ss.rules[0] else {
            panic!("expected rule");
        };
        // `color: green` before nested `color: red {}`; `background` + `border` in NestedDeclarations
        assert_eq!(qr.declarations.len(), 1);
        assert_eq!(qr.declarations[0].name, "color");
        assert_eq!(qr.child_rules.len(), 2);
        assert!(matches!(qr.child_rules[0], Rule::QualifiedRule(_)));
        let Rule::NestedDeclarations(nd) = &qr.child_rules[1] else {
            panic!("expected nested declarations");
        };
        assert_eq!(nd.declarations.len(), 2);
        assert_eq!(nd.declarations[0].name, "background");
        assert_eq!(nd.declarations[1].name, "border");
        assert!(nd.declarations[1].important);
    }

    #[test]
    fn entry_points_smoke() {
        assert!(parse_rule("a { color: red; }").is_ok());
        assert!(parse_rule("a { } b { }").is_err());
        assert!(
            parse_declaration("color: red !important")
                .unwrap()
                .important
        );
        assert!(parse_declaration("color: red;").is_err());
        assert_eq!(
            parse_list_of_declarations("color: red; } ; width: 10px;").len(),
            2
        );
        assert_eq!(parse_list_of_declarations("color: red; }").len(), 1);
        assert_eq!(
            parse_comma_separated_list_of_component_values("a, b, c").len(),
            3
        );
        assert!(parse_component_value("rgb(1, 2, 3)").is_ok());
        assert_eq!(parse_style_block_contents("color: red; .x { }").len(), 2);
        assert_eq!(parse_unicode_range_value("U+0-7F, u+4??").len(), 4);
    }
}
