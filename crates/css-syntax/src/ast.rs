//! W3C CSS Syntax Level 3 §5.1, §5.4, §7 AST & Context Policy with iterative `Drop`.

use crate::Span;
use crate::token::{SpannedToken, TokenKind};
use std::borrow::Cow;

/// Parsed CSS stylesheet (§5.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Stylesheet<'a> {
    pub location: Option<String>,
    pub rules: Vec<Rule<'a>>,
}

/// Top-level or nested rule (§5.1, §5.4.3).
#[derive(Clone, Debug, PartialEq)]
pub enum Rule<'a> {
    AtRule(AtRule<'a>),
    QualifiedRule(QualifiedRule<'a>),
    NestedDeclarations(NestedDeclarationsRule<'a>),
}

/// CSS at-rule (`@name prelude; | @name prelude { ... }`).
#[derive(Clone, Debug, PartialEq)]
pub struct AtRule<'a> {
    pub name: Cow<'a, str>,
    pub prelude: Vec<ComponentValue<'a>>,
    pub block: Option<Vec<BlockItem<'a>>>,
    pub span: Span,
}

impl<'a> Drop for AtRule<'a> {
    fn drop(&mut self) {
        let prelude = std::mem::take(&mut self.prelude);
        drop_component_values(prelude);
        if let Some(block) = self.block.take() {
            drop_block_items(block);
        }
    }
}

/// CSS qualified rule (`prelude { declarations / child rules }`).
#[derive(Clone, Debug, PartialEq)]
pub struct QualifiedRule<'a> {
    pub prelude: Vec<ComponentValue<'a>>,
    pub declarations: Vec<Declaration<'a>>,
    pub child_rules: Vec<Rule<'a>>,
    pub span: Span,
}

impl<'a> Drop for QualifiedRule<'a> {
    fn drop(&mut self) {
        let prelude = std::mem::take(&mut self.prelude);
        drop_component_values(prelude);
        let decls = std::mem::take(&mut self.declarations);
        drop_declarations(decls);
        let children = std::mem::take(&mut self.child_rules);
        drop_rules(children);
    }
}

/// Nested declarations rule (`CSSNestedDeclarations`, §5.4.3).
#[derive(Clone, Debug, PartialEq)]
pub struct NestedDeclarationsRule<'a> {
    pub declarations: Vec<Declaration<'a>>,
    pub span: Span,
}

impl<'a> Drop for NestedDeclarationsRule<'a> {
    fn drop(&mut self) {
        let decls = std::mem::take(&mut self.declarations);
        drop_declarations(decls);
    }
}

/// Item yielded by `consume a block's contents` (§5.4.5).
#[derive(Clone, Debug, PartialEq)]
pub enum BlockItem<'a> {
    Rule(Rule<'a>),
    Declarations(Vec<Declaration<'a>>),
}

/// CSS declaration (`name: value [!important]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Declaration<'a> {
    pub name: Cow<'a, str>,
    pub value: Vec<ComponentValue<'a>>,
    pub important: bool,
    /// Captured verbatim preprocessed source text for custom properties (`--*`) and `unicode-range`.
    pub original_text: Option<Cow<'a, str>>,
    pub span: Span,
}

impl<'a> Drop for Declaration<'a> {
    fn drop(&mut self) {
        let value = std::mem::take(&mut self.value);
        drop_component_values(value);
    }
}

/// Kind of delimiter enclosing a `SimpleBlock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockKind {
    Curly,
    Square,
    Paren,
}

impl BlockKind {
    #[inline]
    pub const fn opening_token(self) -> TokenKind<'static> {
        match self {
            Self::Curly => TokenKind::OpenCurly,
            Self::Square => TokenKind::OpenSquare,
            Self::Paren => TokenKind::OpenParen,
        }
    }

    #[inline]
    pub const fn closing_token(self) -> TokenKind<'static> {
        match self {
            Self::Curly => TokenKind::CloseCurly,
            Self::Square => TokenKind::CloseSquare,
            Self::Paren => TokenKind::CloseParen,
        }
    }
}

/// Simple `{}` / `[]` / `()` block (§5.1).
#[derive(Clone, Debug, PartialEq)]
pub struct SimpleBlock<'a> {
    pub kind: BlockKind,
    pub value: Vec<ComponentValue<'a>>,
    pub span: Span,
}

impl<'a> Drop for SimpleBlock<'a> {
    fn drop(&mut self) {
        let value = std::mem::take(&mut self.value);
        drop_component_values(value);
    }
}

/// CSS function (`name(value)`).
#[derive(Clone, Debug, PartialEq)]
pub struct Function<'a> {
    pub name: Cow<'a, str>,
    pub value: Vec<ComponentValue<'a>>,
    pub span: Span,
}

impl<'a> Drop for Function<'a> {
    fn drop(&mut self) {
        let value = std::mem::take(&mut self.value);
        drop_component_values(value);
    }
}

/// CSS component value (§5.1).
#[derive(Clone, Debug, PartialEq)]
pub enum ComponentValue<'a> {
    PreservedToken(SpannedToken<'a>),
    SimpleBlock(SimpleBlock<'a>),
    Function(Function<'a>),
}

impl<'a> ComponentValue<'a> {
    #[inline]
    pub const fn span(&self) -> Span {
        match self {
            Self::PreservedToken(t) => t.span,
            Self::SimpleBlock(b) => b.span,
            Self::Function(f) => f.span,
        }
    }
}

/// Iterative drop for arbitrarily nested `ComponentValue` trees (prevents stack overflow on 60K+ depth).
pub fn drop_component_values<'a>(initial: Vec<ComponentValue<'a>>) {
    if initial.is_empty() {
        return;
    }
    let mut stack = initial;
    while let Some(cv) = stack.pop() {
        match cv {
            ComponentValue::PreservedToken(_) => {}
            ComponentValue::SimpleBlock(mut block) => {
                stack.extend(std::mem::take(&mut block.value));
            }
            ComponentValue::Function(mut func) => {
                stack.extend(std::mem::take(&mut func.value));
            }
        }
    }
}

fn drop_declarations<'a>(decls: Vec<Declaration<'a>>) {
    for mut d in decls {
        let value = std::mem::take(&mut d.value);
        drop_component_values(value);
    }
}

fn drop_rules<'a>(initial: Vec<Rule<'a>>) {
    if initial.is_empty() {
        return;
    }
    let mut rule_stack = initial;
    while let Some(rule) = rule_stack.pop() {
        match rule {
            Rule::AtRule(mut at) => {
                drop_component_values(std::mem::take(&mut at.prelude));
                if let Some(items) = at.block.take() {
                    for item in items {
                        match item {
                            BlockItem::Rule(r) => rule_stack.push(r),
                            BlockItem::Declarations(decls) => drop_declarations(decls),
                        }
                    }
                }
            }
            Rule::QualifiedRule(mut qr) => {
                drop_component_values(std::mem::take(&mut qr.prelude));
                drop_declarations(std::mem::take(&mut qr.declarations));
                rule_stack.extend(std::mem::take(&mut qr.child_rules));
            }
            Rule::NestedDeclarations(mut nd) => {
                drop_declarations(std::mem::take(&mut nd.declarations));
            }
        }
    }
}

fn drop_block_items<'a>(items: Vec<BlockItem<'a>>) {
    let mut rules = Vec::new();
    for item in items {
        match item {
            BlockItem::Rule(r) => rules.push(r),
            BlockItem::Declarations(decls) => drop_declarations(decls),
        }
    }
    drop_rules(rules);
}

// ---------------------------------------------------------------------------
// Context & Validity Policy (§5.4, §7)
// ---------------------------------------------------------------------------

/// Context passed to `SyntaxPolicy` during parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParseContext {
    StylesheetTopLevel,
    NestedRuleBlock,
    StyleBlockEntry,
    DeclarationListEntry,
}

/// Extensible validity hook invoked during parsing (`WP-2`/`WP-3` hook point).
pub trait SyntaxPolicy {
    fn validate_at_rule(&self, rule: &AtRule<'_>, context: ParseContext) -> bool;
    fn validate_qualified_rule(&self, rule: &QualifiedRule<'_>, context: ParseContext) -> bool;
    fn validate_declaration(&self, decl: &Declaration<'_>, context: ParseContext) -> bool;
}

/// Default W3C CSS Syntax Level 3 policy:
/// - Drops `@charset` at-rules (§8.3: "`@charset` isn't a valid rule and should be dropped").
/// - Accepts all other rules and declarations (preserving parse-error tokens in AST).
#[derive(Clone, Copy, Debug, Default)]
pub struct PermissiveSyntaxPolicy;

impl SyntaxPolicy for PermissiveSyntaxPolicy {
    #[inline]
    fn validate_at_rule(&self, rule: &AtRule<'_>, _context: ParseContext) -> bool {
        !rule.name.eq_ignore_ascii_case("charset")
    }

    #[inline]
    fn validate_qualified_rule(&self, _rule: &QualifiedRule<'_>, _context: ParseContext) -> bool {
        true
    }

    #[inline]
    fn validate_declaration(&self, _decl: &Declaration<'_>, _context: ParseContext) -> bool {
        true
    }
}

/// Iterative check for W3C §7.2 `<declaration-value>` syntax errors:
/// returns `true` iff the sequence contains no `<bad-string-token>`, `<bad-url-token>`,
/// unmatched `<)-token>`, `<]-token>`, `<}-token>`, or top-level `<semicolon-token>` / `!`.
pub fn is_valid_declaration_value(values: &[ComponentValue<'_>]) -> bool {
    if values.is_empty() {
        return false;
    }
    let mut stack: Vec<(&[ComponentValue<'_>], bool)> = Vec::new();
    stack.push((values, true));
    while let Some((slice, is_top_level)) = stack.pop() {
        for cv in slice {
            match cv {
                ComponentValue::PreservedToken(tok) => match tok.kind {
                    TokenKind::BadString
                    | TokenKind::BadUrl
                    | TokenKind::CloseParen
                    | TokenKind::CloseSquare
                    | TokenKind::CloseCurly => return false,
                    TokenKind::Semicolon | TokenKind::Delim('!') if is_top_level => return false,
                    _ => {}
                },
                ComponentValue::SimpleBlock(block) => {
                    stack.push((&block.value, false));
                }
                ComponentValue::Function(func) => {
                    stack.push((&func.value, false));
                }
            }
        }
    }
    true
}
