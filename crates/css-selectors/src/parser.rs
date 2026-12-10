//! W3C Selectors Level 4 Parser (`&str` and `&[css_syntax::ComponentValue]`).

use std::borrow::Cow;

use browser_abi::style::TextDirection;
use css_syntax::{
    AnPlusB, BlockKind, ComponentValue, HashFlag, NumericValue, Span, SpannedToken, TokenKind,
    TokenStream, parse_anb, parse_list_of_component_values, preprocess, serialize_component_values,
};

use crate::ast::{
    AttrCaseModifier, AttrMatcher, AttrOperator, AttributeSelector, Combinator, ComplexSelector,
    ComplexSelectorUnit, CompoundSelector, ForgivingSelectorItem, ForgivingSelectorList,
    NamespaceConstraint, PseudoClass, PseudoCompoundSelector, PseudoElement, QualifiedName,
    RelativeSelector, SelectorBloomHints, SelectorFlags, SelectorList, SubclassSelector,
    TypeSelector,
};
use crate::bloom::extract_bloom_hints;
use crate::specificity::{Specificity, compute_complex_specificity};
use crate::{NamespaceMap, SelectorParseError, SelectorParseErrorKind};

/// Contextual parsing constraints propagated into nested functional pseudo-classes.
#[derive(Clone, Copy, Debug, Default)]
struct ParseFlags {
    allow_pseudo_elements: bool,
    compound_only: bool,
    in_has: bool,
    after_pseudo_element: bool,
    after_part: bool,
}

impl ParseFlags {
    const fn top_level() -> Self {
        Self {
            allow_pseudo_elements: true,
            compound_only: false,
            in_has: false,
            after_pseudo_element: false,
            after_part: false,
        }
    }
}

/// Parses a CSS `<selector-list>` using an empty `NamespaceMap`.
pub fn parse_selector_list(input: &str) -> Result<SelectorList, SelectorParseError> {
    parse_selector_list_with_namespaces(input, &NamespaceMap::default())
}

/// Parses a CSS `<selector-list>` with declared `@namespace` bindings.
pub fn parse_selector_list_with_namespaces(
    input: &str,
    namespaces: &NamespaceMap,
) -> Result<SelectorList, SelectorParseError> {
    let prep = preprocess(input);
    let cvs = parse_list_of_component_values(prep.as_ref());
    parse_cv_selector_list(
        &cvs,
        Some(prep.as_ref()),
        namespaces,
        ParseFlags::top_level(),
    )
}

/// Parses a CSS `<selector-list>` from `css_syntax::ComponentValue`s (e.g. `QualifiedRule::prelude`).
pub fn parse_selector_from_component_values(
    values: &[ComponentValue<'_>],
) -> Result<SelectorList, SelectorParseError> {
    parse_selector_from_component_values_with_namespaces(values, &NamespaceMap::default())
}

/// Parses a CSS `<selector-list>` from `ComponentValue`s with declared `@namespace` bindings.
pub fn parse_selector_from_component_values_with_namespaces(
    values: &[ComponentValue<'_>],
    namespaces: &NamespaceMap,
) -> Result<SelectorList, SelectorParseError> {
    parse_cv_selector_list(values, None, namespaces, ParseFlags::top_level())
}

/// Parses a CSS `<relative-selector-list>` (as used inside `:has(...)`).
pub fn parse_relative_selector_list(
    input: &str,
) -> Result<Vec<RelativeSelector>, SelectorParseError> {
    parse_relative_selector_list_with_namespaces(input, &NamespaceMap::default())
}

/// Parses a CSS `<relative-selector-list>` with declared `@namespace` bindings.
pub fn parse_relative_selector_list_with_namespaces(
    input: &str,
    namespaces: &NamespaceMap,
) -> Result<Vec<RelativeSelector>, SelectorParseError> {
    let prep = preprocess(input);
    let cvs = parse_list_of_component_values(prep.as_ref());
    let flags = ParseFlags {
        allow_pseudo_elements: false,
        compound_only: false,
        in_has: true,
        after_pseudo_element: false,
        after_part: false,
    };
    parse_cv_relative_selector_list(&cvs, Some(prep.as_ref()), namespaces, flags)
}

/// Parses a `<forgiving-selector-list>` (as used inside `:is(...)` and `:where(...)`).
pub fn parse_forgiving_selector_list(
    input: &str,
) -> Result<ForgivingSelectorList, SelectorParseError> {
    parse_forgiving_selector_list_with_namespaces(input, &NamespaceMap::default())
}

/// Parses a `<forgiving-selector-list>` with declared `@namespace` bindings.
pub fn parse_forgiving_selector_list_with_namespaces(
    input: &str,
    namespaces: &NamespaceMap,
) -> Result<ForgivingSelectorList, SelectorParseError> {
    let prep = preprocess(input);
    let cvs = parse_list_of_component_values(prep.as_ref());
    let flags = ParseFlags {
        allow_pseudo_elements: false,
        compound_only: false,
        in_has: false,
        after_pseudo_element: false,
        after_part: false,
    };
    parse_cv_forgiving_selector_list(&cvs, Some(prep.as_ref()), namespaces, flags)
}

// ---------------------------------------------------------------------------
// ComponentValue Slice Cursor & <any-value> Token Validation
// ---------------------------------------------------------------------------

fn first_invalid_any_value_token(values: &[ComponentValue<'_>]) -> Option<Span> {
    let mut stack: Vec<&[ComponentValue<'_>]> = vec![values];
    while let Some(slice) = stack.pop() {
        for cv in slice {
            match cv {
                ComponentValue::PreservedToken(tok) => match tok.kind {
                    TokenKind::BadString
                    | TokenKind::BadUrl
                    | TokenKind::CloseParen
                    | TokenKind::CloseSquare
                    | TokenKind::CloseCurly => return Some(tok.span),
                    _ => {}
                },
                ComponentValue::SimpleBlock(b) => stack.push(&b.value),
                ComponentValue::Function(f) => stack.push(&f.value),
            }
        }
    }
    None
}

fn split_top_level_commas<'a, 'b>(
    values: &'b [ComponentValue<'a>],
) -> Vec<&'b [ComponentValue<'a>]> {
    let mut items = Vec::new();
    let mut start = 0;
    for (idx, cv) in values.iter().enumerate() {
        if matches!(
            cv,
            ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Comma,
                ..
            })
        ) {
            items.push(&values[start..idx]);
            start = idx + 1;
        }
    }
    items.push(&values[start..]);
    items
}

fn trim_whitespace<'a, 'b>(slice: &'b [ComponentValue<'a>]) -> &'b [ComponentValue<'a>] {
    let mut start = 0;
    let mut end = slice.len();
    while start < end && is_whitespace_cv(&slice[start]) {
        start += 1;
    }
    while end > start && is_whitespace_cv(&slice[end - 1]) {
        end -= 1;
    }
    &slice[start..end]
}

#[inline]
fn is_whitespace_cv(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Whitespace,
            ..
        })
    )
}

fn span_of_slice(slice: &[ComponentValue<'_>]) -> Span {
    match (slice.first(), slice.last()) {
        (Some(a), Some(b)) => a.span().merge(b.span()),
        _ => Span::empty(0),
    }
}

fn extract_raw_trimmed(slice: &[ComponentValue<'_>], source: Option<&str>) -> String {
    let trimmed = trim_whitespace(slice);
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(src) = source
        && let (Some(first), Some(last)) = (trimmed.first(), trimmed.last())
    {
        let start = first.span().start as usize;
        let end = last.span().end as usize;
        if start <= end
            && end <= src.len()
            && src.is_char_boundary(start)
            && src.is_char_boundary(end)
        {
            return src[start..end].to_string();
        }
    }
    serialize_component_values(trimmed)
}

struct Cursor<'a, 'b> {
    slice: &'b [ComponentValue<'a>],
    pos: usize,
    source: Option<&'b str>,
}

impl<'a, 'b> Cursor<'a, 'b> {
    fn new(slice: &'b [ComponentValue<'a>], source: Option<&'b str>) -> Self {
        Self {
            slice,
            pos: 0,
            source,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.slice.len()
    }

    #[inline]
    fn peek(&self) -> Option<&'b ComponentValue<'a>> {
        self.slice.get(self.pos)
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<&'b ComponentValue<'a>> {
        self.slice.get(self.pos + offset)
    }

    #[inline]
    fn next_span(&self) -> Span {
        self.slice
            .get(self.pos)
            .map_or_else(|| Span::empty(0), ComponentValue::span)
    }

    #[inline]
    fn bump(&mut self) -> Option<&'b ComponentValue<'a>> {
        let cv = self.slice.get(self.pos)?;
        self.pos += 1;
        Some(cv)
    }

    fn skip_whitespace(&mut self) -> bool {
        let mut skipped = false;
        while let Some(cv) = self.peek() {
            if is_whitespace_cv(cv) {
                self.pos += 1;
                skipped = true;
            } else {
                break;
            }
        }
        skipped
    }
}

// ---------------------------------------------------------------------------
// List & Complex Selector Parsing
// ---------------------------------------------------------------------------

fn parse_cv_selector_list(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<SelectorList, SelectorParseError> {
    if let Some(span) = first_invalid_any_value_token(values) {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidSyntaxToken,
            span,
        ));
    }
    let trimmed = trim_whitespace(values);
    if trimmed.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            span_of_slice(values),
        ));
    }
    let parts = split_top_level_commas(values);
    let mut selectors = Vec::with_capacity(parts.len());
    for part in parts {
        let item = trim_whitespace(part);
        if item.is_empty() {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::EmptySelector,
                span_of_slice(part),
            ));
        }
        let complex = parse_cv_complex_selector(item, source, namespaces, flags)?;
        selectors.push(complex);
    }
    Ok(SelectorList { selectors })
}

fn parse_cv_forgiving_selector_list(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<ForgivingSelectorList, SelectorParseError> {
    if let Some(span) = first_invalid_any_value_token(values) {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidSyntaxToken,
            span,
        ));
    }
    let trimmed = trim_whitespace(values);
    if trimmed.is_empty() {
        // Empty `:is()` / `:where()` is valid with 0 items.
        return Ok(ForgivingSelectorList { items: Vec::new() });
    }
    let parts = split_top_level_commas(values);
    let mut items = Vec::with_capacity(parts.len());
    for part in parts {
        let item_slice = trim_whitespace(part);
        if item_slice.is_empty() {
            items.push(ForgivingSelectorItem::Invalid(String::new()));
            continue;
        }
        match parse_cv_complex_selector(item_slice, source, namespaces, flags) {
            Ok(cs) => items.push(ForgivingSelectorItem::Valid(cs)),
            Err(_) => {
                items.push(ForgivingSelectorItem::Invalid(extract_raw_trimmed(
                    item_slice, source,
                )));
            }
        }
    }
    Ok(ForgivingSelectorList { items })
}

fn parse_cv_relative_selector_list(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<Vec<RelativeSelector>, SelectorParseError> {
    if let Some(span) = first_invalid_any_value_token(values) {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidSyntaxToken,
            span,
        ));
    }
    let trimmed = trim_whitespace(values);
    if trimmed.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            span_of_slice(values),
        ));
    }
    let parts = split_top_level_commas(values);
    let mut rels = Vec::with_capacity(parts.len());
    for part in parts {
        let item = trim_whitespace(part);
        if item.is_empty() {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::EmptySelector,
                span_of_slice(part),
            ));
        }
        let mut cursor = Cursor::new(item, source);
        let leading_comb = match cursor.peek() {
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Delim(c @ ('>' | '+' | '~')),
                ..
            })) => {
                let comb = match c {
                    '>' => Combinator::Child,
                    '+' => Combinator::NextSibling,
                    '~' => Combinator::SubsequentSibling,
                    _ => unreachable!(),
                };
                cursor.bump();
                cursor.skip_whitespace();
                Some(comb)
            }
            _ => None,
        };
        if cursor.is_eof() {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::EmptySelector,
                cursor.next_span(),
            ));
        }
        let rest = &item[cursor.pos..];
        let complex = parse_cv_complex_selector(rest, source, namespaces, flags)?;
        rels.push(RelativeSelector {
            combinator: leading_comb,
            selector: complex,
        });
    }
    Ok(rels)
}

fn parse_cv_complex_selector(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<ComplexSelector, SelectorParseError> {
    let mut cursor = Cursor::new(values, source);
    cursor.skip_whitespace();
    if cursor.is_eof() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            cursor.next_span(),
        ));
    }

    let mut units = Vec::new();
    let mut combinators = Vec::new();

    let first_unit = parse_complex_selector_unit(&mut cursor, namespaces, flags)?;
    units.push(first_unit);

    loop {
        let saw_ws = cursor.skip_whitespace();
        if cursor.is_eof() {
            break;
        }
        if flags.compound_only {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidCombinator,
                cursor.next_span(),
            ));
        }

        // Pseudo-elements are only allowed in the LAST unit of a complex selector.
        if let Some(last) = units.last()
            && !last.pseudo_compounds.is_empty()
        {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidPseudoElementPosition,
                cursor.next_span(),
            ));
        }

        let comb = if let Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim(c @ ('>' | '+' | '~')),
            ..
        })) = cursor.peek()
        {
            let comb = match c {
                '>' => Combinator::Child,
                '+' => Combinator::NextSibling,
                '~' => Combinator::SubsequentSibling,
                _ => unreachable!(),
            };
            cursor.bump();
            cursor.skip_whitespace();
            comb
        } else if saw_ws {
            Combinator::Descendant
        } else {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::UnexpectedToken,
                cursor.next_span(),
            ));
        };

        if cursor.is_eof() {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidCombinator,
                cursor.next_span(),
            ));
        }
        // Reject consecutive combinators like `> +`.
        if matches!(
            cursor.peek(),
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Delim('>' | '+' | '~'),
                ..
            }))
        ) {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidCombinator,
                cursor.next_span(),
            ));
        }

        combinators.push(comb);
        let next_unit = parse_complex_selector_unit(&mut cursor, namespaces, flags)?;
        units.push(next_unit);
    }

    if flags.compound_only
        && let Some(first) = units.first()
        && !first.pseudo_compounds.is_empty()
    {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidPseudoElementPosition,
            Span::empty(0),
        ));
    }

    Ok(build_complex_selector(units, combinators))
}

fn parse_cv_compound_only(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<CompoundSelector, SelectorParseError> {
    let trimmed = trim_whitespace(values);
    if trimmed.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            span_of_slice(values),
        ));
    }
    let mut cursor = Cursor::new(trimmed, source);
    let mut unit = parse_complex_selector_unit(&mut cursor, namespaces, flags)?;
    cursor.skip_whitespace();
    if !cursor.is_eof() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedTrailingTokens,
            cursor.next_span(),
        ));
    }
    if !unit.pseudo_compounds.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidPseudoElementPosition,
            span_of_slice(trimmed),
        ));
    }
    Ok(std::mem::take(&mut unit.compound))
}

fn build_complex_selector(
    units: Vec<ComplexSelectorUnit>,
    combinators: Vec<Combinator>,
) -> ComplexSelector {
    let mut cs = ComplexSelector {
        units,
        combinators,
        specificity: Specificity::ZERO,
        flags: SelectorFlags::empty(),
        bloom_hints: SelectorBloomHints::default(),
    };
    cs.specificity = compute_complex_specificity(&cs);
    cs.flags = compute_selector_flags(&cs);
    cs.bloom_hints = extract_bloom_hints(&cs);
    cs
}

fn compute_selector_flags(cs: &ComplexSelector) -> SelectorFlags {
    let mut flags = SelectorFlags::empty();
    let mut pseudo_stack: Vec<&PseudoClass> = Vec::new();
    for unit in &cs.units {
        if !unit.pseudo_compounds.is_empty() {
            flags.insert(SelectorFlags::HAS_PSEUDO_ELEMENT);
        }
        for sub in &unit.compound.subclasses {
            if let SubclassSelector::PseudoClass(pc) = sub {
                pseudo_stack.push(pc);
            }
        }
        for pc_comp in &unit.pseudo_compounds {
            for p in &pc_comp.trailing_pseudo_classes {
                pseudo_stack.push(p);
            }
        }
    }

    let mut complex_stack: Vec<&ComplexSelector> = Vec::new();
    while !pseudo_stack.is_empty() || !complex_stack.is_empty() {
        while let Some(pc) = pseudo_stack.pop() {
            match pc {
                PseudoClass::Hover
                | PseudoClass::Focus
                | PseudoClass::FocusVisible
                | PseudoClass::FocusWithin
                | PseudoClass::Active
                | PseudoClass::Disabled
                | PseudoClass::Enabled
                | PseudoClass::Checked
                | PseudoClass::Link
                | PseudoClass::Target
                | PseudoClass::ReadOnly
                | PseudoClass::ReadWrite
                | PseudoClass::Required
                | PseudoClass::Optional
                | PseudoClass::Invalid
                | PseudoClass::Valid => flags.insert(SelectorFlags::USES_STATE_PSEUDO),
                PseudoClass::Visited | PseudoClass::AnyLink => {
                    flags.insert(SelectorFlags::USES_STATE_PSEUDO);
                    flags.insert(SelectorFlags::USES_VISITED);
                }
                PseudoClass::Scope => flags.insert(SelectorFlags::USES_SCOPE),
                PseudoClass::Root => {
                    flags.insert(SelectorFlags::USES_ROOT);
                    flags.insert(SelectorFlags::USES_STRUCTURAL_PSEUDO);
                }
                PseudoClass::Empty
                | PseudoClass::FirstChild
                | PseudoClass::LastChild
                | PseudoClass::OnlyChild
                | PseudoClass::FirstOfType
                | PseudoClass::LastOfType
                | PseudoClass::OnlyOfType
                | PseudoClass::NthOfType(_)
                | PseudoClass::NthLastOfType(_) => {
                    flags.insert(SelectorFlags::USES_STRUCTURAL_PSEUDO);
                }
                PseudoClass::NthChild { of_selector, .. }
                | PseudoClass::NthLastChild { of_selector, .. } => {
                    flags.insert(SelectorFlags::USES_STRUCTURAL_PSEUDO);
                    if let Some(list) = of_selector {
                        for s in &list.selectors {
                            complex_stack.push(s);
                        }
                    }
                }
                PseudoClass::Not(list) => {
                    for s in &list.selectors {
                        complex_stack.push(s);
                    }
                }
                PseudoClass::Is(flist) | PseudoClass::Where(flist) => {
                    flags.insert(SelectorFlags::USES_IS_OR_WHERE);
                    for it in &flist.items {
                        if let ForgivingSelectorItem::Valid(s) = it {
                            complex_stack.push(s);
                        }
                    }
                }
                PseudoClass::Has(rels) => {
                    flags.insert(SelectorFlags::USES_HAS);
                    for r in rels {
                        complex_stack.push(&r.selector);
                    }
                }
                PseudoClass::Host(Some(comp)) => {
                    for sub in &comp.subclasses {
                        if let SubclassSelector::PseudoClass(p) = sub {
                            pseudo_stack.push(p);
                        }
                    }
                }
                PseudoClass::Host(None)
                | PseudoClass::Dir(_)
                | PseudoClass::Lang(_)
                | PseudoClass::Defined
                | PseudoClass::Open => {}
            }
        }
        if let Some(sub_cs) = complex_stack.pop() {
            for u in &sub_cs.units {
                for sub in &u.compound.subclasses {
                    if let SubclassSelector::PseudoClass(p) = sub {
                        pseudo_stack.push(p);
                    }
                }
                for pc_comp in &u.pseudo_compounds {
                    for p in &pc_comp.trailing_pseudo_classes {
                        pseudo_stack.push(p);
                    }
                }
            }
        }
    }
    flags
}

// ---------------------------------------------------------------------------
// Compound & Pseudo-Compound Parsing
// ---------------------------------------------------------------------------

fn parse_complex_selector_unit(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<ComplexSelectorUnit, SelectorParseError> {
    let mut compound = CompoundSelector::default();
    let mut pseudo_compounds: Vec<PseudoCompoundSelector> = Vec::new();
    let mut any_parsed = false;

    // Optional leading `<type-selector>` (forbidden after pseudo-element / part).
    if !flags.after_pseudo_element
        && let Some(ts) = try_parse_type_selector(cursor, namespaces)?
    {
        compound.type_selector = Some(ts);
        any_parsed = true;
    }

    // Zero or more `<subclass-selector>` before any `<pseudo-element-selector>`.
    while let Some(cv) = cursor.peek() {
        if is_whitespace_cv(cv) {
            break;
        }
        if is_combinator_cv(cv) {
            break;
        }

        // Check for `<pseudo-element-selector>` (`::...` or legacy `:before`/etc.).
        if is_pseudo_element_start(cursor) {
            if !flags.allow_pseudo_elements {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::DisallowedPseudoElementInLogicalPseudo,
                    cursor.next_span(),
                ));
            }
            let pe = parse_pseudo_element(cursor)?;
            any_parsed = true;
            let mut trailing = Vec::new();
            let is_part = matches!(pe, PseudoElement::Part(_));
            let trailing_flags = ParseFlags {
                allow_pseudo_elements: is_part,
                compound_only: flags.compound_only,
                in_has: flags.in_has,
                after_pseudo_element: true,
                after_part: is_part,
            };
            // Parse trailing pseudo-classes (and for `::part()`, potentially tree-abiding pseudo-elements).
            pseudo_compounds.push(PseudoCompoundSelector {
                pseudo_element: pe,
                trailing_pseudo_classes: Vec::new(),
            });
            parse_trailing_after_pseudo_element(
                cursor,
                namespaces,
                trailing_flags,
                &mut trailing,
                &mut pseudo_compounds,
            )?;
            if let Some(first_pc) = pseudo_compounds.first_mut()
                && !trailing.is_empty()
            {
                // `trailing` holds pseudo-classes belonging to the pseudo-compound that preceded any chained pseudo-element.
                // Note `parse_trailing_after_pseudo_element` appends directly to the active `pseudo_compounds.last_mut()`.
                let _ = first_pc;
            }
            break;
        }

        // Otherwise must be a `<subclass-selector>`.
        if let Some(sub) = try_parse_subclass_selector(cursor, namespaces, flags)? {
            compound.subclasses.push(sub);
            any_parsed = true;
        } else {
            break;
        }
    }

    if !any_parsed {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedToken,
            cursor.next_span(),
        ));
    }

    // Ensure no unparsed junk immediately follows without whitespace/combinator.
    if let Some(cv) = cursor.peek()
        && !is_whitespace_cv(cv)
        && !is_combinator_cv(cv)
    {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedToken,
            cv.span(),
        ));
    }

    Ok(ComplexSelectorUnit {
        compound,
        pseudo_compounds,
    })
}

fn parse_trailing_after_pseudo_element(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
    mut flags: ParseFlags,
    _unused: &mut Vec<PseudoClass>,
    pseudo_compounds: &mut Vec<PseudoCompoundSelector>,
) -> Result<(), SelectorParseError> {
    while let Some(cv) = cursor.peek() {
        if is_whitespace_cv(cv) || is_combinator_cv(cv) {
            break;
        }
        if is_pseudo_element_start(cursor) {
            if !flags.after_part {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::InvalidPseudoElementPosition,
                    cursor.next_span(),
                ));
            }
            let pe = parse_pseudo_element(cursor)?;
            if !pe.is_tree_abiding() {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::InvalidPseudoElementPosition,
                    cursor.next_span(),
                ));
            }
            pseudo_compounds.push(PseudoCompoundSelector {
                pseudo_element: pe,
                trailing_pseudo_classes: Vec::new(),
            });
            flags.after_part = false;
            flags.allow_pseudo_elements = false;
            continue;
        }
        if matches!(
            cv,
            ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Colon,
                ..
            })
        ) {
            let pc = parse_pseudo_class(cursor, namespaces, flags)?;
            if let Some(last) = pseudo_compounds.last_mut() {
                last.trailing_pseudo_classes.push(pc);
            }
        } else {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::UnexpectedToken,
                cv.span(),
            ));
        }
    }
    Ok(())
}

#[inline]
fn is_combinator_cv(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('>' | '+' | '~'),
            ..
        })
    )
}

fn try_parse_type_selector(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
) -> Result<Option<TypeSelector>, SelectorParseError> {
    match cursor.peek() {
        // `ident | ...` or `ident`
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(ident),
            ..
        })) => {
            if is_pipe_at(cursor.peek_at(1)) {
                let prefix = ident.as_ref().to_string();
                let pipe_span = cursor
                    .peek_at(1)
                    .map_or_else(|| Span::empty(0), ComponentValue::span);
                let Some(uri) = namespaces.resolve_prefix(&prefix) else {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidNamespacePrefix,
                        pipe_span,
                    ));
                };
                let uri = uri.to_string();
                cursor.bump();
                cursor.bump();
                parse_type_after_pipe(cursor, NamespaceConstraint::Specific { prefix, uri })
                    .map(Some)
            } else {
                let local_name = ident.as_ref().to_string();
                cursor.bump();
                Ok(Some(TypeSelector::Tag(QualifiedName {
                    namespace: NamespaceConstraint::Default,
                    local_name,
                })))
            }
        }
        // `* | ...` or `*`
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('*'),
            ..
        })) => {
            if is_pipe_at(cursor.peek_at(1)) {
                cursor.bump();
                cursor.bump();
                parse_type_after_pipe(cursor, NamespaceConstraint::Any).map(Some)
            } else {
                cursor.bump();
                Ok(Some(TypeSelector::Universal(NamespaceConstraint::Default)))
            }
        }
        // `| ...`
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('|'),
            ..
        })) => {
            cursor.bump();
            parse_type_after_pipe(cursor, NamespaceConstraint::None).map(Some)
        }
        _ => Ok(None),
    }
}

#[inline]
fn is_pipe_at(cv: Option<&ComponentValue<'_>>) -> bool {
    matches!(
        cv,
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('|'),
            ..
        }))
    )
}

fn parse_type_after_pipe(
    cursor: &mut Cursor<'_, '_>,
    ns: NamespaceConstraint,
) -> Result<TypeSelector, SelectorParseError> {
    match cursor.peek() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(local),
            ..
        })) => {
            let local_name = local.as_ref().to_string();
            cursor.bump();
            Ok(TypeSelector::Tag(QualifiedName {
                namespace: ns,
                local_name,
            }))
        }
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('*'),
            ..
        })) => {
            cursor.bump();
            Ok(TypeSelector::Universal(ns))
        }
        _ => Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedToken,
            cursor.next_span(),
        )),
    }
}

fn try_parse_subclass_selector(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<Option<SubclassSelector>, SelectorParseError> {
    match cursor.peek() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Hash { value, flag },
            span,
        })) => {
            if flags.after_pseudo_element {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    *span,
                ));
            }
            if *flag != HashFlag::Id {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    *span,
                ));
            }
            let id = value.as_ref().to_string();
            cursor.bump();
            Ok(Some(SubclassSelector::Id(id)))
        }
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('.'),
            span,
        })) => {
            if flags.after_pseudo_element {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    *span,
                ));
            }
            cursor.bump();
            match cursor.peek() {
                Some(ComponentValue::PreservedToken(SpannedToken {
                    kind: TokenKind::Ident(cls),
                    ..
                })) => {
                    let class_name = cls.as_ref().to_string();
                    cursor.bump();
                    Ok(Some(SubclassSelector::Class(class_name)))
                }
                _ => Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    *span,
                )),
            }
        }
        Some(ComponentValue::SimpleBlock(block)) if block.kind == BlockKind::Square => {
            if flags.after_pseudo_element {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    block.span,
                ));
            }
            let attr = parse_attribute_selector(&block.value, namespaces, block.span)?;
            cursor.bump();
            Ok(Some(SubclassSelector::Attribute(attr)))
        }
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Colon,
            ..
        })) => {
            let pc = parse_pseudo_class(cursor, namespaces, flags)?;
            Ok(Some(SubclassSelector::PseudoClass(pc)))
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Attribute Selector Parsing
// ---------------------------------------------------------------------------

fn parse_attribute_selector(
    values: &[ComponentValue<'_>],
    namespaces: &NamespaceMap,
    block_span: Span,
) -> Result<AttributeSelector, SelectorParseError> {
    let mut cursor = Cursor::new(values, None);
    cursor.skip_whitespace();

    let name = parse_attr_wq_name(&mut cursor, namespaces, block_span)?;
    cursor.skip_whitespace();

    if cursor.is_eof() {
        return Ok(AttributeSelector {
            name,
            matcher: None,
        });
    }

    let op = parse_attr_operator(&mut cursor, block_span)?;
    cursor.skip_whitespace();

    let value = match cursor.bump() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::String(s) | TokenKind::Ident(s),
            ..
        })) => s.as_ref().to_string(),
        other => {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidAttributeSelector,
                other.map_or(block_span, ComponentValue::span),
            ));
        }
    };

    cursor.skip_whitespace();
    let case_modifier = if !cursor.is_eof() {
        let modif = match cursor.bump() {
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(m),
                span,
            })) => {
                if m.eq_ignore_ascii_case("i") {
                    AttrCaseModifier::AsciiCaseInsensitive
                } else if m.eq_ignore_ascii_case("s") {
                    AttrCaseModifier::CaseSensitive
                } else {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidAttributeSelector,
                        *span,
                    ));
                }
            }
            other => {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::InvalidAttributeSelector,
                    other.map_or(block_span, ComponentValue::span),
                ));
            }
        };
        cursor.skip_whitespace();
        if !cursor.is_eof() {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::InvalidAttributeSelector,
                cursor.next_span(),
            ));
        }
        Some(modif)
    } else {
        None
    };

    Ok(AttributeSelector {
        name,
        matcher: Some(AttrMatcher {
            op,
            value,
            case_modifier,
        }),
    })
}

#[inline]
fn is_eq_at(cv: Option<&ComponentValue<'_>>) -> bool {
    matches!(
        cv,
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('='),
            ..
        }))
    )
}

fn parse_attr_wq_name(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
    block_span: Span,
) -> Result<QualifiedName, SelectorParseError> {
    match cursor.peek() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(ident),
            ..
        })) => {
            if is_pipe_at(cursor.peek_at(1)) && !is_eq_at(cursor.peek_at(2)) {
                let prefix = ident.as_ref().to_string();
                let pipe_span = cursor.peek_at(1).map_or(block_span, ComponentValue::span);
                let Some(uri) = namespaces.resolve_prefix(&prefix) else {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidNamespacePrefix,
                        pipe_span,
                    ));
                };
                let uri = uri.to_string();
                cursor.bump();
                cursor.bump();
                parse_attr_local_name(
                    cursor,
                    NamespaceConstraint::Specific { prefix, uri },
                    block_span,
                )
            } else {
                let local_name = ident.as_ref().to_string();
                cursor.bump();
                Ok(QualifiedName {
                    namespace: NamespaceConstraint::None,
                    local_name,
                })
            }
        }
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('*'),
            ..
        })) if is_pipe_at(cursor.peek_at(1)) => {
            cursor.bump();
            cursor.bump();
            parse_attr_local_name(cursor, NamespaceConstraint::Any, block_span)
        }
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('|'),
            ..
        })) => {
            cursor.bump();
            parse_attr_local_name(cursor, NamespaceConstraint::None, block_span)
        }
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidAttributeSelector,
            other.map_or(block_span, ComponentValue::span),
        )),
    }
}

fn parse_attr_local_name(
    cursor: &mut Cursor<'_, '_>,
    ns: NamespaceConstraint,
    block_span: Span,
) -> Result<QualifiedName, SelectorParseError> {
    match cursor.bump() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(local),
            ..
        })) => Ok(QualifiedName {
            namespace: ns,
            local_name: local.as_ref().to_string(),
        }),
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidAttributeSelector,
            other.map_or(block_span, ComponentValue::span),
        )),
    }
}

fn parse_attr_operator(
    cursor: &mut Cursor<'_, '_>,
    block_span: Span,
) -> Result<AttrOperator, SelectorParseError> {
    match cursor.bump() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim('='),
            ..
        })) => Ok(AttrOperator::Equal),
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Delim(prefix @ ('~' | '|' | '^' | '$' | '*')),
            span,
        })) => {
            if matches!(
                cursor.peek(),
                Some(ComponentValue::PreservedToken(SpannedToken {
                    kind: TokenKind::Delim('='),
                    ..
                }))
            ) {
                cursor.bump();
                Ok(match prefix {
                    '~' => AttrOperator::Includes,
                    '|' => AttrOperator::DashMatch,
                    '^' => AttrOperator::Prefix,
                    '$' => AttrOperator::Suffix,
                    '*' => AttrOperator::Substring,
                    _ => unreachable!(),
                })
            } else {
                Err(SelectorParseError::new(
                    SelectorParseErrorKind::InvalidAttributeSelector,
                    *span,
                ))
            }
        }
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidAttributeSelector,
            other.map_or(block_span, ComponentValue::span),
        )),
    }
}

// ---------------------------------------------------------------------------
// Pseudo-Element & Pseudo-Class Parsing
// ---------------------------------------------------------------------------

fn is_pseudo_element_start(cursor: &Cursor<'_, '_>) -> bool {
    if !matches!(
        cursor.peek(),
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Colon,
            ..
        }))
    ) {
        return false;
    }
    match cursor.peek_at(1) {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Colon,
            ..
        })) => true,
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(s),
            ..
        })) => is_legacy_pseudo_element_name(s),
        _ => false,
    }
}

#[inline]
fn is_legacy_pseudo_element_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("before")
        || name.eq_ignore_ascii_case("after")
        || name.eq_ignore_ascii_case("first-line")
        || name.eq_ignore_ascii_case("first-letter")
}

fn parse_pseudo_element(cursor: &mut Cursor<'_, '_>) -> Result<PseudoElement, SelectorParseError> {
    let colon_span = cursor.next_span();
    cursor.bump(); // first ':'
    if matches!(
        cursor.peek(),
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Colon,
            ..
        }))
    ) {
        cursor.bump(); // second ':'
        match cursor.bump() {
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(name),
                span,
            })) => {
                if name.eq_ignore_ascii_case("before") {
                    Ok(PseudoElement::Before)
                } else if name.eq_ignore_ascii_case("after") {
                    Ok(PseudoElement::After)
                } else if name.eq_ignore_ascii_case("first-line") {
                    Ok(PseudoElement::FirstLine)
                } else if name.eq_ignore_ascii_case("first-letter") {
                    Ok(PseudoElement::FirstLetter)
                } else if name.eq_ignore_ascii_case("selection") {
                    Ok(PseudoElement::Selection)
                } else if name.eq_ignore_ascii_case("placeholder") {
                    Ok(PseudoElement::Placeholder)
                } else if name.eq_ignore_ascii_case("marker") {
                    Ok(PseudoElement::Marker)
                } else if name.eq_ignore_ascii_case("backdrop") {
                    Ok(PseudoElement::Backdrop)
                } else if name.eq_ignore_ascii_case("file-selector-button") {
                    Ok(PseudoElement::FileSelectorButton)
                } else {
                    Err(SelectorParseError::new(
                        SelectorParseErrorKind::UnknownPseudoElement,
                        *span,
                    ))
                }
            }
            Some(ComponentValue::Function(func)) => {
                if func.name.eq_ignore_ascii_case("part") {
                    let idents = parse_part_args(&func.value, func.span)?;
                    Ok(PseudoElement::Part(idents))
                } else {
                    Err(SelectorParseError::new(
                        SelectorParseErrorKind::UnknownPseudoElement,
                        func.span,
                    ))
                }
            }
            other => Err(SelectorParseError::new(
                SelectorParseErrorKind::UnknownPseudoElement,
                other.map_or(colon_span, ComponentValue::span),
            )),
        }
    } else {
        // Legacy single-colon pseudo-element (`:before`, `:after`, `:first-line`, `:first-letter`).
        match cursor.bump() {
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(name),
                ..
            })) if name.eq_ignore_ascii_case("before") => Ok(PseudoElement::Before),
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(name),
                ..
            })) if name.eq_ignore_ascii_case("after") => Ok(PseudoElement::After),
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(name),
                ..
            })) if name.eq_ignore_ascii_case("first-line") => Ok(PseudoElement::FirstLine),
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(name),
                ..
            })) if name.eq_ignore_ascii_case("first-letter") => Ok(PseudoElement::FirstLetter),
            other => Err(SelectorParseError::new(
                SelectorParseErrorKind::UnknownPseudoElement,
                other.map_or(colon_span, ComponentValue::span),
            )),
        }
    }
}

fn parse_part_args(
    values: &[ComponentValue<'_>],
    func_span: Span,
) -> Result<Vec<String>, SelectorParseError> {
    let mut idents = Vec::new();
    let mut cur = Cursor::new(values, None);
    cur.skip_whitespace();
    while !cur.is_eof() {
        match cur.bump() {
            Some(ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(id),
                ..
            })) => {
                idents.push(id.as_ref().to_string());
                cur.skip_whitespace();
            }
            other => {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    other.map_or(func_span, ComponentValue::span),
                ));
            }
        }
    }
    if idents.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            func_span,
        ));
    }
    Ok(idents)
}

fn parse_pseudo_class(
    cursor: &mut Cursor<'_, '_>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
) -> Result<PseudoClass, SelectorParseError> {
    let colon_span = cursor.next_span();
    cursor.bump(); // consume ':'
    match cursor.bump() {
        Some(ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(name),
            span,
        })) => {
            let pc = match_simple_pseudo_class(name).ok_or_else(|| {
                SelectorParseError::new(SelectorParseErrorKind::UnknownPseudoClass, *span)
            })?;
            if !is_pseudo_allowed_in_context(&pc, flags) {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::InvalidPseudoElementPosition,
                    *span,
                ));
            }
            Ok(pc)
        }
        Some(ComponentValue::Function(func)) => {
            let name = func.name.as_ref();
            if name.eq_ignore_ascii_case("not") {
                if flags.after_pseudo_element && !flags.after_part {
                    // Logical pseudos after `::before` etc. may only contain user-action pseudos;
                    // handled recursively via `flags`.
                }
                let inner_flags = ParseFlags {
                    allow_pseudo_elements: false,
                    compound_only: flags.compound_only,
                    in_has: flags.in_has,
                    after_pseudo_element: flags.after_pseudo_element,
                    after_part: flags.after_part,
                };
                let list =
                    parse_cv_selector_list(&func.value, cursor.source, namespaces, inner_flags)?;
                Ok(PseudoClass::Not(list))
            } else if name.eq_ignore_ascii_case("is")
                || name.eq_ignore_ascii_case("matches")
                || name.eq_ignore_ascii_case("where")
            {
                let inner_flags = ParseFlags {
                    allow_pseudo_elements: false,
                    compound_only: flags.compound_only,
                    in_has: flags.in_has,
                    after_pseudo_element: flags.after_pseudo_element,
                    after_part: flags.after_part,
                };
                let flist = parse_cv_forgiving_selector_list(
                    &func.value,
                    cursor.source,
                    namespaces,
                    inner_flags,
                )?;
                if name.eq_ignore_ascii_case("where") {
                    Ok(PseudoClass::Where(flist))
                } else {
                    Ok(PseudoClass::Is(flist))
                }
            } else if name.eq_ignore_ascii_case("has") {
                if flags.in_has {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::DisallowedNestedHas,
                        func.span,
                    ));
                }
                if flags.after_pseudo_element {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let inner_flags = ParseFlags {
                    allow_pseudo_elements: false,
                    compound_only: false,
                    in_has: true,
                    after_pseudo_element: false,
                    after_part: false,
                };
                let rels = parse_cv_relative_selector_list(
                    &func.value,
                    cursor.source,
                    namespaces,
                    inner_flags,
                )?;
                Ok(PseudoClass::Has(rels))
            } else if name.eq_ignore_ascii_case("nth-child")
                || name.eq_ignore_ascii_case("nth-last-child")
            {
                if flags.after_pseudo_element {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let (anb, of_selector) =
                    parse_nth_child_args(&func.value, cursor.source, namespaces, flags, true)?;
                if name.eq_ignore_ascii_case("nth-child") {
                    Ok(PseudoClass::NthChild { anb, of_selector })
                } else {
                    Ok(PseudoClass::NthLastChild { anb, of_selector })
                }
            } else if name.eq_ignore_ascii_case("nth-of-type")
                || name.eq_ignore_ascii_case("nth-last-of-type")
            {
                if flags.after_pseudo_element {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let (anb, _) =
                    parse_nth_child_args(&func.value, cursor.source, namespaces, flags, false)?;
                if name.eq_ignore_ascii_case("nth-of-type") {
                    Ok(PseudoClass::NthOfType(anb))
                } else {
                    Ok(PseudoClass::NthLastOfType(anb))
                }
            } else if name.eq_ignore_ascii_case("host") {
                if flags.after_pseudo_element {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let inner_flags = ParseFlags {
                    allow_pseudo_elements: false,
                    compound_only: true,
                    in_has: flags.in_has,
                    after_pseudo_element: false,
                    after_part: false,
                };
                let comp =
                    parse_cv_compound_only(&func.value, cursor.source, namespaces, inner_flags)?;
                Ok(PseudoClass::Host(Some(Box::new(comp))))
            } else if name.eq_ignore_ascii_case("dir") {
                if flags.after_pseudo_element && !flags.after_part {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let dir = parse_dir_args(&func.value, func.span)?;
                Ok(PseudoClass::Dir(dir))
            } else if name.eq_ignore_ascii_case("lang") {
                if flags.after_pseudo_element && !flags.after_part {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::InvalidPseudoElementPosition,
                        func.span,
                    ));
                }
                let langs = parse_lang_args(&func.value, func.span)?;
                Ok(PseudoClass::Lang(langs))
            } else {
                Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnknownPseudoClass,
                    func.span,
                ))
            }
        }
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::UnknownPseudoClass,
            other.map_or(colon_span, ComponentValue::span),
        )),
    }
}

fn match_simple_pseudo_class(name: &str) -> Option<PseudoClass> {
    if name.eq_ignore_ascii_case("hover") {
        Some(PseudoClass::Hover)
    } else if name.eq_ignore_ascii_case("focus") {
        Some(PseudoClass::Focus)
    } else if name.eq_ignore_ascii_case("focus-visible") {
        Some(PseudoClass::FocusVisible)
    } else if name.eq_ignore_ascii_case("focus-within") {
        Some(PseudoClass::FocusWithin)
    } else if name.eq_ignore_ascii_case("active") {
        Some(PseudoClass::Active)
    } else if name.eq_ignore_ascii_case("disabled") {
        Some(PseudoClass::Disabled)
    } else if name.eq_ignore_ascii_case("enabled") {
        Some(PseudoClass::Enabled)
    } else if name.eq_ignore_ascii_case("checked") {
        Some(PseudoClass::Checked)
    } else if name.eq_ignore_ascii_case("link") {
        Some(PseudoClass::Link)
    } else if name.eq_ignore_ascii_case("visited") {
        Some(PseudoClass::Visited)
    } else if name.eq_ignore_ascii_case("any-link") {
        Some(PseudoClass::AnyLink)
    } else if name.eq_ignore_ascii_case("target") {
        Some(PseudoClass::Target)
    } else if name.eq_ignore_ascii_case("read-only") {
        Some(PseudoClass::ReadOnly)
    } else if name.eq_ignore_ascii_case("read-write") {
        Some(PseudoClass::ReadWrite)
    } else if name.eq_ignore_ascii_case("required") {
        Some(PseudoClass::Required)
    } else if name.eq_ignore_ascii_case("optional") {
        Some(PseudoClass::Optional)
    } else if name.eq_ignore_ascii_case("invalid") {
        Some(PseudoClass::Invalid)
    } else if name.eq_ignore_ascii_case("valid") {
        Some(PseudoClass::Valid)
    } else if name.eq_ignore_ascii_case("scope") {
        Some(PseudoClass::Scope)
    } else if name.eq_ignore_ascii_case("root") {
        Some(PseudoClass::Root)
    } else if name.eq_ignore_ascii_case("empty") {
        Some(PseudoClass::Empty)
    } else if name.eq_ignore_ascii_case("first-child") {
        Some(PseudoClass::FirstChild)
    } else if name.eq_ignore_ascii_case("last-child") {
        Some(PseudoClass::LastChild)
    } else if name.eq_ignore_ascii_case("only-child") {
        Some(PseudoClass::OnlyChild)
    } else if name.eq_ignore_ascii_case("first-of-type") {
        Some(PseudoClass::FirstOfType)
    } else if name.eq_ignore_ascii_case("last-of-type") {
        Some(PseudoClass::LastOfType)
    } else if name.eq_ignore_ascii_case("only-of-type") {
        Some(PseudoClass::OnlyOfType)
    } else if name.eq_ignore_ascii_case("host") {
        Some(PseudoClass::Host(None))
    } else if name.eq_ignore_ascii_case("defined") {
        Some(PseudoClass::Defined)
    } else if name.eq_ignore_ascii_case("open") {
        Some(PseudoClass::Open)
    } else {
        None
    }
}

fn is_pseudo_allowed_in_context(pc: &PseudoClass, flags: ParseFlags) -> bool {
    if !flags.after_pseudo_element {
        return true;
    }
    let is_user_action = matches!(
        pc,
        PseudoClass::Hover
            | PseudoClass::Active
            | PseudoClass::Focus
            | PseudoClass::FocusVisible
            | PseudoClass::FocusWithin
    );
    if !flags.after_part {
        return is_user_action;
    }
    is_user_action
        || matches!(
            pc,
            PseudoClass::Disabled
                | PseudoClass::Enabled
                | PseudoClass::Checked
                | PseudoClass::Link
                | PseudoClass::Visited
                | PseudoClass::AnyLink
                | PseudoClass::Target
                | PseudoClass::ReadOnly
                | PseudoClass::ReadWrite
                | PseudoClass::Required
                | PseudoClass::Optional
                | PseudoClass::Invalid
                | PseudoClass::Valid
                | PseudoClass::Defined
                | PseudoClass::Open
        )
}

fn parse_nth_child_args(
    values: &[ComponentValue<'_>],
    source: Option<&str>,
    namespaces: &NamespaceMap,
    flags: ParseFlags,
    allow_of: bool,
) -> Result<(AnPlusB, Option<Box<SelectorList>>), SelectorParseError> {
    let mut leading_tokens: Vec<SpannedToken<'static>> = Vec::new();
    for cv in values {
        match cv {
            ComponentValue::PreservedToken(tok) => {
                leading_tokens.push(tok.clone().into_owned());
            }
            ComponentValue::SimpleBlock(_) | ComponentValue::Function(_) => break,
        }
    }

    let (anb, consumed) = parse_anb_with_i32_clamp(&leading_tokens).ok_or_else(|| {
        SelectorParseError::new(
            SelectorParseErrorKind::InvalidAnPlusB,
            span_of_slice(values),
        )
    })?;

    let mut pos = consumed;
    while pos < values.len() && is_whitespace_cv(&values[pos]) {
        pos += 1;
    }

    if pos == values.len() {
        return Ok((anb, None));
    }

    if !allow_of {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidAnPlusB,
            values[pos].span(),
        ));
    }

    match &values[pos] {
        ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(kw),
            ..
        }) if kw.eq_ignore_ascii_case("of") => {
            pos += 1;
            let rest = &values[pos..];
            let of_flags = ParseFlags {
                allow_pseudo_elements: false,
                compound_only: false,
                in_has: flags.in_has,
                after_pseudo_element: false,
                after_part: false,
            };
            let list = parse_cv_selector_list(rest, source, namespaces, of_flags)?;
            Ok((anb, Some(Box::new(list))))
        }
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::InvalidAnPlusB,
            other.span(),
        )),
    }
}

/// Calls `css_syntax::parse_anb`, with W3C Selectors 4 / CSS Syntax 3 `i32` clamping fallback
/// for integer literals whose magnitude exceeds `i32::MAX` (e.g. `99999999999999999999`,
/// `-2147483648`).
fn parse_anb_with_i32_clamp(tokens: &[SpannedToken<'static>]) -> Option<(AnPlusB, usize)> {
    let mut stream = TokenStream::from_tokens(tokens.to_vec());
    if let Some(anb) = parse_anb(&mut stream) {
        return Some((anb, stream.index()));
    }

    // Handle `An - 2147483648` where `2147483648` is signless after `Delim('-')`,
    // or `Dimension(a, "n-2147483648")` / `Ident("n-2147483648")`,
    // which clamps to `+2147483647` above (`checked_neg()` = `-2147483647`), whereas
    // `3n-2147483648` needs exact `b = i32::MIN`.
    if let Some(res) = parse_anb_negative_i32_min(tokens) {
        return Some(res);
    }

    // Clamp overflowing integer literals in `NumericValue` tokens and retry via `css_syntax::parse_anb`.
    let clamped_tokens: Vec<SpannedToken<'static>> = tokens
        .iter()
        .map(|tok| {
            let new_kind = match &tok.kind {
                TokenKind::Number(num) if num.is_integer => {
                    TokenKind::Number(clamp_numeric_to_i32(*num))
                }
                TokenKind::Dimension { num, unit } if num.is_integer => TokenKind::Dimension {
                    num: clamp_numeric_to_i32(*num),
                    unit: clamp_ident_anb_suffix(unit)
                        .map(Cow::Owned)
                        .unwrap_or_else(|| unit.clone()),
                },
                TokenKind::Ident(s) => clamp_ident_anb_suffix(s)
                    .map(Cow::Owned)
                    .map_or_else(|| tok.kind.clone(), TokenKind::Ident),
                other => other.clone(),
            };
            SpannedToken::new(new_kind, tok.span)
        })
        .collect();

    let mut clamped_stream = TokenStream::from_tokens(clamped_tokens);
    if let Some(anb) = parse_anb(&mut clamped_stream) {
        return Some((anb, clamped_stream.index()));
    }

    None
}

fn clamp_numeric_to_i32(num: NumericValue) -> NumericValue {
    if let Some(iv) = num.int_value {
        if let Ok(clamped) = i32::try_from(iv) {
            return NumericValue {
                value: clamped as f64,
                int_value: Some(i64::from(clamped)),
                is_integer: true,
                sign: num.sign,
            };
        }
        let clamped = if iv < 0 { i32::MIN } else { i32::MAX };
        return NumericValue {
            value: clamped as f64,
            int_value: Some(i64::from(clamped)),
            is_integer: true,
            sign: num.sign,
        };
    }
    let clamped = if num.value.is_sign_negative() {
        i32::MIN
    } else {
        i32::MAX
    };
    NumericValue {
        value: clamped as f64,
        int_value: Some(i64::from(clamped)),
        is_integer: true,
        sign: num.sign,
    }
}

fn clamp_ident_anb_suffix(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.len() >= 3
        && matches!(bytes[0], b'n' | b'N')
        && bytes[1] == b'-'
        && bytes[2..].iter().all(|b| b.is_ascii_digit())
        && s[2..].parse::<i32>().is_err()
    {
        return Some("n-2147483647".to_string());
    }
    if bytes.len() >= 4
        && bytes[0] == b'-'
        && matches!(bytes[1], b'n' | b'N')
        && bytes[2] == b'-'
        && bytes[3..].iter().all(|b| b.is_ascii_digit())
        && s[3..].parse::<i32>().is_err()
    {
        return Some("-n-2147483647".to_string());
    }
    None
}

fn parse_anb_negative_i32_min(tokens: &[SpannedToken<'static>]) -> Option<(AnPlusB, usize)> {
    // Check for:
    // 1) `Dimension(a, "n-<>=2147483648>")` or `Ident("n-<>=2147483648>")` / `Ident("-n-<>=2147483648>")`
    // 2) `(-)? (<int>n | n) (-|...) <signless int >= 2147483648>`
    let mut idx = 0;
    while idx < tokens.len() && tokens[idx].kind.is_whitespace() {
        idx += 1;
    }
    let first = tokens.get(idx)?;
    let (a, has_dash) = match &first.kind {
        TokenKind::Dimension { num, unit } if num.is_integer => {
            let clamped_num = clamp_numeric_to_i32(*num);
            let a = i32::try_from(clamped_num.int_value?).ok()?;
            if let Some(digits) = unit.strip_prefix("n-").or_else(|| unit.strip_prefix("N-"))
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && digits.parse::<u64>().is_ok_and(|v| v >= 2_147_483_648)
            {
                return Some((AnPlusB::new(a, i32::MIN), idx + 1));
            }
            if unit.eq_ignore_ascii_case("n") {
                (a, false)
            } else if unit.eq_ignore_ascii_case("n-") {
                (a, true)
            } else {
                return None;
            }
        }
        TokenKind::Ident(s) => {
            if let Some(digits) = s.strip_prefix("n-").or_else(|| s.strip_prefix("N-"))
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && digits.parse::<u64>().is_ok_and(|v| v >= 2_147_483_648)
            {
                return Some((AnPlusB::new(1, i32::MIN), idx + 1));
            }
            if let Some(digits) = s.strip_prefix("-n-").or_else(|| s.strip_prefix("-N-"))
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && digits.parse::<u64>().is_ok_and(|v| v >= 2_147_483_648)
            {
                return Some((AnPlusB::new(-1, i32::MIN), idx + 1));
            }
            if s.eq_ignore_ascii_case("n") {
                (1, false)
            } else if s.eq_ignore_ascii_case("-n") {
                (-1, false)
            } else if s.eq_ignore_ascii_case("n-") {
                (1, true)
            } else if s.eq_ignore_ascii_case("-n-") {
                (-1, true)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    idx += 1;
    while idx < tokens.len() && tokens[idx].kind.is_whitespace() {
        idx += 1;
    }
    if !has_dash {
        if !matches!(tokens.get(idx)?.kind, TokenKind::Delim('-')) {
            return None;
        }
        idx += 1;
        while idx < tokens.len() && tokens[idx].kind.is_whitespace() {
            idx += 1;
        }
    }
    if let TokenKind::Number(num) = &tokens.get(idx)?.kind
        && num.is_signless_integer()
        && num.int_value.is_some_and(|v| v >= 2_147_483_648)
    {
        return Some((AnPlusB::new(a, i32::MIN), idx + 1));
    }
    None
}

fn parse_dir_args(
    values: &[ComponentValue<'_>],
    func_span: Span,
) -> Result<TextDirection, SelectorParseError> {
    let trimmed = trim_whitespace(values);
    if trimmed.len() != 1 {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedToken,
            func_span,
        ));
    }
    match &trimmed[0] {
        ComponentValue::PreservedToken(SpannedToken {
            kind: TokenKind::Ident(s),
            span,
        }) => {
            if s.eq_ignore_ascii_case("ltr") {
                Ok(TextDirection::Ltr)
            } else if s.eq_ignore_ascii_case("rtl") {
                Ok(TextDirection::Rtl)
            } else {
                Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    *span,
                ))
            }
        }
        other => Err(SelectorParseError::new(
            SelectorParseErrorKind::UnexpectedToken,
            other.span(),
        )),
    }
}

fn parse_lang_args(
    values: &[ComponentValue<'_>],
    func_span: Span,
) -> Result<Vec<String>, SelectorParseError> {
    let trimmed = trim_whitespace(values);
    if trimmed.is_empty() {
        return Err(SelectorParseError::new(
            SelectorParseErrorKind::EmptySelector,
            func_span,
        ));
    }
    let parts = split_top_level_commas(values);
    let mut langs = Vec::with_capacity(parts.len());
    for part in parts {
        let item = trim_whitespace(part);
        if item.len() != 1 {
            return Err(SelectorParseError::new(
                SelectorParseErrorKind::UnexpectedToken,
                span_of_slice(part),
            ));
        }
        match &item[0] {
            ComponentValue::PreservedToken(SpannedToken {
                kind: TokenKind::Ident(s) | TokenKind::String(s),
                span,
            }) => {
                if s.is_empty() {
                    return Err(SelectorParseError::new(
                        SelectorParseErrorKind::EmptySelector,
                        *span,
                    ));
                }
                langs.push(s.as_ref().to_string());
            }
            other => {
                return Err(SelectorParseError::new(
                    SelectorParseErrorKind::UnexpectedToken,
                    other.span(),
                ));
            }
        }
    }
    Ok(langs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serialize::serialize_selector_list;

    #[test]
    fn parse_and_serialize_roundtrip_basics() {
        let list = parse_selector_list("div ol>li p, *.pastoral, [att=val], :not(.a, .b)").unwrap();
        assert_eq!(
            serialize_selector_list(&list),
            r#"div ol > li p, .pastoral, [att="val"], :not(.a, .b)"#
        );

        let from_cvs = parse_list_of_component_values("h1#chap1 > span:nth-child(2n+1 of .item)");
        let parsed_cvs = parse_selector_from_component_values(&from_cvs).unwrap();
        assert_eq!(
            serialize_selector_list(&parsed_cvs),
            "h1#chap1 > span:nth-child(2n+1 of .item)"
        );
    }

    #[test]
    fn rejects_invalid_whitespace_and_nested_has() {
        assert!(parse_selector_list(". foo").is_err());
        assert!(parse_selector_list(": hover").is_err());
        assert!(parse_selector_list(":: before").is_err());
        assert!(parse_selector_list("div | span").is_err());
        assert!(parse_selector_list("ns|div").is_err());
        assert!(parse_selector_list(":has(:has(a))").is_err());
        assert!(parse_selector_list(":not(::before)").is_err());
        assert!(parse_selector_list(":unknown").is_err());
    }
}
