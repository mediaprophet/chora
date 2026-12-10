//! Clean-room W3C CSS Custom Properties (`--*`), `var()` substitution, and `@property`.

use crate::values::{
    CssWideKeyword, component_values_into_owned, parse_css_wide_keyword, trim_whitespace,
};
use css_syntax::{BlockKind, ComponentValue, Function, SimpleBlock, TokenKind};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Maximum `var()` substitution nesting depth.
pub const MAX_VAR_DEPTH: usize = 64;

/// Maximum expanded tokens per declaration (billion-laughs guard).
pub const MAX_VAR_EXPANSION_TOKENS: usize = 65_536;

/// Parsed `@property` descriptor (`css-properties-values-api-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredPropertyDescriptor {
    pub name: String,
    pub syntax: PropertySyntax,
    pub inherits: bool,
    pub initial_value: Option<Vec<css_syntax::SpannedToken<'static>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PropertySyntax {
    Universal,
    Typed(String),
}

#[derive(Clone, Debug, Default)]
pub struct PropertyRegistry {
    pub descriptors: BTreeMap<String, RegisteredPropertyDescriptor>,
}

impl PropertyRegistry {
    pub fn register(&mut self, desc: RegisteredPropertyDescriptor) {
        self.descriptors.insert(desc.name.clone(), desc);
    }

    pub fn validate_tokens(&self, name: &str, tokens: &[ComponentValue<'_>]) -> bool {
        let Some(desc) = self.descriptors.get(name) else {
            return true;
        };
        validate_tokens_against_syntax(&desc.syntax, tokens)
    }
}

/// Raw or substituted custom property value stored per element.
#[derive(Clone, Debug, PartialEq)]
pub enum CustomPropertyValue {
    /// Valid token sequence (owned) ready for serialization and `var()` substitution.
    Tokens(Vec<ComponentValue<'static>>),
    /// Guaranteed-invalid value (IACVT / cyclic / explicitly empty invalid for registered props).
    GuaranteedInvalid,
}

pub type CustomPropertyMap = BTreeMap<String, CustomPropertyValue>;

#[derive(Clone, Debug, PartialEq)]
pub enum SubstitutionOutcome {
    /// Successfully expanded (even if original had no `var()`).
    Substituted(Vec<ComponentValue<'static>>),
    /// Detected a CSS-wide keyword as the sole non-whitespace token after substitution.
    CssWideKeyword(crate::values::CssWideKeyword),
    /// Cycle, missing variable with no fallback, invalid var() syntax, or token cap exceeded -> IACVT.
    InvalidAtComputedValueTime,
}

/// Input to Phase 1 custom property resolution (supports `revert`/`revert-layer` fallback stacks).
#[derive(Clone, Debug)]
pub struct CustomPropertyCascadeInput {
    pub stack: Vec<CustomPropertyLayeredDecl>,
}

#[derive(Clone, Debug)]
pub struct CustomPropertyLayeredDecl {
    pub origin: crate::Origin,
    pub is_inline_style: bool,
    pub layer_rank: u32,
    pub value: Vec<ComponentValue<'static>>,
    pub original_text: Option<String>,
}

enum ResolveState {
    Resolved(CustomPropertyValue),
    /// Cycle detected involving `visiting` from `cycle_start` onward.
    Cycle(usize),
}

struct Phase1Resolver<'a> {
    inputs: &'a BTreeMap<String, CustomPropertyCascadeInput>,
    parent: &'a CustomPropertyMap,
    registry: &'a PropertyRegistry,
    resolved: CustomPropertyMap,
    visiting: Vec<String>,
}

impl<'a> Phase1Resolver<'a> {
    fn resolve_prop(&mut self, name: &str) -> ResolveState {
        if let Some(val) = self.resolved.get(name) {
            return ResolveState::Resolved(val.clone());
        }
        if let Some(pos) = self.visiting.iter().position(|n| n == name) {
            return ResolveState::Cycle(pos);
        }

        self.visiting.push(name.to_string());
        let my_idx = self.visiting.len() - 1;
        let state = self.resolve_prop_at_stack(name, 0);
        self.visiting.pop();

        match state {
            ResolveState::Resolved(val) => {
                self.resolved.insert(name.to_string(), val.clone());
                ResolveState::Resolved(val)
            }
            ResolveState::Cycle(cycle_root) => {
                // Every property on the cycle (`my_idx >= cycle_root`) is GuaranteedInvalid.
                self.resolved
                    .insert(name.to_string(), CustomPropertyValue::GuaranteedInvalid);
                if my_idx > cycle_root {
                    ResolveState::Cycle(cycle_root)
                } else {
                    ResolveState::Resolved(CustomPropertyValue::GuaranteedInvalid)
                }
            }
        }
    }

    fn resolve_prop_at_stack(&mut self, name: &str, stack_idx: usize) -> ResolveState {
        let Some(input) = self.inputs.get(name) else {
            return ResolveState::Resolved(self.unset_fallback(name));
        };
        if stack_idx >= input.stack.len() {
            return ResolveState::Resolved(self.unset_fallback(name));
        }

        let decl = &input.stack[stack_idx];
        let mut budget = 0usize;
        let sub_res = self.substitute_slice(&decl.value, 0, &mut budget);

        let expanded = match sub_res {
            SubResult::Cycle(root) => {
                // If the cycle reaches us (root <= current visiting depth), propagate Cycle
                if root < self.visiting.len() {
                    return ResolveState::Cycle(root);
                }
                return ResolveState::Resolved(self.iacvt_fallback(name));
            }
            SubResult::Invalid => return ResolveState::Resolved(self.iacvt_fallback(name)),
            SubResult::Ok(toks) => toks,
        };

        if let Some(kw) = parse_css_wide_keyword(&expanded) {
            return match kw {
                CssWideKeyword::Initial => ResolveState::Resolved(self.initial_fallback(name)),
                CssWideKeyword::Inherit => ResolveState::Resolved(self.inherit_fallback(name)),
                CssWideKeyword::Unset => ResolveState::Resolved(self.unset_fallback(name)),
                CssWideKeyword::Revert => {
                    let next_idx = input.stack[stack_idx + 1..]
                        .iter()
                        .position(|d| d.origin != decl.origin)
                        .map(|rel| stack_idx + 1 + rel);
                    match next_idx {
                        Some(ni) => self.resolve_prop_at_stack(name, ni),
                        None => ResolveState::Resolved(self.unset_fallback(name)),
                    }
                }
                CssWideKeyword::RevertLayer => {
                    let next_idx = input.stack[stack_idx + 1..]
                        .iter()
                        .position(|d| {
                            (d.origin, d.is_inline_style, d.layer_rank)
                                != (decl.origin, decl.is_inline_style, decl.layer_rank)
                        })
                        .map(|rel| stack_idx + 1 + rel);
                    match next_idx {
                        Some(ni) => self.resolve_prop_at_stack(name, ni),
                        None => ResolveState::Resolved(self.unset_fallback(name)),
                    }
                }
            };
        }

        if let Some(desc) = self.registry.descriptors.get(name)
            && !validate_tokens_against_syntax(&desc.syntax, &expanded)
        {
            return ResolveState::Resolved(self.iacvt_fallback(name));
        }

        ResolveState::Resolved(CustomPropertyValue::Tokens(expanded))
    }

    fn initial_fallback(&self, name: &str) -> CustomPropertyValue {
        if let Some(desc) = self.registry.descriptors.get(name)
            && let Some(ref init) = desc.initial_value
        {
            let cvs = init
                .iter()
                .map(|t| ComponentValue::PreservedToken(t.clone()))
                .collect();
            return CustomPropertyValue::Tokens(cvs);
        }
        CustomPropertyValue::GuaranteedInvalid
    }

    fn inherit_fallback(&self, name: &str) -> CustomPropertyValue {
        if let Some(parent_val) = self.parent.get(name) {
            return parent_val.clone();
        }
        self.initial_fallback(name)
    }

    fn unset_fallback(&self, name: &str) -> CustomPropertyValue {
        if let Some(desc) = self.registry.descriptors.get(name)
            && !desc.inherits
        {
            return self.initial_fallback(name);
        }
        self.inherit_fallback(name)
    }

    fn iacvt_fallback(&self, name: &str) -> CustomPropertyValue {
        if self.registry.descriptors.contains_key(name) {
            return self.unset_fallback(name);
        }
        CustomPropertyValue::GuaranteedInvalid
    }

    fn substitute_slice(
        &mut self,
        values: &[ComponentValue<'_>],
        depth: usize,
        budget: &mut usize,
    ) -> SubResult {
        if depth > MAX_VAR_DEPTH {
            return SubResult::Invalid;
        }
        let mut out = Vec::with_capacity(values.len());
        let mut min_cycle: Option<usize> = None;
        let mut had_invalid = false;
        for cv in values {
            match cv {
                ComponentValue::PreservedToken(tok) => {
                    *budget += 1;
                    if *budget > MAX_VAR_EXPANSION_TOKENS {
                        had_invalid = true;
                        continue;
                    }
                    out.push(ComponentValue::PreservedToken(tok.clone().into_owned()));
                }
                ComponentValue::SimpleBlock(block) => {
                    match self.substitute_slice(&block.value, depth + 1, budget) {
                        SubResult::Ok(inner) => {
                            *budget += 1;
                            if *budget > MAX_VAR_EXPANSION_TOKENS {
                                had_invalid = true;
                                continue;
                            }
                            out.push(ComponentValue::SimpleBlock(SimpleBlock {
                                kind: block.kind,
                                value: inner,
                                span: block.span,
                            }));
                        }
                        SubResult::Invalid => had_invalid = true,
                        SubResult::Cycle(r) => {
                            had_invalid = true;
                            min_cycle = Some(min_cycle.map_or(r, |m| m.min(r)));
                        }
                    }
                }
                ComponentValue::Function(func) => {
                    if func.name.eq_ignore_ascii_case("var") {
                        match self.substitute_var_call(&func.value, depth + 1, budget) {
                            SubResult::Ok(rep) => out.extend(rep),
                            SubResult::Invalid => had_invalid = true,
                            SubResult::Cycle(r) => {
                                had_invalid = true;
                                min_cycle = Some(min_cycle.map_or(r, |m| m.min(r)));
                            }
                        }
                    } else {
                        match self.substitute_slice(&func.value, depth + 1, budget) {
                            SubResult::Ok(inner) => {
                                *budget += 1;
                                if *budget > MAX_VAR_EXPANSION_TOKENS {
                                    had_invalid = true;
                                    continue;
                                }
                                out.push(ComponentValue::Function(Function {
                                    name: Cow::Owned(func.name.to_string()),
                                    value: inner,
                                    span: func.span,
                                }));
                            }
                            SubResult::Invalid => had_invalid = true,
                            SubResult::Cycle(r) => {
                                had_invalid = true;
                                min_cycle = Some(min_cycle.map_or(r, |m| m.min(r)));
                            }
                        }
                    }
                }
            }
        }
        if let Some(r) = min_cycle {
            SubResult::Cycle(r)
        } else if had_invalid {
            SubResult::Invalid
        } else {
            SubResult::Ok(out)
        }
    }

    fn substitute_var_call(
        &mut self,
        args: &[ComponentValue<'_>],
        depth: usize,
        budget: &mut usize,
    ) -> SubResult {
        if depth > MAX_VAR_DEPTH {
            return SubResult::Invalid;
        }
        let first_comma = args.iter().position(|item| {
            matches!(
                item,
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
            )
        });
        let (name_raw, fallback_raw) = match first_comma {
            Some(idx) => (&args[..idx], Some(&args[idx + 1..])),
            None => (args, None),
        };
        let Ok(name_unwrapped) = unwrap_freeform_arg(name_raw, false) else {
            return SubResult::Invalid;
        };
        let substituted_name_tokens = match self.substitute_slice(name_unwrapped, depth + 1, budget)
        {
            SubResult::Ok(t) => t,
            other => return other,
        };
        let Some(var_name) = parse_custom_property_name_tokens(&substituted_name_tokens) else {
            return SubResult::Invalid;
        };

        let val = match self.resolve_prop(&var_name) {
            ResolveState::Resolved(v) => v,
            ResolveState::Cycle(root) => return SubResult::Cycle(root),
        };

        match val {
            CustomPropertyValue::Tokens(tokens) => {
                *budget += tokens.len();
                if *budget > MAX_VAR_EXPANSION_TOKENS {
                    return SubResult::Invalid;
                }
                SubResult::Ok(tokens)
            }
            CustomPropertyValue::GuaranteedInvalid => {
                let Some(fb) = fallback_raw else {
                    return SubResult::Invalid;
                };
                let Ok(fb_unwrapped) = unwrap_freeform_arg(fb, true) else {
                    return SubResult::Invalid;
                };
                self.substitute_slice(fb_unwrapped, depth + 1, budget)
            }
        }
    }
}

enum SubResult {
    Ok(Vec<ComponentValue<'static>>),
    Invalid,
    Cycle(usize),
}

fn parse_custom_property_name_tokens(tokens: &[ComponentValue<'_>]) -> Option<String> {
    let trimmed = trim_whitespace(tokens);
    if trimmed.len() != 1 {
        return None;
    }
    let ComponentValue::PreservedToken(tok) = &trimmed[0] else {
        return None;
    };
    let TokenKind::Ident(name) = &tok.kind else {
        return None;
    };
    if name.starts_with("--") && name.len() > 2 {
        Some(name.to_string())
    } else {
        None
    }
}

/// Resolves all custom properties on an element against parent custom properties and `@property` defaults.
pub fn resolve_custom_properties(
    winning_custom_decls: &BTreeMap<String, CustomPropertyCascadeInput>,
    parent_custom_props: &CustomPropertyMap,
    registry: &PropertyRegistry,
) -> CustomPropertyMap {
    let mut resolver = Phase1Resolver {
        inputs: winning_custom_decls,
        parent: parent_custom_props,
        registry,
        resolved: CustomPropertyMap::new(),
        visiting: Vec::new(),
    };

    // Inherit parent custom properties that allow inheritance and aren't overridden
    for (name, pval) in parent_custom_props {
        if !winning_custom_decls.contains_key(name) {
            let inherits = registry
                .descriptors
                .get(name)
                .map(|d| d.inherits)
                .unwrap_or(true);
            if inherits {
                resolver.resolved.insert(name.clone(), pval.clone());
            }
        }
    }

    // Populate @property initial values for registered properties not present in element or parent
    for (name, desc) in &registry.descriptors {
        if !winning_custom_decls.contains_key(name)
            && !resolver.resolved.contains_key(name)
            && let Some(ref init) = desc.initial_value
        {
            let cvs = init
                .iter()
                .map(|t| ComponentValue::PreservedToken(t.clone()))
                .collect();
            resolver
                .resolved
                .insert(name.clone(), CustomPropertyValue::Tokens(cvs));
        }
    }

    let names: Vec<String> = winning_custom_decls.keys().cloned().collect();
    for name in names {
        let _ = resolver.resolve_prop(&name);
    }

    resolver.resolved
}

/// Substitutes `var()` references in a standard property declaration's component values.
pub fn substitute_vars_in_declaration(
    values: &[ComponentValue<'_>],
    element_custom_props: &CustomPropertyMap,
) -> SubstitutionOutcome {
    if !validate_var_calls_in_values(values) {
        return SubstitutionOutcome::InvalidAtComputedValueTime;
    }
    let mut budget = 0usize;
    let Ok(tokens) = substitute_readonly(values, element_custom_props, 0, &mut budget) else {
        return SubstitutionOutcome::InvalidAtComputedValueTime;
    };
    if let Some(kw) = parse_css_wide_keyword(&tokens) {
        return SubstitutionOutcome::CssWideKeyword(kw);
    }
    SubstitutionOutcome::Substituted(tokens)
}

fn substitute_readonly(
    values: &[ComponentValue<'_>],
    props: &CustomPropertyMap,
    depth: usize,
    budget: &mut usize,
) -> Result<Vec<ComponentValue<'static>>, ()> {
    if depth > MAX_VAR_DEPTH {
        return Err(());
    }
    let mut out = Vec::with_capacity(values.len());
    for cv in values {
        match cv {
            ComponentValue::PreservedToken(tok) => {
                *budget += 1;
                if *budget > MAX_VAR_EXPANSION_TOKENS {
                    return Err(());
                }
                out.push(ComponentValue::PreservedToken(tok.clone().into_owned()));
            }
            ComponentValue::SimpleBlock(block) => {
                let inner = substitute_readonly(&block.value, props, depth + 1, budget)?;
                *budget += 1;
                if *budget > MAX_VAR_EXPANSION_TOKENS {
                    return Err(());
                }
                out.push(ComponentValue::SimpleBlock(SimpleBlock {
                    kind: block.kind,
                    value: inner,
                    span: block.span,
                }));
            }
            ComponentValue::Function(func) => {
                if func.name.eq_ignore_ascii_case("var") {
                    let rep = substitute_readonly_var(&func.value, props, depth + 1, budget)?;
                    out.extend(rep);
                } else {
                    let inner = substitute_readonly(&func.value, props, depth + 1, budget)?;
                    *budget += 1;
                    if *budget > MAX_VAR_EXPANSION_TOKENS {
                        return Err(());
                    }
                    out.push(ComponentValue::Function(Function {
                        name: Cow::Owned(func.name.to_string()),
                        value: inner,
                        span: func.span,
                    }));
                }
            }
        }
    }
    Ok(out)
}

fn substitute_readonly_var(
    args: &[ComponentValue<'_>],
    props: &CustomPropertyMap,
    depth: usize,
    budget: &mut usize,
) -> Result<Vec<ComponentValue<'static>>, ()> {
    if depth > MAX_VAR_DEPTH {
        return Err(());
    }
    let first_comma = args.iter().position(|item| {
        matches!(
            item,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
        )
    });
    let (name_raw, fallback_raw) = match first_comma {
        Some(idx) => (&args[..idx], Some(&args[idx + 1..])),
        None => (args, None),
    };
    let name_unwrapped = unwrap_freeform_arg(name_raw, false)?;
    let name_tokens = substitute_readonly(name_unwrapped, props, depth + 1, budget)?;
    let var_name = parse_custom_property_name_tokens(&name_tokens).ok_or(())?;

    match props.get(&var_name) {
        Some(CustomPropertyValue::Tokens(tokens)) => {
            *budget += tokens.len();
            if *budget > MAX_VAR_EXPANSION_TOKENS {
                return Err(());
            }
            Ok(tokens.clone())
        }
        None | Some(CustomPropertyValue::GuaranteedInvalid) => {
            let fb = fallback_raw.ok_or(())?;
            let fb_unwrapped = unwrap_freeform_arg(fb, true)?;
            substitute_readonly(fb_unwrapped, props, depth + 1, budget)
        }
    }
}

/// Formats a `CustomPropertyValue` back to its CSSOM serialized string (`getPropertyValue("--x")`).
pub fn serialize_custom_property(val: &CustomPropertyValue) -> String {
    match val {
        CustomPropertyValue::Tokens(tokens) => {
            if tokens.is_empty()
                || tokens.iter().all(
                    |cv| matches!(cv, ComponentValue::PreservedToken(t) if t.kind.is_whitespace()),
                )
            {
                // Per CSS Variables §2 / WPT empty-custom-property-serialization.html:
                // existing empty/whitespace custom properties serialize to a single space.
                " ".to_string()
            } else {
                css_syntax::serialize_component_values(tokens)
            }
        }
        CustomPropertyValue::GuaranteedInvalid => String::new(),
    }
}

pub(crate) fn validate_tokens_against_syntax(
    syntax: &PropertySyntax,
    tokens: &[ComponentValue<'_>],
) -> bool {
    match syntax {
        PropertySyntax::Universal => true,
        PropertySyntax::Typed(spec) => {
            let trimmed = trim_whitespace(tokens);
            if trimmed.is_empty() {
                return false;
            }
            for branch in spec.split('|') {
                let b = branch.trim();
                if b == "*" {
                    return true;
                }
                if let Some(inner) = b.strip_suffix('+') {
                    if !trimmed.is_empty()
                        && trimmed
                            .iter()
                            .all(|cv| match_single_syntax(inner.trim(), std::slice::from_ref(cv)))
                    {
                        return true;
                    }
                } else if let Some(inner) = b.strip_suffix('#') {
                    let items: Vec<&[ComponentValue<'_>]> = split_commas_slice(trimmed);
                    if !items.is_empty()
                        && items.iter().all(|it| match_single_syntax(inner.trim(), it))
                    {
                        return true;
                    }
                } else if match_single_syntax(b, trimmed) {
                    return true;
                }
            }
            false
        }
    }
}

fn split_commas_slice<'a, 'b>(values: &'b [ComponentValue<'a>]) -> Vec<&'b [ComponentValue<'a>]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (i, cv) in values.iter().enumerate() {
        if let ComponentValue::PreservedToken(t) = cv
            && matches!(t.kind, TokenKind::Comma)
        {
            parts.push(&values[start..i]);
            start = i + 1;
        }
    }
    parts.push(&values[start..]);
    parts
}

fn match_single_syntax(syn: &str, values: &[ComponentValue<'_>]) -> bool {
    let items: Vec<&ComponentValue<'_>> = values
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::PreservedToken(t) if t.kind.is_whitespace()))
        .collect();
    if items.len() != 1 {
        return false;
    }
    let cv = items[0];
    match syn {
        "<number>" => {
            matches!(
                cv,
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Number(_))
            ) || matches!(cv, ComponentValue::Function(f) if crate::math::parse_math_function(&f.name, &f.value, crate::math::CalcType::Number).is_ok())
        }
        "<integer>" => matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Number(n) if n.is_integer)
        ),
        "<percentage>" => {
            matches!(
                cv,
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Percentage(_))
            ) || matches!(cv, ComponentValue::Function(f) if crate::math::parse_math_function(&f.name, &f.value, crate::math::CalcType::Percent).is_ok())
        }
        "<length>" => {
            crate::values::parse_longhand_value(
                &browser_abi::style::PropertyId::BorderTopWidth,
                std::slice::from_ref(cv),
            )
            .is_ok()
                || matches!(cv, ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Dimension { unit, .. } if crate::values::length_unit_from_str(unit).is_some()))
                || matches!(cv, ComponentValue::Function(f) if crate::math::parse_math_function(&f.name, &f.value, crate::math::CalcType::Length).is_ok())
        }
        "<length-percentage>" => {
            crate::values::parse_longhand_value(
                &browser_abi::style::PropertyId::MarginTop,
                std::slice::from_ref(cv),
            )
            .is_ok()
                && !matches!(cv, ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("auto")))
        }
        "<color>" => crate::color::parse_color(std::slice::from_ref(cv)).is_ok(),
        "<angle>" => matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Dimension { unit, .. } if crate::values::angle_unit_from_str(unit).is_some())
        ),
        "<time>" => matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Dimension { unit, .. } if crate::values::time_unit_from_str(unit).is_some())
        ),
        "<custom-ident>" => matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Ident(_))
        ),
        "<string>" => matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::String(_))
        ),
        "<url>" => {
            matches!(
                cv,
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Url(_))
            ) || matches!(cv, ComponentValue::Function(f) if f.name.eq_ignore_ascii_case("url"))
        }
        _ => {
            // Exact keyword literal match
            matches!(
                cv,
                ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Ident(s) if s == syn)
            )
        }
    }
}

pub(crate) fn contains_var_function(values: &[ComponentValue<'_>]) -> bool {
    let mut stack: Vec<&[ComponentValue<'_>]> = vec![values];
    while let Some(slice) = stack.pop() {
        for cv in slice {
            match cv {
                ComponentValue::PreservedToken(_) => {}
                ComponentValue::SimpleBlock(b) => stack.push(&b.value),
                ComponentValue::Function(f) => {
                    if f.name.eq_ignore_ascii_case("var") {
                        return true;
                    }
                    stack.push(&f.value);
                }
            }
        }
    }
    false
}

pub(crate) fn unwrap_freeform_arg<'a, 'b>(
    arg: &'b [ComponentValue<'a>],
    allow_empty: bool,
) -> Result<&'b [ComponentValue<'a>], ()> {
    let trimmed = trim_whitespace(arg);
    if trimmed.is_empty() {
        return if allow_empty { Ok(trimmed) } else { Err(()) };
    }
    let has_curly = trimmed.iter().any(|cv| {
        matches!(
            cv,
            ComponentValue::SimpleBlock(b) if b.kind == BlockKind::Curly
        )
    });
    if has_curly {
        if trimmed.len() == 1
            && let ComponentValue::SimpleBlock(b) = &trimmed[0]
            && b.kind == BlockKind::Curly
        {
            let inner = trim_whitespace(&b.value);
            if !allow_empty && inner.is_empty() {
                return Err(());
            }
            return Ok(&b.value);
        }
        return Err(());
    }
    Ok(arg)
}

pub(crate) fn validate_var_calls_in_values(values: &[ComponentValue<'_>]) -> bool {
    let mut stack: Vec<&[ComponentValue<'_>]> = vec![values];
    while let Some(slice) = stack.pop() {
        for cv in slice {
            match cv {
                ComponentValue::PreservedToken(_) => {}
                ComponentValue::SimpleBlock(b) => stack.push(&b.value),
                ComponentValue::Function(f) => {
                    if f.name.eq_ignore_ascii_case("var") {
                        let first_comma = f.value.iter().position(|item| {
                            matches!(
                                item,
                                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
                            )
                        });
                        let (name_raw, fallback_raw) = match first_comma {
                            Some(idx) => (&f.value[..idx], Some(&f.value[idx + 1..])),
                            None => (f.value.as_slice(), None),
                        };
                        let Ok(name_unwrapped) = unwrap_freeform_arg(name_raw, false) else {
                            return false;
                        };
                        if !css_syntax::is_valid_declaration_value(name_unwrapped) {
                            return false;
                        }
                        stack.push(name_unwrapped);
                        if let Some(fb) = fallback_raw {
                            let Ok(fb_unwrapped) = unwrap_freeform_arg(fb, true) else {
                                return false;
                            };
                            if !fb_unwrapped.is_empty()
                                && !css_syntax::is_valid_declaration_value(fb_unwrapped)
                            {
                                return false;
                            }
                            stack.push(fb_unwrapped);
                        }
                    } else {
                        stack.push(&f.value);
                    }
                }
            }
        }
    }
    true
}

/// Helper to construct a `CustomPropertyLayeredDecl` from raw CSS text.
pub fn make_layered_decl(
    origin: crate::Origin,
    is_inline_style: bool,
    layer_rank: u32,
    css_value: &str,
) -> CustomPropertyLayeredDecl {
    let cvs = css_syntax::parser::parse_list_of_component_values(css_value);
    CustomPropertyLayeredDecl {
        origin,
        is_inline_style,
        layer_rank,
        value: component_values_into_owned(&cvs),
        original_text: Some(css_value.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Origin;
    use css_syntax::parser::parse_list_of_component_values;

    #[test]
    fn cycles_fallbacks_and_iacvt_detection() {
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "--a".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(
                    Origin::Author,
                    false,
                    0,
                    "var(--b, 10px)",
                )],
            },
        );
        inputs.insert(
            "--b".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(Origin::Author, false, 0, "var(--a)")],
            },
        );
        inputs.insert(
            "--c".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(
                    Origin::Author,
                    false,
                    0,
                    "var(--a, 24px)",
                )],
            },
        );
        let out = resolve_custom_properties(
            &inputs,
            &CustomPropertyMap::new(),
            &PropertyRegistry::default(),
        );
        assert_eq!(
            out.get("--a"),
            Some(&CustomPropertyValue::GuaranteedInvalid)
        );
        assert_eq!(
            out.get("--b"),
            Some(&CustomPropertyValue::GuaranteedInvalid)
        );
        // --c is NOT in the cycle, so it uses its fallback 24px!
        assert_eq!(serialize_custom_property(&out["--c"]).trim(), "24px");
    }

    #[test]
    fn freeform_curly_braces_and_billion_laughs_guard() {
        let props = CustomPropertyMap::new();
        let fb = parse_list_of_component_values("var(--missing, { rgb(1, 2, 3) })");
        let SubstitutionOutcome::Substituted(res) = substitute_vars_in_declaration(&fb, &props)
        else {
            panic!("expected substituted");
        };
        assert_eq!(
            css_syntax::serialize_component_values(&res).trim(),
            "rgb(1, 2, 3)"
        );

        let mixed = parse_list_of_component_values("var(--missing, {rgb(1,2,3)} rgb(4,5,6))");
        assert_eq!(
            substitute_vars_in_declaration(&mixed, &props),
            SubstitutionOutcome::InvalidAtComputedValueTime
        );

        // Billion-laughs exponential expansion guard
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "--a0".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(Origin::Author, false, 0, "x y")],
            },
        );
        for i in 1..=20 {
            let prev = format!("--a{}", i - 1);
            let val = format!("var({prev}) var({prev})");
            inputs.insert(
                format!("--a{i}"),
                CustomPropertyCascadeInput {
                    stack: vec![make_layered_decl(Origin::Author, false, 0, &val)],
                },
            );
        }
        let resolved = resolve_custom_properties(
            &inputs,
            &CustomPropertyMap::new(),
            &PropertyRegistry::default(),
        );
        assert_eq!(
            resolved.get("--a20"),
            Some(&CustomPropertyValue::GuaranteedInvalid)
        );
    }

    #[test]
    fn css_wide_keywords_revert_and_property_registry() {
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "--empty".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(Origin::Author, false, 0, " ")],
            },
        );
        inputs.insert(
            "--x".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![
                    make_layered_decl(Origin::Author, false, 1, "var(--empty) revert-layer"),
                    make_layered_decl(Origin::Author, false, 0, "layer-a-value"),
                ],
            },
        );

        let mut registry = PropertyRegistry::default();
        let init_toks: Vec<_> = css_syntax::tokenize("10px")
            .into_iter()
            .filter(|t| !t.kind.is_eof())
            .collect();
        registry.register(RegisteredPropertyDescriptor {
            name: "--len".to_string(),
            syntax: PropertySyntax::Typed("<length>".to_string()),
            inherits: false,
            initial_value: Some(init_toks),
        });
        inputs.insert(
            "--len".to_string(),
            CustomPropertyCascadeInput {
                stack: vec![make_layered_decl(Origin::Author, false, 0, "not-a-length")],
            },
        );

        let out = resolve_custom_properties(&inputs, &CustomPropertyMap::new(), &registry);
        assert_eq!(serialize_custom_property(&out["--empty"]), " ");
        assert_eq!(
            serialize_custom_property(&out["--x"]).trim(),
            "layer-a-value"
        );
        assert_eq!(serialize_custom_property(&out["--len"]).trim(), "10px");

        // Standard property post-substitution CSS-wide keyword detection
        let std_vals = parse_list_of_component_values("var(--empty) inherit");
        assert_eq!(
            substitute_vars_in_declaration(&std_vals, &out),
            SubstitutionOutcome::CssWideKeyword(CssWideKeyword::Inherit)
        );

        // Unregistered inherits vs registered inherits: false
        let mut parent = CustomPropertyMap::new();
        parent.insert(
            "--unreg".to_string(),
            CustomPropertyValue::Tokens(component_values_into_owned(
                &parse_list_of_component_values("blue"),
            )),
        );
        parent.insert(
            "--len".to_string(),
            CustomPropertyValue::Tokens(component_values_into_owned(
                &parse_list_of_component_values("99px"),
            )),
        );
        let child = resolve_custom_properties(&BTreeMap::new(), &parent, &registry);
        assert_eq!(serialize_custom_property(&child["--unreg"]).trim(), "blue");
        assert_eq!(serialize_custom_property(&child["--len"]).trim(), "10px");
    }
}
