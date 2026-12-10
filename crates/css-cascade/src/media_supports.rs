//! Clean-room W3C Media Queries Level 4/5, CSS Conditional Rules 3/4 (`@supports`),
//! and CSS Containment Level 3 (`@container`) parsers and evaluators.

use crate::ValueEvalContext;
use crate::custom_props::CustomPropertyMap;
use crate::math::{CalcType, eval_calc, is_math_function_name, parse_math_function};
use crate::values::{AngleUnit, ContainerType, LengthUnit, SpecifiedLength, resolve_length};
use browser_abi::dom::NodeId;
use css_selectors::parse_selector_from_component_values;
use css_syntax::{
    BlockKind, ComponentValue, TokenKind, is_valid_declaration_value, serialize_component_values,
};

/// Maximum nesting depth for boolean/parenthesized query expressions.
pub const MAX_QUERY_DEPTH: usize = 64;

/// 3-valued Kleene logic used by Media Queries Level 4 & Container Queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KleeneBool {
    False,
    True,
    Unknown,
}

impl KleeneBool {
    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b { Self::True } else { Self::False }
    }

    #[inline]
    pub const fn to_bool(self) -> bool {
        matches!(self, Self::True)
    }

    #[inline]
    pub const fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }

    #[inline]
    pub const fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub const fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MediaType {
    All,
    #[default]
    Screen,
    Print,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorSchemePreference {
    #[default]
    Light,
    Dark,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReducedMotionPreference {
    #[default]
    NoPreference,
    Reduce,
}

/// Device and viewport capabilities evaluated against `@media` queries.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaEnvironment {
    pub media_type: MediaType,
    pub viewport_width_px: f32,
    pub viewport_height_px: f32,
    pub device_pixel_ratio: f32,
    pub prefers_color_scheme: ColorSchemePreference,
    pub prefers_reduced_motion: ReducedMotionPreference,
    pub hover_capable: bool,
    pub pointer_fine: bool,
    pub color_bits_per_component: u8,
    pub forced_colors: bool,
    pub root_font_size_px: f32,
}

impl Default for MediaEnvironment {
    fn default() -> Self {
        Self {
            media_type: MediaType::Screen,
            viewport_width_px: 1280.0,
            viewport_height_px: 720.0,
            device_pixel_ratio: 1.0,
            prefers_color_scheme: ColorSchemePreference::Light,
            prefers_reduced_motion: ReducedMotionPreference::NoPreference,
            hover_capable: true,
            pointer_fine: true,
            color_bits_per_component: 8,
            forced_colors: false,
            root_font_size_px: 16.0,
        }
    }
}

impl MediaEnvironment {
    fn eval_ctx(&self) -> ValueEvalContext {
        ValueEvalContext {
            viewport_width_px: self.viewport_width_px,
            viewport_height_px: self.viewport_height_px,
            root_font_size_px: self.root_font_size_px,
            element_font_size_px: self.root_font_size_px,
            parent_font_size_px: self.root_font_size_px,
            is_dark_color_scheme: self.prefers_color_scheme == ColorSchemePreference::Dark,
            ..ValueEvalContext::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaModifier {
    Only,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RangeOp {
    Lt,
    Le,
    Eq,
    Ge,
    Gt,
}

impl RangeOp {
    #[inline]
    fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Eq => Self::Eq,
            Self::Ge => Self::Le,
            Self::Gt => Self::Lt,
        }
    }

    #[inline]
    fn compare_f64(self, lhs: f64, rhs: f64) -> bool {
        match self {
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Eq => (lhs - rhs).abs() <= 1e-6,
            Self::Ge => lhs >= rhs,
            Self::Gt => lhs > rhs,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MediaValue {
    LengthPx(f64),
    Number(f64),
    Ratio(f64, f64),
    ResolutionDppx(f64),
    Ident(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum MediaFeature {
    Boolean(String),
    Plain {
        name: String,
        value: MediaValue,
    },
    Range {
        name: String,
        lower: Option<(RangeOp, MediaValue)>,
        upper: Option<(RangeOp, MediaValue)>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum MediaCondition {
    Not(Box<MediaCondition>),
    And(Vec<MediaCondition>),
    Or(Vec<MediaCondition>),
    Feature(MediaFeature),
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MediaQuery {
    pub modifier: Option<MediaModifier>,
    pub media_type: Option<String>,
    pub condition: Option<MediaCondition>,
    pub invalid: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaQueryList {
    pub queries: Vec<MediaQuery>,
}

impl MediaQueryList {
    pub fn matches(&self, env: &MediaEnvironment) -> bool {
        if self.queries.is_empty() {
            return true;
        }
        self.queries.iter().any(|q| q.matches(env))
    }
}

impl MediaQuery {
    pub fn matches(&self, env: &MediaEnvironment) -> bool {
        if self.invalid {
            return false;
        }
        let type_matches = match self.media_type.as_deref() {
            None => true,
            Some(ty) => {
                let lower = ty.to_ascii_lowercase();
                match lower.as_str() {
                    "all" => true,
                    "screen" => matches!(env.media_type, MediaType::Screen | MediaType::All),
                    "print" => matches!(env.media_type, MediaType::Print | MediaType::All),
                    _ => false,
                }
            }
        };
        let cond_val = match &self.condition {
            Some(cond) => eval_media_condition(cond, env),
            None => KleeneBool::True,
        };
        let combined = KleeneBool::from_bool(type_matches).and(cond_val);
        match self.modifier {
            Some(MediaModifier::Not) => combined.not().to_bool(),
            Some(MediaModifier::Only) | None => combined.to_bool(),
        }
    }
}

/// Parses a `<media-query-list>` from `css_syntax::ComponentValue`s.
pub fn parse_media_query_list(tokens: &[ComponentValue<'_>]) -> MediaQueryList {
    let trimmed = trim_ws(tokens);
    if trimmed.is_empty() {
        return MediaQueryList {
            queries: Vec::new(),
        };
    }
    let parts = split_top_level_commas(trimmed);
    let queries = parts
        .into_iter()
        .map(|part| parse_single_media_query(part))
        .collect();
    MediaQueryList { queries }
}

fn parse_single_media_query(tokens: &[ComponentValue<'_>]) -> MediaQuery {
    let tokens = trim_ws(tokens);
    if tokens.is_empty() {
        return MediaQuery {
            modifier: None,
            media_type: None,
            condition: None,
            invalid: true,
        };
    }

    // Check if it starts with a condition (`not (...)` or `(...)`).
    if is_paren_block(&tokens[0]) {
        return match parse_media_condition(tokens, 0) {
            Ok(cond) => MediaQuery {
                modifier: None,
                media_type: None,
                condition: Some(cond),
                invalid: false,
            },
            Err(()) => MediaQuery::not_all(),
        };
    }

    if let Some(first_ident) = as_ident(&tokens[0]) {
        let lower = first_ident.to_ascii_lowercase();
        if lower == "not" {
            let rest = trim_ws(&tokens[1..]);
            if rest.is_empty() {
                return MediaQuery::not_all();
            }
            if is_paren_block(&rest[0]) {
                return match parse_media_condition(tokens, 0) {
                    Ok(cond) => MediaQuery {
                        modifier: None,
                        media_type: None,
                        condition: Some(cond),
                        invalid: false,
                    },
                    Err(()) => MediaQuery::not_all(),
                };
            }
            // `not <media-type> [and <media-condition-without-or>]?`
            return parse_type_media_query(Some(MediaModifier::Not), rest);
        } else if lower == "only" {
            let rest = trim_ws(&tokens[1..]);
            return parse_type_media_query(Some(MediaModifier::Only), rest);
        } else {
            return parse_type_media_query(None, tokens);
        }
    }

    MediaQuery::not_all()
}

impl MediaQuery {
    const fn not_all() -> Self {
        Self {
            modifier: Some(MediaModifier::Not),
            media_type: None,
            condition: None,
            invalid: true,
        }
    }
}

fn parse_type_media_query(
    modifier: Option<MediaModifier>,
    tokens: &[ComponentValue<'_>],
) -> MediaQuery {
    let tokens = trim_ws(tokens);
    let Some(ty) = tokens.first().and_then(as_ident) else {
        return MediaQuery::not_all();
    };
    let ty_lower = ty.to_ascii_lowercase();
    if matches!(ty_lower.as_str(), "only" | "not" | "and" | "or") {
        return MediaQuery::not_all();
    }
    let rest = trim_ws(&tokens[1..]);
    if rest.is_empty() {
        return MediaQuery {
            modifier,
            media_type: Some(ty.to_string()),
            condition: None,
            invalid: false,
        };
    }
    let Some(kw) = rest.first().and_then(as_ident) else {
        return MediaQuery::not_all();
    };
    if !kw.eq_ignore_ascii_case("and") {
        return MediaQuery::not_all();
    }
    let cond_tokens = trim_ws(&rest[1..]);
    if cond_tokens.is_empty() {
        return MediaQuery::not_all();
    }
    match parse_media_condition_no_or(cond_tokens, 0) {
        Ok(cond) => MediaQuery {
            modifier,
            media_type: Some(ty.to_string()),
            condition: Some(cond),
            invalid: false,
        },
        Err(()) => MediaQuery::not_all(),
    }
}

fn parse_media_condition(
    tokens: &[ComponentValue<'_>],
    depth: usize,
) -> Result<MediaCondition, ()> {
    parse_media_condition_inner(tokens, true, depth)
}

fn parse_media_condition_no_or(
    tokens: &[ComponentValue<'_>],
    depth: usize,
) -> Result<MediaCondition, ()> {
    parse_media_condition_inner(tokens, false, depth)
}

fn parse_media_condition_inner(
    tokens: &[ComponentValue<'_>],
    allow_or: bool,
    depth: usize,
) -> Result<MediaCondition, ()> {
    parse_media_condition_ws_aware(tokens, allow_or, depth)
}

fn strip_ws_refs<'a, 'b>(tokens: &'b [ComponentValue<'a>]) -> Vec<&'b ComponentValue<'a>> {
    tokens.iter().filter(|cv| !is_ws(cv)).collect()
}

fn parse_media_condition_ws_aware(
    tokens: &[ComponentValue<'_>],
    allow_or: bool,
    depth: usize,
) -> Result<MediaCondition, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    let non_ws = strip_ws_refs(tokens);
    if non_ws.is_empty() {
        return Err(());
    }
    if let Some(kw) = as_ident(non_ws[0])
        && kw.eq_ignore_ascii_case("not")
    {
        if non_ws.len() != 2 {
            return Err(());
        }
        let inner = parse_media_in_parens(non_ws[1], depth + 1)?;
        return Ok(MediaCondition::Not(Box::new(inner)));
    }

    let mut items = Vec::new();
    let mut op: Option<bool> = None;
    for (idx, &cv) in non_ws.iter().enumerate() {
        if idx % 2 == 0 {
            items.push(parse_media_in_parens(cv, depth + 1)?);
        } else {
            let kw = as_ident(cv).ok_or(())?;
            if kw.eq_ignore_ascii_case("and") {
                if op == Some(false) {
                    return Err(());
                }
                op = Some(true);
            } else if kw.eq_ignore_ascii_case("or") {
                if !allow_or || op == Some(true) {
                    return Err(());
                }
                op = Some(false);
            } else {
                return Err(());
            }
            if idx + 1 >= non_ws.len() {
                return Err(());
            }
        }
    }

    match (items.len(), op) {
        (1, None) => Ok(items.into_iter().next().unwrap()),
        (_, Some(true)) => Ok(MediaCondition::And(items)),
        (_, Some(false)) => Ok(MediaCondition::Or(items)),
        _ => Err(()),
    }
}

fn parse_media_in_parens(cv: &ComponentValue<'_>, depth: usize) -> Result<MediaCondition, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    let ComponentValue::SimpleBlock(block) = cv else {
        // `<general-enclosed>` can be a function!
        if matches!(cv, ComponentValue::Function(_)) {
            return Ok(MediaCondition::Unknown);
        }
        return Err(());
    };
    if block.kind != BlockKind::Paren {
        return Err(());
    }
    let inner = trim_ws(&block.value);
    if inner.is_empty() {
        return Ok(MediaCondition::Unknown);
    }
    // Try nested condition first (`(not ...)` or `((...) and (...))`).
    if let Some(first_ident) = as_ident(&inner[0])
        && first_ident.eq_ignore_ascii_case("not")
        && let Ok(c) = parse_media_condition_ws_aware(inner, true, depth + 1)
    {
        return Ok(c);
    }
    if is_paren_block(&inner[0])
        && let Ok(c) = parse_media_condition_ws_aware(inner, true, depth + 1)
    {
        return Ok(c);
    }
    // Try `<media-feature>`.
    if let Ok(feat) = parse_media_feature(inner) {
        return Ok(MediaCondition::Feature(feat));
    }
    // Per MQ4 §3.1, unrecognized valid `<general-enclosed>` evaluates to Unknown.
    if is_valid_declaration_value(inner) {
        Ok(MediaCondition::Unknown)
    } else {
        Err(())
    }
}

fn parse_media_feature(tokens: &[ComponentValue<'_>]) -> Result<MediaFeature, ()> {
    let tokens = trim_ws(tokens);
    if tokens.is_empty() {
        return Err(());
    }

    // Check for colon (`name: value`).
    if let Some(colon_idx) = tokens.iter().position(|cv| {
        matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Colon)
        )
    }) {
        let name_slice = trim_ws(&tokens[..colon_idx]);
        let val_slice = trim_ws(&tokens[colon_idx + 1..]);
        if name_slice.len() != 1 || val_slice.is_empty() {
            return Err(());
        }
        let name = as_ident(&name_slice[0]).ok_or(())?.to_ascii_lowercase();
        let value = parse_media_value(&name, val_slice)?;
        return Ok(MediaFeature::Plain { name, value });
    }

    // Check for MQ4 comparison operators (`<`, `<=`, `=`, `>=`, `>`).
    let ops = find_range_operators(tokens);
    if !ops.is_empty() {
        return parse_range_media_feature(tokens, &ops);
    }

    // Plain boolean feature (`(color)`, `(hover)`, `(grid)`).
    if tokens.len() == 1
        && let Some(name) = as_ident(&tokens[0])
    {
        return Ok(MediaFeature::Boolean(name.to_ascii_lowercase()));
    }

    Err(())
}

fn find_range_operators(tokens: &[ComponentValue<'_>]) -> Vec<(usize, usize, RangeOp)> {
    let mut ops = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if let ComponentValue::PreservedToken(t) = &tokens[i] {
            match t.kind {
                TokenKind::Delim('=') => {
                    ops.push((i, i + 1, RangeOp::Eq));
                    i += 1;
                    continue;
                }
                TokenKind::Delim('<') => {
                    if i + 1 < tokens.len()
                        && matches!(
                            &tokens[i + 1],
                            ComponentValue::PreservedToken(t2) if matches!(t2.kind, TokenKind::Delim('='))
                        )
                    {
                        ops.push((i, i + 2, RangeOp::Le));
                        i += 2;
                        continue;
                    }
                    ops.push((i, i + 1, RangeOp::Lt));
                    i += 1;
                    continue;
                }
                TokenKind::Delim('>') => {
                    if i + 1 < tokens.len()
                        && matches!(
                            &tokens[i + 1],
                            ComponentValue::PreservedToken(t2) if matches!(t2.kind, TokenKind::Delim('='))
                        )
                    {
                        ops.push((i, i + 2, RangeOp::Ge));
                        i += 2;
                        continue;
                    }
                    ops.push((i, i + 1, RangeOp::Gt));
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }
        i += 1;
    }
    ops
}

fn parse_range_media_feature(
    tokens: &[ComponentValue<'_>],
    ops: &[(usize, usize, RangeOp)],
) -> Result<MediaFeature, ()> {
    match ops.len() {
        1 => {
            let (s, e, op) = ops[0];
            let lhs = trim_ws(&tokens[..s]);
            let rhs = trim_ws(&tokens[e..]);
            if lhs.is_empty() || rhs.is_empty() {
                return Err(());
            }
            if lhs.len() == 1 && is_range_feature_name(as_ident(&lhs[0])) {
                let name = as_ident(&lhs[0]).unwrap().to_ascii_lowercase();
                let val = parse_media_value(&name, rhs)?;
                return Ok(MediaFeature::Range {
                    name,
                    lower: None,
                    upper: Some((op, val)),
                });
            }
            if rhs.len() == 1 && is_range_feature_name(as_ident(&rhs[0])) {
                let name = as_ident(&rhs[0]).unwrap().to_ascii_lowercase();
                let val = parse_media_value(&name, lhs)?;
                return Ok(MediaFeature::Range {
                    name,
                    lower: None,
                    upper: Some((op.flip(), val)),
                });
            }
            Err(())
        }
        2 => {
            let (s1, e1, op1) = ops[0];
            let (s2, e2, op2) = ops[1];
            // Disallow `=` in 3-part range; both operators must point the same direction.
            let same_dir = matches!(
                (op1, op2),
                (RangeOp::Lt | RangeOp::Le, RangeOp::Lt | RangeOp::Le)
                    | (RangeOp::Gt | RangeOp::Ge, RangeOp::Gt | RangeOp::Ge)
            );
            if !same_dir {
                return Err(());
            }
            let left_val_toks = trim_ws(&tokens[..s1]);
            let mid_toks = trim_ws(&tokens[e1..s2]);
            let right_val_toks = trim_ws(&tokens[e2..]);
            if mid_toks.len() != 1 || left_val_toks.is_empty() || right_val_toks.is_empty() {
                return Err(());
            }
            let name = as_ident(&mid_toks[0]).ok_or(())?.to_ascii_lowercase();
            if !is_range_feature_name(Some(name.as_str())) {
                return Err(());
            }
            let v1 = parse_media_value(&name, left_val_toks)?;
            let v2 = parse_media_value(&name, right_val_toks)?;
            Ok(MediaFeature::Range {
                name,
                lower: Some((op1.flip(), v1)),
                upper: Some((op2, v2)),
            })
        }
        _ => Err(()),
    }
}

fn is_range_feature_name(name: Option<&str>) -> bool {
    let Some(n) = name else { return false };
    matches!(
        n.to_ascii_lowercase().as_str(),
        "width"
            | "height"
            | "device-width"
            | "device-height"
            | "inline-size"
            | "block-size"
            | "aspect-ratio"
            | "device-aspect-ratio"
            | "resolution"
            | "color"
            | "color-index"
            | "monochrome"
    )
}

fn parse_media_value(feature_name: &str, tokens: &[ComponentValue<'_>]) -> Result<MediaValue, ()> {
    let tokens = trim_ws(tokens);
    let base_name = feature_name
        .strip_prefix("min-")
        .or_else(|| feature_name.strip_prefix("max-"))
        .unwrap_or(feature_name);

    match base_name {
        "width" | "height" | "device-width" | "device-height" | "inline-size" | "block-size" => {
            let px = parse_mq_length_px(tokens)?;
            if px < 0.0 {
                return Err(());
            }
            Ok(MediaValue::LengthPx(px))
        }
        "aspect-ratio" | "device-aspect-ratio" => {
            let (a, b) = parse_mq_ratio(tokens)?;
            if a < 0.0 || b <= 0.0 {
                return Err(());
            }
            Ok(MediaValue::Ratio(a, b))
        }
        "resolution" => {
            let dppx = parse_mq_resolution_dppx(tokens)?;
            if dppx <= 0.0 {
                return Err(());
            }
            Ok(MediaValue::ResolutionDppx(dppx))
        }
        "color" | "color-index" | "monochrome" => {
            let num = parse_mq_number(tokens)?;
            if num < 0.0 {
                return Err(());
            }
            Ok(MediaValue::Number(num))
        }
        _ => {
            if tokens.len() == 1
                && let Some(id) = as_ident(&tokens[0])
            {
                return Ok(MediaValue::Ident(id.to_ascii_lowercase()));
            }
            Err(())
        }
    }
}

fn parse_mq_length_px(tokens: &[ComponentValue<'_>]) -> Result<f64, ()> {
    if tokens.len() != 1 {
        return Err(());
    }
    let root_ctx = MediaEnvironment::default().eval_ctx();
    match &tokens[0] {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Number(n) if n.value == 0.0 => Ok(0.0),
            TokenKind::Dimension { num, unit } => {
                let u = parse_length_unit_ident(unit).ok_or(())?;
                Ok(f64::from(resolve_length(
                    &SpecifiedLength::Unit(num.value as f32, u),
                    &root_ctx,
                )))
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) if is_math_function_name(&f.name) => {
            let expr = parse_math_function(&f.name, &f.value, CalcType::Length)?;
            let res = eval_calc(&expr, &root_ctx, None, CalcType::Length)?;
            match res {
                crate::math::CalcResolved::Px(px) => Ok(px),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn parse_mq_number(tokens: &[ComponentValue<'_>]) -> Result<f64, ()> {
    if tokens.len() != 1 {
        return Err(());
    }
    let root_ctx = MediaEnvironment::default().eval_ctx();
    match &tokens[0] {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Number(n) => Ok(n.value),
            _ => Err(()),
        },
        ComponentValue::Function(f) if is_math_function_name(&f.name) => {
            let expr = parse_math_function(&f.name, &f.value, CalcType::Number)?;
            let res = eval_calc(&expr, &root_ctx, None, CalcType::Number)?;
            match res {
                crate::math::CalcResolved::Number(v) => Ok(v),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn parse_mq_ratio(tokens: &[ComponentValue<'_>]) -> Result<(f64, f64), ()> {
    let non_ws = strip_ws_refs(tokens);
    match non_ws.len() {
        1 => {
            let a = parse_mq_number(std::slice::from_ref(non_ws[0]))?;
            Ok((a, 1.0))
        }
        3 => {
            if !matches!(
                non_ws[1],
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('/'))
            ) {
                return Err(());
            }
            let a = parse_mq_number(std::slice::from_ref(non_ws[0]))?;
            let b = parse_mq_number(std::slice::from_ref(non_ws[2]))?;
            Ok((a, b))
        }
        _ => Err(()),
    }
}

fn parse_mq_resolution_dppx(tokens: &[ComponentValue<'_>]) -> Result<f64, ()> {
    if tokens.len() != 1 {
        return Err(());
    }
    if let ComponentValue::PreservedToken(t) = &tokens[0]
        && let TokenKind::Dimension { num, unit } = &t.kind
    {
        return match unit.to_ascii_lowercase().as_str() {
            "dppx" | "x" => Ok(num.value),
            "dpi" => Ok(num.value / 96.0),
            "dpcm" => Ok(num.value * 2.54 / 96.0),
            _ => Err(()),
        };
    }
    if let ComponentValue::Function(f) = &tokens[0]
        && is_math_function_name(&f.name)
    {
        let root_ctx = MediaEnvironment::default().eval_ctx();
        let expr = parse_math_function(&f.name, &f.value, CalcType::Resolution)?;
        if let crate::math::CalcResolved::Dppx(v) =
            eval_calc(&expr, &root_ctx, None, CalcType::Resolution)?
        {
            return Ok(v);
        }
    }
    Err(())
}

fn parse_length_unit_ident(unit: &str) -> Option<LengthUnit> {
    match unit.to_ascii_lowercase().as_str() {
        "px" => Some(LengthUnit::Px),
        "cm" => Some(LengthUnit::Cm),
        "mm" => Some(LengthUnit::Mm),
        "q" => Some(LengthUnit::Q),
        "in" => Some(LengthUnit::In),
        "pt" => Some(LengthUnit::Pt),
        "pc" => Some(LengthUnit::Pc),
        "em" => Some(LengthUnit::Em),
        "rem" => Some(LengthUnit::Rem),
        "ex" => Some(LengthUnit::Ex),
        "ch" => Some(LengthUnit::Ch),
        "cap" => Some(LengthUnit::Cap),
        "ic" => Some(LengthUnit::Ic),
        "lh" => Some(LengthUnit::Lh),
        "rlh" => Some(LengthUnit::Rlh),
        "vw" => Some(LengthUnit::Vw),
        "vh" => Some(LengthUnit::Vh),
        "vmin" => Some(LengthUnit::Vmin),
        "vmax" => Some(LengthUnit::Vmax),
        "svw" => Some(LengthUnit::Svw),
        "svh" => Some(LengthUnit::Svh),
        "svmin" => Some(LengthUnit::Svmin),
        "svmax" => Some(LengthUnit::Svmax),
        "lvw" => Some(LengthUnit::Lvw),
        "lvh" => Some(LengthUnit::Lvh),
        "lvmin" => Some(LengthUnit::Lvmin),
        "lvmax" => Some(LengthUnit::Lvmax),
        "dvw" => Some(LengthUnit::Dvw),
        "dvh" => Some(LengthUnit::Dvh),
        "dvmin" => Some(LengthUnit::Dvmin),
        "dvmax" => Some(LengthUnit::Dvmax),
        "vi" => Some(LengthUnit::Vi),
        "vb" => Some(LengthUnit::Vb),
        _ => None,
    }
}

fn eval_media_condition(cond: &MediaCondition, env: &MediaEnvironment) -> KleeneBool {
    match cond {
        MediaCondition::Not(inner) => eval_media_condition(inner, env).not(),
        MediaCondition::And(items) => {
            let mut acc = KleeneBool::True;
            for item in items {
                acc = acc.and(eval_media_condition(item, env));
                if acc == KleeneBool::False {
                    break;
                }
            }
            acc
        }
        MediaCondition::Or(items) => {
            let mut acc = KleeneBool::False;
            for item in items {
                acc = acc.or(eval_media_condition(item, env));
                if acc == KleeneBool::True {
                    break;
                }
            }
            acc
        }
        MediaCondition::Feature(feat) => eval_media_feature(feat, env),
        MediaCondition::Unknown => KleeneBool::Unknown,
    }
}

fn eval_media_feature(feat: &MediaFeature, env: &MediaEnvironment) -> KleeneBool {
    match feat {
        MediaFeature::Boolean(name) => match name.as_str() {
            "width" | "device-width" => KleeneBool::from_bool(env.viewport_width_px > 0.0),
            "height" | "device-height" => KleeneBool::from_bool(env.viewport_height_px > 0.0),
            "aspect-ratio" | "device-aspect-ratio" => {
                KleeneBool::from_bool(env.viewport_width_px > 0.0 && env.viewport_height_px > 0.0)
            }
            "orientation" => KleeneBool::True,
            "resolution" => KleeneBool::from_bool(env.device_pixel_ratio > 0.0),
            "color" => KleeneBool::from_bool(env.color_bits_per_component > 0),
            "monochrome" => KleeneBool::False,
            "hover" | "any-hover" => KleeneBool::from_bool(env.hover_capable),
            "pointer" | "any-pointer" => KleeneBool::True,
            "prefers-color-scheme" | "prefers-reduced-motion" => KleeneBool::True,
            "forced-colors" => KleeneBool::from_bool(env.forced_colors),
            _ => KleeneBool::Unknown,
        },
        MediaFeature::Plain { name, value } => {
            if let Some(base) = name.strip_prefix("min-") {
                return eval_feature_cmp(base, RangeOp::Ge, value, env);
            }
            if let Some(base) = name.strip_prefix("max-") {
                return eval_feature_cmp(base, RangeOp::Le, value, env);
            }
            eval_feature_cmp(name, RangeOp::Eq, value, env)
        }
        MediaFeature::Range { name, lower, upper } => {
            let mut acc = KleeneBool::True;
            if let Some((op, val)) = lower {
                acc = acc.and(eval_feature_cmp(name, *op, val, env));
            }
            if let Some((op, val)) = upper {
                acc = acc.and(eval_feature_cmp(name, *op, val, env));
            }
            acc
        }
    }
}

fn eval_feature_cmp(
    feature: &str,
    op: RangeOp,
    val: &MediaValue,
    env: &MediaEnvironment,
) -> KleeneBool {
    match (feature, val) {
        ("width" | "device-width", MediaValue::LengthPx(px)) => {
            KleeneBool::from_bool(op.compare_f64(f64::from(env.viewport_width_px), *px))
        }
        ("height" | "device-height", MediaValue::LengthPx(px)) => {
            KleeneBool::from_bool(op.compare_f64(f64::from(env.viewport_height_px), *px))
        }
        ("aspect-ratio" | "device-aspect-ratio", MediaValue::Ratio(num, den)) => {
            if env.viewport_height_px <= 0.0 {
                return KleeneBool::False;
            }
            let env_ratio = f64::from(env.viewport_width_px) / f64::from(env.viewport_height_px);
            let target = *num / *den;
            KleeneBool::from_bool(op.compare_f64(env_ratio, target))
        }
        ("resolution", MediaValue::ResolutionDppx(dppx)) => {
            KleeneBool::from_bool(op.compare_f64(f64::from(env.device_pixel_ratio), *dppx))
        }
        ("color", MediaValue::Number(n)) => {
            KleeneBool::from_bool(op.compare_f64(f64::from(env.color_bits_per_component), *n))
        }
        ("monochrome", MediaValue::Number(n)) => KleeneBool::from_bool(op.compare_f64(0.0, *n)),
        ("orientation", MediaValue::Ident(id)) if op == RangeOp::Eq => {
            let is_portrait = env.viewport_height_px >= env.viewport_width_px;
            match id.as_str() {
                "portrait" => KleeneBool::from_bool(is_portrait),
                "landscape" => KleeneBool::from_bool(!is_portrait),
                _ => KleeneBool::Unknown,
            }
        }
        ("prefers-color-scheme", MediaValue::Ident(id)) if op == RangeOp::Eq => match id.as_str() {
            "light" => {
                KleeneBool::from_bool(env.prefers_color_scheme == ColorSchemePreference::Light)
            }
            "dark" => {
                KleeneBool::from_bool(env.prefers_color_scheme == ColorSchemePreference::Dark)
            }
            _ => KleeneBool::Unknown,
        },
        ("prefers-reduced-motion", MediaValue::Ident(id)) if op == RangeOp::Eq => {
            match id.as_str() {
                "no-preference" => KleeneBool::from_bool(
                    env.prefers_reduced_motion == ReducedMotionPreference::NoPreference,
                ),
                "reduce" => KleeneBool::from_bool(
                    env.prefers_reduced_motion == ReducedMotionPreference::Reduce,
                ),
                _ => KleeneBool::Unknown,
            }
        }
        ("hover" | "any-hover", MediaValue::Ident(id)) if op == RangeOp::Eq => match id.as_str() {
            "hover" => KleeneBool::from_bool(env.hover_capable),
            "none" => KleeneBool::from_bool(!env.hover_capable),
            _ => KleeneBool::Unknown,
        },
        ("pointer" | "any-pointer", MediaValue::Ident(id)) if op == RangeOp::Eq => {
            match id.as_str() {
                "fine" => KleeneBool::from_bool(env.pointer_fine),
                "coarse" => KleeneBool::from_bool(!env.pointer_fine),
                "none" => KleeneBool::False,
                _ => KleeneBool::Unknown,
            }
        }
        ("forced-colors", MediaValue::Ident(id)) if op == RangeOp::Eq => match id.as_str() {
            "active" => KleeneBool::from_bool(env.forced_colors),
            "none" => KleeneBool::from_bool(!env.forced_colors),
            _ => KleeneBool::Unknown,
        },
        _ => KleeneBool::Unknown,
    }
}

// ===========================================================================
// `@supports` (`css-conditional-3` / `css-conditional-4`)
// ===========================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum SupportsCondition {
    Not(Box<SupportsCondition>),
    And(Vec<SupportsCondition>),
    Or(Vec<SupportsCondition>),
    Declaration {
        property: String,
        value: Vec<ComponentValue<'static>>,
        important: bool,
    },
    Selector(Vec<ComponentValue<'static>>),
    FontTech(String),
    FontFormat(String),
    AtRule(String),
    Invalid,
}

impl SupportsCondition {
    pub fn evaluate(&self) -> bool {
        match self {
            Self::Not(inner) => !inner.evaluate(),
            Self::And(list) => list.iter().all(Self::evaluate),
            Self::Or(list) => list.iter().any(Self::evaluate),
            Self::Declaration {
                property,
                value,
                important,
            } => eval_supports_declaration(property, value, *important),
            Self::Selector(tokens) => parse_selector_from_component_values(tokens).is_ok(),
            Self::FontTech(tech) => is_supported_font_tech(tech),
            Self::FontFormat(fmt) => is_supported_font_format(fmt),
            Self::AtRule(rule) => is_supported_at_rule(rule),
            Self::Invalid => false,
        }
    }
}

fn eval_supports_declaration(
    property: &str,
    value: &[ComponentValue<'static>],
    important: bool,
) -> bool {
    if property.starts_with("--") {
        return property.len() > 2 && is_valid_declaration_value(value);
    }
    if value.is_empty() || !is_valid_declaration_value(value) {
        return false;
    }
    crate::values::parse_and_expand_declaration(property, value, important).is_ok()
}

fn is_supported_font_tech(tech: &str) -> bool {
    matches!(
        tech.to_ascii_lowercase().as_str(),
        "features-opentype"
            | "features-aat"
            | "features-graphite"
            | "variations"
            | "color-colrv0"
            | "color-colrv1"
            | "color-svg"
            | "color-sbix"
            | "color-cbdt"
            | "palettes"
            | "incremental"
    )
}

fn is_supported_font_format(fmt: &str) -> bool {
    matches!(
        fmt.to_ascii_lowercase().as_str(),
        "collection" | "embedded-opentype" | "opentype" | "svg" | "truetype" | "woff" | "woff2"
    )
}

fn is_supported_at_rule(rule: &str) -> bool {
    matches!(
        rule.to_ascii_lowercase().as_str(),
        "@media"
            | "@supports"
            | "@import"
            | "@layer"
            | "@namespace"
            | "@keyframes"
            | "@property"
            | "@container"
            | "@charset"
            | "@page"
            | "@font-face"
    )
}

/// Parses an `@supports <supports-condition>` prelude.
#[allow(clippy::result_unit_err)]
pub fn parse_supports_condition(tokens: &[ComponentValue<'_>]) -> Result<SupportsCondition, ()> {
    parse_supports_condition_inner(tokens, 0)
}

/// Parses `@import ... supports(<supports-condition> | <declaration>)` function arguments.
#[allow(clippy::result_unit_err)]
pub fn parse_import_supports_arg(tokens: &[ComponentValue<'_>]) -> Result<SupportsCondition, ()> {
    let trimmed = trim_ws(tokens);
    if trimmed.is_empty() {
        return Err(());
    }
    if let Ok(cond) = parse_supports_condition(trimmed) {
        return Ok(cond);
    }
    parse_supports_declaration(trimmed)
}

fn parse_supports_condition_inner(
    tokens: &[ComponentValue<'_>],
    depth: usize,
) -> Result<SupportsCondition, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    let non_ws = strip_ws_refs(tokens);
    if non_ws.is_empty() {
        return Err(());
    }
    if let Some(kw) = as_ident(non_ws[0])
        && kw.eq_ignore_ascii_case("not")
    {
        if non_ws.len() != 2 {
            return Err(());
        }
        let inner = parse_supports_in_parens(non_ws[1], depth + 1)?;
        return Ok(SupportsCondition::Not(Box::new(inner)));
    }

    let mut items = Vec::new();
    let mut op: Option<bool> = None;
    for (idx, &cv) in non_ws.iter().enumerate() {
        if idx % 2 == 0 {
            items.push(parse_supports_in_parens(cv, depth + 1)?);
        } else {
            let kw = as_ident(cv).ok_or(())?;
            if kw.eq_ignore_ascii_case("and") {
                if op == Some(false) {
                    return Err(());
                }
                op = Some(true);
            } else if kw.eq_ignore_ascii_case("or") {
                if op == Some(true) {
                    return Err(());
                }
                op = Some(false);
            } else {
                return Err(());
            }
            if idx + 1 >= non_ws.len() {
                return Err(());
            }
        }
    }

    match (items.len(), op) {
        (1, None) => Ok(items.into_iter().next().unwrap()),
        (_, Some(true)) => Ok(SupportsCondition::And(items)),
        (_, Some(false)) => Ok(SupportsCondition::Or(items)),
        _ => Err(()),
    }
}

fn parse_supports_in_parens(
    cv: &ComponentValue<'_>,
    depth: usize,
) -> Result<SupportsCondition, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    match cv {
        ComponentValue::SimpleBlock(block) if block.kind == BlockKind::Paren => {
            let inner = trim_ws(&block.value);
            if inner.is_empty() {
                return Err(());
            }
            if let Ok(cond) = parse_supports_condition_inner(inner, depth + 1) {
                return Ok(cond);
            }
            if let Ok(decl) = parse_supports_declaration(inner) {
                return Ok(decl);
            }
            // Invalid or unknown parenthesized syntax inside @supports evaluates to Invalid (false)
            // when valid general-enclosed, except empty `()` which is invalid at parse time.
            if inner
                .iter()
                .any(|c| matches!(c, ComponentValue::SimpleBlock(b) if b.value.is_empty()))
            {
                return Err(());
            }
            Ok(SupportsCondition::Invalid)
        }
        ComponentValue::Function(f) => {
            let fname = f.name.to_ascii_lowercase();
            let args = trim_ws(&f.value);
            match fname.as_str() {
                "selector" => {
                    if args.is_empty() {
                        return Err(());
                    }
                    let owned: Vec<ComponentValue<'static>> =
                        args.iter().map(cv_into_owned).collect();
                    Ok(SupportsCondition::Selector(owned))
                }
                "font-tech" => {
                    if args.len() != 1 {
                        return Ok(SupportsCondition::Invalid);
                    }
                    if let Some(id) = as_ident(&args[0]) {
                        Ok(SupportsCondition::FontTech(id.to_string()))
                    } else {
                        Ok(SupportsCondition::Invalid)
                    }
                }
                "font-format" => {
                    if args.len() != 1 {
                        return Ok(SupportsCondition::Invalid);
                    }
                    if let Some(id) = as_ident(&args[0]) {
                        Ok(SupportsCondition::FontFormat(id.to_string()))
                    } else if let ComponentValue::PreservedToken(t) = &args[0]
                        && let TokenKind::String(s) = &t.kind
                    {
                        Ok(SupportsCondition::FontFormat(s.as_ref().to_string()))
                    } else {
                        Ok(SupportsCondition::Invalid)
                    }
                }
                "at-rule" => {
                    if args.len() != 1 {
                        return Ok(SupportsCondition::Invalid);
                    }
                    if let ComponentValue::PreservedToken(t) = &args[0]
                        && let TokenKind::AtKeyword(name) = &t.kind
                    {
                        Ok(SupportsCondition::AtRule(format!("@{}", name)))
                    } else {
                        Ok(SupportsCondition::Invalid)
                    }
                }
                "supports" => Err(()),
                _ => Ok(SupportsCondition::Invalid),
            }
        }
        _ => Err(()),
    }
}

fn parse_supports_declaration(tokens: &[ComponentValue<'_>]) -> Result<SupportsCondition, ()> {
    let tokens = trim_ws(tokens);
    let colon_idx = tokens
        .iter()
        .position(|cv| {
            matches!(
                cv,
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Colon)
            )
        })
        .ok_or(())?;
    let name_toks = trim_ws(&tokens[..colon_idx]);
    if name_toks.len() != 1 {
        return Err(());
    }
    let property = as_ident(&name_toks[0]).ok_or(())?.to_string();
    let mut val_toks = trim_ws(&tokens[colon_idx + 1..]);
    let mut important = false;
    // Strip trailing `!important`.
    if val_toks.len() >= 2 {
        let n = val_toks.len();
        let last_non_ws = strip_ws_refs(val_toks);
        if last_non_ws.len() >= 2 {
            let m = last_non_ws.len();
            if matches!(
                last_non_ws[m - 2],
                ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('!'))
            ) && matches!(
                last_non_ws[m - 1],
                ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("important"))
            ) {
                important = true;
                // Find index of `!` in val_toks
                if let Some(bang_idx) = val_toks.iter().rposition(|cv| {
                    matches!(
                        cv,
                        ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('!'))
                    )
                }) {
                    val_toks = trim_ws(&val_toks[..bang_idx]);
                }
                let _ = n;
            }
        }
    }
    if val_toks.is_empty() && !property.starts_with("--") {
        return Err(());
    }
    let owned: Vec<ComponentValue<'static>> = val_toks.iter().map(cv_into_owned).collect();
    Ok(SupportsCondition::Declaration {
        property,
        value: owned,
        important,
    })
}

// ===========================================================================
// `@container` (`css-contain-3`)
// ===========================================================================

/// Physical and logical dimensions + custom properties of a matching ancestor container.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContainerMetrics {
    pub names: Vec<String>,
    pub container_type: ContainerType,
    pub width_px: f32,
    pub height_px: f32,
    pub inline_size_px: f32,
    pub block_size_px: f32,
    pub custom_properties: CustomPropertyMap,
}

/// Host hook resolving the nearest matching ancestor container for `element`.
pub trait ContainerQueryContext {
    fn query_container(&self, element: NodeId, name: Option<&str>) -> Option<ContainerMetrics>;
}

/// Default context when no layout box / container tree is attached.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoContainerContext;

impl ContainerQueryContext for NoContainerContext {
    #[inline]
    fn query_container(&self, _element: NodeId, _name: Option<&str>) -> Option<ContainerMetrics> {
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ContainerQueryExpr {
    Not(Box<ContainerQueryExpr>),
    And(Vec<ContainerQueryExpr>),
    Or(Vec<ContainerQueryExpr>),
    Size(MediaFeature),
    Style { property: String, value: String },
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContainerCondition {
    pub name: Option<String>,
    pub query: ContainerQueryExpr,
}

#[allow(clippy::result_unit_err)]
pub fn parse_container_condition(tokens: &[ComponentValue<'_>]) -> Result<ContainerCondition, ()> {
    let trimmed = trim_ws(tokens);
    if trimmed.is_empty() {
        return Err(());
    }
    let non_ws = strip_ws_refs(trimmed);
    let mut name: Option<String> = None;
    let mut query_start_idx = 0usize;

    if let Some(first) = as_ident(non_ws[0]) {
        let lower = first.to_ascii_lowercase();
        if !matches!(lower.as_str(), "not" | "and" | "or" | "none") && non_ws.len() >= 2 {
            name = Some(first.to_string());
            // Find position of second non-ws token in `trimmed`.
            let second_ptr = non_ws[1] as *const ComponentValue<'_>;
            if let Some(pos) = trimmed
                .iter()
                .position(|c| std::ptr::eq(c as *const ComponentValue<'_>, second_ptr))
            {
                query_start_idx = pos;
            }
        }
    }

    let query = parse_container_expr(&trimmed[query_start_idx..], 0)?;
    Ok(ContainerCondition { name, query })
}

fn parse_container_expr(
    tokens: &[ComponentValue<'_>],
    depth: usize,
) -> Result<ContainerQueryExpr, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    let non_ws = strip_ws_refs(tokens);
    if non_ws.is_empty() {
        return Err(());
    }
    if let Some(kw) = as_ident(non_ws[0])
        && kw.eq_ignore_ascii_case("not")
    {
        if non_ws.len() != 2 {
            return Err(());
        }
        let inner = parse_container_in_parens(non_ws[1], depth + 1)?;
        return Ok(ContainerQueryExpr::Not(Box::new(inner)));
    }

    let mut items = Vec::new();
    let mut op: Option<bool> = None;
    for (idx, &cv) in non_ws.iter().enumerate() {
        if idx % 2 == 0 {
            items.push(parse_container_in_parens(cv, depth + 1)?);
        } else {
            let kw = as_ident(cv).ok_or(())?;
            if kw.eq_ignore_ascii_case("and") {
                if op == Some(false) {
                    return Err(());
                }
                op = Some(true);
            } else if kw.eq_ignore_ascii_case("or") {
                if op == Some(true) {
                    return Err(());
                }
                op = Some(false);
            } else {
                return Err(());
            }
            if idx + 1 >= non_ws.len() {
                return Err(());
            }
        }
    }

    match (items.len(), op) {
        (1, None) => Ok(items.into_iter().next().unwrap()),
        (_, Some(true)) => Ok(ContainerQueryExpr::And(items)),
        (_, Some(false)) => Ok(ContainerQueryExpr::Or(items)),
        _ => Err(()),
    }
}

fn parse_container_in_parens(
    cv: &ComponentValue<'_>,
    depth: usize,
) -> Result<ContainerQueryExpr, ()> {
    if depth >= MAX_QUERY_DEPTH {
        return Err(());
    }
    match cv {
        ComponentValue::SimpleBlock(block) if block.kind == BlockKind::Paren => {
            let inner = trim_ws(&block.value);
            if inner.is_empty() {
                return Ok(ContainerQueryExpr::Unknown);
            }
            if let Some(first) = as_ident(&inner[0])
                && first.eq_ignore_ascii_case("not")
                && let Ok(expr) = parse_container_expr(inner, depth + 1)
            {
                return Ok(expr);
            }
            if is_paren_block(&inner[0])
                && let Ok(expr) = parse_container_expr(inner, depth + 1)
            {
                return Ok(expr);
            }
            if let Ok(feat) = parse_media_feature(inner) {
                let fname = match &feat {
                    MediaFeature::Boolean(n)
                    | MediaFeature::Plain { name: n, .. }
                    | MediaFeature::Range { name: n, .. } => n.as_str(),
                };
                let base = fname
                    .strip_prefix("min-")
                    .or_else(|| fname.strip_prefix("max-"))
                    .unwrap_or(fname);
                if matches!(
                    base,
                    "width"
                        | "height"
                        | "inline-size"
                        | "block-size"
                        | "aspect-ratio"
                        | "orientation"
                ) {
                    return Ok(ContainerQueryExpr::Size(feat));
                }
            }
            Ok(ContainerQueryExpr::Unknown)
        }
        ComponentValue::Function(f) if f.name.eq_ignore_ascii_case("style") => {
            let inner = trim_ws(&f.value);
            if let Some(colon_idx) = inner.iter().position(|c| {
                matches!(
                    c,
                    ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Colon)
                )
            }) {
                let name_toks = trim_ws(&inner[..colon_idx]);
                let val_toks = trim_ws(&inner[colon_idx + 1..]);
                if name_toks.len() == 1
                    && let Some(prop) = as_ident(&name_toks[0])
                {
                    return Ok(ContainerQueryExpr::Style {
                        property: prop.to_string(),
                        value: serialize_component_values(val_toks).trim().to_string(),
                    });
                }
            }
            Ok(ContainerQueryExpr::Unknown)
        }
        ComponentValue::Function(_) => Ok(ContainerQueryExpr::Unknown),
        _ => Err(()),
    }
}

impl ContainerCondition {
    pub fn evaluate(&self, metrics: Option<&ContainerMetrics>) -> bool {
        let Some(m) = metrics else {
            return false;
        };
        if let Some(req) = &self.name
            && !m.names.iter().any(|n| n == req)
        {
            return false;
        }
        eval_container_expr(&self.query, m).to_bool()
    }
}

fn eval_container_expr(expr: &ContainerQueryExpr, m: &ContainerMetrics) -> KleeneBool {
    match expr {
        ContainerQueryExpr::Not(inner) => eval_container_expr(inner, m).not(),
        ContainerQueryExpr::And(items) => {
            let mut acc = KleeneBool::True;
            for item in items {
                acc = acc.and(eval_container_expr(item, m));
                if acc == KleeneBool::False {
                    break;
                }
            }
            acc
        }
        ContainerQueryExpr::Or(items) => {
            let mut acc = KleeneBool::False;
            for item in items {
                acc = acc.or(eval_container_expr(item, m));
                if acc == KleeneBool::True {
                    break;
                }
            }
            acc
        }
        ContainerQueryExpr::Size(feat) => {
            if matches!(m.container_type, ContainerType::Normal) {
                return KleeneBool::Unknown;
            }
            // Map inline-size / block-size into synthetic MediaEnvironment for evaluation.
            let (w, h) = match feat {
                MediaFeature::Boolean(n)
                | MediaFeature::Plain { name: n, .. }
                | MediaFeature::Range { name: n, .. }
                    if n.contains("inline-size") || n.contains("block-size") =>
                {
                    (m.inline_size_px, m.block_size_px)
                }
                _ => (m.width_px, m.height_px),
            };
            // `inline-size` container type only answers inline-axis queries; `height` / `block-size` is Unknown.
            let feat_name = match feat {
                MediaFeature::Boolean(n)
                | MediaFeature::Plain { name: n, .. }
                | MediaFeature::Range { name: n, .. } => n.as_str(),
            };
            if m.container_type == ContainerType::InlineSize
                && (feat_name.contains("height")
                    || feat_name.contains("block-size")
                    || feat_name.contains("aspect-ratio")
                    || feat_name == "orientation")
            {
                return KleeneBool::Unknown;
            }
            let normalized = normalize_container_feature(feat);
            let env = MediaEnvironment {
                viewport_width_px: w,
                viewport_height_px: h,
                ..MediaEnvironment::default()
            };
            eval_media_feature(&normalized, &env)
        }
        ContainerQueryExpr::Style { property, value } => {
            if let Some(cv) = m.custom_properties.get(property) {
                let actual = crate::custom_props::serialize_custom_property(cv);
                KleeneBool::from_bool(actual.trim() == value.trim())
            } else {
                KleeneBool::False
            }
        }
        ContainerQueryExpr::Unknown => KleeneBool::Unknown,
    }
}

fn normalize_container_feature(feat: &MediaFeature) -> MediaFeature {
    let map_name = |n: &str| -> String {
        match n {
            "inline-size" => "width".to_string(),
            "min-inline-size" => "min-width".to_string(),
            "max-inline-size" => "max-width".to_string(),
            "block-size" => "height".to_string(),
            "min-block-size" => "min-height".to_string(),
            "max-block-size" => "max-height".to_string(),
            other => other.to_string(),
        }
    };
    match feat {
        MediaFeature::Boolean(n) => MediaFeature::Boolean(map_name(n)),
        MediaFeature::Plain { name, value } => MediaFeature::Plain {
            name: map_name(name),
            value: value.clone(),
        },
        MediaFeature::Range { name, lower, upper } => MediaFeature::Range {
            name: map_name(name),
            lower: lower.clone(),
            upper: upper.clone(),
        },
    }
}

// ---------------------------------------------------------------------------
// ComponentValue Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn is_ws(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Whitespace)
    )
}

#[inline]
pub(crate) fn is_paren_block(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::SimpleBlock(b) if b.kind == BlockKind::Paren
    )
}

#[inline]
pub(crate) fn as_ident<'a>(cv: &'a ComponentValue<'a>) -> Option<&'a str> {
    if let ComponentValue::PreservedToken(t) = cv
        && let TokenKind::Ident(s) = &t.kind
    {
        return Some(s.as_ref());
    }
    None
}

pub(crate) fn trim_ws<'a, 'b>(tokens: &'b [ComponentValue<'a>]) -> &'b [ComponentValue<'a>] {
    let mut start = 0;
    let mut end = tokens.len();
    while start < end && is_ws(&tokens[start]) {
        start += 1;
    }
    while end > start && is_ws(&tokens[end - 1]) {
        end -= 1;
    }
    &tokens[start..end]
}

fn split_top_level_commas<'a, 'b>(
    tokens: &'b [ComponentValue<'a>],
) -> Vec<&'b [ComponentValue<'a>]> {
    let mut parts = Vec::new();
    let mut start = 0;
    for (idx, cv) in tokens.iter().enumerate() {
        if matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
        ) {
            parts.push(&tokens[start..idx]);
            start = idx + 1;
        }
    }
    parts.push(&tokens[start..]);
    parts
}

pub(crate) fn cv_into_owned(cv: &ComponentValue<'_>) -> ComponentValue<'static> {
    match cv {
        ComponentValue::PreservedToken(t) => ComponentValue::PreservedToken(t.clone().into_owned()),
        ComponentValue::SimpleBlock(b) => ComponentValue::SimpleBlock(css_syntax::SimpleBlock {
            kind: b.kind,
            value: b.value.iter().map(cv_into_owned).collect(),
            span: b.span,
        }),
        ComponentValue::Function(f) => ComponentValue::Function(css_syntax::Function {
            name: std::borrow::Cow::Owned(f.name.as_ref().to_string()),
            value: f.value.iter().map(cv_into_owned).collect(),
            span: f.span,
        }),
    }
}

#[allow(dead_code)]
fn _unused_angle_unit(_u: AngleUnit) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_props::CustomPropertyValue;
    use css_syntax::parse_list_of_component_values;

    #[test]
    fn media_query_types_logic_and_ranges() {
        let env = MediaEnvironment {
            media_type: MediaType::Screen,
            viewport_width_px: 800.0,
            viewport_height_px: 600.0,
            device_pixel_ratio: 2.0,
            prefers_color_scheme: ColorSchemePreference::Dark,
            prefers_reduced_motion: ReducedMotionPreference::Reduce,
            ..MediaEnvironment::default()
        };

        assert!(parse_media_query_list(&parse_list_of_component_values("")).matches(&env));
        assert!(parse_media_query_list(&parse_list_of_component_values("screen")).matches(&env));
        assert!(!parse_media_query_list(&parse_list_of_component_values("print")).matches(&env));
        assert!(parse_media_query_list(&parse_list_of_component_values("not print")).matches(&env));
        assert!(
            parse_media_query_list(&parse_list_of_component_values(
                "screen and (min-width: 700px) and (max-width: 900px)"
            ))
            .matches(&env)
        );
        assert!(
            parse_media_query_list(&parse_list_of_component_values(
                "(600px <= width <= 1000px)"
            ))
            .matches(&env)
        );
        assert!(
            !parse_media_query_list(&parse_list_of_component_values(
                "(900px <= width <= 1000px)"
            ))
            .matches(&env)
        );
        assert!(
            parse_media_query_list(&parse_list_of_component_values(
                "(orientation: landscape) and (prefers-color-scheme: dark)"
            ))
            .matches(&env)
        );
        assert!(
            parse_media_query_list(&parse_list_of_component_values("(resolution: 2dppx)"))
                .matches(&env)
        );
        assert!(
            parse_media_query_list(&parse_list_of_component_values("(aspect-ratio: 4 / 3)"))
                .matches(&env)
        );
        // Kleene unknown logic
        assert!(
            parse_media_query_list(&parse_list_of_component_values(
                "(unknown-feature) or (width >= 500px)"
            ))
            .matches(&env)
        );
        assert!(
            !parse_media_query_list(&parse_list_of_component_values("not (unknown-feature)"))
                .matches(&env)
        );
    }

    #[test]
    fn supports_selector_custom_prop_and_import_conditions() {
        assert!(
            parse_supports_condition(&parse_list_of_component_values("(--custom: 10px)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            parse_supports_condition(&parse_list_of_component_values("selector(div > p.active)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            !parse_supports_condition(&parse_list_of_component_values("selector(:not-a-pseudo)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            parse_supports_condition(&parse_list_of_component_values(
                "(not (selector(:bogus))) and (--ok: red)"
            ))
            .unwrap()
            .evaluate()
        );
        assert!(
            parse_import_supports_arg(&parse_list_of_component_values("font-tech(color-COLRv1)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            !parse_import_supports_arg(&parse_list_of_component_values("font-format(invalid)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            parse_import_supports_arg(&parse_list_of_component_values("at-rule(@media)"))
                .unwrap()
                .evaluate()
        );
        assert!(
            !parse_import_supports_arg(&parse_list_of_component_values("at-rule(@bogus)"))
                .unwrap()
                .evaluate()
        );
        assert!(parse_import_supports_arg(&parse_list_of_component_values("()")).is_err());
        assert!(
            parse_import_supports_arg(&parse_list_of_component_values("supports(display:block)"))
                .is_err()
        );
    }

    #[test]
    fn container_query_size_and_style_evaluation() {
        let mut custom = CustomPropertyMap::new();
        custom.insert(
            "--theme".to_string(),
            CustomPropertyValue::Tokens(
                parse_list_of_component_values("compact")
                    .iter()
                    .map(cv_into_owned)
                    .collect(),
            ),
        );
        let metrics = ContainerMetrics {
            names: vec!["sidebar".to_string()],
            container_type: ContainerType::InlineSize,
            width_px: 420.0,
            height_px: 900.0,
            inline_size_px: 420.0,
            block_size_px: 900.0,
            custom_properties: custom,
        };

        let cond_match = parse_container_condition(&parse_list_of_component_values(
            "sidebar (inline-size >= 400px)",
        ))
        .unwrap();
        assert!(cond_match.evaluate(Some(&metrics)));

        let cond_wrong_name = parse_container_condition(&parse_list_of_component_values(
            "main (inline-size >= 400px)",
        ))
        .unwrap();
        assert!(!cond_wrong_name.evaluate(Some(&metrics)));

        // InlineSize container cannot resolve block-size -> Unknown -> false
        let cond_block =
            parse_container_condition(&parse_list_of_component_values("(block-size >= 100px)"))
                .unwrap();
        assert!(!cond_block.evaluate(Some(&metrics)));

        let cond_style =
            parse_container_condition(&parse_list_of_component_values("style(--theme: compact)"))
                .unwrap();
        assert!(cond_style.evaluate(Some(&metrics)));
    }
}
