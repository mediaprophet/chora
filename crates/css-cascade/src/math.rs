//! Clean-room W3C CSS Values and Units Level 4 §10 Mathematical Expressions.

use crate::ValueEvalContext;
use crate::values::{
    AngleUnit, DimensionUnit, LengthUnit, TimeUnit, dimension_unit_from_str,
    resolve_length_unit_f64,
};
use css_syntax::{ComponentValue, TokenKind};
use std::f64::consts::{E, PI};

/// Maximum recursion depth for nested math expressions.
pub const MAX_CALC_DEPTH: usize = 64;

/// Maximum terms in a single calculation per CSS Values 4 §10.2 (generous bound).
const MAX_CALC_TERMS: usize = 512;

/// Dimensional category tracked by CSS Values 4 §10.4 type-checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CalcType {
    Number,
    Percent,
    Length,
    Angle,
    Time,
    Resolution,
    LengthOrPercent,
}

/// Canonical resolved numeric output from a math expression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CalcResolved {
    Number(f64),
    Px(f64),
    Percent(f64),
    Deg(f64),
    Sec(f64),
    Dppx(f64),
    /// Unresolved linear combination `px + pct_of_basis` when `%` basis is deferred to layout.
    LengthPercent {
        px: f64,
        percent: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum CalcExpr {
    Number(f64),
    Percentage(f64),
    Dimension {
        value: f64,
        unit: crate::values::DimensionUnit,
    },
    Sum(Vec<CalcExpr>),
    Product(Vec<CalcExpr>),
    Negate(Box<CalcExpr>),
    Invert(Box<CalcExpr>),
    Min(Vec<CalcExpr>),
    Max(Vec<CalcExpr>),
    Clamp {
        min: Box<CalcExpr>,
        val: Box<CalcExpr>,
        max: Box<CalcExpr>,
    },
    Abs(Box<CalcExpr>),
    Sign(Box<CalcExpr>),
    Round {
        strategy: RoundStrategy,
        a: Box<CalcExpr>,
        b: Option<Box<CalcExpr>>,
    },
    Mod(Box<CalcExpr>, Box<CalcExpr>),
    Rem(Box<CalcExpr>, Box<CalcExpr>),
    Sin(Box<CalcExpr>),
    Cos(Box<CalcExpr>),
    Tan(Box<CalcExpr>),
    Asin(Box<CalcExpr>),
    Acos(Box<CalcExpr>),
    Atan(Box<CalcExpr>),
    Atan2(Box<CalcExpr>, Box<CalcExpr>),
    Pow(Box<CalcExpr>, Box<CalcExpr>),
    Sqrt(Box<CalcExpr>),
    Hypot(Vec<CalcExpr>),
    Log(Box<CalcExpr>, Option<Box<CalcExpr>>),
    Exp(Box<CalcExpr>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RoundStrategy {
    #[default]
    Nearest,
    Up,
    Down,
    ToZero,
}

pub fn is_math_function_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "calc"
            | "min"
            | "max"
            | "clamp"
            | "round"
            | "mod"
            | "rem"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "atan2"
            | "pow"
            | "sqrt"
            | "hypot"
            | "log"
            | "exp"
            | "abs"
            | "sign"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BaseDim {
    Length,
    Angle,
    Time,
    Resolution,
    Fr,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DimVec {
    length: i8,
    angle: i8,
    time: i8,
    resolution: i8,
    fr: i8,
    percent: i8,
    percent_hint: Option<BaseDim>,
}

impl DimVec {
    const NUMBER: Self = Self {
        length: 0,
        angle: 0,
        time: 0,
        resolution: 0,
        fr: 0,
        percent: 0,
        percent_hint: None,
    };
    const PERCENT: Self = Self {
        percent: 1,
        ..Self::NUMBER
    };
    const LENGTH: Self = Self {
        length: 1,
        ..Self::NUMBER
    };
    const ANGLE: Self = Self {
        angle: 1,
        ..Self::NUMBER
    };
    const TIME: Self = Self {
        time: 1,
        ..Self::NUMBER
    };
    const RESOLUTION: Self = Self {
        resolution: 1,
        ..Self::NUMBER
    };
    const FR: Self = Self {
        fr: 1,
        ..Self::NUMBER
    };

    fn is_number(self) -> bool {
        self.length == 0
            && self.angle == 0
            && self.time == 0
            && self.resolution == 0
            && self.fr == 0
            && self.percent == 0
    }

    fn is_pure_percent(self) -> bool {
        self.length == 0
            && self.angle == 0
            && self.time == 0
            && self.resolution == 0
            && self.fr == 0
            && self.percent == 1
    }

    fn pure_base_dim(self) -> Option<BaseDim> {
        let count = i32::from(self.length != 0)
            + i32::from(self.angle != 0)
            + i32::from(self.time != 0)
            + i32::from(self.resolution != 0)
            + i32::from(self.fr != 0);
        if count != 1 || self.percent != 0 {
            return None;
        }
        if self.length == 1 {
            Some(BaseDim::Length)
        } else if self.angle == 1 {
            Some(BaseDim::Angle)
        } else if self.time == 1 {
            Some(BaseDim::Time)
        } else if self.resolution == 1 {
            Some(BaseDim::Resolution)
        } else if self.fr == 1 {
            Some(BaseDim::Fr)
        } else {
            None
        }
    }

    fn from_unit(unit: DimensionUnit) -> Self {
        match unit {
            DimensionUnit::Length(_) => Self::LENGTH,
            DimensionUnit::Angle(_) => Self::ANGLE,
            DimensionUnit::Time(_) => Self::TIME,
            DimensionUnit::Fr => Self::FR,
            DimensionUnit::Dppx | DimensionUnit::Dpi | DimensionUnit::Dpcm => Self::RESOLUTION,
        }
    }

    fn add_consistent(self, other: Self, allow_percent_mix: bool) -> Result<Self, ()> {
        if self == other {
            return Ok(self);
        }
        if !allow_percent_mix {
            return Err(());
        }
        if self.is_pure_percent()
            && let Some(base) = other.pure_base_dim()
        {
            let mut out = other;
            out.percent_hint = Some(base);
            return Ok(out);
        }
        if other.is_pure_percent()
            && let Some(base) = self.pure_base_dim()
        {
            let mut out = self;
            out.percent_hint = Some(base);
            return Ok(out);
        }
        if let Some(base) = self.percent_hint
            && (other.is_pure_percent() || other.pure_base_dim() == Some(base))
        {
            return Ok(self);
        }
        if let Some(base) = other.percent_hint
            && (self.is_pure_percent() || self.pure_base_dim() == Some(base))
        {
            return Ok(other);
        }
        Err(())
    }

    fn mul(self, other: Self) -> Result<Self, ()> {
        // Disallow mixing a resolved percent_hint with incompatible dimensions arbitrarily
        if self.percent_hint.is_some() && other.percent_hint.is_some() {
            return Err(());
        }
        let hint = if other.is_number() {
            self.percent_hint
        } else if self.is_number() {
            other.percent_hint
        } else {
            None
        };
        Ok(Self {
            length: self.length.checked_add(other.length).ok_or(())?,
            angle: self.angle.checked_add(other.angle).ok_or(())?,
            time: self.time.checked_add(other.time).ok_or(())?,
            resolution: self.resolution.checked_add(other.resolution).ok_or(())?,
            fr: self.fr.checked_add(other.fr).ok_or(())?,
            percent: self.percent.checked_add(other.percent).ok_or(())?,
            percent_hint: hint,
        })
    }

    fn div(self, other: Self) -> Result<Self, ()> {
        if other.percent_hint.is_some() {
            return Err(());
        }
        let hint = if other.is_number() {
            self.percent_hint
        } else {
            None
        };
        Ok(Self {
            length: self.length.checked_sub(other.length).ok_or(())?,
            angle: self.angle.checked_sub(other.angle).ok_or(())?,
            time: self.time.checked_sub(other.time).ok_or(())?,
            resolution: self.resolution.checked_sub(other.resolution).ok_or(())?,
            fr: self.fr.checked_sub(other.fr).ok_or(())?,
            percent: self.percent.checked_sub(other.percent).ok_or(())?,
            percent_hint: hint,
        })
    }

    fn matches_expected(self, expected: CalcType) -> bool {
        match expected {
            CalcType::Number => self.is_number(),
            CalcType::Percent => self.is_pure_percent(),
            CalcType::Length => self == Self::LENGTH,
            CalcType::Angle => self == Self::ANGLE,
            CalcType::Time => self == Self::TIME,
            CalcType::Resolution => self == Self::RESOLUTION,
            CalcType::LengthOrPercent => {
                self == Self::LENGTH
                    || self.is_pure_percent()
                    || (self.length == 1
                        && self.angle == 0
                        && self.time == 0
                        && self.resolution == 0
                        && self.fr == 0
                        && self.percent == 0
                        && self.percent_hint == Some(BaseDim::Length))
            }
        }
    }
}

struct ParseState {
    depth: usize,
    terms: usize,
}

impl ParseState {
    fn enter(&mut self) -> Result<(), ()> {
        self.depth += 1;
        if self.depth > MAX_CALC_DEPTH {
            return Err(());
        }
        Ok(())
    }

    fn exit(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn count_term(&mut self) -> Result<(), ()> {
        self.terms += 1;
        if self.terms > MAX_CALC_TERMS {
            return Err(());
        }
        Ok(())
    }
}

#[allow(clippy::result_unit_err)]
pub fn parse_math_function(
    name: &str,
    args: &[ComponentValue<'_>],
    expected: CalcType,
) -> Result<CalcExpr, ()> {
    let mut state = ParseState { depth: 0, terms: 0 };
    let (expr, dim) = parse_math_fn_inner(name, args, expected, &mut state)?;
    if !dim.matches_expected(expected) {
        return Err(());
    }
    Ok(expr)
}

fn split_top_level_commas<'a, 'b>(
    values: &'b [ComponentValue<'a>],
) -> Result<Vec<&'b [ComponentValue<'a>]>, ()> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (idx, cv) in values.iter().enumerate() {
        if let ComponentValue::PreservedToken(tok) = cv
            && matches!(tok.kind, TokenKind::Comma)
        {
            parts.push(&values[start..idx]);
            start = idx + 1;
        }
    }
    parts.push(&values[start..]);
    Ok(parts)
}

fn trim_ws<'a, 'b>(values: &'b [ComponentValue<'a>]) -> &'b [ComponentValue<'a>] {
    crate::values::trim_whitespace(values)
}

fn allow_percent_mix_for(expected: CalcType) -> bool {
    matches!(expected, CalcType::LengthOrPercent)
}

fn parse_math_fn_inner(
    name: &str,
    args: &[ComponentValue<'_>],
    expected: CalcType,
    state: &mut ParseState,
) -> Result<(CalcExpr, DimVec), ()> {
    state.enter()?;
    let res = parse_math_fn_dispatch(name, args, expected, state);
    state.exit();
    res
}

fn parse_math_fn_dispatch(
    name: &str,
    args: &[ComponentValue<'_>],
    expected: CalcType,
    state: &mut ParseState,
) -> Result<(CalcExpr, DimVec), ()> {
    let lower = name.to_ascii_lowercase();
    let parts = split_top_level_commas(args)?;
    let mix = allow_percent_mix_for(expected);

    match lower.as_str() {
        "calc" => {
            if parts.len() != 1 {
                return Err(());
            }
            parse_calc_sum(parts[0], expected, state)
        }
        "min" | "max" => {
            if parts.is_empty() {
                return Err(());
            }
            let mut exprs = Vec::with_capacity(parts.len());
            let mut acc_dim: Option<DimVec> = None;
            for p in parts {
                let (e, d) = parse_calc_sum(p, expected, state)?;
                acc_dim = Some(match acc_dim {
                    None => d,
                    Some(prev) => prev.add_consistent(d, true)?,
                });
                exprs.push(e);
            }
            let dim = acc_dim.ok_or(())?;
            let expr = if lower == "min" {
                CalcExpr::Min(exprs)
            } else {
                CalcExpr::Max(exprs)
            };
            Ok((expr, dim))
        }
        "clamp" => {
            if parts.len() != 3 {
                return Err(());
            }
            let (val_expr, val_dim) = parse_calc_sum(parts[1], expected, state)?;
            let is_none = |slice: &[ComponentValue<'_>]| {
                let t = trim_ws(slice);
                matches!(
                    t,
                    [ComponentValue::PreservedToken(tok)]
                        if matches!(&tok.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("none"))
                )
            };
            let (min_expr, mut dim) = if is_none(parts[0]) {
                (make_typed_infinity(val_dim, f64::NEG_INFINITY)?, val_dim)
            } else {
                let (e, d) = parse_calc_sum(parts[0], expected, state)?;
                let merged = val_dim.add_consistent(d, true)?;
                (e, merged)
            };
            let max_expr = if is_none(parts[2]) {
                make_typed_infinity(dim, f64::INFINITY)?
            } else {
                let (e, d) = parse_calc_sum(parts[2], expected, state)?;
                dim = dim.add_consistent(d, true)?;
                e
            };
            // Ensure min/max if `none` was used on min while max had percent_hint
            if is_none(parts[0]) && dim.percent_hint.is_some() && !is_none(parts[2]) {
                let _ = &dim;
            }
            Ok((
                CalcExpr::Clamp {
                    min: Box::new(min_expr),
                    val: Box::new(val_expr),
                    max: Box::new(max_expr),
                },
                dim,
            ))
        }
        "abs" => {
            if parts.len() != 1 {
                return Err(());
            }
            let (e, d) = parse_calc_sum(parts[0], expected, state)?;
            Ok((CalcExpr::Abs(Box::new(e)), d))
        }
        "sign" => {
            if parts.len() != 1 {
                return Err(());
            }
            // Note: `sign(10px - 1%)` mixes length and percent even inside a `Number` outer expectation.
            let (e, d) = parse_calc_sum(parts[0], CalcType::LengthOrPercent, state)?;
            let _ = d
                .pure_base_dim()
                .or_else(|| {
                    if d.is_number() || d.is_pure_percent() || d.percent_hint.is_some() {
                        Some(BaseDim::Length)
                    } else {
                        None
                    }
                })
                .ok_or(())?;
            Ok((CalcExpr::Sign(Box::new(e)), DimVec::NUMBER))
        }
        "round" => {
            if parts.is_empty() || parts.len() > 3 {
                return Err(());
            }
            let (strategy, idx) = match parse_round_strategy(parts[0]) {
                Some(s) => (s, 1),
                None => (RoundStrategy::Nearest, 0),
            };
            let rem = &parts[idx..];
            if rem.is_empty() || rem.len() > 2 {
                return Err(());
            }
            let (a, da) = parse_calc_sum(rem[0], expected, state)?;
            if rem.len() == 1 {
                if !da.is_number() {
                    return Err(());
                }
                Ok((
                    CalcExpr::Round {
                        strategy,
                        a: Box::new(a),
                        b: None,
                    },
                    DimVec::NUMBER,
                ))
            } else {
                let (b, db) = parse_calc_sum(rem[1], expected, state)?;
                let d = da.add_consistent(db, mix || true)?;
                Ok((
                    CalcExpr::Round {
                        strategy,
                        a: Box::new(a),
                        b: Some(Box::new(b)),
                    },
                    d,
                ))
            }
        }
        "mod" | "rem" => {
            if parts.len() != 2 {
                return Err(());
            }
            let (a, da) = parse_calc_sum(parts[0], expected, state)?;
            let (b, db) = parse_calc_sum(parts[1], expected, state)?;
            let d = da.add_consistent(db, true)?;
            let expr = if lower == "mod" {
                CalcExpr::Mod(Box::new(a), Box::new(b))
            } else {
                CalcExpr::Rem(Box::new(a), Box::new(b))
            };
            Ok((expr, d))
        }
        "sin" | "cos" | "tan" => {
            if parts.len() != 1 {
                return Err(());
            }
            let (e, d) = parse_calc_sum(parts[0], CalcType::Angle, state)?;
            if !d.is_number() && d != DimVec::ANGLE {
                return Err(());
            }
            let expr = match lower.as_str() {
                "sin" => CalcExpr::Sin(Box::new(e)),
                "cos" => CalcExpr::Cos(Box::new(e)),
                _ => CalcExpr::Tan(Box::new(e)),
            };
            Ok((expr, DimVec::NUMBER))
        }
        "asin" | "acos" | "atan" => {
            if parts.len() != 1 {
                return Err(());
            }
            let (e, d) = parse_calc_sum(parts[0], CalcType::Number, state)?;
            if !d.is_number() {
                return Err(());
            }
            let expr = match lower.as_str() {
                "asin" => CalcExpr::Asin(Box::new(e)),
                "acos" => CalcExpr::Acos(Box::new(e)),
                _ => CalcExpr::Atan(Box::new(e)),
            };
            Ok((expr, DimVec::ANGLE))
        }
        "atan2" => {
            if parts.len() != 2 {
                return Err(());
            }
            let (y, dy) = parse_calc_sum(parts[0], CalcType::LengthOrPercent, state)?;
            let (x, dx) = parse_calc_sum(parts[1], CalcType::LengthOrPercent, state)?;
            let _ = dy.add_consistent(dx, true)?;
            Ok((CalcExpr::Atan2(Box::new(y), Box::new(x)), DimVec::ANGLE))
        }
        "pow" => {
            if parts.len() != 2 {
                return Err(());
            }
            let (a, da) = parse_calc_sum(parts[0], CalcType::Number, state)?;
            let (b, db) = parse_calc_sum(parts[1], CalcType::Number, state)?;
            if !da.is_number() || !db.is_number() {
                return Err(());
            }
            Ok((CalcExpr::Pow(Box::new(a), Box::new(b)), DimVec::NUMBER))
        }
        "sqrt" | "exp" => {
            if parts.len() != 1 {
                return Err(());
            }
            let (a, da) = parse_calc_sum(parts[0], CalcType::Number, state)?;
            if !da.is_number() {
                return Err(());
            }
            let expr = if lower == "sqrt" {
                CalcExpr::Sqrt(Box::new(a))
            } else {
                CalcExpr::Exp(Box::new(a))
            };
            Ok((expr, DimVec::NUMBER))
        }
        "log" => {
            if parts.is_empty() || parts.len() > 2 {
                return Err(());
            }
            let (a, da) = parse_calc_sum(parts[0], CalcType::Number, state)?;
            if !da.is_number() {
                return Err(());
            }
            let base = if parts.len() == 2 {
                let (b, db) = parse_calc_sum(parts[1], CalcType::Number, state)?;
                if !db.is_number() {
                    return Err(());
                }
                Some(Box::new(b))
            } else {
                None
            };
            Ok((CalcExpr::Log(Box::new(a), base), DimVec::NUMBER))
        }
        "hypot" => {
            if parts.is_empty() {
                return Err(());
            }
            let mut exprs = Vec::with_capacity(parts.len());
            let mut acc_dim: Option<DimVec> = None;
            for p in parts {
                let (e, d) = parse_calc_sum(p, expected, state)?;
                acc_dim = Some(match acc_dim {
                    None => d,
                    Some(prev) => prev.add_consistent(d, true)?,
                });
                exprs.push(e);
            }
            Ok((CalcExpr::Hypot(exprs), acc_dim.ok_or(())?))
        }
        _ => Err(()),
    }
}

fn make_typed_infinity(dim: DimVec, inf: f64) -> Result<CalcExpr, ()> {
    if dim.is_number() {
        Ok(CalcExpr::Number(inf))
    } else if dim.is_pure_percent() {
        Ok(CalcExpr::Percentage(inf))
    } else if dim == DimVec::LENGTH || dim.percent_hint == Some(BaseDim::Length) {
        Ok(CalcExpr::Dimension {
            value: inf,
            unit: DimensionUnit::Length(LengthUnit::Px),
        })
    } else if dim == DimVec::ANGLE {
        Ok(CalcExpr::Dimension {
            value: inf,
            unit: DimensionUnit::Angle(AngleUnit::Deg),
        })
    } else if dim == DimVec::TIME {
        Ok(CalcExpr::Dimension {
            value: inf,
            unit: DimensionUnit::Time(TimeUnit::S),
        })
    } else if dim == DimVec::RESOLUTION {
        Ok(CalcExpr::Dimension {
            value: inf,
            unit: DimensionUnit::Dppx,
        })
    } else {
        Err(())
    }
}

fn parse_round_strategy(slice: &[ComponentValue<'_>]) -> Option<RoundStrategy> {
    let t = trim_ws(slice);
    let [ComponentValue::PreservedToken(tok)] = t else {
        return None;
    };
    let TokenKind::Ident(s) = &tok.kind else {
        return None;
    };
    match s.to_ascii_lowercase().as_str() {
        "nearest" => Some(RoundStrategy::Nearest),
        "up" => Some(RoundStrategy::Up),
        "down" => Some(RoundStrategy::Down),
        "to-zero" => Some(RoundStrategy::ToZero),
        _ => None,
    }
}

fn parse_calc_sum(
    slice: &[ComponentValue<'_>],
    expected: CalcType,
    state: &mut ParseState,
) -> Result<(CalcExpr, DimVec), ()> {
    let tokens = trim_ws(slice);
    if tokens.is_empty() {
        return Err(());
    }

    // Split on top-level '+' or '-' surrounded by whitespace per CSS Values 4 §10.2.
    let mut terms: Vec<(bool, &[ComponentValue<'_>])> = Vec::new();
    let mut start = 0usize;
    let mut next_neg = false;
    let mut i = 0usize;
    while i < tokens.len() {
        if let ComponentValue::PreservedToken(tok) = &tokens[i]
            && matches!(tok.kind, TokenKind::Delim('+' | '-'))
        {
            let has_ws_before = i > 0
                && matches!(
                    &tokens[i - 1],
                    ComponentValue::PreservedToken(t) if t.kind.is_whitespace()
                );
            let has_ws_after = i + 1 < tokens.len()
                && matches!(
                    &tokens[i + 1],
                    ComponentValue::PreservedToken(t) if t.kind.is_whitespace()
                );
            if has_ws_before && has_ws_after {
                terms.push((next_neg, &tokens[start..i]));
                next_neg = matches!(tok.kind, TokenKind::Delim('-'));
                start = i + 1;
            }
        }
        i += 1;
    }
    terms.push((next_neg, &tokens[start..]));

    if terms.len() == 1 && !terms[0].0 {
        return parse_calc_product(terms[0].1, expected, state);
    }

    let mix = allow_percent_mix_for(expected);
    let mut sum_exprs = Vec::with_capacity(terms.len());
    let mut acc_dim: Option<DimVec> = None;
    for (neg, sub) in terms {
        let (e, d) = parse_calc_product(sub, expected, state)?;
        acc_dim = Some(match acc_dim {
            None => d,
            Some(prev) => prev.add_consistent(d, mix)?,
        });
        sum_exprs.push(if neg {
            CalcExpr::Negate(Box::new(e))
        } else {
            e
        });
    }
    Ok((CalcExpr::Sum(sum_exprs), acc_dim.ok_or(())?))
}

fn parse_calc_product(
    slice: &[ComponentValue<'_>],
    expected: CalcType,
    state: &mut ParseState,
) -> Result<(CalcExpr, DimVec), ()> {
    let tokens = trim_ws(slice);
    if tokens.is_empty() {
        return Err(());
    }

    let mut factors: Vec<(bool, &[ComponentValue<'_>])> = Vec::new();
    let mut start = 0usize;
    let mut next_inv = false;
    for (i, cv) in tokens.iter().enumerate() {
        if let ComponentValue::PreservedToken(tok) = cv
            && matches!(tok.kind, TokenKind::Delim('*' | '/'))
        {
            factors.push((next_inv, &tokens[start..i]));
            next_inv = matches!(tok.kind, TokenKind::Delim('/'));
            start = i + 1;
        }
    }
    factors.push((next_inv, &tokens[start..]));

    if factors.len() == 1 && !factors[0].0 {
        return parse_calc_value(factors[0].1, expected, state);
    }

    let mut prod_exprs = Vec::with_capacity(factors.len());
    let mut acc_dim: Option<DimVec> = None;
    for (inv, sub) in factors {
        let (e, d) = parse_calc_value(sub, expected, state)?;
        acc_dim = Some(match acc_dim {
            None => {
                if inv {
                    return Err(());
                }
                d
            }
            Some(prev) => {
                if inv {
                    prev.div(d)?
                } else {
                    prev.mul(d)?
                }
            }
        });
        prod_exprs.push(if inv {
            CalcExpr::Invert(Box::new(e))
        } else {
            e
        });
    }
    Ok((CalcExpr::Product(prod_exprs), acc_dim.ok_or(())?))
}

fn parse_calc_value(
    slice: &[ComponentValue<'_>],
    expected: CalcType,
    state: &mut ParseState,
) -> Result<(CalcExpr, DimVec), ()> {
    let tokens = trim_ws(slice);
    if tokens.is_empty() {
        return Err(());
    }
    // Support leading `+` / `-` delim before paren or ident/function without whitespace (e.g. `-(10px)`)
    if tokens.len() >= 2
        && let ComponentValue::PreservedToken(tok) = &tokens[0]
        && matches!(tok.kind, TokenKind::Delim('+' | '-'))
    {
        let neg = matches!(tok.kind, TokenKind::Delim('-'));
        let (inner, dim) = parse_calc_value(&tokens[1..], expected, state)?;
        return Ok((
            if neg {
                CalcExpr::Negate(Box::new(inner))
            } else {
                inner
            },
            dim,
        ));
    }

    if tokens.len() != 1 {
        return Err(());
    }
    state.count_term()?;
    match &tokens[0] {
        ComponentValue::PreservedToken(tok) => match &tok.kind {
            TokenKind::Number(n) => Ok((CalcExpr::Number(n.value), DimVec::NUMBER)),
            TokenKind::Percentage(n) => Ok((CalcExpr::Percentage(n.value), DimVec::PERCENT)),
            TokenKind::Dimension { num, unit } => {
                let du = dimension_unit_from_str(unit).ok_or(())?;
                let dim = DimVec::from_unit(du);
                Ok((
                    CalcExpr::Dimension {
                        value: num.value,
                        unit: du,
                    },
                    dim,
                ))
            }
            TokenKind::Ident(s) => match s.to_ascii_lowercase().as_str() {
                "e" => Ok((CalcExpr::Number(E), DimVec::NUMBER)),
                "pi" => Ok((CalcExpr::Number(PI), DimVec::NUMBER)),
                "infinity" => Ok((CalcExpr::Number(f64::INFINITY), DimVec::NUMBER)),
                "-infinity" => Ok((CalcExpr::Number(f64::NEG_INFINITY), DimVec::NUMBER)),
                "nan" => Ok((CalcExpr::Number(f64::NAN), DimVec::NUMBER)),
                _ => Err(()),
            },
            _ => Err(()),
        },
        ComponentValue::SimpleBlock(block) => {
            if block.kind != css_syntax::BlockKind::Paren {
                return Err(());
            }
            state.enter()?;
            let res = parse_calc_sum(&block.value, expected, state);
            state.exit();
            res
        }
        ComponentValue::Function(func) => {
            if !is_math_function_name(&func.name) {
                return Err(());
            }
            parse_math_fn_inner(&func.name, &func.value, expected, state)
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum EvalVal {
    Number(f64),
    Px(f64),
    Percent(f64),
    Deg(f64),
    Sec(f64),
    Dppx(f64),
    LengthPercent { px: f64, percent: f64 },
}

impl EvalVal {
    fn has_nan(self) -> bool {
        match self {
            Self::Number(v)
            | Self::Px(v)
            | Self::Percent(v)
            | Self::Deg(v)
            | Self::Sec(v)
            | Self::Dppx(v) => v.is_nan(),
            Self::LengthPercent { px, percent } => px.is_nan() || percent.is_nan(),
        }
    }

    fn as_scalar_or_err(self) -> Result<f64, ()> {
        match self {
            Self::Number(v)
            | Self::Px(v)
            | Self::Percent(v)
            | Self::Deg(v)
            | Self::Sec(v)
            | Self::Dppx(v) => Ok(v),
            Self::LengthPercent { px, percent } => {
                if px.is_nan() || percent.is_nan() {
                    Ok(f64::NAN)
                } else if percent == 0.0 {
                    Ok(px)
                } else if px == 0.0 {
                    // Only usable if comparing against another percentage; mixed requires basis.
                    Err(())
                } else {
                    Err(())
                }
            }
        }
    }

    fn into_resolved(self, expected: CalcType) -> Result<CalcResolved, ()> {
        if self.has_nan() {
            return Ok(match expected {
                CalcType::Number => CalcResolved::Number(f64::NAN),
                CalcType::Percent => CalcResolved::Percent(f64::NAN),
                CalcType::Length | CalcType::LengthOrPercent => CalcResolved::Px(f64::NAN),
                CalcType::Angle => CalcResolved::Deg(f64::NAN),
                CalcType::Time => CalcResolved::Sec(f64::NAN),
                CalcType::Resolution => CalcResolved::Dppx(f64::NAN),
            });
        }
        match self {
            Self::Number(v) => {
                if expected == CalcType::Number {
                    Ok(CalcResolved::Number(v))
                } else {
                    Err(())
                }
            }
            Self::Px(v) => match expected {
                CalcType::Length | CalcType::LengthOrPercent => Ok(CalcResolved::Px(v)),
                _ => Err(()),
            },
            Self::Percent(v) => match expected {
                CalcType::Percent => Ok(CalcResolved::Percent(v)),
                CalcType::LengthOrPercent => Ok(CalcResolved::Percent(v)),
                _ => Err(()),
            },
            Self::Deg(v) => {
                if expected == CalcType::Angle {
                    Ok(CalcResolved::Deg(v))
                } else {
                    Err(())
                }
            }
            Self::Sec(v) => {
                if expected == CalcType::Time {
                    Ok(CalcResolved::Sec(v))
                } else {
                    Err(())
                }
            }
            Self::Dppx(v) => {
                if expected == CalcType::Resolution {
                    Ok(CalcResolved::Dppx(v))
                } else {
                    Err(())
                }
            }
            Self::LengthPercent { px, percent } => {
                if !matches!(expected, CalcType::LengthOrPercent | CalcType::Length) {
                    return Err(());
                }
                if px.is_infinite() && percent.is_infinite() && px.signum() != percent.signum() {
                    return Ok(CalcResolved::Px(f64::NAN));
                }
                if px.is_infinite() && percent == 0.0 {
                    return Ok(CalcResolved::Px(px));
                }
                if percent.is_infinite() && px == 0.0 {
                    return Ok(CalcResolved::Px(percent));
                }
                if px.is_infinite() || percent.is_infinite() {
                    let inf = if px.is_infinite() { px } else { percent };
                    return Ok(CalcResolved::Px(inf));
                }
                Ok(CalcResolved::LengthPercent { px, percent })
            }
        }
    }
}

#[allow(clippy::result_unit_err)]
pub fn eval_calc(
    expr: &CalcExpr,
    ctx: &ValueEvalContext,
    percent_basis: Option<f32>,
    expected: CalcType,
) -> Result<CalcResolved, ()> {
    let v = eval_inner(expr, ctx, percent_basis, expected, 0)?;
    v.into_resolved(expected)
}

fn eval_inner(
    expr: &CalcExpr,
    ctx: &ValueEvalContext,
    percent_basis: Option<f32>,
    expected: CalcType,
    depth: usize,
) -> Result<EvalVal, ()> {
    if depth > MAX_CALC_DEPTH {
        return Err(());
    }
    let next = depth + 1;
    match expr {
        CalcExpr::Number(n) => Ok(EvalVal::Number(*n)),
        CalcExpr::Percentage(p) => {
            if let Some(basis) = percent_basis
                && matches!(expected, CalcType::Length | CalcType::LengthOrPercent)
            {
                Ok(EvalVal::Px(*p * f64::from(basis) / 100.0))
            } else if expected == CalcType::LengthOrPercent {
                Ok(EvalVal::LengthPercent {
                    px: 0.0,
                    percent: *p,
                })
            } else {
                Ok(EvalVal::Percent(*p))
            }
        }
        CalcExpr::Dimension { value, unit } => match unit {
            DimensionUnit::Length(lu) => Ok(EvalVal::Px(resolve_length_unit_f64(*value, *lu, ctx))),
            DimensionUnit::Angle(au) => {
                let deg = match au {
                    AngleUnit::Deg => *value,
                    AngleUnit::Rad => value.to_degrees(),
                    AngleUnit::Grad => *value * 0.9,
                    AngleUnit::Turn => *value * 360.0,
                };
                Ok(EvalVal::Deg(deg))
            }
            DimensionUnit::Time(tu) => {
                let sec = match tu {
                    TimeUnit::S => *value,
                    TimeUnit::Ms => *value / 1000.0,
                };
                Ok(EvalVal::Sec(sec))
            }
            DimensionUnit::Dppx => Ok(EvalVal::Dppx(*value)),
            DimensionUnit::Dpi => Ok(EvalVal::Dppx(*value / 96.0)),
            DimensionUnit::Dpcm => Ok(EvalVal::Dppx(*value * 2.54 / 96.0)),
            DimensionUnit::Fr => Err(()),
        },
        CalcExpr::Negate(inner) => match eval_inner(inner, ctx, percent_basis, expected, next)? {
            EvalVal::Number(v) => Ok(EvalVal::Number(-v)),
            EvalVal::Px(v) => Ok(EvalVal::Px(-v)),
            EvalVal::Percent(v) => Ok(EvalVal::Percent(-v)),
            EvalVal::Deg(v) => Ok(EvalVal::Deg(-v)),
            EvalVal::Sec(v) => Ok(EvalVal::Sec(-v)),
            EvalVal::Dppx(v) => Ok(EvalVal::Dppx(-v)),
            EvalVal::LengthPercent { px, percent } => Ok(EvalVal::LengthPercent {
                px: -px,
                percent: -percent,
            }),
        },
        CalcExpr::Invert(inner) => {
            // Only unitless scalar inversion is resolved directly unless paired in Product
            match eval_inner(inner, ctx, percent_basis, expected, next)? {
                EvalVal::Number(v) => Ok(EvalVal::Number(1.0 / v)),
                _ => Err(()),
            }
        }
        CalcExpr::Sum(items) => {
            if items.is_empty() {
                return Err(());
            }
            let mut acc = eval_inner(&items[0], ctx, percent_basis, expected, next)?;
            for item in &items[1..] {
                let rhs = eval_inner(item, ctx, percent_basis, expected, next)?;
                acc = add_eval_vals(acc, rhs)?;
            }
            Ok(acc)
        }
        CalcExpr::Product(items) => {
            if items.is_empty() {
                return Err(());
            }
            // Evaluate raw factors and track dimensional powers to support `10px * (2px / 1px)` or `100px * (1 / 0)`.
            eval_product_items(items, ctx, percent_basis, expected, next)
        }
        CalcExpr::Min(items) | CalcExpr::Max(items) => {
            let is_min = matches!(expr, CalcExpr::Min(_));
            if items.is_empty() {
                return Err(());
            }
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                let v = eval_inner(item, ctx, percent_basis, expected, next)?;
                if v.has_nan() {
                    return Ok(make_nan_like(v));
                }
                vals.push(v);
            }
            reduce_min_max(&vals, is_min)
        }
        CalcExpr::Clamp { min, val, max } => {
            let vmin = eval_inner(min, ctx, percent_basis, expected, next)?;
            let vval = eval_inner(val, ctx, percent_basis, expected, next)?;
            let vmax = eval_inner(max, ctx, percent_basis, expected, next)?;
            if vmin.has_nan() || vval.has_nan() || vmax.has_nan() {
                return Ok(make_nan_like(vval));
            }
            let upper = reduce_min_max(&[vval, vmax], true)?;
            reduce_min_max(&[vmin, upper], false)
        }
        CalcExpr::Abs(inner) => match eval_inner(inner, ctx, percent_basis, expected, next)? {
            EvalVal::Number(v) => Ok(EvalVal::Number(v.abs())),
            EvalVal::Px(v) => Ok(EvalVal::Px(v.abs())),
            EvalVal::Percent(v) => Ok(EvalVal::Percent(v.abs())),
            EvalVal::Deg(v) => Ok(EvalVal::Deg(v.abs())),
            EvalVal::Sec(v) => Ok(EvalVal::Sec(v.abs())),
            EvalVal::Dppx(v) => Ok(EvalVal::Dppx(v.abs())),
            EvalVal::LengthPercent { px, percent } => {
                if px.is_nan() || percent.is_nan() {
                    Ok(EvalVal::Px(f64::NAN))
                } else if percent == 0.0 {
                    Ok(EvalVal::Px(px.abs()))
                } else if px == 0.0 {
                    Ok(EvalVal::LengthPercent {
                        px: 0.0,
                        percent: percent.abs(),
                    })
                } else {
                    Err(())
                }
            }
        },
        CalcExpr::Sign(inner) => {
            let v = eval_inner(inner, ctx, percent_basis, CalcType::LengthOrPercent, next)?;
            let scalar = match v {
                EvalVal::Number(x)
                | EvalVal::Px(x)
                | EvalVal::Percent(x)
                | EvalVal::Deg(x)
                | EvalVal::Sec(x)
                | EvalVal::Dppx(x) => x,
                EvalVal::LengthPercent { px, percent } => {
                    if px.is_nan() || percent.is_nan() {
                        f64::NAN
                    } else if percent == 0.0 {
                        px
                    } else if px == 0.0 {
                        percent
                    } else {
                        return Err(());
                    }
                }
            };
            let s = if scalar.is_nan() {
                f64::NAN
            } else if scalar == 0.0 {
                scalar // preserves +0.0 / -0.0
            } else if scalar > 0.0 {
                1.0
            } else {
                -1.0
            };
            Ok(EvalVal::Number(s))
        }
        CalcExpr::Round { strategy, a, b } => {
            let va = eval_inner(a, ctx, percent_basis, expected, next)?;
            if va.has_nan() {
                return Ok(make_nan_like(va));
            }
            let vb = match b {
                Some(b_expr) => eval_inner(b_expr, ctx, percent_basis, expected, next)?,
                None => EvalVal::Number(1.0),
            };
            if vb.has_nan() {
                return Ok(make_nan_like(va));
            }
            apply_binary_same_unit(va, vb, |x, y| round_css(*strategy, x, y))
        }
        CalcExpr::Mod(a, b) => {
            let va = eval_inner(a, ctx, percent_basis, expected, next)?;
            let vb = eval_inner(b, ctx, percent_basis, expected, next)?;
            if va.has_nan() || vb.has_nan() {
                return Ok(make_nan_like(va));
            }
            apply_binary_same_unit(va, vb, mod_css)
        }
        CalcExpr::Rem(a, b) => {
            let va = eval_inner(a, ctx, percent_basis, expected, next)?;
            let vb = eval_inner(b, ctx, percent_basis, expected, next)?;
            if va.has_nan() || vb.has_nan() {
                return Ok(make_nan_like(va));
            }
            apply_binary_same_unit(va, vb, rem_css)
        }
        CalcExpr::Sin(a) | CalcExpr::Cos(a) | CalcExpr::Tan(a) => {
            let va = eval_inner(a, ctx, percent_basis, CalcType::Angle, next)?;
            let rad = match va {
                EvalVal::Number(r) => r,
                EvalVal::Deg(d) => d.to_radians(),
                _ => return Err(()),
            };
            let out = match expr {
                CalcExpr::Sin(_) => rad.sin(),
                CalcExpr::Cos(_) => rad.cos(),
                _ => rad.tan(),
            };
            Ok(EvalVal::Number(out))
        }
        CalcExpr::Asin(a) | CalcExpr::Acos(a) | CalcExpr::Atan(a) => {
            let EvalVal::Number(x) = eval_inner(a, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            let rad = match expr {
                CalcExpr::Asin(_) => x.asin(),
                CalcExpr::Acos(_) => x.acos(),
                _ => x.atan(),
            };
            Ok(EvalVal::Deg(rad.to_degrees()))
        }
        CalcExpr::Atan2(y, x) => {
            let vy = eval_inner(y, ctx, percent_basis, CalcType::LengthOrPercent, next)?;
            let vx = eval_inner(x, ctx, percent_basis, CalcType::LengthOrPercent, next)?;
            if vy.has_nan() || vx.has_nan() {
                return Ok(EvalVal::Deg(f64::NAN));
            }
            let sy = vy.as_scalar_or_err()?;
            let sx = vx.as_scalar_or_err()?;
            Ok(EvalVal::Deg(sy.atan2(sx).to_degrees()))
        }
        CalcExpr::Pow(a, b) => {
            let EvalVal::Number(x) = eval_inner(a, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            let EvalVal::Number(y) = eval_inner(b, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            Ok(EvalVal::Number(x.powf(y)))
        }
        CalcExpr::Sqrt(a) => {
            let EvalVal::Number(x) = eval_inner(a, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            Ok(EvalVal::Number(x.sqrt()))
        }
        CalcExpr::Exp(a) => {
            let EvalVal::Number(x) = eval_inner(a, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            Ok(EvalVal::Number(x.exp()))
        }
        CalcExpr::Log(a, base) => {
            let EvalVal::Number(x) = eval_inner(a, ctx, percent_basis, CalcType::Number, next)?
            else {
                return Err(());
            };
            let res = match base {
                Some(b) => {
                    let EvalVal::Number(bv) =
                        eval_inner(b, ctx, percent_basis, CalcType::Number, next)?
                    else {
                        return Err(());
                    };
                    x.log(bv)
                }
                None => x.ln(),
            };
            Ok(EvalVal::Number(res))
        }
        CalcExpr::Hypot(items) => {
            if items.is_empty() {
                return Err(());
            }
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                let v = eval_inner(item, ctx, percent_basis, expected, next)?;
                if v.has_nan() {
                    return Ok(make_nan_like(v));
                }
                vals.push(v);
            }
            // Sum of squares using same-unit scalars
            let first = vals[0];
            let mut scalars = Vec::with_capacity(vals.len());
            for v in vals {
                scalars.push(extract_same_scalar(first, v)?);
            }
            let sum_sq: f64 = scalars.iter().map(|s| s * s).sum();
            let h = sum_sq.sqrt();
            Ok(wrap_like(first, h))
        }
    }
}

fn eval_product_items(
    items: &[CalcExpr],
    ctx: &ValueEvalContext,
    percent_basis: Option<f32>,
    expected: CalcType,
    depth: usize,
) -> Result<EvalVal, ()> {
    let mut scalar_factor = 1.0_f64;
    let mut dim_val: Option<EvalVal> = None;
    let mut length_power: i32 = 0;
    let mut angle_power: i32 = 0;
    let mut time_power: i32 = 0;
    let mut res_power: i32 = 0;
    let mut pct_power: i32 = 0;

    for item in items {
        let (is_div, inner) = match item {
            CalcExpr::Invert(x) => (true, x.as_ref()),
            other => (false, other),
        };
        let v = eval_inner(inner, ctx, percent_basis, expected, depth)?;
        match v {
            EvalVal::Number(n) => {
                if is_div {
                    scalar_factor /= n;
                } else {
                    scalar_factor *= n;
                }
            }
            EvalVal::Px(x) => {
                length_power += if is_div { -1 } else { 1 };
                if is_div {
                    scalar_factor /= x;
                } else {
                    scalar_factor *= x;
                }
                if dim_val.is_none() {
                    dim_val = Some(EvalVal::Px(1.0));
                }
            }
            EvalVal::Percent(x) => {
                pct_power += if is_div { -1 } else { 1 };
                if is_div {
                    scalar_factor /= x;
                } else {
                    scalar_factor *= x;
                }
                if dim_val.is_none() {
                    dim_val = Some(EvalVal::Percent(1.0));
                }
            }
            EvalVal::Deg(x) => {
                angle_power += if is_div { -1 } else { 1 };
                if is_div {
                    scalar_factor /= x;
                } else {
                    scalar_factor *= x;
                }
                if dim_val.is_none() {
                    dim_val = Some(EvalVal::Deg(1.0));
                }
            }
            EvalVal::Sec(x) => {
                time_power += if is_div { -1 } else { 1 };
                if is_div {
                    scalar_factor /= x;
                } else {
                    scalar_factor *= x;
                }
                if dim_val.is_none() {
                    dim_val = Some(EvalVal::Sec(1.0));
                }
            }
            EvalVal::Dppx(x) => {
                res_power += if is_div { -1 } else { 1 };
                if is_div {
                    scalar_factor /= x;
                } else {
                    scalar_factor *= x;
                }
                if dim_val.is_none() {
                    dim_val = Some(EvalVal::Dppx(1.0));
                }
            }
            EvalVal::LengthPercent { px, percent } => {
                if is_div {
                    return Err(());
                }
                if percent == 0.0 {
                    length_power += 1;
                    scalar_factor *= px;
                } else if px == 0.0 {
                    pct_power += 1;
                    scalar_factor *= percent;
                } else {
                    // Linear combination multiplied by remaining scalar factors later
                    if length_power != 0 || pct_power != 0 {
                        return Err(());
                    }
                    dim_val = Some(EvalVal::LengthPercent { px, percent });
                    length_power += 1;
                }
            }
        }
    }

    if let Some(EvalVal::LengthPercent { px, percent }) = dim_val
        && (px != 0.0 && percent != 0.0)
    {
        return Ok(EvalVal::LengthPercent {
            px: px * scalar_factor,
            percent: percent * scalar_factor,
        });
    }

    match (length_power, angle_power, time_power, res_power, pct_power) {
        (0, 0, 0, 0, 0) => Ok(EvalVal::Number(scalar_factor)),
        (1, 0, 0, 0, 0) => Ok(EvalVal::Px(scalar_factor)),
        (0, 1, 0, 0, 0) => Ok(EvalVal::Deg(scalar_factor)),
        (0, 0, 1, 0, 0) => Ok(EvalVal::Sec(scalar_factor)),
        (0, 0, 0, 1, 0) => Ok(EvalVal::Dppx(scalar_factor)),
        (0, 0, 0, 0, 1) => {
            if expected == CalcType::LengthOrPercent {
                Ok(EvalVal::LengthPercent {
                    px: 0.0,
                    percent: scalar_factor,
                })
            } else {
                Ok(EvalVal::Percent(scalar_factor))
            }
        }
        _ => Err(()),
    }
}

fn add_eval_vals(lhs: EvalVal, rhs: EvalVal) -> Result<EvalVal, ()> {
    if lhs.has_nan() || rhs.has_nan() {
        return Ok(make_nan_like(lhs));
    }
    match (lhs, rhs) {
        (EvalVal::Number(a), EvalVal::Number(b)) => Ok(EvalVal::Number(a + b)),
        (EvalVal::Px(a), EvalVal::Px(b)) => Ok(EvalVal::Px(a + b)),
        (EvalVal::Percent(a), EvalVal::Percent(b)) => Ok(EvalVal::Percent(a + b)),
        (EvalVal::Deg(a), EvalVal::Deg(b)) => Ok(EvalVal::Deg(a + b)),
        (EvalVal::Sec(a), EvalVal::Sec(b)) => Ok(EvalVal::Sec(a + b)),
        (EvalVal::Dppx(a), EvalVal::Dppx(b)) => Ok(EvalVal::Dppx(a + b)),
        (
            EvalVal::LengthPercent {
                px: p1,
                percent: c1,
            },
            EvalVal::LengthPercent {
                px: p2,
                percent: c2,
            },
        ) => Ok(EvalVal::LengthPercent {
            px: p1 + p2,
            percent: c1 + c2,
        }),
        (EvalVal::Px(p1), EvalVal::LengthPercent { px: p2, percent })
        | (EvalVal::LengthPercent { px: p2, percent }, EvalVal::Px(p1)) => {
            Ok(EvalVal::LengthPercent {
                px: p1 + p2,
                percent,
            })
        }
        (EvalVal::Percent(c1), EvalVal::LengthPercent { px, percent: c2 })
        | (EvalVal::LengthPercent { px, percent: c2 }, EvalVal::Percent(c1)) => {
            Ok(EvalVal::LengthPercent {
                px,
                percent: c1 + c2,
            })
        }
        (EvalVal::Px(px), EvalVal::Percent(percent))
        | (EvalVal::Percent(percent), EvalVal::Px(px)) => {
            Ok(EvalVal::LengthPercent { px, percent })
        }
        _ => Err(()),
    }
}

fn make_nan_like(v: EvalVal) -> EvalVal {
    match v {
        EvalVal::Number(_) => EvalVal::Number(f64::NAN),
        EvalVal::Px(_) | EvalVal::LengthPercent { .. } => EvalVal::Px(f64::NAN),
        EvalVal::Percent(_) => EvalVal::Percent(f64::NAN),
        EvalVal::Deg(_) => EvalVal::Deg(f64::NAN),
        EvalVal::Sec(_) => EvalVal::Sec(f64::NAN),
        EvalVal::Dppx(_) => EvalVal::Dppx(f64::NAN),
    }
}

fn wrap_like(template: EvalVal, val: f64) -> EvalVal {
    match template {
        EvalVal::Number(_) => EvalVal::Number(val),
        EvalVal::Px(_) => EvalVal::Px(val),
        EvalVal::Percent(_) => EvalVal::Percent(val),
        EvalVal::Deg(_) => EvalVal::Deg(val),
        EvalVal::Sec(_) => EvalVal::Sec(val),
        EvalVal::Dppx(_) => EvalVal::Dppx(val),
        EvalVal::LengthPercent { px, percent } => {
            if percent == 0.0 {
                EvalVal::Px(val)
            } else if px == 0.0 {
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: val,
                }
            } else {
                EvalVal::Px(val)
            }
        }
    }
}

fn extract_same_scalar(template: EvalVal, val: EvalVal) -> Result<f64, ()> {
    match (template, val) {
        (EvalVal::Number(_), EvalVal::Number(b)) => Ok(b),
        (EvalVal::Px(_), EvalVal::Px(b)) => Ok(b),
        (EvalVal::Percent(_), EvalVal::Percent(b)) => Ok(b),
        (EvalVal::Deg(_), EvalVal::Deg(b)) => Ok(b),
        (EvalVal::Sec(_), EvalVal::Sec(b)) => Ok(b),
        (EvalVal::Dppx(_), EvalVal::Dppx(b)) => Ok(b),
        (EvalVal::Px(_), EvalVal::LengthPercent { px, percent: 0.0 }) => Ok(px),
        (EvalVal::LengthPercent { percent: 0.0, .. }, EvalVal::Px(b)) => Ok(b),
        (
            EvalVal::LengthPercent {
                px: px1,
                percent: p1,
            },
            EvalVal::LengthPercent {
                px: px2,
                percent: p2,
            },
        ) => {
            if p1 == 0.0 && p2 == 0.0 {
                Ok(px2)
            } else if px1 == 0.0 && px2 == 0.0 {
                Ok(p2)
            } else {
                Err(())
            }
        }
        _ => Err(()),
    }
}

fn reduce_min_max(vals: &[EvalVal], is_min: bool) -> Result<EvalVal, ()> {
    // Check if all are pure Px (or LengthPercent with percent == 0), or all pure Percent (px == 0), etc.
    let first = vals[0];
    let mut best = match first {
        EvalVal::LengthPercent { px, percent: 0.0 } => EvalVal::Px(px),
        EvalVal::LengthPercent { px: 0.0, percent } => EvalVal::LengthPercent { px: 0.0, percent },
        EvalVal::LengthPercent { .. } => return Err(()),
        other => other,
    };

    for &v in &vals[1..] {
        let norm_v = match v {
            EvalVal::LengthPercent { px, percent: 0.0 } => EvalVal::Px(px),
            EvalVal::LengthPercent { px: 0.0, percent } => {
                EvalVal::LengthPercent { px: 0.0, percent }
            }
            EvalVal::LengthPercent { .. } => return Err(()),
            other => other,
        };
        best = match (best, norm_v) {
            (EvalVal::Number(a), EvalVal::Number(b)) => {
                EvalVal::Number(if is_min { a.min(b) } else { a.max(b) })
            }
            (EvalVal::Px(a), EvalVal::Px(b)) => {
                EvalVal::Px(if is_min { a.min(b) } else { a.max(b) })
            }
            (EvalVal::Percent(a), EvalVal::Percent(b)) => {
                EvalVal::Percent(if is_min { a.min(b) } else { a.max(b) })
            }
            (EvalVal::Deg(a), EvalVal::Deg(b)) => {
                EvalVal::Deg(if is_min { a.min(b) } else { a.max(b) })
            }
            (EvalVal::Sec(a), EvalVal::Sec(b)) => {
                EvalVal::Sec(if is_min { a.min(b) } else { a.max(b) })
            }
            (EvalVal::Dppx(a), EvalVal::Dppx(b)) => {
                EvalVal::Dppx(if is_min { a.min(b) } else { a.max(b) })
            }
            (
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: a,
                },
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: b,
                },
            ) => EvalVal::LengthPercent {
                px: 0.0,
                percent: if is_min { a.min(b) } else { a.max(b) },
            },
            (
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: a,
                },
                EvalVal::Percent(b),
            )
            | (
                EvalVal::Percent(b),
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: a,
                },
            ) => EvalVal::LengthPercent {
                px: 0.0,
                percent: if is_min { a.min(b) } else { a.max(b) },
            },
            // Mixed px vs unresolved % without basis: handle infinite values if unambiguous, else defer error
            (
                EvalVal::Px(a),
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: b,
                },
            )
            | (
                EvalVal::LengthPercent {
                    px: 0.0,
                    percent: b,
                },
                EvalVal::Px(a),
            ) if a == 0.0 && b == 0.0 => EvalVal::Px(0.0),
            _ => return Err(()),
        };
    }
    Ok(best)
}

fn apply_binary_same_unit(
    va: EvalVal,
    vb: EvalVal,
    op: impl FnOnce(f64, f64) -> f64,
) -> Result<EvalVal, ()> {
    match (va, vb) {
        (EvalVal::Number(a), EvalVal::Number(b)) => Ok(EvalVal::Number(op(a, b))),
        (EvalVal::Px(a), EvalVal::Px(b)) => Ok(EvalVal::Px(op(a, b))),
        (EvalVal::Percent(a), EvalVal::Percent(b)) => Ok(EvalVal::Percent(op(a, b))),
        (EvalVal::Deg(a), EvalVal::Deg(b)) => Ok(EvalVal::Deg(op(a, b))),
        (EvalVal::Sec(a), EvalVal::Sec(b)) => Ok(EvalVal::Sec(op(a, b))),
        (EvalVal::Dppx(a), EvalVal::Dppx(b)) => Ok(EvalVal::Dppx(op(a, b))),
        (
            EvalVal::Px(a),
            EvalVal::LengthPercent {
                px: b,
                percent: 0.0,
            },
        )
        | (
            EvalVal::LengthPercent {
                px: a,
                percent: 0.0,
            },
            EvalVal::Px(b),
        ) => Ok(EvalVal::Px(op(a, b))),
        (
            EvalVal::LengthPercent {
                px: a,
                percent: 0.0,
            },
            EvalVal::LengthPercent {
                px: b,
                percent: 0.0,
            },
        ) => Ok(EvalVal::Px(op(a, b))),
        (
            EvalVal::LengthPercent {
                px: 0.0,
                percent: a,
            },
            EvalVal::LengthPercent {
                px: 0.0,
                percent: b,
            },
        ) => Ok(EvalVal::LengthPercent {
            px: 0.0,
            percent: op(a, b),
        }),
        _ => Err(()),
    }
}

fn round_css(strategy: RoundStrategy, a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || b == 0.0 || (a.is_infinite() && b.is_infinite()) {
        return f64::NAN;
    }
    if a.is_infinite() {
        return a;
    }
    if b.is_infinite() {
        return match strategy {
            RoundStrategy::Nearest | RoundStrategy::ToZero => {
                if a.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            }
            RoundStrategy::Up => {
                if a > 0.0 {
                    f64::INFINITY
                } else if a == 0.0 {
                    a
                } else {
                    -0.0
                }
            }
            RoundStrategy::Down => {
                if a < 0.0 {
                    f64::NEG_INFINITY
                } else if a == 0.0 {
                    a
                } else {
                    0.0
                }
            }
        };
    }
    let step = b.abs();
    match strategy {
        RoundStrategy::Nearest => {
            // Ties toward +Infinity per CSS Values 4 §10.5
            let div = a / step;
            let f = (div + 0.5).floor();
            f * step
        }
        RoundStrategy::Up => (a / step).ceil() * step,
        RoundStrategy::Down => (a / step).floor() * step,
        RoundStrategy::ToZero => (a / step).trunc() * step,
    }
}

fn mod_css(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || b == 0.0 || a.is_infinite() {
        return f64::NAN;
    }
    if b.is_infinite() {
        if a == 0.0 || a.signum() == b.signum() {
            return a;
        }
        return f64::NAN;
    }
    a - b * (a / b).floor()
}

fn rem_css(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || b == 0.0 || a.is_infinite() {
        return f64::NAN;
    }
    if b.is_infinite() {
        return a;
    }
    a % b
}

pub fn sanitize_computed_float(val: f64, clamp_non_negative: bool) -> f32 {
    if val.is_nan() {
        return 0.0;
    }
    let clamped = if val.is_infinite() {
        if val.is_sign_positive() {
            f64::from(f32::MAX)
        } else if clamp_non_negative {
            0.0
        } else {
            f64::from(f32::MIN)
        }
    } else if clamp_non_negative && val < 0.0 {
        0.0
    } else {
        val
    };
    let out = clamped as f32;
    if out.is_infinite() {
        if out.is_sign_positive() {
            f32::MAX
        } else if clamp_non_negative {
            0.0
        } else {
            f32::MIN
        }
    } else if clamp_non_negative && out < 0.0 {
        0.0
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_syntax::parser::parse_list_of_component_values;

    fn parse_and_eval(
        input: &str,
        expected: CalcType,
        basis: Option<f32>,
    ) -> Result<CalcResolved, ()> {
        let cvs = parse_list_of_component_values(input);
        assert_eq!(cvs.len(), 1, "expected single function in {input:?}");
        let ComponentValue::Function(f) = &cvs[0] else {
            panic!("expected function in {input:?}");
        };
        let expr = parse_math_function(&f.name, &f.value, expected)?;
        eval_calc(&expr, &ValueEvalContext::default(), basis, expected)
    }

    #[test]
    fn basic_arithmetic_and_nested_calc() {
        assert_eq!(
            parse_and_eval("calc(10px + 20px * 2)", CalcType::Length, None),
            Ok(CalcResolved::Px(50.0))
        );
        assert_eq!(
            parse_and_eval("calc(calc(100%))", CalcType::LengthOrPercent, None),
            Ok(CalcResolved::LengthPercent {
                px: 0.0,
                percent: 100.0
            })
        );
        assert_eq!(
            parse_and_eval("calc(10px + 50%)", CalcType::LengthOrPercent, None),
            Ok(CalcResolved::LengthPercent {
                px: 10.0,
                percent: 50.0
            })
        );
        assert_eq!(
            parse_and_eval("calc(10px + 50%)", CalcType::LengthOrPercent, Some(200.0)),
            Ok(CalcResolved::Px(110.0))
        );
        // Unit cancellation: 10px * (20px / 5px) == 40px
        assert_eq!(
            parse_and_eval("calc(10px * (20px / 5px))", CalcType::Length, None),
            Ok(CalcResolved::Px(40.0))
        );
        // Missing whitespace around '+' is invalid per CSS Values 4 §10.2
        assert!(parse_and_eval("calc(10px+ 20px)", CalcType::Length, None).is_err());
        assert!(parse_and_eval("calc(10px +20px)", CalcType::Length, None).is_err());
        // Type mismatch
        assert!(parse_and_eval("calc(10px + 5)", CalcType::Length, None).is_err());
        assert!(parse_and_eval("calc(10px + 45deg)", CalcType::Length, None).is_err());
    }

    #[test]
    fn min_max_clamp_and_comparisons() {
        assert_eq!(
            parse_and_eval("min(10px, 20px, 5px)", CalcType::Length, None),
            Ok(CalcResolved::Px(5.0))
        );
        assert_eq!(
            parse_and_eval("max(10px, 20px, 5px)", CalcType::Length, None),
            Ok(CalcResolved::Px(20.0))
        );
        assert_eq!(
            parse_and_eval(
                "clamp(10px, 50%, 100px)",
                CalcType::LengthOrPercent,
                Some(300.0)
            ),
            Ok(CalcResolved::Px(100.0))
        );
        assert_eq!(
            parse_and_eval("clamp(none, 50px, 100px)", CalcType::Length, None),
            Ok(CalcResolved::Px(50.0))
        );
        assert_eq!(
            parse_and_eval("clamp(10px, 200px, none)", CalcType::Length, None),
            Ok(CalcResolved::Px(200.0))
        );
    }

    #[test]
    fn nan_infinity_and_divide_by_zero_rules() {
        let r = parse_and_eval("calc(NaN * 1px)", CalcType::Length, None).unwrap();
        assert!(matches!(r, CalcResolved::Px(v) if v.is_nan()));
        assert_eq!(sanitize_computed_float(f64::NAN, false), 0.0);

        let r = parse_and_eval("calc(infinity * 1px)", CalcType::Length, None).unwrap();
        assert_eq!(r, CalcResolved::Px(f64::INFINITY));
        assert_eq!(sanitize_computed_float(f64::INFINITY, false), f32::MAX);

        let r = parse_and_eval("calc(-infinity * 1px)", CalcType::Length, None).unwrap();
        assert_eq!(r, CalcResolved::Px(f64::NEG_INFINITY));
        assert_eq!(sanitize_computed_float(f64::NEG_INFINITY, true), 0.0);
        assert_eq!(sanitize_computed_float(f64::NEG_INFINITY, false), f32::MIN);

        let r = parse_and_eval("calc(100px / 0)", CalcType::Length, None).unwrap();
        assert_eq!(r, CalcResolved::Px(f64::INFINITY));

        let r = parse_and_eval("calc(100px * 0 / 0)", CalcType::Length, None).unwrap();
        assert!(matches!(r, CalcResolved::Px(v) if v.is_nan()));

        // NaN propagation across percentage + px in min/max
        let r = parse_and_eval("min(50%, NaN * 1px)", CalcType::LengthOrPercent, None).unwrap();
        assert!(matches!(r, CalcResolved::Px(v) if v.is_nan()));

        // infinity * 1px - infinity * 1% -> NaN -> 0
        let r = parse_and_eval(
            "calc(infinity * 1px - infinity * 1%)",
            CalcType::LengthOrPercent,
            None,
        )
        .unwrap();
        assert!(matches!(r, CalcResolved::Px(v) if v.is_nan()));

        // 1em / sign(1em - 16px) -> +Infinity; 1em / (-1 * sign(1em - 16px)) -> -Infinity
        let r = parse_and_eval("calc(1em / sign(1em - 16px))", CalcType::Length, None).unwrap();
        assert_eq!(r, CalcResolved::Px(f64::INFINITY));
        let r = parse_and_eval(
            "calc(1em / (-1 * sign(1em - 16px)))",
            CalcType::Length,
            None,
        )
        .unwrap();
        assert_eq!(r, CalcResolved::Px(f64::NEG_INFINITY));
    }

    #[test]
    fn trig_exp_round_mod_rem_abs_sign() {
        let CalcResolved::Number(s) =
            parse_and_eval("calc(sin(90deg))", CalcType::Number, None).unwrap()
        else {
            panic!("expected number");
        };
        assert!((s - 1.0).abs() < 1e-12);

        let CalcResolved::Number(c) =
            parse_and_eval("calc(cos(pi))", CalcType::Number, None).unwrap()
        else {
            panic!("expected number");
        };
        assert!((c + 1.0).abs() < 1e-12);

        let CalcResolved::Deg(a) =
            parse_and_eval("atan2(10px, 10px)", CalcType::Angle, None).unwrap()
        else {
            panic!("expected deg");
        };
        assert!((a - 45.0).abs() < 1e-12);

        assert_eq!(
            parse_and_eval("pow(2, 3)", CalcType::Number, None),
            Ok(CalcResolved::Number(8.0))
        );
        assert_eq!(
            parse_and_eval("sqrt(16)", CalcType::Number, None),
            Ok(CalcResolved::Number(4.0))
        );
        assert_eq!(
            parse_and_eval("log(8, 2)", CalcType::Number, None),
            Ok(CalcResolved::Number(3.0))
        );
        assert_eq!(
            parse_and_eval("hypot(3px, 4px)", CalcType::Length, None),
            Ok(CalcResolved::Px(5.0))
        );
        assert_eq!(
            parse_and_eval("round(nearest, 2.5, 1)", CalcType::Number, None),
            Ok(CalcResolved::Number(3.0))
        );
        assert_eq!(
            parse_and_eval("round(up, 2.1px, 1px)", CalcType::Length, None),
            Ok(CalcResolved::Px(3.0))
        );
        assert_eq!(
            parse_and_eval("mod(-5px, 3px)", CalcType::Length, None),
            Ok(CalcResolved::Px(1.0))
        );
        assert_eq!(
            parse_and_eval("rem(-5px, 3px)", CalcType::Length, None),
            Ok(CalcResolved::Px(-2.0))
        );
        assert_eq!(
            parse_and_eval("abs(-12px)", CalcType::Length, None),
            Ok(CalcResolved::Px(12.0))
        );
    }

    #[test]
    fn depth_cap_prevents_stack_overflow() {
        let mut s = String::from("1px");
        for _ in 0..80 {
            s = format!("({s})");
        }
        let expr_str = format!("calc({s})");
        assert!(parse_and_eval(&expr_str, CalcType::Length, None).is_err());
    }
}
