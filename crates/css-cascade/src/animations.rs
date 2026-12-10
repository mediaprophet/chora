//! Clean-room W3C CSS Animations Level 1 (`@keyframes`), CSS Transitions Level 1,
//! and active animation/transition cascade override foundation (Slice 3).

use crate::Origin;
use crate::ValueEvalContext;
use crate::custom_props::{CustomPropertyMap, SubstitutionOutcome, substitute_vars_in_declaration};
use crate::values::{
    AnimationSpec, SpecifiedPropertyValue, TimingFunction, VisibilityMode,
    parse_and_expand_declaration, parse_longhand_value,
};
use browser_abi::dom::NodeId;
use browser_abi::style::{LengthPercentageAuto, PropertyId, RgbaColor};
use css_syntax::{ComponentValue, Declaration, TokenKind};
use std::collections::{BTreeMap, HashMap};

/// Computed transform operation (lengths already resolved to `px` / `%`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComputedTransformOp {
    Translate(LengthPercentageAuto, LengthPercentageAuto),
    TranslateX(LengthPercentageAuto),
    TranslateY(LengthPercentageAuto),
    Translate3d(LengthPercentageAuto, LengthPercentageAuto, f32),
    Scale(f32, f32),
    ScaleX(f32),
    ScaleY(f32),
    RotateDeg(f32),
    Rotate3d(f32, f32, f32, f32),
    SkewDeg(f32, f32),
    SkewXDeg(f32),
    SkewYDeg(f32),
    Matrix([f32; 6]),
    Matrix3d([f32; 16]),
    Perspective(Option<f32>),
}

/// Single declaration inside a `@keyframes` stop.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyframeDeclaration {
    pub property: PropertyId,
    pub raw_tokens: Vec<ComponentValue<'static>>,
    pub parsed: Option<SpecifiedPropertyValue>,
}

/// One `@keyframes` selector stop block (e.g. `from, 50% { ... }`).
#[derive(Clone, Debug, PartialEq)]
pub struct KeyframeStop {
    pub offsets: Vec<f32>,
    pub declarations: Vec<KeyframeDeclaration>,
}

/// Parsed `@keyframes <name> { ... }` rule with cascade layer metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyframeRule {
    pub name: String,
    pub origin: Origin,
    pub layer_rank: u32,
    pub source_order: u64,
    pub stops: Vec<KeyframeStop>,
}

/// Registry of `@keyframes` rules resolved by cascade origin, layer rank, and source order.
#[derive(Clone, Debug, Default)]
pub struct KeyframeRegistry {
    pub rules: BTreeMap<String, KeyframeRule>,
}

impl KeyframeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a `@keyframes` rule, overriding an existing rule of the same name
    /// iff the new rule has higher `(origin, layer_rank, source_order)` precedence.
    pub fn register(&mut self, rule: KeyframeRule) {
        let replace = match self.rules.get(&rule.name) {
            None => true,
            Some(existing) => {
                (rule.origin, rule.layer_rank, rule.source_order)
                    >= (existing.origin, existing.layer_rank, existing.source_order)
            }
        };
        if replace {
            self.rules.insert(rule.name.clone(), rule);
        }
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&KeyframeRule> {
        self.rules.get(name)
    }
}

/// Parses keyframe selector prelude (`from`, `to`, `<percentage>`, comma-separated).
#[allow(clippy::result_unit_err)]
pub fn parse_keyframe_selectors(prelude: &[ComponentValue<'_>]) -> Result<Vec<f32>, ()> {
    let mut offsets = Vec::new();
    let mut cur_start = 0usize;
    let mut push_segment = |seg: &[ComponentValue<'_>]| -> Result<(), ()> {
        let non_ws: Vec<&ComponentValue<'_>> = seg
            .iter()
            .filter(|cv| {
                !matches!(
                    cv,
                    ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Whitespace)
                )
            })
            .collect();
        if non_ws.len() != 1 {
            return Err(());
        }
        match non_ws[0] {
            ComponentValue::PreservedToken(t) => match &t.kind {
                TokenKind::Ident(s) if s.eq_ignore_ascii_case("from") => {
                    offsets.push(0.0);
                    Ok(())
                }
                TokenKind::Ident(s) if s.eq_ignore_ascii_case("to") => {
                    offsets.push(1.0);
                    Ok(())
                }
                TokenKind::Percentage(n) if (0.0..=100.0).contains(&n.value) => {
                    offsets.push((n.value / 100.0) as f32);
                    Ok(())
                }
                _ => Err(()),
            },
            _ => Err(()),
        }
    };

    for (i, cv) in prelude.iter().enumerate() {
        if matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
        ) {
            push_segment(&prelude[cur_start..i])?;
            cur_start = i + 1;
        }
    }
    push_segment(&prelude[cur_start..])?;
    if offsets.is_empty() {
        return Err(());
    }
    Ok(offsets)
}

/// Collects declarations for a keyframe stop, ignoring `!important` per CSS Animations 1 §3.
pub fn collect_keyframe_declarations(decls: &[Declaration<'_>]) -> Vec<KeyframeDeclaration> {
    let mut out = Vec::new();
    for decl in decls {
        // CSS Animations 1 §3: !important declarations in @keyframes are ignored.
        if decl.important {
            continue;
        }
        let owned_tokens: Vec<ComponentValue<'static>> = decl
            .value
            .iter()
            .map(crate::media_supports::cv_into_owned)
            .collect();
        let has_var = contains_var_function(&owned_tokens);
        if has_var {
            if let Some(pid) = crate::values::property_id_from_name(&decl.name) {
                out.push(KeyframeDeclaration {
                    property: pid,
                    raw_tokens: owned_tokens,
                    parsed: None,
                });
            }
            continue;
        }
        if let Ok(expanded) = parse_and_expand_declaration(&decl.name, &decl.value, false) {
            for item in expanded {
                if !matches!(
                    item.property,
                    PropertyId::Animation | PropertyId::Transition
                ) {
                    out.push(KeyframeDeclaration {
                        property: item.property,
                        raw_tokens: owned_tokens.clone(),
                        parsed: Some(item.value),
                    });
                }
            }
        } else if let Some(pid) = crate::values::property_id_from_name(&decl.name)
            && !matches!(pid, PropertyId::Animation | PropertyId::Transition)
        {
            // Keep raw tokens in case Layer 1 parser rejects only during partial build;
            // invalid syntax will fail again cleanly during Phase 2 resolution.
            out.push(KeyframeDeclaration {
                property: pid,
                raw_tokens: owned_tokens,
                parsed: None,
            });
        }
    }
    out
}

fn contains_var_function(tokens: &[ComponentValue<'_>]) -> bool {
    let mut stack: Vec<&ComponentValue<'_>> = tokens.iter().collect();
    while let Some(cv) = stack.pop() {
        match cv {
            ComponentValue::Function(f) => {
                if f.name.eq_ignore_ascii_case("var") {
                    return true;
                }
                stack.extend(f.value.iter());
            }
            ComponentValue::SimpleBlock(b) => {
                stack.extend(b.value.iter());
            }
            ComponentValue::PreservedToken(_) => {}
        }
    }
    false
}

/// Evaluates timing function progress `t` in `[0, 1]` (output may overshoot for cubic-bezier).
pub fn evaluate_timing_function(tf: TimingFunction, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    match tf {
        TimingFunction::Linear => t,
        TimingFunction::Ease => solve_cubic_bezier(0.25, 0.1, 0.25, 1.0, t),
        TimingFunction::EaseIn => solve_cubic_bezier(0.42, 0.0, 1.0, 1.0, t),
        TimingFunction::EaseOut => solve_cubic_bezier(0.0, 0.0, 0.58, 1.0, t),
        TimingFunction::EaseInOut => solve_cubic_bezier(0.42, 0.0, 0.58, 1.0, t),
        TimingFunction::CubicBezier(x1, y1, x2, y2) => solve_cubic_bezier(x1, y1, x2, y2, t),
        TimingFunction::Steps(count, pos) => {
            if count == 0 {
                return t;
            }
            let n = count as f32;
            match pos {
                crate::values::StepPosition::JumpStart | crate::values::StepPosition::Start => {
                    if t >= 1.0 {
                        1.0
                    } else {
                        ((t * n).floor() + 1.0) / n
                    }
                }
                crate::values::StepPosition::JumpEnd | crate::values::StepPosition::End => {
                    if t >= 1.0 { 1.0 } else { (t * n).floor() / n }
                }
                crate::values::StepPosition::JumpNone => {
                    if count <= 1 {
                        t
                    } else if t >= 1.0 {
                        1.0
                    } else {
                        (t * n).floor() / (n - 1.0)
                    }
                }
                crate::values::StepPosition::JumpBoth => {
                    if t >= 1.0 {
                        1.0
                    } else {
                        ((t * n).floor() + 1.0) / (n + 1.0)
                    }
                }
            }
        }
    }
}

fn solve_cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, target_x: f32) -> f32 {
    if target_x <= 0.0 {
        return 0.0;
    }
    if target_x >= 1.0 {
        return 1.0;
    }
    let sample_x = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
    };
    let sample_y = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u
    };
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    let mut u = target_x;
    for _ in 0..24 {
        let x = sample_x(u);
        if (x - target_x).abs() < 1e-6 {
            break;
        }
        if x < target_x {
            lo = u;
        } else {
            hi = u;
        }
        u = 0.5 * (lo + hi);
    }
    sample_y(u)
}

/// Interpolable computed value domain for CSS Transitions & Animations.
#[derive(Clone, Debug, PartialEq)]
pub enum InterpolableValue {
    Number(f32),
    Px(f32),
    LengthPercentageAuto(LengthPercentageAuto),
    Color(RgbaColor),
    ColorF32([f32; 4]),
    Transform(Vec<ComputedTransformOp>),
    Visibility(VisibilityMode),
}

/// Interpolates two compatible `InterpolableValue`s at progress `t`.
pub fn interpolate_value(
    from: &InterpolableValue,
    to: &InterpolableValue,
    t: f32,
) -> InterpolableValue {
    match (from, to) {
        (InterpolableValue::Number(a), InterpolableValue::Number(b)) => {
            InterpolableValue::Number(lerp_f32(*a, *b, t))
        }
        (InterpolableValue::Px(a), InterpolableValue::Px(b)) => {
            InterpolableValue::Px(lerp_f32(*a, *b, t))
        }
        (
            InterpolableValue::LengthPercentageAuto(a),
            InterpolableValue::LengthPercentageAuto(b),
        ) => InterpolableValue::LengthPercentageAuto(interpolate_lpa(*a, *b, t)),
        (InterpolableValue::Color(a), InterpolableValue::Color(b)) => {
            InterpolableValue::Color(interpolate_rgba_premul(*a, *b, t))
        }
        (InterpolableValue::ColorF32(a), InterpolableValue::ColorF32(b)) => {
            InterpolableValue::ColorF32([
                lerp_f32(a[0], b[0], t),
                lerp_f32(a[1], b[1], t),
                lerp_f32(a[2], b[2], t),
                lerp_f32(a[3], b[3], t).clamp(0.0, 1.0),
            ])
        }
        (InterpolableValue::Visibility(a), InterpolableValue::Visibility(b)) => {
            if t < 0.5 {
                InterpolableValue::Visibility(*a)
            } else {
                InterpolableValue::Visibility(*b)
            }
        }
        (InterpolableValue::Transform(a), InterpolableValue::Transform(b)) => {
            InterpolableValue::Transform(interpolate_transforms(a, b, t))
        }
        _ => {
            if t < 0.5 {
                from.clone()
            } else {
                to.clone()
            }
        }
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn interpolate_lpa(
    a: LengthPercentageAuto,
    b: LengthPercentageAuto,
    t: f32,
) -> LengthPercentageAuto {
    match (a, b) {
        (LengthPercentageAuto::Px(x), LengthPercentageAuto::Px(y)) => {
            LengthPercentageAuto::Px(lerp_f32(x, y, t))
        }
        (LengthPercentageAuto::Percent(x), LengthPercentageAuto::Percent(y)) => {
            LengthPercentageAuto::Percent(lerp_f32(x, y, t))
        }
        _ => {
            if t < 0.5 {
                a
            } else {
                b
            }
        }
    }
}

/// Premultiplied sRGB interpolation matching CSS Color 4 / Transitions 1.
pub fn interpolate_rgba_premul(a: RgbaColor, b: RgbaColor, t: f32) -> RgbaColor {
    let a0 = f32::from(a.a) / 255.0;
    let a1 = f32::from(b.a) / 255.0;
    let out_a = lerp_f32(a0, a1, t).clamp(0.0, 1.0);
    if out_a <= 1e-6 {
        return RgbaColor::TRANSPARENT;
    }
    let r = lerp_f32(f32::from(a.r) * a0, f32::from(b.r) * a1, t) / out_a;
    let g = lerp_f32(f32::from(a.g) * a0, f32::from(b.g) * a1, t) / out_a;
    let bl = lerp_f32(f32::from(a.b) * a0, f32::from(b.b) * a1, t) / out_a;
    RgbaColor::new(
        r.round().clamp(0.0, 255.0) as u8,
        g.round().clamp(0.0, 255.0) as u8,
        bl.round().clamp(0.0, 255.0) as u8,
        (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

fn interpolate_transforms(
    a: &[ComputedTransformOp],
    b: &[ComputedTransformOp],
    t: f32,
) -> Vec<ComputedTransformOp> {
    if a.len() != b.len() {
        return if t < 0.5 { a.to_vec() } else { b.to_vec() };
    }
    let mut out = Vec::with_capacity(a.len());
    for (op_a, op_b) in a.iter().zip(b.iter()) {
        match (op_a, op_b) {
            (ComputedTransformOp::Translate(x1, y1), ComputedTransformOp::Translate(x2, y2)) => {
                out.push(ComputedTransformOp::Translate(
                    interpolate_lpa(*x1, *x2, t),
                    interpolate_lpa(*y1, *y2, t),
                ));
            }
            (ComputedTransformOp::TranslateX(x1), ComputedTransformOp::TranslateX(x2)) => {
                out.push(ComputedTransformOp::TranslateX(interpolate_lpa(
                    *x1, *x2, t,
                )));
            }
            (ComputedTransformOp::TranslateY(y1), ComputedTransformOp::TranslateY(y2)) => {
                out.push(ComputedTransformOp::TranslateY(interpolate_lpa(
                    *y1, *y2, t,
                )));
            }
            (ComputedTransformOp::Scale(sx1, sy1), ComputedTransformOp::Scale(sx2, sy2)) => {
                out.push(ComputedTransformOp::Scale(
                    lerp_f32(*sx1, *sx2, t),
                    lerp_f32(*sy1, *sy2, t),
                ));
            }
            (ComputedTransformOp::ScaleX(x1), ComputedTransformOp::ScaleX(x2)) => {
                out.push(ComputedTransformOp::ScaleX(lerp_f32(*x1, *x2, t)));
            }
            (ComputedTransformOp::ScaleY(y1), ComputedTransformOp::ScaleY(y2)) => {
                out.push(ComputedTransformOp::ScaleY(lerp_f32(*y1, *y2, t)));
            }
            (ComputedTransformOp::RotateDeg(r1), ComputedTransformOp::RotateDeg(r2)) => {
                out.push(ComputedTransformOp::RotateDeg(lerp_f32(*r1, *r2, t)));
            }
            (ComputedTransformOp::SkewDeg(x1, y1), ComputedTransformOp::SkewDeg(x2, y2)) => {
                out.push(ComputedTransformOp::SkewDeg(
                    lerp_f32(*x1, *x2, t),
                    lerp_f32(*y1, *y2, t),
                ));
            }
            _ => return if t < 0.5 { a.to_vec() } else { b.to_vec() },
        }
    }
    out
}

/// Active animation/transition override injected into the cascade at `Origin::Animation` or `Origin::Transition`.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveOverrideEntry {
    pub origin: Origin,
    pub property: PropertyId,
    pub value: SpecifiedPropertyValue,
    pub source_order: u64,
}

/// Per-node active animation & transition overrides fed into `CascadeEngine` / `DocumentStyleCache`.
#[derive(Clone, Debug, Default)]
pub struct ActiveOverrideSet {
    pub entries: BTreeMap<NodeId, Vec<ActiveOverrideEntry>>,
}

impl ActiveOverrideSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, node: NodeId, entry: ActiveOverrideEntry) {
        self.entries.entry(node).or_default().push(entry);
    }

    pub fn overrides_for(&self, node: NodeId) -> &[ActiveOverrideEntry] {
        self.entries.get(&node).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// Samples a `KeyframeRule` at normalized progress `progress` in `[0.0, 1.0]`
/// (substituting `var()` against `element_custom_props`).
pub fn sample_keyframe_declarations(
    rule: &KeyframeRule,
    progress: f32,
    element_custom_props: &CustomPropertyMap,
) -> Vec<(PropertyId, SpecifiedPropertyValue)> {
    let p = progress.clamp(0.0, 1.0);
    // Find exact or nearest bracketed stop(s) for each property.
    let mut best_for_prop: HashMap<PropertyId, (f32, SpecifiedPropertyValue)> = HashMap::new();
    for stop in &rule.stops {
        for &offset in &stop.offsets {
            if (offset - p).abs() <= 1e-4 || offset <= p {
                for decl in &stop.declarations {
                    let resolved_val = if let Some(parsed) = &decl.parsed {
                        Some(parsed.clone())
                    } else {
                        match substitute_vars_in_declaration(&decl.raw_tokens, element_custom_props)
                        {
                            SubstitutionOutcome::Substituted(toks) => {
                                parse_longhand_value(&decl.property, &toks).ok()
                            }
                            SubstitutionOutcome::CssWideKeyword(kw) => {
                                Some(SpecifiedPropertyValue::CssWide(kw))
                            }
                            SubstitutionOutcome::InvalidAtComputedValueTime => None,
                        }
                    };
                    if let Some(val) = resolved_val {
                        let replace = match best_for_prop.get(&decl.property) {
                            None => true,
                            Some((prev_off, _)) => offset >= *prev_off,
                        };
                        if replace {
                            best_for_prop.insert(decl.property.clone(), (offset, val));
                        }
                    }
                }
            }
        }
    }
    best_for_prop
        .into_iter()
        .map(|(k, (_, v))| (k, v))
        .collect()
}

/// Computes initial `progress` at `t = 0.0` for an `AnimationSpec` if active at `t = 0`.
pub fn initial_animation_progress(spec: &AnimationSpec) -> Option<f32> {
    if spec.name.eq_ignore_ascii_case("none") || spec.name.is_empty() {
        return None;
    }
    if spec.delay_sec > 0.0
        && !matches!(
            spec.fill_mode,
            crate::values::AnimationFillMode::Backwards | crate::values::AnimationFillMode::Both
        )
    {
        return None;
    }
    let raw_t = if spec.duration_sec > 0.0 && spec.delay_sec < 0.0 {
        ((-spec.delay_sec) / spec.duration_sec).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let directed = match spec.direction {
        crate::values::AnimationDirection::Reverse
        | crate::values::AnimationDirection::AlternateReverse => 1.0 - raw_t,
        _ => raw_t,
    };
    Some(evaluate_timing_function(spec.timing_function, directed))
}

#[allow(dead_code)]
fn _unused_ctx(_ctx: &ValueEvalContext) {}

#[cfg(test)]
mod tests {
    use super::*;
    use css_syntax::parse_list_of_declarations;

    #[test]
    fn keyframe_selectors_and_important_ignored() {
        let decls = parse_list_of_declarations("color: green; opacity: 0.2 !important;");
        let collected = collect_keyframe_declarations(&decls);
        // `opacity` had `!important` so it must be ignored.
        assert!(!collected.iter().any(|d| d.property == PropertyId::Opacity));
        assert!(collected.iter().any(|d| d.property == PropertyId::Color));

        let stops =
            parse_keyframe_selectors(&css_syntax::parse_list_of_component_values("from, 50%, to"))
                .unwrap();
        assert_eq!(stops, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn keyframe_registry_layer_override() {
        let mut reg = KeyframeRegistry::new();
        reg.register(KeyframeRule {
            name: "anim".to_string(),
            origin: Origin::Author,
            layer_rank: 0,
            source_order: 1,
            stops: Vec::new(),
        });
        reg.register(KeyframeRule {
            name: "anim".to_string(),
            origin: Origin::Author,
            layer_rank: u32::MAX, // unlayered overrides layered
            source_order: 0,
            stops: vec![KeyframeStop {
                offsets: vec![0.0],
                declarations: Vec::new(),
            }],
        });
        assert_eq!(reg.get("anim").unwrap().stops.len(), 1);
    }

    #[test]
    fn interpolable_value_px_color_visibility_and_easing() {
        let p = interpolate_value(
            &InterpolableValue::Px(10.0),
            &InterpolableValue::Px(30.0),
            0.25,
        );
        assert_eq!(p, InterpolableValue::Px(15.0));

        let c = interpolate_value(
            &InterpolableValue::Color(RgbaColor::new(255, 0, 0, 255)),
            &InterpolableValue::Color(RgbaColor::new(0, 0, 255, 255)),
            0.5,
        );
        assert_eq!(
            c,
            InterpolableValue::Color(RgbaColor::new(128, 0, 128, 255))
        );

        // Premultiplied alpha with transparent endpoint preserves RGB hue instead of blackening
        let c_trans = interpolate_value(
            &InterpolableValue::Color(RgbaColor::new(0, 200, 0, 255)),
            &InterpolableValue::Color(RgbaColor::TRANSPARENT),
            0.5,
        );
        if let InterpolableValue::Color(rgba) = c_trans {
            assert_eq!(rgba.g, 200);
            assert!(rgba.a >= 127 && rgba.a <= 128);
        } else {
            panic!("expected color");
        }

        let v0 = interpolate_value(
            &InterpolableValue::Visibility(VisibilityMode::Visible),
            &InterpolableValue::Visibility(VisibilityMode::Hidden),
            0.49,
        );
        let v1 = interpolate_value(
            &InterpolableValue::Visibility(VisibilityMode::Visible),
            &InterpolableValue::Visibility(VisibilityMode::Hidden),
            0.5,
        );
        assert_eq!(v0, InterpolableValue::Visibility(VisibilityMode::Visible));
        assert_eq!(v1, InterpolableValue::Visibility(VisibilityMode::Hidden));

        assert!((evaluate_timing_function(TimingFunction::Linear, 0.4) - 0.4).abs() < 1e-5);
        assert!((evaluate_timing_function(TimingFunction::Ease, 0.5) - 0.802).abs() < 0.02);
    }
}
