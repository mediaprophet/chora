//! Clean-room W3C CSS Color Module Level 4 & 5 parser, conversions, `color-mix()`, and gamut mapping.

use crate::ValueEvalContext;
use crate::math::{CalcResolved, CalcType, eval_calc, is_math_function_name, parse_math_function};
use crate::values::{AngleUnit, angle_unit_from_str, trim_whitespace};
use browser_abi::style::RgbaColor;
use css_syntax::{ComponentValue, TokenKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    Srgb,
    SrgbLinear,
    DisplayP3,
    A98Rgb,
    ProphotoRgb,
    Rec2020,
    XyzD50,
    XyzD65,
    Lab,
    Lch,
    Oklab,
    Oklch,
    Hsl,
    Hwb,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HueInterpolation {
    #[default]
    Shorter,
    Longer,
    Increasing,
    Decreasing,
}

/// High-precision color representation preserving `currentColor`, CSS Color 4 spaces, and `color-mix()`.
#[derive(Clone, Debug, PartialEq)]
pub enum CssColor {
    CurrentColor,
    Transparent,
    Srgb {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    ColorSpace {
        space: ColorSpace,
        c1: Option<f32>,
        c2: Option<f32>,
        c3: Option<f32>,
        alpha: Option<f32>,
    },
    Mix {
        space: ColorSpace,
        hue_method: HueInterpolation,
        left: Box<CssColor>,
        left_pct: Option<f32>,
        right: Box<CssColor>,
        right_pct: Option<f32>,
    },
    LightDark {
        light: Box<CssColor>,
        dark: Box<CssColor>,
    },
}

#[allow(clippy::result_unit_err)]
pub fn parse_color(values: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    parse_color_inner(values, 0)
}

fn parse_color_inner(values: &[ComponentValue<'_>], depth: usize) -> Result<CssColor, ()> {
    if depth > 32 {
        return Err(());
    }
    let trimmed = trim_whitespace(values);
    if trimmed.len() != 1 {
        return Err(());
    }
    match &trimmed[0] {
        ComponentValue::PreservedToken(tok) => match &tok.kind {
            TokenKind::Ident(ident) => {
                let lower = ident.to_ascii_lowercase();
                if lower == "currentcolor" {
                    return Ok(CssColor::CurrentColor);
                }
                if lower == "transparent" {
                    return Ok(CssColor::Transparent);
                }
                let rgba = named_color_rgba(&lower).ok_or(())?;
                Ok(CssColor::Srgb {
                    r: f32::from(rgba.r) / 255.0,
                    g: f32::from(rgba.g) / 255.0,
                    b: f32::from(rgba.b) / 255.0,
                    a: f32::from(rgba.a) / 255.0,
                })
            }
            TokenKind::Hash { value, .. } => parse_hex_color(value),
            _ => Err(()),
        },
        ComponentValue::Function(func) => {
            let name = func.name.to_ascii_lowercase();
            match name.as_str() {
                "rgb" | "rgba" => parse_rgb_fn(&func.value),
                "hsl" | "hsla" => parse_hsl_fn(&func.value),
                "hwb" => parse_hwb_fn(&func.value),
                "lab" => parse_lab_fn(&func.value),
                "lch" => parse_lch_fn(&func.value),
                "oklab" => parse_oklab_fn(&func.value),
                "oklch" => parse_oklch_fn(&func.value),
                "color" => parse_color_fn(&func.value),
                "color-mix" => parse_color_mix_fn(&func.value, depth + 1),
                "light-dark" => parse_light_dark_fn(&func.value, depth + 1),
                _ => Err(()),
            }
        }
        ComponentValue::SimpleBlock(_) => Err(()),
    }
}

fn parse_hex_color(hex: &str) -> Result<CssColor, ()> {
    let bytes = hex.as_bytes();
    let hex_val = |b: u8| -> Result<u8, ()> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(()),
        }
    };
    let hex2 = |hi: u8, lo: u8| -> Result<u8, ()> { Ok((hex_val(hi)? << 4) | hex_val(lo)?) };
    let (r, g, b, a) = match bytes.len() {
        3 => {
            let r = hex_val(bytes[0])? * 17;
            let g = hex_val(bytes[1])? * 17;
            let b = hex_val(bytes[2])? * 17;
            (r, g, b, 255)
        }
        4 => {
            let r = hex_val(bytes[0])? * 17;
            let g = hex_val(bytes[1])? * 17;
            let b = hex_val(bytes[2])? * 17;
            let a = hex_val(bytes[3])? * 17;
            (r, g, b, a)
        }
        6 => (
            hex2(bytes[0], bytes[1])?,
            hex2(bytes[2], bytes[3])?,
            hex2(bytes[4], bytes[5])?,
            255,
        ),
        8 => (
            hex2(bytes[0], bytes[1])?,
            hex2(bytes[2], bytes[3])?,
            hex2(bytes[4], bytes[5])?,
            hex2(bytes[6], bytes[7])?,
        ),
        _ => return Err(()),
    };
    Ok(CssColor::Srgb {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: f32::from(a) / 255.0,
    })
}

fn split_commas<'a, 'b>(values: &'b [ComponentValue<'a>]) -> Vec<&'b [ComponentValue<'a>]> {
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
    parts
}

fn space_separated_items<'a, 'b>(values: &'b [ComponentValue<'a>]) -> Vec<&'b ComponentValue<'a>> {
    values
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::PreservedToken(tok) if tok.kind.is_whitespace()))
        .collect()
}

fn split_slash<'a, 'b>(
    items: &[&'b ComponentValue<'a>],
) -> Result<
    (
        Vec<&'b ComponentValue<'a>>,
        Option<Vec<&'b ComponentValue<'a>>>,
    ),
    (),
> {
    let mut slash_idx = None;
    for (i, cv) in items.iter().enumerate() {
        if let ComponentValue::PreservedToken(tok) = cv
            && matches!(tok.kind, TokenKind::Delim('/'))
        {
            if slash_idx.is_some() {
                return Err(());
            }
            slash_idx = Some(i);
        }
    }
    match slash_idx {
        None => Ok((items.to_vec(), None)),
        Some(idx) => {
            if idx == 0 || idx + 1 >= items.len() {
                return Err(());
            }
            Ok((items[..idx].to_vec(), Some(items[idx + 1..].to_vec())))
        }
    }
}

fn is_none_ident(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(tok)
            if matches!(&tok.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("none"))
    )
}

#[derive(Clone, Copy)]
enum NumOrPct {
    Num(f32),
    Pct(f32),
}

fn eval_const_math(func: &css_syntax::Function<'_>, expected: CalcType) -> Result<f32, ()> {
    if !is_math_function_name(&func.name) {
        return Err(());
    }
    let expr = parse_math_function(&func.name, &func.value, expected)?;
    let ctx = ValueEvalContext::default();
    let res = eval_calc(&expr, &ctx, None, expected)?;
    let v = match res {
        CalcResolved::Number(x) | CalcResolved::Percent(x) | CalcResolved::Deg(x) => x,
        _ => return Err(()),
    };
    if v.is_nan() {
        Ok(0.0)
    } else if v.is_infinite() {
        Ok(if v.is_sign_positive() {
            f32::MAX
        } else {
            f32::MIN
        })
    } else {
        Ok(v as f32)
    }
}

fn parse_num_or_pct_item(cv: &ComponentValue<'_>) -> Result<NumOrPct, ()> {
    match cv {
        ComponentValue::PreservedToken(tok) => match tok.kind {
            TokenKind::Number(n) => Ok(NumOrPct::Num(n.value as f32)),
            TokenKind::Percentage(n) => Ok(NumOrPct::Pct(n.value as f32)),
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            if let Ok(n) = eval_const_math(f, CalcType::Number) {
                return Ok(NumOrPct::Num(n));
            }
            if let Ok(p) = eval_const_math(f, CalcType::Percent) {
                return Ok(NumOrPct::Pct(p));
            }
            Err(())
        }
        _ => Err(()),
    }
}

fn parse_opt_num_or_pct(cv: &ComponentValue<'_>) -> Result<Option<NumOrPct>, ()> {
    if is_none_ident(cv) {
        Ok(None)
    } else {
        Ok(Some(parse_num_or_pct_item(cv)?))
    }
}

fn parse_alpha_item(cv: &ComponentValue<'_>) -> Result<Option<f32>, ()> {
    if is_none_ident(cv) {
        return Ok(None);
    }
    let v = match parse_num_or_pct_item(cv)? {
        NumOrPct::Num(n) => n,
        NumOrPct::Pct(p) => p / 100.0,
    };
    Ok(Some(v.clamp(0.0, 1.0)))
}

fn parse_hue_item(cv: &ComponentValue<'_>) -> Result<Option<f32>, ()> {
    if is_none_ident(cv) {
        return Ok(None);
    }
    let deg = match cv {
        ComponentValue::PreservedToken(tok) => match &tok.kind {
            TokenKind::Number(n) => n.value as f32,
            TokenKind::Dimension { num, unit } => {
                let au = angle_unit_from_str(unit).ok_or(())?;
                match au {
                    AngleUnit::Deg => num.value as f32,
                    AngleUnit::Rad => (num.value as f32).to_degrees(),
                    AngleUnit::Grad => (num.value as f32) * 0.9,
                    AngleUnit::Turn => (num.value as f32) * 360.0,
                }
            }
            _ => return Err(()),
        },
        ComponentValue::Function(f) => {
            if let Ok(d) = eval_const_math(f, CalcType::Angle) {
                d
            } else {
                eval_const_math(f, CalcType::Number)?
            }
        }
        _ => return Err(()),
    };
    Ok(Some(deg.rem_euclid(360.0)))
}

fn parse_rgb_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    if args.iter().any(
        |cv| matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)),
    ) {
        // Legacy comma syntax
        let parts = split_commas(args);
        if parts.len() != 3 && parts.len() != 4 {
            return Err(());
        }
        let mut channels = [0.0f32; 3];
        let mut saw_num = false;
        let mut saw_pct = false;
        for (i, part) in parts[..3].iter().enumerate() {
            let t = trim_whitespace(part);
            if t.len() != 1 {
                return Err(());
            }
            match parse_num_or_pct_item(&t[0])? {
                NumOrPct::Num(n) => {
                    saw_num = true;
                    channels[i] = (n / 255.0).clamp(0.0, 1.0);
                }
                NumOrPct::Pct(p) => {
                    saw_pct = true;
                    channels[i] = (p / 100.0).clamp(0.0, 1.0);
                }
            }
        }
        if saw_num && saw_pct {
            return Err(());
        }
        let alpha = if parts.len() == 4 {
            let t = trim_whitespace(parts[3]);
            if t.len() != 1 || is_none_ident(&t[0]) {
                return Err(());
            }
            parse_alpha_item(&t[0])?.unwrap_or(1.0)
        } else {
            1.0
        };
        return Ok(CssColor::Srgb {
            r: channels[0],
            g: channels[1],
            b: channels[2],
            a: alpha,
        });
    }

    // Modern space-separated syntax
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let mut vals = [None; 3];
    for i in 0..3 {
        vals[i] = match parse_opt_num_or_pct(chans[i])? {
            None => None,
            Some(NumOrPct::Num(n)) => Some(n / 255.0),
            Some(NumOrPct::Pct(p)) => Some(p / 100.0),
        };
    }
    if let (Some(r), Some(g), Some(b), Some(a)) = (vals[0], vals[1], vals[2], alpha) {
        Ok(CssColor::Srgb { r, g, b, a })
    } else {
        Ok(CssColor::ColorSpace {
            space: ColorSpace::Srgb,
            c1: vals[0],
            c2: vals[1],
            c3: vals[2],
            alpha,
        })
    }
}

fn parse_hsl_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    if args.iter().any(
        |cv| matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)),
    ) {
        let parts = split_commas(args);
        if parts.len() != 3 && parts.len() != 4 {
            return Err(());
        }
        let t0 = trim_whitespace(parts[0]);
        let t1 = trim_whitespace(parts[1]);
        let t2 = trim_whitespace(parts[2]);
        if t0.len() != 1 || t1.len() != 1 || t2.len() != 1 {
            return Err(());
        }
        let h = parse_hue_item(&t0[0])?.ok_or(())?;
        let s = match parse_num_or_pct_item(&t1[0])? {
            NumOrPct::Pct(p) => p,
            NumOrPct::Num(_) => return Err(()),
        };
        let l = match parse_num_or_pct_item(&t2[0])? {
            NumOrPct::Pct(p) => p,
            NumOrPct::Num(_) => return Err(()),
        };
        let a = if parts.len() == 4 {
            let t3 = trim_whitespace(parts[3]);
            if t3.len() != 1 || is_none_ident(&t3[0]) {
                return Err(());
            }
            parse_alpha_item(&t3[0])?.unwrap_or(1.0)
        } else {
            1.0
        };
        return Ok(CssColor::ColorSpace {
            space: ColorSpace::Hsl,
            c1: Some(h),
            c2: Some(s.max(0.0)),
            c3: Some(l),
            alpha: Some(a),
        });
    }

    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let h = parse_hue_item(chans[0])?;
    let s = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n.max(0.0),
    });
    let l = parse_opt_num_or_pct(chans[2])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n,
    });
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Hsl,
        c1: h,
        c2: s,
        c3: l,
        alpha,
    })
}

fn parse_hwb_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    if args.iter().any(
        |cv| matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)),
    ) {
        return Err(());
    }
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let h = parse_hue_item(chans[0])?;
    let w = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n,
    });
    let b = parse_opt_num_or_pct(chans[2])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n,
    });
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Hwb,
        c1: h,
        c2: w,
        c3: b,
        alpha,
    })
}

fn parse_lab_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let l = parse_opt_num_or_pct(chans[0])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n.clamp(0.0, 100.0),
    });
    let a = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) => n,
        NumOrPct::Pct(p) => p * 1.25,
    });
    let b = parse_opt_num_or_pct(chans[2])?.map(|v| match v {
        NumOrPct::Num(n) => n,
        NumOrPct::Pct(p) => p * 1.25,
    });
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Lab,
        c1: l,
        c2: a,
        c3: b,
        alpha,
    })
}

fn parse_lch_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let l = parse_opt_num_or_pct(chans[0])?.map(|v| match v {
        NumOrPct::Num(n) | NumOrPct::Pct(n) => n.clamp(0.0, 100.0),
    });
    let c = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) => n.max(0.0),
        NumOrPct::Pct(p) => (p * 1.5).max(0.0),
    });
    let h = parse_hue_item(chans[2])?;
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Lch,
        c1: l,
        c2: c,
        c3: h,
        alpha,
    })
}

fn parse_oklab_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let l = parse_opt_num_or_pct(chans[0])?.map(|v| match v {
        NumOrPct::Num(n) => n.clamp(0.0, 1.0),
        NumOrPct::Pct(p) => (p / 100.0).clamp(0.0, 1.0),
    });
    let a = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) => n,
        NumOrPct::Pct(p) => p * 0.004,
    });
    let b = parse_opt_num_or_pct(chans[2])?.map(|v| match v {
        NumOrPct::Num(n) => n,
        NumOrPct::Pct(p) => p * 0.004,
    });
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Oklab,
        c1: l,
        c2: a,
        c3: b,
        alpha,
    })
}

fn parse_oklch_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = space_separated_items(args);
    let (chans, alpha_items) = split_slash(&items)?;
    if chans.len() != 3 {
        return Err(());
    }
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let l = parse_opt_num_or_pct(chans[0])?.map(|v| match v {
        NumOrPct::Num(n) => n.clamp(0.0, 1.0),
        NumOrPct::Pct(p) => (p / 100.0).clamp(0.0, 1.0),
    });
    let c = parse_opt_num_or_pct(chans[1])?.map(|v| match v {
        NumOrPct::Num(n) => n.max(0.0),
        NumOrPct::Pct(p) => (p * 0.004).max(0.0),
    });
    let h = parse_hue_item(chans[2])?;
    Ok(CssColor::ColorSpace {
        space: ColorSpace::Oklch,
        c1: l,
        c2: c,
        c3: h,
        alpha,
    })
}

fn parse_color_fn(args: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = space_separated_items(args);
    let (body, alpha_items) = split_slash(&items)?;
    if body.len() != 4 {
        return Err(());
    }
    let ComponentValue::PreservedToken(space_tok) = body[0] else {
        return Err(());
    };
    let TokenKind::Ident(space_name) = &space_tok.kind else {
        return Err(());
    };
    let space = match space_name.to_ascii_lowercase().as_str() {
        "srgb" => ColorSpace::Srgb,
        "srgb-linear" => ColorSpace::SrgbLinear,
        "display-p3" => ColorSpace::DisplayP3,
        "a98-rgb" => ColorSpace::A98Rgb,
        "prophoto-rgb" => ColorSpace::ProphotoRgb,
        "rec2020" => ColorSpace::Rec2020,
        "xyz" | "xyz-d65" => ColorSpace::XyzD65,
        "xyz-d50" => ColorSpace::XyzD50,
        _ => return Err(()),
    };
    let alpha = match alpha_items {
        None => Some(1.0),
        Some(a) => {
            if a.len() != 1 {
                return Err(());
            }
            parse_alpha_item(a[0])?
        }
    };
    let mut c = [None; 3];
    for i in 0..3 {
        c[i] = parse_opt_num_or_pct(body[i + 1])?.map(|v| match v {
            NumOrPct::Num(n) => n,
            NumOrPct::Pct(p) => p / 100.0,
        });
    }
    Ok(CssColor::ColorSpace {
        space,
        c1: c[0],
        c2: c[1],
        c3: c[2],
        alpha,
    })
}

fn parse_color_mix_fn(args: &[ComponentValue<'_>], depth: usize) -> Result<CssColor, ()> {
    let parts = split_commas(args);
    if parts.len() != 3 {
        return Err(());
    }
    let (space, hue_method) = parse_interpolation_method(parts[0])?;
    let (left, left_pct) = parse_color_mix_arg(parts[1], depth)?;
    let (right, right_pct) = parse_color_mix_arg(parts[2], depth)?;
    if let (Some(p1), Some(p2)) = (left_pct, right_pct)
        && p1 + p2 == 0.0
    {
        return Err(());
    }
    Ok(CssColor::Mix {
        space,
        hue_method,
        left: Box::new(left),
        left_pct,
        right: Box::new(right),
        right_pct,
    })
}

fn parse_interpolation_method(
    slice: &[ComponentValue<'_>],
) -> Result<(ColorSpace, HueInterpolation), ()> {
    let items = space_separated_items(slice);
    if items.len() < 2 {
        return Err(());
    }
    let ident_at = |idx: usize| -> Result<String, ()> {
        let ComponentValue::PreservedToken(t) = items[idx] else {
            return Err(());
        };
        let TokenKind::Ident(s) = &t.kind else {
            return Err(());
        };
        Ok(s.to_ascii_lowercase())
    };
    if ident_at(0)? != "in" {
        return Err(());
    }
    let space_str = ident_at(1)?;
    let (space, is_polar) = match space_str.as_str() {
        "srgb" => (ColorSpace::Srgb, false),
        "srgb-linear" => (ColorSpace::SrgbLinear, false),
        "display-p3" => (ColorSpace::DisplayP3, false),
        "a98-rgb" => (ColorSpace::A98Rgb, false),
        "prophoto-rgb" => (ColorSpace::ProphotoRgb, false),
        "rec2020" => (ColorSpace::Rec2020, false),
        "xyz" | "xyz-d65" => (ColorSpace::XyzD65, false),
        "xyz-d50" => (ColorSpace::XyzD50, false),
        "lab" => (ColorSpace::Lab, false),
        "oklab" => (ColorSpace::Oklab, false),
        "hsl" => (ColorSpace::Hsl, true),
        "hwb" => (ColorSpace::Hwb, true),
        "lch" => (ColorSpace::Lch, true),
        "oklch" => (ColorSpace::Oklch, true),
        _ => return Err(()),
    };
    if items.len() == 2 {
        return Ok((space, HueInterpolation::Shorter));
    }
    if !is_polar || items.len() != 4 || ident_at(3)? != "hue" {
        return Err(());
    }
    let hue_method = match ident_at(2)?.as_str() {
        "shorter" => HueInterpolation::Shorter,
        "longer" => HueInterpolation::Longer,
        "increasing" => HueInterpolation::Increasing,
        "decreasing" => HueInterpolation::Decreasing,
        _ => return Err(()),
    };
    Ok((space, hue_method))
}

fn parse_color_mix_arg(
    slice: &[ComponentValue<'_>],
    depth: usize,
) -> Result<(CssColor, Option<f32>), ()> {
    let items = space_separated_items(slice);
    match items.len() {
        1 => Ok((
            parse_color_inner(std::slice::from_ref(items[0]), depth)?,
            None,
        )),
        2 => {
            if let Ok(p) = parse_mix_pct(items[1]) {
                let c = parse_color_inner(std::slice::from_ref(items[0]), depth)?;
                Ok((c, Some(p)))
            } else if let Ok(p) = parse_mix_pct(items[0]) {
                let c = parse_color_inner(std::slice::from_ref(items[1]), depth)?;
                Ok((c, Some(p)))
            } else {
                Err(())
            }
        }
        _ => Err(()),
    }
}

fn parse_mix_pct(cv: &ComponentValue<'_>) -> Result<f32, ()> {
    let p = match cv {
        ComponentValue::PreservedToken(tok) => match tok.kind {
            TokenKind::Percentage(n) => n.value as f32,
            _ => return Err(()),
        },
        ComponentValue::Function(f) => eval_const_math(f, CalcType::Percent)?,
        _ => return Err(()),
    };
    if (0.0..=100.0).contains(&p) {
        Ok(p)
    } else {
        Err(())
    }
}

fn parse_light_dark_fn(args: &[ComponentValue<'_>], depth: usize) -> Result<CssColor, ()> {
    let parts = split_commas(args);
    if parts.len() != 2 {
        return Err(());
    }
    let light = parse_color_inner(parts[0], depth)?;
    let dark = parse_color_inner(parts[1], depth)?;
    Ok(CssColor::LightDark {
        light: Box::new(light),
        dark: Box::new(dark),
    })
}

pub fn resolve_color(color: &CssColor, ctx: &ValueEvalContext) -> RgbaColor {
    let rgba = resolve_color_f32(color, ctx);
    RgbaColor::new(
        (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

pub fn resolve_color_f32(color: &CssColor, ctx: &ValueEvalContext) -> [f32; 4] {
    let (space, c, a) = eval_color_in_space(color, ctx, 0);
    let srgb = space_to_srgb_gamut_mapped(
        space,
        [
            c[0].unwrap_or(0.0),
            c[1].unwrap_or(0.0),
            c[2].unwrap_or(0.0),
        ],
    );
    [srgb[0], srgb[1], srgb[2], a.unwrap_or(0.0).clamp(0.0, 1.0)]
}

fn eval_color_in_space(
    color: &CssColor,
    ctx: &ValueEvalContext,
    depth: usize,
) -> (ColorSpace, [Option<f32>; 3], Option<f32>) {
    if depth > 32 {
        return (
            ColorSpace::Srgb,
            [Some(0.0), Some(0.0), Some(0.0)],
            Some(0.0),
        );
    }
    match color {
        CssColor::CurrentColor => (
            ColorSpace::Srgb,
            [
                Some(f32::from(ctx.current_color.r) / 255.0),
                Some(f32::from(ctx.current_color.g) / 255.0),
                Some(f32::from(ctx.current_color.b) / 255.0),
            ],
            Some(f32::from(ctx.current_color.a) / 255.0),
        ),
        CssColor::Transparent => (
            ColorSpace::Srgb,
            [Some(0.0), Some(0.0), Some(0.0)],
            Some(0.0),
        ),
        CssColor::Srgb { r, g, b, a } => {
            (ColorSpace::Srgb, [Some(*r), Some(*g), Some(*b)], Some(*a))
        }
        CssColor::ColorSpace {
            space,
            c1,
            c2,
            c3,
            alpha,
        } => (*space, [*c1, *c2, *c3], *alpha),
        CssColor::LightDark { light, dark } => {
            if ctx.is_dark_color_scheme {
                eval_color_in_space(dark, ctx, depth + 1)
            } else {
                eval_color_in_space(light, ctx, depth + 1)
            }
        }
        CssColor::Mix {
            space,
            hue_method,
            left,
            left_pct,
            right,
            right_pct,
        } => {
            let (p1, p2) = match (*left_pct, *right_pct) {
                (None, None) => (50.0, 50.0),
                (Some(a), None) => (a, 100.0 - a),
                (None, Some(b)) => (100.0 - b, b),
                (Some(a), Some(b)) => (a, b),
            };
            let sum = p1 + p2;
            if sum <= 0.0 {
                return (
                    ColorSpace::Srgb,
                    [Some(0.0), Some(0.0), Some(0.0)],
                    Some(0.0),
                );
            }
            let alpha_mult = if sum < 100.0 { sum / 100.0 } else { 1.0 };
            let t = (p2 / sum) as f64;

            let (ls, lc, la) = eval_color_in_space(left, ctx, depth + 1);
            let (rs, rc, ra) = eval_color_in_space(right, ctx, depth + 1);

            let mut c1_arr = convert_space(ls, lc, *space);
            let mut c2_arr = convert_space(rs, rc, *space);

            // Carry forward analogous missing components per CSS Color 4 §12.2
            for i in 0..3 {
                if c1_arr[i].is_none() && c2_arr[i].is_some() {
                    c1_arr[i] = c2_arr[i];
                } else if c2_arr[i].is_none() && c1_arr[i].is_some() {
                    c2_arr[i] = c1_arr[i];
                }
            }
            let a1 = la.or(ra).unwrap_or(0.0) as f64;
            let a2 = ra.or(la).unwrap_or(0.0) as f64;
            let a_interp = a1 * (1.0 - t) + a2 * t;

            let is_polar = matches!(
                space,
                ColorSpace::Hsl | ColorSpace::Hwb | ColorSpace::Lch | ColorSpace::Oklch
            );
            let hue_idx = match space {
                ColorSpace::Hsl | ColorSpace::Hwb => Some(0),
                ColorSpace::Lch | ColorSpace::Oklch => Some(2),
                _ => None,
            };

            let mut out = [None; 3];
            for i in 0..3 {
                let (Some(v1), Some(v2)) = (c1_arr[i], c2_arr[i]) else {
                    continue;
                };
                if is_polar && Some(i) == hue_idx {
                    out[i] = Some(interpolate_hue(v1 as f64, v2 as f64, t, *hue_method) as f32);
                } else if a_interp > 0.0 {
                    let premul = (v1 as f64) * a1 * (1.0 - t) + (v2 as f64) * a2 * t;
                    out[i] = Some((premul / a_interp) as f32);
                } else {
                    out[i] = Some(((v1 as f64) * (1.0 - t) + (v2 as f64) * t) as f32);
                }
            }
            let final_alpha = (a_interp * (alpha_mult as f64)).clamp(0.0, 1.0) as f32;
            (*space, out, Some(final_alpha))
        }
    }
}

fn interpolate_hue(h1: f64, h2: f64, t: f64, method: HueInterpolation) -> f64 {
    let mut a = h1.rem_euclid(360.0);
    let mut b = h2.rem_euclid(360.0);
    match method {
        HueInterpolation::Shorter => {
            let diff = b - a;
            if diff > 180.0 {
                a += 360.0;
            } else if diff < -180.0 {
                b += 360.0;
            }
        }
        HueInterpolation::Longer => {
            let diff = b - a;
            if diff > 0.0 && diff < 180.0 {
                a += 360.0;
            } else if diff > -180.0 && diff <= 0.0 {
                b += 360.0;
            }
        }
        HueInterpolation::Increasing => {
            if b < a {
                b += 360.0;
            }
        }
        HueInterpolation::Decreasing => {
            if a < b {
                a += 360.0;
            }
        }
    }
    (a + (b - a) * t).rem_euclid(360.0)
}

// ---------------------------------------------------------------------------
// W3C CSS Color 4 Color-Space Conversions (D65 / D50 / Bradford / OKLab)
// ---------------------------------------------------------------------------

const D50: [f64; 3] = [0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585];

fn mul_mat3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn lin_srgb_component(val: f64) -> f64 {
    let sign = if val < 0.0 { -1.0 } else { 1.0 };
    let abs = val.abs();
    if abs <= 0.04045 {
        val / 12.92
    } else {
        sign * ((abs + 0.055) / 1.055).powf(2.4)
    }
}

fn gam_srgb_component(val: f64) -> f64 {
    let sign = if val < 0.0 { -1.0 } else { 1.0 };
    let abs = val.abs();
    if abs > 0.0031308 {
        sign * (1.055 * abs.powf(1.0 / 2.4) - 0.055)
    } else {
        12.92 * val
    }
}

fn lin_srgb_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [506752.0 / 1228815.0, 87881.0 / 245763.0, 12673.0 / 70218.0],
            [87098.0 / 409605.0, 175762.0 / 245763.0, 12673.0 / 175545.0],
            [7918.0 / 409605.0, 87881.0 / 737289.0, 1001167.0 / 1053270.0],
        ],
        rgb,
    )
}

fn xyz_d65_to_lin_srgb(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [12831.0 / 3959.0, -329.0 / 214.0, -1974.0 / 3959.0],
            [
                -851781.0 / 878810.0,
                1648619.0 / 878810.0,
                36519.0 / 878810.0,
            ],
            [705.0 / 12673.0, -2585.0 / 12673.0, 705.0 / 667.0],
        ],
        xyz,
    )
}

fn lin_p3_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                608311.0 / 1250200.0,
                189793.0 / 714400.0,
                198249.0 / 1000160.0,
            ],
            [
                35783.0 / 156275.0,
                247089.0 / 357200.0,
                198249.0 / 2500400.0,
            ],
            [0.0, 32229.0 / 714400.0, 5220557.0 / 5000800.0],
        ],
        rgb,
    )
}

fn xyz_d65_to_lin_p3(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                446124.0 / 178915.0,
                -333277.0 / 357830.0,
                -72051.0 / 178915.0,
            ],
            [-14852.0 / 17905.0, 63121.0 / 35810.0, 423.0 / 17905.0],
            [11844.0 / 330415.0, -50337.0 / 660830.0, 316169.0 / 330415.0],
        ],
        xyz,
    )
}

fn lin_a98_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                573536.0 / 994567.0,
                263643.0 / 1420810.0,
                187206.0 / 994567.0,
            ],
            [
                591459.0 / 1989134.0,
                6239551.0 / 9945670.0,
                374412.0 / 4972835.0,
            ],
            [
                53769.0 / 1989134.0,
                351524.0 / 4972835.0,
                4929758.0 / 4972835.0,
            ],
        ],
        rgb,
    )
}

fn xyz_d65_to_lin_a98(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                1829569.0 / 896150.0,
                -506331.0 / 896150.0,
                -308931.0 / 896150.0,
            ],
            [
                -851781.0 / 878810.0,
                1648619.0 / 878810.0,
                36519.0 / 878810.0,
            ],
            [
                16779.0 / 1248040.0,
                -147721.0 / 1248040.0,
                1266979.0 / 1248040.0,
            ],
        ],
        xyz,
    )
}

fn lin_prophoto_to_xyz_d50(rgb: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [0.7977666449006423, 0.13518129740053308, 0.0313477341283922],
            [0.2880748288194013, 0.711835234241873, 0.00008993693872564],
            [0.0, 0.0, 0.8251046025104602],
        ],
        rgb,
    )
}

fn xyz_d50_to_lin_prophoto(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                1.3457868816471583,
                -0.25557208737979464,
                -0.05110186497554526,
            ],
            [-0.5446307051249019, 1.5082477428451468, 0.02052744743642139],
            [0.0, 0.0, 1.2119675456389452],
        ],
        xyz,
    )
}

fn lin_rec2020_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                63426534.0 / 99577255.0,
                20160776.0 / 139408157.0,
                47086771.0 / 278816314.0,
            ],
            [
                26158966.0 / 99577255.0,
                472592308.0 / 697040785.0,
                8267143.0 / 139408157.0,
            ],
            [0.0, 19567812.0 / 697040785.0, 295819943.0 / 278816314.0],
        ],
        rgb,
    )
}

fn xyz_d65_to_lin_rec2020(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                30757411.0 / 17917100.0,
                -6372589.0 / 17917100.0,
                -4539589.0 / 17917100.0,
            ],
            [
                -19765991.0 / 29648200.0,
                47925759.0 / 29648200.0,
                467509.0 / 29648200.0,
            ],
            [
                792561.0 / 44930125.0,
                -1921689.0 / 44930125.0,
                42328811.0 / 44930125.0,
            ],
        ],
        xyz,
    )
}

fn d65_to_d50(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [
                1.0479297925449969,
                0.022946870601609652,
                -0.05019226628920524,
            ],
            [
                0.02962780877005599,
                0.9904344267538799,
                -0.017073799063418826,
            ],
            [
                -0.009243040646204504,
                0.015055191490298152,
                0.7518742814281371,
            ],
        ],
        xyz,
    )
}

fn d50_to_d65(xyz: [f64; 3]) -> [f64; 3] {
    mul_mat3(
        [
            [0.955473421488075, -0.02309845494876471, 0.06325924320057072],
            [
                -0.0283697093338637,
                1.0099953980813041,
                0.021041441191917323,
            ],
            [
                0.012314014864481998,
                -0.020507649298898964,
                1.330365926242124,
            ],
        ],
        xyz,
    )
}

fn xyz_d50_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    let eps = 216.0 / 24389.0;
    let kappa = 24389.0 / 27.0;
    let f = |v: f64| {
        if v > eps {
            v.cbrt()
        } else {
            (kappa * v + 16.0) / 116.0
        }
    };
    let fx = f(xyz[0] / D50[0]);
    let fy = f(xyz[1] / D50[1]);
    let fz = f(xyz[2] / D50[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn lab_to_xyz_d50(lab: [f64; 3]) -> [f64; 3] {
    let kappa = 24389.0 / 27.0;
    let eps = 216.0 / 24389.0;
    let l116 = lab[0] / 116.0;
    let fy = l116 + 16.0 / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let x = if fx.powi(3) > eps {
        fx.powi(3)
    } else {
        (l116 + lab[1] / 500.0) * (116.0 / kappa)
    };
    let y = if lab[0] > kappa * eps {
        ((lab[0] + 16.0) / 116.0).powi(3)
    } else {
        lab[0] / kappa
    };
    let z = if fz.powi(3) > eps {
        fz.powi(3)
    } else {
        (l116 - lab[2] / 200.0) * (116.0 / kappa)
    };
    [x * D50[0], y * D50[1], z * D50[2]]
}

#[allow(clippy::excessive_precision)]
fn xyz_d65_to_oklab(xyz: [f64; 3]) -> [f64; 3] {
    let lms = mul_mat3(
        [
            [0.8190224379967030, 0.3619062600528904, -0.1288737815209879],
            [0.0329836539323885, 0.9292868615863434, 0.0361446663506424],
            [0.0481771893596242, 0.2642395317527308, 0.6335478284694309],
        ],
        xyz,
    );
    mul_mat3(
        [
            [0.2104542683093140, 0.7936177747023054, -0.0040720430116193],
            [1.9779985324311684, -2.4285922420485799, 0.4505937096174110],
            [0.0259040424655478, 0.7827717124575296, -0.8086757549230774],
        ],
        [lms[0].cbrt(), lms[1].cbrt(), lms[2].cbrt()],
    )
}

#[allow(clippy::excessive_precision)]
fn oklab_to_xyz_d65(oklab: [f64; 3]) -> [f64; 3] {
    let lms_nl = mul_mat3(
        [
            [1.0, 0.3963377773761749, 0.2158037573099136],
            [1.0, -0.1055613458156586, -0.0638541728258133],
            [1.0, -0.0894841775298119, -1.2914855480194092],
        ],
        oklab,
    );
    mul_mat3(
        [
            [1.2268798758459243, -0.5578149944602171, 0.2813910456659647],
            [-0.0405757452148008, 1.1122868032803170, -0.0717110580655164],
            [-0.0763729366746601, -0.4214933324022432, 1.5869240198367816],
        ],
        [lms_nl[0].powi(3), lms_nl[1].powi(3), lms_nl[2].powi(3)],
    )
}

fn hsl_to_srgb(h_deg: f64, s_pct: f64, l_pct: f64) -> [f64; 3] {
    let h = h_deg.rem_euclid(360.0);
    let s = s_pct / 100.0;
    let l = l_pct / 100.0;
    let f = |n: f64| {
        let k = (n + h / 30.0) % 12.0;
        let a = s * l.min(1.0 - l);
        l - a * (-1.0_f64).max((k - 3.0).min(9.0 - k).min(1.0))
    };
    [f(0.0), f(8.0), f(4.0)]
}

fn srgb_to_hsl(rgb: [f64; 3]) -> [f64; 3] {
    let max = rgb[0].max(rgb[1]).max(rgb[2]);
    let min = rgb[0].min(rgb[1]).min(rgb[2]);
    let d = max - min;
    let l = (min + max) / 2.0;
    let s = if d == 0.0 || l == 0.0 || l == 1.0 {
        0.0
    } else {
        (max - l) / l.min(1.0 - l)
    };
    let mut h = 0.0;
    if d != 0.0 {
        if max == rgb[0] {
            h = (rgb[1] - rgb[2]) / d + if rgb[1] < rgb[2] { 6.0 } else { 0.0 };
        } else if max == rgb[1] {
            h = (rgb[2] - rgb[0]) / d + 2.0;
        } else {
            h = (rgb[0] - rgb[1]) / d + 4.0;
        }
        h *= 60.0;
    }
    [h.rem_euclid(360.0), s * 100.0, l * 100.0]
}

fn hwb_to_srgb(h_deg: f64, w_pct: f64, b_pct: f64) -> [f64; 3] {
    let w = w_pct / 100.0;
    let b = b_pct / 100.0;
    if w + b >= 1.0 {
        let gray = w / (w + b);
        return [gray, gray, gray];
    }
    let rgb = hsl_to_srgb(h_deg, 100.0, 50.0);
    let factor = 1.0 - w - b;
    [
        rgb[0] * factor + w,
        rgb[1] * factor + w,
        rgb[2] * factor + w,
    ]
}

fn srgb_to_hwb(rgb: [f64; 3]) -> [f64; 3] {
    let hsl = srgb_to_hsl(rgb);
    let white = rgb[0].min(rgb[1]).min(rgb[2]);
    let black = 1.0 - rgb[0].max(rgb[1]).max(rgb[2]);
    [hsl[0], white * 100.0, black * 100.0]
}

fn to_xyz_d65(space: ColorSpace, c: [f64; 3]) -> [f64; 3] {
    match space {
        ColorSpace::Srgb => lin_srgb_to_xyz_d65([
            lin_srgb_component(c[0]),
            lin_srgb_component(c[1]),
            lin_srgb_component(c[2]),
        ]),
        ColorSpace::SrgbLinear => lin_srgb_to_xyz_d65(c),
        ColorSpace::DisplayP3 => lin_p3_to_xyz_d65([
            lin_srgb_component(c[0]),
            lin_srgb_component(c[1]),
            lin_srgb_component(c[2]),
        ]),
        ColorSpace::A98Rgb => {
            let lin = |v: f64| v.signum() * v.abs().powf(563.0 / 256.0);
            lin_a98_to_xyz_d65([lin(c[0]), lin(c[1]), lin(c[2])])
        }
        ColorSpace::ProphotoRgb => {
            let lin = |v: f64| {
                if v.abs() <= 16.0 / 512.0 {
                    v / 16.0
                } else {
                    v.signum() * v.abs().powf(1.8)
                }
            };
            d50_to_d65(lin_prophoto_to_xyz_d50([lin(c[0]), lin(c[1]), lin(c[2])]))
        }
        ColorSpace::Rec2020 => {
            let lin = |v: f64| v.signum() * v.abs().powf(2.4);
            lin_rec2020_to_xyz_d65([lin(c[0]), lin(c[1]), lin(c[2])])
        }
        ColorSpace::XyzD65 => c,
        ColorSpace::XyzD50 => d50_to_d65(c),
        ColorSpace::Lab => d50_to_d65(lab_to_xyz_d50(c)),
        ColorSpace::Lch => {
            let rad = c[2].to_radians();
            d50_to_d65(lab_to_xyz_d50([c[0], c[1] * rad.cos(), c[1] * rad.sin()]))
        }
        ColorSpace::Oklab => oklab_to_xyz_d65(c),
        ColorSpace::Oklch => {
            let rad = c[2].to_radians();
            oklab_to_xyz_d65([c[0], c[1] * rad.cos(), c[1] * rad.sin()])
        }
        ColorSpace::Hsl => {
            let rgb = hsl_to_srgb(c[0], c[1], c[2]);
            to_xyz_d65(ColorSpace::Srgb, rgb)
        }
        ColorSpace::Hwb => {
            let rgb = hwb_to_srgb(c[0], c[1], c[2]);
            to_xyz_d65(ColorSpace::Srgb, rgb)
        }
    }
}

fn from_xyz_d65(xyz: [f64; 3], target: ColorSpace) -> [f64; 3] {
    match target {
        ColorSpace::Srgb => {
            let lin = xyz_d65_to_lin_srgb(xyz);
            [
                gam_srgb_component(lin[0]),
                gam_srgb_component(lin[1]),
                gam_srgb_component(lin[2]),
            ]
        }
        ColorSpace::SrgbLinear => xyz_d65_to_lin_srgb(xyz),
        ColorSpace::DisplayP3 => {
            let lin = xyz_d65_to_lin_p3(xyz);
            [
                gam_srgb_component(lin[0]),
                gam_srgb_component(lin[1]),
                gam_srgb_component(lin[2]),
            ]
        }
        ColorSpace::A98Rgb => {
            let lin = xyz_d65_to_lin_a98(xyz);
            let gam = |v: f64| v.signum() * v.abs().powf(256.0 / 563.0);
            [gam(lin[0]), gam(lin[1]), gam(lin[2])]
        }
        ColorSpace::ProphotoRgb => {
            let lin = xyz_d50_to_lin_prophoto(d65_to_d50(xyz));
            let gam = |v: f64| {
                if v.abs() >= 1.0 / 512.0 {
                    v.signum() * v.abs().powf(1.0 / 1.8)
                } else {
                    16.0 * v
                }
            };
            [gam(lin[0]), gam(lin[1]), gam(lin[2])]
        }
        ColorSpace::Rec2020 => {
            let lin = xyz_d65_to_lin_rec2020(xyz);
            let gam = |v: f64| v.signum() * v.abs().powf(1.0 / 2.4);
            [gam(lin[0]), gam(lin[1]), gam(lin[2])]
        }
        ColorSpace::XyzD65 => xyz,
        ColorSpace::XyzD50 => d65_to_d50(xyz),
        ColorSpace::Lab => xyz_d50_to_lab(d65_to_d50(xyz)),
        ColorSpace::Lch => {
            let lab = xyz_d50_to_lab(d65_to_d50(xyz));
            let c = lab[1].hypot(lab[2]);
            let h = lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0);
            [lab[0], c, h]
        }
        ColorSpace::Oklab => xyz_d65_to_oklab(xyz),
        ColorSpace::Oklch => {
            let ok = xyz_d65_to_oklab(xyz);
            let c = ok[1].hypot(ok[2]);
            let h = ok[2].atan2(ok[1]).to_degrees().rem_euclid(360.0);
            [ok[0], c, h]
        }
        ColorSpace::Hsl => {
            let srgb = from_xyz_d65(xyz, ColorSpace::Srgb);
            srgb_to_hsl(srgb)
        }
        ColorSpace::Hwb => {
            let srgb = from_xyz_d65(xyz, ColorSpace::Srgb);
            srgb_to_hwb(srgb)
        }
    }
}

fn convert_space(from: ColorSpace, c: [Option<f32>; 3], to: ColorSpace) -> [Option<f32>; 3] {
    if from == to {
        return c;
    }
    let vals = [
        f64::from(c[0].unwrap_or(0.0)),
        f64::from(c[1].unwrap_or(0.0)),
        f64::from(c[2].unwrap_or(0.0)),
    ];
    let xyz = to_xyz_d65(from, vals);
    let out = from_xyz_d65(xyz, to);
    [
        Some(out[0] as f32),
        Some(out[1] as f32),
        Some(out[2] as f32),
    ]
}

/// CSS Color 4 Binary Search Gamut Mapping with Local MINDE in OKLCH to sRGB.
fn space_to_srgb_gamut_mapped(space: ColorSpace, c: [f32; 3]) -> [f32; 3] {
    let raw = [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])];
    let srgb = match space {
        ColorSpace::Srgb => raw,
        ColorSpace::Hsl => hsl_to_srgb(raw[0], raw[1], raw[2]),
        ColorSpace::Hwb => hwb_to_srgb(raw[0], raw[1], raw[2]),
        _ => from_xyz_d65(to_xyz_d65(space, raw), ColorSpace::Srgb),
    };
    let in_gamut = |rgb: [f64; 3]| rgb.iter().all(|&v| (-1e-5..=1.0 + 1e-5).contains(&v));
    if in_gamut(srgb) {
        return [
            srgb[0].clamp(0.0, 1.0) as f32,
            srgb[1].clamp(0.0, 1.0) as f32,
            srgb[2].clamp(0.0, 1.0) as f32,
        ];
    }

    let xyz = to_xyz_d65(space, raw);
    let oklch = from_xyz_d65(xyz, ColorSpace::Oklch);
    let l = oklch[0];
    if l >= 1.0 {
        return [1.0, 1.0, 1.0];
    }
    if l <= 0.0 {
        return [0.0, 0.0, 0.0];
    }

    let mut min_c = 0.0;
    let mut max_c = oklch[1];
    let h = oklch[2];
    let jnd = 0.02;
    let mut best = [
        srgb[0].clamp(0.0, 1.0),
        srgb[1].clamp(0.0, 1.0),
        srgb[2].clamp(0.0, 1.0),
    ];

    for _ in 0..20 {
        let mid = 0.5 * (min_c + max_c);
        let cand_srgb = from_xyz_d65(to_xyz_d65(ColorSpace::Oklch, [l, mid, h]), ColorSpace::Srgb);
        if in_gamut(cand_srgb) {
            best = [
                cand_srgb[0].clamp(0.0, 1.0),
                cand_srgb[1].clamp(0.0, 1.0),
                cand_srgb[2].clamp(0.0, 1.0),
            ];
            min_c = mid;
        } else {
            let clipped = [
                cand_srgb[0].clamp(0.0, 1.0),
                cand_srgb[1].clamp(0.0, 1.0),
                cand_srgb[2].clamp(0.0, 1.0),
            ];
            let ok_cand = xyz_d65_to_oklab(to_xyz_d65(ColorSpace::Oklch, [l, mid, h]));
            let ok_clip = xyz_d65_to_oklab(to_xyz_d65(ColorSpace::Srgb, clipped));
            let de = ((ok_cand[0] - ok_clip[0]).powi(2)
                + (ok_cand[1] - ok_clip[1]).powi(2)
                + (ok_cand[2] - ok_clip[2]).powi(2))
            .sqrt();
            if de < jnd {
                best = clipped;
                break;
            }
            max_c = mid;
        }
    }
    [best[0] as f32, best[1] as f32, best[2] as f32]
}

/// Returns the `RgbaColor` for all 148 W3C CSS Color 4 named colors plus `transparent`.
pub fn named_color_rgba(ident: &str) -> Option<RgbaColor> {
    let lower = ident.to_ascii_lowercase();
    let (r, g, b, a) = match lower.as_str() {
        "transparent" => (0, 0, 0, 0),
        "aliceblue" => (240, 248, 255, 255),
        "antiquewhite" => (250, 235, 215, 255),
        "aqua" => (0, 255, 255, 255),
        "aquamarine" => (127, 255, 212, 255),
        "azure" => (240, 255, 255, 255),
        "beige" => (245, 245, 220, 255),
        "bisque" => (255, 228, 196, 255),
        "black" => (0, 0, 0, 255),
        "blanchedalmond" => (255, 235, 205, 255),
        "blue" => (0, 0, 255, 255),
        "blueviolet" => (138, 43, 226, 255),
        "brown" => (165, 42, 42, 255),
        "burlywood" => (222, 184, 135, 255),
        "cadetblue" => (95, 158, 160, 255),
        "chartreuse" => (127, 255, 0, 255),
        "chocolate" => (210, 105, 30, 255),
        "coral" => (255, 127, 80, 255),
        "cornflowerblue" => (100, 149, 237, 255),
        "cornsilk" => (255, 248, 220, 255),
        "crimson" => (220, 20, 60, 255),
        "cyan" => (0, 255, 255, 255),
        "darkblue" => (0, 0, 139, 255),
        "darkcyan" => (0, 139, 139, 255),
        "darkgoldenrod" => (184, 134, 11, 255),
        "darkgray" | "darkgrey" => (169, 169, 169, 255),
        "darkgreen" => (0, 100, 0, 255),
        "darkkhaki" => (189, 183, 107, 255),
        "darkmagenta" => (139, 0, 139, 255),
        "darkolivegreen" => (85, 107, 47, 255),
        "darkorange" => (255, 140, 0, 255),
        "darkorchid" => (153, 50, 204, 255),
        "darkred" => (139, 0, 0, 255),
        "darksalmon" => (233, 150, 122, 255),
        "darkseagreen" => (143, 188, 143, 255),
        "darkslateblue" => (72, 61, 139, 255),
        "darkslategray" | "darkslategrey" => (47, 79, 79, 255),
        "darkturquoise" => (0, 206, 209, 255),
        "darkviolet" => (148, 0, 211, 255),
        "deeppink" => (255, 20, 147, 255),
        "deepskyblue" => (0, 191, 255, 255),
        "dimgray" | "dimgrey" => (105, 105, 105, 255),
        "dodgerblue" => (30, 144, 255, 255),
        "firebrick" => (178, 34, 34, 255),
        "floralwhite" => (255, 250, 240, 255),
        "forestgreen" => (34, 139, 34, 255),
        "fuchsia" => (255, 0, 255, 255),
        "gainsboro" => (220, 220, 220, 255),
        "ghostwhite" => (248, 248, 255, 255),
        "gold" => (255, 215, 0, 255),
        "goldenrod" => (218, 165, 32, 255),
        "gray" | "grey" => (128, 128, 128, 255),
        "green" => (0, 128, 0, 255),
        "greenyellow" => (173, 255, 47, 255),
        "honeydew" => (240, 255, 240, 255),
        "hotpink" => (255, 105, 180, 255),
        "indianred" => (205, 92, 92, 255),
        "indigo" => (75, 0, 130, 255),
        "ivory" => (255, 255, 240, 255),
        "khaki" => (240, 230, 140, 255),
        "lavender" => (230, 230, 250, 255),
        "lavenderblush" => (255, 240, 245, 255),
        "lawngreen" => (124, 252, 0, 255),
        "lemonchiffon" => (255, 250, 205, 255),
        "lightblue" => (173, 216, 230, 255),
        "lightcoral" => (240, 128, 128, 255),
        "lightcyan" => (224, 255, 255, 255),
        "lightgoldenrodyellow" => (250, 250, 210, 255),
        "lightgray" | "lightgrey" => (211, 211, 211, 255),
        "lightgreen" => (144, 238, 144, 255),
        "lightpink" => (255, 182, 193, 255),
        "lightsalmon" => (255, 160, 122, 255),
        "lightseagreen" => (32, 178, 170, 255),
        "lightskyblue" => (135, 206, 250, 255),
        "lightslategray" | "lightslategrey" => (119, 136, 153, 255),
        "lightsteelblue" => (176, 196, 222, 255),
        "lightyellow" => (255, 255, 224, 255),
        "lime" => (0, 255, 0, 255),
        "limegreen" => (50, 205, 50, 255),
        "linen" => (250, 240, 230, 255),
        "magenta" => (255, 0, 255, 255),
        "maroon" => (128, 0, 0, 255),
        "mediumaquamarine" => (102, 205, 170, 255),
        "mediumblue" => (0, 0, 205, 255),
        "mediumorchid" => (186, 85, 211, 255),
        "mediumpurple" => (147, 112, 219, 255),
        "mediumseagreen" => (60, 179, 113, 255),
        "mediumslateblue" => (123, 104, 238, 255),
        "mediumspringgreen" => (0, 250, 154, 255),
        "mediumturquoise" => (72, 209, 204, 255),
        "mediumvioletred" => (199, 21, 133, 255),
        "midnightblue" => (25, 25, 112, 255),
        "mintcream" => (245, 255, 250, 255),
        "mistyrose" => (255, 228, 225, 255),
        "moccasin" => (255, 228, 181, 255),
        "navajowhite" => (255, 222, 173, 255),
        "navy" => (0, 0, 128, 255),
        "oldlace" => (253, 245, 230, 255),
        "olive" => (128, 128, 0, 255),
        "olivedrab" => (107, 142, 35, 255),
        "orange" => (255, 165, 0, 255),
        "orangered" => (255, 69, 0, 255),
        "orchid" => (218, 112, 214, 255),
        "palegoldenrod" => (238, 232, 170, 255),
        "palegreen" => (152, 251, 152, 255),
        "paleturquoise" => (175, 238, 238, 255),
        "palevioletred" => (219, 112, 147, 255),
        "papayawhip" => (255, 239, 213, 255),
        "peachpuff" => (255, 218, 185, 255),
        "peru" => (205, 133, 63, 255),
        "pink" => (255, 192, 203, 255),
        "plum" => (221, 160, 221, 255),
        "powderblue" => (176, 224, 230, 255),
        "purple" => (128, 0, 128, 255),
        "rebeccapurple" => (102, 51, 153, 255),
        "red" => (255, 0, 0, 255),
        "rosybrown" => (188, 143, 143, 255),
        "royalblue" => (65, 105, 225, 255),
        "saddlebrown" => (139, 69, 19, 255),
        "salmon" => (250, 128, 114, 255),
        "sandybrown" => (244, 164, 96, 255),
        "seagreen" => (46, 139, 87, 255),
        "seashell" => (255, 245, 238, 255),
        "sienna" => (160, 82, 45, 255),
        "silver" => (192, 192, 192, 255),
        "skyblue" => (135, 206, 235, 255),
        "slateblue" => (106, 90, 205, 255),
        "slategray" | "slategrey" => (112, 128, 144, 255),
        "snow" => (255, 250, 250, 255),
        "springgreen" => (0, 255, 127, 255),
        "steelblue" => (70, 130, 180, 255),
        "tan" => (210, 180, 140, 255),
        "teal" => (0, 128, 128, 255),
        "thistle" => (216, 191, 216, 255),
        "tomato" => (255, 99, 71, 255),
        "turquoise" => (64, 224, 208, 255),
        "violet" => (238, 130, 238, 255),
        "wheat" => (245, 222, 179, 255),
        "white" => (255, 255, 255, 255),
        "whitesmoke" => (245, 245, 245, 255),
        "yellow" => (255, 255, 0, 255),
        "yellowgreen" => (154, 205, 50, 255),
        _ => return None,
    };
    Some(RgbaColor::new(r, g, b, a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_syntax::parser::parse_list_of_component_values;

    fn parse_and_resolve(input: &str, ctx: &ValueEvalContext) -> RgbaColor {
        let cvs = parse_list_of_component_values(input);
        let c = parse_color(&cvs).unwrap_or_else(|_| panic!("failed to parse color {input:?}"));
        resolve_color(&c, ctx)
    }

    #[test]
    fn named_hex_rgb_hsl_hwb_and_light_dark() {
        let mut ctx = ValueEvalContext {
            current_color: RgbaColor::new(10, 20, 30, 255),
            ..ValueEvalContext::default()
        };

        assert_eq!(
            parse_and_resolve("rebeccapurple", &ctx),
            RgbaColor::new(102, 51, 153, 255)
        );
        assert_eq!(
            parse_and_resolve("transparent", &ctx),
            RgbaColor::TRANSPARENT
        );
        assert_eq!(
            parse_and_resolve("currentColor", &ctx),
            RgbaColor::new(10, 20, 30, 255)
        );

        assert_eq!(
            parse_and_resolve("#0f8", &ctx),
            RgbaColor::new(0, 255, 136, 255)
        );
        assert_eq!(
            parse_and_resolve("#0f8c", &ctx),
            RgbaColor::new(0, 255, 136, 204)
        );
        assert_eq!(
            parse_and_resolve("#008000", &ctx),
            RgbaColor::new(0, 128, 0, 255)
        );
        assert_eq!(
            parse_and_resolve("#11223380", &ctx),
            RgbaColor::new(17, 34, 51, 128)
        );

        assert_eq!(
            parse_and_resolve("rgb(10, 20, 30)", &ctx),
            RgbaColor::new(10, 20, 30, 255)
        );
        assert_eq!(
            parse_and_resolve("rgba(100%, 0%, 50%, 0.5)", &ctx),
            RgbaColor::new(255, 0, 128, 128)
        );
        assert_eq!(
            parse_and_resolve("rgb(255 128 0 / 50%)", &ctx),
            RgbaColor::new(255, 128, 0, 128)
        );
        assert!(parse_color(&parse_list_of_component_values("rgb(10, 50%, 0)")).is_err());

        assert_eq!(
            parse_and_resolve("hsl(120, 100%, 50%)", &ctx),
            RgbaColor::new(0, 255, 0, 255)
        );
        assert_eq!(
            parse_and_resolve("hsl(0.5turn 100% 50%)", &ctx),
            RgbaColor::new(0, 255, 255, 255)
        );
        assert_eq!(
            parse_and_resolve("hwb(0 0% 0%)", &ctx),
            RgbaColor::new(255, 0, 0, 255)
        );
        assert_eq!(
            parse_and_resolve("hwb(0 60% 60%)", &ctx),
            RgbaColor::new(128, 128, 128, 255)
        );

        assert_eq!(
            parse_and_resolve("light-dark(white, black)", &ctx),
            RgbaColor::WHITE
        );
        ctx.is_dark_color_scheme = true;
        assert_eq!(
            parse_and_resolve("light-dark(white, black)", &ctx),
            RgbaColor::BLACK
        );
    }

    #[test]
    fn perceptual_spaces_gamut_map_and_color_mix() {
        let ctx = ValueEvalContext::default();

        // sRGB #008000 in a98-rgb per WPT a98rgb-001.html
        let a98 = parse_and_resolve("color(a98-rgb 0.281363 0.498012 0.116746)", &ctx);
        assert!(i32::from(a98.r) <= 1);
        assert!((i32::from(a98.g) - 128).abs() <= 1);
        assert!(i32::from(a98.b) <= 1);

        // Display P3 pure green maps back into sRGB cleanly without overflowing u8
        let p3_green = parse_and_resolve("color(display-p3 0 1 0)", &ctx);
        assert!(p3_green.g >= 245 && p3_green.a == 255);

        // Lab white and Oklab black/white
        assert_eq!(parse_and_resolve("lab(100% 0 0)", &ctx), RgbaColor::WHITE);
        assert_eq!(parse_and_resolve("oklab(0 0 0)", &ctx), RgbaColor::BLACK);
        assert_eq!(parse_and_resolve("oklab(100% 0 0)", &ctx), RgbaColor::WHITE);
        assert_eq!(parse_and_resolve("oklch(1 0 0)", &ctx), RgbaColor::WHITE);

        // color-mix
        let mix_srgb = parse_and_resolve("color-mix(in srgb, red, blue)", &ctx);
        assert_eq!(mix_srgb, RgbaColor::new(128, 0, 128, 255));

        // alpha multiplier when percentages sum < 100%
        let mix_alpha = parse_and_resolve("color-mix(in srgb, red 20%, blue 20%)", &ctx);
        assert_eq!(mix_alpha.a, 102); // 0.4 * 255 = 102

        // hue interpolation longer vs shorter
        let mix_shorter = parse_and_resolve("color-mix(in hsl shorter hue, red, blue)", &ctx);
        let mix_longer = parse_and_resolve("color-mix(in hsl longer hue, red, blue)", &ctx);
        assert_ne!(mix_shorter, mix_longer);
    }
}
