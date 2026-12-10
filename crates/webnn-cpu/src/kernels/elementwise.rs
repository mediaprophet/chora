//! Elementwise unary, binary, comparison, logical, activation, cast, and QDQ kernels.

use crate::tensor_data::{
    CpuNumeric, broadcast_strides, compute_strides, flat_to_src_index, quantize_float_for_dtype,
    shape_elems,
};
use webnn_core::backend::BackendError;
use webnn_core::types::{
    ClampOptions, EluOptions, FusedActivation, HardSigmoidOptions, LeakyReluOptions, LinearOptions,
    MlOp, MlOperandDataType,
};

/// `erf(x)` using Abramowitz & Stegun 7.1.26 matching WPT / WebNN GPU reference polynomials.
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x; // preserves -0.0
    }
    if x.is_infinite() {
        return x.signum();
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.0 {
        return sign;
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
pub fn apply_fused_activation_f32(x: f32, act: FusedActivation) -> f32 {
    match act {
        FusedActivation::Relu => {
            if x.is_nan() {
                x
            } else {
                x.max(0.0)
            }
        }
        FusedActivation::Clamp(c) => {
            if x.is_nan() {
                x
            } else {
                x.clamp(c.min_value, c.max_value)
            }
        }
        FusedActivation::Sigmoid => (1.0f64 / (1.0f64 + (-(x as f64)).exp())) as f32,
        FusedActivation::LeakyRelu(l) => {
            if x < 0.0 {
                x * l.alpha
            } else {
                x
            }
        }
        FusedActivation::HardSwish => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
        FusedActivation::Tanh => (x as f64).tanh() as f32,
        FusedActivation::Gelu => {
            let xd = x as f64;
            (0.5 * xd * (1.0 + erf_f64(xd * core::f64::consts::FRAC_1_SQRT_2))) as f32
        }
        FusedActivation::Elu(e) => {
            if x < 0.0 {
                e.alpha * (x.exp() - 1.0)
            } else {
                x
            }
        }
        FusedActivation::Linear(l) => l.alpha * x + l.beta,
    }
}

#[inline]
fn webnn_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn webnn_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a <= b {
        a
    } else {
        b
    }
}

pub fn eval_unary(
    op: &MlOp,
    input: &CpuNumeric,
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    if matches!(op, MlOp::Identity) {
        return Ok(input.clone());
    }
    if matches!(op, MlOp::IsNaN | MlOp::IsInfinite) {
        let f = input.as_f32_vec();
        let bits: Vec<u8> = f
            .into_iter()
            .map(|x| {
                let flag = match op {
                    MlOp::IsNaN => x.is_nan(),
                    MlOp::IsInfinite => x.is_infinite(),
                    _ => false,
                };
                u8::from(flag)
            })
            .collect();
        return Ok(CpuNumeric::U8(bits));
    }
    if matches!(op, MlOp::LogicalNot) {
        let out = match input {
            CpuNumeric::U8(v) => v.iter().map(|&x| u8::from(x == 0)).collect(),
            _ => input
                .as_i64_vec()
                .into_iter()
                .map(|x| u8::from(x == 0))
                .collect(),
        };
        return Ok(CpuNumeric::U8(out));
    }

    // Exact integer paths for Abs, Neg, Sign, Clamp
    match (op, input) {
        (MlOp::Abs, CpuNumeric::I32(v)) => {
            return Ok(CpuNumeric::I32(
                v.iter().map(|x| x.wrapping_abs()).collect(),
            ));
        }
        (MlOp::Abs, CpuNumeric::I64(v)) => {
            return Ok(CpuNumeric::I64(
                v.iter().map(|x| x.wrapping_abs()).collect(),
            ));
        }
        (MlOp::Abs, CpuNumeric::I8(v)) => {
            return Ok(CpuNumeric::I8(v.iter().map(|x| x.wrapping_abs()).collect()));
        }
        (MlOp::Neg, CpuNumeric::I32(v)) => {
            return Ok(CpuNumeric::I32(
                v.iter().map(|x| x.wrapping_neg()).collect(),
            ));
        }
        (MlOp::Neg, CpuNumeric::I64(v)) => {
            return Ok(CpuNumeric::I64(
                v.iter().map(|x| x.wrapping_neg()).collect(),
            ));
        }
        (MlOp::Neg, CpuNumeric::I8(v)) => {
            return Ok(CpuNumeric::I8(v.iter().map(|x| x.wrapping_neg()).collect()));
        }
        (MlOp::Sign, CpuNumeric::I32(v)) => {
            return Ok(CpuNumeric::I32(v.iter().map(|x| x.signum()).collect()));
        }
        (MlOp::Sign, CpuNumeric::I64(v)) => {
            return Ok(CpuNumeric::I64(v.iter().map(|x| x.signum()).collect()));
        }
        (MlOp::Sign, CpuNumeric::I8(v)) => {
            return Ok(CpuNumeric::I8(v.iter().map(|x| x.signum()).collect()));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::I32(v),
        ) => {
            let lo = if min_value.is_nan() || *min_value <= i32::MIN as f32 {
                i32::MIN
            } else if *min_value >= i32::MAX as f32 {
                i32::MAX
            } else {
                min_value.trunc() as i32
            };
            let hi = if max_value.is_nan() || *max_value >= i32::MAX as f32 {
                i32::MAX
            } else if *max_value <= i32::MIN as f32 {
                i32::MIN
            } else {
                max_value.trunc() as i32
            };
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::I32(
                v.iter().map(|&x| x.clamp(lo, hi)).collect(),
            ));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::U32(v),
        ) => {
            let lo = if min_value.is_nan() || *min_value <= 0.0 {
                0
            } else if *min_value >= u32::MAX as f32 {
                u32::MAX
            } else {
                min_value.trunc() as u32
            };
            let hi = if max_value.is_nan() || *max_value >= u32::MAX as f32 {
                u32::MAX
            } else if *max_value <= 0.0 {
                0
            } else {
                max_value.trunc() as u32
            };
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::U32(
                v.iter().map(|&x| x.clamp(lo, hi)).collect(),
            ));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::I64(v),
        ) => {
            let lo = if min_value.is_nan() || *min_value <= i64::MIN as f32 {
                i64::MIN
            } else if *min_value >= i64::MAX as f32 {
                i64::MAX
            } else {
                min_value.trunc() as i64
            };
            let hi = if max_value.is_nan() || *max_value >= i64::MAX as f32 {
                i64::MAX
            } else if *max_value <= i64::MIN as f32 {
                i64::MIN
            } else {
                max_value.trunc() as i64
            };
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::I64(
                v.iter().map(|&x| x.clamp(lo, hi)).collect(),
            ));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::U64(v),
        ) => {
            let lo = if min_value.is_nan() || *min_value <= 0.0 {
                0
            } else if *min_value >= u64::MAX as f32 {
                u64::MAX
            } else {
                min_value.trunc() as u64
            };
            let hi = if max_value.is_nan() || *max_value >= u64::MAX as f32 {
                u64::MAX
            } else if *max_value <= 0.0 {
                0
            } else {
                max_value.trunc() as u64
            };
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::U64(
                v.iter().map(|&x| x.clamp(lo, hi)).collect(),
            ));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::I8(v),
        ) => {
            let lo = (*min_value).clamp(i8::MIN as f32, i8::MAX as f32).trunc() as i8;
            let hi = (*max_value).clamp(i8::MIN as f32, i8::MAX as f32).trunc() as i8;
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::I8(v.iter().map(|&x| x.clamp(lo, hi)).collect()));
        }
        (
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }),
            CpuNumeric::U8(v),
        ) => {
            let lo = (*min_value).clamp(0.0, u8::MAX as f32).trunc() as u8;
            let hi = (*max_value).clamp(0.0, u8::MAX as f32).trunc() as u8;
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (lo, lo) };
            return Ok(CpuNumeric::U8(v.iter().map(|&x| x.clamp(lo, hi)).collect()));
        }
        (MlOp::Relu, CpuNumeric::I32(v)) => {
            return Ok(CpuNumeric::I32(v.iter().map(|&x| x.max(0)).collect()));
        }
        (MlOp::Relu, CpuNumeric::I8(v)) => {
            return Ok(CpuNumeric::I8(v.iter().map(|&x| x.max(0)).collect()));
        }
        (MlOp::Relu, CpuNumeric::I64(v)) => {
            return Ok(CpuNumeric::I64(v.iter().map(|&x| x.max(0)).collect()));
        }
        _ => {}
    }

    let inp = input.as_f32_vec();
    let mut out = Vec::with_capacity(inp.len());
    for x in inp {
        let xd = x as f64;
        let y: f32 = match op {
            MlOp::Abs => x.abs(),
            MlOp::Ceil => x.ceil(),
            MlOp::Cos => xd.cos() as f32,
            MlOp::Erf => erf_f64(xd) as f32,
            MlOp::Exp => xd.exp() as f32,
            MlOp::Floor => x.floor(),
            MlOp::Log => xd.ln() as f32,
            MlOp::Neg => -x,
            MlOp::Reciprocal => 1.0 / x,
            MlOp::RoundEven => x.round_ties_even(),
            MlOp::Sign => {
                if x.is_nan() {
                    f32::NAN
                } else if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    x // preserves +0.0 / -0.0
                }
            }
            MlOp::Sin => xd.sin() as f32,
            MlOp::Sqrt => x.sqrt(),
            MlOp::Tan => xd.tan() as f32,
            MlOp::Clamp(ClampOptions {
                min_value,
                max_value,
            }) => {
                if x.is_nan() {
                    f32::NAN
                } else {
                    webnn_min_f32(webnn_max_f32(x, *min_value), *max_value)
                }
            }
            MlOp::Elu(EluOptions { alpha }) => {
                if x < 0.0 {
                    ((*alpha as f64) * (xd.exp() - 1.0)) as f32
                } else {
                    x
                }
            }
            MlOp::Gelu => {
                (0.5 * xd * (1.0 + erf_f64(xd * core::f64::consts::FRAC_1_SQRT_2))) as f32
            }
            MlOp::HardSigmoid(HardSigmoidOptions { alpha, beta }) => {
                ((*alpha as f64) * xd + (*beta as f64)).clamp(0.0, 1.0) as f32
            }
            MlOp::HardSwish => (xd * (xd / 6.0 + 0.5).clamp(0.0, 1.0)) as f32,
            MlOp::LeakyRelu(LeakyReluOptions { alpha }) => {
                if x < 0.0 {
                    x * *alpha
                } else {
                    x
                }
            }
            MlOp::Linear(LinearOptions { alpha, beta }) => {
                ((*alpha as f64) * xd + (*beta as f64)) as f32
            }
            MlOp::Relu => {
                if x.is_nan() {
                    f32::NAN
                } else {
                    x.max(0.0)
                }
            }
            MlOp::Sigmoid => (1.0 / (1.0 + (-xd).exp())) as f32,
            MlOp::Softplus => {
                if xd > 20.0 {
                    x
                } else if xd < -20.0 {
                    xd.exp() as f32
                } else {
                    (1.0 + xd.exp()).ln() as f32
                }
            }
            MlOp::Softsign => (xd / (1.0 + xd.abs())) as f32,
            MlOp::Tanh => xd.tanh() as f32,
            _ => {
                return Err(BackendError::Execution(format!(
                    "unsupported unary op: {op:?}"
                )));
            }
        };
        out.push(quantize_float_for_dtype(y, out_dt));
    }
    Ok(CpuNumeric::F32(out))
}

pub fn eval_binary(
    op: &MlOp,
    a: &CpuNumeric,
    a_shape: &[u32],
    b: &CpuNumeric,
    b_shape: &[u32],
    out_shape: &[u32],
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    let n = shape_elems(out_shape);
    let out_strides = compute_strides(out_shape);
    let a_bstrides = broadcast_strides(a_shape, out_shape);
    let b_bstrides = broadcast_strides(b_shape, out_shape);

    // Exact integer arithmetic & comparisons
    if matches!(
        op,
        MlOp::Equal
            | MlOp::NotEqual
            | MlOp::Greater
            | MlOp::GreaterOrEqual
            | MlOp::Lesser
            | MlOp::LesserOrEqual
            | MlOp::LogicalAnd
            | MlOp::LogicalOr
            | MlOp::LogicalXor
    ) {
        let mut out = Vec::with_capacity(n);
        match (a, b) {
            (CpuNumeric::I32(va), CpuNumeric::I32(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            (CpuNumeric::U32(va), CpuNumeric::U32(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            (CpuNumeric::I64(va), CpuNumeric::I64(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            (CpuNumeric::U64(va), CpuNumeric::U64(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            (CpuNumeric::I8(va), CpuNumeric::I8(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            (CpuNumeric::U8(va), CpuNumeric::U8(vb)) => {
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(cmp_int(op, xa as i128, xb as i128));
                }
            }
            _ => {
                let fa = a.as_f32_vec();
                let fb = b.as_f32_vec();
                for i in 0..n {
                    let xa = fa[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = fb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    let flag = match op {
                        MlOp::Equal => xa == xb,
                        MlOp::NotEqual => xa != xb,
                        MlOp::Greater => xa > xb,
                        MlOp::GreaterOrEqual => xa >= xb,
                        MlOp::Lesser => xa < xb,
                        MlOp::LesserOrEqual => xa <= xb,
                        MlOp::LogicalAnd => (xa != 0.0) && (xb != 0.0),
                        MlOp::LogicalOr => (xa != 0.0) || (xb != 0.0),
                        MlOp::LogicalXor => (xa != 0.0) ^ (xb != 0.0),
                        _ => false,
                    };
                    out.push(u8::from(flag));
                }
            }
        }
        return Ok(CpuNumeric::U8(out));
    }

    if matches!(op, MlOp::PRelu) {
        match (a, b) {
            (CpuNumeric::I32(va), CpuNumeric::I32(vb)) => {
                return Ok(CpuNumeric::I32(
                    (0..n)
                        .map(|i| {
                            let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                            let slope = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                            if xa < 0 { xa.wrapping_mul(slope) } else { xa }
                        })
                        .collect(),
                ));
            }
            (CpuNumeric::I64(va), CpuNumeric::I64(vb)) => {
                return Ok(CpuNumeric::I64(
                    (0..n)
                        .map(|i| {
                            let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                            let slope = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                            if xa < 0 { xa.wrapping_mul(slope) } else { xa }
                        })
                        .collect(),
                ));
            }
            (CpuNumeric::I8(va), CpuNumeric::I8(vb)) => {
                return Ok(CpuNumeric::I8(
                    (0..n)
                        .map(|i| {
                            let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                            let slope = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                            if xa < 0 { xa.wrapping_mul(slope) } else { xa }
                        })
                        .collect(),
                ));
            }
            _ => {
                let fa = a.as_f32_vec();
                let fb = b.as_f32_vec();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = fa[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let slope = fb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    let y = if xa < 0.0 { xa * slope } else { xa };
                    out.push(quantize_float_for_dtype(y, out_dt));
                }
                return Ok(CpuNumeric::F32(out));
            }
        }
    }

    // Integer exact arithmetic
    if out_dt.is_integer() {
        match (a, b) {
            (CpuNumeric::I32(va), CpuNumeric::I32(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => {
                            if xb == 0 {
                                0
                            } else {
                                xa.wrapping_div(xb)
                            }
                        }
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => {
                            if xb < 0 {
                                0
                            } else {
                                xa.wrapping_pow(xb as u32)
                            }
                        }
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::I32(out));
            }
            (CpuNumeric::U32(va), CpuNumeric::U32(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => xa.checked_div(xb).unwrap_or(0),
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => xa.wrapping_pow(xb),
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::U32(out));
            }
            (CpuNumeric::I64(va), CpuNumeric::I64(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => {
                            if xb == 0 {
                                0
                            } else {
                                xa.wrapping_div(xb)
                            }
                        }
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => {
                            if xb < 0 {
                                0
                            } else {
                                xa.wrapping_pow(xb as u32)
                            }
                        }
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::I64(out));
            }
            (CpuNumeric::U64(va), CpuNumeric::U64(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => xa.checked_div(xb).unwrap_or(0),
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => xa.wrapping_pow(xb as u32),
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::U64(out));
            }
            (CpuNumeric::I8(va), CpuNumeric::I8(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => {
                            if xb == 0 {
                                0
                            } else {
                                xa.wrapping_div(xb)
                            }
                        }
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => {
                            if xb < 0 {
                                0
                            } else {
                                xa.wrapping_pow(xb as u32)
                            }
                        }
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::I8(out));
            }
            (CpuNumeric::U8(va), CpuNumeric::U8(vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let xa = va[flat_to_src_index(i, &out_strides, &a_bstrides)];
                    let xb = vb[flat_to_src_index(i, &out_strides, &b_bstrides)];
                    out.push(match op {
                        MlOp::Add => xa.wrapping_add(xb),
                        MlOp::Sub => xa.wrapping_sub(xb),
                        MlOp::Mul => xa.wrapping_mul(xb),
                        MlOp::Div => xa.checked_div(xb).unwrap_or(0),
                        MlOp::Max => xa.max(xb),
                        MlOp::Min => xa.min(xb),
                        MlOp::Pow => xa.wrapping_pow(xb as u32),
                        _ => {
                            return Err(BackendError::Execution(format!(
                                "unsupported binary op: {op:?}"
                            )));
                        }
                    });
                }
                return Ok(CpuNumeric::U8(out));
            }
            _ => {}
        }
    }

    let fa = a.as_f32_vec();
    let fb = b.as_f32_vec();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let xa = fa[flat_to_src_index(i, &out_strides, &a_bstrides)];
        let xb = fb[flat_to_src_index(i, &out_strides, &b_bstrides)];
        let y = match op {
            MlOp::Add => xa + xb,
            MlOp::Sub => xa - xb,
            MlOp::Mul => xa * xb,
            MlOp::Div => xa / xb,
            MlOp::Max => webnn_max_f32(xa, xb),
            MlOp::Min => webnn_min_f32(xa, xb),
            MlOp::Pow => (xa as f64).powf(xb as f64) as f32,
            _ => {
                return Err(BackendError::Execution(format!(
                    "unsupported binary op: {op:?}"
                )));
            }
        };
        out.push(quantize_float_for_dtype(y, out_dt));
    }
    Ok(CpuNumeric::F32(out))
}

#[inline]
fn cmp_int(op: &MlOp, xa: i128, xb: i128) -> u8 {
    let b = match op {
        MlOp::Equal => xa == xb,
        MlOp::NotEqual => xa != xb,
        MlOp::Greater => xa > xb,
        MlOp::GreaterOrEqual => xa >= xb,
        MlOp::Lesser => xa < xb,
        MlOp::LesserOrEqual => xa <= xb,
        MlOp::LogicalAnd => (xa != 0) && (xb != 0),
        MlOp::LogicalOr => (xa != 0) || (xb != 0),
        MlOp::LogicalXor => (xa != 0) ^ (xb != 0),
        _ => false,
    };
    u8::from(b)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_where(
    cond: &CpuNumeric,
    cond_shape: &[u32],
    tv: &CpuNumeric,
    tv_shape: &[u32],
    fv: &CpuNumeric,
    fv_shape: &[u32],
    out_shape: &[u32],
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let n = shape_elems(out_shape);
    let out_strides = compute_strides(out_shape);
    let cs = broadcast_strides(cond_shape, out_shape);
    let ts = broadcast_strides(tv_shape, out_shape);
    let fs = broadcast_strides(fv_shape, out_shape);

    let cond_bools: Vec<bool> = match cond {
        CpuNumeric::U8(v) => v.iter().map(|&x| x != 0).collect(),
        _ => cond.as_i64_vec().into_iter().map(|x| x != 0).collect(),
    };

    match (tv, fv) {
        (CpuNumeric::I32(a), CpuNumeric::I32(b)) => CpuNumeric::I32(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        (CpuNumeric::U32(a), CpuNumeric::U32(b)) => CpuNumeric::U32(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        (CpuNumeric::I64(a), CpuNumeric::I64(b)) => CpuNumeric::I64(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        (CpuNumeric::U64(a), CpuNumeric::U64(b)) => CpuNumeric::U64(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        (CpuNumeric::I8(a), CpuNumeric::I8(b)) => CpuNumeric::I8(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        (CpuNumeric::U8(a), CpuNumeric::U8(b)) => CpuNumeric::U8(
            (0..n)
                .map(|i| {
                    if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                        a[flat_to_src_index(i, &out_strides, &ts)]
                    } else {
                        b[flat_to_src_index(i, &out_strides, &fs)]
                    }
                })
                .collect(),
        ),
        _ => {
            let a = tv.as_f32_vec();
            let b = fv.as_f32_vec();
            CpuNumeric::F32(
                (0..n)
                    .map(|i| {
                        let y = if cond_bools[flat_to_src_index(i, &out_strides, &cs)] {
                            a[flat_to_src_index(i, &out_strides, &ts)]
                        } else {
                            b[flat_to_src_index(i, &out_strides, &fs)]
                        };
                        quantize_float_for_dtype(y, out_dt)
                    })
                    .collect(),
            )
        }
    }
}

pub fn eval_cast(input: &CpuNumeric, to: MlOperandDataType) -> CpuNumeric {
    match to {
        MlOperandDataType::Float32 => match input {
            CpuNumeric::F32(v) => CpuNumeric::F32(v.clone()),
            CpuNumeric::I32(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
            CpuNumeric::U32(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
            CpuNumeric::I64(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
            CpuNumeric::U64(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
            CpuNumeric::I8(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
            CpuNumeric::U8(v) => CpuNumeric::F32(v.iter().map(|&x| x as f32).collect()),
        },
        MlOperandDataType::Float16
        | MlOperandDataType::BFloat16
        | MlOperandDataType::Float8E4M3 => {
            let vals = input.as_f32_vec();
            CpuNumeric::F32(
                vals.into_iter()
                    .map(|x| quantize_float_for_dtype(x, to))
                    .collect(),
            )
        }
        MlOperandDataType::Int32 => match input {
            CpuNumeric::F32(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
            CpuNumeric::I32(v) => CpuNumeric::I32(v.clone()),
            CpuNumeric::U32(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
            CpuNumeric::I64(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
            CpuNumeric::U64(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
            CpuNumeric::I8(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
            CpuNumeric::U8(v) => CpuNumeric::I32(v.iter().map(|&x| x as i32).collect()),
        },
        MlOperandDataType::Uint32 => match input {
            CpuNumeric::F32(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
            CpuNumeric::I32(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
            CpuNumeric::U32(v) => CpuNumeric::U32(v.clone()),
            CpuNumeric::I64(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
            CpuNumeric::U64(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
            CpuNumeric::I8(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
            CpuNumeric::U8(v) => CpuNumeric::U32(v.iter().map(|&x| x as u32).collect()),
        },
        MlOperandDataType::Int64 => match input {
            CpuNumeric::F32(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
            CpuNumeric::I32(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
            CpuNumeric::U32(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
            CpuNumeric::I64(v) => CpuNumeric::I64(v.clone()),
            CpuNumeric::U64(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
            CpuNumeric::I8(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
            CpuNumeric::U8(v) => CpuNumeric::I64(v.iter().map(|&x| x as i64).collect()),
        },
        MlOperandDataType::Uint64 => match input {
            CpuNumeric::F32(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
            CpuNumeric::I32(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
            CpuNumeric::U32(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
            CpuNumeric::I64(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
            CpuNumeric::U64(v) => CpuNumeric::U64(v.clone()),
            CpuNumeric::I8(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
            CpuNumeric::U8(v) => CpuNumeric::U64(v.iter().map(|&x| x as u64).collect()),
        },
        MlOperandDataType::Int8 => match input {
            CpuNumeric::F32(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
            CpuNumeric::I32(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
            CpuNumeric::U32(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
            CpuNumeric::I64(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
            CpuNumeric::U64(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
            CpuNumeric::I8(v) => CpuNumeric::I8(v.clone()),
            CpuNumeric::U8(v) => CpuNumeric::I8(v.iter().map(|&x| x as i8).collect()),
        },
        MlOperandDataType::Uint8 => match input {
            CpuNumeric::F32(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::I32(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::U32(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::I64(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::U64(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::I8(v) => CpuNumeric::U8(v.iter().map(|&x| x as u8).collect()),
            CpuNumeric::U8(v) => CpuNumeric::U8(v.clone()),
        },
        MlOperandDataType::Int4 => {
            let vals: Vec<i8> = match input {
                CpuNumeric::F32(v) => v.iter().map(|&x| (x as i32).clamp(-8, 7) as i8).collect(),
                _ => input
                    .as_i64_vec()
                    .into_iter()
                    .map(|x| x.clamp(-8, 7) as i8)
                    .collect(),
            };
            CpuNumeric::I8(vals)
        }
        MlOperandDataType::Uint4 => {
            let vals: Vec<u8> = match input {
                CpuNumeric::F32(v) => v.iter().map(|&x| (x as i32).clamp(0, 15) as u8).collect(),
                _ => input
                    .as_i64_vec()
                    .into_iter()
                    .map(|x| x.clamp(0, 15) as u8)
                    .collect(),
            };
            CpuNumeric::U8(vals)
        }
    }
}

#[inline]
fn blockwise_param_index(
    flat: usize,
    in_shape: &[u32],
    in_strides: &[usize],
    param_shape: &[u32],
    param_strides: &[usize],
) -> usize {
    let mut rem = flat;
    let mut p_idx = 0usize;
    let offset = in_shape.len().saturating_sub(param_shape.len());
    for d in 0..in_shape.len() {
        let coord = rem / in_strides[d];
        rem %= in_strides[d];
        if d >= offset {
            let pd = d - offset;
            let sdim = param_shape[pd] as usize;
            if sdim > 1 {
                let block = (in_shape[d] as usize / sdim).max(1);
                p_idx += (coord / block) * param_strides[pd];
            }
        }
    }
    p_idx
}

pub fn eval_quantize_linear(
    input: &CpuNumeric,
    in_shape: &[u32],
    scale: &CpuNumeric,
    scale_shape: &[u32],
    zero_point: &CpuNumeric,
    zp_shape: &[u32],
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let n = shape_elems(in_shape);
    let in_strides = compute_strides(in_shape);
    let s_strides = compute_strides(scale_shape);
    let z_strides = compute_strides(zp_shape);

    let inp = input.as_f64_vec();
    let sc = scale.as_f64_vec();
    let zp = zero_point.as_f64_vec();

    match out_dt {
        MlOperandDataType::Int8 => CpuNumeric::I8(
            (0..n)
                .map(|i| {
                    let s = sc
                        [blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                    let z =
                        zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                    let q = (inp[i] / s).round_ties_even() + z;
                    q.clamp(i8::MIN as f64, i8::MAX as f64) as i8
                })
                .collect(),
        ),
        MlOperandDataType::Uint8 => CpuNumeric::U8(
            (0..n)
                .map(|i| {
                    let s = sc
                        [blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                    let z =
                        zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                    let q = (inp[i] / s).round_ties_even() + z;
                    q.clamp(0.0, u8::MAX as f64) as u8
                })
                .collect(),
        ),
        MlOperandDataType::Int4 => CpuNumeric::I8(
            (0..n)
                .map(|i| {
                    let s = sc
                        [blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                    let z =
                        zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                    let q = (inp[i] / s).round_ties_even() + z;
                    q.clamp(-8.0, 7.0) as i8
                })
                .collect(),
        ),
        MlOperandDataType::Uint4 => CpuNumeric::U8(
            (0..n)
                .map(|i| {
                    let s = sc
                        [blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                    let z =
                        zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                    let q = (inp[i] / s).round_ties_even() + z;
                    q.clamp(0.0, 15.0) as u8
                })
                .collect(),
        ),
        _ => CpuNumeric::I32(
            (0..n)
                .map(|i| {
                    let s = sc
                        [blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                    let z =
                        zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                    let q = (inp[i] / s).round_ties_even() + z;
                    q.clamp(i32::MIN as f64, i32::MAX as f64) as i32
                })
                .collect(),
        ),
    }
}

pub fn eval_dequantize_linear(
    input: &CpuNumeric,
    in_shape: &[u32],
    scale: &CpuNumeric,
    scale_shape: &[u32],
    zero_point: &CpuNumeric,
    zp_shape: &[u32],
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let n = shape_elems(in_shape);
    let in_strides = compute_strides(in_shape);
    let s_strides = compute_strides(scale_shape);
    let z_strides = compute_strides(zp_shape);

    let inp = input.as_f64_vec();
    let sc = scale.as_f64_vec();
    let zp = zero_point.as_f64_vec();

    CpuNumeric::F32(
        (0..n)
            .map(|i| {
                let s =
                    sc[blockwise_param_index(i, in_shape, &in_strides, scale_shape, &s_strides)];
                let z = zp[blockwise_param_index(i, in_shape, &in_strides, zp_shape, &z_strides)];
                let v = ((inp[i] - z) * s) as f32;
                quantize_float_for_dtype(v, out_dt)
            })
            .collect(),
    )
}
