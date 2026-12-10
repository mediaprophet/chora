//! Normalization, Softmax, ArgMin/ArgMax, CumulativeSum, Reductions, Resample2d, and GRU/LSTM kernels.

use crate::tensor_data::{
    CpuNumeric, broadcast_strides, compute_strides, flat_to_src_index, quantize_float_for_dtype,
    shape_elems,
};
use webnn_core::backend::BackendError;
use webnn_core::types::{
    ArgMinMaxOptions, BatchNormalizationOptions, CumulativeSumOptions, GruCellOptions, GruOptions,
    InstanceNormalizationOptions, LayerNormalizationOptions, LstmCellOptions, LstmOptions,
    MlGruWeightLayout, MlInputOperandLayout, MlInterpolationMode, MlLstmWeightLayout, MlOp,
    MlOperandDataType, MlRecurrentNetworkActivation, MlRecurrentNetworkDirection, ReduceOptions,
    Resample2dOptions,
};

#[allow(clippy::too_many_arguments)]
pub fn eval_batch_norm(
    input: &CpuNumeric,
    in_shape: &[u32],
    mean: &CpuNumeric,
    variance: &CpuNumeric,
    scale_opt: Option<&CpuNumeric>,
    bias_opt: Option<&CpuNumeric>,
    opts: &BatchNormalizationOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let fmean = mean.as_f64_vec();
    let fvar = variance.as_f64_vec();
    let fscale = scale_opt.map(CpuNumeric::as_f64_vec);
    let fbias = bias_opt.map(CpuNumeric::as_f64_vec);

    let axis = opts.axis as usize;
    let strides = compute_strides(in_shape);
    let c_len = in_shape[axis] as usize;
    let eps = opts.epsilon as f64;

    let mut out = vec![0.0f32; fin.len()];
    for (i, &x) in fin.iter().enumerate() {
        let c = (i / strides[axis]) % c_len;
        let s = fscale.as_ref().map_or(1.0, |v| v[c]);
        let b = fbias.as_ref().map_or(0.0, |v| v[c]);
        let y = (x - fmean[c]) / (fvar[c] + eps).sqrt() * s + b;
        out[i] = quantize_float_for_dtype(y as f32, out_dt);
    }
    CpuNumeric::F32(out)
}

pub fn eval_instance_norm(
    input: &CpuNumeric,
    in_shape: &[u32],
    scale_opt: Option<&CpuNumeric>,
    bias_opt: Option<&CpuNumeric>,
    opts: &InstanceNormalizationOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let fscale = scale_opt.map(CpuNumeric::as_f64_vec);
    let fbias = bias_opt.map(CpuNumeric::as_f64_vec);
    let (n, c, h, w) = match opts.layout {
        MlInputOperandLayout::Nchw => (
            in_shape[0] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            in_shape[3] as usize,
        ),
        MlInputOperandLayout::Nhwc => (
            in_shape[0] as usize,
            in_shape[3] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
        ),
    };
    let hw = (h * w) as f64;
    let eps = opts.epsilon as f64;
    let mut out = vec![0.0f32; fin.len()];

    for b in 0..n {
        for ch in 0..c {
            let mut sum = 0.0f64;
            for y in 0..h {
                for x in 0..w {
                    let idx = match opts.layout {
                        MlInputOperandLayout::Nchw => ((b * c + ch) * h + y) * w + x,
                        MlInputOperandLayout::Nhwc => ((b * h + y) * w + x) * c + ch,
                    };
                    sum += fin[idx];
                }
            }
            let mean = sum / hw;
            let mut var_sum = 0.0f64;
            for y in 0..h {
                for x in 0..w {
                    let idx = match opts.layout {
                        MlInputOperandLayout::Nchw => ((b * c + ch) * h + y) * w + x,
                        MlInputOperandLayout::Nhwc => ((b * h + y) * w + x) * c + ch,
                    };
                    let d = fin[idx] - mean;
                    var_sum += d * d;
                }
            }
            let inv_std = 1.0 / (var_sum / hw + eps).sqrt();
            let sc = fscale.as_ref().map_or(1.0, |v| v[ch]);
            let bs = fbias.as_ref().map_or(0.0, |v| v[ch]);
            for y in 0..h {
                for x in 0..w {
                    let idx = match opts.layout {
                        MlInputOperandLayout::Nchw => ((b * c + ch) * h + y) * w + x,
                        MlInputOperandLayout::Nhwc => ((b * h + y) * w + x) * c + ch,
                    };
                    let val = (fin[idx] - mean) * inv_std * sc + bs;
                    out[idx] = quantize_float_for_dtype(val as f32, out_dt);
                }
            }
        }
    }
    CpuNumeric::F32(out)
}

pub fn eval_layer_norm(
    input: &CpuNumeric,
    in_shape: &[u32],
    scale_opt: Option<(&CpuNumeric, &[u32])>,
    bias_opt: Option<(&CpuNumeric, &[u32])>,
    opts: &LayerNormalizationOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let total = fin.len();
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);

    let mut is_norm_axis = vec![false; rank];
    for &ax in &opts.axes {
        if (ax as usize) < rank {
            is_norm_axis[ax as usize] = true;
        }
    }

    // Group elements by their non-normalized axis coordinates.
    let outer_dims: Vec<usize> = (0..rank)
        .filter(|d| !is_norm_axis[*d])
        .map(|d| in_shape[d] as usize)
        .collect();
    let inner_dims: Vec<usize> = (0..rank)
        .filter(|d| is_norm_axis[*d])
        .map(|d| in_shape[d] as usize)
        .collect();
    let outer_count: usize = outer_dims.iter().product::<usize>().max(1);
    let inner_count: usize = inner_dims.iter().product::<usize>().max(1);

    // Precompute scale/bias broadcast over full `in_shape` (or `[axes]` shapes padded on the right/left).
    // W3C WebNN: scale and bias have shape equal to normalized slice `[in_shape[ax] for ax in axes]`!
    let norm_shape: Vec<u32> = opts.axes.iter().map(|&ax| in_shape[ax as usize]).collect();
    let fscale = scale_opt.map(|(v, sh)| (v.as_f64_vec(), broadcast_strides(sh, &norm_shape)));
    let fbias = bias_opt.map(|(v, sh)| (v.as_f64_vec(), broadcast_strides(sh, &norm_shape)));
    let norm_strides = compute_strides(&norm_shape);

    let eps = opts.epsilon as f64;
    let mut out = vec![0.0f32; total];

    let outer_axes: Vec<usize> = (0..rank).filter(|d| !is_norm_axis[*d]).collect();
    let inner_axes: Vec<usize> = opts.axes.iter().map(|&a| a as usize).collect();

    for outer_i in 0..outer_count {
        let mut base_idx = 0usize;
        let mut rem = outer_i;
        for &ax in outer_axes.iter().rev() {
            let dim = in_shape[ax] as usize;
            let c = rem % dim;
            rem /= dim;
            base_idx += c * in_strides[ax];
        }

        // Compute mean & variance along inner_axes
        let mut sum = 0.0f64;
        for inner_i in 0..inner_count {
            let idx = norm_coord_to_in_idx(base_idx, inner_i, in_shape, &in_strides, &inner_axes);
            sum += fin[idx];
        }
        let mean = sum / inner_count as f64;

        let mut var_sum = 0.0f64;
        for inner_i in 0..inner_count {
            let idx = norm_coord_to_in_idx(base_idx, inner_i, in_shape, &in_strides, &inner_axes);
            let d = fin[idx] - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum / inner_count as f64 + eps).sqrt();

        for inner_i in 0..inner_count {
            let idx = norm_coord_to_in_idx(base_idx, inner_i, in_shape, &in_strides, &inner_axes);
            let sc = fscale.as_ref().map_or(1.0, |(v, bs)| {
                v[flat_to_src_index(inner_i, &norm_strides, bs)]
            });
            let bs = fbias.as_ref().map_or(0.0, |(v, bs)| {
                v[flat_to_src_index(inner_i, &norm_strides, bs)]
            });
            let val = (fin[idx] - mean) * inv_std * sc + bs;
            out[idx] = quantize_float_for_dtype(val as f32, out_dt);
        }
    }

    CpuNumeric::F32(out)
}

#[inline]
fn norm_coord_to_in_idx(
    base_idx: usize,
    inner_flat: usize,
    in_shape: &[u32],
    in_strides: &[usize],
    inner_axes: &[usize],
) -> usize {
    let mut idx = base_idx;
    let mut rem = inner_flat;
    for &ax in inner_axes.iter().rev() {
        let dim = in_shape[ax] as usize;
        let c = rem % dim;
        rem /= dim;
        idx += c * in_strides[ax];
    }
    idx
}

pub fn eval_softmax(
    input: &CpuNumeric,
    in_shape: &[u32],
    axis: u32,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let ax = axis as usize;
    let strides = compute_strides(in_shape);
    let ax_stride = strides[ax];
    let ax_len = in_shape[ax] as usize;
    let total = fin.len();
    let outer = total / (ax_len * ax_stride);

    let mut out = vec![0.0f32; total];
    for o in 0..outer {
        for s in 0..ax_stride {
            let base = o * ax_len * ax_stride + s;
            let mut max_v = f64::NEG_INFINITY;
            for k in 0..ax_len {
                let v = fin[base + k * ax_stride];
                if v > max_v || v.is_nan() {
                    max_v = v;
                    if v.is_nan() {
                        break;
                    }
                }
            }
            let mut sum_exp = 0.0f64;
            for k in 0..ax_len {
                sum_exp += (fin[base + k * ax_stride] - max_v).exp();
            }
            for k in 0..ax_len {
                let idx = base + k * ax_stride;
                let y = (fin[idx] - max_v).exp() / sum_exp;
                out[idx] = quantize_float_for_dtype(y as f32, out_dt);
            }
        }
    }
    CpuNumeric::F32(out)
}

pub fn eval_arg_minmax(
    is_max: bool,
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &ArgMinMaxOptions,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let ax = opts.axis as usize;
    let in_strides = compute_strides(in_shape);
    let ax_stride = in_strides[ax];
    let ax_len = in_shape[ax] as usize;
    let out_elems = shape_elems(out_shape);
    let outer = out_elems / ax_stride;

    let mut indices = vec![0usize; out_elems];
    for o in 0..outer {
        for s in 0..ax_stride {
            let in_base = o * ax_len * ax_stride + s;
            let out_idx = o * ax_stride + s;
            let mut best_k = 0usize;
            let mut best_v = fin[in_base];
            for k in 1..ax_len {
                let v = fin[in_base + k * ax_stride];
                if best_v.is_nan() {
                    break;
                }
                if v.is_nan() {
                    best_k = k;
                    break;
                }
                if (is_max && v > best_v) || (!is_max && v < best_v) {
                    best_k = k;
                    best_v = v;
                }
            }
            indices[out_idx] = best_k;
        }
    }

    match opts.output_data_type {
        MlOperandDataType::Int64 => {
            CpuNumeric::I64(indices.into_iter().map(|v| v as i64).collect())
        }
        MlOperandDataType::Uint32 => {
            CpuNumeric::U32(indices.into_iter().map(|v| v as u32).collect())
        }
        MlOperandDataType::Uint64 => {
            CpuNumeric::U64(indices.into_iter().map(|v| v as u64).collect())
        }
        _ => CpuNumeric::I32(indices.into_iter().map(|v| v as i32).collect()),
    }
}

pub fn eval_cumulative_sum(
    input: &CpuNumeric,
    in_shape: &[u32],
    opts: &CumulativeSumOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let ax = opts.axis as usize;
    let strides = compute_strides(in_shape);
    let ax_stride = strides[ax];
    let ax_len = in_shape[ax] as usize;
    let total = shape_elems(in_shape);
    let outer = total / (ax_len * ax_stride);

    if out_dt.is_integer() {
        let inp = input.as_i64_vec();
        let mut out_i = vec![0i64; total];
        for o in 0..outer {
            for s in 0..ax_stride {
                let base = o * ax_len * ax_stride + s;
                let mut acc = 0i128;
                for step in 0..ax_len {
                    let k = if opts.reversed {
                        ax_len - 1 - step
                    } else {
                        step
                    };
                    let idx = base + k * ax_stride;
                    if opts.exclusive {
                        out_i[idx] = acc as i64;
                        acc = acc.wrapping_add(inp[idx] as i128);
                    } else {
                        acc = acc.wrapping_add(inp[idx] as i128);
                        out_i[idx] = acc as i64;
                    }
                }
            }
        }
        return match out_dt {
            MlOperandDataType::Int32 => {
                CpuNumeric::I32(out_i.into_iter().map(|x| x as i32).collect())
            }
            MlOperandDataType::Uint32 => {
                CpuNumeric::U32(out_i.into_iter().map(|x| x as u32).collect())
            }
            MlOperandDataType::Int64 => CpuNumeric::I64(out_i),
            MlOperandDataType::Uint64 => {
                CpuNumeric::U64(out_i.into_iter().map(|x| x as u64).collect())
            }
            MlOperandDataType::Int8 => CpuNumeric::I8(out_i.into_iter().map(|x| x as i8).collect()),
            _ => CpuNumeric::U8(out_i.into_iter().map(|x| x as u8).collect()),
        };
    }

    let fin = input.as_f64_vec();
    let mut out = vec![0.0f32; total];
    for o in 0..outer {
        for s in 0..ax_stride {
            let base = o * ax_len * ax_stride + s;
            let mut acc = 0.0f64;
            for step in 0..ax_len {
                let k = if opts.reversed {
                    ax_len - 1 - step
                } else {
                    step
                };
                let idx = base + k * ax_stride;
                if opts.exclusive {
                    out[idx] = quantize_float_for_dtype(acc as f32, out_dt);
                    acc += fin[idx];
                } else {
                    acc += fin[idx];
                    out[idx] = quantize_float_for_dtype(acc as f32, out_dt);
                }
            }
        }
    }
    CpuNumeric::F32(out)
}

pub fn eval_reduce(
    op: &MlOp,
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &ReduceOptions,
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    let rank = in_shape.len();
    let mut reduce_mask = vec![false; rank];
    for &ax in &opts.axes {
        if (ax as usize) < rank {
            reduce_mask[ax as usize] = true;
        }
    }

    let in_strides = compute_strides(in_shape);
    let out_elems = shape_elems(out_shape);
    let outer_axes: Vec<usize> = (0..rank).filter(|d| !reduce_mask[*d]).collect();
    let inner_axes: Vec<usize> = (0..rank).filter(|d| reduce_mask[*d]).collect();
    let inner_count: usize = inner_axes
        .iter()
        .map(|&d| in_shape[d] as usize)
        .product::<usize>()
        .max(1);

    // Exact integer reductions when applicable
    if out_dt.is_integer()
        && matches!(
            op,
            MlOp::ReduceMax(_)
                | MlOp::ReduceMin(_)
                | MlOp::ReduceSum(_)
                | MlOp::ReduceProduct(_)
                | MlOp::ReduceL1(_)
                | MlOp::ReduceSumSquare(_)
        )
    {
        let vals = match input {
            CpuNumeric::U64(v) => v.iter().map(|&x| x as i128).collect::<Vec<_>>(),
            _ => input.as_i64_vec().into_iter().map(|x| x as i128).collect(),
        };
        let mut out_i128 = vec![0i128; out_elems];
        for (outer_i, out_slot) in out_i128.iter_mut().enumerate() {
            let base = norm_coord_to_in_idx(0, outer_i, in_shape, &in_strides, &outer_axes);
            let mut acc = match op {
                MlOp::ReduceProduct(_) => 1i128,
                MlOp::ReduceMax(_) | MlOp::ReduceMin(_) => {
                    let first = norm_coord_to_in_idx(base, 0, in_shape, &in_strides, &inner_axes);
                    vals[first]
                }
                _ => 0i128,
            };
            for inner_i in 0..inner_count {
                let idx = norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                let v = vals[idx];
                match op {
                    MlOp::ReduceMax(_) => acc = acc.max(v),
                    MlOp::ReduceMin(_) => acc = acc.min(v),
                    MlOp::ReduceSum(_) => acc = acc.wrapping_add(v),
                    MlOp::ReduceProduct(_) => acc = acc.wrapping_mul(v),
                    MlOp::ReduceL1(_) => acc = acc.wrapping_add(v.abs()),
                    MlOp::ReduceSumSquare(_) => acc = acc.wrapping_add(v.wrapping_mul(v)),
                    _ => {}
                }
            }
            *out_slot = acc;
        }
        return Ok(match out_dt {
            MlOperandDataType::Int32 => {
                CpuNumeric::I32(out_i128.into_iter().map(|x| x as i32).collect())
            }
            MlOperandDataType::Uint32 => {
                CpuNumeric::U32(out_i128.into_iter().map(|x| x as u32).collect())
            }
            MlOperandDataType::Int64 => {
                CpuNumeric::I64(out_i128.into_iter().map(|x| x as i64).collect())
            }
            MlOperandDataType::Uint64 => {
                CpuNumeric::U64(out_i128.into_iter().map(|x| x as u64).collect())
            }
            MlOperandDataType::Int8 => {
                CpuNumeric::I8(out_i128.into_iter().map(|x| x as i8).collect())
            }
            _ => CpuNumeric::U8(out_i128.into_iter().map(|x| x as u8).collect()),
        });
    }

    let fin = input.as_f64_vec();
    let mut out = vec![0.0f32; out_elems];
    for (outer_i, out_slot) in out.iter_mut().enumerate() {
        let base = norm_coord_to_in_idx(0, outer_i, in_shape, &in_strides, &outer_axes);
        let y = match op {
            MlOp::ReduceL1(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx].abs();
                }
                s
            }
            MlOp::ReduceL2(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx] * fin[idx];
                }
                s.sqrt()
            }
            MlOp::ReduceLogSum(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx];
                }
                s.ln()
            }
            MlOp::ReduceLogSumExp(_) => {
                let mut max_v = f64::NEG_INFINITY;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    if fin[idx].is_nan() {
                        max_v = f64::NAN;
                        break;
                    }
                    if fin[idx] > max_v {
                        max_v = fin[idx];
                    }
                }
                if max_v.is_nan() {
                    f64::NAN
                } else {
                    let mut s = 0.0f64;
                    for inner_i in 0..inner_count {
                        let idx =
                            norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                        s += (fin[idx] - max_v).exp();
                    }
                    max_v + s.ln()
                }
            }
            MlOp::ReduceMax(_) => {
                let mut m = f64::NEG_INFINITY;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    if fin[idx].is_nan() {
                        m = f64::NAN;
                        break;
                    }
                    if fin[idx] > m {
                        m = fin[idx];
                    }
                }
                m
            }
            MlOp::ReduceMin(_) => {
                let mut m = f64::INFINITY;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    if fin[idx].is_nan() {
                        m = f64::NAN;
                        break;
                    }
                    if fin[idx] < m {
                        m = fin[idx];
                    }
                }
                m
            }
            MlOp::ReduceMean(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx];
                }
                s / inner_count as f64
            }
            MlOp::ReduceProduct(_) => {
                let mut p = 1.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    p *= fin[idx];
                }
                p
            }
            MlOp::ReduceSum(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx];
                }
                s
            }
            MlOp::ReduceSumSquare(_) => {
                let mut s = 0.0f64;
                for inner_i in 0..inner_count {
                    let idx =
                        norm_coord_to_in_idx(base, inner_i, in_shape, &in_strides, &inner_axes);
                    s += fin[idx] * fin[idx];
                }
                s
            }
            _ => {
                return Err(BackendError::Execution(format!(
                    "unsupported reduce op: {op:?}"
                )));
            }
        };
        *out_slot = quantize_float_for_dtype(y as f32, out_dt);
    }

    Ok(CpuNumeric::F32(out))
}

pub fn eval_resample2d(
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &Resample2dOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let fin = input.as_f64_vec();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let out_elems = shape_elems(out_shape);
    let ax0 = opts.axes[0] as usize;
    let ax1 = opts.axes[1] as usize;
    let in_s0 = in_shape[ax0] as f64;
    let in_s1 = in_shape[ax1] as f64;
    let out_s0 = out_shape[ax0] as f64;
    let out_s1 = out_shape[ax1] as f64;
    let scale0 = opts.scales.map_or(out_s0 / in_s0, |s| {
        if opts.sizes.is_some() {
            out_s0 / in_s0
        } else {
            s[0] as f64
        }
    });
    let scale1 = opts.scales.map_or(out_s1 / in_s1, |s| {
        if opts.sizes.is_some() {
            out_s1 / in_s1
        } else {
            s[1] as f64
        }
    });

    let mut out = vec![0.0f32; out_elems];
    let mut coords = vec![0usize; in_shape.len()];

    for (flat, out_slot) in out.iter_mut().enumerate() {
        let mut rem = flat;
        for d in 0..out_shape.len() {
            coords[d] = rem / out_strides[d];
            rem %= out_strides[d];
        }
        let oy = coords[ax0] as f64;
        let ox = coords[ax1] as f64;
        let iy = ((oy + 0.5) / scale0 - 0.5).clamp(0.0, in_s0 - 1.0);
        let ix = ((ox + 0.5) / scale1 - 0.5).clamp(0.0, in_s1 - 1.0);

        let mut base = 0usize;
        for d in 0..in_shape.len() {
            if d != ax0 && d != ax1 {
                base += coords[d] * in_strides[d];
            }
        }

        let val = match opts.mode {
            MlInterpolationMode::NearestNeighbor => {
                let y = (iy - 0.5).ceil().clamp(0.0, in_s0 - 1.0) as usize;
                let x = (ix - 0.5).ceil().clamp(0.0, in_s1 - 1.0) as usize;
                fin[base + y * in_strides[ax0] + x * in_strides[ax1]]
            }
            MlInterpolationMode::Linear => {
                let y0 = iy.floor().clamp(0.0, in_s0 - 1.0) as usize;
                let y1 = iy.ceil().clamp(0.0, in_s0 - 1.0) as usize;
                let x0 = ix.floor().clamp(0.0, in_s1 - 1.0) as usize;
                let x1 = ix.ceil().clamp(0.0, in_s1 - 1.0) as usize;
                let ty = iy - (y0 as f64);
                let tx = ix - (x0 as f64);
                let v00 = fin[base + y0 * in_strides[ax0] + x0 * in_strides[ax1]];
                let v10 = fin[base + y0 * in_strides[ax0] + x1 * in_strides[ax1]];
                let v01 = fin[base + y1 * in_strides[ax0] + x0 * in_strides[ax1]];
                let v11 = fin[base + y1 * in_strides[ax0] + x1 * in_strides[ax1]];
                let vy0 = v00 * (1.0 - tx) + v10 * tx;
                let vy1 = v01 * (1.0 - tx) + v11 * tx;
                vy0 * (1.0 - ty) + vy1 * ty
            }
        };
        *out_slot = quantize_float_for_dtype(val as f32, out_dt);
    }

    CpuNumeric::F32(out)
}

#[inline]
fn rnn_act(x: f64, act: MlRecurrentNetworkActivation) -> f64 {
    match act {
        MlRecurrentNetworkActivation::Relu => {
            if x.is_nan() {
                x
            } else {
                x.max(0.0)
            }
        }
        MlRecurrentNetworkActivation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        MlRecurrentNetworkActivation::Tanh => x.tanh(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_gru_cell(
    input: &CpuNumeric,
    in_shape: &[u32],
    weight: &CpuNumeric,
    recurrent_weight: &CpuNumeric,
    hidden_state: &CpuNumeric,
    bias_opt: Option<&CpuNumeric>,
    recurrent_bias_opt: Option<&CpuNumeric>,
    opts: &GruCellOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let batch = in_shape[0] as usize;
    let input_size = in_shape[1] as usize;
    let h_size = opts.hidden_size as usize;

    let x = input.as_f64_vec();
    let w = weight.as_f64_vec();
    let r_w = recurrent_weight.as_f64_vec();
    let h = hidden_state.as_f64_vec();
    let b = bias_opt.map(CpuNumeric::as_f64_vec);
    let rb = recurrent_bias_opt.map(CpuNumeric::as_f64_vec);

    let (z_off, r_off, n_off) = match opts.layout {
        MlGruWeightLayout::Zrn => (0usize, h_size, 2 * h_size),
        MlGruWeightLayout::Rzn => (h_size, 0usize, 2 * h_size),
    };

    let mut out = vec![0.0f32; batch * h_size];
    for bi in 0..batch {
        // Precompute full z, r vectors for batch `bi` so reset_after==false has full r[0..h_size]
        let mut z_vec = vec![0.0f64; h_size];
        let mut r_vec = vec![0.0f64; h_size];
        for j in 0..h_size {
            for (dst, gate_off) in [(&mut z_vec, z_off), (&mut r_vec, r_off)] {
                let row = gate_off + j;
                let mut sum =
                    b.as_ref().map_or(0.0, |v| v[row]) + rb.as_ref().map_or(0.0, |v| v[row]);
                for k in 0..input_size {
                    sum += x[bi * input_size + k] * w[row * input_size + k];
                }
                for k in 0..h_size {
                    sum += h[bi * h_size + k] * r_w[row * h_size + k];
                }
                dst[j] = rnn_act(sum, opts.activations[0]);
            }
        }
        for j in 0..h_size {
            let row = n_off + j;
            let mut xw = b.as_ref().map_or(0.0, |v| v[row]);
            for k in 0..input_size {
                xw += x[bi * input_size + k] * w[row * input_size + k];
            }
            let n = if opts.reset_after {
                let mut hr = rb.as_ref().map_or(0.0, |v| v[row]);
                for k in 0..h_size {
                    hr += h[bi * h_size + k] * r_w[row * h_size + k];
                }
                rnn_act(xw + r_vec[j] * hr, opts.activations[1])
            } else {
                let mut sum = xw + rb.as_ref().map_or(0.0, |v| v[row]);
                for k in 0..h_size {
                    sum += (r_vec[k] * h[bi * h_size + k]) * r_w[row * h_size + k];
                }
                rnn_act(sum, opts.activations[1])
            };
            let h_next = z_vec[j] * h[bi * h_size + j] + (1.0 - z_vec[j]) * n;
            out[bi * h_size + j] = quantize_float_for_dtype(h_next as f32, out_dt);
        }
    }
    CpuNumeric::F32(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_gru(
    input: &CpuNumeric,
    in_shape: &[u32],
    weight: &CpuNumeric,
    recurrent_weight: &CpuNumeric,
    bias_opt: Option<&CpuNumeric>,
    recurrent_bias_opt: Option<&CpuNumeric>,
    initial_hidden_opt: Option<&CpuNumeric>,
    opts: &GruOptions,
    out_dt: MlOperandDataType,
) -> Vec<CpuNumeric> {
    let steps = opts.steps as usize;
    let batch = in_shape[1] as usize;
    let input_size = in_shape[2] as usize;
    let h_size = opts.hidden_size as usize;
    let num_dirs = if opts.direction == MlRecurrentNetworkDirection::Both {
        2usize
    } else {
        1usize
    };

    let x_all = input.as_f64_vec();
    let w_all = weight.as_f64_vec();
    let rw_all = recurrent_weight.as_f64_vec();
    let b_all = bias_opt.map(CpuNumeric::as_f64_vec);
    let rb_all = recurrent_bias_opt.map(CpuNumeric::as_f64_vec);
    let init_h = initial_hidden_opt
        .map(CpuNumeric::as_f64_vec)
        .unwrap_or_else(|| vec![0.0f64; num_dirs * batch * h_size]);

    let w_dir_stride = 3 * h_size * input_size;
    let rw_dir_stride = 3 * h_size * h_size;
    let b_dir_stride = 3 * h_size;
    let h_dir_stride = batch * h_size;

    let mut final_h = vec![0.0f32; num_dirs * batch * h_size];
    let mut seq_out = if opts.return_sequence {
        vec![0.0f32; steps * num_dirs * batch * h_size]
    } else {
        Vec::new()
    };

    for d in 0..num_dirs {
        let reverse_dir = opts.direction == MlRecurrentNetworkDirection::Backward || d == 1;
        let mut h_cur: Vec<f32> = init_h[d * h_dir_stride..(d + 1) * h_dir_stride]
            .iter()
            .map(|&v| v as f32)
            .collect();

        let cell_opts = GruCellOptions {
            hidden_size: opts.hidden_size,
            has_bias: opts.has_bias,
            has_recurrent_bias: opts.has_recurrent_bias,
            reset_after: opts.reset_after,
            layout: opts.layout,
            activations: opts.activations,
        };
        let w_slice = CpuNumeric::F32(
            w_all[d * w_dir_stride..(d + 1) * w_dir_stride]
                .iter()
                .map(|&v| v as f32)
                .collect(),
        );
        let rw_slice = CpuNumeric::F32(
            rw_all[d * rw_dir_stride..(d + 1) * rw_dir_stride]
                .iter()
                .map(|&v| v as f32)
                .collect(),
        );
        let b_slice = b_all.as_ref().map(|v| {
            CpuNumeric::F32(
                v[d * b_dir_stride..(d + 1) * b_dir_stride]
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
            )
        });
        let rb_slice = rb_all.as_ref().map(|v| {
            CpuNumeric::F32(
                v[d * b_dir_stride..(d + 1) * b_dir_stride]
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
            )
        });

        for s in 0..steps {
            let t = if reverse_dir { steps - 1 - s } else { s };
            let x_step = CpuNumeric::F32(
                x_all[t * batch * input_size..(t + 1) * batch * input_size]
                    .iter()
                    .map(|&v| v as f32)
                    .collect(),
            );
            let h_next = eval_gru_cell(
                &x_step,
                &[batch as u32, input_size as u32],
                &w_slice,
                &rw_slice,
                &CpuNumeric::F32(h_cur),
                b_slice.as_ref(),
                rb_slice.as_ref(),
                &cell_opts,
                out_dt,
            );
            h_cur = h_next.as_f32_vec();
            if opts.return_sequence {
                let dst_base = (t * num_dirs + d) * h_dir_stride;
                seq_out[dst_base..dst_base + h_dir_stride].copy_from_slice(&h_cur);
            }
        }
        final_h[d * h_dir_stride..(d + 1) * h_dir_stride].copy_from_slice(&h_cur);
    }

    if opts.return_sequence {
        vec![CpuNumeric::F32(final_h), CpuNumeric::F32(seq_out)]
    } else {
        vec![CpuNumeric::F32(final_h)]
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_lstm_cell(
    input: &CpuNumeric,
    in_shape: &[u32],
    weight: &CpuNumeric,
    recurrent_weight: &CpuNumeric,
    hidden_state: &CpuNumeric,
    cell_state: &CpuNumeric,
    bias_opt: Option<&CpuNumeric>,
    recurrent_bias_opt: Option<&CpuNumeric>,
    peephole_opt: Option<&CpuNumeric>,
    opts: &LstmCellOptions,
    out_dt: MlOperandDataType,
) -> (CpuNumeric, CpuNumeric) {
    let batch = in_shape[0] as usize;
    let input_size = in_shape[1] as usize;
    let h_size = opts.hidden_size as usize;

    let x = input.as_f64_vec();
    let w = weight.as_f64_vec();
    let rw = recurrent_weight.as_f64_vec();
    let h = hidden_state.as_f64_vec();
    let c = cell_state.as_f64_vec();
    let b = bias_opt.map(CpuNumeric::as_f64_vec);
    let rb = recurrent_bias_opt.map(CpuNumeric::as_f64_vec);
    let p = peephole_opt.map(CpuNumeric::as_f64_vec);

    let (i_off, o_off, f_off, g_off, p_i_off, p_o_off, p_f_off) = match opts.layout {
        MlLstmWeightLayout::Iofg => (0, h_size, 2 * h_size, 3 * h_size, 0, h_size, 2 * h_size),
        MlLstmWeightLayout::Ifgo => (0, 3 * h_size, h_size, 2 * h_size, 0, h_size, 2 * h_size),
    };

    let mut out_h = vec![0.0f32; batch * h_size];
    let mut out_c = vec![0.0f32; batch * h_size];

    for bi in 0..batch {
        for j in 0..h_size {
            let linear_gate = |gate_off: usize| -> f64 {
                let row = gate_off + j;
                let mut sum =
                    b.as_ref().map_or(0.0, |v| v[row]) + rb.as_ref().map_or(0.0, |v| v[row]);
                for k in 0..input_size {
                    sum += x[bi * input_size + k] * w[row * input_size + k];
                }
                for k in 0..h_size {
                    sum += h[bi * h_size + k] * rw[row * h_size + k];
                }
                sum
            };

            let c_prev = c[bi * h_size + j];
            let p_i = p.as_ref().map_or(0.0, |v| v[p_i_off + j] * c_prev);
            let p_f = p.as_ref().map_or(0.0, |v| v[p_f_off + j] * c_prev);
            let i_gate = rnn_act(linear_gate(i_off) + p_i, opts.activations[0]);
            let f_gate = rnn_act(linear_gate(f_off) + p_f, opts.activations[0]);
            let g_gate = rnn_act(linear_gate(g_off), opts.activations[1]);
            let c_next = f_gate * c_prev + i_gate * g_gate;

            let p_o = p.as_ref().map_or(0.0, |v| v[p_o_off + j] * c_prev);
            let o_gate = rnn_act(linear_gate(o_off) + p_o, opts.activations[0]);
            let h_next = o_gate * rnn_act(c_next, opts.activations[2]);

            out_c[bi * h_size + j] = quantize_float_for_dtype(c_next as f32, out_dt);
            out_h[bi * h_size + j] = quantize_float_for_dtype(h_next as f32, out_dt);
        }
    }

    (CpuNumeric::F32(out_h), CpuNumeric::F32(out_c))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_lstm(
    input: &CpuNumeric,
    in_shape: &[u32],
    weight: &CpuNumeric,
    recurrent_weight: &CpuNumeric,
    bias_opt: Option<&CpuNumeric>,
    recurrent_bias_opt: Option<&CpuNumeric>,
    peephole_opt: Option<&CpuNumeric>,
    initial_hidden_opt: Option<&CpuNumeric>,
    initial_cell_opt: Option<&CpuNumeric>,
    opts: &LstmOptions,
    out_dt: MlOperandDataType,
) -> Vec<CpuNumeric> {
    let steps = opts.steps as usize;
    let batch = in_shape[1] as usize;
    let input_size = in_shape[2] as usize;
    let h_size = opts.hidden_size as usize;
    let num_dirs = if opts.direction == MlRecurrentNetworkDirection::Both {
        2usize
    } else {
        1usize
    };

    let x_all = input.as_f64_vec();
    let w_all = weight.as_f64_vec();
    let rw_all = recurrent_weight.as_f64_vec();
    let b_all = bias_opt.map(CpuNumeric::as_f64_vec);
    let rb_all = recurrent_bias_opt.map(CpuNumeric::as_f64_vec);
    let p_all = peephole_opt.map(CpuNumeric::as_f64_vec);
    let init_h = initial_hidden_opt
        .map(CpuNumeric::as_f64_vec)
        .unwrap_or_else(|| vec![0.0f64; num_dirs * batch * h_size]);
    let init_c = initial_cell_opt
        .map(CpuNumeric::as_f64_vec)
        .unwrap_or_else(|| vec![0.0f64; num_dirs * batch * h_size]);

    let w_dir_stride = 4 * h_size * input_size;
    let rw_dir_stride = 4 * h_size * h_size;
    let b_dir_stride = 4 * h_size;
    let p_dir_stride = 3 * h_size;
    let h_dir_stride = batch * h_size;

    let mut final_h = vec![0.0f32; num_dirs * batch * h_size];
    let mut final_c = vec![0.0f32; num_dirs * batch * h_size];
    let mut seq_out = if opts.return_sequence {
        vec![0.0f32; steps * num_dirs * batch * h_size]
    } else {
        Vec::new()
    };

    for d in 0..num_dirs {
        let reverse_dir = opts.direction == MlRecurrentNetworkDirection::Backward || d == 1;
        let mut h_cur: Vec<f32> = init_h[d * h_dir_stride..(d + 1) * h_dir_stride]
            .iter()
            .map(|&v| v as f32)
            .collect();
        let mut c_cur: Vec<f32> = init_c[d * h_dir_stride..(d + 1) * h_dir_stride]
            .iter()
            .map(|&v| v as f32)
            .collect();

        let cell_opts = LstmCellOptions {
            hidden_size: opts.hidden_size,
            has_bias: opts.has_bias,
            has_recurrent_bias: opts.has_recurrent_bias,
            has_peephole_weight: opts.has_peephole_weight,
            layout: opts.layout,
            activations: opts.activations,
        };
        let w_slice = CpuNumeric::F32(
            w_all[d * w_dir_stride..(d + 1) * w_dir_stride]
                .iter()
                .map(|&v| v as f32)
                .collect(),
        );
        let rw_slice = CpuNumeric::F32(
            rw_all[d * rw_dir_stride..(d + 1) * rw_dir_stride]
                .iter()
                .map(|&v| v as f32)
                .collect(),
        );
        let b_slice = b_all.as_ref().map(|v| {
            CpuNumeric::F32(
                v[d * b_dir_stride..(d + 1) * b_dir_stride]
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
            )
        });
        let rb_slice = rb_all.as_ref().map(|v| {
            CpuNumeric::F32(
                v[d * b_dir_stride..(d + 1) * b_dir_stride]
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
            )
        });
        let p_slice = p_all.as_ref().map(|v| {
            CpuNumeric::F32(
                v[d * p_dir_stride..(d + 1) * p_dir_stride]
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
            )
        });

        for s in 0..steps {
            let t = if reverse_dir { steps - 1 - s } else { s };
            let x_step = CpuNumeric::F32(
                x_all[t * batch * input_size..(t + 1) * batch * input_size]
                    .iter()
                    .map(|&v| v as f32)
                    .collect(),
            );
            let (hn, cn) = eval_lstm_cell(
                &x_step,
                &[batch as u32, input_size as u32],
                &w_slice,
                &rw_slice,
                &CpuNumeric::F32(h_cur),
                &CpuNumeric::F32(c_cur),
                b_slice.as_ref(),
                rb_slice.as_ref(),
                p_slice.as_ref(),
                &cell_opts,
                out_dt,
            );
            h_cur = hn.as_f32_vec();
            c_cur = cn.as_f32_vec();
            if opts.return_sequence {
                let dst_base = (t * num_dirs + d) * h_dir_stride;
                seq_out[dst_base..dst_base + h_dir_stride].copy_from_slice(&h_cur);
            }
        }
        final_h[d * h_dir_stride..(d + 1) * h_dir_stride].copy_from_slice(&h_cur);
        final_c[d * h_dir_stride..(d + 1) * h_dir_stride].copy_from_slice(&c_cur);
    }

    if opts.return_sequence {
        vec![
            CpuNumeric::F32(final_h),
            CpuNumeric::F32(final_c),
            CpuNumeric::F32(seq_out),
        ]
    } else {
        vec![CpuNumeric::F32(final_h), CpuNumeric::F32(final_c)]
    }
}
