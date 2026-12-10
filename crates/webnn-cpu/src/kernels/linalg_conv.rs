//! Safe `faer` / `gemm` batched MatMul, GEMM, Conv2d (`im2col`), ConvTranspose2d, and Pool2d kernels.

use crate::kernels::elementwise::apply_fused_activation_f32;
use crate::tensor_data::{
    CpuNumeric, broadcast_strides, compute_strides, flat_to_src_index, quantize_float_for_dtype,
    shape_elems,
};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use webnn_core::backend::BackendError;
use webnn_core::types::{
    Conv2dOptions, ConvTranspose2dOptions, FusedActivation, GemmOptions,
    MlConv2dFilterOperandLayout, MlConvTranspose2dFilterOperandLayout, MlInputOperandLayout,
    MlOperandDataType, Pool2dOptions,
};

#[inline]
fn sgemm_row_major(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], alpha: f32) {
    if m == 0 || k == 0 || n == 0 {
        c.fill(0.0);
        return;
    }
    let a_mat = MatRef::from_row_major_slice(a, m, k);
    let b_mat = MatRef::from_row_major_slice(b, k, n);
    let mut c_mat = MatMut::from_row_major_slice_mut(c, m, n);
    faer_matmul(
        c_mat.as_mut(),
        Accum::Replace,
        a_mat,
        b_mat,
        alpha,
        Par::Seq,
    );
}

pub fn eval_matmul(
    a: &CpuNumeric,
    a_shape: &[u32],
    b: &CpuNumeric,
    b_shape: &[u32],
    out_shape: &[u32],
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    let rank = out_shape.len();
    if rank < 2 || a_shape.len() < 2 || b_shape.len() < 2 {
        return Err(BackendError::Validation("matmul requires rank >= 2".into()));
    }
    let m = a_shape[a_shape.len() - 2] as usize;
    let k = a_shape[a_shape.len() - 1] as usize;
    let n = b_shape[b_shape.len() - 1] as usize;

    let batch_shape = &out_shape[..rank - 2];
    let batch_count = if batch_shape.is_empty() {
        1
    } else {
        shape_elems(batch_shape)
    };
    let a_batch_shape = &a_shape[..a_shape.len() - 2];
    let b_batch_shape = &b_shape[..b_shape.len() - 2];
    let batch_out_strides = compute_strides(batch_shape);
    let a_bstrides = broadcast_strides(a_batch_shape, batch_shape);
    let b_bstrides = broadcast_strides(b_batch_shape, batch_shape);

    if out_dt.is_integer() {
        let a_stride = m * k;
        let b_stride = k * n;
        let c_stride = m * n;
        match (a, b) {
            (CpuNumeric::I32(va), CpuNumeric::I32(vb)) => {
                let mut out = vec![0i32; batch_count * c_stride];
                for batch in 0..batch_count {
                    let ab = if batch_shape.is_empty() {
                        0
                    } else {
                        flat_to_src_index(batch, &batch_out_strides, &a_bstrides)
                    };
                    let bb = if batch_shape.is_empty() {
                        0
                    } else {
                        flat_to_src_index(batch, &batch_out_strides, &b_bstrides)
                    };
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc: i32 = 0;
                            for p in 0..k {
                                acc = acc.wrapping_add(
                                    va[ab * a_stride + i * k + p]
                                        .wrapping_mul(vb[bb * b_stride + p * n + j]),
                                );
                            }
                            out[batch * c_stride + i * n + j] = acc;
                        }
                    }
                }
                return Ok(CpuNumeric::I32(out));
            }
            (CpuNumeric::U32(va), CpuNumeric::U32(vb)) => {
                let mut out = vec![0u32; batch_count * c_stride];
                for batch in 0..batch_count {
                    let ab = if batch_shape.is_empty() {
                        0
                    } else {
                        flat_to_src_index(batch, &batch_out_strides, &a_bstrides)
                    };
                    let bb = if batch_shape.is_empty() {
                        0
                    } else {
                        flat_to_src_index(batch, &batch_out_strides, &b_bstrides)
                    };
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc: u32 = 0;
                            for p in 0..k {
                                acc = acc.wrapping_add(
                                    va[ab * a_stride + i * k + p]
                                        .wrapping_mul(vb[bb * b_stride + p * n + j]),
                                );
                            }
                            out[batch * c_stride + i * n + j] = acc;
                        }
                    }
                }
                return Ok(CpuNumeric::U32(out));
            }
            _ => {}
        }
    }

    let fa = a.as_f32_vec();
    let fb = b.as_f32_vec();
    let a_stride = m * k;
    let b_stride = k * n;
    let c_stride = m * n;
    let mut out = vec![0.0f32; batch_count * c_stride];

    for batch in 0..batch_count {
        let ab = if batch_shape.is_empty() {
            0
        } else {
            flat_to_src_index(batch, &batch_out_strides, &a_bstrides)
        };
        let bb = if batch_shape.is_empty() {
            0
        } else {
            flat_to_src_index(batch, &batch_out_strides, &b_bstrides)
        };
        let a_slice = &fa[ab * a_stride..(ab + 1) * a_stride];
        let b_slice = &fb[bb * b_stride..(bb + 1) * b_stride];
        let c_slice = &mut out[batch * c_stride..(batch + 1) * c_stride];
        sgemm_row_major(m, k, n, a_slice, b_slice, c_slice, 1.0);
    }

    for v in &mut out {
        *v = quantize_float_for_dtype(*v, out_dt);
    }
    Ok(CpuNumeric::F32(out))
}

fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
pub fn eval_gemm(
    a: &CpuNumeric,
    a_shape: &[u32],
    b: &CpuNumeric,
    b_shape: &[u32],
    c_opt: Option<(&CpuNumeric, &[u32])>,
    out_shape: &[u32],
    opts: &GemmOptions,
    out_dt: MlOperandDataType,
    activation: Option<FusedActivation>,
) -> Result<CpuNumeric, BackendError> {
    let fa_raw = a.as_f32_vec();
    let fb_raw = b.as_f32_vec();
    let (ar, ac) = (a_shape[0] as usize, a_shape[1] as usize);
    let (br, bc) = (b_shape[0] as usize, b_shape[1] as usize);

    let (m, k, fa) = if opts.a_transpose {
        (ac, ar, transpose_2d_f32(&fa_raw, ar, ac))
    } else {
        (ar, ac, fa_raw)
    };
    let (_k2, n, fb) = if opts.b_transpose {
        (bc, br, transpose_2d_f32(&fb_raw, br, bc))
    } else {
        (br, bc, fb_raw)
    };

    let mut out = vec![0.0f32; m * n];
    sgemm_row_major(m, k, n, &fa, &fb, &mut out, opts.alpha);

    if let Some((c_num, c_shape)) = c_opt {
        let fc = c_num.as_f32_vec();
        let out_strides = compute_strides(out_shape);
        let c_bstrides = broadcast_strides(c_shape, out_shape);
        for (i, val) in out.iter_mut().enumerate() {
            let ci = flat_to_src_index(i, &out_strides, &c_bstrides);
            *val += opts.beta * fc[ci];
        }
    }

    for v in &mut out {
        if let Some(act) = activation {
            *v = apply_fused_activation_f32(*v, act);
        }
        *v = quantize_float_for_dtype(*v, out_dt);
    }
    Ok(CpuNumeric::F32(out))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_fused_matmul_add(
    a: &CpuNumeric,
    a_shape: &[u32],
    b: &CpuNumeric,
    b_shape: &[u32],
    bias: &CpuNumeric,
    bias_shape: &[u32],
    out_shape: &[u32],
    out_dt: MlOperandDataType,
    activation: Option<FusedActivation>,
) -> Result<CpuNumeric, BackendError> {
    let mm = eval_matmul(
        a,
        a_shape,
        b,
        b_shape,
        out_shape,
        MlOperandDataType::Float32,
    )?;
    let mut vals = mm.as_f32_vec();
    let fb = bias.as_f32_vec();
    let out_strides = compute_strides(out_shape);
    let b_bstrides = broadcast_strides(bias_shape, out_shape);
    for (i, v) in vals.iter_mut().enumerate() {
        *v += fb[flat_to_src_index(i, &out_strides, &b_bstrides)];
        if let Some(act) = activation {
            *v = apply_fused_activation_f32(*v, act);
        }
        *v = quantize_float_for_dtype(*v, out_dt);
    }
    Ok(CpuNumeric::F32(vals))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_conv2d(
    input: &CpuNumeric,
    in_shape: &[u32],
    filter: &CpuNumeric,
    filter_shape: &[u32],
    bias_opt: Option<&CpuNumeric>,
    out_shape: &[u32],
    opts: &Conv2dOptions,
    out_dt: MlOperandDataType,
    activation: Option<FusedActivation>,
) -> Result<CpuNumeric, BackendError> {
    let fin = input.as_f32_vec();
    let ffilt = filter.as_f32_vec();
    let fbias = bias_opt.map(CpuNumeric::as_f32_vec);

    let (batch, in_c, in_h, in_w, out_h, out_w) = match opts.input_layout {
        MlInputOperandLayout::Nchw => (
            in_shape[0] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            in_shape[3] as usize,
            out_shape[2] as usize,
            out_shape[3] as usize,
        ),
        MlInputOperandLayout::Nhwc => (
            in_shape[0] as usize,
            in_shape[3] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            out_shape[1] as usize,
            out_shape[2] as usize,
        ),
    };

    let (out_c, in_c_per_group, kh, kw) = match opts.filter_layout {
        MlConv2dFilterOperandLayout::Oihw => (
            filter_shape[0] as usize,
            filter_shape[1] as usize,
            filter_shape[2] as usize,
            filter_shape[3] as usize,
        ),
        MlConv2dFilterOperandLayout::Hwio => (
            filter_shape[3] as usize,
            filter_shape[2] as usize,
            filter_shape[0] as usize,
            filter_shape[1] as usize,
        ),
        MlConv2dFilterOperandLayout::Ohwi => (
            filter_shape[0] as usize,
            filter_shape[3] as usize,
            filter_shape[1] as usize,
            filter_shape[2] as usize,
        ),
        MlConv2dFilterOperandLayout::Ihwo => (
            filter_shape[3] as usize,
            filter_shape[0] as usize,
            filter_shape[1] as usize,
            filter_shape[2] as usize,
        ),
    };

    // Pack filter into [out_c, in_c_per_group * kh * kw]
    let k_dim = in_c_per_group * kh * kw;
    let mut w_oik = vec![0.0f32; out_c * k_dim];
    for oc in 0..out_c {
        for ic in 0..in_c_per_group {
            for r in 0..kh {
                for s in 0..kw {
                    let src_idx = match opts.filter_layout {
                        MlConv2dFilterOperandLayout::Oihw => {
                            ((oc * in_c_per_group + ic) * kh + r) * kw + s
                        }
                        MlConv2dFilterOperandLayout::Hwio => {
                            ((r * kw + s) * in_c_per_group + ic) * out_c + oc
                        }
                        MlConv2dFilterOperandLayout::Ohwi => {
                            ((oc * kh + r) * kw + s) * in_c_per_group + ic
                        }
                        MlConv2dFilterOperandLayout::Ihwo => ((ic * kh + r) * kw + s) * out_c + oc,
                    };
                    w_oik[oc * k_dim + (ic * kh + r) * kw + s] = ffilt[src_idx];
                }
            }
        }
    }

    let groups = opts.groups as usize;
    let out_c_per_group = out_c / groups;
    let pad_top = opts.padding[0] as isize;
    let pad_left = opts.padding[2] as isize;
    let stride_h = opts.strides[0] as usize;
    let stride_w = opts.strides[1] as usize;
    let dil_h = opts.dilations[0] as usize;
    let dil_w = opts.dilations[1] as usize;
    let spatial_out = out_h * out_w;

    let mut out = vec![0.0f32; batch * out_c * spatial_out];
    let mut col_buf = vec![0.0f32; k_dim * spatial_out];
    let mut group_out = vec![0.0f32; out_c_per_group * spatial_out];

    for b in 0..batch {
        for g in 0..groups {
            let ic_base = g * in_c_per_group;
            let oc_base = g * out_c_per_group;

            // im2col: [k_dim, out_h * out_w]
            for ic_local in 0..in_c_per_group {
                let ic = ic_base + ic_local;
                for r in 0..kh {
                    for s in 0..kw {
                        let col_row = (ic_local * kh + r) * kw + s;
                        let row_off = col_row * spatial_out;
                        for oh in 0..out_h {
                            let ih = (oh * stride_h) as isize - pad_top + (r * dil_h) as isize;
                            for ow in 0..out_w {
                                let iw = (ow * stride_w) as isize - pad_left + (s * dil_w) as isize;
                                let v = if ih >= 0
                                    && ih < in_h as isize
                                    && iw >= 0
                                    && iw < in_w as isize
                                {
                                    let ih = ih as usize;
                                    let iw = iw as usize;
                                    let idx = match opts.input_layout {
                                        MlInputOperandLayout::Nchw => {
                                            ((b * in_c + ic) * in_h + ih) * in_w + iw
                                        }
                                        MlInputOperandLayout::Nhwc => {
                                            ((b * in_h + ih) * in_w + iw) * in_c + ic
                                        }
                                    };
                                    fin[idx]
                                } else {
                                    0.0
                                };
                                col_buf[row_off + oh * out_w + ow] = v;
                            }
                        }
                    }
                }
            }

            // group_out [out_c_per_group, spatial_out] = W_group * col_buf
            let w_group = &w_oik[oc_base * k_dim..(oc_base + out_c_per_group) * k_dim];
            sgemm_row_major(
                out_c_per_group,
                k_dim,
                spatial_out,
                w_group,
                &col_buf,
                &mut group_out,
                1.0,
            );

            for oc_local in 0..out_c_per_group {
                let oc = oc_base + oc_local;
                let bias_val = fbias.as_ref().map_or(0.0, |fb| fb[oc]);
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut v = group_out[oc_local * spatial_out + oh * out_w + ow] + bias_val;
                        if let Some(act) = activation {
                            v = apply_fused_activation_f32(v, act);
                        }
                        v = quantize_float_for_dtype(v, out_dt);
                        let dst_idx = match opts.input_layout {
                            MlInputOperandLayout::Nchw => {
                                ((b * out_c + oc) * out_h + oh) * out_w + ow
                            }
                            MlInputOperandLayout::Nhwc => {
                                ((b * out_h + oh) * out_w + ow) * out_c + oc
                            }
                        };
                        out[dst_idx] = v;
                    }
                }
            }
        }
    }

    Ok(CpuNumeric::F32(out))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_conv_transpose2d(
    input: &CpuNumeric,
    in_shape: &[u32],
    filter: &CpuNumeric,
    filter_shape: &[u32],
    bias_opt: Option<&CpuNumeric>,
    out_shape: &[u32],
    opts: &ConvTranspose2dOptions,
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    let fin = input.as_f32_vec();
    let ffilt = filter.as_f32_vec();
    let fbias = bias_opt.map(CpuNumeric::as_f32_vec);

    let (batch, in_c, in_h, in_w, out_c, out_h, out_w) = match opts.input_layout {
        MlInputOperandLayout::Nchw => (
            in_shape[0] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            in_shape[3] as usize,
            out_shape[1] as usize,
            out_shape[2] as usize,
            out_shape[3] as usize,
        ),
        MlInputOperandLayout::Nhwc => (
            in_shape[0] as usize,
            in_shape[3] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            out_shape[3] as usize,
            out_shape[1] as usize,
            out_shape[2] as usize,
        ),
    };

    let (out_c_per_group, kh, kw) = match opts.filter_layout {
        MlConvTranspose2dFilterOperandLayout::Iohw => (
            filter_shape[1] as usize,
            filter_shape[2] as usize,
            filter_shape[3] as usize,
        ),
        MlConvTranspose2dFilterOperandLayout::Hwoi => (
            filter_shape[2] as usize,
            filter_shape[0] as usize,
            filter_shape[1] as usize,
        ),
        MlConvTranspose2dFilterOperandLayout::Ohwi => (
            filter_shape[0] as usize / opts.groups as usize,
            filter_shape[1] as usize,
            filter_shape[2] as usize,
        ),
    };

    let groups = opts.groups as usize;
    let in_c_per_group = in_c / groups;
    let pad_top = opts.padding[0] as isize;
    let pad_left = opts.padding[2] as isize;
    let stride_h = opts.strides[0] as isize;
    let stride_w = opts.strides[1] as isize;
    let dil_h = opts.dilations[0] as isize;
    let dil_w = opts.dilations[1] as isize;

    let mut out = vec![0.0f32; batch * out_c * out_h * out_w];

    for b in 0..batch {
        for g in 0..groups {
            let ic_base = g * in_c_per_group;
            let oc_base = g * out_c_per_group;
            for ic_local in 0..in_c_per_group {
                let ic = ic_base + ic_local;
                for ih in 0..in_h {
                    for iw in 0..in_w {
                        let in_idx = match opts.input_layout {
                            MlInputOperandLayout::Nchw => ((b * in_c + ic) * in_h + ih) * in_w + iw,
                            MlInputOperandLayout::Nhwc => ((b * in_h + ih) * in_w + iw) * in_c + ic,
                        };
                        let x = fin[in_idx];
                        for oc_local in 0..out_c_per_group {
                            let oc = oc_base + oc_local;
                            for r in 0..kh {
                                let oh = (ih as isize) * stride_h - pad_top + (r as isize) * dil_h;
                                if oh < 0 || oh >= out_h as isize {
                                    continue;
                                }
                                for s in 0..kw {
                                    let ow =
                                        (iw as isize) * stride_w - pad_left + (s as isize) * dil_w;
                                    if ow < 0 || ow >= out_w as isize {
                                        continue;
                                    }
                                    let filt_idx = match opts.filter_layout {
                                        MlConvTranspose2dFilterOperandLayout::Iohw => {
                                            ((ic * out_c_per_group + oc_local) * kh + r) * kw + s
                                        }
                                        MlConvTranspose2dFilterOperandLayout::Hwoi => {
                                            ((r * kw + s) * out_c_per_group + oc_local) * in_c + ic
                                        }
                                        MlConvTranspose2dFilterOperandLayout::Ohwi => {
                                            ((oc * kh + r) * kw + s) * in_c_per_group + ic_local
                                        }
                                    };
                                    let dst_idx = match opts.input_layout {
                                        MlInputOperandLayout::Nchw => {
                                            ((b * out_c + oc) * out_h + oh as usize) * out_w
                                                + ow as usize
                                        }
                                        MlInputOperandLayout::Nhwc => {
                                            ((b * out_h + oh as usize) * out_w + ow as usize)
                                                * out_c
                                                + oc
                                        }
                                    };
                                    out[dst_idx] += x * ffilt[filt_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(fb) = fbias {
        for b in 0..batch {
            for (oc, &bv) in fb.iter().enumerate().take(out_c) {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let dst_idx = match opts.input_layout {
                            MlInputOperandLayout::Nchw => {
                                ((b * out_c + oc) * out_h + oh) * out_w + ow
                            }
                            MlInputOperandLayout::Nhwc => {
                                ((b * out_h + oh) * out_w + ow) * out_c + oc
                            }
                        };
                        out[dst_idx] += bv;
                    }
                }
            }
        }
    }

    for v in &mut out {
        *v = quantize_float_for_dtype(*v, out_dt);
    }
    Ok(CpuNumeric::F32(out))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolKind {
    Average,
    L2,
    Max,
}

pub fn eval_pool2d(
    kind: PoolKind,
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &Pool2dOptions,
    out_dt: MlOperandDataType,
) -> Result<CpuNumeric, BackendError> {
    let (batch, c, in_h, in_w, out_h, out_w) = match opts.layout {
        MlInputOperandLayout::Nchw => (
            in_shape[0] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            in_shape[3] as usize,
            out_shape[2] as usize,
            out_shape[3] as usize,
        ),
        MlInputOperandLayout::Nhwc => (
            in_shape[0] as usize,
            in_shape[3] as usize,
            in_shape[1] as usize,
            in_shape[2] as usize,
            out_shape[1] as usize,
            out_shape[2] as usize,
        ),
    };
    let (wh, ww) = opts
        .window_dimensions
        .map_or((in_h, in_w), |[h, w]| (h as usize, w as usize));
    let pad_top = opts.padding[0] as isize;
    let pad_left = opts.padding[2] as isize;
    let stride_h = opts.strides[0] as usize;
    let stride_w = opts.strides[1] as usize;
    let dil_h = opts.dilations[0] as usize;
    let dil_w = opts.dilations[1] as usize;

    // Exact integer MaxPool2d for Int8 / Uint8 / Int32 / Uint32 / Int64 / Uint64
    if kind == PoolKind::Max && out_dt.is_integer() {
        let vals = input.as_i64_vec();
        let mut out_i64 = vec![0i64; batch * c * out_h * out_w];
        for b in 0..batch {
            for ch in 0..c {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut best: Option<i64> = None;
                        for r in 0..wh {
                            let ih = (oh * stride_h) as isize - pad_top + (r * dil_h) as isize;
                            if ih < 0 || ih >= in_h as isize {
                                continue;
                            }
                            for s in 0..ww {
                                let iw = (ow * stride_w) as isize - pad_left + (s * dil_w) as isize;
                                if iw < 0 || iw >= in_w as isize {
                                    continue;
                                }
                                let idx = match opts.layout {
                                    MlInputOperandLayout::Nchw => {
                                        ((b * c + ch) * in_h + ih as usize) * in_w + iw as usize
                                    }
                                    MlInputOperandLayout::Nhwc => {
                                        ((b * in_h + ih as usize) * in_w + iw as usize) * c + ch
                                    }
                                };
                                let v = vals[idx];
                                best = Some(best.map_or(v, |cur| cur.max(v)));
                            }
                        }
                        let dst_idx = match opts.layout {
                            MlInputOperandLayout::Nchw => ((b * c + ch) * out_h + oh) * out_w + ow,
                            MlInputOperandLayout::Nhwc => ((b * out_h + oh) * out_w + ow) * c + ch,
                        };
                        out_i64[dst_idx] = best.unwrap_or(0);
                    }
                }
            }
        }
        return Ok(match out_dt {
            MlOperandDataType::Int32 => {
                CpuNumeric::I32(out_i64.into_iter().map(|v| v as i32).collect())
            }
            MlOperandDataType::Uint32 => {
                CpuNumeric::U32(out_i64.into_iter().map(|v| v as u32).collect())
            }
            MlOperandDataType::Int64 => CpuNumeric::I64(out_i64),
            MlOperandDataType::Uint64 => {
                CpuNumeric::U64(out_i64.into_iter().map(|v| v as u64).collect())
            }
            MlOperandDataType::Int8 => {
                CpuNumeric::I8(out_i64.into_iter().map(|v| v as i8).collect())
            }
            _ => CpuNumeric::U8(out_i64.into_iter().map(|v| v as u8).collect()),
        });
    }

    let fin = input.as_f32_vec();
    let mut out = vec![0.0f32; batch * c * out_h * out_w];
    for b in 0..batch {
        for ch in 0..c {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = 0.0f64;
                    let mut max_v = f32::NEG_INFINITY;
                    let mut saw_nan = false;
                    let mut count = 0usize;
                    for r in 0..wh {
                        let ih = (oh * stride_h) as isize - pad_top + (r * dil_h) as isize;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for s in 0..ww {
                            let iw = (ow * stride_w) as isize - pad_left + (s * dil_w) as isize;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let idx = match opts.layout {
                                MlInputOperandLayout::Nchw => {
                                    ((b * c + ch) * in_h + ih as usize) * in_w + iw as usize
                                }
                                MlInputOperandLayout::Nhwc => {
                                    ((b * in_h + ih as usize) * in_w + iw as usize) * c + ch
                                }
                            };
                            let v = fin[idx];
                            count += 1;
                            match kind {
                                PoolKind::Average => sum += v as f64,
                                PoolKind::L2 => sum += (v as f64) * (v as f64),
                                PoolKind::Max => {
                                    if v.is_nan() {
                                        saw_nan = true;
                                    } else if v > max_v {
                                        max_v = v;
                                    }
                                }
                            }
                        }
                    }
                    let y = match kind {
                        PoolKind::Average => {
                            if count == 0 {
                                0.0
                            } else {
                                (sum / count as f64) as f32
                            }
                        }
                        PoolKind::L2 => {
                            if count == 0 {
                                0.0
                            } else {
                                sum.sqrt() as f32
                            }
                        }
                        PoolKind::Max => {
                            if saw_nan {
                                f32::NAN
                            } else if count == 0 {
                                0.0
                            } else {
                                max_v
                            }
                        }
                    };
                    let dst_idx = match opts.layout {
                        MlInputOperandLayout::Nchw => ((b * c + ch) * out_h + oh) * out_w + ow,
                        MlInputOperandLayout::Nhwc => ((b * out_h + oh) * out_w + ow) * c + ch,
                    };
                    out[dst_idx] = quantize_float_for_dtype(y, out_dt);
                }
            }
        }
    }
    Ok(CpuNumeric::F32(out))
}
