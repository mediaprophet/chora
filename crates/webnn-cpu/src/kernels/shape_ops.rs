//! Shape, indexing, padding, slicing, splitting, tiling, transpose, and triangular kernels.

use crate::tensor_data::{
    CpuNumeric, broadcast_strides, compute_strides, flat_to_src_index, quantize_float_for_dtype,
    shape_elems,
};
use webnn_core::types::{
    GatherOptions, MlOperandDataType, MlPaddingMode, PadOptions, ReverseOptions, ScatterOptions,
    SliceOptions, SplitOptions, TransposeOptions, TriangularOptions,
};

#[derive(Clone, Copy)]
enum ScalarVal {
    F32(f32),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    I8(i8),
    U8(u8),
}

struct NumericBuf {
    kind: CpuNumeric,
}

impl NumericBuf {
    fn from_template(template: &CpuNumeric, len: usize) -> Self {
        let kind = match template {
            CpuNumeric::F32(_) => CpuNumeric::F32(vec![0.0; len]),
            CpuNumeric::I32(_) => CpuNumeric::I32(vec![0; len]),
            CpuNumeric::U32(_) => CpuNumeric::U32(vec![0; len]),
            CpuNumeric::I64(_) => CpuNumeric::I64(vec![0; len]),
            CpuNumeric::U64(_) => CpuNumeric::U64(vec![0; len]),
            CpuNumeric::I8(_) => CpuNumeric::I8(vec![0; len]),
            CpuNumeric::U8(_) => CpuNumeric::U8(vec![0; len]),
        };
        Self { kind }
    }

    #[inline]
    fn get(src: &CpuNumeric, idx: usize) -> ScalarVal {
        match src {
            CpuNumeric::F32(v) => ScalarVal::F32(v[idx]),
            CpuNumeric::I32(v) => ScalarVal::I32(v[idx]),
            CpuNumeric::U32(v) => ScalarVal::U32(v[idx]),
            CpuNumeric::I64(v) => ScalarVal::I64(v[idx]),
            CpuNumeric::U64(v) => ScalarVal::U64(v[idx]),
            CpuNumeric::I8(v) => ScalarVal::I8(v[idx]),
            CpuNumeric::U8(v) => ScalarVal::U8(v[idx]),
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: ScalarVal) {
        match (&mut self.kind, val) {
            (CpuNumeric::F32(v), ScalarVal::F32(x)) => v[idx] = x,
            (CpuNumeric::I32(v), ScalarVal::I32(x)) => v[idx] = x,
            (CpuNumeric::U32(v), ScalarVal::U32(x)) => v[idx] = x,
            (CpuNumeric::I64(v), ScalarVal::I64(x)) => v[idx] = x,
            (CpuNumeric::U64(v), ScalarVal::U64(x)) => v[idx] = x,
            (CpuNumeric::I8(v), ScalarVal::I8(x)) => v[idx] = x,
            (CpuNumeric::U8(v), ScalarVal::U8(x)) => v[idx] = x,
            _ => {}
        }
    }

    fn set_zero(&mut self, idx: usize) {
        match &mut self.kind {
            CpuNumeric::F32(v) => v[idx] = 0.0,
            CpuNumeric::I32(v) => v[idx] = 0,
            CpuNumeric::U32(v) => v[idx] = 0,
            CpuNumeric::I64(v) => v[idx] = 0,
            CpuNumeric::U64(v) => v[idx] = 0,
            CpuNumeric::I8(v) => v[idx] = 0,
            CpuNumeric::U8(v) => v[idx] = 0,
        }
    }

    fn set_pad_const(&mut self, idx: usize, val: f64, out_dt: MlOperandDataType) {
        match &mut self.kind {
            CpuNumeric::F32(v) => v[idx] = quantize_float_for_dtype(val as f32, out_dt),
            CpuNumeric::I32(v) => v[idx] = val as i32,
            CpuNumeric::U32(v) => v[idx] = val as u32,
            CpuNumeric::I64(v) => v[idx] = val as i64,
            CpuNumeric::U64(v) => v[idx] = val as u64,
            CpuNumeric::I8(v) => v[idx] = val as i8,
            CpuNumeric::U8(v) => v[idx] = val as u8,
        }
    }
}

#[inline]
fn clamp_index(idx: i64, dim: usize) -> usize {
    if dim == 0 {
        0
    } else if idx < 0 {
        (idx + dim as i64).clamp(0, dim as i64 - 1) as usize
    } else {
        (idx as usize).min(dim - 1)
    }
}

pub fn eval_expand(input: &CpuNumeric, in_shape: &[u32], out_shape: &[u32]) -> CpuNumeric {
    let n = shape_elems(out_shape);
    let out_strides = compute_strides(out_shape);
    let bstrides = broadcast_strides(in_shape, out_shape);
    let mut out = NumericBuf::from_template(input, n);
    for i in 0..n {
        let s = flat_to_src_index(i, &out_strides, &bstrides);
        out.set(i, NumericBuf::get(input, s));
    }
    out.kind
}

pub fn eval_concat(inputs: &[(&CpuNumeric, &[u32])], axis: u32, out_shape: &[u32]) -> CpuNumeric {
    let n = shape_elems(out_shape);
    let mut out = NumericBuf::from_template(inputs[0].0, n);
    let ax = axis as usize;
    let out_strides = compute_strides(out_shape);
    let ax_stride = out_strides[ax];
    let outer: usize = out_shape[..ax]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let out_ax_len = out_shape[ax] as usize;

    let mut ax_offset = 0usize;
    for (inp, in_shape) in inputs {
        let in_ax_len = in_shape[ax] as usize;
        let chunk = in_ax_len * ax_stride;
        for o in 0..outer {
            let src_base = o * chunk;
            let dst_base = o * out_ax_len * ax_stride + ax_offset * ax_stride;
            for k in 0..chunk {
                out.set(dst_base + k, NumericBuf::get(inp, src_base + k));
            }
        }
        ax_offset += in_ax_len;
    }
    out.kind
}

pub fn eval_gather(
    input: &CpuNumeric,
    in_shape: &[u32],
    indices: &CpuNumeric,
    idx_shape: &[u32],
    out_shape: &[u32],
    opts: &GatherOptions,
) -> CpuNumeric {
    let ax = opts.axis as usize;
    let ax_dim = in_shape[ax] as usize;
    let idx_vals = indices.as_i64_vec();
    let idx_elems = shape_elems(idx_shape);
    let out_elems = shape_elems(out_shape);

    let outer: usize = in_shape[..ax]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let inner: usize = in_shape[ax + 1..]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);

    let mut out = NumericBuf::from_template(input, out_elems);
    for o in 0..outer {
        for (ii, &raw_idx) in idx_vals.iter().enumerate().take(idx_elems) {
            let k = clamp_index(raw_idx, ax_dim);
            let src_base = (o * ax_dim + k) * inner;
            let dst_base = (o * idx_elems + ii) * inner;
            for j in 0..inner {
                out.set(dst_base + j, NumericBuf::get(input, src_base + j));
            }
        }
    }
    out.kind
}

pub fn eval_gather_elements(
    input: &CpuNumeric,
    in_shape: &[u32],
    indices: &CpuNumeric,
    out_shape: &[u32],
    opts: &GatherOptions,
) -> CpuNumeric {
    let ax = opts.axis as usize;
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let out_elems = shape_elems(out_shape);
    let idx_vals = indices.as_i64_vec();

    let mut out = NumericBuf::from_template(input, out_elems);
    let mut coords = vec![0usize; rank];

    for (flat, &raw_idx) in idx_vals.iter().enumerate().take(out_elems) {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / out_strides[d];
            rem %= out_strides[d];
        }
        let k = clamp_index(raw_idx, in_shape[ax] as usize);
        let mut src_idx = 0usize;
        for d in 0..rank {
            let c = if d == ax { k } else { coords[d] };
            src_idx += c * in_strides[d];
        }
        out.set(flat, NumericBuf::get(input, src_idx));
    }
    out.kind
}

pub fn eval_gather_nd(
    input: &CpuNumeric,
    in_shape: &[u32],
    indices: &CpuNumeric,
    idx_shape: &[u32],
    out_shape: &[u32],
) -> CpuNumeric {
    let k_dims = *idx_shape.last().unwrap_or(&0) as usize;
    let idx_vals = indices.as_i64_vec();
    let in_strides = compute_strides(in_shape);
    let out_elems = shape_elems(out_shape);

    let num_slices: usize = idx_shape[..idx_shape.len().saturating_sub(1)]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let slice_elems: usize = in_shape[k_dims..]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);

    let mut out = NumericBuf::from_template(input, out_elems);
    for s in 0..num_slices {
        let mut src_base = 0usize;
        for d in 0..k_dims {
            let coord = clamp_index(idx_vals[s * k_dims + d], in_shape[d] as usize);
            src_base += coord * in_strides[d];
        }
        let dst_base = s * slice_elems;
        for j in 0..slice_elems {
            out.set(dst_base + j, NumericBuf::get(input, src_base + j));
        }
    }
    out.kind
}

pub fn eval_pad(
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &PadOptions,
    out_dt: MlOperandDataType,
) -> CpuNumeric {
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let out_elems = shape_elems(out_shape);

    let mut out = NumericBuf::from_template(input, out_elems);
    let mut coords = vec![0usize; rank];

    for flat in 0..out_elems {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / out_strides[d];
            rem %= out_strides[d];
        }

        let mut in_bounds = true;
        let mut src_idx = 0usize;
        for d in 0..rank {
            let beg = opts.beginning_padding[d] as isize;
            let dim = in_shape[d] as isize;
            let c = coords[d] as isize - beg;
            let mapped = match opts.mode {
                MlPaddingMode::Constant => {
                    if c < 0 || c >= dim {
                        in_bounds = false;
                        break;
                    }
                    c as usize
                }
                MlPaddingMode::Edge => c.clamp(0, dim - 1) as usize,
                MlPaddingMode::Reflection => {
                    if dim <= 1 {
                        0
                    } else if c < 0 {
                        (-c) as usize
                    } else if c >= dim {
                        (2 * dim - 2 - c) as usize
                    } else {
                        c as usize
                    }
                }
                MlPaddingMode::Symmetric => {
                    if c < 0 {
                        (-c - 1).clamp(0, dim - 1) as usize
                    } else if c >= dim {
                        (2 * dim - 1 - c).clamp(0, dim - 1) as usize
                    } else {
                        c as usize
                    }
                }
            };
            src_idx += mapped * in_strides[d];
        }
        if in_bounds {
            out.set(flat, NumericBuf::get(input, src_idx));
        } else {
            out.set_pad_const(flat, opts.value, out_dt);
        }
    }
    out.kind
}

pub fn eval_reverse(input: &CpuNumeric, in_shape: &[u32], opts: &ReverseOptions) -> CpuNumeric {
    let rank = in_shape.len();
    let strides = compute_strides(in_shape);
    let elems = shape_elems(in_shape);
    let mut rev_mask = vec![false; rank];
    for &ax in &opts.axes {
        if (ax as usize) < rank {
            rev_mask[ax as usize] = true;
        }
    }

    let mut out = NumericBuf::from_template(input, elems);
    let mut coords = vec![0usize; rank];
    for flat in 0..elems {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / strides[d];
            rem %= strides[d];
        }
        let mut src_idx = 0usize;
        for d in 0..rank {
            let c = if rev_mask[d] {
                in_shape[d] as usize - 1 - coords[d]
            } else {
                coords[d]
            };
            src_idx += c * strides[d];
        }
        out.set(flat, NumericBuf::get(input, src_idx));
    }
    out.kind
}

pub fn eval_scatter_elements(
    input: &CpuNumeric,
    in_shape: &[u32],
    indices: &CpuNumeric,
    idx_shape: &[u32],
    updates: &CpuNumeric,
    opts: &ScatterOptions,
) -> CpuNumeric {
    let rank = in_shape.len();
    let ax = opts.axis as usize;
    let in_strides = compute_strides(in_shape);
    let idx_strides = compute_strides(idx_shape);
    let in_elems = shape_elems(in_shape);
    let upd_elems = shape_elems(idx_shape);
    let idx_vals = indices.as_i64_vec();

    let mut out = NumericBuf::from_template(input, in_elems);
    for i in 0..in_elems {
        out.set(i, NumericBuf::get(input, i));
    }

    let mut coords = vec![0usize; rank];
    for (flat, &raw_idx) in idx_vals.iter().enumerate().take(upd_elems) {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / idx_strides[d];
            rem %= idx_strides[d];
        }
        let target_ax = clamp_index(raw_idx, in_shape[ax] as usize);
        let mut dst_idx = 0usize;
        for d in 0..rank {
            let c = if d == ax { target_ax } else { coords[d] };
            dst_idx += c * in_strides[d];
        }
        out.set(dst_idx, NumericBuf::get(updates, flat));
    }
    out.kind
}

pub fn eval_scatter_nd(
    input: &CpuNumeric,
    in_shape: &[u32],
    indices: &CpuNumeric,
    idx_shape: &[u32],
    updates: &CpuNumeric,
) -> CpuNumeric {
    let in_elems = shape_elems(in_shape);
    let in_strides = compute_strides(in_shape);
    let k_dims = *idx_shape.last().unwrap_or(&0) as usize;
    let idx_vals = indices.as_i64_vec();
    let num_slices: usize = idx_shape[..idx_shape.len().saturating_sub(1)]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let slice_elems: usize = in_shape[k_dims..]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);

    let mut out = NumericBuf::from_template(input, in_elems);
    for i in 0..in_elems {
        out.set(i, NumericBuf::get(input, i));
    }

    for s in 0..num_slices {
        let mut dst_base = 0usize;
        for d in 0..k_dims {
            let c = clamp_index(idx_vals[s * k_dims + d], in_shape[d] as usize);
            dst_base += c * in_strides[d];
        }
        let src_base = s * slice_elems;
        for j in 0..slice_elems {
            out.set(dst_base + j, NumericBuf::get(updates, src_base + j));
        }
    }
    out.kind
}

pub fn eval_slice(
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &SliceOptions,
) -> CpuNumeric {
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let out_elems = shape_elems(out_shape);

    let mut out = NumericBuf::from_template(input, out_elems);
    let mut coords = vec![0usize; rank];
    for flat in 0..out_elems {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / out_strides[d];
            rem %= out_strides[d];
        }
        let mut src_idx = 0usize;
        for d in 0..rank {
            let stride = opts.strides.get(d).copied().unwrap_or(1) as usize;
            let c = opts.starts[d] as usize + coords[d] * stride;
            src_idx += c * in_strides[d];
        }
        out.set(flat, NumericBuf::get(input, src_idx));
    }
    out.kind
}

pub fn eval_split(
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shapes: &[Vec<u32>],
    opts: &SplitOptions,
) -> Vec<CpuNumeric> {
    let ax = opts.axis as usize;
    let in_strides = compute_strides(in_shape);
    let ax_stride = in_strides[ax];
    let in_ax_len = in_shape[ax] as usize;
    let outer: usize = in_shape[..ax]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);

    let mut results = Vec::with_capacity(out_shapes.len());
    let mut ax_offset = 0usize;
    for out_shape in out_shapes {
        let sub_ax_len = out_shape[ax] as usize;
        let out_elems = shape_elems(out_shape);
        let chunk = sub_ax_len * ax_stride;
        let mut buf = NumericBuf::from_template(input, out_elems);
        for o in 0..outer {
            let src_base = o * in_ax_len * ax_stride + ax_offset * ax_stride;
            let dst_base = o * chunk;
            for k in 0..chunk {
                buf.set(dst_base + k, NumericBuf::get(input, src_base + k));
            }
        }
        ax_offset += sub_ax_len;
        results.push(buf.kind);
    }
    results
}

pub fn eval_tile(input: &CpuNumeric, in_shape: &[u32], out_shape: &[u32]) -> CpuNumeric {
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let out_elems = shape_elems(out_shape);

    let mut out = NumericBuf::from_template(input, out_elems);
    for flat in 0..out_elems {
        let mut rem = flat;
        let mut src_idx = 0usize;
        for d in 0..rank {
            let c = rem / out_strides[d];
            rem %= out_strides[d];
            src_idx += (c % in_shape[d] as usize) * in_strides[d];
        }
        out.set(flat, NumericBuf::get(input, src_idx));
    }
    out.kind
}

pub fn eval_transpose(
    input: &CpuNumeric,
    in_shape: &[u32],
    out_shape: &[u32],
    opts: &TransposeOptions,
) -> CpuNumeric {
    let rank = in_shape.len();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(out_shape);
    let elems = shape_elems(out_shape);
    let perm: Vec<usize> = if opts.permutation.is_empty() {
        (0..rank).rev().collect()
    } else {
        opts.permutation.iter().map(|&p| p as usize).collect()
    };

    let mut out = NumericBuf::from_template(input, elems);
    for flat in 0..elems {
        let mut rem = flat;
        let mut src_idx = 0usize;
        for d in 0..rank {
            let c = rem / out_strides[d];
            rem %= out_strides[d];
            src_idx += c * in_strides[perm[d]];
        }
        out.set(flat, NumericBuf::get(input, src_idx));
    }
    out.kind
}

pub fn eval_triangular(
    input: &CpuNumeric,
    in_shape: &[u32],
    opts: &TriangularOptions,
) -> CpuNumeric {
    let rank = in_shape.len();
    let rows = in_shape[rank - 2] as usize;
    let cols = in_shape[rank - 1] as usize;
    let mat_size = rows * cols;
    let elems = shape_elems(in_shape);
    let batches = elems / mat_size;

    let mut out = NumericBuf::from_template(input, elems);
    for b in 0..batches {
        let base = b * mat_size;
        for r in 0..rows {
            for c in 0..cols {
                let idx = base + r * cols + c;
                let keep = if opts.upper {
                    (c as isize) - (r as isize) >= opts.diagonal as isize
                } else {
                    (c as isize) - (r as isize) <= opts.diagonal as isize
                };
                if keep {
                    out.set(idx, NumericBuf::get(input, idx));
                } else {
                    out.set_zero(idx);
                }
            }
        }
    }
    out.kind
}
