//! Static shape inference, broadcasting, and overflow-checked layout validation for W3C WebNN.

use crate::types::{
    ArgMinMaxOptions, BatchNormalizationOptions, Conv2dOptions, ConvTranspose2dOptions,
    CumulativeSumOptions, GatherOptions, GemmOptions, GruCellOptions, GruOptions,
    InstanceNormalizationOptions, LayerNormalizationOptions, LstmCellOptions, LstmOptions,
    MlConv2dFilterOperandLayout, MlConvTranspose2dFilterOperandLayout, MlInputOperandLayout,
    MlOperandDataType, MlOperandDescriptor, MlRecurrentNetworkDirection, PadOptions, Pool2dOptions,
    ReduceOptions, Resample2dOptions, ReverseOptions, ScatterOptions, SliceOptions, SplitOptions,
    TransposeOptions, TriangularOptions,
};
use thiserror::Error;

/// Validation error raised during operand construction, shape inference, or graph build.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("TypeError: {0}")]
    TypeError(String),
    #[error("DataError: {0}")]
    DataError(String),
    #[error("InvalidStateError: {0}")]
    InvalidStateError(String),
}

/// Checked element count (`<= i32::MAX` per W3C WebNN valid dimension product).
pub fn checked_element_count(shape: &[u32]) -> Result<usize, ValidationError> {
    let mut acc: usize = 1;
    for &dim in shape {
        if dim == 0 {
            return Err(ValidationError::TypeError(
                "dimension size must be greater than 0".to_string(),
            ));
        }
        acc = acc.checked_mul(dim as usize).ok_or_else(|| {
            ValidationError::TypeError("tensor element count overflows usize".to_string())
        })?;
        if acc > i32::MAX as usize {
            return Err(ValidationError::TypeError(format!(
                "tensor element count {acc} exceeds i32::MAX"
            )));
        }
    }
    Ok(acc)
}

/// Checked byte length for a descriptor against `max_tensor_byte_length`.
pub fn validate_descriptor_size(
    desc: &MlOperandDescriptor,
    max_tensor_byte_length: u64,
) -> Result<usize, ValidationError> {
    let count = checked_element_count(&desc.shape)?;
    let byte_len = desc
        .data_type
        .byte_len_for_elements(count)
        .ok_or_else(|| ValidationError::TypeError("tensor byte length overflow".to_string()))?;
    if byte_len as u64 > max_tensor_byte_length {
        return Err(ValidationError::TypeError(format!(
            "tensor byte length {byte_len} exceeds maxTensorByteLength {max_tensor_byte_length}"
        )));
    }
    Ok(byte_len)
}

/// Bidirectional NumPy-style shape broadcasting.
pub fn broadcast_shapes(a: &[u32], b: &[u32]) -> Result<Vec<u32>, ValidationError> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da == db {
            out.push(da);
        } else if da == 1 {
            out.push(db);
        } else if db == 1 {
            out.push(da);
        } else {
            return Err(ValidationError::TypeError(format!(
                "shapes {a:?} and {b:?} are not broadcastable"
            )));
        }
    }
    Ok(out)
}

/// Unidirectional broadcast check: `source` must be broadcastable into `target`.
pub fn is_unidirectional_broadcastable(source: &[u32], target: &[u32]) -> bool {
    if source.len() > target.len() {
        return false;
    }
    let offset = target.len() - source.len();
    for (i, &ds) in source.iter().enumerate() {
        let dt = target[offset + i];
        if ds != dt && ds != 1 {
            return false;
        }
    }
    true
}

pub fn infer_where(
    cond: &[u32],
    true_val: &[u32],
    false_val: &[u32],
) -> Result<Vec<u32>, ValidationError> {
    let tv = broadcast_shapes(true_val, false_val)?;
    broadcast_shapes(cond, &tv)
}

pub fn infer_matmul(a: &[u32], b: &[u32]) -> Result<Vec<u32>, ValidationError> {
    if a.len() < 2 || b.len() < 2 {
        return Err(ValidationError::TypeError(
            "matmul inputs must have rank >= 2".to_string(),
        ));
    }
    let k_a = a[a.len() - 1];
    let k_b = b[b.len() - 2];
    if k_a != k_b {
        return Err(ValidationError::TypeError(format!(
            "matmul inner dimensions mismatch: {k_a} != {k_b}"
        )));
    }
    let mut out = broadcast_shapes(&a[..a.len() - 2], &b[..b.len() - 2])?;
    out.push(a[a.len() - 2]);
    out.push(b[b.len() - 1]);
    Ok(out)
}

pub fn infer_gemm(
    a: &[u32],
    b: &[u32],
    c: Option<&[u32]>,
    opts: &GemmOptions,
) -> Result<Vec<u32>, ValidationError> {
    if a.len() != 2 || b.len() != 2 {
        return Err(ValidationError::TypeError(
            "gemm a and b must be 2D".to_string(),
        ));
    }
    if !opts.alpha.is_finite() || !opts.beta.is_finite() {
        return Err(ValidationError::TypeError(
            "gemm alpha and beta must be finite".to_string(),
        ));
    }
    let (m, k_a) = if opts.a_transpose {
        (a[1], a[0])
    } else {
        (a[0], a[1])
    };
    let (k_b, n) = if opts.b_transpose {
        (b[1], b[0])
    } else {
        (b[0], b[1])
    };
    if k_a != k_b {
        return Err(ValidationError::TypeError(format!(
            "gemm inner dimensions mismatch: {k_a} != {k_b}"
        )));
    }
    let out = vec![m, n];
    if let Some(c_shape) = c
        && (c_shape.len() > 2 || !is_unidirectional_broadcastable(c_shape, &out))
    {
        return Err(ValidationError::TypeError(format!(
            "gemm c shape {c_shape:?} is not unidirectionally broadcastable to {out:?}"
        )));
    }
    Ok(out)
}

pub fn infer_conv2d(
    input: &[u32],
    filter: &[u32],
    bias: Option<&[u32]>,
    opts: &Conv2dOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 4 || filter.len() != 4 {
        return Err(ValidationError::TypeError(
            "conv2d input and filter must be 4D".to_string(),
        ));
    }
    if opts.groups == 0 || opts.strides[0] == 0 || opts.strides[1] == 0 {
        return Err(ValidationError::TypeError(
            "conv2d groups and strides must be >= 1".to_string(),
        ));
    }
    if opts.dilations[0] == 0 || opts.dilations[1] == 0 {
        return Err(ValidationError::TypeError(
            "conv2d dilations must be >= 1".to_string(),
        ));
    }
    let (n, c_in, h_in, w_in) = match opts.input_layout {
        MlInputOperandLayout::Nchw => (input[0], input[1], input[2], input[3]),
        MlInputOperandLayout::Nhwc => (input[0], input[3], input[1], input[2]),
    };
    let (c_out, f_in, k_h, k_w) = match opts.filter_layout {
        MlConv2dFilterOperandLayout::Oihw => (filter[0], filter[1], filter[2], filter[3]),
        MlConv2dFilterOperandLayout::Hwio => (filter[3], filter[2], filter[0], filter[1]),
        MlConv2dFilterOperandLayout::Ohwi => (filter[0], filter[3], filter[1], filter[2]),
        MlConv2dFilterOperandLayout::Ihwo => (filter[3], filter[0], filter[1], filter[2]),
    };
    let expected_f_in = c_in
        .checked_div(opts.groups)
        .filter(|_| c_in % opts.groups == 0)
        .ok_or_else(|| {
            ValidationError::TypeError("conv2d input channels not divisible by groups".to_string())
        })?;
    if f_in != expected_f_in || c_out % opts.groups != 0 {
        return Err(ValidationError::TypeError(format!(
            "conv2d channel/group mismatch: c_in={c_in}, groups={}, f_in={f_in}, c_out={c_out}",
            opts.groups
        )));
    }
    if let Some(b_shape) = bias
        && b_shape != [c_out]
    {
        return Err(ValidationError::TypeError(format!(
            "conv2d bias shape {b_shape:?} must be [{c_out}]"
        )));
    }
    let h_out = conv2d_output_dim(
        h_in,
        k_h,
        opts.padding[0],
        opts.padding[1],
        opts.strides[0],
        opts.dilations[0],
    )?;
    let w_out = conv2d_output_dim(
        w_in,
        k_w,
        opts.padding[2],
        opts.padding[3],
        opts.strides[1],
        opts.dilations[1],
    )?;
    Ok(match opts.input_layout {
        MlInputOperandLayout::Nchw => vec![n, c_out, h_out, w_out],
        MlInputOperandLayout::Nhwc => vec![n, h_out, w_out, c_out],
    })
}

fn conv2d_output_dim(
    in_size: u32,
    filter_size: u32,
    pad_beg: u32,
    pad_end: u32,
    stride: u32,
    dilation: u32,
) -> Result<u32, ValidationError> {
    let eff_k = (filter_size as u64 - 1)
        .checked_mul(dilation as u64)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| ValidationError::TypeError("conv2d effective filter overflow".into()))?;
    let padded = (in_size as u64)
        .checked_add(pad_beg as u64)
        .and_then(|v| v.checked_add(pad_end as u64))
        .ok_or_else(|| ValidationError::TypeError("conv2d padded input overflow".into()))?;
    if padded < eff_k {
        return Err(ValidationError::TypeError(
            "conv2d effective filter exceeds padded input".to_string(),
        ));
    }
    let out = (padded - eff_k) / (stride as u64) + 1;
    u32::try_from(out).map_err(|_| ValidationError::TypeError("conv2d output overflow".into()))
}

pub fn infer_conv_transpose2d(
    input: &[u32],
    filter: &[u32],
    bias: Option<&[u32]>,
    opts: &ConvTranspose2dOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 4 || filter.len() != 4 {
        return Err(ValidationError::TypeError(
            "convTranspose2d input and filter must be 4D".to_string(),
        ));
    }
    if opts.groups == 0 || opts.strides[0] == 0 || opts.strides[1] == 0 {
        return Err(ValidationError::TypeError(
            "convTranspose2d groups and strides must be >= 1".to_string(),
        ));
    }
    if opts.dilations[0] == 0 || opts.dilations[1] == 0 {
        return Err(ValidationError::TypeError(
            "convTranspose2d dilations must be >= 1".to_string(),
        ));
    }
    if opts.output_padding[0] >= opts.strides[0] || opts.output_padding[1] >= opts.strides[1] {
        return Err(ValidationError::TypeError(
            "convTranspose2d outputPadding must be < strides".to_string(),
        ));
    }
    let (n, c_in, h_in, w_in) = match opts.input_layout {
        MlInputOperandLayout::Nchw => (input[0], input[1], input[2], input[3]),
        MlInputOperandLayout::Nhwc => (input[0], input[3], input[1], input[2]),
    };
    let (f_in, f_out_per_group, k_h, k_w) = match opts.filter_layout {
        MlConvTranspose2dFilterOperandLayout::Iohw => (filter[0], filter[1], filter[2], filter[3]),
        MlConvTranspose2dFilterOperandLayout::Hwoi => (filter[3], filter[2], filter[0], filter[1]),
        MlConvTranspose2dFilterOperandLayout::Ohwi => (filter[3], filter[0], filter[1], filter[2]),
    };
    if f_in != c_in {
        return Err(ValidationError::TypeError(format!(
            "convTranspose2d filter input channels {f_in} != input channels {c_in}"
        )));
    }
    if c_in % opts.groups != 0 {
        return Err(ValidationError::TypeError(
            "convTranspose2d input channels not divisible by groups".to_string(),
        ));
    }
    let c_out = f_out_per_group
        .checked_mul(opts.groups)
        .ok_or_else(|| ValidationError::TypeError("convTranspose2d channels overflow".into()))?;
    if let Some(b_shape) = bias
        && b_shape != [c_out]
    {
        return Err(ValidationError::TypeError(format!(
            "convTranspose2d bias shape {b_shape:?} must be [{c_out}]"
        )));
    }
    let calc_dim = |in_d: u32,
                    k_d: u32,
                    p0: u32,
                    p1: u32,
                    s: u32,
                    d: u32,
                    op: u32|
     -> Result<u32, ValidationError> {
        let eff_k = (k_d as i64 - 1) * (d as i64) + 1;
        let out = (in_d as i64 - 1) * (s as i64) + eff_k - (p0 as i64) - (p1 as i64) + (op as i64);
        if out <= 0 {
            return Err(ValidationError::TypeError(
                "convTranspose2d output dimension <= 0".to_string(),
            ));
        }
        u32::try_from(out).map_err(|_| ValidationError::TypeError("output dim overflow".into()))
    };
    let (h_out, w_out) = if let Some([oh, ow]) = opts.output_sizes {
        if oh == 0 || ow == 0 {
            return Err(ValidationError::TypeError(
                "convTranspose2d outputSizes must be >= 1".to_string(),
            ));
        }
        // Validate outputSizes falls within [calc_dim(..., 0), calc_dim(..., stride - 1)]
        let min_h = calc_dim(
            h_in,
            k_h,
            opts.padding[0],
            opts.padding[1],
            opts.strides[0],
            opts.dilations[0],
            0,
        )?;
        let min_w = calc_dim(
            w_in,
            k_w,
            opts.padding[2],
            opts.padding[3],
            opts.strides[1],
            opts.dilations[1],
            0,
        )?;
        if oh < min_h
            || oh >= min_h + opts.strides[0]
            || ow < min_w
            || ow >= min_w + opts.strides[1]
        {
            return Err(ValidationError::TypeError(
                "convTranspose2d outputSizes out of valid range".to_string(),
            ));
        }
        (oh, ow)
    } else {
        (
            calc_dim(
                h_in,
                k_h,
                opts.padding[0],
                opts.padding[1],
                opts.strides[0],
                opts.dilations[0],
                opts.output_padding[0],
            )?,
            calc_dim(
                w_in,
                k_w,
                opts.padding[2],
                opts.padding[3],
                opts.strides[1],
                opts.dilations[1],
                opts.output_padding[1],
            )?,
        )
    };
    Ok(match opts.input_layout {
        MlInputOperandLayout::Nchw => vec![n, c_out, h_out, w_out],
        MlInputOperandLayout::Nhwc => vec![n, h_out, w_out, c_out],
    })
}

pub fn infer_pool2d(input: &[u32], opts: &Pool2dOptions) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 4 {
        return Err(ValidationError::TypeError(
            "pool2d input must be 4D".to_string(),
        ));
    }
    if opts.strides[0] == 0
        || opts.strides[1] == 0
        || opts.dilations[0] == 0
        || opts.dilations[1] == 0
    {
        return Err(ValidationError::TypeError(
            "pool2d strides and dilations must be >= 1".to_string(),
        ));
    }
    let (n, c, h_in, w_in) = match opts.layout {
        MlInputOperandLayout::Nchw => (input[0], input[1], input[2], input[3]),
        MlInputOperandLayout::Nhwc => (input[0], input[3], input[1], input[2]),
    };
    let [win_h, win_w] = opts.window_dimensions.unwrap_or([h_in, w_in]);
    if win_h == 0 || win_w == 0 {
        return Err(ValidationError::TypeError(
            "pool2d windowDimensions must be >= 1".to_string(),
        ));
    }
    let pool_dim =
        |in_d: u32, win: u32, p0: u32, p1: u32, s: u32, d: u32| -> Result<u32, ValidationError> {
            let eff_k = (win as u64 - 1) * (d as u64) + 1;
            let padded = (in_d as u64) + (p0 as u64) + (p1 as u64);
            if padded < eff_k {
                return Err(ValidationError::TypeError(
                    "pool2d effective window exceeds padded input".to_string(),
                ));
            }
            let num = padded - eff_k;
            let out = match opts.rounding_type {
                crate::types::MlRoundingType::Floor => num / (s as u64) + 1,
                crate::types::MlRoundingType::Ceil => num.div_ceil(s as u64) + 1,
            };
            u32::try_from(out).map_err(|_| ValidationError::TypeError("pool2d overflow".into()))
        };
    let floor_h = pool_dim(
        h_in,
        win_h,
        opts.padding[0],
        opts.padding[1],
        opts.strides[0],
        opts.dilations[0],
    )?;
    let floor_w = pool_dim(
        w_in,
        win_w,
        opts.padding[2],
        opts.padding[3],
        opts.strides[1],
        opts.dilations[1],
    )?;
    let (h_out, w_out) = if let Some([oh, ow]) = opts.output_sizes {
        // W3C WebNN: outputSizes overrides roundingType and must match either floor or ceil output
        let eff_kh = (win_h as u64 - 1) * (opts.dilations[0] as u64) + 1;
        let eff_kw = (win_w as u64 - 1) * (opts.dilations[1] as u64) + 1;
        let pad_h = (h_in as u64) + (opts.padding[0] as u64) + (opts.padding[1] as u64);
        let pad_w = (w_in as u64) + (opts.padding[2] as u64) + (opts.padding[3] as u64);
        let min_h = ((pad_h - eff_kh) / (opts.strides[0] as u64) + 1) as u32;
        let max_h = ((pad_h - eff_kh).div_ceil(opts.strides[0] as u64) + 1) as u32;
        let min_w = ((pad_w - eff_kw) / (opts.strides[1] as u64) + 1) as u32;
        let max_w = ((pad_w - eff_kw).div_ceil(opts.strides[1] as u64) + 1) as u32;
        if oh < min_h || oh > max_h || ow < min_w || ow > max_w {
            return Err(ValidationError::TypeError(
                "pool2d outputSizes inconsistent with window/stride/padding".to_string(),
            ));
        }
        (oh, ow)
    } else {
        (floor_h, floor_w)
    };
    Ok(match opts.layout {
        MlInputOperandLayout::Nchw => vec![n, c, h_out, w_out],
        MlInputOperandLayout::Nhwc => vec![n, h_out, w_out, c],
    })
}

pub fn infer_batch_norm(
    input: &[u32],
    mean: &[u32],
    variance: &[u32],
    scale: Option<&[u32]>,
    bias: Option<&[u32]>,
    opts: &BatchNormalizationOptions,
) -> Result<Vec<u32>, ValidationError> {
    if opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "batchNormalization axis out of bounds".to_string(),
        ));
    }
    if !opts.epsilon.is_finite() {
        return Err(ValidationError::TypeError(
            "batchNormalization epsilon must be finite".to_string(),
        ));
    }
    let c = input[opts.axis as usize];
    if mean != [c] || variance != [c] {
        return Err(ValidationError::TypeError(format!(
            "batchNormalization mean/variance must have shape [{c}]"
        )));
    }
    if let Some(s) = scale
        && s != [c]
    {
        return Err(ValidationError::TypeError(format!(
            "batchNormalization scale must have shape [{c}]"
        )));
    }
    if let Some(b) = bias
        && b != [c]
    {
        return Err(ValidationError::TypeError(format!(
            "batchNormalization bias must have shape [{c}]"
        )));
    }
    Ok(input.to_vec())
}

pub fn infer_instance_norm(
    input: &[u32],
    scale: Option<&[u32]>,
    bias: Option<&[u32]>,
    opts: &InstanceNormalizationOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 4 {
        return Err(ValidationError::TypeError(
            "instanceNormalization input must be 4D".to_string(),
        ));
    }
    if !opts.epsilon.is_finite() {
        return Err(ValidationError::TypeError(
            "instanceNormalization epsilon must be finite".to_string(),
        ));
    }
    let c = match opts.layout {
        MlInputOperandLayout::Nchw => input[1],
        MlInputOperandLayout::Nhwc => input[3],
    };
    if let Some(s) = scale
        && s != [c]
    {
        return Err(ValidationError::TypeError(format!(
            "instanceNormalization scale must have shape [{c}]"
        )));
    }
    if let Some(b) = bias
        && b != [c]
    {
        return Err(ValidationError::TypeError(format!(
            "instanceNormalization bias must have shape [{c}]"
        )));
    }
    Ok(input.to_vec())
}

pub fn infer_layer_norm(
    input: &[u32],
    scale: Option<&[u32]>,
    bias: Option<&[u32]>,
    opts: &LayerNormalizationOptions,
) -> Result<Vec<u32>, ValidationError> {
    if !opts.epsilon.is_finite() {
        return Err(ValidationError::TypeError(
            "layerNormalization epsilon must be finite".to_string(),
        ));
    }
    validate_unique_axes(input.len(), &opts.axes)?;
    let expected_axes_shape: Vec<u32> = opts.axes.iter().map(|&ax| input[ax as usize]).collect();
    if let Some(s) = scale
        && s != expected_axes_shape.as_slice()
    {
        return Err(ValidationError::TypeError(format!(
            "layerNormalization scale shape {s:?} must match axes dimensions {expected_axes_shape:?}"
        )));
    }
    if let Some(b) = bias
        && b != expected_axes_shape.as_slice()
    {
        return Err(ValidationError::TypeError(format!(
            "layerNormalization bias shape {b:?} must match axes dimensions {expected_axes_shape:?}"
        )));
    }
    Ok(input.to_vec())
}

pub fn validate_unique_axes(rank: usize, axes: &[u32]) -> Result<(), ValidationError> {
    let mut seen = Vec::with_capacity(axes.len());
    for &ax in axes {
        if ax as usize >= rank {
            return Err(ValidationError::TypeError(format!(
                "axis {ax} out of bounds for rank {rank}"
            )));
        }
        if seen.contains(&ax) {
            return Err(ValidationError::TypeError(format!("duplicate axis {ax}")));
        }
        seen.push(ax);
    }
    Ok(())
}

pub fn infer_reduce(input: &[u32], opts: &ReduceOptions) -> Result<Vec<u32>, ValidationError> {
    validate_unique_axes(input.len(), &opts.axes)?;
    let mut out = Vec::new();
    for (i, &d) in input.iter().enumerate() {
        if opts.axes.contains(&(i as u32)) {
            if opts.keep_dimensions {
                out.push(1);
            }
        } else {
            out.push(d);
        }
    }
    Ok(out)
}

pub fn infer_arg_min_max(
    input: &[u32],
    opts: &ArgMinMaxOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() {
        return Err(ValidationError::TypeError(
            "argMin/argMax input rank must be >= 1".to_string(),
        ));
    }
    if opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "argMin/argMax axis out of bounds".to_string(),
        ));
    }
    if !matches!(
        opts.output_data_type,
        MlOperandDataType::Int32 | MlOperandDataType::Int64
    ) {
        return Err(ValidationError::TypeError(
            "argMin/argMax outputDataType must be int32 or int64".to_string(),
        ));
    }
    let mut out = Vec::new();
    for (i, &d) in input.iter().enumerate() {
        if i == opts.axis as usize {
            if opts.keep_dimensions {
                out.push(1);
            }
        } else {
            out.push(d);
        }
    }
    Ok(out)
}

pub fn infer_cumulative_sum(
    input: &[u32],
    opts: &CumulativeSumOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() || opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "cumulativeSum axis out of bounds".to_string(),
        ));
    }
    Ok(input.to_vec())
}

pub fn infer_concat(inputs: &[&[u32]], axis: u32) -> Result<Vec<u32>, ValidationError> {
    if inputs.is_empty() {
        return Err(ValidationError::TypeError(
            "concat requires at least 1 input".to_string(),
        ));
    }
    let first = inputs[0];
    if first.is_empty() || axis as usize >= first.len() {
        return Err(ValidationError::TypeError(
            "concat axis out of bounds".to_string(),
        ));
    }
    let mut axis_sum: u32 = 0;
    for &shape in inputs {
        if shape.len() != first.len() {
            return Err(ValidationError::TypeError(
                "concat input ranks do not match".to_string(),
            ));
        }
        for (d, (&a, &b)) in first.iter().zip(shape.iter()).enumerate() {
            if d == axis as usize {
                axis_sum = axis_sum.checked_add(b).ok_or_else(|| {
                    ValidationError::TypeError("concat axis dimension overflow".into())
                })?;
            } else if a != b {
                return Err(ValidationError::TypeError(
                    "concat non-axis dimensions do not match".to_string(),
                ));
            }
        }
    }
    let mut out = first.to_vec();
    out[axis as usize] = axis_sum;
    Ok(out)
}

pub fn infer_expand(input: &[u32], new_shape: &[u32]) -> Result<Vec<u32>, ValidationError> {
    checked_element_count(new_shape)?;
    if !is_unidirectional_broadcastable(input, new_shape) {
        return Err(ValidationError::TypeError(format!(
            "cannot expand shape {input:?} to {new_shape:?}"
        )));
    }
    Ok(new_shape.to_vec())
}

pub fn infer_gather(
    input: &[u32],
    indices: &[u32],
    opts: &GatherOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() || opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "gather axis out of bounds".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(input.len() - 1 + indices.len());
    out.extend_from_slice(&input[..opts.axis as usize]);
    out.extend_from_slice(indices);
    out.extend_from_slice(&input[opts.axis as usize + 1..]);
    Ok(out)
}

pub fn infer_gather_elements(
    input: &[u32],
    indices: &[u32],
    opts: &GatherOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() || input.len() != indices.len() || opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "gatherElements rank or axis mismatch".to_string(),
        ));
    }
    for (i, (&di, &didx)) in input.iter().zip(indices.iter()).enumerate() {
        if i != opts.axis as usize && di != didx {
            return Err(ValidationError::TypeError(
                "gatherElements non-axis dimensions must match".to_string(),
            ));
        }
    }
    Ok(indices.to_vec())
}

pub fn infer_gather_nd(input: &[u32], indices: &[u32]) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() || indices.is_empty() {
        return Err(ValidationError::TypeError(
            "gatherND inputs must have rank >= 1".to_string(),
        ));
    }
    let k = indices[indices.len() - 1] as usize;
    if k > input.len() {
        return Err(ValidationError::TypeError(format!(
            "gatherND index vector size {k} > input rank {}",
            input.len()
        )));
    }
    let mut out = indices[..indices.len() - 1].to_vec();
    out.extend_from_slice(&input[k..]);
    Ok(out)
}

pub fn infer_pad(input: &[u32], opts: &PadOptions) -> Result<Vec<u32>, ValidationError> {
    if opts.beginning_padding.len() != input.len() || opts.ending_padding.len() != input.len() {
        return Err(ValidationError::TypeError(
            "pad beginningPadding and endingPadding must match input rank".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(input.len());
    for (i, &dim_in) in input.iter().enumerate() {
        let b = opts.beginning_padding[i];
        let e = opts.ending_padding[i];
        if opts.mode != crate::types::MlPaddingMode::Constant && (b >= dim_in || e >= dim_in) {
            // Note: W3C WebNN requires pad < dim for reflection/symmetric (edge allows any? Let's check: edge allows any, reflection/symmetric require < dim!)
            if matches!(
                opts.mode,
                crate::types::MlPaddingMode::Reflection | crate::types::MlPaddingMode::Symmetric
            ) && ((opts.mode == crate::types::MlPaddingMode::Reflection
                && (b >= dim_in || e >= dim_in))
                || (opts.mode == crate::types::MlPaddingMode::Symmetric
                    && (b > dim_in || e > dim_in)))
            {
                return Err(ValidationError::TypeError(
                    "reflection/symmetric padding exceeds input dimension".to_string(),
                ));
            }
        }
        let dim = dim_in
            .checked_add(b)
            .and_then(|v| v.checked_add(e))
            .ok_or_else(|| ValidationError::TypeError("pad output dimension overflow".into()))?;
        out.push(dim);
    }
    Ok(out)
}

pub fn infer_resample2d(
    input: &[u32],
    opts: &Resample2dOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 4 {
        return Err(ValidationError::TypeError(
            "resample2d input must be 4D".to_string(),
        ));
    }
    if opts.axes[0] == opts.axes[1] || opts.axes[0] >= 4 || opts.axes[1] >= 4 {
        return Err(ValidationError::TypeError(
            "resample2d axes must be 2 distinct indices in 0..4".to_string(),
        ));
    }
    let mut out = input.to_vec();
    if let Some(sizes) = opts.sizes {
        if sizes[0] == 0 || sizes[1] == 0 {
            return Err(ValidationError::TypeError(
                "resample2d sizes must be >= 1".to_string(),
            ));
        }
        out[opts.axes[0] as usize] = sizes[0];
        out[opts.axes[1] as usize] = sizes[1];
    } else if let Some(scales) = opts.scales {
        for i in 0..2 {
            if !scales[i].is_finite() || scales[i] <= 0.0 {
                return Err(ValidationError::TypeError(
                    "resample2d scales must be finite and > 0".to_string(),
                ));
            }
            let d = ((input[opts.axes[i] as usize] as f32) * scales[i]).floor();
            if d < 1.0 || d > u32::MAX as f32 {
                return Err(ValidationError::TypeError(
                    "resample2d scaled dimension out of range".to_string(),
                ));
            }
            out[opts.axes[i] as usize] = d as u32;
        }
    }
    Ok(out)
}

pub fn infer_reshape(input: &[u32], new_shape: &[u32]) -> Result<Vec<u32>, ValidationError> {
    let in_count = checked_element_count(input)?;
    let out_count = checked_element_count(new_shape)?;
    if in_count != out_count {
        return Err(ValidationError::TypeError(format!(
            "reshape element count mismatch: {in_count} != {out_count}"
        )));
    }
    Ok(new_shape.to_vec())
}

pub fn infer_reverse(input: &[u32], opts: &ReverseOptions) -> Result<Vec<u32>, ValidationError> {
    validate_unique_axes(input.len(), &opts.axes)?;
    Ok(input.to_vec())
}

pub fn infer_scatter_elements(
    input: &[u32],
    indices: &[u32],
    updates: &[u32],
    opts: &ScatterOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty()
        || input.len() != indices.len()
        || indices != updates
        || opts.axis as usize >= input.len()
    {
        return Err(ValidationError::TypeError(
            "scatterElements shape or axis mismatch".to_string(),
        ));
    }
    Ok(input.to_vec())
}

pub fn infer_scatter_nd(
    input: &[u32],
    indices: &[u32],
    updates: &[u32],
) -> Result<Vec<u32>, ValidationError> {
    if input.is_empty() || indices.is_empty() {
        return Err(ValidationError::TypeError(
            "scatterND input and indices must have rank >= 1".to_string(),
        ));
    }
    let k = indices[indices.len() - 1] as usize;
    if k == 0 || k > input.len() {
        return Err(ValidationError::TypeError(
            "scatterND last index dim out of range".to_string(),
        ));
    }
    let mut expected_updates = indices[..indices.len() - 1].to_vec();
    expected_updates.extend_from_slice(&input[k..]);
    if updates != expected_updates.as_slice() {
        return Err(ValidationError::TypeError(format!(
            "scatterND updates shape {updates:?} != expected {expected_updates:?}"
        )));
    }
    Ok(input.to_vec())
}

pub fn infer_slice(input: &[u32], opts: &SliceOptions) -> Result<Vec<u32>, ValidationError> {
    let rank = input.len();
    if opts.starts.len() != rank || opts.sizes.len() != rank || opts.strides.len() != rank {
        return Err(ValidationError::TypeError(
            "slice starts, sizes, and strides must match input rank".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(rank);
    for (i, &dim_in) in input.iter().enumerate().take(rank) {
        let start = opts.starts[i];
        let size = opts.sizes[i];
        let stride = opts.strides[i];
        if size == 0 || stride == 0 {
            return Err(ValidationError::TypeError(
                "slice size and stride must be >= 1".to_string(),
            ));
        }
        let end = start
            .checked_add(size)
            .ok_or_else(|| ValidationError::TypeError("slice end overflow".into()))?;
        if end > dim_in {
            return Err(ValidationError::TypeError(format!(
                "slice window [{start}..{end}] exceeds dimension {dim_in}"
            )));
        }
        out.push(size.div_ceil(stride));
    }
    Ok(out)
}

pub fn infer_split(input: &[u32], opts: &SplitOptions) -> Result<Vec<Vec<u32>>, ValidationError> {
    if input.is_empty() || opts.axis as usize >= input.len() {
        return Err(ValidationError::TypeError(
            "split axis out of bounds".to_string(),
        ));
    }
    if opts.splits.is_empty() {
        return Err(ValidationError::TypeError(
            "split splits must not be empty".to_string(),
        ));
    }
    let axis_len = input[opts.axis as usize];
    let mut outs = Vec::new();
    if opts.splits.len() == 1 {
        let count = opts.splits[0];
        if count == 0 || !axis_len.is_multiple_of(count) {
            return Err(ValidationError::TypeError(
                "split count must divide axis length evenly".to_string(),
            ));
        }
        let chunk = axis_len / count;
        for _ in 0..count {
            let mut s = input.to_vec();
            s[opts.axis as usize] = chunk;
            outs.push(s);
        }
    } else {
        let mut sum: u32 = 0;
        for &sz in &opts.splits {
            if sz == 0 {
                return Err(ValidationError::TypeError(
                    "split size must be >= 1".to_string(),
                ));
            }
            sum = sum
                .checked_add(sz)
                .ok_or_else(|| ValidationError::TypeError("split sum overflow".into()))?;
        }
        if sum != axis_len {
            return Err(ValidationError::TypeError(format!(
                "split sizes sum {sum} != axis length {axis_len}"
            )));
        }
        for &sz in &opts.splits {
            let mut s = input.to_vec();
            s[opts.axis as usize] = sz;
            outs.push(s);
        }
    }
    Ok(outs)
}

pub fn infer_tile(input: &[u32], repetitions: &[u32]) -> Result<Vec<u32>, ValidationError> {
    if input.len() != repetitions.len() {
        return Err(ValidationError::TypeError(
            "tile repetitions length must match input rank".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(input.len());
    for (&d, &r) in input.iter().zip(repetitions.iter()) {
        if r == 0 {
            return Err(ValidationError::TypeError(
                "tile repetitions must be >= 1".to_string(),
            ));
        }
        out.push(
            d.checked_mul(r)
                .ok_or_else(|| ValidationError::TypeError("tile dimension overflow".into()))?,
        );
    }
    Ok(out)
}

pub fn infer_transpose(
    input: &[u32],
    opts: &TransposeOptions,
) -> Result<Vec<u32>, ValidationError> {
    validate_unique_axes(input.len(), &opts.permutation)?;
    if opts.permutation.len() != input.len() {
        return Err(ValidationError::TypeError(
            "transpose permutation length must match input rank".to_string(),
        ));
    }
    Ok(opts
        .permutation
        .iter()
        .map(|&p| input[p as usize])
        .collect())
}

pub fn infer_triangular(
    input: &[u32],
    _opts: &TriangularOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() < 2 {
        return Err(ValidationError::TypeError(
            "triangular input rank must be >= 2".to_string(),
        ));
    }
    Ok(input.to_vec())
}

pub fn infer_gru(
    input: &[u32],
    weight: &[u32],
    recurrent_weight: &[u32],
    bias: Option<&[u32]>,
    recurrent_bias: Option<&[u32]>,
    initial_hidden: Option<&[u32]>,
    opts: &GruOptions,
) -> Result<Vec<Vec<u32>>, ValidationError> {
    if input.len() != 3 || weight.len() != 3 || recurrent_weight.len() != 3 {
        return Err(ValidationError::TypeError(
            "gru input, weight, and recurrentWeight must be 3D".to_string(),
        ));
    }
    if opts.steps == 0 || opts.hidden_size == 0 {
        return Err(ValidationError::TypeError(
            "gru steps and hiddenSize must be >= 1".to_string(),
        ));
    }
    let num_dirs = match opts.direction {
        MlRecurrentNetworkDirection::Forward | MlRecurrentNetworkDirection::Backward => 1u32,
        MlRecurrentNetworkDirection::Both => 2u32,
    };
    let steps = input[0];
    let batch = input[1];
    let input_size = input[2];
    if steps != opts.steps {
        return Err(ValidationError::TypeError(
            "gru input[0] must equal steps".to_string(),
        ));
    }
    let three_h = opts
        .hidden_size
        .checked_mul(3)
        .ok_or_else(|| ValidationError::TypeError("gru hiddenSize overflow".into()))?;
    if weight != [num_dirs, three_h, input_size] {
        return Err(ValidationError::TypeError(
            "gru weight shape mismatch".to_string(),
        ));
    }
    if recurrent_weight != [num_dirs, three_h, opts.hidden_size] {
        return Err(ValidationError::TypeError(
            "gru recurrentWeight shape mismatch".to_string(),
        ));
    }
    if let Some(b) = bias
        && b != [num_dirs, three_h]
    {
        return Err(ValidationError::TypeError(
            "gru bias shape mismatch".to_string(),
        ));
    }
    if let Some(rb) = recurrent_bias
        && rb != [num_dirs, three_h]
    {
        return Err(ValidationError::TypeError(
            "gru recurrentBias shape mismatch".to_string(),
        ));
    }
    if let Some(h0) = initial_hidden
        && h0 != [num_dirs, batch, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "gru initialHiddenState shape mismatch".to_string(),
        ));
    }
    let mut outs = vec![vec![num_dirs, batch, opts.hidden_size]];
    if opts.return_sequence {
        outs.push(vec![steps, num_dirs, batch, opts.hidden_size]);
    }
    Ok(outs)
}

pub fn infer_gru_cell(
    input: &[u32],
    weight: &[u32],
    recurrent_weight: &[u32],
    hidden_state: &[u32],
    bias: Option<&[u32]>,
    recurrent_bias: Option<&[u32]>,
    opts: &GruCellOptions,
) -> Result<Vec<u32>, ValidationError> {
    if input.len() != 2
        || weight.len() != 2
        || recurrent_weight.len() != 2
        || hidden_state.len() != 2
    {
        return Err(ValidationError::TypeError(
            "gruCell operands must be 2D".to_string(),
        ));
    }
    if opts.hidden_size == 0 {
        return Err(ValidationError::TypeError(
            "gruCell hiddenSize must be >= 1".to_string(),
        ));
    }
    let batch = input[0];
    let input_size = input[1];
    let three_h = opts
        .hidden_size
        .checked_mul(3)
        .ok_or_else(|| ValidationError::TypeError("gruCell hiddenSize overflow".into()))?;
    if weight != [three_h, input_size]
        || recurrent_weight != [three_h, opts.hidden_size]
        || hidden_state != [batch, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "gruCell weight/hiddenState shape mismatch".to_string(),
        ));
    }
    if let Some(b) = bias
        && b != [three_h]
    {
        return Err(ValidationError::TypeError(
            "gruCell bias shape mismatch".to_string(),
        ));
    }
    if let Some(rb) = recurrent_bias
        && rb != [three_h]
    {
        return Err(ValidationError::TypeError(
            "gruCell recurrentBias shape mismatch".to_string(),
        ));
    }
    Ok(vec![batch, opts.hidden_size])
}

#[allow(clippy::too_many_arguments)]
pub fn infer_lstm(
    input: &[u32],
    weight: &[u32],
    recurrent_weight: &[u32],
    bias: Option<&[u32]>,
    recurrent_bias: Option<&[u32]>,
    peephole_weight: Option<&[u32]>,
    initial_hidden: Option<&[u32]>,
    initial_cell: Option<&[u32]>,
    opts: &LstmOptions,
) -> Result<Vec<Vec<u32>>, ValidationError> {
    if input.len() != 3 || weight.len() != 3 || recurrent_weight.len() != 3 {
        return Err(ValidationError::TypeError(
            "lstm input, weight, and recurrentWeight must be 3D".to_string(),
        ));
    }
    if opts.steps == 0 || opts.hidden_size == 0 {
        return Err(ValidationError::TypeError(
            "lstm steps and hiddenSize must be >= 1".to_string(),
        ));
    }
    let num_dirs = match opts.direction {
        MlRecurrentNetworkDirection::Forward | MlRecurrentNetworkDirection::Backward => 1u32,
        MlRecurrentNetworkDirection::Both => 2u32,
    };
    let steps = input[0];
    let batch = input[1];
    let input_size = input[2];
    if steps != opts.steps {
        return Err(ValidationError::TypeError(
            "lstm input[0] must equal steps".to_string(),
        ));
    }
    let four_h = opts
        .hidden_size
        .checked_mul(4)
        .ok_or_else(|| ValidationError::TypeError("lstm hiddenSize overflow".into()))?;
    let three_h = opts.hidden_size * 3;
    if weight != [num_dirs, four_h, input_size]
        || recurrent_weight != [num_dirs, four_h, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "lstm weight shape mismatch".to_string(),
        ));
    }
    if let Some(b) = bias
        && b != [num_dirs, four_h]
    {
        return Err(ValidationError::TypeError(
            "lstm bias shape mismatch".to_string(),
        ));
    }
    if let Some(rb) = recurrent_bias
        && rb != [num_dirs, four_h]
    {
        return Err(ValidationError::TypeError(
            "lstm recurrentBias shape mismatch".to_string(),
        ));
    }
    if let Some(pw) = peephole_weight
        && pw != [num_dirs, three_h]
    {
        return Err(ValidationError::TypeError(
            "lstm peepholeWeight shape mismatch".to_string(),
        ));
    }
    if let Some(h0) = initial_hidden
        && h0 != [num_dirs, batch, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "lstm initialHiddenState shape mismatch".to_string(),
        ));
    }
    if let Some(c0) = initial_cell
        && c0 != [num_dirs, batch, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "lstm initialCellState shape mismatch".to_string(),
        ));
    }
    let mut outs = vec![
        vec![num_dirs, batch, opts.hidden_size],
        vec![num_dirs, batch, opts.hidden_size],
    ];
    if opts.return_sequence {
        outs.push(vec![steps, num_dirs, batch, opts.hidden_size]);
    }
    Ok(outs)
}

#[allow(clippy::too_many_arguments)]
pub fn infer_lstm_cell(
    input: &[u32],
    weight: &[u32],
    recurrent_weight: &[u32],
    hidden_state: &[u32],
    cell_state: &[u32],
    bias: Option<&[u32]>,
    recurrent_bias: Option<&[u32]>,
    peephole_weight: Option<&[u32]>,
    opts: &LstmCellOptions,
) -> Result<Vec<Vec<u32>>, ValidationError> {
    if input.len() != 2
        || weight.len() != 2
        || recurrent_weight.len() != 2
        || hidden_state.len() != 2
        || cell_state.len() != 2
    {
        return Err(ValidationError::TypeError(
            "lstmCell operands must be 2D".to_string(),
        ));
    }
    if opts.hidden_size == 0 {
        return Err(ValidationError::TypeError(
            "lstmCell hiddenSize must be >= 1".to_string(),
        ));
    }
    let batch = input[0];
    let input_size = input[1];
    let four_h = opts
        .hidden_size
        .checked_mul(4)
        .ok_or_else(|| ValidationError::TypeError("lstmCell hiddenSize overflow".into()))?;
    let three_h = opts.hidden_size * 3;
    if weight != [four_h, input_size]
        || recurrent_weight != [four_h, opts.hidden_size]
        || hidden_state != [batch, opts.hidden_size]
        || cell_state != [batch, opts.hidden_size]
    {
        return Err(ValidationError::TypeError(
            "lstmCell operand shape mismatch".to_string(),
        ));
    }
    if let Some(b) = bias
        && b != [four_h]
    {
        return Err(ValidationError::TypeError(
            "lstmCell bias shape mismatch".to_string(),
        ));
    }
    if let Some(rb) = recurrent_bias
        && rb != [four_h]
    {
        return Err(ValidationError::TypeError(
            "lstmCell recurrentBias shape mismatch".to_string(),
        ));
    }
    if let Some(pw) = peephole_weight
        && pw != [three_h]
    {
        return Err(ValidationError::TypeError(
            "lstmCell peepholeWeight shape mismatch".to_string(),
        ));
    }
    Ok(vec![
        vec![batch, opts.hidden_size],
        vec![batch, opts.hidden_size],
    ])
}
