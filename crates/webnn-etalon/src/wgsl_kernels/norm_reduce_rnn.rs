//! WGSL compute emitters for `batchNormalization`, `instanceNormalization`, `layerNormalization`,
//! `softmax`, `argMin`/`argMax`, `cumulativeSum`, all `reduce*` ops, `resample2d`, `gru*`, and `lstm*`.

use bytemuck::{Pod, Zeroable};
use webnn_core::{MlOp, MlRecurrentNetworkActivation};

use super::codec::WGSL_CODEC_PREAMBLE;

/// Uniform parameters for `batchNormalization`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BatchNormParams {
    pub shape: [[u32; 4]; 2],
    pub strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub axis: u32,
    pub has_scale: u32,
    pub has_bias: u32,
    pub dtype: u32,
    pub epsilon: f32,
    pub _pad: u32,
}

/// Uniform parameters for `instanceNormalization` and `layerNormalization`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct NormParams {
    pub in_shape: [[u32; 4]; 2],
    pub in_strides: [[u32; 4]; 2],
    pub scale_strides: [[u32; 4]; 2],
    pub bias_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub axes_mask: u32,
    pub tensor_layout: u32, // 0 = NCHW, 1 = NHWC (for instanceNorm)
    pub is_instance_norm: u32,
    pub has_scale: u32,
    pub has_bias: u32,
    pub dtype: u32,
    pub epsilon: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Uniform parameters for `softmax`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftmaxParams {
    pub shape: [[u32; 4]; 2],
    pub strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub axis: u32,
    pub dtype: u32,
}

/// Uniform parameters for `reduce*` and `argMin`/`argMax`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ReduceParams {
    pub out_strides: [[u32; 4]; 2],
    pub outer_in_strides: [[u32; 4]; 2],
    pub reduce_flat_strides: [[u32; 4]; 2],
    pub reduce_in_strides: [[u32; 4]; 2],
    pub outer_rank: u32,
    pub reduce_rank: u32,
    pub total_out: u32,
    pub total_reduce: u32,
    pub op_code: u32,
    pub in_dtype: u32,
    pub out_dtype: u32,
    pub _pad: u32,
}

/// Uniform parameters for `cumulativeSum`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CumSumParams {
    pub shape: [[u32; 4]; 2],
    pub strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub axis: u32,
    pub exclusive: u32,
    pub reversed: u32,
    pub dtype: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform parameters for `resample2d`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Resample2dParams {
    pub in_shape: [[u32; 4]; 2],
    pub in_strides: [[u32; 4]; 2],
    pub out_shape: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub axis_h: u32,
    pub axis_w: u32,
    pub mode: u32, // 0 = nearest-neighbor, 1 = linear
    pub dtype: u32,
    pub scale_h: f32,
    pub scale_w: f32,
}

/// Uniform parameters for `gruCell` and `lstmCell` passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RnnCellParams {
    pub batch_size: u32,
    pub input_size: u32,
    pub hidden_size: u32,
    pub tensor_layout: u32,
    pub has_bias: u32,
    pub has_rec_bias: u32,
    pub has_peephole: u32,
    pub reset_after: u32,
    pub act0: u32,
    pub act1: u32,
    pub act2: u32,
    pub dtype: u32,
    pub input_offset: u32,
    pub hidden_in_offset: u32,
    pub hidden_out_offset: u32,
    pub cell_in_offset: u32,
    pub cell_out_offset: u32,
    pub weight_offset: u32,
    pub rec_weight_offset: u32,
    pub bias_offset: u32,
    pub rec_bias_offset: u32,
    pub peephole_offset: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

pub const fn encode_rnn_act(act: MlRecurrentNetworkActivation) -> u32 {
    match act {
        MlRecurrentNetworkActivation::Relu => 0,
        MlRecurrentNetworkActivation::Sigmoid => 1,
        MlRecurrentNetworkActivation::Tanh => 2,
    }
}

pub fn reduce_op_code(op: &MlOp) -> Option<u32> {
    Some(match op {
        MlOp::ReduceL1(_) => 0,
        MlOp::ReduceL2(_) => 1,
        MlOp::ReduceLogSum(_) => 2,
        MlOp::ReduceLogSumExp(_) => 3,
        MlOp::ReduceMax(_) => 4,
        MlOp::ReduceMean(_) => 5,
        MlOp::ReduceMin(_) => 6,
        MlOp::ReduceProduct(_) => 7,
        MlOp::ReduceSum(_) => 8,
        MlOp::ReduceSumSquare(_) => 9,
        MlOp::ArgMin(_) => 10,
        MlOp::ArgMax(_) => 11,
        _ => return None,
    })
}

/// Emits `batchNormalization` WGSL compute shader.
pub fn emit_batch_norm_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct BatchNormParams {{
    shape: array<vec4<u32>, 2>,
    strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    axis: u32,
    has_scale: u32,
    has_bias: u32,
    dtype: u32,
    epsilon: f32,
    _pad: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read> mean_buf: array<u32>;
@group(0) @binding(2) var<storage, read> var_buf: array<u32>;
@group(0) @binding(3) var<storage, read> scale_buf: array<u32>;
@group(0) @binding(4) var<storage, read> bias_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(6) var<uniform> params: BatchNormParams;

fn bn_element(idx: u32) -> u32 {{
    let epw = elems_per_word(params.dtype);
    let x = decode_f32_from_word(in_buf[idx / epw], idx % epw, params.dtype);
    let axis_stride = vec8_get(params.strides, params.axis);
    let axis_dim = vec8_get(params.shape, params.axis);
    let c = (idx / axis_stride) % axis_dim;
    let m = decode_f32_from_word(mean_buf[c / epw], c % epw, params.dtype);
    let v = decode_f32_from_word(var_buf[c / epw], c % epw, params.dtype);
    var s = 1.0;
    if (params.has_scale != 0u) {{
        s = decode_f32_from_word(scale_buf[c / epw], c % epw, params.dtype);
    }}
    var b = 0.0;
    if (params.has_bias != 0u) {{
        b = decode_f32_from_word(bias_buf[c / epw], c % epw, params.dtype);
    }}
    let y = (x - m) / sqrt(v + params.epsilon) * s + b;
    return encode_f32_to_lane_bits(y, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_batch_norm(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = bn_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `instanceNormalization` and `layerNormalization` WGSL compute shader.
pub fn emit_norm_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct NormParams {{
    in_shape: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
    scale_strides: array<vec4<u32>, 2>,
    bias_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    axes_mask: u32,
    tensor_layout: u32,
    is_instance_norm: u32,
    has_scale: u32,
    has_bias: u32,
    dtype: u32,
    epsilon: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read> scale_buf: array<u32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: NormParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(in_buf[idx / epw], idx % epw, params.dtype);
}}

fn norm_element(idx: u32) -> u32 {{
    let epw = elems_per_word(params.dtype);
    let x = load_in_f32(idx);

    if (params.is_instance_norm != 0u) {{
        let n_dim = vec8_get(params.in_shape, 0u);
        let c_dim = select(vec8_get(params.in_shape, 3u), vec8_get(params.in_shape, 1u), params.tensor_layout == 0u);
        let h_dim = select(vec8_get(params.in_shape, 1u), vec8_get(params.in_shape, 2u), params.tensor_layout == 0u);
        let w_dim = select(vec8_get(params.in_shape, 2u), vec8_get(params.in_shape, 3u), params.tensor_layout == 0u);
        let hw = h_dim * w_dim;
        var n = 0u;
        var c = 0u;
        if (params.tensor_layout == 0u) {{
            let chw = c_dim * hw;
            n = idx / chw;
            c = (idx % chw) / hw;
        }} else {{
            let hwc = hw * c_dim;
            n = idx / hwc;
            c = idx % c_dim;
        }}
        var sum = 0.0;
        for (var h: u32 = 0u; h < h_dim; h = h + 1u) {{
            for (var w: u32 = 0u; w < w_dim; w = w + 1u) {{
                let lin = select(
                    ((n * h_dim + h) * w_dim + w) * c_dim + c,
                    ((n * c_dim + c) * h_dim + h) * w_dim + w,
                    params.tensor_layout == 0u
                );
                sum = sum + load_in_f32(lin);
            }}
        }}
        let mean = sum / f32(max(hw, 1u));
        var var_sum = 0.0;
        for (var h: u32 = 0u; h < h_dim; h = h + 1u) {{
            for (var w: u32 = 0u; w < w_dim; w = w + 1u) {{
                let lin = select(
                    ((n * h_dim + h) * w_dim + w) * c_dim + c,
                    ((n * c_dim + c) * h_dim + h) * w_dim + w,
                    params.tensor_layout == 0u
                );
                let d = load_in_f32(lin) - mean;
                var_sum = var_sum + d * d;
            }}
        }}
        let variance = var_sum / f32(max(hw, 1u));
        var s = 1.0;
        if (params.has_scale != 0u) {{
            s = decode_f32_from_word(scale_buf[c / epw], c % epw, params.dtype);
        }}
        var b = 0.0;
        if (params.has_bias != 0u) {{
            b = decode_f32_from_word(bias_buf[c / epw], c % epw, params.dtype);
        }}
        let y = (x - mean) / sqrt(variance + params.epsilon) * s + b;
        return encode_f32_to_lane_bits(y, params.dtype);
    }}

    // LayerNormalization over arbitrary axes_mask
    var outer_base = 0u;
    var norm_count = 1u;
    var rem = idx;
    for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
        let st = vec8_get(params.in_strides, d);
        let coord = rem / st;
        rem = rem % st;
        if ((params.axes_mask & (1u << d)) != 0u) {{
            norm_count = norm_count * vec8_get(params.in_shape, d);
        }} else {{
            outer_base = outer_base + coord * st;
        }}
    }}

    var sum = 0.0;
    for (var r: u32 = 0u; r < norm_count; r = r + 1u) {{
        var r_rem = r;
        var off = outer_base;
        for (var dd: i32 = i32(params.rank) - 1; dd >= 0; dd = dd - 1) {{
            let d = u32(dd);
            if ((params.axes_mask & (1u << d)) != 0u) {{
                let dim = vec8_get(params.in_shape, d);
                let c = r_rem % dim;
                r_rem = r_rem / dim;
                off = off + c * vec8_get(params.in_strides, d);
            }}
        }}
        sum = sum + load_in_f32(off);
    }}
    let mean = sum / f32(max(norm_count, 1u));
    var var_sum = 0.0;
    for (var r: u32 = 0u; r < norm_count; r = r + 1u) {{
        var r_rem = r;
        var off = outer_base;
        for (var dd: i32 = i32(params.rank) - 1; dd >= 0; dd = dd - 1) {{
            let d = u32(dd);
            if ((params.axes_mask & (1u << d)) != 0u) {{
                let dim = vec8_get(params.in_shape, d);
                let c = r_rem % dim;
                r_rem = r_rem / dim;
                off = off + c * vec8_get(params.in_strides, d);
            }}
        }}
        let diff = load_in_f32(off) - mean;
        var_sum = var_sum + diff * diff;
    }}
    let variance = var_sum / f32(max(norm_count, 1u));
    let sc_lin = flat_to_linear_offset(idx, params.rank, params.in_strides, params.scale_strides);
    let bi_lin = flat_to_linear_offset(idx, params.rank, params.in_strides, params.bias_strides);
    var s = 1.0;
    if (params.has_scale != 0u) {{
        s = decode_f32_from_word(scale_buf[sc_lin / epw], sc_lin % epw, params.dtype);
    }}
    var b = 0.0;
    if (params.has_bias != 0u) {{
        b = decode_f32_from_word(bias_buf[bi_lin / epw], bi_lin % epw, params.dtype);
    }}
    let y = (x - mean) / sqrt(variance + params.epsilon) * s + b;
    return encode_f32_to_lane_bits(y, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_norm(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = norm_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits numerically stable `softmax` WGSL compute shader along `params.axis`.
pub fn emit_softmax_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct SoftmaxParams {{
    shape: array<vec4<u32>, 2>,
    strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    axis: u32,
    dtype: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: SoftmaxParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(in_buf[idx / epw], idx % epw, params.dtype);
}}

fn softmax_element(idx: u32) -> u32 {{
    let axis_dim = vec8_get(params.shape, params.axis);
    let axis_stride = vec8_get(params.strides, params.axis);
    let coord = (idx / axis_stride) % axis_dim;
    let base = idx - coord * axis_stride;

    var max_val = load_in_f32(base);
    for (var k: u32 = 1u; k < axis_dim; k = k + 1u) {{
        let v = load_in_f32(base + k * axis_stride);
        if (v > max_val || v != v) {{ max_val = v; }}
    }}
    var sum_exp = 0.0;
    for (var k: u32 = 0u; k < axis_dim; k = k + 1u) {{
        sum_exp = sum_exp + exp(load_in_f32(base + k * axis_stride) - max_val);
    }}
    let y = exp(load_in_f32(idx) - max_val) / sum_exp;
    return encode_f32_to_lane_bits(y, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_softmax(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = softmax_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits universal `reduce*` and `argMin`/`argMax` WGSL compute shader.
pub fn emit_reduce_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct ReduceParams {{
    out_strides: array<vec4<u32>, 2>,
    outer_in_strides: array<vec4<u32>, 2>,
    reduce_flat_strides: array<vec4<u32>, 2>,
    reduce_in_strides: array<vec4<u32>, 2>,
    outer_rank: u32,
    reduce_rank: u32,
    total_out: u32,
    total_reduce: u32,
    op_code: u32,
    in_dtype: u32,
    out_dtype: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: ReduceParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.in_dtype);
    return decode_f32_from_word(in_buf[idx / epw], idx % epw, params.in_dtype);
}}

fn load_in_i32(idx: u32) -> i32 {{
    let epw = elems_per_word(params.in_dtype);
    return decode_i32_from_word(in_buf[idx / epw], idx % epw, params.in_dtype);
}}

fn reduce_index_for(out_idx: u32) -> u32 {{
    let outer_base = flat_to_linear_offset(out_idx, params.outer_rank, params.out_strides, params.outer_in_strides);
    var best_idx = 0u;
    let first_off = outer_base;
    let is_arg = params.op_code == 10u || params.op_code == 11u;
    if (is_arg) {{
        if (is_64bit_dtype(params.in_dtype)) {{
            let signed = params.in_dtype == DTYPE_I64;
            var best_v = vec2<u32>(in_buf[first_off * 2u], in_buf[first_off * 2u + 1u]);
            for (var r: u32 = 1u; r < params.total_reduce; r = r + 1u) {{
                let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
                let v = vec2<u32>(in_buf[r_off * 2u], in_buf[r_off * 2u + 1u]);
                if (params.op_code == 10u) {{
                    let lt = select(u64_lt(v, best_v), i64_lt(v, best_v), signed);
                    if (lt) {{ best_v = v; best_idx = r; }}
                }} else {{
                    let gt = select(u64_lt(best_v, v), i64_lt(best_v, v), signed);
                    if (gt) {{ best_v = v; best_idx = r; }}
                }}
            }}
            return best_idx;
        }}
        if (params.in_dtype == DTYPE_I32 || params.in_dtype == DTYPE_I8 || params.in_dtype == DTYPE_I4) {{
            var best_v = load_in_i32(first_off);
            for (var r: u32 = 1u; r < params.total_reduce; r = r + 1u) {{
                let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
                let v = load_in_i32(r_off);
                if ((params.op_code == 10u && v < best_v) || (params.op_code == 11u && v > best_v)) {{
                    best_v = v; best_idx = r;
                }}
            }}
            return best_idx;
        }}
        if (params.in_dtype == DTYPE_U32 || params.in_dtype == DTYPE_U8 || params.in_dtype == DTYPE_U4) {{
            let epw = elems_per_word(params.in_dtype);
            var best_v = decode_u32_from_word(in_buf[first_off / epw], first_off % epw, params.in_dtype);
            for (var r: u32 = 1u; r < params.total_reduce; r = r + 1u) {{
                let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
                let v = decode_u32_from_word(in_buf[r_off / epw], r_off % epw, params.in_dtype);
                if ((params.op_code == 10u && v < best_v) || (params.op_code == 11u && v > best_v)) {{
                    best_v = v; best_idx = r;
                }}
            }}
            return best_idx;
        }}
        var best_v = load_in_f32(first_off);
        for (var r: u32 = 1u; r < params.total_reduce; r = r + 1u) {{
            let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
            let v = load_in_f32(r_off);
            if (params.op_code == 10u) {{
                if (v < best_v) {{ best_v = v; best_idx = r; }}
            }} else {{
                if (v > best_v) {{ best_v = v; best_idx = r; }}
            }}
        }}
        return best_idx;
    }}
    return 0u;
}}

fn reduce_scalar_lane(out_idx: u32) -> u32 {{
    if (params.op_code == 10u || params.op_code == 11u) {{
        let best = reduce_index_for(out_idx);
        return encode_u32_to_lane_bits(best, params.out_dtype);
    }}

    let outer_base = flat_to_linear_offset(out_idx, params.outer_rank, params.out_strides, params.outer_in_strides);
    let is_int = params.in_dtype == DTYPE_I32 || params.in_dtype == DTYPE_U32 || params.in_dtype == DTYPE_I8 || params.in_dtype == DTYPE_U8;
    if (is_int && (params.op_code == 4u || params.op_code == 6u || params.op_code == 7u || params.op_code == 8u || params.op_code == 0u || params.op_code == 9u)) {{
        var acc_i = select(0, 1, params.op_code == 7u);
        for (var r: u32 = 0u; r < params.total_reduce; r = r + 1u) {{
            let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
            let iv = load_in_i32(r_off);
            if (r == 0u && (params.op_code == 4u || params.op_code == 6u)) {{
                acc_i = iv;
            }} else {{
                switch (params.op_code) {{
                    case 0u: {{ acc_i = acc_i + abs(iv); }}
                    case 4u: {{ acc_i = max(acc_i, iv); }}
                    case 6u: {{ acc_i = min(acc_i, iv); }}
                    case 7u: {{ acc_i = acc_i * iv; }}
                    case 8u: {{ acc_i = acc_i + iv; }}
                    case 9u: {{ acc_i = acc_i + iv * iv; }}
                    default: {{}}
                }}
            }}
        }}
        return encode_i32_to_lane_bits(acc_i, params.out_dtype);
    }}

    var acc = select(0.0, 1.0, params.op_code == 7u);
    if (params.op_code == 3u) {{
        var max_v = load_in_f32(outer_base);
        for (var r: u32 = 1u; r < params.total_reduce; r = r + 1u) {{
            let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
            let v = load_in_f32(r_off);
            if (v > max_v || v != v) {{ max_v = v; }}
        }}
        var sum_e = 0.0;
        for (var r: u32 = 0u; r < params.total_reduce; r = r + 1u) {{
            let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
            sum_e = sum_e + exp(load_in_f32(r_off) - max_v);
        }}
        return encode_f32_to_lane_bits(log(sum_e) + max_v, params.out_dtype);
    }}

    for (var r: u32 = 0u; r < params.total_reduce; r = r + 1u) {{
        let r_off = outer_base + flat_to_linear_offset(r, params.reduce_rank, params.reduce_flat_strides, params.reduce_in_strides);
        let v = load_in_f32(r_off);
        if (r == 0u && (params.op_code == 4u || params.op_code == 6u)) {{
            acc = v;
        }} else {{
            switch (params.op_code) {{
                case 0u: {{ acc = acc + abs(v); }}
                case 1u, 9u: {{ acc = acc + v * v; }}
                case 2u, 5u, 8u: {{ acc = acc + v; }}
                case 4u: {{ if (v > acc || v != v) {{ acc = v; }} }}
                case 6u: {{ if (v < acc || v != v) {{ acc = v; }} }}
                case 7u: {{ acc = acc * v; }}
                default: {{ acc = acc + v; }}
            }}
        }}
    }}
    if (params.op_code == 1u) {{ acc = sqrt(acc); }}
    else if (params.op_code == 2u) {{ acc = log(acc); }}
    else if (params.op_code == 5u) {{ acc = acc / f32(max(params.total_reduce, 1u)); }}
    return encode_f32_to_lane_bits(acc, params.out_dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_reduce(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.out_dtype)) {{
        if (w >= params.total_out) {{ return; }}
        let idx = reduce_index_for(w);
        out_buf[w * 2u] = idx;
        out_buf[w * 2u + 1u] = 0u;
        return;
    }}
    let epw = elems_per_word(params.out_dtype);
    let shift_bits = lane_bit_shift(params.out_dtype);
    let base = w * epw;
    if (base >= params.total_out) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_out) {{ break; }}
        let bits = reduce_scalar_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `cumulativeSum` WGSL compute shader.
pub fn emit_cumsum_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct CumSumParams {{
    shape: array<vec4<u32>, 2>,
    strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    axis: u32,
    exclusive: u32,
    reversed: u32,
    dtype: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: CumSumParams;

fn cumsum_lane(idx: u32) -> u32 {{
    let epw = elems_per_word(params.dtype);
    let axis_dim = vec8_get(params.shape, params.axis);
    let axis_stride = vec8_get(params.strides, params.axis);
    let coord = (idx / axis_stride) % axis_dim;
    let base = idx - coord * axis_stride;

    var acc = 0.0;
    if (params.reversed == 0u) {{
        let end_k = select(coord + 1u, coord, params.exclusive != 0u);
        for (var k: u32 = 0u; k < end_k; k = k + 1u) {{
            let lin = base + k * axis_stride;
            acc = acc + decode_f32_from_word(in_buf[lin / epw], lin % epw, params.dtype);
        }}
    }} else {{
        let start_k = select(coord, coord + 1u, params.exclusive != 0u);
        for (var k: u32 = start_k; k < axis_dim; k = k + 1u) {{
            let lin = base + k * axis_stride;
            acc = acc + decode_f32_from_word(in_buf[lin / epw], lin % epw, params.dtype);
        }}
    }}
    return encode_f32_to_lane_bits(acc, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_cumsum(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = cumsum_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `resample2d` WGSL compute shader (`nearest-neighbor` half-pixel & `linear` bilinear).
pub fn emit_resample2d_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct Resample2dParams {{
    in_shape: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
    out_shape: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    axis_h: u32,
    axis_w: u32,
    mode: u32,
    dtype: u32,
    scale_h: f32,
    scale_w: f32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: Resample2dParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(in_buf[idx / epw], idx % epw, params.dtype);
}}

fn resample_lane(idx: u32) -> u32 {{
    var base_in = 0u;
    var out_y = 0u;
    var out_x = 0u;
    var rem = idx;
    for (var d: u32 = 0u; d < params.rank; d = d + 1u) {{
        let s_out = vec8_get(params.out_strides, d);
        let c = rem / s_out;
        rem = rem % s_out;
        if (d == params.axis_h) {{ out_y = c; }}
        else if (d == params.axis_w) {{ out_x = c; }}
        else {{ base_in = base_in + c * vec8_get(params.in_strides, d); }}
    }}

    let in_h = vec8_get(params.in_shape, params.axis_h);
    let in_w = vec8_get(params.in_shape, params.axis_w);
    let sh = vec8_get(params.in_strides, params.axis_h);
    let sw = vec8_get(params.in_strides, params.axis_w);

    let y_real = clamp((f32(out_y) + 0.5) / params.scale_h - 0.5, 0.0, f32(in_h - 1u));
    let x_real = clamp((f32(out_x) + 0.5) / params.scale_w - 0.5, 0.0, f32(in_w - 1u));

    if (params.mode == 0u) {{
        // W3C WebNN nearest half-pixel: ceil(coord - 0.5), ties select smaller index
        let iy = u32(clamp(i32(ceil(y_real - 0.5)), 0, i32(in_h - 1u)));
        let ix = u32(clamp(i32(ceil(x_real - 0.5)), 0, i32(in_w - 1u)));
        let val = load_in_f32(base_in + iy * sh + ix * sw);
        return encode_f32_to_lane_bits(val, params.dtype);
    }}

    let y0 = u32(floor(y_real));
    let x0 = u32(floor(x_real));
    let y1 = min(y0 + 1u, in_h - 1u);
    let x1 = min(x0 + 1u, in_w - 1u);
    let dy = y_real - f32(y0);
    let dx = x_real - f32(x0);

    let v00 = load_in_f32(base_in + y0 * sh + x0 * sw);
    let v01 = load_in_f32(base_in + y0 * sh + x1 * sw);
    let v10 = load_in_f32(base_in + y1 * sh + x0 * sw);
    let v11 = load_in_f32(base_in + y1 * sh + x1 * sw);
    let top = v00 + (v01 - v00) * dx;
    let bot = v10 + (v11 - v10) * dx;
    let val = top + (bot - top) * dy;
    return encode_f32_to_lane_bits(val, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_resample2d(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = resample_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

const WGSL_RNN_HELPERS: &str = r#"
struct RnnCellParams {
    batch_size: u32,
    input_size: u32,
    hidden_size: u32,
    tensor_layout: u32,
    has_bias: u32,
    has_rec_bias: u32,
    has_peephole: u32,
    reset_after: u32,
    act0: u32,
    act1: u32,
    act2: u32,
    dtype: u32,
    input_offset: u32,
    hidden_in_offset: u32,
    hidden_out_offset: u32,
    cell_in_offset: u32,
    cell_out_offset: u32,
    weight_offset: u32,
    rec_weight_offset: u32,
    bias_offset: u32,
    rec_bias_offset: u32,
    peephole_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

fn rnn_act(x: f32, code: u32) -> f32 {
    if (code == 0u) { return max(0.0, x); }
    if (code == 1u) { return 1.0 / (1.0 + exp(-x)); }
    return safe_tanh_f32(x);
}
"#;

/// Emits `gruCell` WGSL compute shader (7 storage + 1 uniform = 8 bindings, supports `Zrn`/`Rzn` & `reset_after`).
pub fn emit_gru_cell_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
{WGSL_RNN_HELPERS}
@group(0) @binding(0) var<storage, read> x_buf: array<u32>;
@group(0) @binding(1) var<storage, read> w_buf: array<u32>;
@group(0) @binding(2) var<storage, read> rw_buf: array<u32>;
@group(0) @binding(3) var<storage, read> h_in_buf: array<u32>;
@group(0) @binding(4) var<storage, read> bias_buf: array<u32>;
@group(0) @binding(5) var<storage, read> rec_bias_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> h_out_buf: array<u32>;
@group(0) @binding(7) var<uniform> params: RnnCellParams;

fn ld_x(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(x_buf[idx / e], idx % e, params.dtype); }}
fn ld_w(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(w_buf[idx / e], idx % e, params.dtype); }}
fn ld_rw(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(rw_buf[idx / e], idx % e, params.dtype); }}
fn ld_h(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(h_in_buf[idx / e], idx % e, params.dtype); }}
fn ld_b(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(bias_buf[idx / e], idx % e, params.dtype); }}
fn ld_rb(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(rec_bias_buf[idx / e], idx % e, params.dtype); }}

fn gru_gate_idx(slot: u32) -> u32 {{
    // tensor_layout 0 = zrn (0=z, 1=r, 2=n); tensor_layout 1 = rzn (0=r, 1=z, 2=n)
    if (params.tensor_layout == 0u) {{ return slot; }}
    if (slot == 0u) {{ return 1u; }}
    if (slot == 1u) {{ return 0u; }}
    return 2u;
}}

fn gru_element(idx: u32) -> u32 {{
    let b = idx / params.hidden_size;
    let h = idx % params.hidden_size;
    let hs = params.hidden_size;
    let ins = params.input_size;

    let gz = gru_gate_idx(0u);
    let gr = gru_gate_idx(1u);
    let gn = gru_gate_idx(2u);

    var xz = 0.0; var xr = 0.0; var xn = 0.0;
    for (var i: u32 = 0u; i < ins; i = i + 1u) {{
        let xv = ld_x(params.input_offset + b * ins + i);
        xz = xz + xv * ld_w(params.weight_offset + (gz * hs + h) * ins + i);
        xr = xr + xv * ld_w(params.weight_offset + (gr * hs + h) * ins + i);
        xn = xn + xv * ld_w(params.weight_offset + (gn * hs + h) * ins + i);
    }}

    var hz = 0.0; var hr = 0.0; var hn = 0.0;
    for (var j: u32 = 0u; j < hs; j = j + 1u) {{
        let hv = ld_h(params.hidden_in_offset + b * hs + j);
        hz = hz + hv * ld_rw(params.rec_weight_offset + (gz * hs + h) * hs + j);
        hr = hr + hv * ld_rw(params.rec_weight_offset + (gr * hs + h) * hs + j);
        if (params.reset_after != 0u) {{
            hn = hn + hv * ld_rw(params.rec_weight_offset + (gn * hs + h) * hs + j);
        }}
    }}

    var bz = 0.0; var br = 0.0; var bn = 0.0;
    if (params.has_bias != 0u) {{
        bz = ld_b(params.bias_offset + gz * hs + h);
        br = ld_b(params.bias_offset + gr * hs + h);
        bn = ld_b(params.bias_offset + gn * hs + h);
    }}
    var rbz = 0.0; var rbr = 0.0; var rbn = 0.0;
    if (params.has_rec_bias != 0u) {{
        rbz = ld_rb(params.rec_bias_offset + gz * hs + h);
        rbr = ld_rb(params.rec_bias_offset + gr * hs + h);
        rbn = ld_rb(params.rec_bias_offset + gn * hs + h);
    }}

    let z_t = rnn_act(xz + hz + bz + rbz, params.act0);
    let r_t = rnn_act(xr + hr + br + rbr, params.act0);

    var n_rec = 0.0;
    if (params.reset_after != 0u) {{
        n_rec = r_t * (hn + rbn);
    }} else {{
        for (var j: u32 = 0u; j < hs; j = j + 1u) {{
            let hv_j = ld_h(params.hidden_in_offset + b * hs + j);
            var xr_j = 0.0;
            for (var i: u32 = 0u; i < ins; i = i + 1u) {{
                xr_j = xr_j + ld_x(params.input_offset + b * ins + i) * ld_w(params.weight_offset + (gr * hs + j) * ins + i);
            }}
            var hr_j = 0.0;
            for (var k: u32 = 0u; k < hs; k = k + 1u) {{
                hr_j = hr_j + ld_h(params.hidden_in_offset + b * hs + k) * ld_rw(params.rec_weight_offset + (gr * hs + j) * hs + k);
            }}
            let br_j = select(0.0, ld_b(params.bias_offset + gr * hs + j), params.has_bias != 0u);
            let rbr_j = select(0.0, ld_rb(params.rec_bias_offset + gr * hs + j), params.has_rec_bias != 0u);
            let r_j = rnn_act(xr_j + hr_j + br_j + rbr_j, params.act0);
            n_rec = n_rec + (r_j * hv_j) * ld_rw(params.rec_weight_offset + (gn * hs + h) * hs + j);
        }}
        n_rec = n_rec + rbn;
    }}

    let n_t = rnn_act(xn + bn + n_rec, params.act1);
    let h_prev = ld_h(params.hidden_in_offset + b * hs + h);
    let h_new = (1.0 - z_t) * n_t + z_t * h_prev;
    return encode_f32_to_lane_bits(h_new, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_gru_cell(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let total = params.batch_size * params.hidden_size;
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= total) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= total) {{ break; }}
        let bits = gru_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    h_out_buf[(params.hidden_out_offset / epw) + w] = packed;
}}
"#
    )
}

/// Emits `lstmCell` Pass 1 (`gates = X * W^T + H * R^T + bias + rec_bias`, f32 scratch `[B, 4*H]`).
pub fn emit_lstm_gates_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
{WGSL_RNN_HELPERS}
@group(0) @binding(0) var<storage, read> x_buf: array<u32>;
@group(0) @binding(1) var<storage, read> w_buf: array<u32>;
@group(0) @binding(2) var<storage, read> rw_buf: array<u32>;
@group(0) @binding(3) var<storage, read> h_in_buf: array<u32>;
@group(0) @binding(4) var<storage, read> bias_buf: array<u32>;
@group(0) @binding(5) var<storage, read> rec_bias_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> gates_out: array<f32>;
@group(0) @binding(7) var<uniform> params: RnnCellParams;

fn ld_x(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(x_buf[idx / e], idx % e, params.dtype); }}
fn ld_w(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(w_buf[idx / e], idx % e, params.dtype); }}
fn ld_rw(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(rw_buf[idx / e], idx % e, params.dtype); }}
fn ld_h(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(h_in_buf[idx / e], idx % e, params.dtype); }}
fn ld_b(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(bias_buf[idx / e], idx % e, params.dtype); }}
fn ld_rb(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(rec_bias_buf[idx / e], idx % e, params.dtype); }}

@compute @workgroup_size({workgroup_size})
fn webnn_lstm_gates(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let idx = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let total = params.batch_size * 4u * params.hidden_size;
    if (idx >= total) {{ return; }}
    let b = idx / (4u * params.hidden_size);
    let gh = idx % (4u * params.hidden_size);
    var acc = 0.0;
    for (var i: u32 = 0u; i < params.input_size; i = i + 1u) {{
        acc = acc + ld_x(params.input_offset + b * params.input_size + i) * ld_w(params.weight_offset + gh * params.input_size + i);
    }}
    for (var j: u32 = 0u; j < params.hidden_size; j = j + 1u) {{
        acc = acc + ld_h(params.hidden_in_offset + b * params.hidden_size + j) * ld_rw(params.rec_weight_offset + gh * params.hidden_size + j);
    }}
    if (params.has_bias != 0u) {{ acc = acc + ld_b(params.bias_offset + gh); }}
    if (params.has_rec_bias != 0u) {{ acc = acc + ld_rb(params.rec_bias_offset + gh); }}
    gates_out[idx] = acc;
}}
"#
    )
}

/// Emits `lstmCell` Pass 2 (`(gates, c_in, peephole) -> (h_out, c_out)`, 5 storage + 1 uniform).
pub fn emit_lstm_step_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
{WGSL_RNN_HELPERS}
@group(0) @binding(0) var<storage, read> gates_in: array<f32>;
@group(0) @binding(1) var<storage, read> c_in_buf: array<u32>;
@group(0) @binding(2) var<storage, read> peephole_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> h_out_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> c_out_buf: array<u32>;
@group(0) @binding(5) var<uniform> params: RnnCellParams;

fn ld_c(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(c_in_buf[idx / e], idx % e, params.dtype); }}
fn ld_p(idx: u32) -> f32 {{ let e = elems_per_word(params.dtype); return decode_f32_from_word(peephole_buf[idx / e], idx % e, params.dtype); }}

fn lstm_gate_slot(canonical: u32) -> u32 {{
    // canonical: 0=i, 1=o, 2=f, 3=g; tensor_layout 0=iofg, tensor_layout 1=ifgo
    if (params.tensor_layout == 0u) {{ return canonical; }}
    if (canonical == 0u) {{ return 0u; }}
    if (canonical == 1u) {{ return 3u; }}
    if (canonical == 2u) {{ return 1u; }}
    return 2u;
}}

fn lstm_step_elem(idx: u32) -> vec2<u32> {{
    let b = idx / params.hidden_size;
    let h = idx % params.hidden_size;
    let hs = params.hidden_size;
    let g_base = b * 4u * hs;

    let si = lstm_gate_slot(0u);
    let so = lstm_gate_slot(1u);
    let sf = lstm_gate_slot(2u);
    let sg = lstm_gate_slot(3u);

    let c_prev = ld_c(params.cell_in_offset + b * hs + h);
    var p_i = 0.0; var p_f = 0.0; var p_o = 0.0;
    if (params.has_peephole != 0u) {{
        p_i = ld_p(params.peephole_offset + h) * c_prev;
        p_f = ld_p(params.peephole_offset + 2u * hs + h) * c_prev;
    }}
    let i_t = rnn_act(gates_in[g_base + si * hs + h] + p_i, params.act0);
    let f_t = rnn_act(gates_in[g_base + sf * hs + h] + p_f, params.act0);
    let g_t = rnn_act(gates_in[g_base + sg * hs + h], params.act1);
    let c_new = f_t * c_prev + i_t * g_t;

    if (params.has_peephole != 0u) {{
        p_o = ld_p(params.peephole_offset + hs + h) * c_new;
    }}
    let o_t = rnn_act(gates_in[g_base + so * hs + h] + p_o, params.act0);
    let h_new = o_t * rnn_act(c_new, params.act2);
    return vec2<u32>(
        encode_f32_to_lane_bits(h_new, params.dtype),
        encode_f32_to_lane_bits(c_new, params.dtype)
    );
}}

@compute @workgroup_size({workgroup_size})
fn webnn_lstm_step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let total = params.batch_size * params.hidden_size;
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= total) {{ return; }}
    var packed_h = 0u;
    var packed_c = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= total) {{ break; }}
        let hc = lstm_step_elem(idx);
        packed_h = packed_h | (hc.x << (lane * shift_bits));
        packed_c = packed_c | (hc.y << (lane * shift_bits));
    }}
    h_out_buf[(params.hidden_out_offset / epw) + w] = packed_h;
    c_out_buf[(params.cell_out_offset / epw) + w] = packed_c;
}}
"#
    )
}
