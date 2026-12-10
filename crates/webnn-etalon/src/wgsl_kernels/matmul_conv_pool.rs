//! WGSL compute emitters for `matmul`, `gemm`, `conv2d`, `convTranspose2d`, `pool2d`,
//! `FusedConv2d`, `FusedGemm`, and `FusedMatmulAdd`, plus `etalon-wgsl-forge` CoopMat/Builtin bridges.

use bytemuck::{Pod, Zeroable};
use etalon_wgsl_forge::{
    BuiltinKernel, CoopMatShape, Op as ForgeOp, Schedule, emit_wgsl, emit_wgsl_kernel,
    matmul_tc_wgsl_tiled, should_use_coopmat,
};
use webnn_core::{BackendError, FusedActivation};

use super::codec::WGSL_CODEC_PREAMBLE;

/// Encodes an optional [`FusedActivation`] into `(act_code, param0, param1)` for WGSL shaders.
pub fn encode_fused_activation(act: Option<&FusedActivation>) -> (u32, f32, f32) {
    match act {
        None => (0, 0.0, 0.0),
        Some(FusedActivation::Relu) => (1, 0.0, 0.0),
        Some(FusedActivation::Clamp(o)) => (2, o.min_value, o.max_value),
        Some(FusedActivation::Sigmoid) => (3, 0.0, 0.0),
        Some(FusedActivation::LeakyRelu(o)) => (4, o.alpha, 0.0),
        Some(FusedActivation::HardSwish) => (5, 0.0, 0.0),
        Some(FusedActivation::Tanh) => (6, 0.0, 0.0),
        Some(FusedActivation::Gelu) => (7, 0.0, 0.0),
        Some(FusedActivation::Elu(o)) => (8, o.alpha, 0.0),
        Some(FusedActivation::Linear(o)) => (9, o.alpha, o.beta),
    }
}

/// Selects between `etalon-wgsl-forge`'s `BuiltinKernel::Gemm`, `Op::MatMul`, or `matmul_tc_wgsl_tiled`
/// for 2D F32 dense matrix multiplication.
pub fn emit_forge_matmul_wgsl(
    m: u32,
    n: u32,
    k: u32,
    allow_coopmat: bool,
    workgroup_size: u32,
) -> Result<String, BackendError> {
    let mut sched = Schedule::from_1d(workgroup_size, 1, 1);
    sched.tile.m = m;
    sched.tile.n = n;
    sched.tile.k = k;

    if allow_coopmat && should_use_coopmat(&CoopMatShape::f32_8x8x8(m, n, k)) {
        return Ok(matmul_tc_wgsl_tiled());
    }
    if m <= 4 {
        return emit_wgsl_kernel(
            &ForgeOp::MatMul {
                tc: false,
                transpose_b: false,
            },
            &sched,
        )
        .map_err(|e| BackendError::Compile(e.to_string()));
    }
    emit_wgsl(&BuiltinKernel::Gemm.spec(), sched)
        .map(|g| g.source)
        .map_err(|e| BackendError::Compile(e.to_string()))
}

const WGSL_FUSED_ACT_FN: &str = r#"
fn apply_fused_act(x: f32, act: u32, p0: f32, p1: f32) -> f32 {
    switch (act) {
        case 1u: { return max(0.0, x); }
        case 2u: { return clamp(x, p0, p1); }
        case 3u: { return 1.0 / (1.0 + exp(-x)); }
        case 4u: { return select(p0 * x, x, x >= 0.0); }
        case 5u: { return x * clamp(x + 3.0, 0.0, 6.0) / 6.0; }
        case 6u: { return safe_tanh_f32(x); }
        case 7u: { return 0.5 * x * (1.0 + erf_f32(x * 0.70710678)); }
        case 8u: { return select(p0 * (exp(x) - 1.0), x, x >= 0.0); }
        case 9u: { return p0 * x + p1; }
        default: { return x; }
    }
}
"#;

/// Uniform parameters for batched `matmul`, `gemm`, `FusedGemm`, and `FusedMatmulAdd`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GemmParams {
    pub a_batch_strides: [[u32; 4]; 2],
    pub b_batch_strides: [[u32; 4]; 2],
    pub c_strides: [[u32; 4]; 2],
    pub out_batch_strides: [[u32; 4]; 2],
    pub batch_count: u32,
    pub batch_rank: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_transpose: u32,
    pub b_transpose: u32,
    pub has_c: u32,
    pub alpha: f32,
    pub beta: f32,
    pub a_dtype: u32,
    pub b_dtype: u32,
    pub c_dtype: u32,
    pub out_dtype: u32,
    pub act_code: u32,
    pub _pad: u32,
    pub act_p0: f32,
    pub act_p1: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Uniform parameters for `conv2d` and `convTranspose2d` (with optional bias + fused activation).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Conv2dParams {
    pub batch: u32,
    pub in_c: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_c: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub k_h: u32,
    pub k_w: u32,
    pub pad_top: u32,
    pub pad_left: u32,
    pub stride_h: u32,
    pub stride_w: u32,
    pub dil_h: u32,
    pub dil_w: u32,
    pub groups: u32,
    pub input_layout: u32,  // 0 = NCHW, 1 = NHWC
    pub filter_layout: u32, // Conv2d: 0=OIHW,1=HWIO,2=OHWI,3=IHWO; ConvT: 0=IOHW,1=HWOI,2=OHWI
    pub has_bias: u32,
    pub dtype: u32,
    pub act_code: u32,
    pub is_transpose: u32,
    pub act_p0: f32,
    pub act_p1: f32,
}

/// Uniform parameters for `averagePool2d`, `l2Pool2d`, and `maxPool2d`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Pool2dParams {
    pub batch: u32,
    pub channels: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub k_h: u32,
    pub k_w: u32,
    pub pad_top: u32,
    pub pad_left: u32,
    pub stride_h: u32,
    pub stride_w: u32,
    pub dil_h: u32,
    pub dil_w: u32,
    pub tensor_layout: u32, // 0 = NCHW, 1 = NHWC
    pub pool_kind: u32,     // 0 = avg, 1 = l2, 2 = max
    pub dtype: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Emits batched `matmul` / `gemm` / `FusedGemm` / `FusedMatmulAdd` WGSL shader.
pub fn emit_gemm_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
{WGSL_FUSED_ACT_FN}
struct GemmParams {{
    a_batch_strides: array<vec4<u32>, 2>,
    b_batch_strides: array<vec4<u32>, 2>,
    c_strides: array<vec4<u32>, 2>,
    out_batch_strides: array<vec4<u32>, 2>,
    batch_count: u32,
    batch_rank: u32,
    m: u32,
    n: u32,
    k: u32,
    a_transpose: u32,
    b_transpose: u32,
    has_c: u32,
    alpha: f32,
    beta: f32,
    a_dtype: u32,
    b_dtype: u32,
    c_dtype: u32,
    out_dtype: u32,
    act_code: u32,
    _pad: u32,
    act_p0: f32,
    act_p1: f32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<storage, read> a_buf: array<u32>;
@group(0) @binding(1) var<storage, read> b_buf: array<u32>;
@group(0) @binding(2) var<storage, read> c_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: GemmParams;

fn load_a_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.a_dtype);
    return decode_f32_from_word(a_buf[idx / epw], idx % epw, params.a_dtype);
}}

fn load_b_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.b_dtype);
    return decode_f32_from_word(b_buf[idx / epw], idx % epw, params.b_dtype);
}}

fn load_c_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.c_dtype);
    return decode_f32_from_word(c_buf[idx / epw], idx % epw, params.c_dtype);
}}

fn gemm_element(flat_idx: u32) -> u32 {{
    let mn = params.m * params.n;
    let batch_idx = flat_idx / mn;
    let rem_mn = flat_idx % mn;
    let row = rem_mn / params.n;
    let col = rem_mn % params.n;

    var a_batch_off = 0u;
    var b_batch_off = 0u;
    if (params.batch_rank > 0u) {{
        a_batch_off = flat_to_linear_offset(batch_idx, params.batch_rank, params.out_batch_strides, params.a_batch_strides);
        b_batch_off = flat_to_linear_offset(batch_idx, params.batch_rank, params.out_batch_strides, params.b_batch_strides);
    }}

    var acc = 0.0;
    for (var kk: u32 = 0u; kk < params.k; kk = kk + 1u) {{
        let a_idx = select(
            a_batch_off + row * params.k + kk,
            a_batch_off + kk * params.m + row,
            params.a_transpose != 0u
        );
        let b_idx = select(
            b_batch_off + kk * params.n + col,
            b_batch_off + col * params.k + kk,
            params.b_transpose != 0u
        );
        acc = acc + load_a_f32(a_idx) * load_b_f32(b_idx);
    }}

    var val = params.alpha * acc;
    if (params.has_c != 0u) {{
        let c_lin = row * vec8_get(params.c_strides, 0u) + col * vec8_get(params.c_strides, 1u);
        val = val + params.beta * load_c_f32(c_lin);
    }}
    val = apply_fused_act(val, params.act_code, params.act_p0, params.act_p1);
    return encode_f32_to_lane_bits(val, params.out_dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_gemm(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let total = params.batch_count * params.m * params.n;
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.out_dtype);
    let shift_bits = lane_bit_shift(params.out_dtype);
    let base = w * epw;
    if (base >= total) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= total) {{ break; }}
        let bits = gemm_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `conv2d`, `convTranspose2d`, and `FusedConv2d` WGSL compute shader.
pub fn emit_conv2d_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
{WGSL_FUSED_ACT_FN}
struct Conv2dParams {{
    batch: u32,
    in_c: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    k_h: u32,
    k_w: u32,
    pad_top: u32,
    pad_left: u32,
    stride_h: u32,
    stride_w: u32,
    dil_h: u32,
    dil_w: u32,
    groups: u32,
    input_layout: u32,
    filter_layout: u32,
    has_bias: u32,
    dtype: u32,
    act_code: u32,
    is_transpose: u32,
    act_p0: f32,
    act_p1: f32,
}};

@group(0) @binding(0) var<storage, read> input_buf: array<u32>;
@group(0) @binding(1) var<storage, read> filter_buf: array<u32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: Conv2dParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(input_buf[idx / epw], idx % epw, params.dtype);
}}

fn load_flt_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(filter_buf[idx / epw], idx % epw, params.dtype);
}}

fn load_bias_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(bias_buf[idx / epw], idx % epw, params.dtype);
}}

fn input_linear(n: u32, c: u32, h: u32, w: u32) -> u32 {{
    if (params.input_layout == 0u) {{
        return ((n * params.in_c + c) * params.in_h + h) * params.in_w + w;
    }} else {{
        return ((n * params.in_h + h) * params.in_w + w) * params.in_c + c;
    }}
}}

fn filter_linear_conv2d(oc: u32, ic_g: u32, kh: u32, kw: u32, ic_per_g: u32) -> u32 {{
    switch (params.filter_layout) {{
        case 0u: {{ // OIHW
            return ((oc * ic_per_g + ic_g) * params.k_h + kh) * params.k_w + kw;
        }}
        case 1u: {{ // HWIO
            return ((kh * params.k_w + kw) * ic_per_g + ic_g) * params.out_c + oc;
        }}
        case 2u: {{ // OHWI
            return ((oc * params.k_h + kh) * params.k_w + kw) * ic_per_g + ic_g;
        }}
        default: {{ // IHWO
            return ((ic_g * params.k_h + kh) * params.k_w + kw) * params.out_c + oc;
        }}
    }}
}}

fn filter_linear_conv_t(ic_total: u32, oc_g: u32, kh: u32, kw: u32, oc_per_g: u32) -> u32 {{
    switch (params.filter_layout) {{
        case 0u: {{ // IOHW
            return ((ic_total * oc_per_g + oc_g) * params.k_h + kh) * params.k_w + kw;
        }}
        case 1u: {{ // HWOI
            return ((kh * params.k_w + kw) * oc_per_g + oc_g) * params.in_c + ic_total;
        }}
        default: {{ // OHWI
            return ((oc_g * params.k_h + kh) * params.k_w + kw) * params.in_c + ic_total;
        }}
    }}
}}

fn conv_element(flat_idx: u32) -> u32 {{
    var n = 0u;
    var oc = 0u;
    var oh = 0u;
    var ow = 0u;
    if (params.input_layout == 0u) {{
        let hw = params.out_h * params.out_w;
        let chw = params.out_c * hw;
        n = flat_idx / chw;
        let rem1 = flat_idx % chw;
        oc = rem1 / hw;
        let rem2 = rem1 % hw;
        oh = rem2 / params.out_w;
        ow = rem2 % params.out_w;
    }} else {{
        let wc = params.out_w * params.out_c;
        let hwc = params.out_h * wc;
        n = flat_idx / hwc;
        let rem1 = flat_idx % hwc;
        oh = rem1 / wc;
        let rem2 = rem1 % wc;
        ow = rem2 / params.out_c;
        oc = rem2 % params.out_c;
    }}

    let oc_per_g = params.out_c / params.groups;
    let ic_per_g = params.in_c / params.groups;
    let g = oc / oc_per_g;
    let oc_local = oc % oc_per_g;

    var acc = 0.0;
    if (params.is_transpose == 0u) {{
        for (var ic_g: u32 = 0u; ic_g < ic_per_g; ic_g = ic_g + 1u) {{
            let ic = g * ic_per_g + ic_g;
            for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {{
                let ih_s = i32(oh * params.stride_h + kh * params.dil_h) - i32(params.pad_top);
                if (ih_s < 0 || u32(ih_s) >= params.in_h) {{ continue; }}
                let ih = u32(ih_s);
                for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {{
                    let iw_s = i32(ow * params.stride_w + kw * params.dil_w) - i32(params.pad_left);
                    if (iw_s < 0 || u32(iw_s) >= params.in_w) {{ continue; }}
                    let iw = u32(iw_s);
                    let in_v = load_in_f32(input_linear(n, ic, ih, iw));
                    let f_v = load_flt_f32(filter_linear_conv2d(oc, ic_g, kh, kw, ic_per_g));
                    acc = acc + in_v * f_v;
                }}
            }}
        }}
    }} else {{
        for (var ic_g: u32 = 0u; ic_g < ic_per_g; ic_g = ic_g + 1u) {{
            let ic = g * ic_per_g + ic_g;
            for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {{
                let h_num = i32(oh + params.pad_top) - i32(kh * params.dil_h);
                if (h_num < 0 || (h_num % i32(params.stride_h)) != 0) {{ continue; }}
                let ih = u32(h_num) / params.stride_h;
                if (ih >= params.in_h) {{ continue; }}
                for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {{
                    let w_num = i32(ow + params.pad_left) - i32(kw * params.dil_w);
                    if (w_num < 0 || (w_num % i32(params.stride_w)) != 0) {{ continue; }}
                    let iw = u32(w_num) / params.stride_w;
                    if (iw >= params.in_w) {{ continue; }}
                    let in_v = load_in_f32(input_linear(n, ic, ih, iw));
                    let f_v = load_flt_f32(filter_linear_conv_t(ic, oc_local, kh, kw, oc_per_g));
                    acc = acc + in_v * f_v;
                }}
            }}
        }}
    }}

    if (params.has_bias != 0u) {{
        acc = acc + load_bias_f32(oc);
    }}
    acc = apply_fused_act(acc, params.act_code, params.act_p0, params.act_p1);
    return encode_f32_to_lane_bits(acc, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_conv2d(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let total = params.batch * params.out_c * params.out_h * params.out_w;
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= total) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= total) {{ break; }}
        let bits = conv_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}

/// Emits `averagePool2d`, `l2Pool2d`, and `maxPool2d` WGSL compute shader.
pub fn emit_pool2d_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct Pool2dParams {{
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    k_h: u32,
    k_w: u32,
    pad_top: u32,
    pad_left: u32,
    stride_h: u32,
    stride_w: u32,
    dil_h: u32,
    dil_w: u32,
    tensor_layout: u32,
    pool_kind: u32,
    dtype: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<storage, read> input_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: Pool2dParams;

fn load_in_f32(idx: u32) -> f32 {{
    let epw = elems_per_word(params.dtype);
    return decode_f32_from_word(input_buf[idx / epw], idx % epw, params.dtype);
}}

fn input_linear(n: u32, c: u32, h: u32, w: u32) -> u32 {{
    if (params.tensor_layout == 0u) {{
        return ((n * params.channels + c) * params.in_h + h) * params.in_w + w;
    }} else {{
        return ((n * params.in_h + h) * params.in_w + w) * params.channels + c;
    }}
}}

fn pool_element(flat_idx: u32) -> u32 {{
    var n = 0u;
    var c = 0u;
    var oh = 0u;
    var ow = 0u;
    if (params.tensor_layout == 0u) {{
        let hw = params.out_h * params.out_w;
        let chw = params.channels * hw;
        n = flat_idx / chw;
        let r1 = flat_idx % chw;
        c = r1 / hw;
        let r2 = r1 % hw;
        oh = r2 / params.out_w;
        ow = r2 % params.out_w;
    }} else {{
        let wc = params.out_w * params.channels;
        let hwc = params.out_h * wc;
        n = flat_idx / hwc;
        let r1 = flat_idx % hwc;
        oh = r1 / wc;
        let r2 = r1 % wc;
        ow = r2 / params.channels;
        c = r2 % params.channels;
    }}

    var acc = 0.0;
    var count = 0u;
    var has_val = false;
    for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {{
        let ih_s = i32(oh * params.stride_h + kh * params.dil_h) - i32(params.pad_top);
        if (ih_s < 0 || u32(ih_s) >= params.in_h) {{ continue; }}
        let ih = u32(ih_s);
        for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {{
            let iw_s = i32(ow * params.stride_w + kw * params.dil_w) - i32(params.pad_left);
            if (iw_s < 0 || u32(iw_s) >= params.in_w) {{ continue; }}
            let iw = u32(iw_s);
            let v = load_in_f32(input_linear(n, c, ih, iw));
            if (params.pool_kind == 2u) {{
                if (!has_val || v > acc || v != v) {{
                    acc = v;
                    has_val = true;
                }}
            }} else if (params.pool_kind == 1u) {{
                acc = acc + v * v;
                count = count + 1u;
            }} else {{
                acc = acc + v;
                count = count + 1u;
            }}
        }}
    }}

    var out_v = acc;
    if (params.pool_kind == 0u) {{
        out_v = select(0.0, acc / f32(count), count > 0u);
    }} else if (params.pool_kind == 1u) {{
        out_v = sqrt(acc);
    }}
    return encode_f32_to_lane_bits(out_v, params.dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_pool2d(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let total = params.batch * params.channels * params.out_h * params.out_w;
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let epw = elems_per_word(params.dtype);
    let shift_bits = lane_bit_shift(params.dtype);
    let base = w * epw;
    if (base >= total) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= total) {{ break; }}
        let bits = pool_element(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    out_buf[w] = packed;
}}
"#
    )
}
