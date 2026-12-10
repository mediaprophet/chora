//! WGSL compute emitters for elementwise unary, binary, comparison, logical, `where`,
//! activations, `cast`, `quantizeLinear`, and `dequantizeLinear` operators, plus
//! `etalon-wgsl-forge` lowering bridges.

use bytemuck::{Pod, Zeroable};
use etalon_wgsl_forge::{BuiltinKernel, Op as ForgeOp, Schedule, emit_wgsl, emit_wgsl_kernel};
use webnn_core::{BackendError, MlOp};

use super::codec::WGSL_CODEC_PREAMBLE;

/// Uniform parameters for elementwise unary, activation, and `cast` kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct UnaryParams {
    pub total_elems: u32,
    pub in_dtype: u32,
    pub out_dtype: u32,
    pub op_code: u32,
    pub param0: f32,
    pub param1: f32,
    pub min_lo: u32,
    pub min_hi: u32,
    pub max_lo: u32,
    pub max_hi: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform parameters for N-D broadcasted binary, comparison, logical, and `prelu` kernels.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BinaryParams {
    pub a_strides: [[u32; 4]; 2],
    pub b_strides: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub a_dtype: u32,
    pub b_dtype: u32,
    pub out_dtype: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform parameters for N-D broadcasted ternary `where(condition, true_val, false_val)`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct WhereParams {
    pub cond_strides: [[u32; 4]; 2],
    pub t_strides: [[u32; 4]; 2],
    pub f_strides: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub val_dtype: u32,
    pub _pad: u32,
}

/// Uniform parameters for `quantizeLinear` and `dequantizeLinear` (supports broadcast and block-wise quantization).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct QuantParams {
    pub in_strides: [[u32; 4]; 2],
    pub scale_strides: [[u32; 4]; 2],
    pub scale_blocks: [[u32; 4]; 2],
    pub zp_strides: [[u32; 4]; 2],
    pub zp_blocks: [[u32; 4]; 2],
    pub out_strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub in_dtype: u32,
    pub scale_dtype: u32,
    pub zp_dtype: u32,
    pub out_dtype: u32,
    pub is_dequant: u32,
    pub _pad: u32,
}

pub fn unary_op_code(op: &MlOp) -> Option<(u32, f32, f32)> {
    Some(match op {
        MlOp::Abs => (0, 0.0, 0.0),
        MlOp::Ceil => (1, 0.0, 0.0),
        MlOp::Cos => (2, 0.0, 0.0),
        MlOp::Erf => (3, 0.0, 0.0),
        MlOp::Exp => (4, 0.0, 0.0),
        MlOp::Floor => (5, 0.0, 0.0),
        MlOp::Identity => (6, 0.0, 0.0),
        MlOp::Log => (7, 0.0, 0.0),
        MlOp::Neg => (8, 0.0, 0.0),
        MlOp::Reciprocal => (9, 0.0, 0.0),
        MlOp::RoundEven => (10, 0.0, 0.0),
        MlOp::Sign => (11, 0.0, 0.0),
        MlOp::Sin => (12, 0.0, 0.0),
        MlOp::Sqrt => (13, 0.0, 0.0),
        MlOp::Tan => (14, 0.0, 0.0),
        MlOp::LogicalNot => (15, 0.0, 0.0),
        MlOp::IsNaN => (16, 0.0, 0.0),
        MlOp::IsInfinite => (17, 0.0, 0.0),
        MlOp::Clamp(o) => (18, o.min_value, o.max_value),
        MlOp::Elu(o) => (19, o.alpha, 0.0),
        MlOp::Gelu => (20, 0.0, 0.0),
        MlOp::HardSigmoid(o) => (21, o.alpha, o.beta),
        MlOp::HardSwish => (22, 0.0, 0.0),
        MlOp::LeakyRelu(o) => (23, o.alpha, 0.0),
        MlOp::Linear(o) => (24, o.alpha, o.beta),
        MlOp::Relu => (25, 0.0, 0.0),
        MlOp::Sigmoid => (26, 0.0, 0.0),
        MlOp::Softplus => (27, 0.0, 0.0),
        MlOp::Softsign => (28, 0.0, 0.0),
        MlOp::Tanh => (29, 0.0, 0.0),
        MlOp::Cast { .. } => (30, 0.0, 0.0),
        _ => return None,
    })
}

pub fn binary_op_code(op: &MlOp) -> Option<u32> {
    Some(match op {
        MlOp::Add => 0,
        MlOp::Sub => 1,
        MlOp::Mul => 2,
        MlOp::Div => 3,
        MlOp::Max => 4,
        MlOp::Min => 5,
        MlOp::Pow => 6,
        MlOp::Equal => 7,
        MlOp::NotEqual => 8,
        MlOp::Greater => 9,
        MlOp::GreaterOrEqual => 10,
        MlOp::Lesser => 11,
        MlOp::LesserOrEqual => 12,
        MlOp::LogicalAnd => 13,
        MlOp::LogicalOr => 14,
        MlOp::LogicalXor => 15,
        MlOp::PRelu => 16,
        _ => return None,
    })
}

/// Lowers `Add`/`Mul` to `etalon_wgsl_forge::emit_wgsl_kernel` or `AffineF32` via `emit_wgsl`.
pub fn emit_forge_fast_kernel(
    op: &MlOp,
    workgroup_size: u32,
) -> Result<Option<String>, BackendError> {
    let sched = Schedule::from_1d(workgroup_size, 1, 1);
    match op {
        MlOp::Add => emit_wgsl_kernel(&ForgeOp::ElementwiseAdd, &sched)
            .map(Some)
            .map_err(|e| BackendError::Compile(e.to_string())),
        MlOp::Mul => emit_wgsl_kernel(&ForgeOp::ElementwiseMul, &sched)
            .map(Some)
            .map_err(|e| BackendError::Compile(e.to_string())),
        MlOp::Linear(_) => emit_wgsl(&BuiltinKernel::AffineF32.spec(), sched)
            .map(|s| Some(s.source))
            .map_err(|e| BackendError::Compile(e.to_string())),
        _ => Ok(None),
    }
}

/// Emits the universal multi-dtype elementwise unary / activation / `cast` WGSL shader.
pub fn emit_unary_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct UnaryParams {{
    total_elems: u32,
    in_dtype: u32,
    out_dtype: u32,
    op_code: u32,
    param0: f32,
    param1: f32,
    min_lo: u32,
    min_hi: u32,
    max_lo: u32,
    max_hi: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> input_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: UnaryParams;

fn apply_unary_f32(x: f32, op: u32, p0: f32, p1: f32) -> f32 {{
    switch (op) {{
        case 0u: {{ return abs(x); }}
        case 1u: {{ return ceil(x); }}
        case 2u: {{ return cos_f32(x); }}
        case 3u: {{ return erf_f32(x); }}
        case 4u: {{ return exp(x); }}
        case 5u: {{ return floor(x); }}
        case 6u: {{ return x; }}
        case 7u: {{ return log(x); }}
        case 8u: {{ return -x; }}
        case 9u: {{ return 1.0 / x; }}
        case 10u: {{ return round(x); }}
        case 11u: {{ return sign_f32(x); }}
        case 12u: {{ return sin_f32(x); }}
        case 13u: {{ return sqrt(x); }}
        case 14u: {{ return tan_f32(x); }}
        case 18u: {{ return clamp(x, p0, p1); }}
        case 19u: {{ return select(p0 * (exp(x) - 1.0), x, x >= 0.0); }}
        case 20u: {{ return 0.5 * x * (1.0 + erf_f32(x * 0.70710678)); }}
        case 21u: {{ return clamp(x * p0 + p1, 0.0, 1.0); }}
        case 22u: {{ return x * clamp(x + 3.0, 0.0, 6.0) / 6.0; }}
        case 23u: {{ return select(p0 * x, x, x >= 0.0); }}
        case 24u: {{ return p0 * x + p1; }}
        case 25u: {{ return max(0.0, x); }}
        case 26u: {{ return 1.0 / (1.0 + exp(-x)); }}
        case 27u: {{ return select(log(1.0 + exp(x)), x + log(1.0 + exp(-x)), x > 20.0); }}
        case 28u: {{ return x / (1.0 + abs(x)); }}
        case 29u: {{ return safe_tanh_f32(x); }}
        default: {{ return x; }}
    }}
}}

fn compute_unary_lane(idx: u32) -> u32 {{
    let in_epw = elems_per_word(params.in_dtype);
    let in_word = input_buf[idx / in_epw];
    let in_lane = idx % in_epw;

    if (params.op_code == 15u) {{
        let v = decode_u32_from_word(in_word, in_lane, params.in_dtype);
        return select(1u, 0u, v != 0u);
    }}
    if (params.op_code == 16u) {{
        return select(0u, 1u, is_nan_raw(in_word, in_lane, params.in_dtype));
    }}
    if (params.op_code == 17u) {{
        return select(0u, 1u, is_inf_raw(in_word, in_lane, params.in_dtype));
    }}
    if (params.op_code == 30u) {{
        if (params.in_dtype == DTYPE_I32 || params.in_dtype == DTYPE_I8 || params.in_dtype == DTYPE_I4) {{
            let iv = decode_i32_from_word(in_word, in_lane, params.in_dtype);
            return encode_i32_to_lane_bits(iv, params.out_dtype);
        }}
        if (params.in_dtype == DTYPE_U32 || params.in_dtype == DTYPE_U8 || params.in_dtype == DTYPE_U4) {{
            let uv = decode_u32_from_word(in_word, in_lane, params.in_dtype);
            return encode_u32_to_lane_bits(uv, params.out_dtype);
        }}
        let fv = decode_f32_from_word(in_word, in_lane, params.in_dtype);
        if (params.out_dtype == DTYPE_I32 || params.out_dtype == DTYPE_I8 || params.out_dtype == DTYPE_I4) {{
            return encode_i32_to_lane_bits(i32(fv), params.out_dtype);
        }}
        if (params.out_dtype == DTYPE_U32 || params.out_dtype == DTYPE_U8 || params.out_dtype == DTYPE_U4) {{
            return encode_u32_to_lane_bits(u32(max(0.0, fv)), params.out_dtype);
        }}
        return encode_f32_to_lane_bits(fv, params.out_dtype);
    }}
    if (params.op_code == 0u || params.op_code == 8u || params.op_code == 11u || params.op_code == 18u || params.op_code == 25u) {{
        if (params.out_dtype == DTYPE_I32 || params.out_dtype == DTYPE_I8 || params.out_dtype == DTYPE_I4) {{
            let iv = decode_i32_from_word(in_word, in_lane, params.in_dtype);
            var r = iv;
            if (params.op_code == 0u) {{ r = abs(iv); }}
            else if (params.op_code == 8u) {{ r = -iv; }}
            else if (params.op_code == 11u) {{ r = select(select(0, 1, iv > 0), -1, iv < 0); }}
            else if (params.op_code == 18u) {{ r = clamp(iv, bitcast<i32>(params.min_lo), bitcast<i32>(params.max_lo)); }}
            else if (params.op_code == 25u) {{ r = max(0, iv); }}
            return encode_i32_to_lane_bits(r, params.out_dtype);
        }}
        if (params.out_dtype == DTYPE_U32 || params.out_dtype == DTYPE_U8 || params.out_dtype == DTYPE_U4) {{
            let uv = decode_u32_from_word(in_word, in_lane, params.in_dtype);
            var r = uv;
            if (params.op_code == 18u) {{ r = clamp(uv, params.min_lo, params.max_lo); }}
            return encode_u32_to_lane_bits(r, params.out_dtype);
        }}
    }}
    let x = decode_f32_from_word(in_word, in_lane, params.in_dtype);
    let y = apply_unary_f32(x, params.op_code, params.param0, params.param1);
    return encode_f32_to_lane_bits(y, params.out_dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_unary(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.in_dtype) || is_64bit_dtype(params.out_dtype)) {{
        if (w >= params.total_elems) {{ return; }}
        if (is_64bit_dtype(params.in_dtype) && is_64bit_dtype(params.out_dtype)) {{
            let lo = input_buf[w * 2u];
            let hi = input_buf[w * 2u + 1u];
            let v = vec2<u32>(lo, hi);
            let signed = params.in_dtype == DTYPE_I64;
            var res = v;
            if (params.op_code == 8u && signed) {{
                res = u64_sub(vec2<u32>(0u, 0u), v);
            }} else if (params.op_code == 0u && signed && (hi & 0x80000000u) != 0u) {{
                res = u64_sub(vec2<u32>(0u, 0u), v);
            }} else if (params.op_code == 11u) {{
                if (lo == 0u && hi == 0u) {{
                    res = vec2<u32>(0u, 0u);
                }} else if (signed && (hi & 0x80000000u) != 0u) {{
                    res = vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu);
                }} else {{
                    res = vec2<u32>(1u, 0u);
                }}
            }} else if (params.op_code == 18u) {{
                let mn = vec2<u32>(params.min_lo, params.min_hi);
                let mx = vec2<u32>(params.max_lo, params.max_hi);
                let lt_mn = select(u64_lt(v, mn), i64_lt(v, mn), signed);
                let r0 = select(v, mn, lt_mn);
                let gt_mx = select(u64_lt(mx, r0), i64_lt(mx, r0), signed);
                res = select(r0, mx, gt_mx);
            }}
            output_buf[w * 2u] = res.x;
            output_buf[w * 2u + 1u] = res.y;
        }} else if (is_64bit_dtype(params.out_dtype)) {{
            let in_epw = elems_per_word(params.in_dtype);
            let in_word = input_buf[w / in_epw];
            let in_lane = w % in_epw;
            if (params.in_dtype == DTYPE_I32 || params.in_dtype == DTYPE_I8 || params.in_dtype == DTYPE_I4) {{
                let iv = decode_i32_from_word(in_word, in_lane, params.in_dtype);
                output_buf[w * 2u] = bitcast<u32>(iv);
                output_buf[w * 2u + 1u] = select(0u, 0xFFFFFFFFu, iv < 0);
            }} else if (params.in_dtype == DTYPE_U32 || params.in_dtype == DTYPE_U8 || params.in_dtype == DTYPE_U4) {{
                let uv = decode_u32_from_word(in_word, in_lane, params.in_dtype);
                output_buf[w * 2u] = uv;
                output_buf[w * 2u + 1u] = 0u;
            }} else {{
                let fv = trunc(decode_f32_from_word(in_word, in_lane, params.in_dtype));
                let neg = fv < 0.0;
                let af = abs(fv);
                let hi_f = floor(af / 4294967296.0);
                let lo_f = af - hi_f * 4294967296.0;
                var u = vec2<u32>(u32(lo_f), u32(hi_f));
                if (neg) {{ u = u64_sub(vec2<u32>(0u, 0u), u); }}
                output_buf[w * 2u] = u.x;
                output_buf[w * 2u + 1u] = u.y;
            }}
        }} else {{
            // 64-bit input -> <=32-bit output: thread w writes 1 word of output
            let out_epw = elems_per_word(params.out_dtype);
            let shift_bits = lane_bit_shift(params.out_dtype);
            var packed = 0u;
            for (var lane: u32 = 0u; lane < out_epw; lane = lane + 1u) {{
                let idx = w * out_epw + lane;
                if (idx >= params.total_elems) {{ break; }}
                let lo = input_buf[idx * 2u];
                let hi = input_buf[idx * 2u + 1u];
                var bits = 0u;
                if (params.out_dtype == DTYPE_I32 || params.out_dtype == DTYPE_I8 || params.out_dtype == DTYPE_I4) {{
                    bits = encode_i32_to_lane_bits(bitcast<i32>(lo), params.out_dtype);
                }} else if (params.out_dtype == DTYPE_U32 || params.out_dtype == DTYPE_U8 || params.out_dtype == DTYPE_U4) {{
                    bits = encode_u32_to_lane_bits(lo, params.out_dtype);
                }} else {{
                    let neg = params.in_dtype == DTYPE_I64 && (hi & 0x80000000u) != 0u;
                    let mag = select(vec2<u32>(lo, hi), u64_sub(vec2<u32>(0u, 0u), vec2<u32>(lo, hi)), neg);
                    let fv = f32(mag.y) * 4294967296.0 + f32(mag.x);
                    bits = encode_f32_to_lane_bits(select(fv, -fv, neg), params.out_dtype);
                }}
                packed = packed | (bits << (lane * shift_bits));
            }}
            if (w * out_epw < params.total_elems) {{
                output_buf[w] = packed;
            }}
        }}
        return;
    }}

    let out_epw = elems_per_word(params.out_dtype);
    let shift_bits = lane_bit_shift(params.out_dtype);
    var packed = 0u;
    let base = w * out_epw;
    if (base >= params.total_elems) {{ return; }}
    for (var lane: u32 = 0u; lane < out_epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = compute_unary_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    output_buf[w] = packed;
}}
"#
    )
}

/// Emits the universal N-D broadcasted binary / comparison / logical / `prelu` WGSL shader.
pub fn emit_binary_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct BinaryParams {{
    a_strides: array<vec4<u32>, 2>,
    b_strides: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    a_dtype: u32,
    b_dtype: u32,
    out_dtype: u32,
    op_code: u32,
    _pad0: u32,
    _pad1: u32,
}};

@group(0) @binding(0) var<storage, read> a_buf: array<u32>;
@group(0) @binding(1) var<storage, read> b_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<u32>;
@group(0) @binding(3) var<uniform> params: BinaryParams;

fn safe_pow_f32(base: f32, exp_v: f32) -> f32 {{
    if (exp_v == 0.0) {{ return 1.0; }}
    if (exp_v == trunc(exp_v)) {{
        let ae = abs(exp_v);
        if (ae <= 64.0) {{
            var n = u32(ae);
            var b = base;
            var res = 1.0;
            loop {{
                if (n == 0u) {{ break; }}
                if ((n & 1u) != 0u) {{ res = res * b; }}
                n = n >> 1u;
                if (n > 0u) {{ b = b * b; }}
            }}
            if (exp_v < 0.0) {{ res = 1.0 / res; }}
            return res;
        }}
        if (base < 0.0) {{
            let p = pow(-base, exp_v);
            let odd = ae <= 16777216.0 && (u32(ae) & 1u) != 0u;
            return select(p, -p, odd);
        }}
    }}
    return pow(base, exp_v);
}}

fn compute_binary_lane(idx: u32) -> u32 {{
    let a_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.a_strides);
    let b_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.b_strides);

    if (is_64bit_dtype(params.a_dtype)) {{
        let av = vec2<u32>(a_buf[a_lin * 2u], a_buf[a_lin * 2u + 1u]);
        let bv = vec2<u32>(b_buf[b_lin * 2u], b_buf[b_lin * 2u + 1u]);
        let signed = params.a_dtype == DTYPE_I64;
        switch (params.op_code) {{
            case 7u: {{ return select(0u, 1u, av.x == bv.x && av.y == bv.y); }}
            case 8u: {{ return select(0u, 1u, av.x != bv.x || av.y != bv.y); }}
            case 9u: {{
                let lt = select(u64_lt(bv, av), i64_lt(bv, av), signed);
                return select(0u, 1u, lt);
            }}
            case 10u: {{
                let lt = select(u64_lt(av, bv), i64_lt(av, bv), signed);
                return select(1u, 0u, lt);
            }}
            case 11u: {{
                let lt = select(u64_lt(av, bv), i64_lt(av, bv), signed);
                return select(0u, 1u, lt);
            }}
            case 12u: {{
                let lt = select(u64_lt(bv, av), i64_lt(bv, av), signed);
                return select(1u, 0u, lt);
            }}
            default: {{ return 0u; }}
        }}
    }}

    let a_epw = elems_per_word(params.a_dtype);
    let b_epw = elems_per_word(params.b_dtype);
    let aw = a_buf[a_lin / a_epw];
    let al = a_lin % a_epw;
    let bw = b_buf[b_lin / b_epw];
    let bl = b_lin % b_epw;

    if (params.op_code >= 13u && params.op_code <= 15u) {{
        let av = decode_u32_from_word(aw, al, params.a_dtype) != 0u;
        let bv = decode_u32_from_word(bw, bl, params.b_dtype) != 0u;
        var r = false;
        if (params.op_code == 13u) {{ r = av && bv; }}
        else if (params.op_code == 14u) {{ r = av || bv; }}
        else {{ r = av != bv; }}
        return select(0u, 1u, r);
    }}

    let is_signed_int = params.a_dtype == DTYPE_I32 || params.a_dtype == DTYPE_I8 || params.a_dtype == DTYPE_I4;
    let is_unsigned_int = params.a_dtype == DTYPE_U32 || params.a_dtype == DTYPE_U8 || params.a_dtype == DTYPE_U4;

    if (is_signed_int) {{
        let ai = decode_i32_from_word(aw, al, params.a_dtype);
        let bi = decode_i32_from_word(bw, bl, params.b_dtype);
        if (params.op_code >= 7u && params.op_code <= 12u) {{
            var c = false;
            switch (params.op_code) {{
                case 7u: {{ c = ai == bi; }}
                case 8u: {{ c = ai != bi; }}
                case 9u: {{ c = ai > bi; }}
                case 10u: {{ c = ai >= bi; }}
                case 11u: {{ c = ai < bi; }}
                case 12u: {{ c = ai <= bi; }}
                default: {{ c = false; }}
            }}
            return select(0u, 1u, c);
        }}
        var ri = 0;
        switch (params.op_code) {{
            case 0u: {{ ri = ai + bi; }}
            case 1u: {{ ri = ai - bi; }}
            case 2u: {{ ri = ai * bi; }}
            case 3u: {{ ri = select(0, ai / bi, bi != 0); }}
            case 4u: {{ ri = max(ai, bi); }}
            case 5u: {{ ri = min(ai, bi); }}
            default: {{ ri = ai; }}
        }}
        return encode_i32_to_lane_bits(ri, params.out_dtype);
    }}

    if (is_unsigned_int) {{
        let au = decode_u32_from_word(aw, al, params.a_dtype);
        let bu = decode_u32_from_word(bw, bl, params.b_dtype);
        if (params.op_code >= 7u && params.op_code <= 12u) {{
            var c = false;
            switch (params.op_code) {{
                case 7u: {{ c = au == bu; }}
                case 8u: {{ c = au != bu; }}
                case 9u: {{ c = au > bu; }}
                case 10u: {{ c = au >= bu; }}
                case 11u: {{ c = au < bu; }}
                case 12u: {{ c = au <= bu; }}
                default: {{ c = false; }}
            }}
            return select(0u, 1u, c);
        }}
        var ru = 0u;
        switch (params.op_code) {{
            case 0u: {{ ru = au + bu; }}
            case 1u: {{ ru = au - bu; }}
            case 2u: {{ ru = au * bu; }}
            case 3u: {{ ru = select(0u, au / bu, bu != 0u); }}
            case 4u: {{ ru = max(au, bu); }}
            case 5u: {{ ru = min(au, bu); }}
            default: {{ ru = au; }}
        }}
        return encode_u32_to_lane_bits(ru, params.out_dtype);
    }}

    let af = decode_f32_from_word(aw, al, params.a_dtype);
    let bf = decode_f32_from_word(bw, bl, params.b_dtype);
    if (params.op_code >= 7u && params.op_code <= 12u) {{
        var c = false;
        switch (params.op_code) {{
            case 7u: {{ c = af == bf; }}
            case 8u: {{ c = af != bf; }}
            case 9u: {{ c = af > bf; }}
            case 10u: {{ c = af >= bf; }}
            case 11u: {{ c = af < bf; }}
            case 12u: {{ c = af <= bf; }}
            default: {{ c = false; }}
        }}
        return select(0u, 1u, c);
    }}
    var rf = 0.0;
    switch (params.op_code) {{
        case 0u: {{ rf = af + bf; }}
        case 1u: {{ rf = af - bf; }}
        case 2u: {{ rf = af * bf; }}
        case 3u: {{ rf = af / bf; }}
        case 4u: {{ rf = max(af, bf); }}
        case 5u: {{ rf = min(af, bf); }}
        case 6u: {{ rf = safe_pow_f32(af, bf); }}
        case 16u: {{ rf = select(af * bf, af, af >= 0.0); }}
        default: {{ rf = af; }}
    }}
    return encode_f32_to_lane_bits(rf, params.out_dtype);
}}

@compute @workgroup_size({workgroup_size})
fn webnn_binary(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.out_dtype)) {{
        if (w >= params.total_elems) {{ return; }}
        let a_lin = flat_to_linear_offset(w, params.rank, params.out_strides, params.a_strides);
        let b_lin = flat_to_linear_offset(w, params.rank, params.out_strides, params.b_strides);
        let av = vec2<u32>(a_buf[a_lin * 2u], a_buf[a_lin * 2u + 1u]);
        let bv = vec2<u32>(b_buf[b_lin * 2u], b_buf[b_lin * 2u + 1u]);
        var res = av;
        let signed = params.out_dtype == DTYPE_I64;
        switch (params.op_code) {{
            case 0u: {{ res = u64_add(av, bv); }}
            case 1u: {{ res = u64_sub(av, bv); }}
            case 2u: {{ res = u64_mul(av, bv); }}
            case 4u: {{
                let lt = select(u64_lt(av, bv), i64_lt(av, bv), signed);
                res = select(av, bv, lt);
            }}
            case 5u: {{
                let lt = select(u64_lt(av, bv), i64_lt(av, bv), signed);
                res = select(bv, av, lt);
            }}
            case 16u: {{
                let neg_a = signed && (av.y & 0x80000000u) != 0u;
                res = select(av, u64_mul(av, bv), neg_a);
            }}
            default: {{ res = av; }}
        }}
        output_buf[w * 2u] = res.x;
        output_buf[w * 2u + 1u] = res.y;
        return;
    }}

    let out_epw = elems_per_word(params.out_dtype);
    let shift_bits = lane_bit_shift(params.out_dtype);
    let base = w * out_epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < out_epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = compute_binary_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    output_buf[w] = packed;
}}
"#
    )
}

/// Emits N-D broadcasted `where(condition, true_value, false_value)` WGSL shader.
pub fn emit_where_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct WhereParams {{
    cond_strides: array<vec4<u32>, 2>,
    t_strides: array<vec4<u32>, 2>,
    f_strides: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    val_dtype: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<storage, read> cond_buf: array<u32>;
@group(0) @binding(1) var<storage, read> t_buf: array<u32>;
@group(0) @binding(2) var<storage, read> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: WhereParams;

@compute @workgroup_size({workgroup_size})
fn webnn_where(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    if (is_64bit_dtype(params.val_dtype)) {{
        if (w >= params.total_elems) {{ return; }}
        let c_lin = flat_to_linear_offset(w, params.rank, params.out_strides, params.cond_strides);
        let t_lin = flat_to_linear_offset(w, params.rank, params.out_strides, params.t_strides);
        let f_lin = flat_to_linear_offset(w, params.rank, params.out_strides, params.f_strides);
        let cond_b = (cond_buf[c_lin >> 2u] >> ((c_lin & 3u) * 8u)) & 0xFFu;
        if (cond_b != 0u) {{
            output_buf[w * 2u] = t_buf[t_lin * 2u];
            output_buf[w * 2u + 1u] = t_buf[t_lin * 2u + 1u];
        }} else {{
            output_buf[w * 2u] = f_buf[f_lin * 2u];
            output_buf[w * 2u + 1u] = f_buf[f_lin * 2u + 1u];
        }}
        return;
    }}

    let epw = elems_per_word(params.val_dtype);
    let shift_bits = lane_bit_shift(params.val_dtype);
    let mask = select((1u << shift_bits) - 1u, 0xFFFFFFFFu, shift_bits == 0u);
    let base = w * epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let c_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.cond_strides);
        let t_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.t_strides);
        let f_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.f_strides);
        let cond_b = (cond_buf[c_lin >> 2u] >> ((c_lin & 3u) * 8u)) & 0xFFu;
        let t_bits = (t_buf[t_lin / epw] >> ((t_lin % epw) * shift_bits)) & mask;
        let f_bits = (f_buf[f_lin / epw] >> ((f_lin % epw) * shift_bits)) & mask;
        let chosen = select(f_bits, t_bits, cond_b != 0u);
        packed = packed | (chosen << (lane * shift_bits));
    }}
    output_buf[w] = packed;
}}
"#
    )
}

/// Emits `quantizeLinear` and `dequantizeLinear` WGSL shader with N-D broadcast scale & zero_point.
pub fn emit_quantize_wgsl(workgroup_size: u32) -> String {
    format!(
        r#"{WGSL_CODEC_PREAMBLE}
struct QuantParams {{
    in_strides: array<vec4<u32>, 2>,
    scale_strides: array<vec4<u32>, 2>,
    scale_blocks: array<vec4<u32>, 2>,
    zp_strides: array<vec4<u32>, 2>,
    zp_blocks: array<vec4<u32>, 2>,
    out_strides: array<vec4<u32>, 2>,
    rank: u32,
    total_elems: u32,
    in_dtype: u32,
    scale_dtype: u32,
    zp_dtype: u32,
    out_dtype: u32,
    is_dequant: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read> scale_buf: array<u32>;
@group(0) @binding(2) var<storage, read> zp_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<u32>;
@group(0) @binding(4) var<uniform> params: QuantParams;

fn flat_to_blocked_offset(
    flat_idx: u32,
    rank: u32,
    out_strides: array<vec4<u32>, 2>,
    target_strides: array<vec4<u32>, 2>,
    block_sizes: array<vec4<u32>, 2>,
) -> u32 {{
    var rem = flat_idx;
    var offset = 0u;
    for (var d: u32 = 0u; d < rank; d = d + 1u) {{
        let s_out = vec8_get(out_strides, d);
        let coord = rem / s_out;
        rem = rem % s_out;
        let blk = max(vec8_get(block_sizes, d), 1u);
        offset = offset + (coord / blk) * vec8_get(target_strides, d);
    }}
    return offset;
}}

fn compute_quant_lane(idx: u32) -> u32 {{
    let in_lin = flat_to_linear_offset(idx, params.rank, params.out_strides, params.in_strides);
    let sc_lin = flat_to_blocked_offset(idx, params.rank, params.out_strides, params.scale_strides, params.scale_blocks);
    let zp_lin = flat_to_blocked_offset(idx, params.rank, params.out_strides, params.zp_strides, params.zp_blocks);

    let in_epw = elems_per_word(params.in_dtype);
    let sc_epw = elems_per_word(params.scale_dtype);
    let zp_epw = elems_per_word(params.zp_dtype);

    let in_w = in_buf[in_lin / in_epw];
    let in_l = in_lin % in_epw;
    let zp_w = zp_buf[zp_lin / zp_epw];
    let zp_l = zp_lin % zp_epw;
    let s = decode_f32_from_word(scale_buf[sc_lin / sc_epw], sc_lin % sc_epw, params.scale_dtype);

    let in_is_si = params.in_dtype == DTYPE_I32 || params.in_dtype == DTYPE_I8 || params.in_dtype == DTYPE_I4;
    let in_is_ui = params.in_dtype == DTYPE_U32 || params.in_dtype == DTYPE_U8 || params.in_dtype == DTYPE_U4;
    let zp_is_si = params.zp_dtype == DTYPE_I32 || params.zp_dtype == DTYPE_I8 || params.zp_dtype == DTYPE_I4;
    let zp_is_ui = params.zp_dtype == DTYPE_U32 || params.zp_dtype == DTYPE_U8 || params.zp_dtype == DTYPE_U4;
    let out_is_si = params.out_dtype == DTYPE_I32 || params.out_dtype == DTYPE_I8 || params.out_dtype == DTYPE_I4;
    let out_is_ui = params.out_dtype == DTYPE_U32 || params.out_dtype == DTYPE_U8 || params.out_dtype == DTYPE_U4;

    if (params.is_dequant != 0u) {{
        var diff = 0.0;
        if (in_is_si && zp_is_si) {{
            diff = f32(decode_i32_from_word(in_w, in_l, params.in_dtype) - decode_i32_from_word(zp_w, zp_l, params.zp_dtype));
        }} else if (in_is_ui && zp_is_ui) {{
            let au = decode_u32_from_word(in_w, in_l, params.in_dtype);
            let zu = decode_u32_from_word(zp_w, zp_l, params.zp_dtype);
            diff = select(-f32(zu - au), f32(au - zu), au >= zu);
        }} else {{
            let x = decode_f32_from_word(in_w, in_l, params.in_dtype);
            let zp = decode_f32_from_word(zp_w, zp_l, params.zp_dtype);
            diff = x - zp;
        }}
        return encode_f32_to_lane_bits(diff * s, params.out_dtype);
    }} else {{
        let x = decode_f32_from_word(in_w, in_l, params.in_dtype);
        if (out_is_si && zp_is_si) {{
            let zp_i = decode_i32_from_word(zp_w, zp_l, params.zp_dtype);
            let q_i = quant_div_round_i32(x, s);
            return encode_i32_to_lane_bits(q_i + zp_i, params.out_dtype);
        }}
        if (out_is_ui && zp_is_ui) {{
            let zp_u = decode_u32_from_word(zp_w, zp_l, params.zp_dtype);
            let q_i = quant_div_round_i32(x, s);
            let res_u = select(zp_u - u32(-q_i), zp_u + u32(q_i), q_i >= 0);
            return encode_u32_to_lane_bits(res_u, params.out_dtype);
        }}
        let q_f = round(x / s);
        let zp = decode_f32_from_word(zp_w, zp_l, params.zp_dtype);
        return encode_f32_to_lane_bits(q_f + zp, params.out_dtype);
    }}
}}

@compute @workgroup_size({workgroup_size})
fn webnn_quantize(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let w = gid.y * (nwg.x * {workgroup_size}u) + gid.x;
    let out_epw = elems_per_word(params.out_dtype);
    let shift_bits = lane_bit_shift(params.out_dtype);
    let base = w * out_epw;
    if (base >= params.total_elems) {{ return; }}
    var packed = 0u;
    for (var lane: u32 = 0u; lane < out_epw; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.total_elems) {{ break; }}
        let bits = compute_quant_lane(idx);
        packed = packed | (bits << (lane * shift_bits));
    }}
    output_buf[w] = packed;
}}
"#
    )
}
