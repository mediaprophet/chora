//! Shared WGSL multi-dtype packing/unpacking codec (`array<u32>` storage representation)
//! and Rust-side shape/stride uniform layout helpers.

use bytemuck::{Pod, Zeroable};
use webnn_core::MlOperandDataType;

/// Maximum tensor rank supported by W3C WebNN and our WGSL uniform stride descriptors.
pub const MAX_RANK: usize = 8;

/// Numeric tag matching the `DTYPE_*` constants inside [`WGSL_CODEC_PREAMBLE`].
#[inline]
pub const fn dtype_tag(dt: MlOperandDataType) -> u32 {
    match dt {
        MlOperandDataType::Float32 => 0,
        MlOperandDataType::Float16 => 1,
        MlOperandDataType::BFloat16 => 2,
        MlOperandDataType::Float8E4M3 => 3,
        MlOperandDataType::Int32 => 4,
        MlOperandDataType::Uint32 => 5,
        MlOperandDataType::Int64 => 6,
        MlOperandDataType::Uint64 => 7,
        MlOperandDataType::Int8 => 8,
        MlOperandDataType::Uint8 => 9,
        MlOperandDataType::Int4 => 10,
        MlOperandDataType::Uint4 => 11,
    }
}

/// Number of tensor elements packed into one 32-bit storage word (`0` means 64-bit: 2 words/elem).
#[inline]
pub const fn elems_per_word(dt: MlOperandDataType) -> usize {
    match dt {
        MlOperandDataType::Float32 | MlOperandDataType::Int32 | MlOperandDataType::Uint32 => 1,
        MlOperandDataType::Float16 | MlOperandDataType::BFloat16 => 2,
        MlOperandDataType::Float8E4M3 | MlOperandDataType::Int8 | MlOperandDataType::Uint8 => 4,
        MlOperandDataType::Int4 | MlOperandDataType::Uint4 => 8,
        MlOperandDataType::Int64 | MlOperandDataType::Uint64 => 0,
    }
}

/// Number of `u32` storage words required to hold `element_count` elements of `dt`.
#[inline]
pub fn storage_word_count(dt: MlOperandDataType, element_count: usize) -> usize {
    if element_count == 0 {
        return 1;
    }
    match elems_per_word(dt) {
        0 => element_count.saturating_mul(2),
        epw => element_count.div_ceil(epw).max(1),
    }
}

/// Packs up to 8 `u32` dimensions/strides into `[[u32; 4]; 2]` matching WGSL `array<vec4<u32>, 2>`.
#[inline]
pub fn pack_u32x8(values: &[u32]) -> [[u32; 4]; 2] {
    let mut out = [[0u32; 4]; 2];
    for (i, &v) in values.iter().take(MAX_RANK).enumerate() {
        out[i >> 2][i & 3] = v;
    }
    out
}

/// Computes row-major contiguous strides for `shape` (length up to `MAX_RANK`).
pub fn contiguous_strides(shape: &[u32]) -> Vec<u32> {
    let rank = shape.len();
    let mut strides = vec![0u32; rank];
    let mut acc = 1u32;
    for i in (0..rank).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

/// Computes right-aligned broadcast strides of `in_shape` against `out_shape`.
/// Dimensions of size 1 (or missing leading dims) receive stride 0.
pub fn broadcast_strides(in_shape: &[u32], out_shape: &[u32]) -> Vec<u32> {
    let out_rank = out_shape.len();
    let in_rank = in_shape.len();
    let in_strides = contiguous_strides(in_shape);
    let mut out = vec![0u32; out_rank];
    let offset = out_rank.saturating_sub(in_rank);
    for i in 0..in_rank {
        let out_dim = out_shape[offset + i];
        let in_dim = in_shape[i];
        out[offset + i] = if in_dim == 1 && out_dim > 1 {
            0
        } else {
            in_strides[i]
        };
    }
    out
}

/// 16-byte aligned uniform descriptor for 1D..8D shape/stride metadata.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TensorDescUniform {
    pub shape: [[u32; 4]; 2],
    pub strides: [[u32; 4]; 2],
    pub rank: u32,
    pub total_elems: u32,
    pub dtype: u32,
    pub _pad: u32,
}

impl TensorDescUniform {
    pub fn from_shape(shape: &[u32], dt: MlOperandDataType) -> Self {
        let strides = contiguous_strides(shape);
        let total = shape.iter().copied().fold(1u32, |a, b| a.saturating_mul(b));
        Self {
            shape: pack_u32x8(shape),
            strides: pack_u32x8(&strides),
            rank: shape.len() as u32,
            total_elems: total,
            dtype: dtype_tag(dt),
            _pad: 0,
        }
    }

    pub fn broadcast_to(in_shape: &[u32], out_shape: &[u32], dt: MlOperandDataType) -> Self {
        let strides = broadcast_strides(in_shape, out_shape);
        let total = out_shape
            .iter()
            .copied()
            .fold(1u32, |a, b| a.saturating_mul(b));
        Self {
            shape: pack_u32x8(out_shape),
            strides: pack_u32x8(&strides),
            rank: out_shape.len() as u32,
            total_elems: total,
            dtype: dtype_tag(dt),
            _pad: 0,
        }
    }
}

/// Common pure-WGSL multi-dtype load/store/conversion helpers (`ValidationFlags::all()` clean).
pub const WGSL_CODEC_PREAMBLE: &str = r#"
const DTYPE_F32: u32 = 0u;
const DTYPE_F16: u32 = 1u;
const DTYPE_BF16: u32 = 2u;
const DTYPE_F8E4M3: u32 = 3u;
const DTYPE_I32: u32 = 4u;
const DTYPE_U32: u32 = 5u;
const DTYPE_I64: u32 = 6u;
const DTYPE_U64: u32 = 7u;
const DTYPE_I8: u32 = 8u;
const DTYPE_U8: u32 = 9u;
const DTYPE_I4: u32 = 10u;
const DTYPE_U4: u32 = 11u;

fn elems_per_word(dt: u32) -> u32 {
    if (dt == DTYPE_F16 || dt == DTYPE_BF16) { return 2u; }
    if (dt == DTYPE_F8E4M3 || dt == DTYPE_I8 || dt == DTYPE_U8) { return 4u; }
    if (dt == DTYPE_I4 || dt == DTYPE_U4) { return 8u; }
    return 1u;
}

fn is_64bit_dtype(dt: u32) -> bool {
    return dt == DTYPE_I64 || dt == DTYPE_U64;
}

fn vec8_get(v: array<vec4<u32>, 2>, idx: u32) -> u32 {
    return v[idx >> 2u][idx & 3u];
}

fn flat_to_linear_offset(
    flat_idx: u32,
    rank: u32,
    out_strides: array<vec4<u32>, 2>,
    in_strides: array<vec4<u32>, 2>,
) -> u32 {
    var rem = flat_idx;
    var offset = 0u;
    for (var d: u32 = 0u; d < rank; d = d + 1u) {
        let s_out = vec8_get(out_strides, d);
        let coord = rem / s_out;
        rem = rem % s_out;
        offset = offset + coord * vec8_get(in_strides, d);
    }
    return offset;
}

fn decode_fp8_e4m3_to_f32(byte_val: u32) -> f32 {
    let sign_bit = (byte_val & 0x80u) << 24u;
    let exp = (byte_val >> 3u) & 0x0Fu;
    let mant = byte_val & 0x07u;
    if (exp == 15u && mant == 7u) {
        return bitcast<f32>(sign_bit | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign_bit);
        }
        let mag = f32(mant) * 0.001953125; // 2^-9
        return select(mag, -mag, (byte_val & 0x80u) != 0u);
    }
    let f_exp = (exp + 120u) << 23u;
    let f_mant = mant << 20u;
    return bitcast<f32>(sign_bit | f_exp | f_mant);
}

fn encode_f32_to_fp8_e4m3(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let sign = (bits >> 24u) & 0x80u;
    let abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return sign | 0x7Fu;
    }
    let abs_val = bitcast<f32>(abs_bits);
    if (abs_val >= 448.0) {
        return sign | 0x7Eu;
    }
    if (abs_val < 0.0009765625) { // < 2^-10
        return sign;
    }
    let exp_unbiased = i32((abs_bits >> 23u) & 0xFFu) - 127;
    if (exp_unbiased < -6) {
        let scaled = i32(round(abs_val * 512.0));
        return sign | u32(clamp(scaled, 0, 7));
    }
    let e4 = u32(exp_unbiased + 7);
    let mant23 = abs_bits & 0x7FFFFFu;
    let m3 = (mant23 + 0x80000u) >> 20u;
    if (m3 >= 8u) {
        if (e4 + 1u >= 15u) {
            return sign | 0x7Eu;
        }
        return sign | ((e4 + 1u) << 3u);
    }
    return sign | (e4 << 3u) | m3;
}

fn encode_f32_to_bf16(val: f32) -> u32 {
    let u = bitcast<u32>(val);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ((u >> 16u) & 0xFFFFu) | 0x0040u;
    }
    let lsb = (u >> 16u) & 1u;
    let rounded = u + 0x7FFFu + lsb;
    return (rounded >> 16u) & 0xFFFFu;
}

fn decode_f32_from_word(word: u32, lane: u32, dt: u32) -> f32 {
    switch (dt) {
        case 0u: { return bitcast<f32>(word); }
        case 1u: {
            let v = unpack2x16float(word);
            return select(v.x, v.y, lane != 0u);
        }
        case 2u: {
            let b16 = (word >> (lane * 16u)) & 0xFFFFu;
            return bitcast<f32>(b16 << 16u);
        }
        case 3u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            return decode_fp8_e4m3_to_f32(b8);
        }
        case 4u: { return f32(bitcast<i32>(word)); }
        case 5u: { return f32(word); }
        case 8u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            let s = select(i32(b8), i32(b8) - 256, b8 >= 128u);
            return f32(s);
        }
        case 9u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            return f32(b8);
        }
        case 10u: {
            let n = (word >> (lane * 4u)) & 0xFu;
            let s = select(i32(n), i32(n) - 16, n >= 8u);
            return f32(s);
        }
        case 11u: {
            let n = (word >> (lane * 4u)) & 0xFu;
            return f32(n);
        }
        default: { return 0.0; }
    }
}

fn decode_i32_from_word(word: u32, lane: u32, dt: u32) -> i32 {
    switch (dt) {
        case 4u: { return bitcast<i32>(word); }
        case 5u: { return i32(word); }
        case 8u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            return select(i32(b8), i32(b8) - 256, b8 >= 128u);
        }
        case 9u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            return i32(b8);
        }
        case 10u: {
            let n = (word >> (lane * 4u)) & 0xFu;
            return select(i32(n), i32(n) - 16, n >= 8u);
        }
        case 11u: {
            let n = (word >> (lane * 4u)) & 0xFu;
            return i32(n);
        }
        default: { return i32(decode_f32_from_word(word, lane, dt)); }
    }
}

fn decode_u32_from_word(word: u32, lane: u32, dt: u32) -> u32 {
    switch (dt) {
        case 4u: { return word; }
        case 5u: { return word; }
        case 8u, 9u: { return (word >> (lane * 8u)) & 0xFFu; }
        case 10u, 11u: { return (word >> (lane * 4u)) & 0xFu; }
        default: { return u32(max(0.0, decode_f32_from_word(word, lane, dt))); }
    }
}

fn encode_f32_to_lane_bits(val: f32, dt: u32) -> u32 {
    switch (dt) {
        case 0u: { return bitcast<u32>(val); }
        case 1u: { return pack2x16float(vec2<f32>(val, 0.0)) & 0xFFFFu; }
        case 2u: { return encode_f32_to_bf16(val); }
        case 3u: { return encode_f32_to_fp8_e4m3(val); }
        case 4u: { return bitcast<u32>(i32(round(val))); }
        case 5u: { return u32(max(0.0, round(val))); }
        case 8u: { return u32(clamp(i32(round(val)), -128, 127)) & 0xFFu; }
        case 9u: { return u32(clamp(i32(round(val)), 0, 255)) & 0xFFu; }
        case 10u: { return u32(clamp(i32(round(val)), -8, 7)) & 0xFu; }
        case 11u: { return u32(clamp(i32(round(val)), 0, 15)) & 0xFu; }
        default: { return 0u; }
    }
}

fn encode_i32_to_lane_bits(val: i32, dt: u32) -> u32 {
    switch (dt) {
        case 0u: { return bitcast<u32>(f32(val)); }
        case 1u: { return pack2x16float(vec2<f32>(f32(val), 0.0)) & 0xFFFFu; }
        case 2u: { return encode_f32_to_bf16(f32(val)); }
        case 3u: { return encode_f32_to_fp8_e4m3(f32(val)); }
        case 4u: { return bitcast<u32>(val); }
        case 5u: { return u32(max(0, val)); }
        case 8u: { return u32(clamp(val, -128, 127)) & 0xFFu; }
        case 9u: { return u32(clamp(val, 0, 255)) & 0xFFu; }
        case 10u: { return u32(clamp(val, -8, 7)) & 0xFu; }
        case 11u: { return u32(clamp(val, 0, 15)) & 0xFu; }
        default: { return 0u; }
    }
}

fn encode_u32_to_lane_bits(val: u32, dt: u32) -> u32 {
    switch (dt) {
        case 0u: { return bitcast<u32>(f32(val)); }
        case 1u: { return pack2x16float(vec2<f32>(f32(val), 0.0)) & 0xFFFFu; }
        case 2u: { return encode_f32_to_bf16(f32(val)); }
        case 3u: { return encode_f32_to_fp8_e4m3(f32(val)); }
        case 4u, 5u: { return val; }
        case 8u: { return min(val, 127u) & 0xFFu; }
        case 9u: { return min(val, 255u) & 0xFFu; }
        case 10u: { return min(val, 7u) & 0xFu; }
        case 11u: { return min(val, 15u) & 0xFu; }
        default: { return 0u; }
    }
}

fn lane_bit_shift(dt: u32) -> u32 {
    if (dt == DTYPE_F16 || dt == DTYPE_BF16) { return 16u; }
    if (dt == DTYPE_F8E4M3 || dt == DTYPE_I8 || dt == DTYPE_U8) { return 8u; }
    if (dt == DTYPE_I4 || dt == DTYPE_U4) { return 4u; }
    return 0u;
}

fn is_nan_raw(word: u32, lane: u32, dt: u32) -> bool {
    switch (dt) {
        case 0u: { return (word & 0x7FFFFFFFu) > 0x7F800000u; }
        case 1u: {
            let b16 = (word >> (lane * 16u)) & 0xFFFFu;
            return (b16 & 0x7FFFu) > 0x7C00u;
        }
        case 2u: {
            let b16 = (word >> (lane * 16u)) & 0xFFFFu;
            return (b16 & 0x7FFFu) > 0x7F80u;
        }
        case 3u: {
            let b8 = (word >> (lane * 8u)) & 0xFFu;
            return (b8 & 0x7Fu) == 0x7Fu;
        }
        default: { return false; }
    }
}

fn is_inf_raw(word: u32, lane: u32, dt: u32) -> bool {
    switch (dt) {
        case 0u: { return (word & 0x7FFFFFFFu) == 0x7F800000u; }
        case 1u: {
            let b16 = (word >> (lane * 16u)) & 0xFFFFu;
            return (b16 & 0x7FFFu) == 0x7C00u;
        }
        case 2u: {
            let b16 = (word >> (lane * 16u)) & 0xFFFFu;
            return (b16 & 0x7FFFu) == 0x7F80u;
        }
        default: { return false; }
    }
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let ah = a.y ^ 0x80000000u;
    let bh = b.y ^ 0x80000000u;
    return (ah < bh) || (ah == bh && a.x < b.x);
}

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let c = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + c);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x - b.x;
    let br = select(0u, 1u, a.x < b.x);
    return vec2<u32>(lo, a.y - b.y - br);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xFFFFu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xFFFFu;
    let b1 = b.x >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid1 = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid1 & 0xFFFFu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid1 >> 16u) + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}

fn cw_reduce_trig(x: f32) -> vec3<f32> {
    let n = round(x * 0.6366197723675814);
    let r1 = fma(-n, 1.5703125, x);
    let r2 = fma(-n, 4.8255920410e-04, r1);
    let r3 = fma(-n, 1.2665987015e-06, r2);
    let r = fma(-n, 9.9209351845e-10, r3);
    return vec3<f32>(r, n, 0.0);
}

fn sin_cos_reduced(r: f32) -> vec2<f32> {
    let r2 = r * r;
    let s = r + r * r2 * (-0.16666667 + r2 * (0.0083333315 + r2 * (-0.00019840874 + r2 * 0.0000027525562)));
    let c = 1.0 - 0.5 * r2 + r2 * r2 * (0.041666642 + r2 * (-0.0013888397 + r2 * 0.000024760495));
    return vec2<f32>(s, c);
}

fn sin_f32(x: f32) -> f32 {
    if (x != x || abs(x) >= 100000.0) { return sin(x); }
    let red = cw_reduce_trig(x);
    let sc = sin_cos_reduced(red.x);
    let q = i32(red.y) & 3;
    if (q == 0) { return sc.x; }
    if (q == 1) { return sc.y; }
    if (q == 2) { return -sc.x; }
    return -sc.y;
}

fn cos_f32(x: f32) -> f32 {
    if (x != x || abs(x) >= 100000.0) { return cos(x); }
    let red = cw_reduce_trig(x);
    let sc = sin_cos_reduced(red.x);
    let q = i32(red.y) & 3;
    if (q == 0) { return sc.y; }
    if (q == 1) { return -sc.x; }
    if (q == 2) { return -sc.y; }
    return sc.x;
}

fn tan_f32(x: f32) -> f32 {
    if (x != x || abs(x) >= 100000.0) { return tan(x); }
    let red = cw_reduce_trig(x);
    let sc = sin_cos_reduced(red.x);
    let q = i32(red.y) & 1;
    let num = select(-sc.y, sc.x, q == 0);
    let den = select(sc.x, sc.y, q == 0);
    let inv = 1.0 / den;
    return num * (inv * (2.0 - den * inv));
}

fn two_prod_f32(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let c = 4097.0;
    let ca = c * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = c * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return vec2<f32>(p, err);
}

fn quant_div_round_i32(x: f32, s: f32) -> i32 {
    let q0 = round(x / s);
    if (q0 >= 2147483000.0) { return 2147483647; }
    if (q0 <= -2147483000.0) { return -2147483648; }
    let prod = two_prod_f32(q0, s);
    let rem = (x - prod.x) - prod.y;
    let corr = round(rem / s);
    return i32(q0) + i32(clamp(corr, -16777216.0, 16777216.0));
}

fn safe_tanh_f32(x: f32) -> f32 {
    if (x > 10.0) { return 1.0; }
    if (x < -10.0) { return -1.0; }
    return tanh(x);
}

fn erf_f32(x: f32) -> f32 {
    if (x != x) { return x; }
    let s = select(1.0, -1.0, x < 0.0);
    let ax = abs(x);
    if (ax > 6.0) { return s; }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return s * (1.0 - poly * exp(-ax * ax));
}

fn sign_f32(x: f32) -> f32 {
    if (x != x) { return x; }
    if (x > 0.0) { return 1.0; }
    if (x < 0.0) { return -1.0; }
    return 0.0;
}
"#;
