//! Precision encoding, decoding, and packed 4-bit helpers for all 12 WebNN data types.

use crate::types::MlOperandDataType;
use half::{bf16, f16};

/// Convert an `f32` value to IEEE 754 binary16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    f16::from_f32(value).to_bits()
}

/// Convert an `f64` value directly to IEEE 754 binary16 bits without intermediate `f32` double-rounding.
#[inline]
pub fn f64_to_f16_bits(value: f64) -> u16 {
    f16::from_f64(value).to_bits()
}

/// Convert IEEE 754 binary16 bits to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Convert an `f32` value to `bfloat16` bits (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    bf16::from_f32(value).to_bits()
}

/// Convert `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    bf16::from_bits(bits).to_f32()
}

/// Convert `f32` to OCP-OFP8 `Float8E4M3Fn` (1 sign, 4 exponent bias=7, 3 mantissa, max=448.0, NaN=0x7F/0xFF).
///
/// Saturates magnitudes > 448.0 (including +/-inf) to +/-448.0 (`0x7E`/`0xFE`) per OFP8 E4M3FN saturating semantics.
#[inline]
pub fn f32_to_f8e4m3(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    if value.is_nan() {
        return sign | 0x7F;
    }
    let abs = value.abs();
    if abs >= 448.0 {
        return sign | 0x7E;
    }
    if abs == 0.0 {
        return sign;
    }

    // E4M3FN: bias = 7, exp in 0..=15. Max finite is exp=15, mant=6 -> (1 + 6/8)*2^8 = 448.
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x007F_FFFF;

    if f32_exp < -9 {
        // Underflow to signed zero (< 2^-10, halfway to smallest subnormal 2^-9 is 2^-10)
        return sign;
    }

    if f32_exp < -6 {
        // Subnormal in E4M3: value = (mant_3 / 8) * 2^-6 = mant_3 * 2^-9.
        // Full significand is (1 << 23) | f32_mant at exponent f32_exp.
        // Shift right so LSB corresponds to 2^-9.
        let sig = (1u32 << 23) | f32_mant;
        let shift = (23 - 9 - f32_exp) as u32; // >= 17, <= 20? Wait: exp=-7 -> shift = 21.
        let mant = round_ties_to_even_u32(sig, shift);
        if mant >= 8 {
            // Rounded up to smallest normal (exp=1, mant=0)
            return sign | 0x08;
        }
        return sign | (mant as u8);
    }

    // Normal in E4M3: exp = f32_exp + 7 in 1..=15.
    let e4m3_exp = (f32_exp + 7) as u32;
    // f32_mant has 23 bits; keep top 3 bits -> shift = 20.
    let mut mant = round_ties_to_even_u32(f32_mant, 20);
    let mut exp = e4m3_exp;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && mant > 6) {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (mant as u8)
}

#[inline]
fn round_ties_to_even_u32(val: u32, shift: u32) -> u32 {
    if shift == 0 {
        return val;
    }
    if shift >= 32 {
        return 0;
    }
    let truncated = val >> shift;
    let halfway = 1u32 << (shift - 1);
    let rem = val & ((1u32 << shift) - 1);
    if rem > halfway || (rem == halfway && (truncated & 1) != 0) {
        truncated + 1
    } else {
        truncated
    }
}

/// Convert OCP-OFP8 `Float8E4M3Fn` byte to `f32`.
#[inline]
pub fn f8e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (byte & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        return sign * (mant as f32) * (1.0 / 512.0);
    }
    let pow2 = 2.0f32.powi((exp as i32) - 7);
    sign * (1.0 + (mant as f32) / 8.0) * pow2
}

/// Pack signed 4-bit integers (`-8..=7`) into little-endian nibble pairs (`low = even`, `high = odd`).
pub fn pack_int4(values: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(2)];
    for (idx, &v) in values.iter().enumerate() {
        let clamped = v.clamp(-8, 7) as u8 & 0x0F;
        if idx & 1 == 0 {
            out[idx >> 1] |= clamped;
        } else {
            out[idx >> 1] |= clamped << 4;
        }
    }
    out
}

/// Unpack `element_count` signed 4-bit integers (`-8..=7`) from packed nibble bytes.
pub fn unpack_int4(bytes: &[u8], element_count: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(element_count);
    for idx in 0..element_count {
        let b = bytes.get(idx >> 1).copied().unwrap_or(0);
        let nib = if idx & 1 == 0 {
            b & 0x0F
        } else {
            (b >> 4) & 0x0F
        };
        let signed = if (nib & 0x08) != 0 {
            (nib | 0xF0) as i8
        } else {
            nib as i8
        };
        out.push(signed);
    }
    out
}

/// Pack unsigned 4-bit integers (`0..=15`) into little-endian nibble pairs (`low = even`, `high = odd`).
pub fn pack_uint4(values: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(2)];
    for (idx, &v) in values.iter().enumerate() {
        let masked = v & 0x0F;
        if idx & 1 == 0 {
            out[idx >> 1] |= masked;
        } else {
            out[idx >> 1] |= masked << 4;
        }
    }
    out
}

/// Unpack `element_count` unsigned 4-bit integers (`0..=15`) from packed nibble bytes.
pub fn unpack_uint4(bytes: &[u8], element_count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(element_count);
    for idx in 0..element_count {
        let b = bytes.get(idx >> 1).copied().unwrap_or(0);
        let nib = if idx & 1 == 0 {
            b & 0x0F
        } else {
            (b >> 4) & 0x0F
        };
        out.push(nib);
    }
    out
}

/// Encode `f64` scalar values into packed little-endian bytes for `data_type`.
pub fn encode_f64_values(data_type: MlOperandDataType, values: &[f64]) -> Vec<u8> {
    match data_type {
        MlOperandDataType::Float32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
            out
        }
        MlOperandDataType::Float16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f64_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        MlOperandDataType::BFloat16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&bf16::from_f64(v).to_bits().to_le_bytes());
            }
            out
        }
        MlOperandDataType::Float8E4M3 => values.iter().map(|&v| f32_to_f8e4m3(v as f32)).collect(),
        MlOperandDataType::Int32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
            out
        }
        MlOperandDataType::Uint32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
            out
        }
        MlOperandDataType::Int64 => {
            let mut out = Vec::with_capacity(values.len() * 8);
            for &v in values {
                out.extend_from_slice(&(v as i64).to_le_bytes());
            }
            out
        }
        MlOperandDataType::Uint64 => {
            let mut out = Vec::with_capacity(values.len() * 8);
            for &v in values {
                out.extend_from_slice(&(v as u64).to_le_bytes());
            }
            out
        }
        MlOperandDataType::Int8 => values.iter().map(|&v| (v as i8) as u8).collect(),
        MlOperandDataType::Uint8 => values.iter().map(|&v| v as u8).collect(),
        MlOperandDataType::Int4 => {
            let i8s: Vec<i8> = values.iter().map(|&v| v as i8).collect();
            pack_int4(&i8s)
        }
        MlOperandDataType::Uint4 => {
            let u8s: Vec<u8> = values.iter().map(|&v| v as u8).collect();
            pack_uint4(&u8s)
        }
    }
}

/// Decode little-endian bytes for `data_type` into `f64` values for testing / inspection.
pub fn decode_to_f64_values(
    data_type: MlOperandDataType,
    bytes: &[u8],
    element_count: usize,
) -> Vec<f64> {
    match data_type {
        MlOperandDataType::Float32 => (0..element_count)
            .map(|i| {
                let off = i * 4;
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as f64
            })
            .collect(),
        MlOperandDataType::Float16 => (0..element_count)
            .map(|i| {
                let off = i * 2;
                f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64
            })
            .collect(),
        MlOperandDataType::BFloat16 => (0..element_count)
            .map(|i| {
                let off = i * 2;
                bf16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64
            })
            .collect(),
        MlOperandDataType::Float8E4M3 => (0..element_count)
            .map(|i| f8e4m3_to_f32(bytes[i]) as f64)
            .collect(),
        MlOperandDataType::Int32 => (0..element_count)
            .map(|i| {
                let off = i * 4;
                i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as f64
            })
            .collect(),
        MlOperandDataType::Uint32 => (0..element_count)
            .map(|i| {
                let off = i * 4;
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as f64
            })
            .collect(),
        MlOperandDataType::Int64 => (0..element_count)
            .map(|i| {
                let off = i * 8;
                i64::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]) as f64
            })
            .collect(),
        MlOperandDataType::Uint64 => (0..element_count)
            .map(|i| {
                let off = i * 8;
                u64::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]) as f64
            })
            .collect(),
        MlOperandDataType::Int8 => (0..element_count)
            .map(|i| (bytes[i] as i8) as f64)
            .collect(),
        MlOperandDataType::Uint8 => (0..element_count).map(|i| bytes[i] as f64).collect(),
        MlOperandDataType::Int4 => unpack_int4(bytes, element_count)
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        MlOperandDataType::Uint4 => unpack_uint4(bytes, element_count)
            .into_iter()
            .map(|v| v as f64)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_bf16_roundtrips() {
        let f16_samples = [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in f16_samples {
            let h = f16_bits_to_f32(f32_to_f16_bits(v));
            assert_eq!(h.to_bits(), v.to_bits());
        }
        let bf16_samples = [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            65280.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in bf16_samples {
            let b = bf16_bits_to_f32(f32_to_bf16_bits(v));
            assert_eq!(b.to_bits(), v.to_bits());
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn f8e4m3_saturating_and_specials() {
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(0.0)), 0.0);
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(448.0)), 448.0);
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(1000.0)), 448.0);
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(f32::INFINITY)), 448.0);
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(-1000.0)), -448.0);
        assert!(f8e4m3_to_f32(f32_to_f8e4m3(f32::NAN)).is_nan());
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(1.5)), 1.5);
        assert_eq!(f8e4m3_to_f32(f32_to_f8e4m3(-0.25)), -0.25);
    }

    #[test]
    fn int4_uint4_nibble_packing_matches_wpt_utils() {
        let u4 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let packed_u4 = pack_uint4(&u4);
        assert_eq!(packed_u4, vec![0x21, 0x43, 0x65, 0x87, 0xA9]);
        assert_eq!(unpack_uint4(&packed_u4, u4.len()), u4);

        let i4 = [-7i8, -6, -5, -4, -3, -2, -1, 0, 1, 2];
        let packed_i4 = pack_int4(&i4);
        assert_eq!(packed_i4, vec![0xA9, 0xCB, 0xED, 0x0F, 0x21]);
        assert_eq!(unpack_int4(&packed_i4, i4.len()), i4);

        // Odd element count leaves upper nibble 0
        let odd = [5u8, 12, 7];
        let packed_odd = pack_uint4(&odd);
        assert_eq!(packed_odd, vec![0xC5, 0x07]);
        assert_eq!(unpack_uint4(&packed_odd, 3), odd);
    }
}
