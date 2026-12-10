//! Typed CPU tensor data conversions, broadcasting coordinates, and nibble packing.

use half::{bf16, f16};
use webnn_core::dtype::{
    f8e4m3_to_f32, f32_to_f8e4m3, pack_int4, pack_uint4, unpack_int4, unpack_uint4,
};
use webnn_core::types::MlOperandDataType;

/// Typed representation of a tensor buffer's values on CPU.
#[derive(Clone, Debug)]
pub enum CpuNumeric {
    F32(Vec<f32>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    I8(Vec<i8>),
    U8(Vec<u8>),
}

impl CpuNumeric {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U8(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::I32(v) => v.iter().map(|&x| x as f32).collect(),
            Self::U32(v) => v.iter().map(|&x| x as f32).collect(),
            Self::I64(v) => v.iter().map(|&x| x as f32).collect(),
            Self::U64(v) => v.iter().map(|&x| x as f32).collect(),
            Self::I8(v) => v.iter().map(|&x| x as f32).collect(),
            Self::U8(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }

    pub fn as_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Self::I32(v) => v.iter().map(|&x| x as f64).collect(),
            Self::U32(v) => v.iter().map(|&x| x as f64).collect(),
            Self::I64(v) => v.iter().map(|&x| x as f64).collect(),
            Self::U64(v) => v.iter().map(|&x| x as f64).collect(),
            Self::I8(v) => v.iter().map(|&x| x as f64).collect(),
            Self::U8(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    pub fn as_i64_vec(&self) -> Vec<i64> {
        match self {
            Self::F32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::I32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::U32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::I64(v) => v.clone(),
            Self::U64(v) => v.iter().map(|&x| x as i64).collect(),
            Self::I8(v) => v.iter().map(|&x| x as i64).collect(),
            Self::U8(v) => v.iter().map(|&x| x as i64).collect(),
        }
    }
}

pub fn shape_elems(shape: &[u32]) -> usize {
    shape.iter().map(|&d| d as usize).product::<usize>().max(1)
}

pub fn decode_bytes(bytes: &[u8], dt: MlOperandDataType, elem_count: usize) -> CpuNumeric {
    match dt {
        MlOperandDataType::Float32 => CpuNumeric::F32(
            (0..elem_count)
                .map(|i| {
                    let o = i * 4;
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect(),
        ),
        MlOperandDataType::Float16 => CpuNumeric::F32(
            (0..elem_count)
                .map(|i| {
                    let o = i * 2;
                    f16::from_bits(u16::from_le_bytes([bytes[o], bytes[o + 1]])).to_f32()
                })
                .collect(),
        ),
        MlOperandDataType::BFloat16 => CpuNumeric::F32(
            (0..elem_count)
                .map(|i| {
                    let o = i * 2;
                    bf16::from_bits(u16::from_le_bytes([bytes[o], bytes[o + 1]])).to_f32()
                })
                .collect(),
        ),
        MlOperandDataType::Float8E4M3 => {
            CpuNumeric::F32((0..elem_count).map(|i| f8e4m3_to_f32(bytes[i])).collect())
        }
        MlOperandDataType::Int32 => CpuNumeric::I32(
            (0..elem_count)
                .map(|i| {
                    let o = i * 4;
                    i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect(),
        ),
        MlOperandDataType::Uint32 => CpuNumeric::U32(
            (0..elem_count)
                .map(|i| {
                    let o = i * 4;
                    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect(),
        ),
        MlOperandDataType::Int64 => CpuNumeric::I64(
            (0..elem_count)
                .map(|i| {
                    let o = i * 8;
                    i64::from_le_bytes(bytes[o..o + 8].try_into().unwrap())
                })
                .collect(),
        ),
        MlOperandDataType::Uint64 => CpuNumeric::U64(
            (0..elem_count)
                .map(|i| {
                    let o = i * 8;
                    u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap())
                })
                .collect(),
        ),
        MlOperandDataType::Int8 => {
            CpuNumeric::I8((0..elem_count).map(|i| bytes[i] as i8).collect())
        }
        MlOperandDataType::Uint8 => CpuNumeric::U8(bytes[..elem_count].to_vec()),
        MlOperandDataType::Int4 => CpuNumeric::I8(unpack_int4(bytes, elem_count)),
        MlOperandDataType::Uint4 => CpuNumeric::U8(unpack_uint4(bytes, elem_count)),
    }
}

pub fn encode_bytes(data: &CpuNumeric, dt: MlOperandDataType) -> Vec<u8> {
    match (dt, data) {
        (MlOperandDataType::Float32, CpuNumeric::F32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Float16, CpuNumeric::F32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for &x in v {
                out.extend_from_slice(&f16::from_f32(x).to_bits().to_le_bytes());
            }
            out
        }
        (MlOperandDataType::BFloat16, CpuNumeric::F32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for &x in v {
                out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Float8E4M3, CpuNumeric::F32(v)) => {
            v.iter().map(|&x| f32_to_f8e4m3(x)).collect()
        }
        (MlOperandDataType::Int32, CpuNumeric::I32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Uint32, CpuNumeric::U32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Int64, CpuNumeric::I64(v)) => {
            let mut out = Vec::with_capacity(v.len() * 8);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Uint64, CpuNumeric::U64(v)) => {
            let mut out = Vec::with_capacity(v.len() * 8);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        (MlOperandDataType::Int8, CpuNumeric::I8(v)) => v.iter().map(|&x| x as u8).collect(),
        (MlOperandDataType::Uint8, CpuNumeric::U8(v)) => v.clone(),
        (MlOperandDataType::Int4, CpuNumeric::I8(v)) => pack_int4(v),
        (MlOperandDataType::Uint4, CpuNumeric::U8(v)) => pack_uint4(v),
        _ => {
            // Fallback coercion via f64/f32
            let f = data.as_f32_vec();
            match dt {
                MlOperandDataType::Float32
                | MlOperandDataType::Float16
                | MlOperandDataType::BFloat16
                | MlOperandDataType::Float8E4M3 => encode_bytes(&CpuNumeric::F32(f), dt),
                MlOperandDataType::Int32 => {
                    encode_bytes(&CpuNumeric::I32(f.iter().map(|&x| x as i32).collect()), dt)
                }
                MlOperandDataType::Uint32 => {
                    encode_bytes(&CpuNumeric::U32(f.iter().map(|&x| x as u32).collect()), dt)
                }
                MlOperandDataType::Int64 => {
                    encode_bytes(&CpuNumeric::I64(f.iter().map(|&x| x as i64).collect()), dt)
                }
                MlOperandDataType::Uint64 => {
                    encode_bytes(&CpuNumeric::U64(f.iter().map(|&x| x as u64).collect()), dt)
                }
                MlOperandDataType::Int8 | MlOperandDataType::Int4 => {
                    encode_bytes(&CpuNumeric::I8(f.iter().map(|&x| x as i8).collect()), dt)
                }
                MlOperandDataType::Uint8 | MlOperandDataType::Uint4 => {
                    encode_bytes(&CpuNumeric::U8(f.iter().map(|&x| x as u8).collect()), dt)
                }
            }
        }
    }
}

/// Round float to `dt` precision if `dt` is `Float16` / `BFloat16` / `Float8E4M3`.
#[inline]
pub fn quantize_float_for_dtype(val: f32, dt: MlOperandDataType) -> f32 {
    match dt {
        MlOperandDataType::Float16 => f16::from_f32(val).to_f32(),
        MlOperandDataType::BFloat16 => bf16::from_f32(val).to_f32(),
        MlOperandDataType::Float8E4M3 => f8e4m3_to_f32(f32_to_f8e4m3(val)),
        _ => val,
    }
}

pub fn compute_strides(shape: &[u32]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i] as usize;
    }
    strides
}

pub fn broadcast_strides(in_shape: &[u32], out_shape: &[u32]) -> Vec<usize> {
    let in_strides = compute_strides(in_shape);
    let mut res = vec![0usize; out_shape.len()];
    let offset = out_shape.len().saturating_sub(in_shape.len());
    for i in 0..in_shape.len() {
        if in_shape[i] > 1 {
            res[offset + i] = in_strides[i];
        }
    }
    res
}

#[inline]
pub fn flat_to_src_index(flat: usize, out_strides: &[usize], src_bstrides: &[usize]) -> usize {
    let mut rem = flat;
    let mut src_idx = 0usize;
    for d in 0..out_strides.len() {
        let coord = rem / out_strides[d];
        rem %= out_strides[d];
        src_idx += coord * src_bstrides[d];
    }
    src_idx
}
