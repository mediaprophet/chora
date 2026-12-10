//! Clean-room W3C WebNN data types, tensor descriptors, op support limits, and IR types.

use browser_abi::gpu::{GenerationalResourceId, ZeroCopyGpuHandle};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Stable operand identifier inside an [`MlGraphIr`].
pub type OperandId = u32;

/// Stable operator node identifier inside an [`MlGraphIr`].
pub type NodeId = u32;

/// W3C WebNN `MLOperandDataType` plus packed 4-bit integer types (`int4`, `uint4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MlOperandDataType {
    Float32,
    Float16,
    BFloat16,
    Float8E4M3,
    Int32,
    Uint32,
    Int64,
    Uint64,
    Int8,
    Uint8,
    Int4,
    Uint4,
}

impl MlOperandDataType {
    pub const ALL: [Self; 12] = [
        Self::Float32,
        Self::Float16,
        Self::BFloat16,
        Self::Float8E4M3,
        Self::Int32,
        Self::Uint32,
        Self::Int64,
        Self::Uint64,
        Self::Int8,
        Self::Uint8,
        Self::Int4,
        Self::Uint4,
    ];

    pub const fn as_w3c_name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float8E4M3 => "float8e4m3",
            Self::Int32 => "int32",
            Self::Uint32 => "uint32",
            Self::Int64 => "int64",
            Self::Uint64 => "uint64",
            Self::Int8 => "int8",
            Self::Uint8 => "uint8",
            Self::Int4 => "int4",
            Self::Uint4 => "uint4",
        }
    }

    pub fn from_w3c_name(name: &str) -> Option<Self> {
        match name {
            "float32" => Some(Self::Float32),
            "float16" => Some(Self::Float16),
            "bfloat16" => Some(Self::BFloat16),
            "float8e4m3" | "float8e4m3fn" => Some(Self::Float8E4M3),
            "int32" => Some(Self::Int32),
            "uint32" => Some(Self::Uint32),
            "int64" => Some(Self::Int64),
            "uint64" => Some(Self::Uint64),
            "int8" => Some(Self::Int8),
            "uint8" => Some(Self::Uint8),
            "int4" => Some(Self::Int4),
            "uint4" => Some(Self::Uint4),
            _ => None,
        }
    }

    pub const fn bit_width(self) -> usize {
        match self {
            Self::Float32 | Self::Int32 | Self::Uint32 => 32,
            Self::Float16 | Self::BFloat16 => 16,
            Self::Float8E4M3 | Self::Int8 | Self::Uint8 => 8,
            Self::Int64 | Self::Uint64 => 64,
            Self::Int4 | Self::Uint4 => 4,
        }
    }

    pub const fn byte_len_for_elements(self, element_count: usize) -> Option<usize> {
        match self {
            Self::Int4 | Self::Uint4 => Some(element_count.div_ceil(2)),
            _ => element_count.checked_mul(self.bit_width() / 8),
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Float32 | Self::Float16 | Self::BFloat16 | Self::Float8E4M3
        )
    }

    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::Int4 | Self::Int8 | Self::Int32 | Self::Int64)
    }

    pub const fn is_unsigned_int(self) -> bool {
        matches!(
            self,
            Self::Uint4 | Self::Uint8 | Self::Uint32 | Self::Uint64
        )
    }

    pub const fn is_4bit(self) -> bool {
        matches!(self, Self::Int4 | Self::Uint4)
    }
}

/// W3C WebNN `MLOperandDescriptor`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MlOperandDescriptor {
    pub data_type: MlOperandDataType,
    pub shape: Vec<u32>,
}

impl MlOperandDescriptor {
    pub fn new(data_type: MlOperandDataType, shape: Vec<u32>) -> Self {
        Self { data_type, shape }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn element_count(&self) -> Option<usize> {
        let mut acc: usize = 1;
        for &d in &self.shape {
            acc = acc.checked_mul(d as usize)?;
        }
        Some(acc)
    }

    pub fn byte_len(&self) -> Option<usize> {
        let count = self.element_count()?;
        self.data_type.byte_len_for_elements(count)
    }
}

/// W3C WebNN `MLTensorDescriptor`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MlTensorDescriptor {
    pub data_type: MlOperandDataType,
    pub shape: Vec<u32>,
    pub readable: bool,
    pub writable: bool,
    pub constant: bool,
}

impl MlTensorDescriptor {
    pub fn from_operand(desc: MlOperandDescriptor, readable: bool, writable: bool) -> Self {
        Self {
            data_type: desc.data_type,
            shape: desc.shape,
            readable,
            writable,
            constant: false,
        }
    }

    pub fn element_count(&self) -> Option<usize> {
        let mut acc: usize = 1;
        for &d in &self.shape {
            acc = acc.checked_mul(d as usize)?;
        }
        Some(acc)
    }

    pub fn byte_len(&self) -> Option<usize> {
        let count = self.element_count()?;
        self.data_type.byte_len_for_elements(count)
    }
}

/// Type alias matching W3C camelCase naming in spec docs.
pub type MLTensorDescriptor = MlTensorDescriptor;

/// Exported GPU tensor handle returned by `MLContext.exportToGPU(tensor)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuExportedTensorHandle {
    pub tensor_id: u64,
    pub descriptor: MlTensorDescriptor,
    pub zero_copy_handle: Option<ZeroCopyGpuHandle>,
    pub gpu_buffer_id: Option<GenerationalResourceId>,
}

/// W3C WebNN `MLRankRange`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MlRankRange {
    pub min: u32,
    pub max: u32,
}

impl MlRankRange {
    pub const fn new(min: u32, max: u32) -> Self {
        Self { min, max }
    }

    pub const fn contains(self, rank: usize) -> bool {
        rank >= self.min as usize && rank <= self.max as usize
    }
}

/// W3C WebNN `MLTensorLimits` / `MLDataTypeLimits`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlTensorLimits {
    pub data_types: Vec<MlOperandDataType>,
    pub rank_range: MlRankRange,
}

impl MlTensorLimits {
    pub fn new(data_types: Vec<MlOperandDataType>, min_rank: u32, max_rank: u32) -> Self {
        Self {
            data_types,
            rank_range: MlRankRange::new(min_rank, max_rank),
        }
    }

    pub fn supports(&self, desc: &MlOperandDescriptor) -> bool {
        self.data_types.contains(&desc.data_type) && self.rank_range.contains(desc.rank())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlSingleInputSupportLimits {
    pub input: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlBinarySupportLimits {
    pub a: MlTensorLimits,
    pub b: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlConv2dSupportLimits {
    pub input: MlTensorLimits,
    pub filter: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlBatchNormalizationSupportLimits {
    pub input: MlTensorLimits,
    pub mean: MlTensorLimits,
    pub variance: MlTensorLimits,
    pub scale: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlNormalizationSupportLimits {
    pub input: MlTensorLimits,
    pub scale: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlGemmSupportLimits {
    pub a: MlTensorLimits,
    pub b: MlTensorLimits,
    pub c: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlGatherSupportLimits {
    pub input: MlTensorLimits,
    pub indices: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlScatterSupportLimits {
    pub input: MlTensorLimits,
    pub indices: MlTensorLimits,
    pub updates: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlWhereSupportLimits {
    pub condition: MlTensorLimits,
    pub true_value: MlTensorLimits,
    pub false_value: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlQuantizeSupportLimits {
    pub input: MlTensorLimits,
    pub scale: MlTensorLimits,
    pub zero_point: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlPreluSupportLimits {
    pub input: MlTensorLimits,
    pub slope: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlConcatSupportLimits {
    pub inputs: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlSplitSupportLimits {
    pub input: MlTensorLimits,
    pub outputs: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlGruSupportLimits {
    pub input: MlTensorLimits,
    pub weight: MlTensorLimits,
    pub recurrent_weight: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub recurrent_bias: MlTensorLimits,
    pub initial_hidden_state: MlTensorLimits,
    pub outputs: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlGruCellSupportLimits {
    pub input: MlTensorLimits,
    pub weight: MlTensorLimits,
    pub recurrent_weight: MlTensorLimits,
    pub hidden_state: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub recurrent_bias: MlTensorLimits,
    pub output: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlLstmSupportLimits {
    pub input: MlTensorLimits,
    pub weight: MlTensorLimits,
    pub recurrent_weight: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub recurrent_bias: MlTensorLimits,
    pub peephole_weight: MlTensorLimits,
    pub initial_hidden_state: MlTensorLimits,
    pub initial_cell_state: MlTensorLimits,
    pub outputs: MlTensorLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlLstmCellSupportLimits {
    pub input: MlTensorLimits,
    pub weight: MlTensorLimits,
    pub recurrent_weight: MlTensorLimits,
    pub hidden_state: MlTensorLimits,
    pub cell_state: MlTensorLimits,
    pub bias: MlTensorLimits,
    pub recurrent_bias: MlTensorLimits,
    pub peephole_weight: MlTensorLimits,
    pub outputs: MlTensorLimits,
}

/// Complete W3C WebNN `MLOpSupportLimits`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlOpSupportLimits {
    pub max_tensor_byte_length: u64,
    pub input: MlTensorLimits,
    pub constant: MlTensorLimits,
    pub output: MlTensorLimits,
    pub arg_min: MlSingleInputSupportLimits,
    pub arg_max: MlSingleInputSupportLimits,
    pub batch_normalization: MlBatchNormalizationSupportLimits,
    pub cast: MlSingleInputSupportLimits,
    pub clamp: MlSingleInputSupportLimits,
    pub concat: MlConcatSupportLimits,
    pub conv2d: MlConv2dSupportLimits,
    pub conv_transpose2d: MlConv2dSupportLimits,
    pub cumulative_sum: MlSingleInputSupportLimits,
    pub dequantize_linear: MlQuantizeSupportLimits,
    pub quantize_linear: MlQuantizeSupportLimits,
    pub add: MlBinarySupportLimits,
    pub sub: MlBinarySupportLimits,
    pub mul: MlBinarySupportLimits,
    pub div: MlBinarySupportLimits,
    pub max: MlBinarySupportLimits,
    pub min: MlBinarySupportLimits,
    pub pow: MlBinarySupportLimits,
    pub equal: MlBinarySupportLimits,
    pub not_equal: MlBinarySupportLimits,
    pub greater: MlBinarySupportLimits,
    pub greater_or_equal: MlBinarySupportLimits,
    pub lesser: MlBinarySupportLimits,
    pub lesser_or_equal: MlBinarySupportLimits,
    pub logical_not: MlSingleInputSupportLimits,
    pub logical_and: MlBinarySupportLimits,
    pub logical_or: MlBinarySupportLimits,
    pub logical_xor: MlBinarySupportLimits,
    pub is_nan: MlSingleInputSupportLimits,
    pub is_infinite: MlSingleInputSupportLimits,
    pub abs: MlSingleInputSupportLimits,
    pub ceil: MlSingleInputSupportLimits,
    pub cos: MlSingleInputSupportLimits,
    pub erf: MlSingleInputSupportLimits,
    pub exp: MlSingleInputSupportLimits,
    pub floor: MlSingleInputSupportLimits,
    pub identity: MlSingleInputSupportLimits,
    pub log: MlSingleInputSupportLimits,
    pub neg: MlSingleInputSupportLimits,
    pub reciprocal: MlSingleInputSupportLimits,
    pub round_even: MlSingleInputSupportLimits,
    pub sign: MlSingleInputSupportLimits,
    pub sin: MlSingleInputSupportLimits,
    pub sqrt: MlSingleInputSupportLimits,
    pub tan: MlSingleInputSupportLimits,
    pub elu: MlSingleInputSupportLimits,
    pub expand: MlSingleInputSupportLimits,
    pub gather: MlGatherSupportLimits,
    pub gather_elements: MlGatherSupportLimits,
    pub gather_nd: MlGatherSupportLimits,
    pub gelu: MlSingleInputSupportLimits,
    pub gemm: MlGemmSupportLimits,
    pub gru: MlGruSupportLimits,
    pub gru_cell: MlGruCellSupportLimits,
    pub hard_sigmoid: MlSingleInputSupportLimits,
    pub hard_swish: MlSingleInputSupportLimits,
    pub instance_normalization: MlNormalizationSupportLimits,
    pub layer_normalization: MlNormalizationSupportLimits,
    pub leaky_relu: MlSingleInputSupportLimits,
    pub linear: MlSingleInputSupportLimits,
    pub lstm: MlLstmSupportLimits,
    pub lstm_cell: MlLstmCellSupportLimits,
    pub matmul: MlBinarySupportLimits,
    pub pad: MlSingleInputSupportLimits,
    pub average_pool2d: MlSingleInputSupportLimits,
    pub l2_pool2d: MlSingleInputSupportLimits,
    pub max_pool2d: MlSingleInputSupportLimits,
    pub prelu: MlPreluSupportLimits,
    pub reduce_l1: MlSingleInputSupportLimits,
    pub reduce_l2: MlSingleInputSupportLimits,
    pub reduce_log_sum: MlSingleInputSupportLimits,
    pub reduce_log_sum_exp: MlSingleInputSupportLimits,
    pub reduce_max: MlSingleInputSupportLimits,
    pub reduce_mean: MlSingleInputSupportLimits,
    pub reduce_min: MlSingleInputSupportLimits,
    pub reduce_product: MlSingleInputSupportLimits,
    pub reduce_sum: MlSingleInputSupportLimits,
    pub reduce_sum_square: MlSingleInputSupportLimits,
    pub relu: MlSingleInputSupportLimits,
    pub resample2d: MlSingleInputSupportLimits,
    pub reshape: MlSingleInputSupportLimits,
    pub reverse: MlSingleInputSupportLimits,
    pub scatter_elements: MlScatterSupportLimits,
    pub scatter_nd: MlScatterSupportLimits,
    pub sigmoid: MlSingleInputSupportLimits,
    pub slice: MlSingleInputSupportLimits,
    pub softmax: MlSingleInputSupportLimits,
    pub softplus: MlSingleInputSupportLimits,
    pub softsign: MlSingleInputSupportLimits,
    pub split: MlSplitSupportLimits,
    pub tanh: MlSingleInputSupportLimits,
    pub tile: MlSingleInputSupportLimits,
    pub transpose: MlSingleInputSupportLimits,
    pub triangular: MlSingleInputSupportLimits,
    pub where_op: MlWhereSupportLimits,
}

impl Default for MlOpSupportLimits {
    fn default() -> Self {
        Self::standard_all()
    }
}

impl MlOpSupportLimits {
    /// Standard full-featured support limits matching all 12 data types and ranks 0..=8.
    pub fn standard_all() -> Self {
        let all_types = MlOperandDataType::ALL.to_vec();
        let floats = vec![
            MlOperandDataType::Float32,
            MlOperandDataType::Float16,
            MlOperandDataType::BFloat16,
            MlOperandDataType::Float8E4M3,
        ];
        let signed_and_float = vec![
            MlOperandDataType::Float32,
            MlOperandDataType::Float16,
            MlOperandDataType::BFloat16,
            MlOperandDataType::Int32,
            MlOperandDataType::Int64,
            MlOperandDataType::Int8,
        ];
        let numeric = vec![
            MlOperandDataType::Float32,
            MlOperandDataType::Float16,
            MlOperandDataType::BFloat16,
            MlOperandDataType::Int32,
            MlOperandDataType::Uint32,
            MlOperandDataType::Int64,
            MlOperandDataType::Uint64,
            MlOperandDataType::Int8,
            MlOperandDataType::Uint8,
        ];
        let indices = vec![
            MlOperandDataType::Int32,
            MlOperandDataType::Uint32,
            MlOperandDataType::Int64,
            MlOperandDataType::Uint64,
        ];
        let quant = vec![
            MlOperandDataType::Int8,
            MlOperandDataType::Uint8,
            MlOperandDataType::Int32,
            MlOperandDataType::Int4,
            MlOperandDataType::Uint4,
        ];
        let bool_u8 = vec![MlOperandDataType::Uint8];

        let single =
            |dt: Vec<MlOperandDataType>, min_r: u32, max_r: u32| MlSingleInputSupportLimits {
                input: MlTensorLimits::new(dt.clone(), min_r, max_r),
                output: MlTensorLimits::new(dt, min_r, max_r),
            };
        let binary =
            |dt: Vec<MlOperandDataType>, out: Vec<MlOperandDataType>, min_r: u32, max_r: u32| {
                MlBinarySupportLimits {
                    a: MlTensorLimits::new(dt.clone(), min_r, max_r),
                    b: MlTensorLimits::new(dt, min_r, max_r),
                    output: MlTensorLimits::new(out, min_r, max_r),
                }
            };

        Self {
            max_tensor_byte_length: i32::MAX as u64,
            input: MlTensorLimits::new(all_types.clone(), 0, 8),
            constant: MlTensorLimits::new(all_types.clone(), 0, 8),
            output: MlTensorLimits::new(all_types.clone(), 0, 8),
            arg_min: MlSingleInputSupportLimits {
                input: MlTensorLimits::new(numeric.clone(), 1, 8),
                output: MlTensorLimits::new(indices.clone(), 0, 8),
            },
            arg_max: MlSingleInputSupportLimits {
                input: MlTensorLimits::new(numeric.clone(), 1, 8),
                output: MlTensorLimits::new(indices.clone(), 0, 8),
            },
            batch_normalization: MlBatchNormalizationSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 1, 8),
                mean: MlTensorLimits::new(floats.clone(), 1, 1),
                variance: MlTensorLimits::new(floats.clone(), 1, 1),
                scale: MlTensorLimits::new(floats.clone(), 1, 1),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                output: MlTensorLimits::new(floats.clone(), 1, 8),
            },
            cast: single(all_types.clone(), 0, 8),
            clamp: single(numeric.clone(), 0, 8),
            concat: MlConcatSupportLimits {
                inputs: MlTensorLimits::new(all_types.clone(), 1, 8),
                output: MlTensorLimits::new(all_types.clone(), 1, 8),
            },
            conv2d: MlConv2dSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 4, 4),
                filter: MlTensorLimits::new(floats.clone(), 4, 4),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                output: MlTensorLimits::new(floats.clone(), 4, 4),
            },
            conv_transpose2d: MlConv2dSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 4, 4),
                filter: MlTensorLimits::new(floats.clone(), 4, 4),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                output: MlTensorLimits::new(floats.clone(), 4, 4),
            },
            cumulative_sum: single(numeric.clone(), 1, 8),
            dequantize_linear: MlQuantizeSupportLimits {
                input: MlTensorLimits::new(quant.clone(), 0, 8),
                scale: MlTensorLimits::new(floats.clone(), 0, 8),
                zero_point: MlTensorLimits::new(quant.clone(), 0, 8),
                output: MlTensorLimits::new(floats.clone(), 0, 8),
            },
            quantize_linear: MlQuantizeSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 0, 8),
                scale: MlTensorLimits::new(floats.clone(), 0, 8),
                zero_point: MlTensorLimits::new(quant.clone(), 0, 8),
                output: MlTensorLimits::new(quant, 0, 8),
            },
            add: binary(numeric.clone(), numeric.clone(), 0, 8),
            sub: binary(numeric.clone(), numeric.clone(), 0, 8),
            mul: binary(numeric.clone(), numeric.clone(), 0, 8),
            div: binary(numeric.clone(), numeric.clone(), 0, 8),
            max: binary(numeric.clone(), numeric.clone(), 0, 8),
            min: binary(numeric.clone(), numeric.clone(), 0, 8),
            pow: binary(numeric.clone(), numeric.clone(), 0, 8),
            equal: binary(all_types.clone(), bool_u8.clone(), 0, 8),
            not_equal: binary(all_types.clone(), bool_u8.clone(), 0, 8),
            greater: binary(numeric.clone(), bool_u8.clone(), 0, 8),
            greater_or_equal: binary(numeric.clone(), bool_u8.clone(), 0, 8),
            lesser: binary(numeric.clone(), bool_u8.clone(), 0, 8),
            lesser_or_equal: binary(numeric.clone(), bool_u8.clone(), 0, 8),
            logical_not: single(bool_u8.clone(), 0, 8),
            logical_and: binary(bool_u8.clone(), bool_u8.clone(), 0, 8),
            logical_or: binary(bool_u8.clone(), bool_u8.clone(), 0, 8),
            logical_xor: binary(bool_u8.clone(), bool_u8.clone(), 0, 8),
            is_nan: MlSingleInputSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 0, 8),
                output: MlTensorLimits::new(bool_u8.clone(), 0, 8),
            },
            is_infinite: MlSingleInputSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 0, 8),
                output: MlTensorLimits::new(bool_u8.clone(), 0, 8),
            },
            abs: single(signed_and_float.clone(), 0, 8),
            ceil: single(floats.clone(), 0, 8),
            cos: single(floats.clone(), 0, 8),
            erf: single(floats.clone(), 0, 8),
            exp: single(floats.clone(), 0, 8),
            floor: single(floats.clone(), 0, 8),
            identity: single(all_types.clone(), 0, 8),
            log: single(floats.clone(), 0, 8),
            neg: single(signed_and_float.clone(), 0, 8),
            reciprocal: single(floats.clone(), 0, 8),
            round_even: single(floats.clone(), 0, 8),
            sign: single(signed_and_float.clone(), 0, 8),
            sin: single(floats.clone(), 0, 8),
            sqrt: single(floats.clone(), 0, 8),
            tan: single(floats.clone(), 0, 8),
            elu: single(floats.clone(), 0, 8),
            expand: single(all_types.clone(), 0, 8),
            gather: MlGatherSupportLimits {
                input: MlTensorLimits::new(all_types.clone(), 1, 8),
                indices: MlTensorLimits::new(indices.clone(), 0, 8),
                output: MlTensorLimits::new(all_types.clone(), 0, 8),
            },
            gather_elements: MlGatherSupportLimits {
                input: MlTensorLimits::new(all_types.clone(), 1, 8),
                indices: MlTensorLimits::new(indices.clone(), 1, 8),
                output: MlTensorLimits::new(all_types.clone(), 1, 8),
            },
            gather_nd: MlGatherSupportLimits {
                input: MlTensorLimits::new(all_types.clone(), 1, 8),
                indices: MlTensorLimits::new(indices.clone(), 1, 8),
                output: MlTensorLimits::new(all_types.clone(), 0, 8),
            },
            gelu: single(floats.clone(), 0, 8),
            gemm: MlGemmSupportLimits {
                a: MlTensorLimits::new(floats.clone(), 2, 2),
                b: MlTensorLimits::new(floats.clone(), 2, 2),
                c: MlTensorLimits::new(floats.clone(), 0, 2),
                output: MlTensorLimits::new(floats.clone(), 2, 2),
            },
            gru: MlGruSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 3, 3),
                weight: MlTensorLimits::new(floats.clone(), 3, 3),
                recurrent_weight: MlTensorLimits::new(floats.clone(), 3, 3),
                bias: MlTensorLimits::new(floats.clone(), 2, 2),
                recurrent_bias: MlTensorLimits::new(floats.clone(), 2, 2),
                initial_hidden_state: MlTensorLimits::new(floats.clone(), 3, 3),
                outputs: MlTensorLimits::new(floats.clone(), 3, 4),
            },
            gru_cell: MlGruCellSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 2, 2),
                weight: MlTensorLimits::new(floats.clone(), 2, 2),
                recurrent_weight: MlTensorLimits::new(floats.clone(), 2, 2),
                hidden_state: MlTensorLimits::new(floats.clone(), 2, 2),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                recurrent_bias: MlTensorLimits::new(floats.clone(), 1, 1),
                output: MlTensorLimits::new(floats.clone(), 2, 2),
            },
            hard_sigmoid: single(floats.clone(), 0, 8),
            hard_swish: single(floats.clone(), 0, 8),
            instance_normalization: MlNormalizationSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 4, 4),
                scale: MlTensorLimits::new(floats.clone(), 1, 1),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                output: MlTensorLimits::new(floats.clone(), 4, 4),
            },
            layer_normalization: MlNormalizationSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 0, 8),
                scale: MlTensorLimits::new(floats.clone(), 0, 8),
                bias: MlTensorLimits::new(floats.clone(), 0, 8),
                output: MlTensorLimits::new(floats.clone(), 0, 8),
            },
            leaky_relu: single(floats.clone(), 0, 8),
            linear: single(floats.clone(), 0, 8),
            lstm: MlLstmSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 3, 3),
                weight: MlTensorLimits::new(floats.clone(), 3, 3),
                recurrent_weight: MlTensorLimits::new(floats.clone(), 3, 3),
                bias: MlTensorLimits::new(floats.clone(), 2, 2),
                recurrent_bias: MlTensorLimits::new(floats.clone(), 2, 2),
                peephole_weight: MlTensorLimits::new(floats.clone(), 2, 2),
                initial_hidden_state: MlTensorLimits::new(floats.clone(), 3, 3),
                initial_cell_state: MlTensorLimits::new(floats.clone(), 3, 3),
                outputs: MlTensorLimits::new(floats.clone(), 3, 4),
            },
            lstm_cell: MlLstmCellSupportLimits {
                input: MlTensorLimits::new(floats.clone(), 2, 2),
                weight: MlTensorLimits::new(floats.clone(), 2, 2),
                recurrent_weight: MlTensorLimits::new(floats.clone(), 2, 2),
                hidden_state: MlTensorLimits::new(floats.clone(), 2, 2),
                cell_state: MlTensorLimits::new(floats.clone(), 2, 2),
                bias: MlTensorLimits::new(floats.clone(), 1, 1),
                recurrent_bias: MlTensorLimits::new(floats.clone(), 1, 1),
                peephole_weight: MlTensorLimits::new(floats.clone(), 1, 1),
                outputs: MlTensorLimits::new(floats.clone(), 2, 2),
            },
            matmul: binary(numeric.clone(), numeric.clone(), 2, 8),
            pad: single(all_types.clone(), 0, 8),
            average_pool2d: single(floats.clone(), 4, 4),
            l2_pool2d: single(floats.clone(), 4, 4),
            max_pool2d: single(numeric.clone(), 4, 4),
            prelu: MlPreluSupportLimits {
                input: MlTensorLimits::new(signed_and_float.clone(), 0, 8),
                slope: MlTensorLimits::new(signed_and_float.clone(), 0, 8),
                output: MlTensorLimits::new(signed_and_float, 0, 8),
            },
            reduce_l1: single(numeric.clone(), 0, 8),
            reduce_l2: single(floats.clone(), 0, 8),
            reduce_log_sum: single(floats.clone(), 0, 8),
            reduce_log_sum_exp: single(floats.clone(), 0, 8),
            reduce_max: single(numeric.clone(), 0, 8),
            reduce_mean: single(floats.clone(), 0, 8),
            reduce_min: single(numeric.clone(), 0, 8),
            reduce_product: single(numeric.clone(), 0, 8),
            reduce_sum: single(numeric.clone(), 0, 8),
            reduce_sum_square: single(numeric.clone(), 0, 8),
            relu: single(numeric.clone(), 0, 8),
            resample2d: single(floats.clone(), 4, 4),
            reshape: single(all_types.clone(), 0, 8),
            reverse: single(all_types.clone(), 0, 8),
            scatter_elements: MlScatterSupportLimits {
                input: MlTensorLimits::new(numeric.clone(), 1, 8),
                indices: MlTensorLimits::new(indices.clone(), 1, 8),
                updates: MlTensorLimits::new(numeric.clone(), 1, 8),
                output: MlTensorLimits::new(numeric.clone(), 1, 8),
            },
            scatter_nd: MlScatterSupportLimits {
                input: MlTensorLimits::new(numeric.clone(), 1, 8),
                indices: MlTensorLimits::new(indices, 1, 8),
                updates: MlTensorLimits::new(numeric.clone(), 0, 8),
                output: MlTensorLimits::new(numeric.clone(), 1, 8),
            },
            sigmoid: single(floats.clone(), 0, 8),
            slice: single(all_types.clone(), 0, 8),
            softmax: single(floats.clone(), 1, 8),
            softplus: single(floats.clone(), 0, 8),
            softsign: single(floats.clone(), 0, 8),
            split: MlSplitSupportLimits {
                input: MlTensorLimits::new(all_types.clone(), 1, 8),
                outputs: MlTensorLimits::new(all_types.clone(), 1, 8),
            },
            tanh: single(floats.clone(), 0, 8),
            tile: single(all_types.clone(), 0, 8),
            transpose: single(all_types, 0, 8),
            triangular: single(numeric.clone(), 2, 8),
            where_op: MlWhereSupportLimits {
                condition: MlTensorLimits::new(bool_u8, 0, 8),
                true_value: MlTensorLimits::new(numeric.clone(), 0, 8),
                false_value: MlTensorLimits::new(numeric.clone(), 0, 8),
                output: MlTensorLimits::new(numeric, 0, 8),
            },
        }
    }
}

/// GGML data type tag inside a `.p64` v4 weight container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum P64GgmlDType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    Q40,
    Q80,
    Q4K,
    Q4KSoa,
    Fp8E4M3,
    Other(u16),
}

const P64_TYPE_I8: u32 = 1000;
const P64_TYPE_U8: u32 = 1001;

impl P64GgmlDType {
    pub fn from_raw(raw: u16) -> Self {
        use etalon_model::ggml::*;
        match raw as u32 {
            GGML_TYPE_F32 => Self::F32,
            GGML_TYPE_F16 => Self::F16,
            GGML_TYPE_BF16 => Self::BF16,
            P64_TYPE_I8 => Self::I8,
            P64_TYPE_U8 => Self::U8,
            GGML_TYPE_Q4_0 => Self::Q40,
            GGML_TYPE_Q8_0 => Self::Q80,
            GGML_TYPE_Q4_K => Self::Q4K,
            GGML_TYPE_Q4_K_SOA => Self::Q4KSoa,
            GGML_TYPE_FP8_E4M3 => Self::Fp8E4M3,
            _ => Self::Other(raw),
        }
    }

    pub const fn to_raw(self) -> u16 {
        use etalon_model::ggml::*;
        match self {
            Self::F32 => GGML_TYPE_F32 as u16,
            Self::F16 => GGML_TYPE_F16 as u16,
            Self::BF16 => GGML_TYPE_BF16 as u16,
            Self::I8 => P64_TYPE_I8 as u16,
            Self::U8 => P64_TYPE_U8 as u16,
            Self::Q40 => GGML_TYPE_Q4_0 as u16,
            Self::Q80 => GGML_TYPE_Q8_0 as u16,
            Self::Q4K => GGML_TYPE_Q4_K as u16,
            Self::Q4KSoa => GGML_TYPE_Q4_K_SOA as u16,
            Self::Fp8E4M3 => GGML_TYPE_FP8_E4M3 as u16,
            Self::Other(v) => v,
        }
    }

    pub const fn to_operand_data_type(self) -> Option<MlOperandDataType> {
        match self {
            Self::F32 => Some(MlOperandDataType::Float32),
            Self::F16 => Some(MlOperandDataType::Float16),
            Self::BF16 => Some(MlOperandDataType::BFloat16),
            Self::I8 => Some(MlOperandDataType::Int8),
            Self::U8 => Some(MlOperandDataType::Uint8),
            Self::Fp8E4M3 => Some(MlOperandDataType::Float8E4M3),
            Self::Q40 | Self::Q80 | Self::Q4K | Self::Q4KSoa | Self::Other(_) => None,
        }
    }
}

/// Zero-copy slice reference into a validated `.p64` v4 container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct P64TensorSliceRef {
    pub name: String,
    pub tensor_index: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub ggml_dtype: P64GgmlDType,
    pub role_id: u16,
    pub manifold_idx: u32,
    pub rank: u32,
    pub dimensions: [u32; 4],
}

/// Borrowed zero-copy backing for a `.p64` constant tensor.
pub trait P64ByteSource: Send + Sync + core::fmt::Debug {
    fn as_bytes(&self) -> &[u8];
    fn slice_ref(&self) -> &P64TensorSliceRef;
}

/// Payload for graph constants (either in-memory little-endian bytes or zero-copy `.p64` slice).
#[derive(Clone, Debug)]
pub enum MlConstantPayload {
    Bytes(Arc<[u8]>),
    P64(Arc<dyn P64ByteSource>),
}

impl MlConstantPayload {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Bytes(b) => b,
            Self::P64(src) => src.as_bytes(),
        }
    }

    pub fn p64_slice_ref(&self) -> Option<&P64TensorSliceRef> {
        match self {
            Self::Bytes(_) => None,
            Self::P64(src) => Some(src.slice_ref()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlInputOperandLayout {
    Nchw,
    Nhwc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlConv2dFilterOperandLayout {
    Oihw,
    Hwio,
    Ohwi,
    Ihwo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlConvTranspose2dFilterOperandLayout {
    Iohw,
    Hwoi,
    Ohwi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlRoundingType {
    Floor,
    Ceil,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlPaddingMode {
    Constant,
    Edge,
    Reflection,
    Symmetric,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlInterpolationMode {
    NearestNeighbor,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlRecurrentNetworkDirection {
    Forward,
    Backward,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlGruWeightLayout {
    Zrn,
    Rzn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlLstmWeightLayout {
    Iofg,
    Ifgo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlRecurrentNetworkActivation {
    Relu,
    Sigmoid,
    Tanh,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conv2dOptions {
    pub padding: [u32; 4],
    pub strides: [u32; 2],
    pub dilations: [u32; 2],
    pub groups: u32,
    pub input_layout: MlInputOperandLayout,
    pub filter_layout: MlConv2dFilterOperandLayout,
    pub has_bias: bool,
}

impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            padding: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            groups: 1,
            input_layout: MlInputOperandLayout::Nchw,
            filter_layout: MlConv2dFilterOperandLayout::Oihw,
            has_bias: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvTranspose2dOptions {
    pub padding: [u32; 4],
    pub strides: [u32; 2],
    pub dilations: [u32; 2],
    pub output_padding: [u32; 2],
    pub output_sizes: Option<[u32; 2]>,
    pub groups: u32,
    pub input_layout: MlInputOperandLayout,
    pub filter_layout: MlConvTranspose2dFilterOperandLayout,
    pub has_bias: bool,
}

impl Default for ConvTranspose2dOptions {
    fn default() -> Self {
        Self {
            padding: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            output_padding: [0, 0],
            output_sizes: None,
            groups: 1,
            input_layout: MlInputOperandLayout::Nchw,
            filter_layout: MlConvTranspose2dFilterOperandLayout::Iohw,
            has_bias: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pool2dOptions {
    pub window_dimensions: Option<[u32; 2]>,
    pub padding: [u32; 4],
    pub strides: [u32; 2],
    pub dilations: [u32; 2],
    pub layout: MlInputOperandLayout,
    pub rounding_type: MlRoundingType,
    pub output_sizes: Option<[u32; 2]>,
}

impl Default for Pool2dOptions {
    fn default() -> Self {
        Self {
            window_dimensions: None,
            padding: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            layout: MlInputOperandLayout::Nchw,
            rounding_type: MlRoundingType::Floor,
            output_sizes: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GemmOptions {
    pub alpha: f32,
    pub beta: f32,
    pub a_transpose: bool,
    pub b_transpose: bool,
    pub has_c: bool,
}

impl Default for GemmOptions {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            a_transpose: false,
            b_transpose: false,
            has_c: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchNormalizationOptions {
    pub axis: u32,
    pub epsilon: f32,
    pub has_scale: bool,
    pub has_bias: bool,
}

impl Default for BatchNormalizationOptions {
    fn default() -> Self {
        Self {
            axis: 1,
            epsilon: 1e-5,
            has_scale: false,
            has_bias: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceNormalizationOptions {
    pub layout: MlInputOperandLayout,
    pub epsilon: f32,
    pub has_scale: bool,
    pub has_bias: bool,
}

impl Default for InstanceNormalizationOptions {
    fn default() -> Self {
        Self {
            layout: MlInputOperandLayout::Nchw,
            epsilon: 1e-5,
            has_scale: false,
            has_bias: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerNormalizationOptions {
    pub axes: Vec<u32>,
    pub epsilon: f32,
    pub has_scale: bool,
    pub has_bias: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClampOptions {
    pub min_value: f32,
    pub max_value: f32,
}

impl Default for ClampOptions {
    fn default() -> Self {
        Self {
            min_value: f32::NEG_INFINITY,
            max_value: f32::INFINITY,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EluOptions {
    pub alpha: f32,
}

impl Default for EluOptions {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardSigmoidOptions {
    pub alpha: f32,
    pub beta: f32,
}

impl Default for HardSigmoidOptions {
    fn default() -> Self {
        Self {
            alpha: 0.2,
            beta: 0.5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeakyReluOptions {
    pub alpha: f32,
}

impl Default for LeakyReluOptions {
    fn default() -> Self {
        Self { alpha: 0.01 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearOptions {
    pub alpha: f32,
    pub beta: f32,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArgMinMaxOptions {
    pub axis: u32,
    pub keep_dimensions: bool,
    pub output_data_type: MlOperandDataType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CumulativeSumOptions {
    pub axis: u32,
    pub exclusive: bool,
    pub reversed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReduceOptions {
    pub axes: Vec<u32>,
    pub keep_dimensions: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatherOptions {
    pub axis: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PadOptions {
    pub beginning_padding: Vec<u32>,
    pub ending_padding: Vec<u32>,
    pub mode: MlPaddingMode,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resample2dOptions {
    pub mode: MlInterpolationMode,
    pub scales: Option<[f32; 2]>,
    pub sizes: Option<[u32; 2]>,
    pub axes: [u32; 2],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReverseOptions {
    pub axes: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScatterOptions {
    pub axis: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceOptions {
    pub starts: Vec<u32>,
    pub sizes: Vec<u32>,
    pub strides: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitOptions {
    pub splits: Vec<u32>,
    pub axis: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransposeOptions {
    pub permutation: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriangularOptions {
    pub upper: bool,
    pub diagonal: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GruOptions {
    pub steps: u32,
    pub hidden_size: u32,
    pub has_bias: bool,
    pub has_recurrent_bias: bool,
    pub has_initial_hidden_state: bool,
    pub reset_after: bool,
    pub return_sequence: bool,
    pub direction: MlRecurrentNetworkDirection,
    pub layout: MlGruWeightLayout,
    pub activations: [MlRecurrentNetworkActivation; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GruCellOptions {
    pub hidden_size: u32,
    pub has_bias: bool,
    pub has_recurrent_bias: bool,
    pub reset_after: bool,
    pub layout: MlGruWeightLayout,
    pub activations: [MlRecurrentNetworkActivation; 2],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LstmOptions {
    pub steps: u32,
    pub hidden_size: u32,
    pub has_bias: bool,
    pub has_recurrent_bias: bool,
    pub has_peephole_weight: bool,
    pub has_initial_hidden_state: bool,
    pub has_initial_cell_state: bool,
    pub return_sequence: bool,
    pub direction: MlRecurrentNetworkDirection,
    pub layout: MlLstmWeightLayout,
    pub activations: [MlRecurrentNetworkActivation; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LstmCellOptions {
    pub hidden_size: u32,
    pub has_bias: bool,
    pub has_recurrent_bias: bool,
    pub has_peephole_weight: bool,
    pub layout: MlLstmWeightLayout,
    pub activations: [MlRecurrentNetworkActivation; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FusedActivation {
    Relu,
    Clamp(ClampOptions),
    Sigmoid,
    LeakyRelu(LeakyReluOptions),
    HardSwish,
    Tanh,
    Gelu,
    Elu(EluOptions),
    Linear(LinearOptions),
}

/// Complete W3C WebNN operator enum + fused operator nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MlOp {
    // Elementwise binary
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Pow,
    // Elementwise comparison & logical
    Equal,
    NotEqual,
    Greater,
    GreaterOrEqual,
    Lesser,
    LesserOrEqual,
    LogicalNot,
    LogicalAnd,
    LogicalOr,
    LogicalXor,
    IsNaN,
    IsInfinite,
    Where,
    // Elementwise unary
    Abs,
    Ceil,
    Cos,
    Erf,
    Exp,
    Floor,
    Identity,
    Log,
    Neg,
    Reciprocal,
    RoundEven,
    Sign,
    Sin,
    Sqrt,
    Tan,
    // Activations
    Clamp(ClampOptions),
    Elu(EluOptions),
    Gelu,
    HardSigmoid(HardSigmoidOptions),
    HardSwish,
    LeakyRelu(LeakyReluOptions),
    Linear(LinearOptions),
    PRelu,
    Relu,
    Sigmoid,
    Softplus,
    Softsign,
    Tanh,
    // Matrix, convolution, pooling
    Matmul,
    Gemm(GemmOptions),
    Conv2d(Conv2dOptions),
    ConvTranspose2d(ConvTranspose2dOptions),
    AveragePool2d(Pool2dOptions),
    L2Pool2d(Pool2dOptions),
    MaxPool2d(Pool2dOptions),
    // Normalization & softmax
    BatchNormalization(BatchNormalizationOptions),
    InstanceNormalization(InstanceNormalizationOptions),
    LayerNormalization(LayerNormalizationOptions),
    Softmax {
        axis: u32,
    },
    // Reductions
    ArgMin(ArgMinMaxOptions),
    ArgMax(ArgMinMaxOptions),
    CumulativeSum(CumulativeSumOptions),
    ReduceL1(ReduceOptions),
    ReduceL2(ReduceOptions),
    ReduceLogSum(ReduceOptions),
    ReduceLogSumExp(ReduceOptions),
    ReduceMax(ReduceOptions),
    ReduceMean(ReduceOptions),
    ReduceMin(ReduceOptions),
    ReduceProduct(ReduceOptions),
    ReduceSum(ReduceOptions),
    ReduceSumSquare(ReduceOptions),
    // Shape, data movement & quantization
    Cast {
        to: MlOperandDataType,
    },
    Concat {
        axis: u32,
    },
    Expand,
    Gather(GatherOptions),
    GatherElements(GatherOptions),
    GatherND,
    Pad(PadOptions),
    Resample2d(Resample2dOptions),
    Reshape,
    Reverse(ReverseOptions),
    ScatterElements(ScatterOptions),
    ScatterND,
    Slice(SliceOptions),
    Split(SplitOptions),
    Tile {
        repetitions: Vec<u32>,
    },
    Transpose(TransposeOptions),
    Triangular(TriangularOptions),
    QuantizeLinear,
    DequantizeLinear,
    // Recurrent
    Gru(GruOptions),
    GruCell(GruCellOptions),
    Lstm(LstmOptions),
    LstmCell(LstmCellOptions),
    // Fused operators
    FusedConv2d {
        conv: Conv2dOptions,
        activation: Option<FusedActivation>,
    },
    FusedGemm {
        gemm: GemmOptions,
        activation: Option<FusedActivation>,
    },
    FusedMatmulAdd {
        activation: Option<FusedActivation>,
    },
    FusedQdqPattern {
        inner_op: Box<MlOp>,
    },
}

/// Operand origin kind inside an [`MlGraphIr`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlOperandKind {
    Input { name: String },
    Constant,
    Intermediate,
}

/// Single operand descriptor in an [`MlGraphIr`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlOperand {
    pub id: OperandId,
    pub kind: MlOperandKind,
    pub descriptor: MlOperandDescriptor,
}

/// Single topologically ordered node in an [`MlGraphIr`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MlNode {
    pub id: NodeId,
    pub op: MlOp,
    pub inputs: Vec<OperandId>,
    pub outputs: Vec<OperandId>,
    pub label: String,
}

/// Complete, validated, topologically sorted W3C WebNN graph IR.
#[derive(Clone, Debug)]
pub struct MlGraphIr {
    pub operands: Vec<MlOperand>,
    pub nodes: Vec<MlNode>,
    pub inputs: Vec<(String, OperandId)>,
    pub outputs: Vec<(String, OperandId)>,
    pub constants: Vec<(OperandId, MlConstantPayload)>,
    pub fused: bool,
}

impl MlGraphIr {
    pub fn operand(&self, id: OperandId) -> Option<&MlOperand> {
        self.operands.get(id as usize)
    }

    pub fn constant_payload(&self, id: OperandId) -> Option<&MlConstantPayload> {
        self.constants
            .binary_search_by_key(&id, |(op_id, _)| *op_id)
            .ok()
            .map(|idx| &self.constants[idx].1)
    }
}
