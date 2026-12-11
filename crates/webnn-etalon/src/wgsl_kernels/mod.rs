//! WGSL shader synthesis, `etalon-wgsl-forge` lowering, and Prism struct layout verification
//! for every W3C WebNN operator family.

pub mod codec;
pub mod elementwise;
pub mod matmul_conv_pool;
pub mod norm_reduce_rnn;
pub mod shape_indexing;

pub use codec::{
    TensorDescUniform, broadcast_strides, contiguous_strides, dtype_tag, elems_per_word,
    pack_u32x8, storage_word_count,
};
pub use elementwise::{
    BinaryParams, QuantParams, UnaryParams, WhereParams, binary_op_code, emit_binary_wgsl,
    emit_forge_fast_kernel, emit_quantize_wgsl, emit_unary_wgsl, emit_where_wgsl, unary_op_code,
};
pub use matmul_conv_pool::{
    Conv2dParams, GemmParams, Pool2dParams, emit_conv2d_wgsl, emit_forge_matmul_wgsl,
    emit_gemm_wgsl, emit_pool2d_wgsl, encode_fused_activation,
};
pub use norm_reduce_rnn::{
    BatchNormParams, CumSumParams, NormParams, ReduceParams, Resample2dParams, RnnCellParams,
    SoftmaxParams, emit_batch_norm_wgsl, emit_cumsum_wgsl, emit_gru_cell_wgsl,
    emit_lstm_gates_wgsl, emit_lstm_step_wgsl, emit_norm_wgsl, emit_reduce_wgsl,
    emit_resample2d_wgsl, emit_softmax_wgsl, encode_rnn_act, reduce_op_code,
};
pub use shape_indexing::{
    ConcatSliceParams, GatherParams, PadParams, ScatterParams, StridedCopyParams, TriangularParams,
    emit_concat_insert_wgsl, emit_gather_wgsl, emit_pad_wgsl, emit_scatter_wgsl,
    emit_strided_copy_wgsl, emit_triangular_wgsl,
};

use webnn_core::MlOp;

/// Default workgroup size used across portable WebNN compute kernels.
pub const DEFAULT_WORKGROUP_SIZE: u32 = 64;

/// Identifies the canonical WGSL kernel template family for a given [`MlOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WebNnKernelKind {
    Unary,
    Binary,
    Where,
    Quantize,
    Gemm,
    Conv2d,
    Pool2d,
    BatchNorm,
    Norm,
    Softmax,
    Reduce,
    CumSum,
    Resample2d,
    GruCell,
    LstmGates,
    LstmStep,
    StridedCopy,
    ConcatInsert,
    Pad,
    Triangular,
    Gather,
    Scatter,
}

impl WebNnKernelKind {
    pub const ALL: [Self; 22] = [
        Self::Unary,
        Self::Binary,
        Self::Where,
        Self::Quantize,
        Self::Gemm,
        Self::Conv2d,
        Self::Pool2d,
        Self::BatchNorm,
        Self::Norm,
        Self::Softmax,
        Self::Reduce,
        Self::CumSum,
        Self::Resample2d,
        Self::GruCell,
        Self::LstmGates,
        Self::LstmStep,
        Self::StridedCopy,
        Self::ConcatInsert,
        Self::Pad,
        Self::Triangular,
        Self::Gather,
        Self::Scatter,
    ];

    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Unary => "webnn_unary",
            Self::Binary => "webnn_binary",
            Self::Where => "webnn_where",
            Self::Quantize => "webnn_quantize",
            Self::Gemm => "webnn_gemm",
            Self::Conv2d => "webnn_conv2d",
            Self::Pool2d => "webnn_pool2d",
            Self::BatchNorm => "webnn_batch_norm",
            Self::Norm => "webnn_norm",
            Self::Softmax => "webnn_softmax",
            Self::Reduce => "webnn_reduce",
            Self::CumSum => "webnn_cumsum",
            Self::Resample2d => "webnn_resample2d",
            Self::GruCell => "webnn_gru_cell",
            Self::LstmGates => "webnn_lstm_gates",
            Self::LstmStep => "webnn_lstm_step",
            Self::StridedCopy => "webnn_strided_copy",
            Self::ConcatInsert => "webnn_concat_insert",
            Self::Pad => "webnn_pad",
            Self::Triangular => "webnn_triangular",
            Self::Gather => "webnn_gather",
            Self::Scatter => "webnn_scatter",
        }
    }

    pub fn emit_wgsl(self, workgroup_size: u32) -> String {
        match self {
            Self::Unary => emit_unary_wgsl(workgroup_size),
            Self::Binary => emit_binary_wgsl(workgroup_size),
            Self::Where => emit_where_wgsl(workgroup_size),
            Self::Quantize => emit_quantize_wgsl(workgroup_size),
            Self::Gemm => emit_gemm_wgsl(workgroup_size),
            Self::Conv2d => emit_conv2d_wgsl(workgroup_size),
            Self::Pool2d => emit_pool2d_wgsl(workgroup_size),
            Self::BatchNorm => emit_batch_norm_wgsl(workgroup_size),
            Self::Norm => emit_norm_wgsl(workgroup_size),
            Self::Softmax => emit_softmax_wgsl(workgroup_size),
            Self::Reduce => emit_reduce_wgsl(workgroup_size),
            Self::CumSum => emit_cumsum_wgsl(workgroup_size),
            Self::Resample2d => emit_resample2d_wgsl(workgroup_size),
            Self::GruCell => emit_gru_cell_wgsl(workgroup_size),
            Self::LstmGates => emit_lstm_gates_wgsl(workgroup_size),
            Self::LstmStep => emit_lstm_step_wgsl(workgroup_size),
            Self::StridedCopy => emit_strided_copy_wgsl(workgroup_size),
            Self::ConcatInsert => emit_concat_insert_wgsl(workgroup_size),
            Self::Pad => emit_pad_wgsl(workgroup_size),
            Self::Triangular => emit_triangular_wgsl(workgroup_size),
            Self::Gather => emit_gather_wgsl(workgroup_size),
            Self::Scatter => emit_scatter_wgsl(workgroup_size),
        }
    }
}

/// Maps any [`MlOp`] (including fused operators) to its primary [`WebNnKernelKind`].
pub fn kernel_kind_for_op(op: &MlOp) -> WebNnKernelKind {
    match op {
        MlOp::Abs
        | MlOp::Ceil
        | MlOp::Cos
        | MlOp::Erf
        | MlOp::Exp
        | MlOp::Floor
        | MlOp::Identity
        | MlOp::Log
        | MlOp::Neg
        | MlOp::Reciprocal
        | MlOp::RoundEven
        | MlOp::Sign
        | MlOp::Sin
        | MlOp::Sqrt
        | MlOp::Tan
        | MlOp::LogicalNot
        | MlOp::IsNaN
        | MlOp::IsInfinite
        | MlOp::Clamp(_)
        | MlOp::Elu(_)
        | MlOp::Gelu
        | MlOp::HardSigmoid(_)
        | MlOp::HardSwish
        | MlOp::LeakyRelu(_)
        | MlOp::Linear(_)
        | MlOp::Relu
        | MlOp::Sigmoid
        | MlOp::Softplus
        | MlOp::Softsign
        | MlOp::Tanh
        | MlOp::Cast { .. } => WebNnKernelKind::Unary,

        MlOp::Add
        | MlOp::Sub
        | MlOp::Mul
        | MlOp::Div
        | MlOp::Max
        | MlOp::Min
        | MlOp::Pow
        | MlOp::Equal
        | MlOp::NotEqual
        | MlOp::Greater
        | MlOp::GreaterOrEqual
        | MlOp::Lesser
        | MlOp::LesserOrEqual
        | MlOp::LogicalAnd
        | MlOp::LogicalOr
        | MlOp::LogicalXor
        | MlOp::PRelu => WebNnKernelKind::Binary,

        MlOp::Where => WebNnKernelKind::Where,
        MlOp::QuantizeLinear | MlOp::DequantizeLinear => WebNnKernelKind::Quantize,

        MlOp::Matmul | MlOp::Gemm(_) | MlOp::FusedGemm { .. } | MlOp::FusedMatmulAdd { .. } => {
            WebNnKernelKind::Gemm
        }

        MlOp::Conv2d(_) | MlOp::ConvTranspose2d(_) | MlOp::FusedConv2d { .. } => {
            WebNnKernelKind::Conv2d
        }
        MlOp::AveragePool2d(_) | MlOp::L2Pool2d(_) | MlOp::MaxPool2d(_) => WebNnKernelKind::Pool2d,

        MlOp::BatchNormalization(_) => WebNnKernelKind::BatchNorm,
        MlOp::InstanceNormalization(_) | MlOp::LayerNormalization(_) => WebNnKernelKind::Norm,
        MlOp::Softmax { .. } => WebNnKernelKind::Softmax,

        MlOp::ArgMin(_)
        | MlOp::ArgMax(_)
        | MlOp::ReduceL1(_)
        | MlOp::ReduceL2(_)
        | MlOp::ReduceLogSum(_)
        | MlOp::ReduceLogSumExp(_)
        | MlOp::ReduceMax(_)
        | MlOp::ReduceMean(_)
        | MlOp::ReduceMin(_)
        | MlOp::ReduceProduct(_)
        | MlOp::ReduceSum(_)
        | MlOp::ReduceSumSquare(_) => WebNnKernelKind::Reduce,

        MlOp::CumulativeSum(_) => WebNnKernelKind::CumSum,
        MlOp::Resample2d(_) => WebNnKernelKind::Resample2d,

        MlOp::Gru(_) | MlOp::GruCell(_) => WebNnKernelKind::GruCell,
        MlOp::Lstm(_) | MlOp::LstmCell(_) => WebNnKernelKind::LstmGates,

        MlOp::Expand
        | MlOp::Reshape
        | MlOp::Reverse(_)
        | MlOp::Slice(_)
        | MlOp::Split(_)
        | MlOp::Tile { .. }
        | MlOp::Transpose(_) => WebNnKernelKind::StridedCopy,

        MlOp::Concat { .. } => WebNnKernelKind::ConcatInsert,
        MlOp::Pad(_) => WebNnKernelKind::Pad,
        MlOp::Triangular(_) => WebNnKernelKind::Triangular,
        MlOp::Gather(_) | MlOp::GatherElements(_) | MlOp::GatherND => WebNnKernelKind::Gather,
        MlOp::ScatterElements(_) | MlOp::ScatterND => WebNnKernelKind::Scatter,

        MlOp::FusedQdqPattern { inner_op } => kernel_kind_for_op(inner_op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etalon_wgsl_forge::{validate_wgsl, verify_wgsl_struct_layout};

    #[test]
    fn all_22_webnn_wgsl_kernels_pass_prism_validation() {
        for kind in WebNnKernelKind::ALL {
            let wgsl = kind.emit_wgsl(DEFAULT_WORKGROUP_SIZE);
            let report = validate_wgsl(&wgsl).unwrap_or_else(|e| {
                panic!("Prism validation failed for {kind:?}: {e}");
            });
            assert!(report.prism_validated);
            assert_eq!(
                report.entry_points,
                vec![kind.entry_point().to_string()],
                "entry point mismatch for {kind:?}"
            );
        }
    }

    #[test]
    fn etalon_wgsl_forge_fast_and_matmul_kernels_validate() {
        for op in [
            MlOp::Add,
            MlOp::Mul,
            MlOp::Linear(webnn_core::LinearOptions::default()),
        ] {
            let src = emit_forge_fast_kernel(&op, DEFAULT_WORKGROUP_SIZE)
                .expect("forge fast emit")
                .expect("some wgsl");
            let report = validate_wgsl(&src).expect("Prism validate forge fast");
            assert!(report.prism_validated);
        }

        let gemv_src =
            emit_forge_matmul_wgsl(1, 64, 64, false, DEFAULT_WORKGROUP_SIZE).expect("forge gemv");
        assert!(
            validate_wgsl(&gemv_src)
                .expect("validate gemv")
                .prism_validated
        );

        let gemm_src =
            emit_forge_matmul_wgsl(32, 64, 64, false, DEFAULT_WORKGROUP_SIZE).expect("forge gemm");
        assert!(
            validate_wgsl(&gemm_src)
                .expect("validate gemm")
                .prism_validated
        );

        let coop_src = emit_forge_matmul_wgsl(16, 64, 64, true, DEFAULT_WORKGROUP_SIZE)
            .expect("forge coopmat");
        assert!(coop_src.contains("enable etalon_cooperative_matrix;"));
    }

    #[test]
    fn all_uniform_struct_layouts_match_prism_layouter() {
        macro_rules! check_struct {
            ($kind:expr, $ty:ty, $name:expr, [$($f:ident),*]) => {{
                let wgsl = $kind.emit_wgsl(DEFAULT_WORKGROUP_SIZE);
                verify_wgsl_struct_layout(
                    &wgsl,
                    $name,
                    core::mem::size_of::<$ty>(),
                    core::mem::align_of::<$ty>(),
                    &[$((stringify!($f), core::mem::offset_of!($ty, $f))),*],
                )
                .unwrap_or_else(|e| panic!("layout mismatch for {}: {e}", $name));
            }};
        }

        check_struct!(
            WebNnKernelKind::Unary,
            UnaryParams,
            "UnaryParams",
            [
                total_elems,
                in_dtype,
                out_dtype,
                op_code,
                param0,
                param1,
                min_lo,
                min_hi,
                max_lo,
                max_hi,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::Binary,
            BinaryParams,
            "BinaryParams",
            [
                a_strides,
                b_strides,
                out_strides,
                rank,
                total_elems,
                a_dtype,
                b_dtype,
                out_dtype,
                op_code,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::Where,
            WhereParams,
            "WhereParams",
            [
                cond_strides,
                t_strides,
                f_strides,
                out_strides,
                rank,
                total_elems,
                val_dtype,
                _pad
            ]
        );
        check_struct!(
            WebNnKernelKind::Quantize,
            QuantParams,
            "QuantParams",
            [
                in_strides,
                scale_strides,
                scale_blocks,
                zp_strides,
                zp_blocks,
                out_strides,
                rank,
                total_elems,
                in_dtype,
                scale_dtype,
                zp_dtype,
                out_dtype,
                is_dequant,
                _pad
            ]
        );
        check_struct!(
            WebNnKernelKind::Gemm,
            GemmParams,
            "GemmParams",
            [
                a_batch_strides,
                b_batch_strides,
                c_strides,
                out_batch_strides,
                batch_count,
                batch_rank,
                m,
                n,
                k,
                a_transpose,
                b_transpose,
                has_c,
                alpha,
                beta,
                a_dtype,
                b_dtype,
                c_dtype,
                out_dtype,
                act_code,
                _pad,
                act_p0,
                act_p1,
                _pad1,
                _pad2
            ]
        );
        check_struct!(
            WebNnKernelKind::Conv2d,
            Conv2dParams,
            "Conv2dParams",
            [
                batch,
                in_c,
                in_h,
                in_w,
                out_c,
                out_h,
                out_w,
                k_h,
                k_w,
                pad_top,
                pad_left,
                stride_h,
                stride_w,
                dil_h,
                dil_w,
                groups,
                input_layout,
                filter_layout,
                has_bias,
                dtype,
                act_code,
                is_transpose,
                act_p0,
                act_p1
            ]
        );
        check_struct!(
            WebNnKernelKind::Pool2d,
            Pool2dParams,
            "Pool2dParams",
            [
                batch,
                channels,
                in_h,
                in_w,
                out_h,
                out_w,
                k_h,
                k_w,
                pad_top,
                pad_left,
                stride_h,
                stride_w,
                dil_h,
                dil_w,
                tensor_layout,
                pool_kind,
                dtype,
                _pad0,
                _pad1,
                _pad2
            ]
        );
        check_struct!(
            WebNnKernelKind::BatchNorm,
            BatchNormParams,
            "BatchNormParams",
            [
                shape,
                strides,
                rank,
                total_elems,
                axis,
                has_scale,
                has_bias,
                dtype,
                epsilon,
                _pad
            ]
        );
        check_struct!(
            WebNnKernelKind::Norm,
            NormParams,
            "NormParams",
            [
                in_shape,
                in_strides,
                scale_strides,
                bias_strides,
                rank,
                total_elems,
                axes_mask,
                tensor_layout,
                is_instance_norm,
                has_scale,
                has_bias,
                dtype,
                epsilon,
                _pad0,
                _pad1,
                _pad2
            ]
        );
        check_struct!(
            WebNnKernelKind::Softmax,
            SoftmaxParams,
            "SoftmaxParams",
            [shape, strides, rank, total_elems, axis, dtype]
        );
        check_struct!(
            WebNnKernelKind::Reduce,
            ReduceParams,
            "ReduceParams",
            [
                out_strides,
                outer_in_strides,
                reduce_flat_strides,
                reduce_in_strides,
                outer_rank,
                reduce_rank,
                total_out,
                total_reduce,
                op_code,
                in_dtype,
                out_dtype,
                _pad
            ]
        );
        check_struct!(
            WebNnKernelKind::CumSum,
            CumSumParams,
            "CumSumParams",
            [
                shape,
                strides,
                rank,
                total_elems,
                axis,
                exclusive,
                reversed,
                dtype,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::Resample2d,
            Resample2dParams,
            "Resample2dParams",
            [
                in_shape,
                in_strides,
                out_shape,
                out_strides,
                rank,
                total_elems,
                axis_h,
                axis_w,
                mode,
                dtype,
                scale_h,
                scale_w
            ]
        );
        check_struct!(
            WebNnKernelKind::GruCell,
            RnnCellParams,
            "RnnCellParams",
            [
                batch_size,
                input_size,
                hidden_size,
                tensor_layout,
                has_bias,
                has_rec_bias,
                has_peephole,
                reset_after,
                act0,
                act1,
                act2,
                dtype,
                input_offset,
                hidden_in_offset,
                hidden_out_offset,
                cell_in_offset,
                cell_out_offset,
                weight_offset,
                rec_weight_offset,
                bias_offset,
                rec_bias_offset,
                peephole_offset,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::StridedCopy,
            StridedCopyParams,
            "StridedCopyParams",
            [
                in_shape,
                in_strides,
                out_shape,
                out_strides,
                starts,
                step_strides,
                rank,
                total_out,
                reverse_mask,
                tile_mode,
                dtype,
                _pad0,
                _pad1,
                _pad2
            ]
        );
        check_struct!(
            WebNnKernelKind::ConcatInsert,
            ConcatSliceParams,
            "ConcatSliceParams",
            [
                src_shape,
                src_strides,
                dst_strides,
                rank,
                src_total,
                axis,
                axis_offset,
                dtype,
                dst_total,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::Pad,
            PadParams,
            "PadParams",
            [
                in_shape,
                in_strides,
                out_strides,
                begin_pad,
                rank,
                total_out,
                mode,
                dtype,
                pad_value,
                pad_value_lo,
                pad_value_hi,
                _pad2
            ]
        );
        check_struct!(
            WebNnKernelKind::Triangular,
            TriangularParams,
            "TriangularParams",
            [
                rows,
                cols,
                total_elems,
                upper,
                diagonal,
                dtype,
                _pad0,
                _pad1
            ]
        );
        check_struct!(
            WebNnKernelKind::Gather,
            GatherParams,
            "GatherParams",
            [
                in_shape,
                in_strides,
                idx_shape,
                idx_strides,
                out_shape,
                out_strides,
                in_rank,
                idx_rank,
                out_rank,
                total_out,
                axis,
                kind,
                val_dtype,
                idx_dtype
            ]
        );
        check_struct!(
            WebNnKernelKind::Scatter,
            ScatterParams,
            "ScatterParams",
            [
                out_shape,
                out_strides,
                idx_shape,
                idx_strides,
                upd_strides,
                out_rank,
                idx_rank,
                total_out,
                num_updates,
                axis,
                kind,
                val_dtype,
                idx_dtype,
                slice_size,
                idx_tuple_len,
                _pad0,
                _pad1
            ]
        );
    }
}
