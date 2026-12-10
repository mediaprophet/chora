//! Clean-room W3C WebNN `MLGraphBuilder` and `MLGraph` with full static validation.

use crate::backend::{BackendError, CompiledGraph, TensorBacking, TensorBackingMut};
use crate::context::MlContext;
use crate::dtype::encode_f64_values;
use crate::fusion::{optimize_graph, verify_acyclic_topological_order};
use crate::shape::{
    ValidationError, broadcast_shapes, infer_arg_min_max, infer_batch_norm, infer_concat,
    infer_conv_transpose2d, infer_conv2d, infer_cumulative_sum, infer_expand, infer_gather,
    infer_gather_elements, infer_gather_nd, infer_gemm, infer_gru, infer_gru_cell,
    infer_instance_norm, infer_layer_norm, infer_lstm, infer_lstm_cell, infer_matmul, infer_pad,
    infer_pool2d, infer_reduce, infer_resample2d, infer_reshape, infer_reverse,
    infer_scatter_elements, infer_scatter_nd, infer_slice, infer_split, infer_tile,
    infer_transpose, infer_triangular, infer_where, validate_descriptor_size,
};
use crate::types::{
    ArgMinMaxOptions, BatchNormalizationOptions, ClampOptions, Conv2dOptions,
    ConvTranspose2dOptions, CumulativeSumOptions, EluOptions, GatherOptions, GemmOptions,
    GruCellOptions, GruOptions, HardSigmoidOptions, InstanceNormalizationOptions,
    LayerNormalizationOptions, LeakyReluOptions, LinearOptions, LstmCellOptions, LstmOptions,
    MlConstantPayload, MlGraphIr, MlNode, MlOp, MlOperand, MlOperandDataType, MlOperandDescriptor,
    MlOperandKind, MlTensorLimits, NodeId, OperandId, P64ByteSource, PadOptions, Pool2dOptions,
    ReduceOptions, Resample2dOptions, ReverseOptions, ScatterOptions, SliceOptions, SplitOptions,
    TransposeOptions, TriangularOptions,
};
use hashbrown::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_BUILDER_ID: AtomicU64 = AtomicU64::new(1);

/// Handle to an `MLOperand` created by an [`MlGraphBuilder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlOperandHandle {
    pub id: OperandId,
    pub builder_id: u64,
    pub descriptor: MlOperandDescriptor,
}

impl MlOperandHandle {
    pub fn data_type(&self) -> MlOperandDataType {
        self.descriptor.data_type
    }

    pub fn shape(&self) -> &[u32] {
        &self.descriptor.shape
    }

    pub fn rank(&self) -> usize {
        self.descriptor.rank()
    }
}

/// Built executable `MLGraph` owning its validated IR and backend-compiled executable.
pub struct MlGraph {
    ir: Arc<MlGraphIr>,
    compiled: Box<dyn CompiledGraph>,
    destroyed: AtomicBool,
}

impl MlGraph {
    pub fn ir(&self) -> &MlGraphIr {
        &self.ir
    }

    pub fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    pub fn destroy(&self) {
        self.destroyed.store(true, Ordering::Release);
    }

    pub fn input_names(&self) -> &[String] {
        self.compiled.input_names()
    }

    pub fn output_names(&self) -> &[String] {
        self.compiled.output_names()
    }

    pub fn compute(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
    ) -> Result<Vec<(String, Vec<u8>)>, ValidationError> {
        if self.is_destroyed() {
            return Err(ValidationError::InvalidStateError(
                "MLGraph has been destroyed".to_string(),
            ));
        }
        self.compiled
            .compute(inputs)
            .map_err(|e| ValidationError::DataError(e.to_string()))
    }

    pub fn dispatch(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
        outputs: &mut [(&str, TensorBackingMut<'_>)],
    ) -> Result<(), ValidationError> {
        if self.is_destroyed() {
            return Err(ValidationError::InvalidStateError(
                "MLGraph has been destroyed".to_string(),
            ));
        }
        self.compiled
            .dispatch(inputs, outputs)
            .map_err(|e| ValidationError::DataError(e.to_string()))
    }

    pub fn compiled(&self) -> &dyn CompiledGraph {
        &*self.compiled
    }
}

/// Clean-room W3C WebNN `MLGraphBuilder`.
pub struct MlGraphBuilder {
    builder_id: u64,
    context: Arc<MlContext>,
    built: bool,
    operands: Vec<MlOperand>,
    nodes: Vec<MlNode>,
    inputs: Vec<(String, OperandId)>,
    input_names: HashSet<String>,
    constants: Vec<(OperandId, MlConstantPayload)>,
}

impl MlGraphBuilder {
    pub fn new(context: Arc<MlContext>) -> Self {
        Self {
            builder_id: NEXT_BUILDER_ID.fetch_add(1, Ordering::Relaxed),
            context,
            built: false,
            operands: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            input_names: HashSet::new(),
            constants: Vec::new(),
        }
    }

    pub fn builder_id(&self) -> u64 {
        self.builder_id
    }

    pub fn context(&self) -> &Arc<MlContext> {
        &self.context
    }

    fn check_ready(&self) -> Result<(), ValidationError> {
        if self.context.is_destroyed() {
            return Err(ValidationError::InvalidStateError(
                "MLContext has been destroyed".to_string(),
            ));
        }
        if self.built {
            return Err(ValidationError::InvalidStateError(
                "MLGraphBuilder has already built a graph".to_string(),
            ));
        }
        Ok(())
    }

    fn check_operand(
        &self,
        op: &MlOperandHandle,
        label: &str,
    ) -> Result<OperandId, ValidationError> {
        if op.builder_id != self.builder_id {
            return Err(ValidationError::TypeError(format!(
                "[{label}] operand belongs to a different MLGraphBuilder"
            )));
        }
        if (op.id as usize) >= self.operands.len() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] unknown operand id {}",
                op.id
            )));
        }
        Ok(op.id)
    }

    fn check_limits(
        &self,
        limits: &MlTensorLimits,
        desc: &MlOperandDescriptor,
        op_name: &str,
        role: &str,
        label: &str,
    ) -> Result<(), ValidationError> {
        if !limits.data_types.contains(&desc.data_type) {
            return Err(ValidationError::TypeError(format!(
                "[{label}] {op_name} {role} unsupported dataType {:?}",
                desc.data_type
            )));
        }
        if !limits.rank_range.contains(desc.rank()) {
            return Err(ValidationError::TypeError(format!(
                "[{label}] {op_name} {role} unsupported rank {} (allowed {}..={})",
                desc.rank(),
                limits.rank_range.min,
                limits.rank_range.max
            )));
        }
        let max_bytes = self.context.op_support_limits().max_tensor_byte_length;
        validate_descriptor_size(desc, max_bytes)?;
        Ok(())
    }

    fn push_operand(
        &mut self,
        kind: MlOperandKind,
        descriptor: MlOperandDescriptor,
    ) -> MlOperandHandle {
        let id = self.operands.len() as OperandId;
        self.operands.push(MlOperand {
            id,
            kind,
            descriptor: descriptor.clone(),
        });
        MlOperandHandle {
            id,
            builder_id: self.builder_id,
            descriptor,
        }
    }

    fn push_node(
        &mut self,
        op: MlOp,
        inputs: Vec<OperandId>,
        out_descriptors: Vec<MlOperandDescriptor>,
        label: &str,
    ) -> Vec<MlOperandHandle> {
        let node_id = self.nodes.len() as NodeId;
        let mut out_handles = Vec::with_capacity(out_descriptors.len());
        let mut out_ids = Vec::with_capacity(out_descriptors.len());
        for desc in out_descriptors {
            let handle = self.push_operand(MlOperandKind::Intermediate, desc);
            out_ids.push(handle.id);
            out_handles.push(handle);
        }
        self.nodes.push(MlNode {
            id: node_id,
            op,
            inputs,
            outputs: out_ids,
            label: label.to_string(),
        });
        out_handles
    }

    pub fn input(
        &mut self,
        name: &str,
        descriptor: MlOperandDescriptor,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        if name.is_empty() {
            return Err(ValidationError::TypeError(
                "input name must not be empty".to_string(),
            ));
        }
        if self.input_names.contains(name) {
            return Err(ValidationError::TypeError(format!(
                "duplicate input name '{name}'"
            )));
        }
        let limits = self.context.op_support_limits().input.clone();
        self.check_limits(&limits, &descriptor, "input", "descriptor", name)?;
        let handle = self.push_operand(
            MlOperandKind::Input {
                name: name.to_string(),
            },
            descriptor,
        );
        self.input_names.insert(name.to_string());
        self.inputs.push((name.to_string(), handle.id));
        Ok(handle)
    }

    pub fn constant(
        &mut self,
        descriptor: MlOperandDescriptor,
        bytes: &[u8],
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let limits = self.context.op_support_limits().constant.clone();
        self.check_limits(&limits, &descriptor, "constant", "descriptor", "constant")?;
        let expected = descriptor.byte_len().ok_or_else(|| {
            ValidationError::TypeError("constant byte length overflow".to_string())
        })?;
        if bytes.len() != expected {
            return Err(ValidationError::TypeError(format!(
                "constant byte length mismatch: expected {expected}, got {}",
                bytes.len()
            )));
        }
        let handle = self.push_operand(MlOperandKind::Constant, descriptor);
        self.constants.push((
            handle.id,
            MlConstantPayload::Bytes(Arc::from(bytes.to_vec().into_boxed_slice())),
        ));
        Ok(handle)
    }

    pub fn constant_scalar(
        &mut self,
        data_type: MlOperandDataType,
        value: f64,
    ) -> Result<MlOperandHandle, ValidationError> {
        let bytes = encode_f64_values(data_type, &[value]);
        self.constant(MlOperandDescriptor::new(data_type, vec![]), &bytes)
    }

    /// Bind a zero-copy `.p64` weight slice directly into the graph as an `MLOperand` constant.
    pub fn constant_p64(
        &mut self,
        descriptor: MlOperandDescriptor,
        source: Arc<dyn P64ByteSource>,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let limits = self.context.op_support_limits().constant.clone();
        self.check_limits(&limits, &descriptor, "constant_p64", "descriptor", "p64")?;
        let handle = self.push_operand(MlOperandKind::Constant, descriptor);
        self.constants
            .push((handle.id, MlConstantPayload::P64(source)));
        Ok(handle)
    }

    // -------------------------------------------------------------------------
    // Elementwise binary, comparison & logical
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn binary_op(
        &mut self,
        op_name: &str,
        op: MlOp,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        limits_a: MlTensorLimits,
        limits_b: MlTensorLimits,
        limits_out: MlTensorLimits,
        out_dtype_override: Option<MlOperandDataType>,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let a_id = self.check_operand(a, label)?;
        let b_id = self.check_operand(b, label)?;
        if a.data_type() != b.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] {op_name} dataType mismatch: {:?} vs {:?}",
                a.data_type(),
                b.data_type()
            )));
        }
        self.check_limits(&limits_a, &a.descriptor, op_name, "a", label)?;
        self.check_limits(&limits_b, &b.descriptor, op_name, "b", label)?;
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let out_desc =
            MlOperandDescriptor::new(out_dtype_override.unwrap_or(a.data_type()), out_shape);
        self.check_limits(&limits_out, &out_desc, op_name, "output", label)?;
        Ok(self
            .push_node(op, vec![a_id, b_id], vec![out_desc], label)
            .remove(0))
    }

    #[allow(clippy::too_many_arguments)]
    fn unary_op(
        &mut self,
        op_name: &str,
        op: MlOp,
        input: &MlOperandHandle,
        limits_in: MlTensorLimits,
        limits_out: MlTensorLimits,
        out_dtype_override: Option<MlOperandDataType>,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let in_id = self.check_operand(input, label)?;
        self.check_limits(&limits_in, &input.descriptor, op_name, "input", label)?;
        let out_desc = MlOperandDescriptor::new(
            out_dtype_override.unwrap_or(input.data_type()),
            input.shape().to_vec(),
        );
        self.check_limits(&limits_out, &out_desc, op_name, "output", label)?;
        Ok(self
            .push_node(op, vec![in_id], vec![out_desc], label)
            .remove(0))
    }

    pub fn add(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().add.clone();
        self.binary_op("add", MlOp::Add, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn sub(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().sub.clone();
        self.binary_op("sub", MlOp::Sub, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn mul(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().mul.clone();
        self.binary_op("mul", MlOp::Mul, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn div(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().div.clone();
        self.binary_op("div", MlOp::Div, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn max(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().max.clone();
        self.binary_op("max", MlOp::Max, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn min(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().min.clone();
        self.binary_op("min", MlOp::Min, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn pow(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().pow.clone();
        self.binary_op("pow", MlOp::Pow, a, b, l.a, l.b, l.output, None, label)
    }

    pub fn equal(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().equal.clone();
        self.binary_op(
            "equal",
            MlOp::Equal,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn not_equal(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().not_equal.clone();
        self.binary_op(
            "notEqual",
            MlOp::NotEqual,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn greater(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().greater.clone();
        self.binary_op(
            "greater",
            MlOp::Greater,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn greater_or_equal(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().greater_or_equal.clone();
        self.binary_op(
            "greaterOrEqual",
            MlOp::GreaterOrEqual,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn lesser(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().lesser.clone();
        self.binary_op(
            "lesser",
            MlOp::Lesser,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn lesser_or_equal(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().lesser_or_equal.clone();
        self.binary_op(
            "lesserOrEqual",
            MlOp::LesserOrEqual,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn logical_not(
        &mut self,
        a: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().logical_not.clone();
        self.unary_op(
            "logicalNot",
            MlOp::LogicalNot,
            a,
            l.input,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn logical_and(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().logical_and.clone();
        self.binary_op(
            "logicalAnd",
            MlOp::LogicalAnd,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn logical_or(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().logical_or.clone();
        self.binary_op(
            "logicalOr",
            MlOp::LogicalOr,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn logical_xor(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().logical_xor.clone();
        self.binary_op(
            "logicalXor",
            MlOp::LogicalXor,
            a,
            b,
            l.a,
            l.b,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn is_nan(
        &mut self,
        a: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().is_nan.clone();
        self.unary_op(
            "isNaN",
            MlOp::IsNaN,
            a,
            l.input,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn is_infinite(
        &mut self,
        a: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().is_infinite.clone();
        self.unary_op(
            "isInfinite",
            MlOp::IsInfinite,
            a,
            l.input,
            l.output,
            Some(MlOperandDataType::Uint8),
            label,
        )
    }

    pub fn where_op(
        &mut self,
        condition: &MlOperandHandle,
        true_value: &MlOperandHandle,
        false_value: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let cid = self.check_operand(condition, label)?;
        let tid = self.check_operand(true_value, label)?;
        let fid = self.check_operand(false_value, label)?;
        if true_value.data_type() != false_value.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] where trueValue and falseValue dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().where_op.clone();
        self.check_limits(
            &l.condition,
            &condition.descriptor,
            "where",
            "condition",
            label,
        )?;
        self.check_limits(
            &l.true_value,
            &true_value.descriptor,
            "where",
            "trueValue",
            label,
        )?;
        self.check_limits(
            &l.false_value,
            &false_value.descriptor,
            "where",
            "falseValue",
            label,
        )?;
        let out_shape = infer_where(condition.shape(), true_value.shape(), false_value.shape())?;
        let out_desc = MlOperandDescriptor::new(true_value.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "where", "output", label)?;
        Ok(self
            .push_node(MlOp::Where, vec![cid, tid, fid], vec![out_desc], label)
            .remove(0))
    }

    // -------------------------------------------------------------------------
    // Elementwise unary & activations
    // -------------------------------------------------------------------------

    pub fn abs(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().abs.clone();
        self.unary_op("abs", MlOp::Abs, x, l.input, l.output, None, label)
    }
    pub fn ceil(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().ceil.clone();
        self.unary_op("ceil", MlOp::Ceil, x, l.input, l.output, None, label)
    }
    pub fn cos(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().cos.clone();
        self.unary_op("cos", MlOp::Cos, x, l.input, l.output, None, label)
    }
    pub fn erf(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().erf.clone();
        self.unary_op("erf", MlOp::Erf, x, l.input, l.output, None, label)
    }
    pub fn exp(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().exp.clone();
        self.unary_op("exp", MlOp::Exp, x, l.input, l.output, None, label)
    }
    pub fn floor(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().floor.clone();
        self.unary_op("floor", MlOp::Floor, x, l.input, l.output, None, label)
    }
    pub fn identity(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().identity.clone();
        self.unary_op(
            "identity",
            MlOp::Identity,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }
    pub fn log(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().log.clone();
        self.unary_op("log", MlOp::Log, x, l.input, l.output, None, label)
    }
    pub fn neg(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().neg.clone();
        self.unary_op("neg", MlOp::Neg, x, l.input, l.output, None, label)
    }
    pub fn reciprocal(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reciprocal.clone();
        self.unary_op(
            "reciprocal",
            MlOp::Reciprocal,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }
    pub fn round_even(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().round_even.clone();
        self.unary_op(
            "roundEven",
            MlOp::RoundEven,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }
    pub fn sign(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().sign.clone();
        self.unary_op("sign", MlOp::Sign, x, l.input, l.output, None, label)
    }
    pub fn sin(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().sin.clone();
        self.unary_op("sin", MlOp::Sin, x, l.input, l.output, None, label)
    }
    pub fn sqrt(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().sqrt.clone();
        self.unary_op("sqrt", MlOp::Sqrt, x, l.input, l.output, None, label)
    }
    pub fn tan(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().tan.clone();
        self.unary_op("tan", MlOp::Tan, x, l.input, l.output, None, label)
    }

    pub fn clamp(
        &mut self,
        x: &MlOperandHandle,
        mut opts: ClampOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        if opts.min_value.is_nan() {
            opts.min_value = f32::NEG_INFINITY;
        }
        if opts.max_value.is_nan() {
            opts.max_value = f32::INFINITY;
        }
        if opts.min_value > opts.max_value {
            return Err(ValidationError::TypeError(format!(
                "[{label}] clamp minValue ({}) must be <= maxValue ({})",
                opts.min_value, opts.max_value
            )));
        }
        let l = self.context.op_support_limits().clamp.clone();
        self.unary_op(
            "clamp",
            MlOp::Clamp(opts),
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    /// W3C `clamp` accepting exact `MLNumber` (`double` or `bigint`) bounds without losing >24-bit integer precision.
    pub fn clamp_ml_number(
        &mut self,
        x: &MlOperandHandle,
        min_f64: Option<f64>,
        max_f64: Option<f64>,
        min_bigint: Option<i128>,
        max_bigint: Option<i128>,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let dt = x.data_type();
        let has_bigint = min_bigint.is_some() || max_bigint.is_some();
        if has_bigint && !matches!(dt, MlOperandDataType::Int64 | MlOperandDataType::Uint64) {
            return Err(ValidationError::TypeError(format!(
                "[{label}] clamp BigInt minValue/maxValue only valid for int64/uint64, got {dt:?}"
            )));
        }

        if dt.is_float() {
            let min_v = min_f64
                .map(|v| {
                    if v.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        v as f32
                    }
                })
                .unwrap_or(f32::NEG_INFINITY);
            let max_v = max_f64
                .map(|v| if v.is_nan() { f32::INFINITY } else { v as f32 })
                .unwrap_or(f32::INFINITY);
            return self.clamp(
                x,
                ClampOptions {
                    min_value: min_v,
                    max_value: max_v,
                },
                label,
            );
        }

        let (dt_min, dt_max): (i128, i128) = match dt {
            MlOperandDataType::Int4 => (-8, 7),
            MlOperandDataType::Uint4 => (0, 15),
            MlOperandDataType::Int8 => (i8::MIN as i128, i8::MAX as i128),
            MlOperandDataType::Uint8 => (0, u8::MAX as i128),
            MlOperandDataType::Int32 => (i32::MIN as i128, i32::MAX as i128),
            MlOperandDataType::Uint32 => (0, u32::MAX as i128),
            MlOperandDataType::Int64 => (i64::MIN as i128, i64::MAX as i128),
            MlOperandDataType::Uint64 => (0, u64::MAX as i128),
            _ => (i128::MIN, i128::MAX),
        };
        let to_int_bound = |bi: Option<i128>, fl: Option<f64>, default: i128| -> i128 {
            if let Some(v) = bi {
                v.clamp(dt_min, dt_max)
            } else if let Some(f) = fl {
                if f.is_nan() {
                    default
                } else if f <= dt_min as f64 {
                    dt_min
                } else if f >= dt_max as f64 {
                    dt_max
                } else {
                    (f.trunc() as i128).clamp(dt_min, dt_max)
                }
            } else {
                default
            }
        };
        let lo = to_int_bound(min_bigint, min_f64, dt_min);
        let hi = to_int_bound(max_bigint, max_f64, dt_max);
        if lo > hi {
            return Err(ValidationError::TypeError(format!(
                "[{label}] clamp minValue ({lo}) must be <= maxValue ({hi})"
            )));
        }

        // If exact in f32, preserve single `MlOp::Clamp` node; otherwise decompose per W3C spec (`min(max(x, lo), hi)`).
        let lo_f32 = lo as f32;
        let hi_f32 = hi as f32;
        if (lo_f32 as i128) == lo && (hi_f32 as i128) == hi {
            return self.clamp(
                x,
                ClampOptions {
                    min_value: lo_f32,
                    max_value: hi_f32,
                },
                label,
            );
        }

        let encode_scalar = |v: i128| -> Vec<u8> {
            match dt {
                MlOperandDataType::Int64 => (v as i64).to_le_bytes().to_vec(),
                MlOperandDataType::Uint64 => (v as u64).to_le_bytes().to_vec(),
                _ => crate::dtype::encode_f64_values(dt, &[v as f64]),
            }
        };
        let mut cur = x.clone();
        if lo > dt_min {
            let c_lo = self.constant(MlOperandDescriptor::new(dt, vec![]), &encode_scalar(lo))?;
            cur = self.max(&cur, &c_lo, label)?;
        }
        if hi < dt_max {
            let c_hi = self.constant(MlOperandDescriptor::new(dt, vec![]), &encode_scalar(hi))?;
            cur = self.min(&cur, &c_hi, label)?;
        }
        if cur.id == x.id {
            return self.identity(x, label);
        }
        Ok(cur)
    }

    pub fn elu(
        &mut self,
        x: &MlOperandHandle,
        opts: EluOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        if !opts.alpha.is_finite() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] elu alpha must be finite"
            )));
        }
        let l = self.context.op_support_limits().elu.clone();
        self.unary_op("elu", MlOp::Elu(opts), x, l.input, l.output, None, label)
    }

    pub fn gelu(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().gelu.clone();
        self.unary_op("gelu", MlOp::Gelu, x, l.input, l.output, None, label)
    }

    pub fn hard_sigmoid(
        &mut self,
        x: &MlOperandHandle,
        opts: HardSigmoidOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        if !opts.alpha.is_finite() || !opts.beta.is_finite() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] hardSigmoid alpha/beta must be finite"
            )));
        }
        let l = self.context.op_support_limits().hard_sigmoid.clone();
        self.unary_op(
            "hardSigmoid",
            MlOp::HardSigmoid(opts),
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn hard_swish(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().hard_swish.clone();
        self.unary_op(
            "hardSwish",
            MlOp::HardSwish,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn leaky_relu(
        &mut self,
        x: &MlOperandHandle,
        opts: LeakyReluOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        if !opts.alpha.is_finite() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] leakyRelu alpha must be finite"
            )));
        }
        let l = self.context.op_support_limits().leaky_relu.clone();
        self.unary_op(
            "leakyRelu",
            MlOp::LeakyRelu(opts),
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn linear(
        &mut self,
        x: &MlOperandHandle,
        opts: LinearOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        if !opts.alpha.is_finite() || !opts.beta.is_finite() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] linear alpha/beta must be finite"
            )));
        }
        let l = self.context.op_support_limits().linear.clone();
        self.unary_op(
            "linear",
            MlOp::Linear(opts),
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn prelu(
        &mut self,
        input: &MlOperandHandle,
        slope: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().prelu.clone();
        self.binary_op(
            "prelu",
            MlOp::PRelu,
            input,
            slope,
            l.input,
            l.slope,
            l.output,
            None,
            label,
        )
    }

    pub fn relu(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().relu.clone();
        self.unary_op("relu", MlOp::Relu, x, l.input, l.output, None, label)
    }

    pub fn sigmoid(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().sigmoid.clone();
        self.unary_op("sigmoid", MlOp::Sigmoid, x, l.input, l.output, None, label)
    }

    pub fn softplus(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().softplus.clone();
        self.unary_op(
            "softplus",
            MlOp::Softplus,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn softsign(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().softsign.clone();
        self.unary_op(
            "softsign",
            MlOp::Softsign,
            x,
            l.input,
            l.output,
            None,
            label,
        )
    }

    pub fn tanh(
        &mut self,
        x: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().tanh.clone();
        self.unary_op("tanh", MlOp::Tanh, x, l.input, l.output, None, label)
    }

    // -------------------------------------------------------------------------
    // Matrix, convolution, pooling, normalization, softmax
    // -------------------------------------------------------------------------

    pub fn matmul(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let aid = self.check_operand(a, label)?;
        let bid = self.check_operand(b, label)?;
        if a.data_type() != b.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] matmul dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().matmul.clone();
        self.check_limits(&l.a, &a.descriptor, "matmul", "a", label)?;
        self.check_limits(&l.b, &b.descriptor, "matmul", "b", label)?;
        let out_shape = infer_matmul(a.shape(), b.shape())?;
        let out_desc = MlOperandDescriptor::new(a.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "matmul", "output", label)?;
        Ok(self
            .push_node(MlOp::Matmul, vec![aid, bid], vec![out_desc], label)
            .remove(0))
    }

    pub fn gemm(
        &mut self,
        a: &MlOperandHandle,
        b: &MlOperandHandle,
        c: Option<&MlOperandHandle>,
        mut opts: GemmOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let aid = self.check_operand(a, label)?;
        let bid = self.check_operand(b, label)?;
        if a.data_type() != b.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] gemm a and b dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().gemm.clone();
        self.check_limits(&l.a, &a.descriptor, "gemm", "a", label)?;
        self.check_limits(&l.b, &b.descriptor, "gemm", "b", label)?;
        let mut inputs = vec![aid, bid];
        let c_shape = if let Some(c_op) = c {
            let cid = self.check_operand(c_op, label)?;
            if c_op.data_type() != a.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gemm c dataType mismatch"
                )));
            }
            self.check_limits(&l.c, &c_op.descriptor, "gemm", "c", label)?;
            opts.has_c = true;
            inputs.push(cid);
            Some(c_op.shape())
        } else {
            opts.has_c = false;
            None
        };
        let out_shape = infer_gemm(a.shape(), b.shape(), c_shape, &opts)?;
        let out_desc = MlOperandDescriptor::new(a.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "gemm", "output", label)?;
        Ok(self
            .push_node(MlOp::Gemm(opts), inputs, vec![out_desc], label)
            .remove(0))
    }

    pub fn conv2d(
        &mut self,
        input: &MlOperandHandle,
        filter: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        mut opts: Conv2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let fid = self.check_operand(filter, label)?;
        if input.data_type() != filter.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] conv2d input and filter dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().conv2d.clone();
        self.check_limits(&l.input, &input.descriptor, "conv2d", "input", label)?;
        self.check_limits(&l.filter, &filter.descriptor, "conv2d", "filter", label)?;
        let mut inputs = vec![iid, fid];
        let b_shape = if let Some(b_op) = bias {
            let bid = self.check_operand(b_op, label)?;
            if b_op.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] conv2d bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b_op.descriptor, "conv2d", "bias", label)?;
            opts.has_bias = true;
            inputs.push(bid);
            Some(b_op.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let out_shape = infer_conv2d(input.shape(), filter.shape(), b_shape, &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "conv2d", "output", label)?;
        Ok(self
            .push_node(MlOp::Conv2d(opts), inputs, vec![out_desc], label)
            .remove(0))
    }

    pub fn conv_transpose2d(
        &mut self,
        input: &MlOperandHandle,
        filter: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        mut opts: ConvTranspose2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let fid = self.check_operand(filter, label)?;
        if input.data_type() != filter.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] convTranspose2d input and filter dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().conv_transpose2d.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "convTranspose2d",
            "input",
            label,
        )?;
        self.check_limits(
            &l.filter,
            &filter.descriptor,
            "convTranspose2d",
            "filter",
            label,
        )?;
        let mut inputs = vec![iid, fid];
        let b_shape = if let Some(b_op) = bias {
            let bid = self.check_operand(b_op, label)?;
            if b_op.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] convTranspose2d bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b_op.descriptor, "convTranspose2d", "bias", label)?;
            opts.has_bias = true;
            inputs.push(bid);
            Some(b_op.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let out_shape = infer_conv_transpose2d(input.shape(), filter.shape(), b_shape, &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "convTranspose2d", "output", label)?;
        Ok(self
            .push_node(MlOp::ConvTranspose2d(opts), inputs, vec![out_desc], label)
            .remove(0))
    }

    fn pool2d_op(
        &mut self,
        op_name: &str,
        op: MlOp,
        input: &MlOperandHandle,
        opts: &Pool2dOptions,
        limits: crate::types::MlSingleInputSupportLimits,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        self.check_limits(&limits.input, &input.descriptor, op_name, "input", label)?;
        let out_shape = infer_pool2d(input.shape(), opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&limits.output, &out_desc, op_name, "output", label)?;
        Ok(self
            .push_node(op, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn average_pool2d(
        &mut self,
        input: &MlOperandHandle,
        opts: Pool2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().average_pool2d.clone();
        self.pool2d_op(
            "averagePool2d",
            MlOp::AveragePool2d(opts.clone()),
            input,
            &opts,
            l,
            label,
        )
    }

    pub fn l2_pool2d(
        &mut self,
        input: &MlOperandHandle,
        opts: Pool2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().l2_pool2d.clone();
        self.pool2d_op(
            "l2Pool2d",
            MlOp::L2Pool2d(opts.clone()),
            input,
            &opts,
            l,
            label,
        )
    }

    pub fn max_pool2d(
        &mut self,
        input: &MlOperandHandle,
        opts: Pool2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().max_pool2d.clone();
        self.pool2d_op(
            "maxPool2d",
            MlOp::MaxPool2d(opts.clone()),
            input,
            &opts,
            l,
            label,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_normalization(
        &mut self,
        input: &MlOperandHandle,
        mean: &MlOperandHandle,
        variance: &MlOperandHandle,
        scale: Option<&MlOperandHandle>,
        bias: Option<&MlOperandHandle>,
        mut opts: BatchNormalizationOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let mid = self.check_operand(mean, label)?;
        let vid = self.check_operand(variance, label)?;
        if mean.data_type() != input.data_type() || variance.data_type() != input.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] batchNormalization operand dataTypes must match"
            )));
        }
        let l = self.context.op_support_limits().batch_normalization.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "batchNormalization",
            "input",
            label,
        )?;
        self.check_limits(
            &l.mean,
            &mean.descriptor,
            "batchNormalization",
            "mean",
            label,
        )?;
        self.check_limits(
            &l.variance,
            &variance.descriptor,
            "batchNormalization",
            "variance",
            label,
        )?;
        let mut inputs = vec![iid, mid, vid];
        let s_shape = if let Some(s) = scale {
            let sid = self.check_operand(s, label)?;
            if s.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] batchNormalization scale dataType mismatch"
                )));
            }
            self.check_limits(
                &l.scale,
                &s.descriptor,
                "batchNormalization",
                "scale",
                label,
            )?;
            opts.has_scale = true;
            inputs.push(sid);
            Some(s.shape())
        } else {
            opts.has_scale = false;
            None
        };
        let b_shape = if let Some(b) = bias {
            let bid = self.check_operand(b, label)?;
            if b.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] batchNormalization bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "batchNormalization", "bias", label)?;
            opts.has_bias = true;
            inputs.push(bid);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let out_shape = infer_batch_norm(
            input.shape(),
            mean.shape(),
            variance.shape(),
            s_shape,
            b_shape,
            &opts,
        )?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "batchNormalization", "output", label)?;
        Ok(self
            .push_node(
                MlOp::BatchNormalization(opts),
                inputs,
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn instance_normalization(
        &mut self,
        input: &MlOperandHandle,
        scale: Option<&MlOperandHandle>,
        bias: Option<&MlOperandHandle>,
        mut opts: InstanceNormalizationOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self
            .context
            .op_support_limits()
            .instance_normalization
            .clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "instanceNormalization",
            "input",
            label,
        )?;
        let mut inputs = vec![iid];
        let s_shape = if let Some(s) = scale {
            let sid = self.check_operand(s, label)?;
            if s.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] instanceNormalization scale dataType mismatch"
                )));
            }
            self.check_limits(
                &l.scale,
                &s.descriptor,
                "instanceNormalization",
                "scale",
                label,
            )?;
            opts.has_scale = true;
            inputs.push(sid);
            Some(s.shape())
        } else {
            opts.has_scale = false;
            None
        };
        let b_shape = if let Some(b) = bias {
            let bid = self.check_operand(b, label)?;
            if b.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] instanceNormalization bias dataType mismatch"
                )));
            }
            self.check_limits(
                &l.bias,
                &b.descriptor,
                "instanceNormalization",
                "bias",
                label,
            )?;
            opts.has_bias = true;
            inputs.push(bid);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let out_shape = infer_instance_norm(input.shape(), s_shape, b_shape, &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(
            &l.output,
            &out_desc,
            "instanceNormalization",
            "output",
            label,
        )?;
        Ok(self
            .push_node(
                MlOp::InstanceNormalization(opts),
                inputs,
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn layer_normalization(
        &mut self,
        input: &MlOperandHandle,
        scale: Option<&MlOperandHandle>,
        bias: Option<&MlOperandHandle>,
        mut opts: LayerNormalizationOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().layer_normalization.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "layerNormalization",
            "input",
            label,
        )?;
        let mut inputs = vec![iid];
        let s_shape = if let Some(s) = scale {
            let sid = self.check_operand(s, label)?;
            if s.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] layerNormalization scale dataType mismatch"
                )));
            }
            self.check_limits(
                &l.scale,
                &s.descriptor,
                "layerNormalization",
                "scale",
                label,
            )?;
            opts.has_scale = true;
            inputs.push(sid);
            Some(s.shape())
        } else {
            opts.has_scale = false;
            None
        };
        let b_shape = if let Some(b) = bias {
            let bid = self.check_operand(b, label)?;
            if b.data_type() != input.data_type() {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] layerNormalization bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "layerNormalization", "bias", label)?;
            opts.has_bias = true;
            inputs.push(bid);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let out_shape = infer_layer_norm(input.shape(), s_shape, b_shape, &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "layerNormalization", "output", label)?;
        Ok(self
            .push_node(
                MlOp::LayerNormalization(opts),
                inputs,
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn softmax(
        &mut self,
        input: &MlOperandHandle,
        axis: u32,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().softmax.clone();
        self.check_limits(&l.input, &input.descriptor, "softmax", "input", label)?;
        if input.rank() == 0 || axis as usize >= input.rank() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] softmax axis {axis} out of bounds for rank {}",
                input.rank()
            )));
        }
        let out_desc = input.descriptor.clone();
        self.check_limits(&l.output, &out_desc, "softmax", "output", label)?;
        Ok(self
            .push_node(MlOp::Softmax { axis }, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    // -------------------------------------------------------------------------
    // Reductions, argMin/argMax, cumulativeSum
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn arg_min_max_op(
        &mut self,
        op_name: &str,
        is_max: bool,
        input: &MlOperandHandle,
        axis: u32,
        opts: ArgMinMaxOptions,
        limits: crate::types::MlSingleInputSupportLimits,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        self.check_limits(&limits.input, &input.descriptor, op_name, "input", label)?;
        let mut opts = opts;
        opts.axis = axis;
        let out_shape = infer_arg_min_max(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(opts.output_data_type, out_shape);
        self.check_limits(&limits.output, &out_desc, op_name, "output", label)?;
        let op = if is_max {
            MlOp::ArgMax(opts)
        } else {
            MlOp::ArgMin(opts)
        };
        Ok(self
            .push_node(op, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn arg_min(
        &mut self,
        input: &MlOperandHandle,
        axis: u32,
        opts: ArgMinMaxOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().arg_min.clone();
        self.arg_min_max_op("argMin", false, input, axis, opts, l, label)
    }

    pub fn arg_max(
        &mut self,
        input: &MlOperandHandle,
        axis: u32,
        opts: ArgMinMaxOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().arg_max.clone();
        self.arg_min_max_op("argMax", true, input, axis, opts, l, label)
    }

    pub fn cumulative_sum(
        &mut self,
        input: &MlOperandHandle,
        axis: u32,
        exclusive: bool,
        reversed: bool,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().cumulative_sum.clone();
        self.check_limits(&l.input, &input.descriptor, "cumulativeSum", "input", label)?;
        let opts = CumulativeSumOptions {
            axis,
            exclusive,
            reversed,
        };
        let out_shape = infer_cumulative_sum(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "cumulativeSum", "output", label)?;
        Ok(self
            .push_node(MlOp::CumulativeSum(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    fn reduce_op(
        &mut self,
        op_name: &str,
        make_op: impl FnOnce(ReduceOptions) -> MlOp,
        input: &MlOperandHandle,
        opts: ReduceOptions,
        limits: crate::types::MlSingleInputSupportLimits,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        self.check_limits(&limits.input, &input.descriptor, op_name, "input", label)?;
        let out_shape = infer_reduce(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&limits.output, &out_desc, op_name, "output", label)?;
        Ok(self
            .push_node(make_op(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn reduce_l1(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_l1.clone();
        self.reduce_op("reduceL1", MlOp::ReduceL1, x, opts, l, label)
    }
    pub fn reduce_l2(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_l2.clone();
        self.reduce_op("reduceL2", MlOp::ReduceL2, x, opts, l, label)
    }
    pub fn reduce_log_sum(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_log_sum.clone();
        self.reduce_op("reduceLogSum", MlOp::ReduceLogSum, x, opts, l, label)
    }
    pub fn reduce_log_sum_exp(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_log_sum_exp.clone();
        self.reduce_op("reduceLogSumExp", MlOp::ReduceLogSumExp, x, opts, l, label)
    }
    pub fn reduce_max(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_max.clone();
        self.reduce_op("reduceMax", MlOp::ReduceMax, x, opts, l, label)
    }
    pub fn reduce_mean(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_mean.clone();
        self.reduce_op("reduceMean", MlOp::ReduceMean, x, opts, l, label)
    }
    pub fn reduce_min(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_min.clone();
        self.reduce_op("reduceMin", MlOp::ReduceMin, x, opts, l, label)
    }
    pub fn reduce_product(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_product.clone();
        self.reduce_op("reduceProduct", MlOp::ReduceProduct, x, opts, l, label)
    }
    pub fn reduce_sum(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_sum.clone();
        self.reduce_op("reduceSum", MlOp::ReduceSum, x, opts, l, label)
    }
    pub fn reduce_sum_square(
        &mut self,
        x: &MlOperandHandle,
        opts: ReduceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().reduce_sum_square.clone();
        self.reduce_op("reduceSumSquare", MlOp::ReduceSumSquare, x, opts, l, label)
    }

    // -------------------------------------------------------------------------
    // Shape, data movement & quantization
    // -------------------------------------------------------------------------

    pub fn cast(
        &mut self,
        input: &MlOperandHandle,
        to: MlOperandDataType,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        let l = self.context.op_support_limits().cast.clone();
        self.unary_op(
            "cast",
            MlOp::Cast { to },
            input,
            l.input,
            l.output,
            Some(to),
            label,
        )
    }

    pub fn concat(
        &mut self,
        inputs: &[&MlOperandHandle],
        axis: u32,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        if inputs.is_empty() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] concat requires at least 1 input"
            )));
        }
        let l = self.context.op_support_limits().concat.clone();
        let dt = inputs[0].data_type();
        let mut ids = Vec::with_capacity(inputs.len());
        let mut shapes = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let id = self.check_operand(inp, label)?;
            if inp.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] concat input dataTypes must match"
                )));
            }
            self.check_limits(&l.inputs, &inp.descriptor, "concat", "inputs", label)?;
            ids.push(id);
            shapes.push(inp.shape());
        }
        let out_shape = infer_concat(&shapes, axis)?;
        let out_desc = MlOperandDescriptor::new(dt, out_shape);
        self.check_limits(&l.output, &out_desc, "concat", "output", label)?;
        Ok(self
            .push_node(MlOp::Concat { axis }, ids, vec![out_desc], label)
            .remove(0))
    }

    pub fn expand(
        &mut self,
        input: &MlOperandHandle,
        new_shape: &[u32],
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().expand.clone();
        self.check_limits(&l.input, &input.descriptor, "expand", "input", label)?;
        let out_shape = infer_expand(input.shape(), new_shape)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "expand", "output", label)?;
        Ok(self
            .push_node(MlOp::Expand, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn gather(
        &mut self,
        input: &MlOperandHandle,
        indices: &MlOperandHandle,
        opts: GatherOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let idx_id = self.check_operand(indices, label)?;
        let l = self.context.op_support_limits().gather.clone();
        self.check_limits(&l.input, &input.descriptor, "gather", "input", label)?;
        self.check_limits(&l.indices, &indices.descriptor, "gather", "indices", label)?;
        let out_shape = infer_gather(input.shape(), indices.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "gather", "output", label)?;
        Ok(self
            .push_node(MlOp::Gather(opts), vec![iid, idx_id], vec![out_desc], label)
            .remove(0))
    }

    pub fn gather_elements(
        &mut self,
        input: &MlOperandHandle,
        indices: &MlOperandHandle,
        opts: GatherOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let idx_id = self.check_operand(indices, label)?;
        let l = self.context.op_support_limits().gather_elements.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "gatherElements",
            "input",
            label,
        )?;
        self.check_limits(
            &l.indices,
            &indices.descriptor,
            "gatherElements",
            "indices",
            label,
        )?;
        let out_shape = infer_gather_elements(input.shape(), indices.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "gatherElements", "output", label)?;
        Ok(self
            .push_node(
                MlOp::GatherElements(opts),
                vec![iid, idx_id],
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn gather_nd(
        &mut self,
        input: &MlOperandHandle,
        indices: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let idx_id = self.check_operand(indices, label)?;
        let l = self.context.op_support_limits().gather_nd.clone();
        self.check_limits(&l.input, &input.descriptor, "gatherND", "input", label)?;
        self.check_limits(
            &l.indices,
            &indices.descriptor,
            "gatherND",
            "indices",
            label,
        )?;
        let out_shape = infer_gather_nd(input.shape(), indices.shape())?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "gatherND", "output", label)?;
        Ok(self
            .push_node(MlOp::GatherND, vec![iid, idx_id], vec![out_desc], label)
            .remove(0))
    }

    pub fn pad(
        &mut self,
        input: &MlOperandHandle,
        opts: PadOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().pad.clone();
        self.check_limits(&l.input, &input.descriptor, "pad", "input", label)?;
        let out_shape = infer_pad(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "pad", "output", label)?;
        Ok(self
            .push_node(MlOp::Pad(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn resample2d(
        &mut self,
        input: &MlOperandHandle,
        opts: Resample2dOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().resample2d.clone();
        self.check_limits(&l.input, &input.descriptor, "resample2d", "input", label)?;
        let out_shape = infer_resample2d(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "resample2d", "output", label)?;
        Ok(self
            .push_node(MlOp::Resample2d(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn reshape(
        &mut self,
        input: &MlOperandHandle,
        new_shape: &[u32],
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().reshape.clone();
        self.check_limits(&l.input, &input.descriptor, "reshape", "input", label)?;
        let out_shape = infer_reshape(input.shape(), new_shape)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "reshape", "output", label)?;
        Ok(self
            .push_node(MlOp::Reshape, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn reverse(
        &mut self,
        input: &MlOperandHandle,
        opts: ReverseOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().reverse.clone();
        self.check_limits(&l.input, &input.descriptor, "reverse", "input", label)?;
        let out_shape = infer_reverse(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "reverse", "output", label)?;
        Ok(self
            .push_node(MlOp::Reverse(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn scatter_elements(
        &mut self,
        input: &MlOperandHandle,
        indices: &MlOperandHandle,
        updates: &MlOperandHandle,
        opts: ScatterOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let idx_id = self.check_operand(indices, label)?;
        let uid = self.check_operand(updates, label)?;
        if input.data_type() != updates.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] scatterElements input and updates dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().scatter_elements.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "scatterElements",
            "input",
            label,
        )?;
        self.check_limits(
            &l.indices,
            &indices.descriptor,
            "scatterElements",
            "indices",
            label,
        )?;
        self.check_limits(
            &l.updates,
            &updates.descriptor,
            "scatterElements",
            "updates",
            label,
        )?;
        let out_shape =
            infer_scatter_elements(input.shape(), indices.shape(), updates.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "scatterElements", "output", label)?;
        Ok(self
            .push_node(
                MlOp::ScatterElements(opts),
                vec![iid, idx_id, uid],
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn scatter_nd(
        &mut self,
        input: &MlOperandHandle,
        indices: &MlOperandHandle,
        updates: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let idx_id = self.check_operand(indices, label)?;
        let uid = self.check_operand(updates, label)?;
        if input.data_type() != updates.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] scatterND input and updates dataType mismatch"
            )));
        }
        let l = self.context.op_support_limits().scatter_nd.clone();
        self.check_limits(&l.input, &input.descriptor, "scatterND", "input", label)?;
        self.check_limits(
            &l.indices,
            &indices.descriptor,
            "scatterND",
            "indices",
            label,
        )?;
        self.check_limits(
            &l.updates,
            &updates.descriptor,
            "scatterND",
            "updates",
            label,
        )?;
        let out_shape = infer_scatter_nd(input.shape(), indices.shape(), updates.shape())?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "scatterND", "output", label)?;
        Ok(self
            .push_node(
                MlOp::ScatterND,
                vec![iid, idx_id, uid],
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn slice(
        &mut self,
        input: &MlOperandHandle,
        opts: SliceOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().slice.clone();
        self.check_limits(&l.input, &input.descriptor, "slice", "input", label)?;
        let out_shape = infer_slice(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "slice", "output", label)?;
        Ok(self
            .push_node(MlOp::Slice(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn split(
        &mut self,
        input: &MlOperandHandle,
        opts: SplitOptions,
        label: &str,
    ) -> Result<Vec<MlOperandHandle>, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().split.clone();
        self.check_limits(&l.input, &input.descriptor, "split", "input", label)?;
        let shapes = infer_split(input.shape(), &opts)?;
        let mut out_descs = Vec::with_capacity(shapes.len());
        for s in shapes {
            let desc = MlOperandDescriptor::new(input.data_type(), s);
            self.check_limits(&l.outputs, &desc, "split", "outputs", label)?;
            out_descs.push(desc);
        }
        Ok(self.push_node(MlOp::Split(opts), vec![iid], out_descs, label))
    }

    pub fn tile(
        &mut self,
        input: &MlOperandHandle,
        repetitions: Vec<u32>,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().tile.clone();
        self.check_limits(&l.input, &input.descriptor, "tile", "input", label)?;
        let out_shape = infer_tile(input.shape(), &repetitions)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "tile", "output", label)?;
        Ok(self
            .push_node(MlOp::Tile { repetitions }, vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn transpose(
        &mut self,
        input: &MlOperandHandle,
        opts: Option<TransposeOptions>,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().transpose.clone();
        self.check_limits(&l.input, &input.descriptor, "transpose", "input", label)?;
        let opts = opts.unwrap_or_else(|| TransposeOptions {
            permutation: (0..input.rank() as u32).rev().collect(),
        });
        let out_shape = infer_transpose(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "transpose", "output", label)?;
        Ok(self
            .push_node(MlOp::Transpose(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn triangular(
        &mut self,
        input: &MlOperandHandle,
        opts: TriangularOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let l = self.context.op_support_limits().triangular.clone();
        self.check_limits(&l.input, &input.descriptor, "triangular", "input", label)?;
        let out_shape = infer_triangular(input.shape(), &opts)?;
        let out_desc = MlOperandDescriptor::new(input.data_type(), out_shape);
        self.check_limits(&l.output, &out_desc, "triangular", "output", label)?;
        Ok(self
            .push_node(MlOp::Triangular(opts), vec![iid], vec![out_desc], label)
            .remove(0))
    }

    pub fn quantize_linear(
        &mut self,
        input: &MlOperandHandle,
        scale: &MlOperandHandle,
        zero_point: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let sid = self.check_operand(scale, label)?;
        let zid = self.check_operand(zero_point, label)?;
        let l = self.context.op_support_limits().quantize_linear.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "quantizeLinear",
            "input",
            label,
        )?;
        self.check_limits(
            &l.scale,
            &scale.descriptor,
            "quantizeLinear",
            "scale",
            label,
        )?;
        self.check_limits(
            &l.zero_point,
            &zero_point.descriptor,
            "quantizeLinear",
            "zeroPoint",
            label,
        )?;
        if !is_quant_scale_compatible(scale.shape(), input.shape())
            || scale.shape() != zero_point.shape()
        {
            return Err(ValidationError::TypeError(format!(
                "[{label}] quantizeLinear scale/zeroPoint shape incompatible with input"
            )));
        }
        let out_desc = MlOperandDescriptor::new(zero_point.data_type(), input.shape().to_vec());
        self.check_limits(&l.output, &out_desc, "quantizeLinear", "output", label)?;
        Ok(self
            .push_node(
                MlOp::QuantizeLinear,
                vec![iid, sid, zid],
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    pub fn dequantize_linear(
        &mut self,
        input: &MlOperandHandle,
        scale: &MlOperandHandle,
        zero_point: &MlOperandHandle,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let sid = self.check_operand(scale, label)?;
        let zid = self.check_operand(zero_point, label)?;
        let l = self.context.op_support_limits().dequantize_linear.clone();
        self.check_limits(
            &l.input,
            &input.descriptor,
            "dequantizeLinear",
            "input",
            label,
        )?;
        self.check_limits(
            &l.scale,
            &scale.descriptor,
            "dequantizeLinear",
            "scale",
            label,
        )?;
        self.check_limits(
            &l.zero_point,
            &zero_point.descriptor,
            "dequantizeLinear",
            "zeroPoint",
            label,
        )?;
        if input.data_type() != zero_point.data_type() {
            return Err(ValidationError::TypeError(format!(
                "[{label}] dequantizeLinear input and zeroPoint dataType must match"
            )));
        }
        if !is_quant_scale_compatible(scale.shape(), input.shape())
            || scale.shape() != zero_point.shape()
        {
            return Err(ValidationError::TypeError(format!(
                "[{label}] dequantizeLinear scale/zeroPoint shape incompatible with input"
            )));
        }
        let out_desc = MlOperandDescriptor::new(scale.data_type(), input.shape().to_vec());
        self.check_limits(&l.output, &out_desc, "dequantizeLinear", "output", label)?;
        Ok(self
            .push_node(
                MlOp::DequantizeLinear,
                vec![iid, sid, zid],
                vec![out_desc],
                label,
            )
            .remove(0))
    }

    // -------------------------------------------------------------------------
    // Recurrent: gru, gruCell, lstm, lstmCell
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn gru(
        &mut self,
        input: &MlOperandHandle,
        weight: &MlOperandHandle,
        recurrent_weight: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        recurrent_bias: Option<&MlOperandHandle>,
        initial_hidden_state: Option<&MlOperandHandle>,
        mut opts: GruOptions,
        label: &str,
    ) -> Result<Vec<MlOperandHandle>, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let wid = self.check_operand(weight, label)?;
        let rwid = self.check_operand(recurrent_weight, label)?;
        let dt = input.data_type();
        if weight.data_type() != dt || recurrent_weight.data_type() != dt {
            return Err(ValidationError::TypeError(format!(
                "[{label}] gru operand dataTypes must match"
            )));
        }
        let l = self.context.op_support_limits().gru.clone();
        self.check_limits(&l.input, &input.descriptor, "gru", "input", label)?;
        self.check_limits(&l.weight, &weight.descriptor, "gru", "weight", label)?;
        self.check_limits(
            &l.recurrent_weight,
            &recurrent_weight.descriptor,
            "gru",
            "recurrentWeight",
            label,
        )?;
        let mut inputs = vec![iid, wid, rwid];
        let b_shape = if let Some(b) = bias {
            let id = self.check_operand(b, label)?;
            if b.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gru bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "gru", "bias", label)?;
            opts.has_bias = true;
            inputs.push(id);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let rb_shape = if let Some(rb) = recurrent_bias {
            let id = self.check_operand(rb, label)?;
            if rb.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gru recurrentBias dataType mismatch"
                )));
            }
            self.check_limits(
                &l.recurrent_bias,
                &rb.descriptor,
                "gru",
                "recurrentBias",
                label,
            )?;
            opts.has_recurrent_bias = true;
            inputs.push(id);
            Some(rb.shape())
        } else {
            opts.has_recurrent_bias = false;
            None
        };
        let h0_shape = if let Some(h0) = initial_hidden_state {
            let id = self.check_operand(h0, label)?;
            if h0.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gru initialHiddenState dataType mismatch"
                )));
            }
            self.check_limits(
                &l.initial_hidden_state,
                &h0.descriptor,
                "gru",
                "initialHiddenState",
                label,
            )?;
            opts.has_initial_hidden_state = true;
            inputs.push(id);
            Some(h0.shape())
        } else {
            opts.has_initial_hidden_state = false;
            None
        };
        let out_shapes = infer_gru(
            input.shape(),
            weight.shape(),
            recurrent_weight.shape(),
            b_shape,
            rb_shape,
            h0_shape,
            &opts,
        )?;
        let mut out_descs = Vec::with_capacity(out_shapes.len());
        for s in out_shapes {
            let desc = MlOperandDescriptor::new(dt, s);
            self.check_limits(&l.outputs, &desc, "gru", "outputs", label)?;
            out_descs.push(desc);
        }
        Ok(self.push_node(MlOp::Gru(opts), inputs, out_descs, label))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gru_cell(
        &mut self,
        input: &MlOperandHandle,
        weight: &MlOperandHandle,
        recurrent_weight: &MlOperandHandle,
        hidden_state: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        recurrent_bias: Option<&MlOperandHandle>,
        mut opts: GruCellOptions,
        label: &str,
    ) -> Result<MlOperandHandle, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let wid = self.check_operand(weight, label)?;
        let rwid = self.check_operand(recurrent_weight, label)?;
        let hid = self.check_operand(hidden_state, label)?;
        let dt = input.data_type();
        if weight.data_type() != dt
            || recurrent_weight.data_type() != dt
            || hidden_state.data_type() != dt
        {
            return Err(ValidationError::TypeError(format!(
                "[{label}] gruCell operand dataTypes must match"
            )));
        }
        let l = self.context.op_support_limits().gru_cell.clone();
        self.check_limits(&l.input, &input.descriptor, "gruCell", "input", label)?;
        self.check_limits(&l.weight, &weight.descriptor, "gruCell", "weight", label)?;
        self.check_limits(
            &l.recurrent_weight,
            &recurrent_weight.descriptor,
            "gruCell",
            "recurrentWeight",
            label,
        )?;
        self.check_limits(
            &l.hidden_state,
            &hidden_state.descriptor,
            "gruCell",
            "hiddenState",
            label,
        )?;
        let mut inputs = vec![iid, wid, rwid, hid];
        let b_shape = if let Some(b) = bias {
            let id = self.check_operand(b, label)?;
            if b.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gruCell bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "gruCell", "bias", label)?;
            opts.has_bias = true;
            inputs.push(id);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let rb_shape = if let Some(rb) = recurrent_bias {
            let id = self.check_operand(rb, label)?;
            if rb.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] gruCell recurrentBias dataType mismatch"
                )));
            }
            self.check_limits(
                &l.recurrent_bias,
                &rb.descriptor,
                "gruCell",
                "recurrentBias",
                label,
            )?;
            opts.has_recurrent_bias = true;
            inputs.push(id);
            Some(rb.shape())
        } else {
            opts.has_recurrent_bias = false;
            None
        };
        let out_shape = infer_gru_cell(
            input.shape(),
            weight.shape(),
            recurrent_weight.shape(),
            hidden_state.shape(),
            b_shape,
            rb_shape,
            &opts,
        )?;
        let out_desc = MlOperandDescriptor::new(dt, out_shape);
        self.check_limits(&l.output, &out_desc, "gruCell", "output", label)?;
        Ok(self
            .push_node(MlOp::GruCell(opts), inputs, vec![out_desc], label)
            .remove(0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lstm(
        &mut self,
        input: &MlOperandHandle,
        weight: &MlOperandHandle,
        recurrent_weight: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        recurrent_bias: Option<&MlOperandHandle>,
        peephole_weight: Option<&MlOperandHandle>,
        initial_hidden_state: Option<&MlOperandHandle>,
        initial_cell_state: Option<&MlOperandHandle>,
        mut opts: LstmOptions,
        label: &str,
    ) -> Result<Vec<MlOperandHandle>, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let wid = self.check_operand(weight, label)?;
        let rwid = self.check_operand(recurrent_weight, label)?;
        let dt = input.data_type();
        if weight.data_type() != dt || recurrent_weight.data_type() != dt {
            return Err(ValidationError::TypeError(format!(
                "[{label}] lstm operand dataTypes must match"
            )));
        }
        let l = self.context.op_support_limits().lstm.clone();
        self.check_limits(&l.input, &input.descriptor, "lstm", "input", label)?;
        self.check_limits(&l.weight, &weight.descriptor, "lstm", "weight", label)?;
        self.check_limits(
            &l.recurrent_weight,
            &recurrent_weight.descriptor,
            "lstm",
            "recurrentWeight",
            label,
        )?;
        let mut inputs = vec![iid, wid, rwid];
        let b_shape = if let Some(b) = bias {
            let id = self.check_operand(b, label)?;
            if b.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstm bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "lstm", "bias", label)?;
            opts.has_bias = true;
            inputs.push(id);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let rb_shape = if let Some(rb) = recurrent_bias {
            let id = self.check_operand(rb, label)?;
            if rb.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstm recurrentBias dataType mismatch"
                )));
            }
            self.check_limits(
                &l.recurrent_bias,
                &rb.descriptor,
                "lstm",
                "recurrentBias",
                label,
            )?;
            opts.has_recurrent_bias = true;
            inputs.push(id);
            Some(rb.shape())
        } else {
            opts.has_recurrent_bias = false;
            None
        };
        let pw_shape = if let Some(pw) = peephole_weight {
            let id = self.check_operand(pw, label)?;
            if pw.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstm peepholeWeight dataType mismatch"
                )));
            }
            self.check_limits(
                &l.peephole_weight,
                &pw.descriptor,
                "lstm",
                "peepholeWeight",
                label,
            )?;
            opts.has_peephole_weight = true;
            inputs.push(id);
            Some(pw.shape())
        } else {
            opts.has_peephole_weight = false;
            None
        };
        let h0_shape = if let Some(h0) = initial_hidden_state {
            let id = self.check_operand(h0, label)?;
            if h0.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstm initialHiddenState dataType mismatch"
                )));
            }
            self.check_limits(
                &l.initial_hidden_state,
                &h0.descriptor,
                "lstm",
                "initialHiddenState",
                label,
            )?;
            opts.has_initial_hidden_state = true;
            inputs.push(id);
            Some(h0.shape())
        } else {
            opts.has_initial_hidden_state = false;
            None
        };
        let c0_shape = if let Some(c0) = initial_cell_state {
            let id = self.check_operand(c0, label)?;
            if c0.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstm initialCellState dataType mismatch"
                )));
            }
            self.check_limits(
                &l.initial_cell_state,
                &c0.descriptor,
                "lstm",
                "initialCellState",
                label,
            )?;
            opts.has_initial_cell_state = true;
            inputs.push(id);
            Some(c0.shape())
        } else {
            opts.has_initial_cell_state = false;
            None
        };
        let out_shapes = infer_lstm(
            input.shape(),
            weight.shape(),
            recurrent_weight.shape(),
            b_shape,
            rb_shape,
            pw_shape,
            h0_shape,
            c0_shape,
            &opts,
        )?;
        let mut out_descs = Vec::with_capacity(out_shapes.len());
        for s in out_shapes {
            let desc = MlOperandDescriptor::new(dt, s);
            self.check_limits(&l.outputs, &desc, "lstm", "outputs", label)?;
            out_descs.push(desc);
        }
        Ok(self.push_node(MlOp::Lstm(opts), inputs, out_descs, label))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lstm_cell(
        &mut self,
        input: &MlOperandHandle,
        weight: &MlOperandHandle,
        recurrent_weight: &MlOperandHandle,
        hidden_state: &MlOperandHandle,
        cell_state: &MlOperandHandle,
        bias: Option<&MlOperandHandle>,
        recurrent_bias: Option<&MlOperandHandle>,
        peephole_weight: Option<&MlOperandHandle>,
        mut opts: LstmCellOptions,
        label: &str,
    ) -> Result<Vec<MlOperandHandle>, ValidationError> {
        self.check_ready()?;
        let iid = self.check_operand(input, label)?;
        let wid = self.check_operand(weight, label)?;
        let rwid = self.check_operand(recurrent_weight, label)?;
        let hid = self.check_operand(hidden_state, label)?;
        let cid = self.check_operand(cell_state, label)?;
        let dt = input.data_type();
        if weight.data_type() != dt
            || recurrent_weight.data_type() != dt
            || hidden_state.data_type() != dt
            || cell_state.data_type() != dt
        {
            return Err(ValidationError::TypeError(format!(
                "[{label}] lstmCell operand dataTypes must match"
            )));
        }
        let l = self.context.op_support_limits().lstm_cell.clone();
        self.check_limits(&l.input, &input.descriptor, "lstmCell", "input", label)?;
        self.check_limits(&l.weight, &weight.descriptor, "lstmCell", "weight", label)?;
        self.check_limits(
            &l.recurrent_weight,
            &recurrent_weight.descriptor,
            "lstmCell",
            "recurrentWeight",
            label,
        )?;
        self.check_limits(
            &l.hidden_state,
            &hidden_state.descriptor,
            "lstmCell",
            "hiddenState",
            label,
        )?;
        self.check_limits(
            &l.cell_state,
            &cell_state.descriptor,
            "lstmCell",
            "cellState",
            label,
        )?;
        let mut inputs = vec![iid, wid, rwid, hid, cid];
        let b_shape = if let Some(b) = bias {
            let id = self.check_operand(b, label)?;
            if b.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstmCell bias dataType mismatch"
                )));
            }
            self.check_limits(&l.bias, &b.descriptor, "lstmCell", "bias", label)?;
            opts.has_bias = true;
            inputs.push(id);
            Some(b.shape())
        } else {
            opts.has_bias = false;
            None
        };
        let rb_shape = if let Some(rb) = recurrent_bias {
            let id = self.check_operand(rb, label)?;
            if rb.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstmCell recurrentBias dataType mismatch"
                )));
            }
            self.check_limits(
                &l.recurrent_bias,
                &rb.descriptor,
                "lstmCell",
                "recurrentBias",
                label,
            )?;
            opts.has_recurrent_bias = true;
            inputs.push(id);
            Some(rb.shape())
        } else {
            opts.has_recurrent_bias = false;
            None
        };
        let pw_shape = if let Some(pw) = peephole_weight {
            let id = self.check_operand(pw, label)?;
            if pw.data_type() != dt {
                return Err(ValidationError::TypeError(format!(
                    "[{label}] lstmCell peepholeWeight dataType mismatch"
                )));
            }
            self.check_limits(
                &l.peephole_weight,
                &pw.descriptor,
                "lstmCell",
                "peepholeWeight",
                label,
            )?;
            opts.has_peephole_weight = true;
            inputs.push(id);
            Some(pw.shape())
        } else {
            opts.has_peephole_weight = false;
            None
        };
        let out_shapes = infer_lstm_cell(
            input.shape(),
            weight.shape(),
            recurrent_weight.shape(),
            hidden_state.shape(),
            cell_state.shape(),
            b_shape,
            rb_shape,
            pw_shape,
            &opts,
        )?;
        let mut out_descs = Vec::with_capacity(out_shapes.len());
        for s in out_shapes {
            let desc = MlOperandDescriptor::new(dt, s);
            self.check_limits(&l.outputs, &desc, "lstmCell", "outputs", label)?;
            out_descs.push(desc);
        }
        Ok(self.push_node(MlOp::LstmCell(opts), inputs, out_descs, label))
    }

    // -------------------------------------------------------------------------
    // Graph build
    // -------------------------------------------------------------------------

    /// Validate outputs, optimize/fuse IR, and compile on the owning context backend.
    ///
    /// On `TypeError` / `DataError`, the builder remains unbuilt per WPT `build-more-than-once`.
    pub fn build(
        &mut self,
        outputs: &[(&str, &MlOperandHandle)],
    ) -> Result<MlGraph, ValidationError> {
        self.check_ready()?;
        if outputs.is_empty() {
            return Err(ValidationError::TypeError(
                "build() requires at least one named output".to_string(),
            ));
        }
        let mut seen_names = HashSet::new();
        let mut out_pairs = Vec::with_capacity(outputs.len());
        let output_limits = self.context.op_support_limits().output.clone();

        for &(name, op_handle) in outputs {
            if name.is_empty() {
                return Err(ValidationError::TypeError(
                    "output name must not be empty".to_string(),
                ));
            }
            if !seen_names.insert(name.to_string()) {
                return Err(ValidationError::TypeError(format!(
                    "duplicate output name '{name}'"
                )));
            }
            let id = self.check_operand(op_handle, name)?;
            let op_entry = &self.operands[id as usize];
            if !matches!(op_entry.kind, MlOperandKind::Intermediate) {
                return Err(ValidationError::TypeError(format!(
                    "output '{name}' cannot be an input or constant operand directly"
                )));
            }
            self.check_limits(
                &output_limits,
                &op_entry.descriptor,
                "build",
                "output",
                name,
            )?;
            out_pairs.push((name.to_string(), id));
        }

        let mut constants = self.constants.clone();
        constants.sort_by_key(|(id, _)| *id);

        let raw_ir = MlGraphIr {
            operands: self.operands.clone(),
            nodes: self.nodes.clone(),
            inputs: self.inputs.clone(),
            outputs: out_pairs,
            constants,
            fused: false,
        };
        verify_acyclic_topological_order(&raw_ir)?;

        let final_ir = optimize_graph(raw_ir, self.context.fusion_enabled());
        verify_acyclic_topological_order(&final_ir)?;

        let compiled = self
            .context
            .backend()
            .compile(&final_ir)
            .map_err(|e: BackendError| ValidationError::DataError(e.to_string()))?;

        self.built = true;
        Ok(MlGraph {
            ir: Arc::new(final_ir),
            compiled,
            destroyed: AtomicBool::new(false),
        })
    }
}

fn is_quant_scale_compatible(scale_shape: &[u32], input_shape: &[u32]) -> bool {
    if scale_shape.len() != input_shape.len() {
        return false;
    }
    scale_shape
        .iter()
        .zip(input_shape.iter())
        .all(|(&s, &i)| s > 0 && i % s == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::WebNnBackend;
    use crate::types::{GpuExportedTensorHandle, MlOpSupportLimits, MlTensorDescriptor};
    use host_capabilities::net_storage::{MlDeviceType, MlPowerPreference};

    struct DummyBackend {
        limits: MlOpSupportLimits,
    }
    struct DummyGraph {
        inputs: Vec<String>,
        outputs: Vec<String>,
    }
    impl CompiledGraph for DummyGraph {
        fn input_names(&self) -> &[String] {
            &self.inputs
        }
        fn output_names(&self) -> &[String] {
            &self.outputs
        }
        fn dispatch(
            &self,
            _: &[(&str, TensorBacking<'_>)],
            _: &mut [(&str, TensorBackingMut<'_>)],
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn compute(
            &self,
            _: &[(&str, TensorBacking<'_>)],
        ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
            Ok(vec![])
        }
    }
    impl WebNnBackend for DummyBackend {
        fn device_type(&self) -> MlDeviceType {
            MlDeviceType::Cpu
        }
        fn supports_device(&self, d: MlDeviceType) -> bool {
            d == MlDeviceType::Cpu
        }
        fn op_support_limits(&self) -> &MlOpSupportLimits {
            &self.limits
        }
        fn compile(&self, graph: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError> {
            Ok(Box::new(DummyGraph {
                inputs: graph.inputs.iter().map(|(n, _)| n.clone()).collect(),
                outputs: graph.outputs.iter().map(|(n, _)| n.clone()).collect(),
            }))
        }
        fn create_tensor(&self, _: &MlTensorDescriptor) -> Result<u64, BackendError> {
            Ok(1)
        }
        fn create_constant_tensor(
            &self,
            _: &MlTensorDescriptor,
            _: TensorBacking<'_>,
        ) -> Result<u64, BackendError> {
            Ok(2)
        }
        fn write_tensor(&self, _: u64, _: &[u8]) -> Result<(), BackendError> {
            Ok(())
        }
        fn read_tensor(&self, _: u64) -> Result<Vec<u8>, BackendError> {
            Ok(vec![])
        }
        fn read_tensor_into(&self, _: u64, _: &mut [u8]) -> Result<(), BackendError> {
            Ok(())
        }
        fn export_to_gpu(&self, _: u64) -> Result<GpuExportedTensorHandle, BackendError> {
            unreachable!()
        }
        fn destroy_tensor(&self, _: u64) -> Result<(), BackendError> {
            Ok(())
        }
    }

    fn make_ctx() -> Arc<MlContext> {
        Arc::new(MlContext::from_backend(
            Arc::new(DummyBackend {
                limits: MlOpSupportLimits::standard_all(),
            }),
            MlPowerPreference::Default,
            "https://example.org",
        ))
    }

    #[test]
    fn rejects_cross_builder_and_invalid_shapes_and_double_build() {
        let ctx = make_ctx();
        let mut b1 = MlGraphBuilder::new(Arc::clone(&ctx));
        let mut b2 = MlGraphBuilder::new(Arc::clone(&ctx));

        let a = b1
            .input(
                "a",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
            )
            .unwrap();
        let b = b2
            .input(
                "b",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
            )
            .unwrap();
        assert!(matches!(
            b1.add(&a, &b, "add_cross"),
            Err(ValidationError::TypeError(_))
        ));

        // Unprintable null-byte names are explicitly allowed by WPT unprintableNames
        let x = b1
            .input(
                "in\0x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
            )
            .unwrap();
        let c = b1
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
                &[0u8; 24],
            )
            .unwrap();
        let sum = b1.add(&x, &c, "ok").unwrap();

        // Invalid build with input operand directly fails with TypeError & keeps builder unbuilt
        assert!(matches!(
            b1.build(&[("out", &x)]),
            Err(ValidationError::TypeError(_))
        ));

        // Valid build succeeds once, then subsequent calls fail with InvalidStateError
        let g = b1.build(&[("out\0y", &sum)]).unwrap();
        assert!(matches!(
            b1.build(&[("out\0y", &sum)]),
            Err(ValidationError::InvalidStateError(_))
        ));
        assert!(matches!(
            b1.relu(&sum, "after_build"),
            Err(ValidationError::InvalidStateError(_))
        ));
        g.destroy();
        assert!(matches!(
            g.compute(&[]),
            Err(ValidationError::InvalidStateError(_))
        ));
    }

    #[test]
    fn validates_conv2d_matmul_reshape_and_rank_limits() {
        let ctx = make_ctx();
        let mut b = MlGraphBuilder::new(ctx);

        // Rank > 8 rejected
        assert!(matches!(
            b.input(
                "too_deep",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1; 9]),
            ),
            Err(ValidationError::TypeError(_))
        ));

        // Zero dim rejected
        assert!(matches!(
            b.input(
                "zero",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 0]),
            ),
            Err(ValidationError::TypeError(_))
        ));

        // Matmul inner mismatch rejected
        let ma = b
            .input(
                "ma",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
            )
            .unwrap();
        let mb = b
            .input(
                "mb",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![4, 5]),
            )
            .unwrap();
        assert!(matches!(
            b.matmul(&ma, &mb, "mm"),
            Err(ValidationError::TypeError(_))
        ));

        // Reshape element count mismatch rejected
        assert!(matches!(
            b.reshape(&ma, &[2, 2], "rs"),
            Err(ValidationError::TypeError(_))
        ));
    }
}
