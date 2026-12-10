//! Pure-Rust deterministic SIMD WebNN CPU backend (`CpuWebNnBackend` + `CpuCompiledGraph`).

use crate::kernels::{elementwise, linalg_conv, norm_reduce_rnn, shape_ops};
use crate::p64_mmap::decode_p64_slice_to_f32;
use crate::tensor_data::{CpuNumeric, decode_bytes, encode_bytes, shape_elems};
use host_capabilities::net_storage::MlDeviceType;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use webnn_core::backend::{
    BackendError, CompiledGraph, TensorBacking, TensorBackingMut, WebNnBackend,
};
use webnn_core::fusion::verify_acyclic_topological_order;
use webnn_core::types::{
    GpuExportedTensorHandle, MlConstantPayload, MlGraphIr, MlOp, MlOpSupportLimits,
    MlOperandDataType, MlTensorDescriptor, OperandId,
};

#[derive(Clone, Debug)]
struct CpuTensorEntry {
    desc: MlTensorDescriptor,
    bytes: Vec<u8>,
}

/// Pure-Rust deterministic SIMD WebNN CPU execution backend.
pub struct CpuWebNnBackend {
    limits: MlOpSupportLimits,
    next_tensor_id: AtomicU64,
    tensors: Arc<RwLock<HashMap<u64, CpuTensorEntry>>>,
}

impl Default for CpuWebNnBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuWebNnBackend {
    pub fn new() -> Self {
        Self {
            limits: MlOpSupportLimits::standard_all(),
            next_tensor_id: AtomicU64::new(1),
            tensors: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    fn alloc_id(&self) -> u64 {
        self.next_tensor_id.fetch_add(1, Ordering::Relaxed)
    }
}

impl WebNnBackend for CpuWebNnBackend {
    fn device_type(&self) -> MlDeviceType {
        MlDeviceType::Cpu
    }

    fn supports_device(&self, device: MlDeviceType) -> bool {
        device == MlDeviceType::Cpu
    }

    fn op_support_limits(&self) -> &MlOpSupportLimits {
        &self.limits
    }

    fn compile(&self, graph: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError> {
        verify_acyclic_topological_order(graph)
            .map_err(|e| BackendError::Compile(e.to_string()))?;

        // Pre-decode graph constants (including zero-copy `.p64` slices via `ggml::dequantize_row_into`)
        let mut decoded_constants = HashMap::with_capacity(graph.constants.len());
        for (op_id, payload) in &graph.constants {
            let operand = graph.operand(*op_id).ok_or_else(|| {
                BackendError::Compile(format!("missing operand {op_id} for constant"))
            })?;
            let dt = operand.descriptor.data_type;
            let count = shape_elems(&operand.descriptor.shape);
            let num = match payload {
                MlConstantPayload::Bytes(b) => {
                    let expected_bytes = dt.byte_len_for_elements(count).unwrap_or(0);
                    if b.len() < expected_bytes {
                        return Err(BackendError::Compile(format!(
                            "constant operand {op_id} truncated: {} < {expected_bytes}",
                            b.len()
                        )));
                    }
                    decode_bytes(b, dt, count)
                }
                MlConstantPayload::P64(src) => {
                    let slice_ref = src.slice_ref();
                    if let Some(raw_dt) = slice_ref.ggml_dtype.to_operand_data_type() {
                        if raw_dt == dt {
                            decode_bytes(src.as_bytes(), dt, count)
                        } else {
                            let mut f32_buf = vec![0.0f32; count];
                            decode_p64_slice_to_f32(src.as_bytes(), slice_ref, &mut f32_buf)
                                .map_err(|e| BackendError::Compile(e.to_string()))?;
                            CpuNumeric::F32(f32_buf)
                        }
                    } else {
                        let mut f32_buf = vec![0.0f32; count];
                        decode_p64_slice_to_f32(src.as_bytes(), slice_ref, &mut f32_buf)
                            .map_err(|e| BackendError::Compile(e.to_string()))?;
                        CpuNumeric::F32(f32_buf)
                    }
                }
            };
            decoded_constants.insert(*op_id, num);
        }

        let input_names = graph.inputs.iter().map(|(n, _)| n.clone()).collect();
        let output_names = graph.outputs.iter().map(|(n, _)| n.clone()).collect();

        Ok(Box::new(CpuCompiledGraph {
            graph: graph.clone(),
            decoded_constants,
            input_names,
            output_names,
            tensors: Arc::clone(&self.tensors),
        }))
    }

    fn create_tensor(&self, desc: &MlTensorDescriptor) -> Result<u64, BackendError> {
        let byte_len = desc
            .byte_len()
            .ok_or_else(|| BackendError::Tensor("tensor byte length overflow".into()))?;
        let id = self.alloc_id();
        let mut guard = self
            .tensors
            .write()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        guard.insert(
            id,
            CpuTensorEntry {
                desc: desc.clone(),
                bytes: vec![0u8; byte_len],
            },
        );
        Ok(id)
    }

    fn create_constant_tensor(
        &self,
        desc: &MlTensorDescriptor,
        backing: TensorBacking<'_>,
    ) -> Result<u64, BackendError> {
        let byte_len = desc
            .byte_len()
            .ok_or_else(|| BackendError::Tensor("tensor byte length overflow".into()))?;
        let bytes = match backing {
            TensorBacking::HostBytes(b) | TensorBacking::P64Slice { bytes: b, .. } => {
                if b.len() != byte_len {
                    return Err(BackendError::Tensor(format!(
                        "constant byte length mismatch: expected {byte_len}, got {}",
                        b.len()
                    )));
                }
                b.to_vec()
            }
            TensorBacking::Resident(src_id) => {
                let guard = self
                    .tensors
                    .read()
                    .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
                let src = guard
                    .get(&src_id)
                    .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {src_id}")))?;
                if src.bytes.len() != byte_len {
                    return Err(BackendError::Tensor(
                        "resident source byte length mismatch".into(),
                    ));
                }
                src.bytes.clone()
            }
        };
        let id = self.alloc_id();
        let mut guard = self
            .tensors
            .write()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        guard.insert(
            id,
            CpuTensorEntry {
                desc: desc.clone(),
                bytes,
            },
        );
        Ok(id)
    }

    fn write_tensor(&self, tensor_id: u64, bytes: &[u8]) -> Result<(), BackendError> {
        let mut guard = self
            .tensors
            .write()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        let entry = guard
            .get_mut(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        if !entry.desc.writable {
            return Err(BackendError::Tensor("tensor is not writable".into()));
        }
        if bytes.len() != entry.bytes.len() {
            return Err(BackendError::Tensor(format!(
                "write_tensor length mismatch: expected {}, got {}",
                entry.bytes.len(),
                bytes.len()
            )));
        }
        entry.bytes.copy_from_slice(bytes);
        Ok(())
    }

    fn read_tensor(&self, tensor_id: u64) -> Result<Vec<u8>, BackendError> {
        let guard = self
            .tensors
            .read()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        let entry = guard
            .get(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        if !entry.desc.readable {
            return Err(BackendError::Tensor("tensor is not readable".into()));
        }
        Ok(entry.bytes.clone())
    }

    fn read_tensor_into(&self, tensor_id: u64, dst: &mut [u8]) -> Result<(), BackendError> {
        let guard = self
            .tensors
            .read()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        let entry = guard
            .get(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        if !entry.desc.readable {
            return Err(BackendError::Tensor("tensor is not readable".into()));
        }
        if dst.len() != entry.bytes.len() {
            return Err(BackendError::Tensor(format!(
                "read_tensor_into length mismatch: expected {}, got {}",
                entry.bytes.len(),
                dst.len()
            )));
        }
        dst.copy_from_slice(&entry.bytes);
        Ok(())
    }

    fn export_to_gpu(&self, tensor_id: u64) -> Result<GpuExportedTensorHandle, BackendError> {
        let guard = self
            .tensors
            .read()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        let entry = guard
            .get(&tensor_id)
            .ok_or_else(|| BackendError::Tensor(format!("unknown tensor id {tensor_id}")))?;
        // CPU backend cannot directly vend GPU buffers; returns descriptor handle with no GPU buffer.
        Ok(GpuExportedTensorHandle {
            tensor_id,
            descriptor: entry.desc.clone(),
            zero_copy_handle: None,
            gpu_buffer_id: None,
        })
    }

    fn destroy_tensor(&self, tensor_id: u64) -> Result<(), BackendError> {
        let mut guard = self
            .tensors
            .write()
            .map_err(|_| BackendError::Tensor("tensor store lock poisoned".into()))?;
        guard.remove(&tensor_id);
        Ok(())
    }
}

pub struct CpuCompiledGraph {
    graph: MlGraphIr,
    decoded_constants: HashMap<OperandId, CpuNumeric>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    tensors: Arc<RwLock<HashMap<u64, CpuTensorEntry>>>,
}

impl CpuCompiledGraph {
    fn execute_internal(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
    ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
        let mut values: HashMap<OperandId, CpuNumeric> =
            HashMap::with_capacity(self.graph.operands.len());
        for (id, c) in &self.decoded_constants {
            values.insert(*id, c.clone());
        }

        let input_map: HashMap<&str, &TensorBacking<'_>> =
            inputs.iter().map(|(name, b)| (*name, b)).collect();

        for (in_name, op_id) in &self.graph.inputs {
            let backing = input_map.get(in_name.as_str()).ok_or_else(|| {
                BackendError::Execution(format!("missing graph input '{in_name}'"))
            })?;
            let op = self
                .graph
                .operand(*op_id)
                .ok_or_else(|| BackendError::Execution(format!("missing input operand {op_id}")))?;
            let dt = op.descriptor.data_type;
            let count = shape_elems(&op.descriptor.shape);
            let need_bytes = dt.byte_len_for_elements(count).unwrap_or(0);

            let num = match backing {
                TensorBacking::HostBytes(b) | TensorBacking::P64Slice { bytes: b, .. } => {
                    if b.len() < need_bytes {
                        return Err(BackendError::Execution(format!(
                            "input '{in_name}' byte length {} < expected {need_bytes}",
                            b.len()
                        )));
                    }
                    decode_bytes(b, dt, count)
                }
                TensorBacking::Resident(tid) => {
                    let guard = self.tensors.read().map_err(|_| {
                        BackendError::Execution("tensor store lock poisoned".into())
                    })?;
                    let entry = guard.get(tid).ok_or_else(|| {
                        BackendError::Execution(format!("unknown input tensor id {tid}"))
                    })?;
                    if entry.bytes.len() < need_bytes {
                        return Err(BackendError::Execution(format!(
                            "resident input '{in_name}' byte length {} < expected {need_bytes}",
                            entry.bytes.len()
                        )));
                    }
                    decode_bytes(&entry.bytes, dt, count)
                }
            };
            values.insert(*op_id, num);
        }

        for node in &self.graph.nodes {
            self.eval_node(node, &node.op, &mut values)?;
        }

        let mut outputs = Vec::with_capacity(self.graph.outputs.len());
        for (out_name, op_id) in &self.graph.outputs {
            let op = self.graph.operand(*op_id).ok_or_else(|| {
                BackendError::Execution(format!("missing output operand {op_id}"))
            })?;
            let val = values.get(op_id).ok_or_else(|| {
                BackendError::Execution(format!("output '{out_name}' not produced"))
            })?;
            let bytes = encode_bytes(val, op.descriptor.data_type);
            outputs.push((out_name.clone(), bytes));
        }
        Ok(outputs)
    }

    fn get_op_shape(&self, id: OperandId) -> &[u32] {
        &self.graph.operands[id as usize].descriptor.shape
    }

    fn get_op_dt(&self, id: OperandId) -> MlOperandDataType {
        self.graph.operands[id as usize].descriptor.data_type
    }

    fn eval_node(
        &self,
        node: &webnn_core::types::MlNode,
        op: &MlOp,
        values: &mut HashMap<OperandId, CpuNumeric>,
    ) -> Result<(), BackendError> {
        let get = |idx: usize| -> Result<&CpuNumeric, BackendError> {
            let id = *node.inputs.get(idx).ok_or_else(|| {
                BackendError::Execution(format!("missing input[{idx}] on node {}", node.id))
            })?;
            values.get(&id).ok_or_else(|| {
                BackendError::Execution(format!(
                    "uncomputed input operand {id} on node {}",
                    node.id
                ))
            })
        };

        let out_id = node.outputs[0];
        let out_shape = self.get_op_shape(out_id);
        let out_dt = self.get_op_dt(out_id);

        match op {
            MlOp::FusedQdqPattern { inner_op } => {
                return self.eval_node(node, inner_op, values);
            }

            // Unary + activations
            MlOp::Abs
            | MlOp::Ceil
            | MlOp::Cos
            | MlOp::Erf
            | MlOp::Exp
            | MlOp::Floor
            | MlOp::Identity
            | MlOp::IsNaN
            | MlOp::IsInfinite
            | MlOp::Log
            | MlOp::LogicalNot
            | MlOp::Neg
            | MlOp::Reciprocal
            | MlOp::RoundEven
            | MlOp::Sign
            | MlOp::Sin
            | MlOp::Sqrt
            | MlOp::Tan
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
            | MlOp::Tanh => {
                let res = elementwise::eval_unary(op, get(0)?, out_dt)?;
                values.insert(out_id, res);
            }

            // Binary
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
            | MlOp::PRelu => {
                let a = get(0)?;
                let b = get(1)?;
                let res = elementwise::eval_binary(
                    op,
                    a,
                    self.get_op_shape(node.inputs[0]),
                    b,
                    self.get_op_shape(node.inputs[1]),
                    out_shape,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }

            MlOp::Where => {
                let res = elementwise::eval_where(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                    self.get_op_shape(node.inputs[2]),
                    out_shape,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::Cast { to } => {
                let res = elementwise::eval_cast(get(0)?, *to);
                values.insert(out_id, res);
            }

            MlOp::QuantizeLinear => {
                let res = elementwise::eval_quantize_linear(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                    self.get_op_shape(node.inputs[2]),
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::DequantizeLinear => {
                let res = elementwise::eval_dequantize_linear(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                    self.get_op_shape(node.inputs[2]),
                    out_dt,
                );
                values.insert(out_id, res);
            }

            // Matrix, Conv, Pool & fused patterns
            MlOp::Matmul => {
                let res = linalg_conv::eval_matmul(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    out_shape,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }

            MlOp::FusedMatmulAdd { activation } => {
                let res = linalg_conv::eval_fused_matmul_add(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                    self.get_op_shape(node.inputs[2]),
                    out_shape,
                    out_dt,
                    *activation,
                )?;
                values.insert(out_id, res);
            }

            MlOp::Gemm(opts) => {
                let c_opt = if opts.has_c {
                    Some((get(2)?, self.get_op_shape(node.inputs[2])))
                } else {
                    None
                };
                let res = linalg_conv::eval_gemm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    c_opt,
                    out_shape,
                    opts,
                    out_dt,
                    None,
                )?;
                values.insert(out_id, res);
            }

            MlOp::FusedGemm { gemm, activation } => {
                let c_opt = if gemm.has_c {
                    Some((get(2)?, self.get_op_shape(node.inputs[2])))
                } else {
                    None
                };
                let res = linalg_conv::eval_gemm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    c_opt,
                    out_shape,
                    gemm,
                    out_dt,
                    *activation,
                )?;
                values.insert(out_id, res);
            }

            MlOp::Conv2d(opts) => {
                let bias = if opts.has_bias { Some(get(2)?) } else { None };
                let res = linalg_conv::eval_conv2d(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    bias,
                    out_shape,
                    opts,
                    out_dt,
                    None,
                )?;
                values.insert(out_id, res);
            }

            MlOp::FusedConv2d { conv, activation } => {
                let bias = if conv.has_bias { Some(get(2)?) } else { None };
                let res = linalg_conv::eval_conv2d(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    bias,
                    out_shape,
                    conv,
                    out_dt,
                    *activation,
                )?;
                values.insert(out_id, res);
            }

            MlOp::ConvTranspose2d(opts) => {
                let bias = if opts.has_bias { Some(get(2)?) } else { None };
                let res = linalg_conv::eval_conv_transpose2d(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    bias,
                    out_shape,
                    opts,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }

            MlOp::AveragePool2d(opts) => {
                let res = linalg_conv::eval_pool2d(
                    linalg_conv::PoolKind::Average,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }
            MlOp::L2Pool2d(opts) => {
                let res = linalg_conv::eval_pool2d(
                    linalg_conv::PoolKind::L2,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }
            MlOp::MaxPool2d(opts) => {
                let res = linalg_conv::eval_pool2d(
                    linalg_conv::PoolKind::Max,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }

            // Normalization, Softmax, ArgMin/Max, CumSum, Reduce, Resample2d
            MlOp::BatchNormalization(opts) => {
                let mut idx = 3usize;
                let scale = if opts.has_scale {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let bias = if opts.has_bias { Some(get(idx)?) } else { None };
                let res = norm_reduce_rnn::eval_batch_norm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    get(2)?,
                    scale,
                    bias,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::InstanceNormalization(opts) => {
                let mut idx = 1usize;
                let scale = if opts.has_scale {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let bias = if opts.has_bias { Some(get(idx)?) } else { None };
                let res = norm_reduce_rnn::eval_instance_norm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    scale,
                    bias,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::LayerNormalization(opts) => {
                let mut idx = 1usize;
                let scale = if opts.has_scale {
                    let v = Some((get(idx)?, self.get_op_shape(node.inputs[idx])));
                    idx += 1;
                    v
                } else {
                    None
                };
                let bias = if opts.has_bias {
                    Some((get(idx)?, self.get_op_shape(node.inputs[idx])))
                } else {
                    None
                };
                let res = norm_reduce_rnn::eval_layer_norm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    scale,
                    bias,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::Softmax { axis } => {
                let res = norm_reduce_rnn::eval_softmax(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    *axis,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::ArgMin(opts) => {
                let res = norm_reduce_rnn::eval_arg_minmax(
                    false,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }
            MlOp::ArgMax(opts) => {
                let res = norm_reduce_rnn::eval_arg_minmax(
                    true,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::CumulativeSum(opts) => {
                let res = norm_reduce_rnn::eval_cumulative_sum(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::ReduceL1(opts)
            | MlOp::ReduceL2(opts)
            | MlOp::ReduceLogSum(opts)
            | MlOp::ReduceLogSumExp(opts)
            | MlOp::ReduceMax(opts)
            | MlOp::ReduceMean(opts)
            | MlOp::ReduceMin(opts)
            | MlOp::ReduceProduct(opts)
            | MlOp::ReduceSum(opts)
            | MlOp::ReduceSumSquare(opts) => {
                let res = norm_reduce_rnn::eval_reduce(
                    op,
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                )?;
                values.insert(out_id, res);
            }

            MlOp::Resample2d(opts) => {
                let res = norm_reduce_rnn::eval_resample2d(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            // Shape & indexing ops
            MlOp::Concat { axis } => {
                let mut pairs = Vec::with_capacity(node.inputs.len());
                for (i, &in_id) in node.inputs.iter().enumerate() {
                    pairs.push((get(i)?, self.get_op_shape(in_id)));
                }
                let res = shape_ops::eval_concat(&pairs, *axis, out_shape);
                values.insert(out_id, res);
            }

            MlOp::Expand => {
                let res =
                    shape_ops::eval_expand(get(0)?, self.get_op_shape(node.inputs[0]), out_shape);
                values.insert(out_id, res);
            }

            MlOp::Gather(opts) => {
                let res = shape_ops::eval_gather(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::GatherElements(opts) => {
                let res = shape_ops::eval_gather_elements(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::GatherND => {
                let res = shape_ops::eval_gather_nd(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    out_shape,
                );
                values.insert(out_id, res);
            }

            MlOp::Pad(opts) => {
                let res = shape_ops::eval_pad(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::Reshape => {
                values.insert(out_id, get(0)?.clone());
            }

            MlOp::Reverse(opts) => {
                let res = shape_ops::eval_reverse(get(0)?, self.get_op_shape(node.inputs[0]), opts);
                values.insert(out_id, res);
            }

            MlOp::ScatterElements(opts) => {
                let res = shape_ops::eval_scatter_elements(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::ScatterND => {
                let res = shape_ops::eval_scatter_nd(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    self.get_op_shape(node.inputs[1]),
                    get(2)?,
                );
                values.insert(out_id, res);
            }

            MlOp::Slice(opts) => {
                let res = shape_ops::eval_slice(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::Split(opts) => {
                let out_shapes: Vec<Vec<u32>> = node
                    .outputs
                    .iter()
                    .map(|&id| self.get_op_shape(id).to_vec())
                    .collect();
                let parts = shape_ops::eval_split(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    &out_shapes,
                    opts,
                );
                for (oid, val) in node.outputs.iter().zip(parts) {
                    values.insert(*oid, val);
                }
            }

            MlOp::Tile { .. } => {
                let res =
                    shape_ops::eval_tile(get(0)?, self.get_op_shape(node.inputs[0]), out_shape);
                values.insert(out_id, res);
            }

            MlOp::Transpose(opts) => {
                let res = shape_ops::eval_transpose(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    out_shape,
                    opts,
                );
                values.insert(out_id, res);
            }

            MlOp::Triangular(opts) => {
                let res =
                    shape_ops::eval_triangular(get(0)?, self.get_op_shape(node.inputs[0]), opts);
                values.insert(out_id, res);
            }

            // Recurrent networks
            MlOp::GruCell(opts) => {
                let mut idx = 4usize;
                let bias = if opts.has_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let rbias = if opts.has_recurrent_bias {
                    Some(get(idx)?)
                } else {
                    None
                };
                let res = norm_reduce_rnn::eval_gru_cell(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    get(2)?,
                    get(3)?,
                    bias,
                    rbias,
                    opts,
                    out_dt,
                );
                values.insert(out_id, res);
            }

            MlOp::Gru(opts) => {
                let mut idx = 3usize;
                let bias = if opts.has_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let rbias = if opts.has_recurrent_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let init_h = if opts.has_initial_hidden_state {
                    Some(get(idx)?)
                } else {
                    None
                };
                let outs = norm_reduce_rnn::eval_gru(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    get(2)?,
                    bias,
                    rbias,
                    init_h,
                    opts,
                    out_dt,
                );
                for (oid, val) in node.outputs.iter().zip(outs) {
                    values.insert(*oid, val);
                }
            }

            MlOp::LstmCell(opts) => {
                let mut idx = 5usize;
                let bias = if opts.has_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let rbias = if opts.has_recurrent_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let peephole = if opts.has_peephole_weight {
                    Some(get(idx)?)
                } else {
                    None
                };
                let (h, c) = norm_reduce_rnn::eval_lstm_cell(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    get(2)?,
                    get(3)?,
                    get(4)?,
                    bias,
                    rbias,
                    peephole,
                    opts,
                    out_dt,
                );
                values.insert(node.outputs[0], h);
                values.insert(node.outputs[1], c);
            }

            MlOp::Lstm(opts) => {
                let mut idx = 3usize;
                let bias = if opts.has_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let rbias = if opts.has_recurrent_bias {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let peephole = if opts.has_peephole_weight {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let init_h = if opts.has_initial_hidden_state {
                    let v = Some(get(idx)?);
                    idx += 1;
                    v
                } else {
                    None
                };
                let init_c = if opts.has_initial_cell_state {
                    Some(get(idx)?)
                } else {
                    None
                };
                let outs = norm_reduce_rnn::eval_lstm(
                    get(0)?,
                    self.get_op_shape(node.inputs[0]),
                    get(1)?,
                    get(2)?,
                    bias,
                    rbias,
                    peephole,
                    init_h,
                    init_c,
                    opts,
                    out_dt,
                );
                for (oid, val) in node.outputs.iter().zip(outs) {
                    values.insert(*oid, val);
                }
            }
        }
        Ok(())
    }
}

impl CompiledGraph for CpuCompiledGraph {
    fn input_names(&self) -> &[String] {
        &self.input_names
    }

    fn output_names(&self) -> &[String] {
        &self.output_names
    }

    fn dispatch(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
        outputs: &mut [(&str, TensorBackingMut<'_>)],
    ) -> Result<(), BackendError> {
        let computed = self.execute_internal(inputs)?;
        let out_map: HashMap<&str, &[u8]> = computed
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();

        for (out_name, target) in outputs.iter_mut() {
            let bytes = out_map.get(*out_name).ok_or_else(|| {
                BackendError::Execution(format!("requested unknown output '{out_name}'"))
            })?;
            match target {
                TensorBackingMut::HostBytes(dst) => {
                    if dst.len() < bytes.len() {
                        return Err(BackendError::Execution(format!(
                            "output '{out_name}' buffer {} < required {}",
                            dst.len(),
                            bytes.len()
                        )));
                    }
                    dst[..bytes.len()].copy_from_slice(bytes);
                }
                TensorBackingMut::Resident(tid) => {
                    let mut guard = self.tensors.write().map_err(|_| {
                        BackendError::Execution("tensor store lock poisoned".into())
                    })?;
                    let entry = guard.get_mut(tid).ok_or_else(|| {
                        BackendError::Execution(format!("unknown output tensor id {tid}"))
                    })?;
                    if entry.bytes.len() < bytes.len() {
                        return Err(BackendError::Execution(format!(
                            "resident output '{out_name}' length {} < required {}",
                            entry.bytes.len(),
                            bytes.len()
                        )));
                    }
                    entry.bytes[..bytes.len()].copy_from_slice(bytes);
                }
            }
        }
        Ok(())
    }

    fn compute(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
    ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
        self.execute_internal(inputs)
    }
}
