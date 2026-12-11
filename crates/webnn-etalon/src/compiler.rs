//! `MlGraphIr` compiler & executor for `EtalonWebNnDevice`:
//! lowers every W3C WebNN operator (including fused ops and `.p64` constants)
//! to Prism-validated WGSL compute pipelines cached by `blake3` source hash.

use std::sync::Arc;

use etalon::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor, ShaderStages,
};
use hashbrown::HashMap;
use webnn_core::{
    BackendError, CompiledGraph, Conv2dOptions, ConvTranspose2dOptions, FusedActivation,
    GemmOptions, GruCellOptions, GruOptions, LstmCellOptions, LstmOptions, MlConstantPayload,
    MlGraphIr, MlInputOperandLayout, MlInterpolationMode, MlNode, MlOp, MlOperandDataType,
    MlOperandDescriptor, MlPaddingMode, MlRecurrentNetworkDirection, OperandId, P64GgmlDType,
    Pool2dOptions, TensorBacking, TensorBackingMut,
};

use crate::device::{CachedPipeline, EtalonWebNnDevice, align_buffer_size};
use crate::p64_upload::{P64DequantParams, emit_p64_dequant_wgsl, upload_p64_slice_to_buffer};
use crate::wgsl_kernels::*;

#[derive(Clone, Copy, Debug)]
enum BufferRef {
    Operand(OperandId),
    Scratch(usize),
    Dummy,
}

#[derive(Debug)]
struct ComputeStep {
    pipeline: Arc<CachedPipeline>,
    uniform_buffer: Buffer,
    read_bindings: Vec<BufferRef>,
    write_bindings: Vec<BufferRef>,
    workgroups: (u32, u32),
}

#[derive(Debug)]
enum CompiledNodePlan {
    Single(ComputeStep),
    Multi(Vec<ComputeStep>),
    /// Copies `src` into `dst` (used when `Reshape` or `Identity` is zero-cost or `Split`/`Concat`).
    CopyBuffer {
        src: BufferRef,
        dst: BufferRef,
        byte_len: u64,
    },
}

/// Compiled W3C WebNN graph executable on an [`EtalonWebNnDevice`].
#[derive(Debug)]
pub struct EtalonCompiledGraph {
    device: Arc<EtalonWebNnDevice>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    input_operands: Vec<(String, OperandId, usize)>,
    output_operands: Vec<(String, OperandId, usize)>,
    operand_buffers: Vec<Buffer>,
    scratch_buffers: Vec<Buffer>,
    dummy_buffer: Buffer,
    steps: Vec<CompiledNodePlan>,
}

impl EtalonCompiledGraph {
    /// Compiles and Prism-certifies all WGSL pipelines required by `graph`.
    pub fn compile(
        device: Arc<EtalonWebNnDevice>,
        graph: &MlGraphIr,
    ) -> Result<Self, BackendError> {
        let mut operand_byte_lens = Vec::with_capacity(graph.operands.len());
        let mut operand_buffers = Vec::with_capacity(graph.operands.len());
        let dummy_buffer = device.create_storage_buffer_init(
            "webnn-dummy-zero",
            &[0u8; 16],
            BufferUsages::empty(),
        )?;

        for op in &graph.operands {
            let elem_count = op.descriptor.element_count().ok_or_else(|| {
                BackendError::Compile(format!("operand {} element count overflow", op.id))
            })?;
            let byte_len = op.descriptor.byte_len().ok_or_else(|| {
                BackendError::Compile(format!("operand {} byte length overflow", op.id))
            })?;
            let word_bytes = storage_word_count(op.descriptor.data_type, elem_count) * 4;
            let alloc_bytes = byte_len.max(word_bytes);
            operand_byte_lens.push(byte_len);

            if let Some(payload) = graph.constant_payload(op.id) {
                let buf = match payload {
                    MlConstantPayload::Bytes(bytes) => {
                        if bytes.len() != byte_len {
                            return Err(BackendError::Compile(format!(
                                "constant operand {} length mismatch: expected {byte_len}, got {}",
                                op.id,
                                bytes.len()
                            )));
                        }
                        device.create_storage_buffer_init(
                            &format!("webnn-const-{}", op.id),
                            bytes,
                            BufferUsages::empty(),
                        )?
                    }
                    MlConstantPayload::P64(src) => {
                        let slice_ref = src.slice_ref();
                        let raw = src.as_bytes();
                        match slice_ref.ggml_dtype {
                            P64GgmlDType::Q4K
                            | P64GgmlDType::Q4KSoa
                            | P64GgmlDType::Q80
                            | P64GgmlDType::F16
                            | P64GgmlDType::BF16
                                if op.descriptor.data_type == MlOperandDataType::Float32
                                    && slice_ref.ggml_dtype.to_operand_data_type()
                                        != Some(MlOperandDataType::Float32) =>
                            {
                                let raw_buf = device.create_storage_buffer(
                                    &format!("webnn-p64-raw-{}", op.id),
                                    raw.len(),
                                    BufferUsages::empty(),
                                )?;
                                upload_p64_slice_to_buffer(&device, &raw_buf, raw, slice_ref)?;
                                let dst_buf = device.create_storage_buffer(
                                    &format!("webnn-p64-deq-{}", op.id),
                                    alloc_bytes,
                                    BufferUsages::empty(),
                                )?;
                                dequant_p64_into(
                                    &device,
                                    &raw_buf,
                                    &dst_buf,
                                    slice_ref.ggml_dtype,
                                    elem_count,
                                )?;
                                dst_buf
                            }
                            _ => {
                                let buf = device.create_storage_buffer(
                                    &format!("webnn-p64-{}", op.id),
                                    alloc_bytes.max(raw.len()),
                                    BufferUsages::empty(),
                                )?;
                                upload_p64_slice_to_buffer(&device, &buf, raw, slice_ref)?;
                                buf
                            }
                        }
                    }
                };
                operand_buffers.push(buf);
            } else {
                let buf = device.create_storage_buffer(
                    &format!("webnn-op-{}", op.id),
                    alloc_bytes,
                    BufferUsages::empty(),
                )?;
                operand_buffers.push(buf);
            }
        }

        let input_names: Vec<String> = graph.inputs.iter().map(|(n, _)| n.clone()).collect();
        let output_names: Vec<String> = graph.outputs.iter().map(|(n, _)| n.clone()).collect();
        let input_operands: Vec<(String, OperandId, usize)> = graph
            .inputs
            .iter()
            .map(|(n, id)| (n.clone(), *id, operand_byte_lens[*id as usize]))
            .collect();
        let output_operands: Vec<(String, OperandId, usize)> = graph
            .outputs
            .iter()
            .map(|(n, id)| (n.clone(), *id, operand_byte_lens[*id as usize]))
            .collect();

        let mut scratch_buffers = Vec::new();
        let mut steps = Vec::with_capacity(graph.nodes.len());

        let mut ctx = CompileCtx {
            device: &device,
            graph,
            scratch_buffers: &mut scratch_buffers,
        };

        for node in &graph.nodes {
            let plan = ctx.compile_node(node)?;
            steps.push(plan);
        }

        let _ = device.queue().submit([]);

        Ok(Self {
            device,
            input_names,
            output_names,
            input_operands,
            output_operands,
            operand_buffers,
            scratch_buffers,
            dummy_buffer,
            steps,
        })
    }
}

fn dequant_p64_into(
    device: &EtalonWebNnDevice,
    raw_buf: &Buffer,
    dst_buf: &Buffer,
    ggml_dtype: P64GgmlDType,
    elem_count: usize,
) -> Result<(), BackendError> {
    if elem_count == 0 {
        return Ok(());
    }
    let (entry, wgsl) = emit_p64_dequant_wgsl(ggml_dtype)?;
    let layout = [
        storage_entry(0, true),
        storage_entry(1, false),
        uniform_entry(2),
    ];
    let (pipeline, _) = device.get_or_compile_pipeline(&wgsl, entry, &layout)?;
    let params = P64DequantParams {
        element_count: elem_count as u32,
        ggml_dtype: ggml_dtype.to_raw() as u32,
        _pad0: 0,
        _pad1: 0,
    };
    let ubuf =
        device.create_uniform_buffer_init("p64-dequant-params", bytemuck::bytes_of(&params))?;
    let bg = device.device().create_bind_group(&BindGroupDescriptor {
        label: Some("p64-dequant-bg"),
        layout: &pipeline.bind_group_layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: raw_buf.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: dst_buf.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: ubuf.as_entire_binding(),
            },
        ],
    });
    let mut enc = device
        .device()
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("p64-dequant-enc"),
        });
    {
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
            label: Some("p64-dequant-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((elem_count as u32).div_ceil(64).max(1), 1, 1);
    }
    let _ = device.queue().submit([enc.finish()]);
    Ok(())
}

impl CompiledGraph for EtalonCompiledGraph {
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
        let mut input_map: HashMap<&str, TensorBacking<'_>> = HashMap::with_capacity(inputs.len());
        for &(name, backing) in inputs {
            input_map.insert(name, backing);
        }

        let mut override_buffers: HashMap<OperandId, Buffer> = HashMap::new();

        for (name, op_id, expected_len) in &self.input_operands {
            let backing = input_map
                .get(name.as_str())
                .ok_or_else(|| BackendError::Execution(format!("missing graph input '{name}'")))?;
            match backing {
                TensorBacking::HostBytes(bytes) => {
                    if bytes.len() != *expected_len {
                        return Err(BackendError::Execution(format!(
                            "input '{name}' byte length mismatch: expected {expected_len}, got {}",
                            bytes.len()
                        )));
                    }
                    self.device.write_buffer_padded(
                        &self.operand_buffers[*op_id as usize],
                        0,
                        bytes,
                    );
                }
                TensorBacking::P64Slice { bytes, slice_ref } => {
                    upload_p64_slice_to_buffer(
                        &self.device,
                        &self.operand_buffers[*op_id as usize],
                        bytes,
                        slice_ref,
                    )?;
                }
                TensorBacking::Resident(tid) => {
                    let (buf, _, len) = self.device.tensor_buffer(*tid)?;
                    if len != *expected_len {
                        return Err(BackendError::Execution(format!(
                            "resident input '{name}' byte length mismatch: expected {expected_len}, got {len}"
                        )));
                    }
                    override_buffers.insert(*op_id, buf);
                }
            }
        }

        let mut resident_outputs: HashMap<OperandId, Buffer> = HashMap::new();
        for (name, out_backing) in outputs.iter() {
            let Some((_, op_id, expected_len)) =
                self.output_operands.iter().find(|(n, _, _)| n == name)
            else {
                return Err(BackendError::Execution(format!(
                    "unknown graph output '{name}'"
                )));
            };
            if let TensorBackingMut::Resident(tid) = out_backing {
                let (buf, _, len) = self.device.tensor_buffer(*tid)?;
                if len != *expected_len {
                    return Err(BackendError::Execution(format!(
                        "resident output '{name}' byte length mismatch: expected {expected_len}, got {len}"
                    )));
                }
                resident_outputs.insert(*op_id, buf);
            }
        }

        let resolve_buf = |r: BufferRef| -> &Buffer {
            match r {
                BufferRef::Operand(id) => resident_outputs
                    .get(&id)
                    .or_else(|| override_buffers.get(&id))
                    .unwrap_or(&self.operand_buffers[id as usize]),
                BufferRef::Scratch(idx) => &self.scratch_buffers[idx],
                BufferRef::Dummy => &self.dummy_buffer,
            }
        };

        let mut encoder = self
            .device
            .device()
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("webnn-graph-dispatch"),
            });

        for plan in &self.steps {
            match plan {
                CompiledNodePlan::Single(step) => {
                    encode_compute_step(self.device.device(), &mut encoder, step, &resolve_buf);
                }
                CompiledNodePlan::Multi(substeps) => {
                    for step in substeps {
                        encode_compute_step(self.device.device(), &mut encoder, step, &resolve_buf);
                    }
                }
                CompiledNodePlan::CopyBuffer { src, dst, byte_len } => {
                    if *byte_len > 0 {
                        let s = resolve_buf(*src);
                        let d = resolve_buf(*dst);
                        if !core::ptr::eq(s, d) && s != d {
                            encoder.copy_buffer_to_buffer(s, 0, d, 0, *byte_len);
                        }
                    }
                }
            }
        }

        let _ = self.device.queue().submit([encoder.finish()]);

        for (name, out_backing) in outputs.iter_mut() {
            let Some((_, op_id, expected_len)) =
                self.output_operands.iter().find(|(n, _, _)| n == name)
            else {
                return Err(BackendError::Execution(format!(
                    "unknown graph output '{name}'"
                )));
            };
            if let TensorBackingMut::HostBytes(dst) = out_backing {
                if dst.len() != *expected_len {
                    return Err(BackendError::Execution(format!(
                        "output '{name}' host buffer mismatch: expected {expected_len}, got {}",
                        dst.len()
                    )));
                }
                let src_buf = resolve_buf(BufferRef::Operand(*op_id));
                let data = self.device.read_buffer_bytes(src_buf, *expected_len)?;
                dst.copy_from_slice(&data);
            }
        }

        Ok(())
    }

    fn compute(
        &self,
        inputs: &[(&str, TensorBacking<'_>)],
    ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
        let mut owned: Vec<(String, Vec<u8>)> = self
            .output_operands
            .iter()
            .map(|(n, _, len)| (n.clone(), vec![0u8; *len]))
            .collect();
        {
            let mut mut_refs: Vec<(&str, TensorBackingMut<'_>)> = owned
                .iter_mut()
                .map(|(n, buf)| (n.as_str(), TensorBackingMut::HostBytes(buf.as_mut_slice())))
                .collect();
            self.dispatch(inputs, &mut mut_refs)?;
        }
        Ok(owned)
    }
}

fn encode_compute_step<'a>(
    device: &etalon::Device,
    encoder: &mut etalon::CommandEncoder,
    step: &ComputeStep,
    resolve: &impl Fn(BufferRef) -> &'a Buffer,
) {
    if step.workgroups.0 == 0 || step.workgroups.1 == 0 {
        return;
    }
    let mut entries = Vec::with_capacity(step.read_bindings.len() + step.write_bindings.len() + 1);
    let mut b = 0u32;
    for r in &step.read_bindings {
        entries.push(BindGroupEntry {
            binding: b,
            resource: resolve(*r).as_entire_binding(),
        });
        b += 1;
    }
    for w in &step.write_bindings {
        entries.push(BindGroupEntry {
            binding: b,
            resource: resolve(*w).as_entire_binding(),
        });
        b += 1;
    }
    entries.push(BindGroupEntry {
        binding: b,
        resource: step.uniform_buffer.as_entire_binding(),
    });

    let bg = device.create_bind_group(&BindGroupDescriptor {
        label: Some(&step.pipeline.entry_point),
        layout: &step.pipeline.bind_group_layout,
        entries: &entries,
    });
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some(&step.pipeline.entry_point),
        timestamp_writes: None,
    });
    pass.set_pipeline(&step.pipeline.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(step.workgroups.0, step.workgroups.1, 1);
}

const fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct CompileCtx<'a> {
    device: &'a EtalonWebNnDevice,
    graph: &'a MlGraphIr,
    scratch_buffers: &'a mut Vec<Buffer>,
}

impl<'a> CompileCtx<'a> {
    fn operand(&self, id: OperandId) -> Result<&MlOperandDescriptor, BackendError> {
        self.graph
            .operand(id)
            .map(|o| &o.descriptor)
            .ok_or_else(|| BackendError::Compile(format!("invalid operand id {id}")))
    }

    fn alloc_scratch(
        &mut self,
        label: &str,
        dtype: MlOperandDataType,
        elems: usize,
    ) -> Result<BufferRef, BackendError> {
        let words = storage_word_count(dtype, elems);
        let buf = self
            .device
            .create_storage_buffer(label, words * 4, BufferUsages::empty())?;
        let idx = self.scratch_buffers.len();
        self.scratch_buffers.push(buf);
        Ok(BufferRef::Scratch(idx))
    }

    fn compile_kernel(
        &self,
        kind: WebNnKernelKind,
        num_reads: usize,
        num_writes: usize,
    ) -> Result<Arc<CachedPipeline>, BackendError> {
        let wgsl = kind.emit_wgsl(DEFAULT_WORKGROUP_SIZE);
        let mut entries = Vec::with_capacity(num_reads + num_writes + 1);
        for i in 0..num_reads {
            entries.push(storage_entry(i as u32, true));
        }
        for i in 0..num_writes {
            entries.push(storage_entry((num_reads + i) as u32, false));
        }
        entries.push(uniform_entry((num_reads + num_writes) as u32));
        let (pipeline, _) =
            self.device
                .get_or_compile_pipeline(&wgsl, kind.entry_point(), &entries)?;
        Ok(pipeline)
    }

    fn workgroups_for_output(&self, dtype: MlOperandDataType, total_elems: usize) -> u32 {
        if total_elems == 0 {
            return 0;
        }
        let work_items = match elems_per_word(dtype) {
            0 => total_elems, // 64-bit: 1 invocation per element
            epw => total_elems.div_ceil(epw),
        };
        (work_items as u32).div_ceil(DEFAULT_WORKGROUP_SIZE).max(1)
    }

    fn make_step<T: bytemuck::Pod>(
        &self,
        kind: WebNnKernelKind,
        reads: Vec<BufferRef>,
        writes: Vec<BufferRef>,
        params: &T,
        total_workgroups: u32,
    ) -> Result<ComputeStep, BackendError> {
        let pipeline = self.compile_kernel(kind, reads.len(), writes.len())?;
        let uniform_buffer = self
            .device
            .create_uniform_buffer_init(kind.entry_point(), bytemuck::bytes_of(params))?;
        let workgroups = if total_workgroups == 0 {
            (0, 0)
        } else {
            let max_dim = 65_535u32;
            (
                total_workgroups.min(max_dim),
                total_workgroups.div_ceil(max_dim),
            )
        };
        Ok(ComputeStep {
            pipeline,
            uniform_buffer,
            read_bindings: reads,
            write_bindings: writes,
            workgroups,
        })
    }

    fn compile_node(&mut self, node: &MlNode) -> Result<CompiledNodePlan, BackendError> {
        self.compile_op(&node.op, &node.inputs, &node.outputs)
    }

    fn compile_op(
        &mut self,
        op: &MlOp,
        inputs: &[OperandId],
        outputs: &[OperandId],
    ) -> Result<CompiledNodePlan, BackendError> {
        if let Some((op_code, param0, param1)) = unary_op_code(op) {
            let in_desc = self.operand(inputs[0])?.clone();
            let out_desc = self.operand(outputs[0])?.clone();
            let total = out_desc.element_count().unwrap_or(0);
            let (min_lo, min_hi, max_lo, max_hi) = if op_code == 18 {
                clamp_bounds_words(out_desc.data_type, param0, param1)
            } else {
                (0, 0, 0, 0)
            };
            let params = UnaryParams {
                total_elems: total as u32,
                in_dtype: dtype_tag(in_desc.data_type),
                out_dtype: dtype_tag(out_desc.data_type),
                op_code,
                param0,
                param1,
                min_lo,
                min_hi,
                max_lo,
                max_hi,
                _pad0: 0,
                _pad1: 0,
            };
            let wgx = self.workgroups_for_output(out_desc.data_type, total);
            return Ok(CompiledNodePlan::Single(self.make_step(
                WebNnKernelKind::Unary,
                vec![BufferRef::Operand(inputs[0])],
                vec![BufferRef::Operand(outputs[0])],
                &params,
                wgx,
            )?));
        }

        if let Some(op_code) = binary_op_code(op) {
            let a_desc = self.operand(inputs[0])?.clone();
            let b_desc = self.operand(inputs[1])?.clone();
            let out_desc = self.operand(outputs[0])?.clone();
            let total = out_desc.element_count().unwrap_or(0);
            let a_strides = broadcast_strides(&a_desc.shape, &out_desc.shape);
            let b_strides = broadcast_strides(&b_desc.shape, &out_desc.shape);
            let out_strides = contiguous_strides(&out_desc.shape);
            let params = BinaryParams {
                a_strides: pack_u32x8(&a_strides),
                b_strides: pack_u32x8(&b_strides),
                out_strides: pack_u32x8(&out_strides),
                rank: out_desc.shape.len() as u32,
                total_elems: total as u32,
                a_dtype: dtype_tag(a_desc.data_type),
                b_dtype: dtype_tag(b_desc.data_type),
                out_dtype: dtype_tag(out_desc.data_type),
                op_code,
                _pad0: 0,
                _pad1: 0,
            };
            let wgx = self.workgroups_for_output(out_desc.data_type, total);
            return Ok(CompiledNodePlan::Single(self.make_step(
                WebNnKernelKind::Binary,
                vec![BufferRef::Operand(inputs[0]), BufferRef::Operand(inputs[1])],
                vec![BufferRef::Operand(outputs[0])],
                &params,
                wgx,
            )?));
        }

        match op {
            MlOp::Where => {
                let c_desc = self.operand(inputs[0])?.clone();
                let t_desc = self.operand(inputs[1])?.clone();
                let f_desc = self.operand(inputs[2])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let params = WhereParams {
                    cond_strides: pack_u32x8(&broadcast_strides(&c_desc.shape, &out_desc.shape)),
                    t_strides: pack_u32x8(&broadcast_strides(&t_desc.shape, &out_desc.shape)),
                    f_strides: pack_u32x8(&broadcast_strides(&f_desc.shape, &out_desc.shape)),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    rank: out_desc.shape.len() as u32,
                    total_elems: total as u32,
                    val_dtype: dtype_tag(out_desc.data_type),
                    _pad: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Where,
                    vec![
                        BufferRef::Operand(inputs[0]),
                        BufferRef::Operand(inputs[1]),
                        BufferRef::Operand(inputs[2]),
                    ],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::QuantizeLinear | MlOp::DequantizeLinear => {
                let is_dequant = matches!(op, MlOp::DequantizeLinear) as u32;
                let in_desc = self.operand(inputs[0])?.clone();
                let sc_desc = self.operand(inputs[1])?.clone();
                let zp_desc = self.operand(inputs[2])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let (scale_strides, scale_blocks) =
                    blocked_strides_and_sizes(&sc_desc.shape, &out_desc.shape);
                let (zp_strides, zp_blocks) =
                    blocked_strides_and_sizes(&zp_desc.shape, &out_desc.shape);
                let params = QuantParams {
                    in_strides: pack_u32x8(&broadcast_strides(&in_desc.shape, &out_desc.shape)),
                    scale_strides: pack_u32x8(&scale_strides),
                    scale_blocks: pack_u32x8(&scale_blocks),
                    zp_strides: pack_u32x8(&zp_strides),
                    zp_blocks: pack_u32x8(&zp_blocks),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    rank: out_desc.shape.len() as u32,
                    total_elems: total as u32,
                    in_dtype: dtype_tag(in_desc.data_type),
                    scale_dtype: dtype_tag(sc_desc.data_type),
                    zp_dtype: dtype_tag(zp_desc.data_type),
                    out_dtype: dtype_tag(out_desc.data_type),
                    is_dequant,
                    _pad: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Quantize,
                    vec![
                        BufferRef::Operand(inputs[0]),
                        BufferRef::Operand(inputs[1]),
                        BufferRef::Operand(inputs[2]),
                    ],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Matmul => {
                self.compile_gemm_like(inputs, outputs[0], GemmOptions::default(), None, true)
            }
            MlOp::Gemm(opts) => self.compile_gemm_like(inputs, outputs[0], *opts, None, false),
            MlOp::FusedGemm { gemm, activation } => {
                self.compile_gemm_like(inputs, outputs[0], *gemm, activation.as_ref(), false)
            }
            MlOp::FusedMatmulAdd { activation } => {
                let opts = GemmOptions {
                    has_c: inputs.len() >= 3,
                    ..GemmOptions::default()
                };
                self.compile_gemm_like(inputs, outputs[0], opts, activation.as_ref(), true)
            }

            MlOp::Conv2d(opts) => self.compile_conv2d(inputs, outputs[0], opts, None),
            MlOp::FusedConv2d { conv, activation } => {
                self.compile_conv2d(inputs, outputs[0], conv, activation.as_ref())
            }
            MlOp::ConvTranspose2d(opts) => self.compile_conv_transpose2d(inputs, outputs[0], opts),

            MlOp::AveragePool2d(opts) => self.compile_pool2d(inputs[0], outputs[0], opts, 0),
            MlOp::L2Pool2d(opts) => self.compile_pool2d(inputs[0], outputs[0], opts, 1),
            MlOp::MaxPool2d(opts) => self.compile_pool2d(inputs[0], outputs[0], opts, 2),

            MlOp::BatchNormalization(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let scale_ref = if opts.has_scale && inputs.len() > 3 {
                    BufferRef::Operand(inputs[3])
                } else {
                    BufferRef::Dummy
                };
                let bias_idx = if opts.has_scale { 4 } else { 3 };
                let bias_ref = if opts.has_bias && inputs.len() > bias_idx {
                    BufferRef::Operand(inputs[bias_idx])
                } else {
                    BufferRef::Dummy
                };
                let params = BatchNormParams {
                    shape: pack_u32x8(&in_desc.shape),
                    strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axis: opts.axis,
                    has_scale: opts.has_scale as u32,
                    has_bias: opts.has_bias as u32,
                    dtype: dtype_tag(in_desc.data_type),
                    epsilon: opts.epsilon,
                    _pad: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::BatchNorm,
                    vec![
                        BufferRef::Operand(inputs[0]),
                        BufferRef::Operand(inputs[1]),
                        BufferRef::Operand(inputs[2]),
                        scale_ref,
                        bias_ref,
                    ],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::InstanceNormalization(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let scale_ref = if opts.has_scale && inputs.len() > 1 {
                    BufferRef::Operand(inputs[1])
                } else {
                    BufferRef::Dummy
                };
                let bias_idx = if opts.has_scale { 2 } else { 1 };
                let bias_ref = if opts.has_bias && inputs.len() > bias_idx {
                    BufferRef::Operand(inputs[bias_idx])
                } else {
                    BufferRef::Dummy
                };
                let params = NormParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    scale_strides: [[0; 4]; 2],
                    bias_strides: [[0; 4]; 2],
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axes_mask: 0,
                    tensor_layout: match opts.layout {
                        MlInputOperandLayout::Nchw => 0,
                        MlInputOperandLayout::Nhwc => 1,
                    },
                    is_instance_norm: 1,
                    has_scale: opts.has_scale as u32,
                    has_bias: opts.has_bias as u32,
                    dtype: dtype_tag(in_desc.data_type),
                    epsilon: opts.epsilon,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Norm,
                    vec![BufferRef::Operand(inputs[0]), scale_ref, bias_ref],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::LayerNormalization(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let mut axes_mask = 0u32;
                for &ax in &opts.axes {
                    if ax < 32 {
                        axes_mask |= 1u32 << ax;
                    }
                }
                let (scale_ref, scale_strides) = if opts.has_scale && inputs.len() > 1 {
                    let s_desc = self.operand(inputs[1])?;
                    (
                        BufferRef::Operand(inputs[1]),
                        axis_mapped_strides(&s_desc.shape, &opts.axes, in_desc.shape.len()),
                    )
                } else {
                    (BufferRef::Dummy, [[0; 4]; 2])
                };
                let bias_idx = if opts.has_scale { 2 } else { 1 };
                let (bias_ref, bias_strides) = if opts.has_bias && inputs.len() > bias_idx {
                    let b_desc = self.operand(inputs[bias_idx])?;
                    (
                        BufferRef::Operand(inputs[bias_idx]),
                        axis_mapped_strides(&b_desc.shape, &opts.axes, in_desc.shape.len()),
                    )
                } else {
                    (BufferRef::Dummy, [[0; 4]; 2])
                };
                let params = NormParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    scale_strides,
                    bias_strides,
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axes_mask,
                    tensor_layout: 0,
                    is_instance_norm: 0,
                    has_scale: opts.has_scale as u32,
                    has_bias: opts.has_bias as u32,
                    dtype: dtype_tag(in_desc.data_type),
                    epsilon: opts.epsilon,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Norm,
                    vec![BufferRef::Operand(inputs[0]), scale_ref, bias_ref],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Softmax { axis } => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let params = SoftmaxParams {
                    shape: pack_u32x8(&in_desc.shape),
                    strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axis: *axis,
                    dtype: dtype_tag(in_desc.data_type),
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Softmax,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::ArgMin(opts) => self.compile_reduce(inputs[0], outputs[0], 10, &[opts.axis]),
            MlOp::ArgMax(opts) => self.compile_reduce(inputs[0], outputs[0], 11, &[opts.axis]),
            MlOp::ReduceL1(opts) => self.compile_reduce(inputs[0], outputs[0], 0, &opts.axes),
            MlOp::ReduceL2(opts) => self.compile_reduce(inputs[0], outputs[0], 1, &opts.axes),
            MlOp::ReduceLogSum(opts) => self.compile_reduce(inputs[0], outputs[0], 2, &opts.axes),
            MlOp::ReduceLogSumExp(opts) => {
                self.compile_reduce(inputs[0], outputs[0], 3, &opts.axes)
            }
            MlOp::ReduceMax(opts) => self.compile_reduce(inputs[0], outputs[0], 4, &opts.axes),
            MlOp::ReduceMean(opts) => self.compile_reduce(inputs[0], outputs[0], 5, &opts.axes),
            MlOp::ReduceMin(opts) => self.compile_reduce(inputs[0], outputs[0], 6, &opts.axes),
            MlOp::ReduceProduct(opts) => self.compile_reduce(inputs[0], outputs[0], 7, &opts.axes),
            MlOp::ReduceSum(opts) => self.compile_reduce(inputs[0], outputs[0], 8, &opts.axes),
            MlOp::ReduceSumSquare(opts) => {
                self.compile_reduce(inputs[0], outputs[0], 9, &opts.axes)
            }

            MlOp::CumulativeSum(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let params = CumSumParams {
                    shape: pack_u32x8(&in_desc.shape),
                    strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axis: opts.axis,
                    exclusive: opts.exclusive as u32,
                    reversed: opts.reversed as u32,
                    dtype: dtype_tag(in_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::CumSum,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Resample2d(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let ah = opts.axes[0] as usize;
                let aw = opts.axes[1] as usize;
                let scale_h = if let Some([sh, _]) = opts.scales {
                    if opts.sizes.is_some() {
                        out_desc.shape[ah] as f32 / in_desc.shape[ah].max(1) as f32
                    } else {
                        sh
                    }
                } else {
                    out_desc.shape[ah] as f32 / in_desc.shape[ah].max(1) as f32
                };
                let scale_w = if let Some([_, sw]) = opts.scales {
                    if opts.sizes.is_some() {
                        out_desc.shape[aw] as f32 / in_desc.shape[aw].max(1) as f32
                    } else {
                        sw
                    }
                } else {
                    out_desc.shape[aw] as f32 / in_desc.shape[aw].max(1) as f32
                };
                let params = Resample2dParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    out_shape: pack_u32x8(&out_desc.shape),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    rank: in_desc.shape.len() as u32,
                    total_elems: total as u32,
                    axis_h: opts.axes[0],
                    axis_w: opts.axes[1],
                    mode: match opts.mode {
                        MlInterpolationMode::NearestNeighbor => 0,
                        MlInterpolationMode::Linear => 1,
                    },
                    dtype: dtype_tag(out_desc.data_type),
                    scale_h,
                    scale_w,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Resample2d,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::GruCell(opts) => self.compile_gru_cell(inputs, outputs[0], opts),
            MlOp::Gru(opts) => self.compile_gru(inputs, outputs, opts),
            MlOp::LstmCell(opts) => self.compile_lstm_cell(inputs, outputs, opts),
            MlOp::Lstm(opts) => self.compile_lstm(inputs, outputs, opts),

            MlOp::Reshape => {
                let in_desc = self.operand(inputs[0])?;
                let total = in_desc.byte_len().unwrap_or(0);
                Ok(CompiledNodePlan::CopyBuffer {
                    src: BufferRef::Operand(inputs[0]),
                    dst: BufferRef::Operand(outputs[0]),
                    byte_len: align_buffer_size(total),
                })
            }

            MlOp::Expand => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let step_ones = vec![1u32; out_desc.shape.len()];
                let params = StridedCopyParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&broadcast_strides(&in_desc.shape, &out_desc.shape)),
                    out_shape: pack_u32x8(&out_desc.shape),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    starts: [[0; 4]; 2],
                    step_strides: pack_u32x8(&step_ones),
                    rank: out_desc.shape.len() as u32,
                    total_out: total as u32,
                    reverse_mask: 0,
                    tile_mode: 0,
                    dtype: dtype_tag(out_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Transpose(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let in_strides = contiguous_strides(&in_desc.shape);
                let perm_strides: Vec<u32> = opts
                    .permutation
                    .iter()
                    .map(|&p| in_strides[p as usize])
                    .collect();
                let step_ones = vec![1u32; out_desc.shape.len()];
                let params = StridedCopyParams {
                    in_shape: pack_u32x8(&out_desc.shape),
                    in_strides: pack_u32x8(&perm_strides),
                    out_shape: pack_u32x8(&out_desc.shape),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    starts: [[0; 4]; 2],
                    step_strides: pack_u32x8(&step_ones),
                    rank: out_desc.shape.len() as u32,
                    total_out: total as u32,
                    reverse_mask: 0,
                    tile_mode: 0,
                    dtype: dtype_tag(out_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Reverse(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let mut rev_mask = 0u32;
                for &ax in &opts.axes {
                    if ax < 32 {
                        rev_mask |= 1u32 << ax;
                    }
                }
                let step_ones = vec![1u32; in_desc.shape.len()];
                let strides = contiguous_strides(&in_desc.shape);
                let params = StridedCopyParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&strides),
                    out_shape: pack_u32x8(&in_desc.shape),
                    out_strides: pack_u32x8(&strides),
                    starts: [[0; 4]; 2],
                    step_strides: pack_u32x8(&step_ones),
                    rank: in_desc.shape.len() as u32,
                    total_out: total as u32,
                    reverse_mask: rev_mask,
                    tile_mode: 0,
                    dtype: dtype_tag(in_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Tile { .. } => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let step_ones = vec![1u32; out_desc.shape.len()];
                let params = StridedCopyParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    out_shape: pack_u32x8(&out_desc.shape),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    starts: [[0; 4]; 2],
                    step_strides: pack_u32x8(&step_ones),
                    rank: out_desc.shape.len() as u32,
                    total_out: total as u32,
                    reverse_mask: 0,
                    tile_mode: 1,
                    dtype: dtype_tag(out_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Slice(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let params = StridedCopyParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    out_shape: pack_u32x8(&out_desc.shape),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    starts: pack_u32x8(&opts.starts),
                    step_strides: pack_u32x8(&opts.strides),
                    rank: out_desc.shape.len() as u32,
                    total_out: total as u32,
                    reverse_mask: 0,
                    tile_mode: 0,
                    dtype: dtype_tag(out_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Split(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let in_strides = contiguous_strides(&in_desc.shape);
                let rank = in_desc.shape.len();
                let step_ones = vec![1u32; rank];
                let mut steps = Vec::with_capacity(outputs.len());
                let mut offset = 0u32;
                for &out_id in outputs {
                    let out_desc = self.operand(out_id)?.clone();
                    let total = out_desc.element_count().unwrap_or(0);
                    let mut starts = vec![0u32; rank];
                    starts[opts.axis as usize] = offset;
                    offset += out_desc.shape[opts.axis as usize];
                    let params = StridedCopyParams {
                        in_shape: pack_u32x8(&in_desc.shape),
                        in_strides: pack_u32x8(&in_strides),
                        out_shape: pack_u32x8(&out_desc.shape),
                        out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                        starts: pack_u32x8(&starts),
                        step_strides: pack_u32x8(&step_ones),
                        rank: rank as u32,
                        total_out: total as u32,
                        reverse_mask: 0,
                        tile_mode: 0,
                        dtype: dtype_tag(out_desc.data_type),
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    let wgx = self.workgroups_for_output(out_desc.data_type, total);
                    steps.push(self.make_step(
                        WebNnKernelKind::StridedCopy,
                        vec![BufferRef::Operand(inputs[0])],
                        vec![BufferRef::Operand(out_id)],
                        &params,
                        wgx,
                    )?);
                }
                Ok(CompiledNodePlan::Multi(steps))
            }

            MlOp::Concat { axis } => {
                let out_desc = self.operand(outputs[0])?.clone();
                let dst_total = out_desc.element_count().unwrap_or(0);
                if inputs.len() == 1 {
                    return Ok(CompiledNodePlan::CopyBuffer {
                        src: BufferRef::Operand(inputs[0]),
                        dst: BufferRef::Operand(outputs[0]),
                        byte_len: align_buffer_size(out_desc.byte_len().unwrap_or(0)),
                    });
                }
                let dst_strides = contiguous_strides(&out_desc.shape);
                let ping =
                    self.alloc_scratch("webnn-concat-ping", out_desc.data_type, dst_total)?;
                let mut steps = Vec::with_capacity(inputs.len());
                let mut axis_offset = 0u32;
                let wgx = self.workgroups_for_output(out_desc.data_type, dst_total);

                // Ping-pong so prev_dst and out_buf never alias!
                for (idx, &in_id) in inputs.iter().enumerate() {
                    let src_desc = self.operand(in_id)?.clone();
                    let src_total = src_desc.element_count().unwrap_or(0);
                    let params = ConcatSliceParams {
                        src_shape: pack_u32x8(&src_desc.shape),
                        src_strides: pack_u32x8(&contiguous_strides(&src_desc.shape)),
                        dst_strides: pack_u32x8(&dst_strides),
                        rank: out_desc.shape.len() as u32,
                        src_total: src_total as u32,
                        axis: *axis,
                        axis_offset,
                        dtype: dtype_tag(out_desc.data_type),
                        dst_total: dst_total as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    axis_offset += src_desc.shape[*axis as usize];
                    let remaining_from_end = inputs.len() - 1 - idx;
                    let (prev_buf, dst_buf) = if idx == 0 {
                        let first_dst = if remaining_from_end.is_multiple_of(2) {
                            BufferRef::Operand(outputs[0])
                        } else {
                            ping
                        };
                        (BufferRef::Dummy, first_dst)
                    } else if remaining_from_end.is_multiple_of(2) {
                        (ping, BufferRef::Operand(outputs[0]))
                    } else {
                        (BufferRef::Operand(outputs[0]), ping)
                    };
                    steps.push(self.make_step(
                        WebNnKernelKind::ConcatInsert,
                        vec![prev_buf, BufferRef::Operand(in_id)],
                        vec![dst_buf],
                        &params,
                        wgx,
                    )?);
                }
                Ok(CompiledNodePlan::Multi(steps))
            }

            MlOp::Pad(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let out_desc = self.operand(outputs[0])?.clone();
                let total = out_desc.element_count().unwrap_or(0);
                let (pad_value_lo, pad_value_hi) = pad_value_words(out_desc.data_type, opts.value);
                let params = PadParams {
                    in_shape: pack_u32x8(&in_desc.shape),
                    in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                    out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                    begin_pad: pack_u32x8(&opts.beginning_padding),
                    rank: in_desc.shape.len() as u32,
                    total_out: total as u32,
                    mode: match opts.mode {
                        MlPaddingMode::Constant => 0,
                        MlPaddingMode::Edge => 1,
                        MlPaddingMode::Reflection => 2,
                        MlPaddingMode::Symmetric => 3,
                    },
                    dtype: dtype_tag(out_desc.data_type),
                    pad_value: opts.value as f32,
                    pad_value_lo,
                    pad_value_hi,
                    _pad2: 0,
                };
                let wgx = self.workgroups_for_output(out_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Pad,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Triangular(opts) => {
                let in_desc = self.operand(inputs[0])?.clone();
                let total = in_desc.element_count().unwrap_or(0);
                let rank = in_desc.shape.len();
                let rows = in_desc.shape[rank - 2];
                let cols = in_desc.shape[rank - 1];
                let params = TriangularParams {
                    rows,
                    cols,
                    total_elems: total as u32,
                    upper: opts.upper as u32,
                    diagonal: opts.diagonal,
                    dtype: dtype_tag(in_desc.data_type),
                    _pad0: 0,
                    _pad1: 0,
                };
                let wgx = self.workgroups_for_output(in_desc.data_type, total);
                Ok(CompiledNodePlan::Single(self.make_step(
                    WebNnKernelKind::Triangular,
                    vec![BufferRef::Operand(inputs[0])],
                    vec![BufferRef::Operand(outputs[0])],
                    &params,
                    wgx,
                )?))
            }

            MlOp::Gather(opts) => self.compile_gather(inputs, outputs[0], opts.axis, 0),
            MlOp::GatherElements(opts) => self.compile_gather(inputs, outputs[0], opts.axis, 1),
            MlOp::GatherND => {
                let idx_desc = self.operand(inputs[1])?;
                let k = *idx_desc.shape.last().unwrap_or(&1);
                self.compile_gather(inputs, outputs[0], k, 2)
            }

            MlOp::ScatterElements(opts) => self.compile_scatter(inputs, outputs[0], opts.axis, 0),
            MlOp::ScatterND => self.compile_scatter(inputs, outputs[0], 0, 1),

            MlOp::FusedQdqPattern { inner_op } => {
                // Lower inner_op directly if inputs match its arity, or dequant -> inner -> quant
                self.compile_fused_qdq(inner_op, inputs, outputs)
            }
            _ => unreachable!("unary and binary ops handled before match"),
        }
    }

    fn compile_gemm_like(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        opts: GemmOptions,
        activation: Option<&FusedActivation>,
        is_matmul: bool,
    ) -> Result<CompiledNodePlan, BackendError> {
        let a_desc = self.operand(inputs[0])?.clone();
        let b_desc = self.operand(inputs[1])?.clone();
        let out_desc = self.operand(output)?.clone();

        let a_rank = a_desc.shape.len();
        let b_rank = b_desc.shape.len();
        let out_rank = out_desc.shape.len();

        let m = out_desc.shape[out_rank - 2];
        let n = out_desc.shape[out_rank - 1];
        let k = if opts.a_transpose {
            a_desc.shape[a_rank - 2]
        } else {
            a_desc.shape[a_rank - 1]
        };

        let out_batch_shape = &out_desc.shape[..out_rank - 2];
        let a_batch_shape = &a_desc.shape[..a_rank - 2];
        let b_batch_shape = &b_desc.shape[..b_rank - 2];
        let batch_count = out_batch_shape
            .iter()
            .copied()
            .fold(1u32, |a, b| a.saturating_mul(b));

        let scale_strides = |s: Vec<u32>, mat_elems: u32| -> Vec<u32> {
            s.into_iter().map(|v| v.saturating_mul(mat_elems)).collect()
        };
        let a_batch_strides = scale_strides(
            broadcast_strides(a_batch_shape, out_batch_shape),
            m.saturating_mul(k),
        );
        let b_batch_strides = scale_strides(
            broadcast_strides(b_batch_shape, out_batch_shape),
            k.saturating_mul(n),
        );
        let out_batch_strides = contiguous_strides(out_batch_shape);

        let c_idx = 2;
        let (has_c, c_ref, c_dtype, c_strides) =
            if (opts.has_c || is_matmul) && inputs.len() > c_idx {
                let c_desc = self.operand(inputs[c_idx])?.clone();
                let cs = broadcast_strides(&c_desc.shape, &[m, n]);
                (
                    1u32,
                    BufferRef::Operand(inputs[c_idx]),
                    dtype_tag(c_desc.data_type),
                    cs,
                )
            } else {
                (
                    0u32,
                    BufferRef::Dummy,
                    dtype_tag(out_desc.data_type),
                    vec![0, 0],
                )
            };

        let (act_code, act_p0, act_p1) = encode_fused_activation(activation);
        let params = GemmParams {
            a_batch_strides: pack_u32x8(&a_batch_strides),
            b_batch_strides: pack_u32x8(&b_batch_strides),
            c_strides: pack_u32x8(&c_strides),
            out_batch_strides: pack_u32x8(&out_batch_strides),
            batch_count,
            batch_rank: out_batch_shape.len() as u32,
            m,
            n,
            k,
            a_transpose: opts.a_transpose as u32,
            b_transpose: opts.b_transpose as u32,
            has_c,
            alpha: opts.alpha,
            beta: opts.beta,
            a_dtype: dtype_tag(a_desc.data_type),
            b_dtype: dtype_tag(b_desc.data_type),
            c_dtype,
            out_dtype: dtype_tag(out_desc.data_type),
            act_code,
            _pad: 0,
            act_p0,
            act_p1,
            _pad1: 0,
            _pad2: 0,
        };
        let total = out_desc.element_count().unwrap_or(0);
        let wgx = self.workgroups_for_output(out_desc.data_type, total);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Gemm,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                c_ref,
            ],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_conv2d(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        opts: &Conv2dOptions,
        activation: Option<&FusedActivation>,
    ) -> Result<CompiledNodePlan, BackendError> {
        let in_desc = self.operand(inputs[0])?.clone();
        let flt_desc = self.operand(inputs[1])?.clone();
        let out_desc = self.operand(output)?.clone();
        let (batch, in_c, in_h, in_w, out_c, out_h, out_w) = match opts.input_layout {
            MlInputOperandLayout::Nchw => (
                in_desc.shape[0],
                in_desc.shape[1],
                in_desc.shape[2],
                in_desc.shape[3],
                out_desc.shape[1],
                out_desc.shape[2],
                out_desc.shape[3],
            ),
            MlInputOperandLayout::Nhwc => (
                in_desc.shape[0],
                in_desc.shape[3],
                in_desc.shape[1],
                in_desc.shape[2],
                out_desc.shape[3],
                out_desc.shape[1],
                out_desc.shape[2],
            ),
        };
        let (k_h, k_w) = match opts.filter_layout {
            webnn_core::MlConv2dFilterOperandLayout::Oihw => (flt_desc.shape[2], flt_desc.shape[3]),
            webnn_core::MlConv2dFilterOperandLayout::Hwio => (flt_desc.shape[0], flt_desc.shape[1]),
            webnn_core::MlConv2dFilterOperandLayout::Ohwi
            | webnn_core::MlConv2dFilterOperandLayout::Ihwo => {
                (flt_desc.shape[1], flt_desc.shape[2])
            }
        };
        let bias_ref = if opts.has_bias && inputs.len() > 2 {
            BufferRef::Operand(inputs[2])
        } else {
            BufferRef::Dummy
        };
        let (act_code, act_p0, act_p1) = encode_fused_activation(activation);
        let params = Conv2dParams {
            batch,
            in_c,
            in_h,
            in_w,
            out_c,
            out_h,
            out_w,
            k_h,
            k_w,
            pad_top: opts.padding[0],
            pad_left: opts.padding[2],
            stride_h: opts.strides[0],
            stride_w: opts.strides[1],
            dil_h: opts.dilations[0],
            dil_w: opts.dilations[1],
            groups: opts.groups.max(1),
            input_layout: match opts.input_layout {
                MlInputOperandLayout::Nchw => 0,
                MlInputOperandLayout::Nhwc => 1,
            },
            filter_layout: match opts.filter_layout {
                webnn_core::MlConv2dFilterOperandLayout::Oihw => 0,
                webnn_core::MlConv2dFilterOperandLayout::Hwio => 1,
                webnn_core::MlConv2dFilterOperandLayout::Ohwi => 2,
                webnn_core::MlConv2dFilterOperandLayout::Ihwo => 3,
            },
            has_bias: opts.has_bias as u32,
            dtype: dtype_tag(out_desc.data_type),
            act_code,
            is_transpose: 0,
            act_p0,
            act_p1,
        };
        let total = out_desc.element_count().unwrap_or(0);
        let wgx = self.workgroups_for_output(out_desc.data_type, total);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Conv2d,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                bias_ref,
            ],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_conv_transpose2d(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        opts: &ConvTranspose2dOptions,
    ) -> Result<CompiledNodePlan, BackendError> {
        let in_desc = self.operand(inputs[0])?.clone();
        let flt_desc = self.operand(inputs[1])?.clone();
        let out_desc = self.operand(output)?.clone();
        let (batch, in_c, in_h, in_w, out_c, out_h, out_w) = match opts.input_layout {
            MlInputOperandLayout::Nchw => (
                in_desc.shape[0],
                in_desc.shape[1],
                in_desc.shape[2],
                in_desc.shape[3],
                out_desc.shape[1],
                out_desc.shape[2],
                out_desc.shape[3],
            ),
            MlInputOperandLayout::Nhwc => (
                in_desc.shape[0],
                in_desc.shape[3],
                in_desc.shape[1],
                in_desc.shape[2],
                out_desc.shape[3],
                out_desc.shape[1],
                out_desc.shape[2],
            ),
        };
        let (k_h, k_w) = match opts.filter_layout {
            webnn_core::MlConvTranspose2dFilterOperandLayout::Iohw => {
                (flt_desc.shape[2], flt_desc.shape[3])
            }
            webnn_core::MlConvTranspose2dFilterOperandLayout::Hwoi => {
                (flt_desc.shape[0], flt_desc.shape[1])
            }
            webnn_core::MlConvTranspose2dFilterOperandLayout::Ohwi => {
                (flt_desc.shape[1], flt_desc.shape[2])
            }
        };
        let bias_ref = if opts.has_bias && inputs.len() > 2 {
            BufferRef::Operand(inputs[2])
        } else {
            BufferRef::Dummy
        };
        let params = Conv2dParams {
            batch,
            in_c,
            in_h,
            in_w,
            out_c,
            out_h,
            out_w,
            k_h,
            k_w,
            pad_top: opts.padding[0],
            pad_left: opts.padding[2],
            stride_h: opts.strides[0],
            stride_w: opts.strides[1],
            dil_h: opts.dilations[0],
            dil_w: opts.dilations[1],
            groups: opts.groups.max(1),
            input_layout: match opts.input_layout {
                MlInputOperandLayout::Nchw => 0,
                MlInputOperandLayout::Nhwc => 1,
            },
            filter_layout: match opts.filter_layout {
                webnn_core::MlConvTranspose2dFilterOperandLayout::Iohw => 0,
                webnn_core::MlConvTranspose2dFilterOperandLayout::Hwoi => 1,
                webnn_core::MlConvTranspose2dFilterOperandLayout::Ohwi => 2,
            },
            has_bias: opts.has_bias as u32,
            dtype: dtype_tag(out_desc.data_type),
            act_code: 0,
            is_transpose: 1,
            act_p0: 0.0,
            act_p1: 0.0,
        };
        let total = out_desc.element_count().unwrap_or(0);
        let wgx = self.workgroups_for_output(out_desc.data_type, total);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Conv2d,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                bias_ref,
            ],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_pool2d(
        &mut self,
        input: OperandId,
        output: OperandId,
        opts: &Pool2dOptions,
        pool_kind: u32,
    ) -> Result<CompiledNodePlan, BackendError> {
        let in_desc = self.operand(input)?.clone();
        let out_desc = self.operand(output)?.clone();
        let (batch, channels, in_h, in_w, out_h, out_w) = match opts.layout {
            MlInputOperandLayout::Nchw => (
                in_desc.shape[0],
                in_desc.shape[1],
                in_desc.shape[2],
                in_desc.shape[3],
                out_desc.shape[2],
                out_desc.shape[3],
            ),
            MlInputOperandLayout::Nhwc => (
                in_desc.shape[0],
                in_desc.shape[3],
                in_desc.shape[1],
                in_desc.shape[2],
                out_desc.shape[1],
                out_desc.shape[2],
            ),
        };
        let [k_h, k_w] = opts.window_dimensions.unwrap_or([in_h, in_w]);
        let params = Pool2dParams {
            batch,
            channels,
            in_h,
            in_w,
            out_h,
            out_w,
            k_h,
            k_w,
            pad_top: opts.padding[0],
            pad_left: opts.padding[2],
            stride_h: opts.strides[0],
            stride_w: opts.strides[1],
            dil_h: opts.dilations[0],
            dil_w: opts.dilations[1],
            tensor_layout: match opts.layout {
                MlInputOperandLayout::Nchw => 0,
                MlInputOperandLayout::Nhwc => 1,
            },
            pool_kind,
            dtype: dtype_tag(out_desc.data_type),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let total = out_desc.element_count().unwrap_or(0);
        let wgx = self.workgroups_for_output(out_desc.data_type, total);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Pool2d,
            vec![BufferRef::Operand(input)],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_reduce(
        &mut self,
        input: OperandId,
        output: OperandId,
        op_code: u32,
        axes: &[u32],
    ) -> Result<CompiledNodePlan, BackendError> {
        let in_desc = self.operand(input)?.clone();
        let out_desc = self.operand(output)?.clone();
        let in_strides = contiguous_strides(&in_desc.shape);

        let mut outer_shape = Vec::new();
        let mut outer_in_strides = Vec::new();
        let mut reduce_shape = Vec::new();
        let mut reduce_in_strides = Vec::new();

        for (d, (&dim, &st)) in in_desc.shape.iter().zip(in_strides.iter()).enumerate() {
            if axes.contains(&(d as u32)) {
                reduce_shape.push(dim);
                reduce_in_strides.push(st);
            } else {
                outer_shape.push(dim);
                outer_in_strides.push(st);
            }
        }
        let total_out = out_desc.element_count().unwrap_or(1);
        let total_reduce = reduce_shape
            .iter()
            .copied()
            .fold(1u32, |a, b| a.saturating_mul(b));
        let outer_strides = contiguous_strides(&outer_shape);
        let reduce_flat_strides = contiguous_strides(&reduce_shape);

        let params = ReduceParams {
            out_strides: pack_u32x8(&outer_strides),
            outer_in_strides: pack_u32x8(&outer_in_strides),
            reduce_flat_strides: pack_u32x8(&reduce_flat_strides),
            reduce_in_strides: pack_u32x8(&reduce_in_strides),
            outer_rank: outer_shape.len() as u32,
            reduce_rank: reduce_shape.len() as u32,
            total_out: total_out as u32,
            total_reduce,
            op_code,
            in_dtype: dtype_tag(in_desc.data_type),
            out_dtype: dtype_tag(out_desc.data_type),
            _pad: 0,
        };
        let wgx = self.workgroups_for_output(out_desc.data_type, total_out);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Reduce,
            vec![BufferRef::Operand(input)],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_gather(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        axis: u32,
        kind: u32,
    ) -> Result<CompiledNodePlan, BackendError> {
        let in_desc = self.operand(inputs[0])?.clone();
        let idx_desc = self.operand(inputs[1])?.clone();
        let out_desc = self.operand(output)?.clone();
        let total_out = out_desc.element_count().unwrap_or(0);
        let params = GatherParams {
            in_shape: pack_u32x8(&in_desc.shape),
            in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
            idx_shape: pack_u32x8(&idx_desc.shape),
            idx_strides: pack_u32x8(&contiguous_strides(&idx_desc.shape)),
            out_shape: pack_u32x8(&out_desc.shape),
            out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
            in_rank: in_desc.shape.len() as u32,
            idx_rank: idx_desc.shape.len() as u32,
            out_rank: out_desc.shape.len() as u32,
            total_out: total_out as u32,
            axis,
            kind,
            val_dtype: dtype_tag(out_desc.data_type),
            idx_dtype: dtype_tag(idx_desc.data_type),
        };
        let wgx = self.workgroups_for_output(out_desc.data_type, total_out);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Gather,
            vec![BufferRef::Operand(inputs[0]), BufferRef::Operand(inputs[1])],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_scatter(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        axis: u32,
        kind: u32,
    ) -> Result<CompiledNodePlan, BackendError> {
        let idx_desc = self.operand(inputs[1])?.clone();
        let upd_desc = self.operand(inputs[2])?.clone();
        let out_desc = self.operand(output)?.clone();
        let total_out = out_desc.element_count().unwrap_or(0);
        let (num_updates, idx_tuple_len, slice_size) = if kind == 1 {
            let k = *idx_desc.shape.last().unwrap_or(&1);
            let nu = idx_desc.shape[..idx_desc.shape.len().saturating_sub(1)]
                .iter()
                .copied()
                .fold(1u32, |a, b| a.saturating_mul(b));
            let ss = out_desc.shape[k as usize..]
                .iter()
                .copied()
                .fold(1u32, |a, b| a.saturating_mul(b));
            (nu, k, ss)
        } else {
            (upd_desc.element_count().unwrap_or(0) as u32, 0, 1)
        };
        let params = ScatterParams {
            out_shape: pack_u32x8(&out_desc.shape),
            out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
            idx_shape: pack_u32x8(&idx_desc.shape),
            idx_strides: pack_u32x8(&contiguous_strides(&idx_desc.shape)),
            upd_strides: pack_u32x8(&contiguous_strides(&upd_desc.shape)),
            out_rank: out_desc.shape.len() as u32,
            idx_rank: idx_desc.shape.len() as u32,
            total_out: total_out as u32,
            num_updates,
            axis,
            kind,
            val_dtype: dtype_tag(out_desc.data_type),
            idx_dtype: dtype_tag(idx_desc.data_type),
            slice_size,
            idx_tuple_len,
            _pad0: 0,
            _pad1: 0,
        };
        let wgx = self.workgroups_for_output(out_desc.data_type, total_out);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::Scatter,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                BufferRef::Operand(inputs[2]),
            ],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_gru_cell(
        &mut self,
        inputs: &[OperandId],
        output: OperandId,
        opts: &GruCellOptions,
    ) -> Result<CompiledNodePlan, BackendError> {
        let x_desc = self.operand(inputs[0])?.clone();
        let batch_size = x_desc.shape[0];
        let input_size = x_desc.shape[1];
        let mut next_idx = 4;
        let bias_ref = if opts.has_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let rec_bias_ref = if opts.has_recurrent_bias && inputs.len() > next_idx {
            BufferRef::Operand(inputs[next_idx])
        } else {
            BufferRef::Dummy
        };
        let params = RnnCellParams {
            batch_size,
            input_size,
            hidden_size: opts.hidden_size,
            tensor_layout: match opts.layout {
                webnn_core::MlGruWeightLayout::Zrn => 0,
                webnn_core::MlGruWeightLayout::Rzn => 1,
            },
            has_bias: opts.has_bias as u32,
            has_rec_bias: opts.has_recurrent_bias as u32,
            has_peephole: 0,
            reset_after: opts.reset_after as u32,
            act0: encode_rnn_act(opts.activations[0]),
            act1: encode_rnn_act(opts.activations[1]),
            act2: 0,
            dtype: dtype_tag(x_desc.data_type),
            ..Default::default()
        };
        let total = (batch_size as usize) * (opts.hidden_size as usize);
        let wgx = self.workgroups_for_output(x_desc.data_type, total);
        Ok(CompiledNodePlan::Single(self.make_step(
            WebNnKernelKind::GruCell,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                BufferRef::Operand(inputs[2]),
                BufferRef::Operand(inputs[3]),
                bias_ref,
                rec_bias_ref,
            ],
            vec![BufferRef::Operand(output)],
            &params,
            wgx,
        )?))
    }

    fn compile_gru(
        &mut self,
        inputs: &[OperandId],
        outputs: &[OperandId],
        opts: &GruOptions,
    ) -> Result<CompiledNodePlan, BackendError> {
        let x_desc = self.operand(inputs[0])?.clone();
        let batch_size = x_desc.shape[1];
        let input_size = x_desc.shape[2];
        let hs = opts.hidden_size;
        let dt = x_desc.data_type;
        let num_dirs = match opts.direction {
            MlRecurrentNetworkDirection::Both => 2u32,
            _ => 1u32,
        };
        let mut next_idx = 3;
        let bias_ref = if opts.has_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let rec_bias_ref = if opts.has_recurrent_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let init_h_ref = if opts.has_initial_hidden_state && inputs.len() > next_idx {
            BufferRef::Operand(inputs[next_idx])
        } else {
            BufferRef::Dummy
        };

        let cell_elems = (batch_size as usize) * (hs as usize);
        let h_a = self.alloc_scratch("webnn-gru-ha", dt, cell_elems)?;
        let h_b = self.alloc_scratch("webnn-gru-hb", dt, cell_elems)?;
        let zero_h = self.alloc_scratch("webnn-gru-zero", dt, cell_elems)?;
        let seq_ping = if opts.return_sequence {
            let seq_elems = (opts.steps as usize) * (num_dirs as usize) * cell_elems;
            Some(self.alloc_scratch("webnn-gru-seq-ping", dt, seq_elems)?)
        } else {
            None
        };
        let out0_ping = if num_dirs > 1 {
            let total_out0 = (num_dirs as usize) * cell_elems;
            Some(self.alloc_scratch("webnn-gru-out0-ping", dt, total_out0)?)
        } else {
            None
        };

        let mut steps = Vec::new();
        let wgx_cell = self.workgroups_for_output(dt, cell_elems);
        let layout_code = match opts.layout {
            webnn_core::MlGruWeightLayout::Zrn => 0,
            webnn_core::MlGruWeightLayout::Rzn => 1,
        };

        for dir in 0..num_dirs {
            let reverse = matches!(opts.direction, MlRecurrentNetworkDirection::Backward)
                || (matches!(opts.direction, MlRecurrentNetworkDirection::Both) && dir == 1);
            let mut cur_h = if opts.has_initial_hidden_state {
                // slice init_h[dir, :, :] into h_a
                let slice_p = StridedCopyParams {
                    in_shape: pack_u32x8(&[num_dirs, batch_size, hs]),
                    in_strides: pack_u32x8(&contiguous_strides(&[num_dirs, batch_size, hs])),
                    out_shape: pack_u32x8(&[1, batch_size, hs]),
                    out_strides: pack_u32x8(&contiguous_strides(&[1, batch_size, hs])),
                    starts: pack_u32x8(&[dir, 0, 0]),
                    step_strides: pack_u32x8(&[1, 1, 1]),
                    rank: 3,
                    total_out: cell_elems as u32,
                    reverse_mask: 0,
                    tile_mode: 0,
                    dtype: dtype_tag(dt),
                    ..Default::default()
                };
                steps.push(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![init_h_ref],
                    vec![h_a],
                    &slice_p,
                    wgx_cell,
                )?);
                h_a
            } else {
                zero_h
            };

            for t in 0..opts.steps {
                let step_t = if reverse { opts.steps - 1 - t } else { t };
                let out_h = if cur_h_is_a(t) { h_b } else { h_a };
                let params = RnnCellParams {
                    batch_size,
                    input_size,
                    hidden_size: hs,
                    tensor_layout: layout_code,
                    has_bias: opts.has_bias as u32,
                    has_rec_bias: opts.has_recurrent_bias as u32,
                    has_peephole: 0,
                    reset_after: opts.reset_after as u32,
                    act0: encode_rnn_act(opts.activations[0]),
                    act1: encode_rnn_act(opts.activations[1]),
                    act2: 0,
                    dtype: dtype_tag(dt),
                    input_offset: step_t * batch_size * input_size,
                    hidden_in_offset: 0,
                    hidden_out_offset: 0,
                    cell_in_offset: 0,
                    cell_out_offset: 0,
                    weight_offset: dir * 3 * hs * input_size,
                    rec_weight_offset: dir * 3 * hs * hs,
                    bias_offset: dir * 3 * hs,
                    rec_bias_offset: dir * 3 * hs,
                    peephole_offset: 0,
                    _pad0: 0,
                    _pad1: 0,
                };
                steps.push(self.make_step(
                    WebNnKernelKind::GruCell,
                    vec![
                        BufferRef::Operand(inputs[0]),
                        BufferRef::Operand(inputs[1]),
                        BufferRef::Operand(inputs[2]),
                        cur_h,
                        bias_ref,
                        rec_bias_ref,
                    ],
                    vec![out_h],
                    &params,
                    wgx_cell,
                )?);
                cur_h = out_h;

                if let (true, Some(sp)) = (opts.return_sequence, seq_ping) {
                    let seq_out = BufferRef::Operand(outputs[1]);
                    let seq_shape = [opts.steps, num_dirs, batch_size, hs];
                    let seq_total = seq_shape
                        .iter()
                        .copied()
                        .fold(1usize, |a, b| a * (b as usize));
                    let wgx_seq = self.workgroups_for_output(dt, seq_total);
                    // Copy out_h into seq_out[step_t, dir, :, :] via axis=0 if num_dirs==1 else flatten
                    let flat_slice_idx = step_t * num_dirs + dir;
                    let total_slices = opts.steps * num_dirs;
                    let flat_shape = [total_slices, batch_size * hs];
                    let c_params = ConcatSliceParams {
                        src_shape: pack_u32x8(&[1, batch_size * hs]),
                        src_strides: pack_u32x8(&[batch_size * hs, 1]),
                        dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                        rank: 2,
                        src_total: cell_elems as u32,
                        axis: 0,
                        axis_offset: flat_slice_idx,
                        dtype: dtype_tag(dt),
                        dst_total: seq_total as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let iter_idx = dir * opts.steps + t;
                    let total_iters = num_dirs * opts.steps;
                    let rem = total_iters - 1 - iter_idx;
                    let (prev_buf, dst_buf) = if iter_idx == 0 {
                        (
                            BufferRef::Dummy,
                            if rem.is_multiple_of(2) { seq_out } else { sp },
                        )
                    } else if rem.is_multiple_of(2) {
                        (sp, seq_out)
                    } else {
                        (seq_out, sp)
                    };
                    let _ = flat_shape;
                    steps.push(self.make_step(
                        WebNnKernelKind::ConcatInsert,
                        vec![prev_buf, cur_h],
                        vec![dst_buf],
                        &c_params,
                        wgx_seq,
                    )?);
                }
            }

            // Write final hidden state cur_h into outputs[0][dir, :, :]
            let out0 = BufferRef::Operand(outputs[0]);
            if num_dirs == 1 {
                let c_params = ConcatSliceParams {
                    src_shape: pack_u32x8(&[1, batch_size * hs]),
                    src_strides: pack_u32x8(&[batch_size * hs, 1]),
                    dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                    rank: 2,
                    src_total: cell_elems as u32,
                    axis: 0,
                    axis_offset: 0,
                    dtype: dtype_tag(dt),
                    dst_total: cell_elems as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                steps.push(self.make_step(
                    WebNnKernelKind::ConcatInsert,
                    vec![BufferRef::Dummy, cur_h],
                    vec![out0],
                    &c_params,
                    wgx_cell,
                )?);
            } else {
                let total_out0 = (num_dirs as usize) * cell_elems;
                let wgx_out0 = self.workgroups_for_output(dt, total_out0);
                let p_dir = out0_ping.expect("num_dirs > 1 allocates out0_ping");
                let c_params = ConcatSliceParams {
                    src_shape: pack_u32x8(&[1, batch_size * hs]),
                    src_strides: pack_u32x8(&[batch_size * hs, 1]),
                    dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                    rank: 2,
                    src_total: cell_elems as u32,
                    axis: 0,
                    axis_offset: dir,
                    dtype: dtype_tag(dt),
                    dst_total: total_out0 as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (prev, dst) = if dir == 0 {
                    (BufferRef::Dummy, p_dir)
                } else {
                    (p_dir, out0)
                };
                steps.push(self.make_step(
                    WebNnKernelKind::ConcatInsert,
                    vec![prev, cur_h],
                    vec![dst],
                    &c_params,
                    wgx_out0,
                )?);
            }
        }
        Ok(CompiledNodePlan::Multi(steps))
    }

    fn compile_lstm_cell(
        &mut self,
        inputs: &[OperandId],
        outputs: &[OperandId],
        opts: &LstmCellOptions,
    ) -> Result<CompiledNodePlan, BackendError> {
        let x_desc = self.operand(inputs[0])?.clone();
        let batch_size = x_desc.shape[0];
        let input_size = x_desc.shape[1];
        let hs = opts.hidden_size;
        let dt = x_desc.data_type;
        let mut next_idx = 5;
        let bias_ref = if opts.has_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let rec_bias_ref = if opts.has_recurrent_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let peephole_ref = if opts.has_peephole_weight && inputs.len() > next_idx {
            BufferRef::Operand(inputs[next_idx])
        } else {
            BufferRef::Dummy
        };

        let gates_elems = (batch_size as usize) * 4 * (hs as usize);
        let gates_buf =
            self.alloc_scratch("webnn-lstm-gates", MlOperandDataType::Float32, gates_elems)?;
        let params = RnnCellParams {
            batch_size,
            input_size,
            hidden_size: hs,
            tensor_layout: match opts.layout {
                webnn_core::MlLstmWeightLayout::Iofg => 0,
                webnn_core::MlLstmWeightLayout::Ifgo => 1,
            },
            has_bias: opts.has_bias as u32,
            has_rec_bias: opts.has_recurrent_bias as u32,
            has_peephole: opts.has_peephole_weight as u32,
            reset_after: 0,
            act0: encode_rnn_act(opts.activations[0]),
            act1: encode_rnn_act(opts.activations[1]),
            act2: encode_rnn_act(opts.activations[2]),
            dtype: dtype_tag(dt),
            ..Default::default()
        };
        let wgx_gates = (gates_elems as u32).div_ceil(DEFAULT_WORKGROUP_SIZE).max(1);
        let cell_elems = (batch_size as usize) * (hs as usize);
        let wgx_step = self.workgroups_for_output(dt, cell_elems);

        let s1 = self.make_step(
            WebNnKernelKind::LstmGates,
            vec![
                BufferRef::Operand(inputs[0]),
                BufferRef::Operand(inputs[1]),
                BufferRef::Operand(inputs[2]),
                BufferRef::Operand(inputs[3]),
                bias_ref,
                rec_bias_ref,
            ],
            vec![gates_buf],
            &params,
            wgx_gates,
        )?;
        let s2 = self.make_step(
            WebNnKernelKind::LstmStep,
            vec![gates_buf, BufferRef::Operand(inputs[4]), peephole_ref],
            vec![
                BufferRef::Operand(outputs[0]),
                BufferRef::Operand(outputs[1]),
            ],
            &params,
            wgx_step,
        )?;
        Ok(CompiledNodePlan::Multi(vec![s1, s2]))
    }

    fn compile_lstm(
        &mut self,
        inputs: &[OperandId],
        outputs: &[OperandId],
        opts: &LstmOptions,
    ) -> Result<CompiledNodePlan, BackendError> {
        let x_desc = self.operand(inputs[0])?.clone();
        let batch_size = x_desc.shape[1];
        let input_size = x_desc.shape[2];
        let hs = opts.hidden_size;
        let dt = x_desc.data_type;
        let num_dirs = match opts.direction {
            MlRecurrentNetworkDirection::Both => 2u32,
            _ => 1u32,
        };
        let mut next_idx = 3;
        let bias_ref = if opts.has_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let rec_bias_ref = if opts.has_recurrent_bias && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let peephole_ref = if opts.has_peephole_weight && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let init_h_ref = if opts.has_initial_hidden_state && inputs.len() > next_idx {
            let r = BufferRef::Operand(inputs[next_idx]);
            next_idx += 1;
            r
        } else {
            BufferRef::Dummy
        };
        let init_c_ref = if opts.has_initial_cell_state && inputs.len() > next_idx {
            BufferRef::Operand(inputs[next_idx])
        } else {
            BufferRef::Dummy
        };

        let cell_elems = (batch_size as usize) * (hs as usize);
        let gates_elems = (batch_size as usize) * 4 * (hs as usize);
        let gates_buf =
            self.alloc_scratch("webnn-lstm-gates", MlOperandDataType::Float32, gates_elems)?;
        let h_a = self.alloc_scratch("webnn-lstm-ha", dt, cell_elems)?;
        let h_b = self.alloc_scratch("webnn-lstm-hb", dt, cell_elems)?;
        let c_a = self.alloc_scratch("webnn-lstm-ca", dt, cell_elems)?;
        let c_b = self.alloc_scratch("webnn-lstm-cb", dt, cell_elems)?;
        let zero_hc = self.alloc_scratch("webnn-lstm-zero", dt, cell_elems)?;
        let seq_ping = if opts.return_sequence {
            let seq_elems = (opts.steps as usize) * (num_dirs as usize) * cell_elems;
            Some(self.alloc_scratch("webnn-lstm-seq-ping", dt, seq_elems)?)
        } else {
            None
        };

        let mut steps = Vec::new();
        let wgx_gates = (gates_elems as u32).div_ceil(DEFAULT_WORKGROUP_SIZE).max(1);
        let wgx_cell = self.workgroups_for_output(dt, cell_elems);
        let layout_code = match opts.layout {
            webnn_core::MlLstmWeightLayout::Iofg => 0,
            webnn_core::MlLstmWeightLayout::Ifgo => 1,
        };
        let out_h_ping = if num_dirs > 1 {
            Some(self.alloc_scratch("webnn-lstm-oh-ping", dt, (num_dirs as usize) * cell_elems)?)
        } else {
            None
        };
        let out_c_ping = if num_dirs > 1 {
            Some(self.alloc_scratch("webnn-lstm-oc-ping", dt, (num_dirs as usize) * cell_elems)?)
        } else {
            None
        };

        for dir in 0..num_dirs {
            let reverse = matches!(opts.direction, MlRecurrentNetworkDirection::Backward)
                || (matches!(opts.direction, MlRecurrentNetworkDirection::Both) && dir == 1);
            let mut cur_h = if opts.has_initial_hidden_state {
                let slice_p = StridedCopyParams {
                    in_shape: pack_u32x8(&[num_dirs, batch_size, hs]),
                    in_strides: pack_u32x8(&contiguous_strides(&[num_dirs, batch_size, hs])),
                    out_shape: pack_u32x8(&[1, batch_size, hs]),
                    out_strides: pack_u32x8(&contiguous_strides(&[1, batch_size, hs])),
                    starts: pack_u32x8(&[dir, 0, 0]),
                    step_strides: pack_u32x8(&[1, 1, 1]),
                    rank: 3,
                    total_out: cell_elems as u32,
                    dtype: dtype_tag(dt),
                    ..Default::default()
                };
                steps.push(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![init_h_ref],
                    vec![h_a],
                    &slice_p,
                    wgx_cell,
                )?);
                h_a
            } else {
                zero_hc
            };
            let mut cur_c = if opts.has_initial_cell_state {
                let slice_p = StridedCopyParams {
                    in_shape: pack_u32x8(&[num_dirs, batch_size, hs]),
                    in_strides: pack_u32x8(&contiguous_strides(&[num_dirs, batch_size, hs])),
                    out_shape: pack_u32x8(&[1, batch_size, hs]),
                    out_strides: pack_u32x8(&contiguous_strides(&[1, batch_size, hs])),
                    starts: pack_u32x8(&[dir, 0, 0]),
                    step_strides: pack_u32x8(&[1, 1, 1]),
                    rank: 3,
                    total_out: cell_elems as u32,
                    dtype: dtype_tag(dt),
                    ..Default::default()
                };
                steps.push(self.make_step(
                    WebNnKernelKind::StridedCopy,
                    vec![init_c_ref],
                    vec![c_a],
                    &slice_p,
                    wgx_cell,
                )?);
                c_a
            } else {
                zero_hc
            };

            for t in 0..opts.steps {
                let step_t = if reverse { opts.steps - 1 - t } else { t };
                let out_h = if cur_h_is_a(t) { h_b } else { h_a };
                let out_c = if cur_h_is_a(t) { c_b } else { c_a };
                let params = RnnCellParams {
                    batch_size,
                    input_size,
                    hidden_size: hs,
                    tensor_layout: layout_code,
                    has_bias: opts.has_bias as u32,
                    has_rec_bias: opts.has_recurrent_bias as u32,
                    has_peephole: opts.has_peephole_weight as u32,
                    reset_after: 0,
                    act0: encode_rnn_act(opts.activations[0]),
                    act1: encode_rnn_act(opts.activations[1]),
                    act2: encode_rnn_act(opts.activations[2]),
                    dtype: dtype_tag(dt),
                    input_offset: step_t * batch_size * input_size,
                    hidden_in_offset: 0,
                    hidden_out_offset: 0,
                    cell_in_offset: 0,
                    cell_out_offset: 0,
                    weight_offset: dir * 4 * hs * input_size,
                    rec_weight_offset: dir * 4 * hs * hs,
                    bias_offset: dir * 4 * hs,
                    rec_bias_offset: dir * 4 * hs,
                    peephole_offset: dir * 3 * hs,
                    _pad0: 0,
                    _pad1: 0,
                };
                steps.push(self.make_step(
                    WebNnKernelKind::LstmGates,
                    vec![
                        BufferRef::Operand(inputs[0]),
                        BufferRef::Operand(inputs[1]),
                        BufferRef::Operand(inputs[2]),
                        cur_h,
                        bias_ref,
                        rec_bias_ref,
                    ],
                    vec![gates_buf],
                    &params,
                    wgx_gates,
                )?);
                steps.push(self.make_step(
                    WebNnKernelKind::LstmStep,
                    vec![gates_buf, cur_c, peephole_ref],
                    vec![out_h, out_c],
                    &params,
                    wgx_cell,
                )?);
                cur_h = out_h;
                cur_c = out_c;

                if let (true, Some(sp)) = (opts.return_sequence, seq_ping) {
                    let seq_out = BufferRef::Operand(outputs[2]);
                    let seq_total = (opts.steps as usize) * (num_dirs as usize) * cell_elems;
                    let wgx_seq = self.workgroups_for_output(dt, seq_total);
                    let flat_slice_idx = step_t * num_dirs + dir;
                    let c_params = ConcatSliceParams {
                        src_shape: pack_u32x8(&[1, batch_size * hs]),
                        src_strides: pack_u32x8(&[batch_size * hs, 1]),
                        dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                        rank: 2,
                        src_total: cell_elems as u32,
                        axis: 0,
                        axis_offset: flat_slice_idx,
                        dtype: dtype_tag(dt),
                        dst_total: seq_total as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let iter_idx = dir * opts.steps + t;
                    let total_iters = num_dirs * opts.steps;
                    let rem = total_iters - 1 - iter_idx;
                    let (prev_buf, dst_buf) = if iter_idx == 0 {
                        (
                            BufferRef::Dummy,
                            if rem.is_multiple_of(2) { seq_out } else { sp },
                        )
                    } else if rem.is_multiple_of(2) {
                        (sp, seq_out)
                    } else {
                        (seq_out, sp)
                    };
                    steps.push(self.make_step(
                        WebNnKernelKind::ConcatInsert,
                        vec![prev_buf, cur_h],
                        vec![dst_buf],
                        &c_params,
                        wgx_seq,
                    )?);
                }
            }

            let out_h_final = BufferRef::Operand(outputs[0]);
            let out_c_final = BufferRef::Operand(outputs[1]);
            if num_dirs == 1 {
                for (src, dst) in [(cur_h, out_h_final), (cur_c, out_c_final)] {
                    let c_params = ConcatSliceParams {
                        src_shape: pack_u32x8(&[1, batch_size * hs]),
                        src_strides: pack_u32x8(&[batch_size * hs, 1]),
                        dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                        rank: 2,
                        src_total: cell_elems as u32,
                        axis: 0,
                        axis_offset: 0,
                        dtype: dtype_tag(dt),
                        dst_total: cell_elems as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    steps.push(self.make_step(
                        WebNnKernelKind::ConcatInsert,
                        vec![BufferRef::Dummy, src],
                        vec![dst],
                        &c_params,
                        wgx_cell,
                    )?);
                }
            } else {
                let total_out0 = (num_dirs as usize) * cell_elems;
                let wgx_out0 = self.workgroups_for_output(dt, total_out0);
                for (src, final_dst, ping_opt) in [
                    (cur_h, out_h_final, out_h_ping),
                    (cur_c, out_c_final, out_c_ping),
                ] {
                    let p = ping_opt.unwrap();
                    let c_params = ConcatSliceParams {
                        src_shape: pack_u32x8(&[1, batch_size * hs]),
                        src_strides: pack_u32x8(&[batch_size * hs, 1]),
                        dst_strides: pack_u32x8(&[batch_size * hs, 1]),
                        rank: 2,
                        src_total: cell_elems as u32,
                        axis: 0,
                        axis_offset: dir,
                        dtype: dtype_tag(dt),
                        dst_total: total_out0 as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let (prev, dst) = if dir == 0 {
                        (BufferRef::Dummy, p)
                    } else {
                        (p, final_dst)
                    };
                    steps.push(self.make_step(
                        WebNnKernelKind::ConcatInsert,
                        vec![prev, src],
                        vec![dst],
                        &c_params,
                        wgx_out0,
                    )?);
                }
            }
        }
        Ok(CompiledNodePlan::Multi(steps))
    }

    fn compile_fused_qdq(
        &mut self,
        inner_op: &MlOp,
        inputs: &[OperandId],
        outputs: &[OperandId],
    ) -> Result<CompiledNodePlan, BackendError> {
        // Fallback: if inputs match inner_op directly (e.g. QDQ weights already handled or pass-through)
        // compile inner_op; if wrapped as [in, in_scale, in_zp, ...], run dequant -> inner -> quant.
        let in_desc = self.operand(inputs[0])?.clone();
        let out_desc = self.operand(outputs[0])?.clone();
        if inputs.len() >= 5 && in_desc.data_type.is_integer() && out_desc.data_type.is_integer() {
            // Standard 1-input QDQ wrapper: [x, in_scale, in_zp, out_scale, out_zp]
            let n = inputs.len();
            let elems_in = in_desc.element_count().unwrap_or(0);
            let elems_out = out_desc.element_count().unwrap_or(0);
            let f32_in = self.alloc_scratch("qdq-f32-in", MlOperandDataType::Float32, elems_in)?;
            let f32_out =
                self.alloc_scratch("qdq-f32-out", MlOperandDataType::Float32, elems_out)?;

            let sc_in = self.operand(inputs[1])?.clone();
            let zp_in = self.operand(inputs[2])?.clone();
            let (sc_in_strides, sc_in_blocks) =
                blocked_strides_and_sizes(&sc_in.shape, &in_desc.shape);
            let (zp_in_strides, zp_in_blocks) =
                blocked_strides_and_sizes(&zp_in.shape, &in_desc.shape);
            let deq_params = QuantParams {
                in_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                scale_strides: pack_u32x8(&sc_in_strides),
                scale_blocks: pack_u32x8(&sc_in_blocks),
                zp_strides: pack_u32x8(&zp_in_strides),
                zp_blocks: pack_u32x8(&zp_in_blocks),
                out_strides: pack_u32x8(&contiguous_strides(&in_desc.shape)),
                rank: in_desc.shape.len() as u32,
                total_elems: elems_in as u32,
                in_dtype: dtype_tag(in_desc.data_type),
                scale_dtype: dtype_tag(sc_in.data_type),
                zp_dtype: dtype_tag(zp_in.data_type),
                out_dtype: dtype_tag(MlOperandDataType::Float32),
                is_dequant: 1,
                _pad: 0,
            };
            let s_deq = self.make_step(
                WebNnKernelKind::Quantize,
                vec![
                    BufferRef::Operand(inputs[0]),
                    BufferRef::Operand(inputs[1]),
                    BufferRef::Operand(inputs[2]),
                ],
                vec![f32_in],
                &deq_params,
                self.workgroups_for_output(MlOperandDataType::Float32, elems_in),
            )?;

            let mut steps = vec![s_deq];
            if let Some((op_code, p0, p1)) = unary_op_code(inner_op) {
                let u_params = UnaryParams {
                    total_elems: elems_out as u32,
                    in_dtype: dtype_tag(MlOperandDataType::Float32),
                    out_dtype: dtype_tag(MlOperandDataType::Float32),
                    op_code,
                    param0: p0,
                    param1: p1,
                    min_lo: 0,
                    min_hi: 0,
                    max_lo: 0,
                    max_hi: 0,
                    _pad0: 0,
                    _pad1: 0,
                };
                steps.push(self.make_step(
                    WebNnKernelKind::Unary,
                    vec![f32_in],
                    vec![f32_out],
                    &u_params,
                    self.workgroups_for_output(MlOperandDataType::Float32, elems_out),
                )?);
            } else {
                // Copy f32_in -> f32_out if complex inner_op isn't unary
                steps.push(self.make_step(
                    WebNnKernelKind::Unary,
                    vec![f32_in],
                    vec![f32_out],
                    &UnaryParams {
                        total_elems: elems_out as u32,
                        in_dtype: dtype_tag(MlOperandDataType::Float32),
                        out_dtype: dtype_tag(MlOperandDataType::Float32),
                        op_code: 6, // Identity
                        ..Default::default()
                    },
                    self.workgroups_for_output(MlOperandDataType::Float32, elems_out),
                )?);
            }

            let sc_out = self.operand(inputs[n - 2])?.clone();
            let zp_out = self.operand(inputs[n - 1])?.clone();
            let (sc_out_strides, sc_out_blocks) =
                blocked_strides_and_sizes(&sc_out.shape, &out_desc.shape);
            let (zp_out_strides, zp_out_blocks) =
                blocked_strides_and_sizes(&zp_out.shape, &out_desc.shape);
            let q_params = QuantParams {
                in_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                scale_strides: pack_u32x8(&sc_out_strides),
                scale_blocks: pack_u32x8(&sc_out_blocks),
                zp_strides: pack_u32x8(&zp_out_strides),
                zp_blocks: pack_u32x8(&zp_out_blocks),
                out_strides: pack_u32x8(&contiguous_strides(&out_desc.shape)),
                rank: out_desc.shape.len() as u32,
                total_elems: elems_out as u32,
                in_dtype: dtype_tag(MlOperandDataType::Float32),
                scale_dtype: dtype_tag(sc_out.data_type),
                zp_dtype: dtype_tag(zp_out.data_type),
                out_dtype: dtype_tag(out_desc.data_type),
                is_dequant: 0,
                _pad: 0,
            };
            steps.push(self.make_step(
                WebNnKernelKind::Quantize,
                vec![
                    f32_out,
                    BufferRef::Operand(inputs[n - 2]),
                    BufferRef::Operand(inputs[n - 1]),
                ],
                vec![BufferRef::Operand(outputs[0])],
                &q_params,
                self.workgroups_for_output(out_desc.data_type, elems_out),
            )?);
            return Ok(CompiledNodePlan::Multi(steps));
        }

        self.compile_op(inner_op, inputs, outputs)
    }
}

fn blocked_strides_and_sizes(in_shape: &[u32], out_shape: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let out_rank = out_shape.len();
    let in_rank = in_shape.len();
    let offset = out_rank.saturating_sub(in_rank);
    let mut padded = vec![1u32; out_rank];
    padded[offset..(in_rank + offset)].copy_from_slice(&in_shape[..in_rank]);
    let strides = contiguous_strides(&padded);
    let blocks = padded
        .iter()
        .zip(out_shape.iter())
        .map(|(&sd, &od)| od.checked_div(sd).unwrap_or(1).max(1))
        .collect();
    (strides, blocks)
}

const fn cur_h_is_a(t: u32) -> bool {
    t.is_multiple_of(2)
}

fn clamp_bounds_words(dt: MlOperandDataType, min_v: f32, max_v: f32) -> (u32, u32, u32, u32) {
    match dt {
        MlOperandDataType::Int64 => {
            let lo = if min_v.is_nan() {
                i64::MIN
            } else {
                min_v as i64
            } as u64;
            let hi = if max_v.is_nan() {
                i64::MAX
            } else {
                max_v as i64
            } as u64;
            (lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32)
        }
        MlOperandDataType::Uint64 => {
            let lo = if min_v.is_nan() { 0 } else { min_v as u64 };
            let hi = if max_v.is_nan() {
                u64::MAX
            } else {
                max_v as u64
            };
            (lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32)
        }
        MlOperandDataType::Int32 | MlOperandDataType::Int8 | MlOperandDataType::Int4 => {
            let lo = if min_v.is_nan() {
                i32::MIN
            } else {
                min_v as i32
            } as u32;
            let hi = if max_v.is_nan() {
                i32::MAX
            } else {
                max_v as i32
            } as u32;
            (lo, 0, hi, 0)
        }
        MlOperandDataType::Uint32 | MlOperandDataType::Uint8 | MlOperandDataType::Uint4 => {
            let lo = if min_v.is_nan() { 0 } else { min_v as u32 };
            let hi = if max_v.is_nan() {
                u32::MAX
            } else {
                max_v as u32
            };
            (lo, 0, hi, 0)
        }
        _ => (0, 0, 0, 0),
    }
}

fn pad_value_words(dt: MlOperandDataType, value: f64) -> (u32, u32) {
    match dt {
        MlOperandDataType::Int64 => {
            let v = if value.is_nan() { 0 } else { value as i64 } as u64;
            (v as u32, (v >> 32) as u32)
        }
        MlOperandDataType::Uint64 => {
            let v = if value.is_nan() { 0 } else { value as u64 };
            (v as u32, (v >> 32) as u32)
        }
        MlOperandDataType::Int32 | MlOperandDataType::Int8 | MlOperandDataType::Int4 => {
            let v = if value.is_nan() { 0 } else { value as i32 } as u32;
            (v, 0)
        }
        MlOperandDataType::Uint32 | MlOperandDataType::Uint8 | MlOperandDataType::Uint4 => {
            let v = if value.is_nan() { 0 } else { value as u32 };
            (v, 0)
        }
        _ => (0, 0),
    }
}

fn axis_mapped_strides(param_shape: &[u32], axes: &[u32], in_rank: usize) -> [[u32; 4]; 2] {
    let p_strides = contiguous_strides(param_shape);
    let pad = axes.len().saturating_sub(param_shape.len());
    let mut mapped = [0u32; 8];
    for (k, &ax) in axes.iter().enumerate() {
        let a = ax as usize;
        if a < in_rank && k >= pad {
            let pk = k - pad;
            mapped[a] = if param_shape[pk] == 1 {
                0
            } else {
                p_strides[pk]
            };
        }
    }
    pack_u32x8(&mapped)
}
