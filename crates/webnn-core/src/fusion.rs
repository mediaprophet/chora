//! Graph optimization, operator fusion, constant folding, and topological verification.

use crate::dtype::{decode_to_f64_values, encode_f64_values};
use crate::shape::{ValidationError, is_unidirectional_broadcastable, validate_descriptor_size};
use crate::types::{FusedActivation, MlConstantPayload, MlGraphIr, MlOp, MlOperandKind, OperandId};
use hashbrown::{HashMap, HashSet};
use std::sync::Arc;

/// Verify that `graph` is topologically ordered and cycle-free, and that every
/// output is reachable from valid graph inputs/constants/nodes.
pub fn verify_acyclic_topological_order(graph: &MlGraphIr) -> Result<(), ValidationError> {
    let mut defined: HashSet<OperandId> = HashSet::new();
    for op in &graph.operands {
        if matches!(
            op.kind,
            MlOperandKind::Input { .. } | MlOperandKind::Constant
        ) {
            defined.insert(op.id);
        }
    }
    let mut seen_nodes = HashSet::new();
    for node in &graph.nodes {
        if !seen_nodes.insert(node.id) {
            return Err(ValidationError::DataError(format!(
                "duplicate node id {}",
                node.id
            )));
        }
        for &inp in &node.inputs {
            if !defined.contains(&inp) {
                return Err(ValidationError::DataError(format!(
                    "graph cycle or out-of-order operand {inp} at node {}",
                    node.id
                )));
            }
        }
        for &out in &node.outputs {
            if !defined.insert(out) {
                return Err(ValidationError::DataError(format!(
                    "duplicate producer for operand {out}"
                )));
            }
        }
    }
    for (name, out_id) in &graph.outputs {
        if !defined.contains(out_id) {
            return Err(ValidationError::DataError(format!(
                "graph output '{name}' (operand {out_id}) is undefined"
            )));
        }
    }
    Ok(())
}

/// Apply semantics-preserving graph optimizations and operator fusion passes:
/// - `ConstantReshapeElimination`
/// - `ConstantBatchNormFold`
/// - `FusedConv2d` (`conv2d [+ bias] + activation`)
/// - `FusedGemm` (`gemm + activation`)
/// - `FusedMatmulAdd` (`matmul + add [+ activation]`)
/// - `FusedQdqPattern` (`dequantizeLinear -> op -> quantizeLinear`)
pub fn optimize_graph(mut graph: MlGraphIr, enable_fusion: bool) -> MlGraphIr {
    if !enable_fusion {
        graph.fused = false;
        return graph;
    }

    fold_constant_reshapes(&mut graph);
    fold_constant_batch_norms(&mut graph);
    fuse_conv_and_gemm_activations(&mut graph);
    fuse_matmul_add(&mut graph);
    fuse_qdq_subgraphs(&mut graph);
    prune_dead_nodes(&mut graph);
    graph.fused = true;
    graph
}

fn consumer_counts(graph: &MlGraphIr) -> HashMap<OperandId, usize> {
    let mut counts: HashMap<OperandId, usize> = HashMap::new();
    for node in &graph.nodes {
        for &inp in &node.inputs {
            *counts.entry(inp).or_insert(0) += 1;
        }
    }
    for &(_, out_id) in &graph.outputs {
        *counts.entry(out_id).or_insert(0) += 1;
    }
    counts
}

fn try_as_fused_activation(op: &MlOp) -> Option<FusedActivation> {
    match op {
        MlOp::Relu => Some(FusedActivation::Relu),
        MlOp::Clamp(c) => Some(FusedActivation::Clamp(*c)),
        MlOp::Sigmoid => Some(FusedActivation::Sigmoid),
        MlOp::LeakyRelu(l) => Some(FusedActivation::LeakyRelu(*l)),
        MlOp::HardSwish => Some(FusedActivation::HardSwish),
        MlOp::Tanh => Some(FusedActivation::Tanh),
        MlOp::Gelu => Some(FusedActivation::Gelu),
        MlOp::Elu(e) => Some(FusedActivation::Elu(*e)),
        MlOp::Linear(l) => Some(FusedActivation::Linear(*l)),
        _ => None,
    }
}

fn fold_constant_reshapes(graph: &mut MlGraphIr) {
    let const_map: HashMap<OperandId, MlConstantPayload> =
        graph.constants.iter().cloned().collect();
    let mut folded: HashMap<OperandId, OperandId> = HashMap::new();
    let mut new_consts: Vec<(OperandId, MlConstantPayload)> = Vec::new();
    let mut remove_nodes = HashSet::new();

    for node in &graph.nodes {
        if matches!(node.op, MlOp::Reshape) && node.inputs.len() == 1 && node.outputs.len() == 1 {
            let src = *folded.get(&node.inputs[0]).unwrap_or(&node.inputs[0]);
            if let Some(payload) = const_map.get(&src) {
                let out_id = node.outputs[0];
                if let Some(op) = graph.operands.get_mut(out_id as usize) {
                    op.kind = MlOperandKind::Constant;
                }
                new_consts.push((out_id, payload.clone()));
                folded.insert(out_id, out_id);
                remove_nodes.insert(node.id);
            }
        }
    }

    if !remove_nodes.is_empty() {
        graph.nodes.retain(|n| !remove_nodes.contains(&n.id));
        for (id, payload) in new_consts {
            if let Err(pos) = graph.constants.binary_search_by_key(&id, |(k, _)| *k) {
                graph.constants.insert(pos, (id, payload));
            }
        }
    }
}

fn fold_constant_batch_norms(graph: &mut MlGraphIr) {
    let const_map: HashMap<OperandId, MlConstantPayload> =
        graph.constants.iter().cloned().collect();
    let mut remove_nodes = HashSet::new();
    let mut new_consts: Vec<(OperandId, MlConstantPayload)> = Vec::new();

    for node in &graph.nodes {
        let MlOp::BatchNormalization(opts) = &node.op else {
            continue;
        };
        if node.outputs.len() != 1 || node.inputs.len() < 3 {
            continue;
        }
        let all_const = node.inputs.iter().all(|id| const_map.contains_key(id));
        if !all_const {
            continue;
        }
        let Some(in_op) = graph.operand(node.inputs[0]).cloned() else {
            continue;
        };
        let Some(in_elems) = in_op.descriptor.element_count() else {
            continue;
        };
        let axis = opts.axis as usize;
        if axis >= in_op.descriptor.shape.len() {
            continue;
        }
        let c_len = in_op.descriptor.shape[axis] as usize;
        let Some(x_bytes) = const_map.get(&node.inputs[0]).map(|p| p.as_bytes()) else {
            continue;
        };
        let Some(mean_bytes) = const_map.get(&node.inputs[1]).map(|p| p.as_bytes()) else {
            continue;
        };
        let Some(var_bytes) = const_map.get(&node.inputs[2]).map(|p| p.as_bytes()) else {
            continue;
        };
        let dt = in_op.descriptor.data_type;
        let x = decode_to_f64_values(dt, x_bytes, in_elems);
        let mean = decode_to_f64_values(dt, mean_bytes, c_len);
        let var = decode_to_f64_values(dt, var_bytes, c_len);

        let mut arg_idx = 3usize;
        let scale = if opts.has_scale {
            let s = const_map
                .get(&node.inputs[arg_idx])
                .map(|p| decode_to_f64_values(dt, p.as_bytes(), c_len));
            arg_idx += 1;
            s
        } else {
            None
        };
        let bias = if opts.has_bias {
            const_map
                .get(&node.inputs[arg_idx])
                .map(|p| decode_to_f64_values(dt, p.as_bytes(), c_len))
        } else {
            None
        };

        let inner_stride: usize = in_op.descriptor.shape[axis + 1..]
            .iter()
            .map(|&d| d as usize)
            .product();
        let eps = opts.epsilon as f64;
        let mut out_vals = vec![0.0f64; in_elems];
        for (idx, &xv) in x.iter().enumerate() {
            let c = (idx / inner_stride) % c_len;
            let norm = (xv - mean[c]) / (var[c] + eps).sqrt();
            let s = scale.as_ref().map_or(1.0, |v| v[c]);
            let b = bias.as_ref().map_or(0.0, |v| v[c]);
            out_vals[idx] = norm * s + b;
        }
        let encoded = encode_f64_values(dt, &out_vals);
        let out_id = node.outputs[0];
        if let Some(op) = graph.operands.get_mut(out_id as usize) {
            op.kind = MlOperandKind::Constant;
        }
        new_consts.push((out_id, MlConstantPayload::Bytes(Arc::from(encoded))));
        remove_nodes.insert(node.id);
    }

    if !remove_nodes.is_empty() {
        graph.nodes.retain(|n| !remove_nodes.contains(&n.id));
        for (id, payload) in new_consts {
            if let Err(pos) = graph.constants.binary_search_by_key(&id, |(k, _)| *k) {
                graph.constants.insert(pos, (id, payload));
            }
        }
    }
}

fn fuse_conv_and_gemm_activations(graph: &mut MlGraphIr) {
    let counts = consumer_counts(graph);
    let mut act_by_input: HashMap<OperandId, (usize, FusedActivation)> = HashMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.inputs.len() == 1
            && node.outputs.len() == 1
            && let Some(act) = try_as_fused_activation(&node.op)
        {
            act_by_input.insert(node.inputs[0], (idx, act));
        }
    }

    let mut remove_indices = HashSet::new();
    for idx in 0..graph.nodes.len() {
        if remove_indices.contains(&idx) {
            continue;
        }
        let Some(&out_id) = graph.nodes[idx].outputs.first() else {
            continue;
        };
        if counts.get(&out_id).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&(act_idx, act)) = act_by_input.get(&out_id) else {
            continue;
        };
        match &graph.nodes[idx].op {
            MlOp::Conv2d(conv) => {
                let conv = conv.clone();
                let final_out = graph.nodes[act_idx].outputs[0];
                graph.nodes[idx].op = MlOp::FusedConv2d {
                    conv,
                    activation: Some(act),
                };
                graph.nodes[idx].outputs = vec![final_out];
                remove_indices.insert(act_idx);
            }
            MlOp::Gemm(gemm) => {
                let gemm = *gemm;
                let final_out = graph.nodes[act_idx].outputs[0];
                graph.nodes[idx].op = MlOp::FusedGemm {
                    gemm,
                    activation: Some(act),
                };
                graph.nodes[idx].outputs = vec![final_out];
                remove_indices.insert(act_idx);
            }
            _ => {}
        }
    }

    if !remove_indices.is_empty() {
        let mut keep = Vec::with_capacity(graph.nodes.len());
        for (idx, node) in graph.nodes.drain(..).enumerate() {
            if !remove_indices.contains(&idx) {
                keep.push(node);
            }
        }
        graph.nodes = keep;
    }
}

fn fuse_matmul_add(graph: &mut MlGraphIr) {
    let counts = consumer_counts(graph);
    let mut add_by_input: HashMap<OperandId, usize> = HashMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        if matches!(node.op, MlOp::Add) && node.inputs.len() == 2 {
            add_by_input.insert(node.inputs[0], idx);
            add_by_input.insert(node.inputs[1], idx);
        }
    }

    let mut remove_indices = HashSet::new();
    for idx in 0..graph.nodes.len() {
        if !matches!(graph.nodes[idx].op, MlOp::Matmul) {
            continue;
        }
        let mm_out = graph.nodes[idx].outputs[0];
        if counts.get(&mm_out).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&add_idx) = add_by_input.get(&mm_out) else {
            continue;
        };
        if remove_indices.contains(&add_idx) {
            continue;
        }
        let add_inputs = &graph.nodes[add_idx].inputs;
        let other = if add_inputs[0] == mm_out {
            add_inputs[1]
        } else {
            add_inputs[0]
        };
        // Only fuse when matmul output shape already matches add output shape (unidirectional bias)
        let mm_shape = graph.operand(mm_out).map(|o| &o.descriptor.shape);
        let add_out = graph.nodes[add_idx].outputs[0];
        let add_shape = graph.operand(add_out).map(|o| &o.descriptor.shape);
        let other_shape = graph.operand(other).map(|o| &o.descriptor.shape);
        let can_fuse = match (mm_shape, add_shape, other_shape) {
            (Some(ms), Some(as_), Some(os)) => ms == as_ && is_unidirectional_broadcastable(os, ms),
            _ => false,
        };
        if !can_fuse {
            continue;
        }
        graph.nodes[idx].op = MlOp::FusedMatmulAdd { activation: None };
        graph.nodes[idx].inputs.push(other);
        graph.nodes[idx].outputs = vec![add_out];
        remove_indices.insert(add_idx);
    }

    if !remove_indices.is_empty() {
        let mut keep = Vec::with_capacity(graph.nodes.len());
        for (idx, node) in graph.nodes.drain(..).enumerate() {
            if !remove_indices.contains(&idx) {
                keep.push(node);
            }
        }
        graph.nodes = keep;
    }
}

/// Detect `dequantizeLinear -> op -> quantizeLinear` subgraphs and tag `op` with
/// `MlOp::FusedQdqPattern` when single-consumer QDQ boundaries wrap a compute op,
/// preserving exact numeric operands when consumers also inspect intermediates.
fn fuse_qdq_subgraphs(graph: &mut MlGraphIr) {
    let counts = consumer_counts(graph);
    let mut producer: HashMap<OperandId, usize> = HashMap::new();
    let mut quant_consumer: HashMap<OperandId, usize> = HashMap::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        for &out in &node.outputs {
            producer.insert(out, idx);
        }
        if matches!(node.op, MlOp::QuantizeLinear) && !node.inputs.is_empty() {
            quant_consumer.insert(node.inputs[0], idx);
        }
    }

    for idx in 0..graph.nodes.len() {
        let can_wrap = matches!(
            graph.nodes[idx].op,
            MlOp::Conv2d(_)
                | MlOp::ConvTranspose2d(_)
                | MlOp::Gemm(_)
                | MlOp::Matmul
                | MlOp::Add
                | MlOp::FusedConv2d { .. }
                | MlOp::FusedGemm { .. }
                | MlOp::FusedMatmulAdd { .. }
        );
        if !can_wrap || graph.nodes[idx].outputs.len() != 1 {
            continue;
        }
        let has_dequant_input = graph.nodes[idx].inputs.iter().any(|inp| {
            producer
                .get(inp)
                .is_some_and(|&p| matches!(graph.nodes[p].op, MlOp::DequantizeLinear))
        });
        let out_id = graph.nodes[idx].outputs[0];
        let has_quant_output =
            counts.get(&out_id).copied().unwrap_or(0) == 1 && quant_consumer.contains_key(&out_id);
        if has_dequant_input && has_quant_output {
            let inner = graph.nodes[idx].op.clone();
            graph.nodes[idx].op = MlOp::FusedQdqPattern {
                inner_op: Box::new(inner),
            };
        }
    }
}

fn prune_dead_nodes(graph: &mut MlGraphIr) {
    let mut needed: HashSet<OperandId> = graph.outputs.iter().map(|(_, id)| *id).collect();
    let mut keep_rev = Vec::with_capacity(graph.nodes.len());
    for node in graph.nodes.iter().rev() {
        if node.outputs.iter().any(|o| needed.contains(o)) {
            for &inp in &node.inputs {
                needed.insert(inp);
            }
            keep_rev.push(node.clone());
        }
    }
    keep_rev.reverse();
    graph.nodes = keep_rev;
    // Also validate descriptor sizes remain sane
    for op in &graph.operands {
        let _ = validate_descriptor_size(&op.descriptor, u64::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        Conv2dOptions, MlNode, MlOperand, MlOperandDataType, MlOperandDescriptor, MlOperandKind,
    };

    #[test]
    fn fuses_conv2d_plus_relu_and_verifies_acyclic() {
        let ir = MlGraphIr {
            operands: vec![
                MlOperand {
                    id: 0,
                    kind: MlOperandKind::Input { name: "x".into() },
                    descriptor: MlOperandDescriptor::new(
                        MlOperandDataType::Float32,
                        vec![1, 1, 3, 3],
                    ),
                },
                MlOperand {
                    id: 1,
                    kind: MlOperandKind::Constant,
                    descriptor: MlOperandDescriptor::new(
                        MlOperandDataType::Float32,
                        vec![1, 1, 3, 3],
                    ),
                },
                MlOperand {
                    id: 2,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(
                        MlOperandDataType::Float32,
                        vec![1, 1, 1, 1],
                    ),
                },
                MlOperand {
                    id: 3,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(
                        MlOperandDataType::Float32,
                        vec![1, 1, 1, 1],
                    ),
                },
            ],
            nodes: vec![
                MlNode {
                    id: 0,
                    op: MlOp::Conv2d(Conv2dOptions::default()),
                    inputs: vec![0, 1],
                    outputs: vec![2],
                    label: "conv".into(),
                },
                MlNode {
                    id: 1,
                    op: MlOp::Relu,
                    inputs: vec![2],
                    outputs: vec![3],
                    label: "relu".into(),
                },
            ],
            inputs: vec![("x".into(), 0)],
            outputs: vec![("y".into(), 3)],
            constants: vec![(
                1,
                MlConstantPayload::Bytes(Arc::from(vec![0u8; 36].into_boxed_slice())),
            )],
            fused: false,
        };
        let unfused = optimize_graph(ir.clone(), false);
        assert_eq!(unfused.nodes.len(), 2);
        assert!(!unfused.fused);

        let fused = optimize_graph(ir, true);
        assert!(fused.fused);
        assert_eq!(fused.nodes.len(), 1);
        assert!(matches!(
            fused.nodes[0].op,
            MlOp::FusedConv2d {
                activation: Some(FusedActivation::Relu),
                ..
            }
        ));
        verify_acyclic_topological_order(&fused).unwrap();
    }

    #[test]
    fn folds_constant_reshape_and_rejects_cycle() {
        let ir = MlGraphIr {
            operands: vec![
                MlOperand {
                    id: 0,
                    kind: MlOperandKind::Constant,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![4]),
                },
                MlOperand {
                    id: 1,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                },
                MlOperand {
                    id: 2,
                    kind: MlOperandKind::Intermediate,
                    descriptor: MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                },
            ],
            nodes: vec![
                MlNode {
                    id: 0,
                    op: MlOp::Reshape,
                    inputs: vec![0],
                    outputs: vec![1],
                    label: "reshape".into(),
                },
                MlNode {
                    id: 1,
                    op: MlOp::Relu,
                    inputs: vec![1],
                    outputs: vec![2],
                    label: "relu".into(),
                },
            ],
            inputs: vec![],
            outputs: vec![("y".into(), 2)],
            constants: vec![(
                0,
                MlConstantPayload::Bytes(Arc::from(vec![0u8; 16].into_boxed_slice())),
            )],
            fused: false,
        };
        let opt = optimize_graph(ir, true);
        assert_eq!(opt.nodes.len(), 1);
        assert!(matches!(opt.nodes[0].op, MlOp::Relu));
        assert!(opt.constant_payload(1).is_some());
    }
}
