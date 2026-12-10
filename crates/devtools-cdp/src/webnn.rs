//! WebNN Graph/Tensor Inspector (`WebNN.*` CDP domain, `ATP-11B-6`)
//! over `WebNnInspectorPort`.
//!
//! Exposes `MLGraph` IR nodes, operator fusion lineage (`fused_from`),
//! static tensor shapes/dtypes, `.p64` zero-copy buffer byte breakdown, and
//! WGSL vs CPU SIMD `atol`/`rtol` numerical accuracy telemetry.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ports::{PortError, WebNnGraphSnapshot, WebNnInspectorPort};
use crate::protocol::{CdpEvent, CdpHandlerResult, CdpHostBackend, CdpRpcError, CdpSessionState};

/// `.p64` zero-copy vs staged memory breakdown returned by `WebNN.getTensorStats`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebNnMemoryBreakdown {
    pub graph_id: String,
    pub tensor_count: usize,
    pub p64_zero_copy_tensors: usize,
    pub p64_zero_copy_bytes: usize,
    pub staged_bytes: usize,
    pub total_tensor_bytes: usize,
}

pub fn handle_webnn_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    _events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            session.subscriptions.enable("WebNN");
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("WebNN");
            return Ok(serde_json::json!({}));
        }
        _ => {}
    }

    let port = backend
        .webnn
        .ok_or_else(|| CdpRpcError::internal("WebNnInspectorPort is not attached"))?;

    match op {
        "listGraphs" => {
            let graphs = port.list_graphs();
            Ok(serde_json::json!({ "graphIds": graphs }))
        }
        "inspectGraph" => {
            let graph_id = params
                .get("graphId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CdpRpcError::invalid_params("'graphId' is required"))?;
            let snapshot = port
                .inspect_graph(graph_id)
                .map_err(CdpRpcError::from_port_error)?;
            serde_json::to_value(snapshot).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "getTensorStats" => {
            let graph_id = params
                .get("graphId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CdpRpcError::invalid_params("'graphId' is required"))?;
            let snapshot = port
                .inspect_graph(graph_id)
                .map_err(CdpRpcError::from_port_error)?;
            let mut p64_tensors = 0usize;
            let mut p64_bytes = 0usize;
            let mut total_bytes = 0usize;
            for t in &snapshot.tensors {
                total_bytes = total_bytes.saturating_add(t.byte_size);
                if t.p64_zero_copy {
                    p64_tensors += 1;
                    p64_bytes = p64_bytes.saturating_add(t.byte_size);
                }
            }
            let breakdown = WebNnMemoryBreakdown {
                graph_id: snapshot.graph_id,
                tensor_count: snapshot.tensors.len(),
                p64_zero_copy_tensors: p64_tensors,
                p64_zero_copy_bytes: p64_bytes,
                staged_bytes: total_bytes.saturating_sub(p64_bytes),
                total_tensor_bytes: total_bytes,
            };
            serde_json::to_value(breakdown).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "verifyAccuracy" => {
            let graph_id = params
                .get("graphId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CdpRpcError::invalid_params("'graphId' is required"))?;
            let snapshot = port
                .inspect_graph(graph_id)
                .map_err(CdpRpcError::from_port_error)?;
            let all_within_tolerance = snapshot.wgsl_vs_cpu_diff.iter().all(|d| d.within_tolerance);
            let max_atol = snapshot
                .wgsl_vs_cpu_diff
                .iter()
                .map(|d| d.max_atol)
                .fold(0.0_f64, f64::max);
            let max_rtol = snapshot
                .wgsl_vs_cpu_diff
                .iter()
                .map(|d| d.max_rtol)
                .fold(0.0_f64, f64::max);
            Ok(serde_json::json!({
                "graphId": snapshot.graph_id,
                "allWithinTolerance": all_within_tolerance,
                "maxAtol": max_atol,
                "maxRtol": max_rtol,
                "ops": snapshot.wgsl_vs_cpu_diff
            }))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("WebNN.{op}"))),
    }
}

/// In-memory `WebNnInspectorPort` registry usable by host adapters and tests.
#[derive(Clone, Debug, Default)]
pub struct InMemoryWebNnInspector {
    graphs: BTreeMap<String, WebNnGraphSnapshot>,
}

impl InMemoryWebNnInspector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_graph(&mut self, snapshot: WebNnGraphSnapshot) {
        self.graphs.insert(snapshot.graph_id.clone(), snapshot);
    }
}

impl WebNnInspectorPort for InMemoryWebNnInspector {
    fn list_graphs(&self) -> Vec<String> {
        self.graphs.keys().cloned().collect()
    }

    fn inspect_graph(&self, graph_id: &str) -> Result<WebNnGraphSnapshot, PortError> {
        self.graphs
            .get(graph_id)
            .cloned()
            .ok_or_else(|| PortError::NotFound(format!("unknown WebNN graph '{graph_id}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{WebNnAccuracyDiff, WebNnOpNode, WebNnTensorDesc};
    use browser_abi::ipc::CallerContext;
    use host_capabilities::net_storage::{MlDeviceType, MlPowerPreference};

    #[test]
    fn webnn_inspects_fused_dag_p64_zero_copy_and_atol_rtol() {
        let mut reg = InMemoryWebNnInspector::new();
        reg.insert_graph(WebNnGraphSnapshot {
            graph_id: "ml-graph-1".into(),
            device: MlDeviceType::Gpu,
            power: MlPowerPreference::HighPerformance,
            nodes: vec![
                WebNnOpNode {
                    id: "op-fused-conv-relu".into(),
                    op_type: "fusedConv2dRelu".into(),
                    inputs: vec!["x".into(), "w".into()],
                    outputs: vec!["h1".into()],
                    fused_from: vec!["conv2d".into(), "addBias".into(), "relu".into()],
                    attributes_json: r#"{"strides":[1,1],"padding":[1,1,1,1]}"#.into(),
                },
                WebNnOpNode {
                    id: "op-matmul".into(),
                    op_type: "matmul".into(),
                    inputs: vec!["h1".into(), "proj".into()],
                    outputs: vec!["logits".into()],
                    fused_from: vec![],
                    attributes_json: "{}".into(),
                },
            ],
            tensors: vec![
                WebNnTensorDesc {
                    name: "w".into(),
                    dtype: "float16".into(),
                    shape: vec![64, 3, 3, 3],
                    byte_size: 3456,
                    p64_zero_copy: true,
                },
                WebNnTensorDesc {
                    name: "proj".into(),
                    dtype: "float32".into(),
                    shape: vec![64, 1000],
                    byte_size: 256_000,
                    p64_zero_copy: true,
                },
                WebNnTensorDesc {
                    name: "x".into(),
                    dtype: "float32".into(),
                    shape: vec![1, 3, 224, 224],
                    byte_size: 602_112,
                    p64_zero_copy: false,
                },
            ],
            p64_total_bytes: 259_456,
            wgsl_vs_cpu_diff: vec![WebNnAccuracyDiff {
                op_id: "op-fused-conv-relu".into(),
                max_atol: 1.5e-5,
                max_rtol: 2.0e-4,
                within_tolerance: true,
            }],
        });

        let mut session = CdpSessionState::new(
            "s-wnn".into(),
            "t-wnn".into(),
            "https://webnn.example".into(),
            "WebNN".into(),
        );
        let mut backend = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://webnn.example".into(),
            private_browsing: false,
        });
        backend.webnn = Some(&reg);
        let mut events = Vec::new();

        let graphs = handle_webnn_method(
            "listGraphs",
            serde_json::json!({}),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(graphs["graphIds"][0], "ml-graph-1");

        let stats = handle_webnn_method(
            "getTensorStats",
            serde_json::json!({ "graphId": "ml-graph-1" }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(stats["p64_zero_copy_tensors"], 2);
        assert_eq!(stats["p64_zero_copy_bytes"], 259_456);

        let acc = handle_webnn_method(
            "verifyAccuracy",
            serde_json::json!({ "graphId": "ml-graph-1" }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(acc["allWithinTolerance"], true);
    }
}
