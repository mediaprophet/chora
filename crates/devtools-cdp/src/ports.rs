//! Seeded intra-WP inspection port traits and DTOs (`ATP-11-0`).
//!
//! This module is the stable boundary between `browser-shell` (`Worker 11A`) and
//! `devtools-cdp` (`Worker 11B`). Keep signatures stable once seeded.

use browser_abi::dom::NodeId;
use browser_abi::gc::GcHeapStats;
use browser_abi::gpu::{DeviceReadyState, GpuResourceFamily};
use browser_abi::ipc::CallerContext;
use browser_abi::layout::{LayoutBox, LayoutRect};
use browser_abi::script::{ScriptEvalOutcome, ScriptRealmId};
use browser_abi::style::{ComputedStyle, RgbaColor};
use dom_core::{DocumentStyleHost, DocumentTree};
use etalon_profiler::GpuTimerQueryResult;
use host_capabilities::net_storage::{
    FetchDestination, MlDeviceType, MlPowerPreference, SecurityPolicyVerdict,
};
use host_capabilities::qualia_bridge::QualiaHostGrant;
use host_capabilities::tls_protocols::TlsHandshakeInfo;
use serde::{Deserialize, Serialize};
use storage_redb::sanctuary::{NQuin48, Q42VolumeHeaderV3};
use thiserror::Error;

/// Strict 42 MiB Prolog Sentinel arena ceiling for `.q42` hot-path reasoning.
pub const PROLOG_SENTINEL_LIMIT_BYTES: usize = 42 * 1024 * 1024;

/// Unified error returned by DevTools inspection port implementations.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum PortError {
    #[error("requested item not found: {0}")]
    NotFound(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("permission or capability denied: {0}")]
    AccessDenied(String),
    #[error("port operation unavailable: {0}")]
    Unavailable(String),
    #[error("internal port failure: {0}")]
    Internal(String),
}

// ---------------------------------------------------------------------------
// 1. DomCssDebugPort
// ---------------------------------------------------------------------------

/// Single CSS property declaration exposed by `DOM.*` / `CSS.*` inspectors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CssStyleDeclarationProperty {
    pub name: String,
    pub value: String,
    pub important: bool,
    pub disabled: bool,
}

/// Matched CSS rule metadata for a DOM node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CssMatchedRule {
    pub style_sheet_id: String,
    pub selector_text: String,
    pub origin: String,
    pub specificity: [u32; 3],
    pub properties: Vec<CssStyleDeclarationProperty>,
}

/// Active node highlight overlay requested by `Overlay.highlightNode` / `DOM.highlightNode`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeHighlightOverlay {
    pub node: Option<NodeId>,
    pub rect: LayoutRect,
    pub content_color: RgbaColor,
    pub padding_color: RgbaColor,
    pub border_color: RgbaColor,
    pub margin_color: RgbaColor,
}

/// Inspection and live-mutation port over `dom-core`, `css-cascade`, and `layout-fc`.
pub trait DomCssDebugPort {
    fn document_tree(&self) -> &DocumentTree;
    fn document_tree_mut(&mut self) -> &mut DocumentTree;
    fn style_host(&self) -> &DocumentStyleHost;
    fn style_host_mut(&mut self) -> &mut DocumentStyleHost;

    fn layout_box(&self, node: NodeId) -> Option<LayoutBox>;
    fn root_layout_box(&self) -> Option<&LayoutBox>;

    fn matched_rules(&self, node: NodeId) -> Vec<CssMatchedRule>;
    fn computed_style(&self, node: NodeId) -> Option<ComputedStyle>;
    fn inline_style(&self, node: NodeId) -> Vec<CssStyleDeclarationProperty>;

    fn set_inline_style(
        &mut self,
        node: NodeId,
        name: &str,
        value: &str,
    ) -> Result<Vec<CssStyleDeclarationProperty>, PortError>;

    fn add_stylesheet_rule(
        &mut self,
        style_sheet_id: &str,
        rule_text: &str,
    ) -> Result<CssMatchedRule, PortError>;

    fn set_attribute(&mut self, node: NodeId, name: &str, value: &str) -> Result<(), PortError>;
    fn remove_node(&mut self, node: NodeId) -> Result<(), PortError>;

    fn highlight_node(
        &mut self,
        node: Option<NodeId>,
        rect: Option<LayoutRect>,
        color: Option<RgbaColor>,
    );
    fn current_highlight(&self) -> Option<NodeHighlightOverlay>;

    /// Returns `true` when `node` is an `<input type="password">` whose value must be redacted.
    fn is_sensitive_password_node(&self, node: NodeId) -> bool {
        let Some(dom_node) = self.document_tree().node(node) else {
            return false;
        };
        let Some(el) = dom_node.as_element_data() else {
            return false;
        };
        el.tag_name.eq_ignore_ascii_case("input")
            && el
                .attr("type")
                .is_some_and(|ty| ty.eq_ignore_ascii_case("password"))
    }
}

// ---------------------------------------------------------------------------
// 2. ScriptDebugPort
// ---------------------------------------------------------------------------

/// Registered debugger breakpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakpointSpec {
    pub id: String,
    pub url: String,
    pub line: u32,
    pub column: u32,
    pub condition: Option<String>,
}

/// Variable binding visible in a paused call frame or object inspection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteScopeVariable {
    pub name: String,
    pub value_type: String,
    pub value_json: Option<String>,
    pub description: String,
}

/// Paused call frame metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallFrameInfo {
    pub call_frame_id: String,
    pub function_name: String,
    pub url: String,
    pub line: u32,
    pub column: u32,
    pub scope_variables: Vec<RemoteScopeVariable>,
}

/// Current debugger pause snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebuggerPauseState {
    pub paused: bool,
    pub reason: String,
    pub call_frames: Vec<CallFrameInfo>,
    pub hit_breakpoints: Vec<String>,
}

/// Recorded `console.*` API log entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConsoleLogEntry {
    pub level: String,
    pub args_json: Vec<String>,
    pub timestamp_ms: f64,
    pub stack_summary: Option<String>,
}

/// Node in a sampled CPU profile call tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuProfileNode {
    pub id: u32,
    pub function_name: String,
    pub url: String,
    pub line: i32,
    pub column: i32,
    pub hit_count: u32,
    pub children: Vec<u32>,
}

/// CPU sampling profile summary (`Profiler.stop`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuProfileSummary {
    pub start_time_us: i64,
    pub end_time_us: i64,
    pub nodes: Vec<CpuProfileNode>,
    pub samples: Vec<u32>,
    pub time_deltas_us: Vec<i64>,
}

/// Heap snapshot metrics and serialized V8-compatible JSON chunks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapSnapshotSummary {
    pub total_heap_size_bytes: usize,
    pub used_heap_size_bytes: usize,
    pub external_memory_bytes: usize,
    pub live_objects: usize,
    pub snapshot_chunks: Vec<String>,
}

/// Inspection and stepping port wrapping `browser_abi::script::ScriptHost` / `js-v8-host`.
pub trait ScriptDebugPort {
    fn active_realm(&self) -> Option<ScriptRealmId>;

    fn evaluate(
        &mut self,
        expression: &str,
        await_promise: bool,
    ) -> Result<ScriptEvalOutcome, PortError>;

    fn get_object_properties(&self, object_id: &str)
    -> Result<Vec<RemoteScopeVariable>, PortError>;

    fn set_breakpoint_by_url(
        &mut self,
        url: &str,
        line: u32,
        column: u32,
        condition: Option<&str>,
    ) -> Result<BreakpointSpec, PortError>;

    fn remove_breakpoint(&mut self, breakpoint_id: &str) -> Result<bool, PortError>;

    fn pause(&mut self) -> Result<DebuggerPauseState, PortError>;
    fn resume(&mut self) -> Result<(), PortError>;
    fn step_over(&mut self) -> Result<DebuggerPauseState, PortError>;
    fn step_into(&mut self) -> Result<DebuggerPauseState, PortError>;
    fn step_out(&mut self) -> Result<DebuggerPauseState, PortError>;

    fn evaluate_on_call_frame(
        &mut self,
        call_frame_id: &str,
        expression: &str,
    ) -> Result<ScriptEvalOutcome, PortError>;

    fn pause_state(&self) -> &DebuggerPauseState;
    fn drain_console_logs(&mut self) -> Vec<ConsoleLogEntry>;

    fn start_cpu_profiling(&mut self) -> Result<(), PortError>;
    fn stop_cpu_profiling(&mut self) -> Result<CpuProfileSummary, PortError>;
    fn take_heap_snapshot(&mut self) -> Result<HeapSnapshotSummary, PortError>;
    fn collect_garbage(&mut self) -> Result<GcHeapStats, PortError>;
}

// ---------------------------------------------------------------------------
// 3. NetworkTracePort
// ---------------------------------------------------------------------------

/// Negotiated HTTP/custom-scheme protocol version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NetworkProtocol {
    Http1_1,
    Http2,
    Http3,
    CustomScheme(String),
}

impl NetworkProtocol {
    pub fn as_cdp_str(&self) -> &str {
        match self {
            Self::Http1_1 => "http/1.1",
            Self::Http2 => "h2",
            Self::Http3 => "h3",
            Self::CustomScheme(s) => s.as_str(),
        }
    }
}

/// Monotonic phase timing breakdown for a traced network request (milliseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NetworkTimingBreakdown {
    pub dns_ms: f64,
    pub connect_ms: f64,
    pub tls_ms: f64,
    pub ttfb_ms: f64,
    pub download_ms: f64,
}

/// Complete traced fetch lifecycle record for `Network.*` waterfall inspection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetworkTraceEntry {
    pub request_id: String,
    pub url: String,
    pub method: String,
    pub destination: FetchDestination,
    pub request_headers: Vec<(String, String)>,
    pub protocol: NetworkProtocol,
    pub tls_info: Option<TlsHandshakeInfo>,
    pub status: Option<u16>,
    pub response_headers: Vec<(String, String)>,
    pub mime_type: Option<String>,
    pub encoded_data_length: usize,
    pub timing: NetworkTimingBreakdown,
    pub security_verdict: SecurityPolicyVerdict,
    pub failed_reason: Option<String>,
    pub response_body: Option<Vec<u8>>,
    pub timestamp_ms: f64,
}

/// Read-only trace sink populated by `net-http3` and `web-security-policy`.
pub trait NetworkTracePort {
    fn entries(&self) -> &[NetworkTraceEntry];
    fn get_entry(&self, request_id: &str) -> Option<&NetworkTraceEntry>;
    fn get_response_body(&self, request_id: &str) -> Result<(Vec<u8>, bool), PortError>;
    fn clear(&mut self);
}

// ---------------------------------------------------------------------------
// 4. EtalonGpuDebugPort
// ---------------------------------------------------------------------------

/// Serializable hierarchical GPU timer scope converted from `etalon_profiler::GpuTimerQueryResult`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EtalonGpuScopeSample {
    pub label: String,
    pub pid: u32,
    pub tid_debug: String,
    pub start_ms: Option<f64>,
    pub end_ms: Option<f64>,
    pub duration_ms: Option<f64>,
    pub nested_scopes: Vec<EtalonGpuScopeSample>,
}

impl From<&GpuTimerQueryResult> for EtalonGpuScopeSample {
    fn from(value: &GpuTimerQueryResult) -> Self {
        let (start_ms, end_ms, duration_ms) = match &value.time {
            Some(range) => {
                let s = range.start * 1000.0;
                let e = range.end * 1000.0;
                (Some(s), Some(e), Some((e - s).max(0.0)))
            }
            None => (None, None, None),
        };
        Self {
            label: value.label.clone(),
            pid: value.pid,
            tid_debug: format!("{:?}", value.tid),
            start_ms,
            end_ms,
            duration_ms,
            nested_scopes: value
                .nested_queries
                .iter()
                .map(EtalonGpuScopeSample::from)
                .collect(),
        }
    }
}

/// Etalon VRAM budget status reflecting Spec 01 §1 (95% creation limit, 99% device loss).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EtalonMemoryStatus {
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub used_pct: u8,
    pub creation_allowed: bool,
    pub device_loss_triggered: bool,
}

/// Live object count for one of the 25 `GpuResourceFamily` allocators in `ContentIdentityHub`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EtalonResourceFamilyCount {
    pub family: GpuResourceFamily,
    pub live_count: usize,
}

/// Captured Etalon frame telemetry for `Etalon.captureFrame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EtalonFrameTelemetry {
    pub frame_index: u64,
    pub adapter_name: String,
    pub backend: String,
    pub device_state: DeviceReadyState,
    pub memory: EtalonMemoryStatus,
    pub family_counts: Vec<EtalonResourceFamilyCount>,
    pub gpu_scopes: Vec<EtalonGpuScopeSample>,
}

/// GPU / profiler / shader inspection port over `render-vello-etalon` and `gpu-command-profiler`.
pub trait EtalonGpuDebugPort {
    fn latest_frame_telemetry(&self) -> Option<EtalonFrameTelemetry>;
    fn capture_frame(&mut self) -> Result<EtalonFrameTelemetry, PortError>;
    fn memory_status(&self) -> EtalonMemoryStatus;
    fn resource_family_counts(&self) -> Vec<EtalonResourceFamilyCount>;
    fn registered_wgsl_shaders(&self) -> Vec<(String, String)>;
}

// ---------------------------------------------------------------------------
// 5. WebNnInspectorPort
// ---------------------------------------------------------------------------

/// WebNN tensor descriptor and `.p64` zero-copy memory allocation status.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebNnTensorDesc {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub byte_size: usize,
    pub p64_zero_copy: bool,
}

/// WebNN IR graph operator node (including fused operator lineage).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebNnOpNode {
    pub id: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub fused_from: Vec<String>,
    pub attributes_json: String,
}

/// WGSL GPU vs CPU SIMD numerical accuracy comparison (`atol`/`rtol`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WebNnAccuracyDiff {
    pub op_id: String,
    pub max_atol: f64,
    pub max_rtol: f64,
    pub within_tolerance: bool,
}

/// Full WebNN compiled graph inspection snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WebNnGraphSnapshot {
    pub graph_id: String,
    pub device: MlDeviceType,
    pub power: MlPowerPreference,
    pub nodes: Vec<WebNnOpNode>,
    pub tensors: Vec<WebNnTensorDesc>,
    pub p64_total_bytes: usize,
    pub wgsl_vs_cpu_diff: Vec<WebNnAccuracyDiff>,
}

/// Inspection port for `MLGraph` IR, `.p64` buffers, and `atol`/`rtol` verification.
pub trait WebNnInspectorPort {
    fn list_graphs(&self) -> Vec<String>;
    fn inspect_graph(&self, graph_id: &str) -> Result<WebNnGraphSnapshot, PortError>;
}

// ---------------------------------------------------------------------------
// 6. QualiaSemanticInspectorPort
// ---------------------------------------------------------------------------

/// 7-layer multi-scale computational hierarchy (`L0`–`L6`, where `L6 = L6QuantumPhysics`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QualiaScaleLayer {
    L0Continuum,
    L1RigidArticulated,
    L2SoftBodyFluid,
    L3MolecularChemical,
    L4CellularBiological,
    L5EcologicalGeomorphic,
    L6QuantumPhysics,
}

/// 42 MiB Prolog Sentinel arena occupancy and `NQuin48` Hamming parity status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentinelArenaStatus {
    pub used_bytes: usize,
    pub limit_bytes: usize,
    pub within_limit: bool,
    pub nquin_count: usize,
    pub parity_failures: usize,
}

/// Single N3 inference trace step emitted by QualiaDB reasoning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct N3InferenceStep {
    pub step: u64,
    pub rule_id: String,
    pub premise_count: usize,
    pub conclusion_nquin: NQuin48,
    pub layer: QualiaScaleLayer,
}

/// Tabular SPARQL `SELECT` result set.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparqlSelectResult {
    pub vars: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// Snapshot of `.q42` v3 volume, 42 MiB Sentinel bounds, and N3 trace state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualiaVolumeSnapshot {
    pub volume: Q42VolumeHeaderV3,
    pub sentinel: SentinelArenaStatus,
    pub active_layers: Vec<QualiaScaleLayer>,
    pub recent_n3_steps: Vec<N3InferenceStep>,
}

/// Governed QualiaDB / `.q42` / N3 / SPARQL inspection port (`QualiaHostGrant`-enforced).
pub trait QualiaSemanticInspectorPort {
    fn inspect_sentinel(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<QualiaVolumeSnapshot, PortError>;

    fn verify_nquin_parity(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        quins: &[NQuin48],
    ) -> Result<(usize, usize), PortError>;

    fn query_sparql(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        query: &str,
    ) -> Result<SparqlSelectResult, PortError>;

    fn n3_trace(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<Vec<N3InferenceStep>, PortError>;
}
