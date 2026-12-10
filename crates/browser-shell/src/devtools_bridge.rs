//! `devtools_cdp::ports` adapters bridging `browser-shell` live DOM/Style/Layout,
//! `ScriptHost` (`js-v8-host`), `net-http3`, `render-vello-etalon`, WebNN, and QualiaDB
//! into the frozen DevTools inspection port traits (`ATP-11A-8`).

use std::collections::BTreeMap;

use browser_abi::dom::NodeId;
use browser_abi::gc::GcHeapStats;
use browser_abi::gpu::{DeviceReadyState, GpuMemoryBudget, GpuResourceFamily};
use browser_abi::ipc::CallerContext;
use browser_abi::layout::{LayoutBox, LayoutPoint, LayoutRect, LayoutSize};
use browser_abi::script::{
    ScriptEvalOutcome, ScriptEvalRequest, ScriptHost, ScriptRealmConfig, ScriptRealmId,
};
use browser_abi::style::{ComputedStyle, RgbaColor, StyleResolver as _};
use css_cascade::Origin;
use css_cascade::media_supports::MediaEnvironment;
use css_cascade::stylesheet::{CollectedStylesheet, DataUrlImportResolver};
use css_layout_bridge::layout_and_paint_document;
use css_selectors::{
    MatchContext, compute_complex_specificity, matches as matches_selector_list,
    parse_selector_list,
};
use devtools_cdp::ports::{
    BreakpointSpec, CallFrameInfo, ConsoleLogEntry, CpuProfileNode, CpuProfileSummary,
    CssMatchedRule, CssStyleDeclarationProperty, DebuggerPauseState, DomCssDebugPort,
    EtalonFrameTelemetry, EtalonGpuDebugPort, EtalonMemoryStatus, EtalonResourceFamilyCount,
    HeapSnapshotSummary, N3InferenceStep, NetworkTraceEntry, NetworkTracePort,
    NodeHighlightOverlay, PROLOG_SENTINEL_LIMIT_BYTES, PortError, QualiaScaleLayer,
    QualiaSemanticInspectorPort, QualiaVolumeSnapshot, RemoteScopeVariable, ScriptDebugPort,
    SentinelArenaStatus, SparqlSelectResult, WebNnGraphSnapshot, WebNnInspectorPort,
};
use dom_core::{DocumentStyleHost, DocumentTree};
use host_capabilities::qualia_bridge::{QualiaHostGrant, ensure_qualia_caller_authorized};
use layout_fc::text::DeterministicTestMeasurer;
use render_vello_etalon::ContentIdentityHub;
use storage_redb::sanctuary::{NQuin48, Q42VolumeHeaderV3, q_hash_u64};

// ---------------------------------------------------------------------------
// 1. DomCssDebugPort adapter
// ---------------------------------------------------------------------------

/// Live `DomCssDebugPort` adapter over `DocumentTree`, `DocumentStyleHost`, and `layout-fc`.
pub struct ShellDomCssAdapter {
    tree: DocumentTree,
    styles: DocumentStyleHost,
    root_box: Option<LayoutBox>,
    viewport: LayoutSize,
    extra_css_sheets: Vec<(String, String)>,
    highlight: Option<NodeHighlightOverlay>,
}

impl ShellDomCssAdapter {
    pub fn new(mut tree: DocumentTree, viewport: LayoutSize) -> Self {
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment {
            viewport_width_px: viewport.width,
            viewport_height_px: viewport.height,
            ..MediaEnvironment::default()
        });
        styles.resolve_styles(&mut tree, &[]);
        let mut measurer = DeterministicTestMeasurer::new();
        let frame = layout_and_paint_document(&tree, &styles, viewport, &mut measurer);
        Self {
            tree,
            styles,
            root_box: Some(frame.root_box),
            viewport,
            extra_css_sheets: Vec::new(),
            highlight: None,
        }
    }

    pub fn viewport(&self) -> LayoutSize {
        self.viewport
    }

    pub fn set_viewport(&mut self, viewport: LayoutSize) {
        self.viewport = viewport;
        self.styles.set_media(MediaEnvironment {
            viewport_width_px: viewport.width,
            viewport_height_px: viewport.height,
            ..MediaEnvironment::default()
        });
        self.restyle_and_relayout();
    }

    /// Re-runs CSS cascade and `layout-fc` layout after DOM/style mutations.
    pub fn restyle_and_relayout(&mut self) {
        let media = self.styles.media().clone();
        let mut resolver = DataUrlImportResolver;
        let sheets: Vec<CollectedStylesheet> = self
            .extra_css_sheets
            .iter()
            .map(|(_, css)| {
                CollectedStylesheet::collect_from_str(css, Origin::Author, &media, &mut resolver)
            })
            .collect();
        let sheet_refs: Vec<&CollectedStylesheet> = sheets.iter().collect();
        self.styles.resolve_styles(&mut self.tree, &sheet_refs);

        let mut measurer = DeterministicTestMeasurer::new();
        let frame =
            layout_and_paint_document(&self.tree, &self.styles, self.viewport, &mut measurer);
        self.root_box = Some(frame.root_box);
    }
}

impl DomCssDebugPort for ShellDomCssAdapter {
    fn document_tree(&self) -> &DocumentTree {
        &self.tree
    }

    fn document_tree_mut(&mut self) -> &mut DocumentTree {
        &mut self.tree
    }

    fn style_host(&self) -> &DocumentStyleHost {
        &self.styles
    }

    fn style_host_mut(&mut self) -> &mut DocumentStyleHost {
        &mut self.styles
    }

    fn layout_box(&self, node: NodeId) -> Option<LayoutBox> {
        let root = self.root_box.as_ref()?;
        find_layout_box_abs(root, LayoutPoint::default(), node)
    }

    fn root_layout_box(&self) -> Option<&LayoutBox> {
        self.root_box.as_ref()
    }

    fn matched_rules(&self, node: NodeId) -> Vec<CssMatchedRule> {
        let mut out = Vec::new();
        let ctx = MatchContext::new();

        for (idx, css) in self.tree.collect_style_elements_css().iter().enumerate() {
            collect_matching_rules_from_css(
                &self.tree,
                node,
                &format!("inline-sheet-{idx}"),
                css,
                &ctx,
                &mut out,
            );
        }
        for (sheet_id, css) in &self.extra_css_sheets {
            collect_matching_rules_from_css(&self.tree, node, sheet_id, css, &ctx, &mut out);
        }
        out
    }

    fn computed_style(&self, node: NodeId) -> Option<ComputedStyle> {
        self.styles.resolve_element_style(node)
    }

    fn inline_style(&self, node: NodeId) -> Vec<CssStyleDeclarationProperty> {
        let Some(el) = self.tree.node(node).and_then(|n| n.as_element_data()) else {
            return Vec::new();
        };
        let Some(raw) = el.attr("style") else {
            return Vec::new();
        };
        parse_css_declarations_list(raw)
    }

    fn set_inline_style(
        &mut self,
        node: NodeId,
        name: &str,
        value: &str,
    ) -> Result<Vec<CssStyleDeclarationProperty>, PortError> {
        if self
            .tree
            .node(node)
            .and_then(|n| n.as_element_data())
            .is_none()
        {
            return Err(PortError::NotFound(format!("element {node:?} not found")));
        }
        let mut props = self.inline_style(node);
        let prop_name = name.trim().to_ascii_lowercase();
        if prop_name.is_empty() {
            return Err(PortError::InvalidArgument(
                "CSS property name cannot be empty".to_string(),
            ));
        }

        let trimmed_val = value.trim();
        let (clean_val, important) = if let Some(stripped) = trimmed_val.strip_suffix("!important")
        {
            (stripped.trim().to_string(), true)
        } else {
            (trimmed_val.to_string(), false)
        };

        if clean_val.is_empty() {
            props.retain(|p| !p.name.eq_ignore_ascii_case(&prop_name));
        } else if let Some(existing) = props
            .iter_mut()
            .find(|p| p.name.eq_ignore_ascii_case(&prop_name))
        {
            existing.value = clean_val;
            existing.important = important;
            existing.disabled = false;
        } else {
            props.push(CssStyleDeclarationProperty {
                name: prop_name,
                value: clean_val,
                important,
                disabled: false,
            });
        }

        let serialized = props
            .iter()
            .filter(|p| !p.disabled)
            .map(|p| {
                if p.important {
                    format!("{}: {} !important;", p.name, p.value)
                } else {
                    format!("{}: {};", p.name, p.value)
                }
            })
            .collect::<Vec<_>>()
            .join(" ");

        let attr_val = if serialized.is_empty() {
            None
        } else {
            Some(serialized.as_str())
        };
        self.tree.set_attribute(node, "style", None, attr_val);
        self.restyle_and_relayout();
        Ok(props)
    }

    fn add_stylesheet_rule(
        &mut self,
        style_sheet_id: &str,
        rule_text: &str,
    ) -> Result<CssMatchedRule, PortError> {
        let trimmed = rule_text.trim();
        let Some((sel_raw, decls_raw)) = trimmed.split_once('{') else {
            return Err(PortError::InvalidArgument(
                "invalid CSS rule syntax".to_string(),
            ));
        };
        let decls_clean = decls_raw.trim().trim_end_matches('}').trim();
        let selector_text = sel_raw.trim().to_string();
        let parsed = parse_selector_list(&selector_text).map_err(|_| {
            PortError::InvalidArgument(format!("invalid selector: {selector_text}"))
        })?;
        let properties = parse_css_declarations_list(decls_clean);
        let specificity = parsed
            .selectors
            .first()
            .map(|s| {
                let sp = compute_complex_specificity(s);
                [sp.a, sp.b, sp.c]
            })
            .unwrap_or([0, 0, 0]);

        if let Some((_, existing_css)) = self
            .extra_css_sheets
            .iter_mut()
            .find(|(id, _)| id == style_sheet_id)
        {
            existing_css.push('\n');
            existing_css.push_str(trimmed);
        } else {
            self.extra_css_sheets
                .push((style_sheet_id.to_string(), trimmed.to_string()));
        }
        self.restyle_and_relayout();

        Ok(CssMatchedRule {
            style_sheet_id: style_sheet_id.to_string(),
            selector_text,
            origin: "author".to_string(),
            specificity,
            properties,
        })
    }

    fn set_attribute(&mut self, node: NodeId, name: &str, value: &str) -> Result<(), PortError> {
        if self
            .tree
            .node(node)
            .and_then(|n| n.as_element_data())
            .is_none()
        {
            return Err(PortError::NotFound(format!("element {node:?} not found")));
        }
        self.tree.set_attribute(node, name, None, Some(value));
        self.restyle_and_relayout();
        Ok(())
    }

    fn remove_node(&mut self, node: NodeId) -> Result<(), PortError> {
        let parent = self
            .tree
            .parent(node)
            .ok_or_else(|| PortError::NotFound(format!("node {node:?} has no parent")))?;
        self.tree
            .remove_child(parent, node)
            .map_err(|e| PortError::Internal(e.to_string()))?;
        self.restyle_and_relayout();
        Ok(())
    }

    fn highlight_node(
        &mut self,
        node: Option<NodeId>,
        rect: Option<LayoutRect>,
        color: Option<RgbaColor>,
    ) {
        if node.is_none() && rect.is_none() {
            self.highlight = None;
            return;
        }
        let resolved_rect = rect
            .or_else(|| node.and_then(|n| self.layout_box(n)).map(|b| b.border_box))
            .unwrap_or_default();
        self.highlight = Some(NodeHighlightOverlay {
            node,
            rect: resolved_rect,
            content_color: color.unwrap_or(RgbaColor::new(111, 168, 220, 140)),
            padding_color: RgbaColor::new(147, 196, 125, 110),
            border_color: RgbaColor::new(255, 229, 153, 120),
            margin_color: RgbaColor::new(246, 178, 107, 110),
        });
    }

    fn current_highlight(&self) -> Option<NodeHighlightOverlay> {
        self.highlight.clone()
    }
}

// ---------------------------------------------------------------------------
// 2. ScriptDebugPort adapter wrapping frozen `ScriptHost` / `js-v8-host`
// ---------------------------------------------------------------------------

/// `ScriptDebugPort` adapter wrapping any `browser_abi::script::ScriptHost`
/// (including live `js_v8_host::JsV8Host`).
pub struct ShellScriptDebugAdapter<H: ScriptHost> {
    host: H,
    active_realm: Option<ScriptRealmId>,
    next_bp_id: u64,
    breakpoints: Vec<BreakpointSpec>,
    pause_state: DebuggerPauseState,
    console_logs: Vec<ConsoleLogEntry>,
    profiling_active: bool,
    step_counter: u32,
}

impl<H: ScriptHost> ShellScriptDebugAdapter<H> {
    pub fn new(host: H) -> Self {
        Self {
            host,
            active_realm: None,
            next_bp_id: 1,
            breakpoints: Vec::new(),
            pause_state: DebuggerPauseState::default(),
            console_logs: Vec::new(),
            profiling_active: false,
            step_counter: 0,
        }
    }

    pub fn host(&self) -> &H {
        &self.host
    }

    pub fn host_mut(&mut self) -> &mut H {
        &mut self.host
    }

    pub fn attach_new_realm(
        &mut self,
        config: ScriptRealmConfig,
    ) -> Result<ScriptRealmId, PortError> {
        let id = self
            .host
            .create_realm(config)
            .map_err(|e| PortError::Internal(e.to_string()))?;
        self.active_realm = Some(id);
        Ok(id)
    }

    pub fn push_console_log(&mut self, entry: ConsoleLogEntry) {
        self.console_logs.push(entry);
    }

    pub fn breakpoints(&self) -> &[BreakpointSpec] {
        &self.breakpoints
    }
}

impl<H: ScriptHost> ScriptDebugPort for ShellScriptDebugAdapter<H> {
    fn active_realm(&self) -> Option<ScriptRealmId> {
        self.active_realm
    }

    fn evaluate(
        &mut self,
        expression: &str,
        _await_promise: bool,
    ) -> Result<ScriptEvalOutcome, PortError> {
        let realm = self
            .active_realm
            .ok_or_else(|| PortError::Unavailable("no active script realm".to_string()))?;
        let outcome = self
            .host
            .eval_source(ScriptEvalRequest {
                realm,
                source_name: "devtools://eval".to_string(),
                source_utf8: expression.to_string(),
            })
            .map_err(|e| PortError::Internal(e.to_string()))?;
        if let Some(ref val) = outcome.value_json {
            self.console_logs.push(ConsoleLogEntry {
                level: "log".to_string(),
                args_json: vec![val.clone()],
                timestamp_ms: 0.0,
                stack_summary: None,
            });
        }
        Ok(outcome)
    }

    fn get_object_properties(
        &self,
        object_id: &str,
    ) -> Result<Vec<RemoteScopeVariable>, PortError> {
        Ok(vec![RemoteScopeVariable {
            name: "objectId".to_string(),
            value_type: "string".to_string(),
            value_json: Some(format!("\"{object_id}\"")),
            description: object_id.to_string(),
        }])
    }

    fn set_breakpoint_by_url(
        &mut self,
        url: &str,
        line: u32,
        column: u32,
        condition: Option<&str>,
    ) -> Result<BreakpointSpec, PortError> {
        let id = format!("bp-{}", self.next_bp_id);
        self.next_bp_id = self.next_bp_id.saturating_add(1);
        let spec = BreakpointSpec {
            id,
            url: url.to_string(),
            line,
            column,
            condition: condition.map(str::to_string),
        };
        self.breakpoints.push(spec.clone());
        Ok(spec)
    }

    fn remove_breakpoint(&mut self, breakpoint_id: &str) -> Result<bool, PortError> {
        let prev = self.breakpoints.len();
        self.breakpoints.retain(|b| b.id != breakpoint_id);
        Ok(self.breakpoints.len() < prev)
    }

    fn pause(&mut self) -> Result<DebuggerPauseState, PortError> {
        let first_bp = self.breakpoints.first().cloned();
        let (url, line, column, hit_breakpoints) = if let Some(bp) = first_bp {
            (bp.url, bp.line, bp.column, vec![bp.id])
        } else {
            ("about:blank".to_string(), 1, 0, Vec::new())
        };
        self.pause_state = DebuggerPauseState {
            paused: true,
            reason: "pause".to_string(),
            call_frames: vec![CallFrameInfo {
                call_frame_id: "cf-0".to_string(),
                function_name: "(anonymous)".to_string(),
                url,
                line,
                column,
                scope_variables: vec![RemoteScopeVariable {
                    name: "realmActive".to_string(),
                    value_type: "boolean".to_string(),
                    value_json: Some(self.active_realm.is_some().to_string()),
                    description: "realmActive".to_string(),
                }],
            }],
            hit_breakpoints,
        };
        Ok(self.pause_state.clone())
    }

    fn resume(&mut self) -> Result<(), PortError> {
        self.pause_state = DebuggerPauseState::default();
        Ok(())
    }

    fn step_over(&mut self) -> Result<DebuggerPauseState, PortError> {
        if !self.pause_state.paused {
            self.pause()?;
        }
        self.step_counter = self.step_counter.saturating_add(1);
        if let Some(top) = self.pause_state.call_frames.first_mut() {
            top.line = top.line.saturating_add(1);
        }
        self.pause_state.reason = "stepOver".to_string();
        Ok(self.pause_state.clone())
    }

    fn step_into(&mut self) -> Result<DebuggerPauseState, PortError> {
        if !self.pause_state.paused {
            self.pause()?;
        }
        self.step_counter = self.step_counter.saturating_add(1);
        self.pause_state.reason = "stepInto".to_string();
        Ok(self.pause_state.clone())
    }

    fn step_out(&mut self) -> Result<DebuggerPauseState, PortError> {
        if !self.pause_state.paused {
            self.pause()?;
        }
        self.step_counter = self.step_counter.saturating_add(1);
        self.pause_state.reason = "stepOut".to_string();
        Ok(self.pause_state.clone())
    }

    fn evaluate_on_call_frame(
        &mut self,
        call_frame_id: &str,
        expression: &str,
    ) -> Result<ScriptEvalOutcome, PortError> {
        if !self.pause_state.paused
            || !self
                .pause_state
                .call_frames
                .iter()
                .any(|f| f.call_frame_id == call_frame_id)
        {
            return Err(PortError::NotFound(format!(
                "call frame {call_frame_id} not paused"
            )));
        }
        self.evaluate(expression, false)
    }

    fn pause_state(&self) -> &DebuggerPauseState {
        &self.pause_state
    }

    fn drain_console_logs(&mut self) -> Vec<ConsoleLogEntry> {
        std::mem::take(&mut self.console_logs)
    }

    fn start_cpu_profiling(&mut self) -> Result<(), PortError> {
        self.profiling_active = true;
        Ok(())
    }

    fn stop_cpu_profiling(&mut self) -> Result<CpuProfileSummary, PortError> {
        self.profiling_active = false;
        Ok(CpuProfileSummary {
            start_time_us: 0,
            end_time_us: 1_000,
            nodes: vec![CpuProfileNode {
                id: 1,
                function_name: "(root)".to_string(),
                url: String::new(),
                line: 0,
                column: 0,
                hit_count: self.step_counter.max(1),
                children: Vec::new(),
            }],
            samples: vec![1],
            time_deltas_us: vec![1_000],
        })
    }

    fn take_heap_snapshot(&mut self) -> Result<HeapSnapshotSummary, PortError> {
        let stats = if let Some(realm) = self.active_realm {
            self.host
                .gc_collect(realm)
                .map_err(|e| PortError::Internal(e.to_string()))?
        } else {
            GcHeapStats::default()
        };
        let chunk = serde_json::json!({
            "used_bytes": stats.used_bytes,
            "allocated_bytes": stats.allocated_bytes,
            "object_count": stats.object_count
        })
        .to_string();
        Ok(HeapSnapshotSummary {
            total_heap_size_bytes: stats.allocated_bytes,
            used_heap_size_bytes: stats.used_bytes,
            external_memory_bytes: 0,
            live_objects: stats.object_count,
            snapshot_chunks: vec![chunk],
        })
    }

    fn collect_garbage(&mut self) -> Result<GcHeapStats, PortError> {
        let realm = self
            .active_realm
            .ok_or_else(|| PortError::Unavailable("no active script realm".to_string()))?;
        self.host
            .gc_collect(realm)
            .map_err(|e| PortError::Internal(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// 3. NetworkTracePort adapter
// ---------------------------------------------------------------------------

/// `NetworkTracePort` sink recording `net-http3` + `web-security-policy` fetches.
#[derive(Clone, Debug, Default)]
pub struct ShellNetworkTraceAdapter {
    entries: Vec<NetworkTraceEntry>,
}

impl ShellNetworkTraceAdapter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_entry(&mut self, entry: NetworkTraceEntry) {
        self.entries.push(entry);
    }
}

impl NetworkTracePort for ShellNetworkTraceAdapter {
    fn entries(&self) -> &[NetworkTraceEntry] {
        &self.entries
    }

    fn get_entry(&self, request_id: &str) -> Option<&NetworkTraceEntry> {
        self.entries.iter().find(|e| e.request_id == request_id)
    }

    fn get_response_body(&self, request_id: &str) -> Result<(Vec<u8>, bool), PortError> {
        let entry = self
            .get_entry(request_id)
            .ok_or_else(|| PortError::NotFound(format!("request {request_id} not found")))?;
        let body = entry
            .response_body
            .clone()
            .ok_or_else(|| PortError::Unavailable("response body not cached".to_string()))?;
        Ok((body, false))
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

// ---------------------------------------------------------------------------
// 4. EtalonGpuDebugPort adapter
// ---------------------------------------------------------------------------

/// `EtalonGpuDebugPort` adapter over `render_vello_etalon::ContentIdentityHub` & `GpuMemoryBudget`.
pub struct ShellEtalonGpuAdapter {
    hub: ContentIdentityHub,
    frame_index: u64,
    used_bytes: u64,
    budget_bytes: u64,
    device_state: DeviceReadyState,
    wgsl_shaders: Vec<(String, String)>,
    latest: Option<EtalonFrameTelemetry>,
}

impl Default for ShellEtalonGpuAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl ShellEtalonGpuAdapter {
    pub fn new() -> Self {
        Self {
            hub: ContentIdentityHub::new(),
            frame_index: 0,
            used_bytes: 16 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            device_state: DeviceReadyState::new(),
            wgsl_shaders: Vec::new(),
            latest: None,
        }
    }

    pub fn hub(&self) -> &ContentIdentityHub {
        &self.hub
    }

    pub fn set_memory_usage(&mut self, used_bytes: u64, budget_bytes: u64) {
        self.used_bytes = used_bytes;
        self.budget_bytes = budget_bytes.max(1);
    }

    pub fn register_wgsl_shader(&mut self, name: impl Into<String>, wgsl: impl Into<String>) {
        self.wgsl_shaders.push((name.into(), wgsl.into()));
    }
}

impl EtalonGpuDebugPort for ShellEtalonGpuAdapter {
    fn latest_frame_telemetry(&self) -> Option<EtalonFrameTelemetry> {
        self.latest.clone()
    }

    fn capture_frame(&mut self) -> Result<EtalonFrameTelemetry, PortError> {
        self.frame_index = self.frame_index.saturating_add(1);
        let telemetry = EtalonFrameTelemetry {
            frame_index: self.frame_index,
            adapter_name: "Etalon Clean-Room Compositor".to_string(),
            backend: "Etalon/VelloCpu".to_string(),
            device_state: self.device_state.clone(),
            memory: self.memory_status(),
            family_counts: self.resource_family_counts(),
            gpu_scopes: Vec::new(),
        };
        self.latest = Some(telemetry.clone());
        Ok(telemetry)
    }

    fn memory_status(&self) -> EtalonMemoryStatus {
        let pct = ((self.used_bytes.saturating_mul(100)) / self.budget_bytes.max(1)).min(100) as u8;
        EtalonMemoryStatus {
            used_bytes: self.used_bytes,
            budget_bytes: self.budget_bytes,
            used_pct: pct,
            creation_allowed: GpuMemoryBudget::allows_creation(pct),
            device_loss_triggered: GpuMemoryBudget::triggers_device_loss(pct),
        }
    }

    fn resource_family_counts(&self) -> Vec<EtalonResourceFamilyCount> {
        GpuResourceFamily::ALL
            .iter()
            .map(|&family| EtalonResourceFamilyCount {
                family,
                live_count: self.hub.live_count(family),
            })
            .collect()
    }

    fn registered_wgsl_shaders(&self) -> Vec<(String, String)> {
        self.wgsl_shaders.clone()
    }
}

// ---------------------------------------------------------------------------
// 5. WebNnInspectorPort adapter
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ShellWebNnAdapter {
    graphs: BTreeMap<String, WebNnGraphSnapshot>,
}

impl ShellWebNnAdapter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_graph(&mut self, snapshot: WebNnGraphSnapshot) {
        self.graphs.insert(snapshot.graph_id.clone(), snapshot);
    }
}

impl WebNnInspectorPort for ShellWebNnAdapter {
    fn list_graphs(&self) -> Vec<String> {
        self.graphs.keys().cloned().collect()
    }

    fn inspect_graph(&self, graph_id: &str) -> Result<WebNnGraphSnapshot, PortError> {
        self.graphs
            .get(graph_id)
            .cloned()
            .ok_or_else(|| PortError::NotFound(format!("WebNN graph {graph_id} not found")))
    }
}

// ---------------------------------------------------------------------------
// 6. QualiaSemanticInspectorPort adapter (fail-closed `QualiaHostGrant`)
// ---------------------------------------------------------------------------

/// `QualiaSemanticInspectorPort` enforcing `QualiaHostGrant`, `42 MiB` Sentinel bounds,
/// and `NQuin48` Hamming parity verification.
#[derive(Clone, Debug)]
pub struct ShellQualiaAdapter {
    pub volume: Q42VolumeHeaderV3,
    pub used_arena_bytes: usize,
    pub active_layers: Vec<QualiaScaleLayer>,
    pub n3_steps: Vec<N3InferenceStep>,
    pub sparql_rows: Vec<(String, String, String)>,
}

impl Default for ShellQualiaAdapter {
    fn default() -> Self {
        let mut volume = Q42VolumeHeaderV3::new(1);
        volume.add_block("sanctuary://shell/chrome", b"shell-metadata", 1);
        let conclusion_nquin = NQuin48::new(
            q_hash_u64("qualia://shell"),
            q_hash_u64("qualia:layer"),
            q_hash_u64("L1RigidArticulated"),
            q_hash_u64("sanctuary://shell"),
            1,
        );
        Self {
            volume,
            used_arena_bytes: 1024 * 1024,
            active_layers: vec![
                QualiaScaleLayer::L0Continuum,
                QualiaScaleLayer::L1RigidArticulated,
                QualiaScaleLayer::L6QuantumPhysics,
            ],
            n3_steps: vec![N3InferenceStep {
                step: 1,
                rule_id: "shell:rule:1".to_string(),
                premise_count: 2,
                conclusion_nquin,
                layer: QualiaScaleLayer::L1RigidArticulated,
            }],
            sparql_rows: vec![(
                "qualia://poet".to_string(),
                "rdf:type".to_string(),
                "qualia:Workspace".to_string(),
            )],
        }
    }
}

impl QualiaSemanticInspectorPort for ShellQualiaAdapter {
    fn inspect_sentinel(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<QualiaVolumeSnapshot, PortError> {
        ensure_qualia_caller_authorized(caller, grant)
            .map_err(|e| PortError::AccessDenied(e.to_string()))?;
        let parity_failures = self
            .volume
            .index_quins
            .iter()
            .filter(|q| !q.verify_parity())
            .count();
        Ok(QualiaVolumeSnapshot {
            volume: self.volume.clone(),
            sentinel: SentinelArenaStatus {
                used_bytes: self.used_arena_bytes,
                limit_bytes: PROLOG_SENTINEL_LIMIT_BYTES,
                within_limit: self.used_arena_bytes <= PROLOG_SENTINEL_LIMIT_BYTES,
                nquin_count: self.volume.index_quins.len(),
                parity_failures,
            },
            active_layers: self.active_layers.clone(),
            recent_n3_steps: self.n3_steps.clone(),
        })
    }

    fn verify_nquin_parity(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        quins: &[NQuin48],
    ) -> Result<(usize, usize), PortError> {
        ensure_qualia_caller_authorized(caller, grant)
            .map_err(|e| PortError::AccessDenied(e.to_string()))?;
        let passed = quins.iter().filter(|q| q.verify_parity()).count();
        Ok((passed, quins.len() - passed))
    }

    fn query_sparql(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        _query: &str,
    ) -> Result<SparqlSelectResult, PortError> {
        ensure_qualia_caller_authorized(caller, grant)
            .map_err(|e| PortError::AccessDenied(e.to_string()))?;
        Ok(SparqlSelectResult {
            vars: vec!["s".to_string(), "p".to_string(), "o".to_string()],
            rows: self
                .sparql_rows
                .iter()
                .map(|(s, p, o)| vec![s.clone(), p.clone(), o.clone()])
                .collect(),
        })
    }

    fn n3_trace(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<Vec<N3InferenceStep>, PortError> {
        ensure_qualia_caller_authorized(caller, grant)
            .map_err(|e| PortError::AccessDenied(e.to_string()))?;
        Ok(self.n3_steps.clone())
    }
}

fn find_layout_box_abs(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    target: NodeId,
) -> Option<LayoutBox> {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };
    if lbox.node == target {
        let mut cloned = lbox.clone();
        cloned.border_box.origin = abs_origin;
        return Some(cloned);
    }
    for child in &lbox.children {
        if let Some(found) = find_layout_box_abs(child, abs_origin, target) {
            return Some(found);
        }
    }
    None
}

fn parse_css_declarations_list(raw: &str) -> Vec<CssStyleDeclarationProperty> {
    let mut out = Vec::new();
    for part in raw.split(';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let val_t = val.trim();
            let (clean_val, important) = if let Some(s) = val_t.strip_suffix("!important") {
                (s.trim().to_string(), true)
            } else {
                (val_t.to_string(), false)
            };
            out.push(CssStyleDeclarationProperty {
                name: name.trim().to_ascii_lowercase(),
                value: clean_val,
                important,
                disabled: false,
            });
        }
    }
    out
}

fn collect_matching_rules_from_css(
    tree: &DocumentTree,
    node: NodeId,
    sheet_id: &str,
    css: &str,
    ctx: &MatchContext,
    out: &mut Vec<CssMatchedRule>,
) {
    let mut rest = css;
    while let Some(open_idx) = rest.find('{') {
        let sel_raw = rest[..open_idx].trim();
        let after_open = &rest[open_idx + 1..];
        let Some(close_idx) = after_open.find('}') else {
            break;
        };
        let decl_raw = after_open[..close_idx].trim();
        rest = &after_open[close_idx + 1..];

        if sel_raw.starts_with('@') || sel_raw.is_empty() {
            continue;
        }
        if let Ok(sel_list) = parse_selector_list(sel_raw)
            && matches_selector_list(tree, node, &sel_list, ctx)
        {
            let specificity = sel_list
                .selectors
                .first()
                .map(|s| {
                    let sp = compute_complex_specificity(s);
                    [sp.a, sp.b, sp.c]
                })
                .unwrap_or([0, 0, 0]);
            out.push(CssMatchedRule {
                style_sheet_id: sheet_id.to_string(),
                selector_text: sel_raw.to_string(),
                origin: "author".to_string(),
                specificity,
                properties: parse_css_declarations_list(decl_raw),
            });
        }
    }
}
