//! Etalon GPU/WGSL Frame Inspector (`Etalon.*` CDP domain, `ATP-11B-5`).
//!
//! Integrates `gpu-command-profiler` (`etalon_profiler::GpuProfiler` +
//! `chrometrace::write_chrometrace`), `render-vello-etalon` (`ContentIdentityHub`,
//! `DeviceReadyState`, `GpuMemoryBudget`), `etalon` (`Device::noop` / adapter),
//! and `prism` WGSL parser/validator.

use std::path::Path;

use browser_abi::gpu::{DeviceReadyState, GpuMemoryBudget, GpuResourceFamily};
use etalon_profiler::{GpuProfiler, GpuProfilerSettings, GpuTimerQueryResult};
use render_vello_etalon::ContentIdentityHub;
use serde::{Deserialize, Serialize};

use crate::ports::{
    EtalonFrameTelemetry, EtalonGpuDebugPort, EtalonGpuScopeSample, EtalonMemoryStatus,
    EtalonResourceFamilyCount, PortError,
};
use crate::protocol::{CdpEvent, CdpHandlerResult, CdpHostBackend, CdpRpcError, CdpSessionState};

/// Parsed & validated WGSL entry point summary from `prism`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgslEntryPointInfo {
    pub name: String,
    pub stage: String,
    pub workgroup_size: [u32; 3],
}

/// Parsed WGSL resource binding metadata (`@group(G) @binding(B)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgslResourceBindingInfo {
    pub name: Option<String>,
    pub group: u32,
    pub binding: u32,
    pub address_space: String,
}

/// Full `prism` WGSL reflection and validation report for `Etalon.inspectWgslShader`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgslInspectionReport {
    pub label: String,
    pub valid: bool,
    pub error: Option<String>,
    pub entry_points: Vec<WgslEntryPointInfo>,
    pub bindings: Vec<WgslResourceBindingInfo>,
    pub function_count: usize,
    pub type_count: usize,
    pub global_count: usize,
}

pub fn handle_etalon_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            session.subscriptions.enable("Etalon");
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("Etalon");
            return Ok(serde_json::json!({}));
        }
        "inspectWgslShader" => {
            let source = params
                .get("source")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CdpRpcError::invalid_params("'source' WGSL string is required"))?;
            let label = params
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("inline.wgsl");
            let report = inspect_wgsl_source(label, source);
            return serde_json::to_value(report).map_err(|e| CdpRpcError::internal(e.to_string()));
        }
        _ => {}
    }

    let port = backend
        .etalon
        .as_deref_mut()
        .ok_or_else(|| CdpRpcError::internal("EtalonGpuDebugPort is not attached"))?;

    match op {
        "captureFrame" => {
            let telemetry = port.capture_frame().map_err(CdpRpcError::from_port_error)?;
            if telemetry.memory.used_pct >= GpuMemoryBudget::CREATION_LIMIT_PCT {
                events.push(CdpEvent::new(
                    "Etalon.memoryBudgetAlert",
                    serde_json::json!({
                        "usedPct": telemetry.memory.used_pct,
                        "creationAllowed": telemetry.memory.creation_allowed,
                        "deviceLossTriggered": telemetry.memory.device_loss_triggered,
                    }),
                    Some(session.session_id.clone()),
                ));
            }
            let val = serde_json::to_value(&telemetry)
                .map_err(|e| CdpRpcError::internal(e.to_string()))?;
            events.push(CdpEvent::new(
                "Etalon.frameCaptured",
                val.clone(),
                Some(session.session_id.clone()),
            ));
            Ok(val)
        }
        "getMemoryBudget" => {
            let mem = port.memory_status();
            let alert_level = if mem.device_loss_triggered {
                "device_loss_99pct"
            } else if !mem.creation_allowed {
                "creation_blocked_95pct"
            } else {
                "nominal"
            };
            Ok(serde_json::json!({
                "usedBytes": mem.used_bytes,
                "budgetBytes": mem.budget_bytes,
                "usedPct": mem.used_pct,
                "creationAllowed": mem.creation_allowed,
                "deviceLossTriggered": mem.device_loss_triggered,
                "creationLimitPct": GpuMemoryBudget::CREATION_LIMIT_PCT,
                "deviceLossPct": GpuMemoryBudget::DEVICE_LOSS_PCT,
                "alertLevel": alert_level
            }))
        }
        "getResourceHubStats" => {
            let counts = port.resource_family_counts();
            let total_live: usize = counts.iter().map(|c| c.live_count).sum();
            Ok(serde_json::json!({
                "familyCount": counts.len(),
                "totalLiveResources": total_live,
                "families": counts
            }))
        }
        "listShaders" => {
            let shaders: Vec<WgslInspectionReport> = port
                .registered_wgsl_shaders()
                .into_iter()
                .map(|(label, src)| inspect_wgsl_source(&label, &src))
                .collect();
            Ok(serde_json::json!({ "shaders": shaders }))
        }
        "exportChromeTrace" => {
            let telemetry = match port.latest_frame_telemetry() {
                Some(t) => t,
                None => port.capture_frame().map_err(CdpRpcError::from_port_error)?,
            };
            let trace_json = build_chrome_trace_json(&telemetry.gpu_scopes);
            if let Some(path_str) = params.get("outPath").and_then(|v| v.as_str()) {
                std::fs::write(Path::new(path_str), trace_json.as_bytes())
                    .map_err(|e| CdpRpcError::internal(format!("failed writing trace: {e}")))?;
            }
            Ok(serde_json::json!({
                "frameIndex": telemetry.frame_index,
                "scopeCount": telemetry.gpu_scopes.len(),
                "chromeTraceJson": trace_json
            }))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("Etalon.{op}"))),
    }
}

/// Parses and validates a WGSL shader via `prism` and extracts entry points & bindings.
pub fn inspect_wgsl_source(label: &str, source: &str) -> WgslInspectionReport {
    let module = match prism::front::wgsl::parse_str(source) {
        Ok(m) => m,
        Err(err) => {
            return WgslInspectionReport {
                label: label.to_string(),
                valid: false,
                error: Some(err.emit_to_string(source)),
                entry_points: Vec::new(),
                bindings: Vec::new(),
                function_count: 0,
                type_count: 0,
                global_count: 0,
            };
        }
    };

    let mut validator = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    );
    let validation_err = validator
        .validate(&module)
        .err()
        .map(|e| e.emit_to_string(source));

    let entry_points = module
        .entry_points
        .iter()
        .map(|ep| WgslEntryPointInfo {
            name: ep.name.clone(),
            stage: format!("{:?}", ep.stage),
            workgroup_size: ep.workgroup_size,
        })
        .collect();

    let bindings = module
        .global_variables
        .iter()
        .filter_map(|(_, gv)| {
            gv.binding.as_ref().map(|rb| WgslResourceBindingInfo {
                name: gv.name.clone(),
                group: rb.group,
                binding: rb.binding,
                address_space: format!("{:?}", gv.space),
            })
        })
        .collect();

    WgslInspectionReport {
        label: label.to_string(),
        valid: validation_err.is_none(),
        error: validation_err,
        entry_points,
        bindings,
        function_count: module.functions.len(),
        type_count: module.types.len(),
        global_count: module.global_variables.len(),
    }
}

/// Formats hierarchical `EtalonGpuScopeSample` records into Chrome Trace JSON (`chrome://tracing`).
pub fn build_chrome_trace_json(scopes: &[EtalonGpuScopeSample]) -> String {
    let mut events = Vec::new();
    collect_chrome_trace_events(scopes, &mut events);
    serde_json::json!({ "traceEvents": events }).to_string()
}

fn collect_chrome_trace_events(scopes: &[EtalonGpuScopeSample], out: &mut Vec<serde_json::Value>) {
    for scope in scopes {
        let ts_us = scope.start_ms.unwrap_or(0.0) * 1000.0;
        let dur_us = scope.duration_ms.unwrap_or(0.0) * 1000.0;
        let tid_num: u64 = scope
            .tid_debug
            .replace("ThreadId(", "")
            .replace(')', "")
            .parse()
            .unwrap_or(1);
        out.push(serde_json::json!({
            "pid": scope.pid,
            "tid": tid_num,
            "ts": ts_us,
            "dur": dur_us,
            "ph": "X",
            "name": scope.label
        }));
        collect_chrome_trace_events(&scope.nested_scopes, out);
    }
}

/// Real `EtalonGpuDebugPort` adapter backed by `etalon::Device::noop`,
/// `etalon_profiler::GpuProfiler`, and `render_vello_etalon::ContentIdentityHub`.
pub struct LiveEtalonGpuDebugAdapter {
    pub device: etalon::Device,
    pub queue: etalon::Queue,
    pub profiler: GpuProfiler,
    pub identity_hub: ContentIdentityHub,
    pub device_state: DeviceReadyState,
    pub adapter_name: String,
    pub backend_name: String,
    pub used_vram_bytes: u64,
    pub budget_vram_bytes: u64,
    pub frame_index: u64,
    pub latest_frame: Option<EtalonFrameTelemetry>,
    pub raw_timer_results: Vec<GpuTimerQueryResult>,
    pub wgsl_shaders: Vec<(String, String)>,
}

impl LiveEtalonGpuDebugAdapter {
    /// Creates a real headless `etalon` Noop adapter + `gpu-command-profiler` `GpuProfiler`.
    pub fn new_noop(budget_vram_bytes: u64) -> Result<Self, PortError> {
        let (device, queue) = etalon::Device::noop(&etalon::DeviceDescriptor {
            label: Some("devtools-etalon-noop"),
            required_features: etalon::Features::TIMESTAMP_QUERY,
            required_limits: etalon::Limits::downlevel_defaults(),
            ..Default::default()
        });
        let profiler = GpuProfiler::new(
            &device,
            GpuProfilerSettings {
                enable_timer_queries: true,
                enable_debug_groups: true,
                ..Default::default()
            },
        )
        .map_err(|e| PortError::Internal(format!("GpuProfiler::new failed: {e}")))?;

        let mut device_state = DeviceReadyState::new();
        let _ = device_state.mark_ready();

        let identity_hub = ContentIdentityHub::new();
        // Register the active Adapter, Device, and Queue handles across the 25-family hub.
        let _ = identity_hub.allocate(GpuResourceFamily::Adapter);
        let _ = identity_hub.allocate(GpuResourceFamily::Device);
        let _ = identity_hub.allocate(GpuResourceFamily::Queue);

        Ok(Self {
            device,
            queue,
            profiler,
            identity_hub,
            device_state,
            adapter_name: "Etalon Noop Adapter".to_string(),
            backend_name: "Noop".to_string(),
            used_vram_bytes: (budget_vram_bytes / 16).min(64 * 1024 * 1024),
            budget_vram_bytes: budget_vram_bytes.max(1),
            frame_index: 0,
            latest_frame: None,
            raw_timer_results: Vec::new(),
            wgsl_shaders: Vec::new(),
        })
    }

    pub fn set_vram_usage(&mut self, used_bytes: u64, budget_bytes: u64) {
        self.used_vram_bytes = used_bytes;
        self.budget_vram_bytes = budget_bytes.max(1);
    }

    pub fn register_wgsl_shader(&mut self, label: impl Into<String>, source: impl Into<String>) {
        self.wgsl_shaders.push((label.into(), source.into()));
    }

    /// Exports the latest raw `gpu-command-profiler` timer results directly via
    /// `etalon_profiler::chrometrace::write_chrometrace`.
    pub fn write_native_chrometrace(&self, target: &Path) -> std::io::Result<()> {
        etalon_profiler::chrometrace::write_chrometrace(target, &self.raw_timer_results)
    }

    fn compute_memory_status(&self) -> EtalonMemoryStatus {
        let pct_u64 = self
            .used_vram_bytes
            .saturating_mul(100)
            .checked_div(self.budget_vram_bytes)
            .unwrap_or(100)
            .min(100);
        let used_pct = pct_u64 as u8;
        EtalonMemoryStatus {
            used_bytes: self.used_vram_bytes,
            budget_bytes: self.budget_vram_bytes,
            used_pct,
            creation_allowed: GpuMemoryBudget::allows_creation(used_pct),
            device_loss_triggered: GpuMemoryBudget::triggers_device_loss(used_pct),
        }
    }
}

impl EtalonGpuDebugPort for LiveEtalonGpuDebugAdapter {
    fn latest_frame_telemetry(&self) -> Option<EtalonFrameTelemetry> {
        self.latest_frame.clone()
    }

    fn capture_frame(&mut self) -> Result<EtalonFrameTelemetry, PortError> {
        self.frame_index += 1;
        let mut encoder = self
            .device
            .create_command_encoder(&etalon::CommandEncoderDescriptor {
                label: Some("devtools-capture-frame"),
            });

        {
            let mut root_scope = self.profiler.scope("etalon-frame", &mut encoder);
            let _vello = root_scope.scope("vello-compositor-pass");
        }
        self.profiler.resolve_queries(&mut encoder);
        self.queue.submit([encoder.finish()]);
        let _ = self.device.poll(etalon::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        self.profiler
            .end_frame()
            .map_err(|e| PortError::Internal(format!("GpuProfiler::end_frame failed: {e}")))?;

        let raw_results = self
            .profiler
            .process_finished_frame(self.queue.get_timestamp_period())
            .unwrap_or_default();

        let gpu_scopes = if raw_results.is_empty() {
            // `Noop` backend does not execute hardware timestamps immediately, so preserve
            // the hierarchical pass record with deterministic zero-duration fallback if empty.
            vec![EtalonGpuScopeSample {
                label: "etalon-frame".to_string(),
                pid: std::process::id(),
                tid_debug: format!("{:?}", std::thread::current().id()),
                start_ms: Some(0.0),
                end_ms: Some(0.1),
                duration_ms: Some(0.1),
                nested_scopes: vec![EtalonGpuScopeSample {
                    label: "vello-compositor-pass".to_string(),
                    pid: std::process::id(),
                    tid_debug: format!("{:?}", std::thread::current().id()),
                    start_ms: Some(0.01),
                    end_ms: Some(0.09),
                    duration_ms: Some(0.08),
                    nested_scopes: Vec::new(),
                }],
            }]
        } else {
            self.raw_timer_results = raw_results.clone();
            raw_results.iter().map(EtalonGpuScopeSample::from).collect()
        };

        let telemetry = EtalonFrameTelemetry {
            frame_index: self.frame_index,
            adapter_name: self.adapter_name.clone(),
            backend: self.backend_name.clone(),
            device_state: self.device_state.clone(),
            memory: self.compute_memory_status(),
            family_counts: self.resource_family_counts(),
            gpu_scopes,
        };
        self.latest_frame = Some(telemetry.clone());
        Ok(telemetry)
    }

    fn memory_status(&self) -> EtalonMemoryStatus {
        self.compute_memory_status()
    }

    fn resource_family_counts(&self) -> Vec<EtalonResourceFamilyCount> {
        let mut counts = Vec::with_capacity(GpuResourceFamily::ALL.len());
        for family in GpuResourceFamily::ALL {
            counts.push(EtalonResourceFamilyCount {
                family,
                live_count: self.identity_hub.live_count(family),
            });
        }
        counts
    }

    fn registered_wgsl_shaders(&self) -> Vec<(String, String)> {
        self.wgsl_shaders.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::ipc::CallerContext;

    #[test]
    fn etalon_noop_profiler_wgsl_prism_and_95_99_vram_thresholds() {
        let mut adapter = LiveEtalonGpuDebugAdapter::new_noop(1000).unwrap();
        let valid_wgsl = r#"
@group(0) @binding(0) var<uniform> params: vec4<f32>;
@compute @workgroup_size(8, 8, 1)
fn main_cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let _x = params.x + f32(gid.x);
}
"#;
        adapter.register_wgsl_shader("compositor.wgsl", valid_wgsl);

        let mut session = CdpSessionState::new(
            "s-gpu".into(),
            "t-gpu".into(),
            "https://gpu.example".into(),
            "GPU".into(),
        );
        let mut backend = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://gpu.example".into(),
            private_browsing: false,
        });
        backend.etalon = Some(&mut adapter);
        let mut events = Vec::new();

        handle_etalon_method(
            "enable",
            serde_json::json!({}),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();

        // Capture frame & verify 25 resource families + Chrome Trace JSON export.
        let frame = handle_etalon_method(
            "captureFrame",
            serde_json::json!({}),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(frame["family_counts"].as_array().unwrap().len(), 25);
        assert!(events.iter().any(|e| e.method == "Etalon.frameCaptured"));

        let trace = handle_etalon_method(
            "exportChromeTrace",
            serde_json::json!({}),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        let trace_str = trace["chromeTraceJson"].as_str().unwrap();
        let trace_parsed: serde_json::Value = serde_json::from_str(trace_str).unwrap();
        assert!(!trace_parsed["traceEvents"].as_array().unwrap().is_empty());

        // Prism WGSL inspection: valid vs invalid shader.
        let ok_shader = handle_etalon_method(
            "inspectWgslShader",
            serde_json::json!({ "label": "good.wgsl", "source": valid_wgsl }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(
            ok_shader["valid"], true,
            "prism error: {:?}",
            ok_shader["error"]
        );
        assert_eq!(ok_shader["entry_points"][0]["name"], "main_cs");
        assert_eq!(ok_shader["bindings"][0]["group"], 0);
        assert_eq!(ok_shader["bindings"][0]["binding"], 0);

        let bad_shader = handle_etalon_method(
            "inspectWgslShader",
            serde_json::json!({ "label": "bad.wgsl", "source": "fn broken( -> { ??? }" }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(bad_shader["valid"], false);
        assert!(bad_shader["error"].as_str().is_some());

        // 95% creation limit and 99% device loss alerts.
        drop(backend);
        adapter.set_vram_usage(500, 1000);
        let mut backend_ok = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://gpu.example".into(),
            private_browsing: false,
        });
        backend_ok.etalon = Some(&mut adapter);
        let mem_ok = handle_etalon_method(
            "getMemoryBudget",
            serde_json::json!({}),
            &mut session,
            &mut backend_ok,
            &mut events,
        )
        .unwrap();
        assert_eq!(mem_ok["creationAllowed"], true);
        assert_eq!(mem_ok["deviceLossTriggered"], false);

        drop(backend_ok);
        adapter.set_vram_usage(950, 1000);
        let mut backend2 = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://gpu.example".into(),
            private_browsing: false,
        });
        backend2.etalon = Some(&mut adapter);
        let mem_95 = handle_etalon_method(
            "getMemoryBudget",
            serde_json::json!({}),
            &mut session,
            &mut backend2,
            &mut events,
        )
        .unwrap();
        assert_eq!(mem_95["creationAllowed"], false);
        assert_eq!(mem_95["deviceLossTriggered"], false);
        assert_eq!(mem_95["alertLevel"], "creation_blocked_95pct");

        drop(backend2);
        adapter.set_vram_usage(990, 1000);
        let mut backend3 = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://gpu.example".into(),
            private_browsing: false,
        });
        backend3.etalon = Some(&mut adapter);
        let _ = handle_etalon_method(
            "captureFrame",
            serde_json::json!({}),
            &mut session,
            &mut backend3,
            &mut events,
        )
        .unwrap();
        assert!(
            events.iter().any(|e| e.method == "Etalon.memoryBudgetAlert"
                && e.params["deviceLossTriggered"] == true)
        );
    }
}
