//! CDP JSON-RPC 2.0 router, loopback-only framing, and `Target` / `Page` /
//! `Emulation` / `Input` multiplexer over `chromiumoxide_cdp` (`ATP-11B-1`).

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, SocketAddr};

use browser_abi::ipc::CallerContext;
use chromiumoxide_cdp::cdp::browser_protocol::emulation::{
    ClearDeviceMetricsOverrideParams, SetDeviceMetricsOverrideParams,
};
use chromiumoxide_cdp::cdp::browser_protocol::input::{
    DispatchKeyEventParams, DispatchMouseEventParams,
};
use chromiumoxide_cdp::cdp::browser_protocol::page::{
    CaptureScreenshotParams, CaptureScreenshotReturns, Frame, FrameId, FrameTree,
    GetFrameTreeReturns, NavigateParams, NavigateReturns, ReloadParams,
};
use chromiumoxide_cdp::cdp::browser_protocol::target::{
    AttachToTargetParams, AttachToTargetReturns, CloseTargetParams, CloseTargetReturns,
    CreateTargetParams, CreateTargetReturns, DetachFromTargetParams, EventAttachedToTarget,
    EventDetachedFromTarget, EventReceivedMessageFromTarget, GetTargetsReturns, SessionId,
    TargetId, TargetInfo,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
struct SendMessageToTargetParams {
    #[serde(rename = "sessionId")]
    session_id: Option<SessionId>,
    message: String,
    #[serde(rename = "targetId")]
    #[allow(dead_code)]
    target_id: Option<TargetId>,
}
use host_capabilities::qualia_bridge::QualiaHostGrant;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ports::{
    DomCssDebugPort, EtalonGpuDebugPort, NetworkTracePort, PortError, QualiaSemanticInspectorPort,
    ScriptDebugPort, WebNnInspectorPort,
};

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
pub const JSONRPC_INTERNAL_ERROR: i64 = -32603;
pub const CDP_CAPABILITY_DENIED: i64 = -32000;

/// Incoming CDP JSON-RPC 2.0 request envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CdpRequest {
    pub id: u64,
    pub method: String,
    #[serde(default = "default_empty_object")]
    pub params: serde_json::Value,
    #[serde(rename = "sessionId", default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

fn default_empty_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

/// JSON-RPC 2.0 error payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

impl CdpRpcError {
    pub fn method_not_found(method: &str) -> Self {
        Self {
            code: JSONRPC_METHOD_NOT_FOUND,
            message: format!("'{method}' wasn't found"),
            data: None,
        }
    }

    pub fn invalid_params(reason: impl Into<String>) -> Self {
        Self {
            code: JSONRPC_INVALID_PARAMS,
            message: reason.into(),
            data: None,
        }
    }

    pub fn internal(reason: impl Into<String>) -> Self {
        Self {
            code: JSONRPC_INTERNAL_ERROR,
            message: reason.into(),
            data: None,
        }
    }

    pub fn capability_denied(reason: impl Into<String>) -> Self {
        Self {
            code: CDP_CAPABILITY_DENIED,
            message: reason.into(),
            data: None,
        }
    }

    pub fn from_port_error(err: PortError) -> Self {
        match err {
            PortError::AccessDenied(msg) => Self::capability_denied(msg),
            PortError::InvalidArgument(msg) => Self::invalid_params(msg),
            PortError::NotFound(msg) | PortError::Unavailable(msg) | PortError::Internal(msg) => {
                Self::internal(msg)
            }
        }
    }
}

pub type CdpHandlerResult = Result<serde_json::Value, CdpRpcError>;

/// Outgoing CDP JSON-RPC 2.0 response envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CdpResponse {
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<CdpRpcError>,
    #[serde(rename = "sessionId", skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

impl CdpResponse {
    pub fn ok(id: u64, session_id: Option<String>, result: serde_json::Value) -> Self {
        Self {
            id,
            result: Some(result),
            error: None,
            session_id,
        }
    }

    pub fn err(id: u64, session_id: Option<String>, error: CdpRpcError) -> Self {
        Self {
            id,
            result: None,
            error: Some(error),
            session_id,
        }
    }
}

/// Outgoing asynchronous CDP event envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CdpEvent {
    pub method: String,
    pub params: serde_json::Value,
    #[serde(rename = "sessionId", skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

impl CdpEvent {
    pub fn new(
        method: impl Into<String>,
        params: serde_json::Value,
        session_id: Option<String>,
    ) -> Self {
        Self {
            method: method.into(),
            params,
            session_id,
        }
    }

    pub fn domain(&self) -> &str {
        self.method.split('.').next().unwrap_or("")
    }
}

/// Errors returned by loopback-only CDP transport framing.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LoopbackTransportError {
    #[error("refusing non-loopback CDP bind address '{0}' (strictly 127.0.0.1 / ::1 only)")]
    NonLoopbackAddress(String),
    #[error("invalid socket address '{0}': {1}")]
    InvalidAddress(String, String),
    #[error("JSON-RPC frame decode error: {0}")]
    Json(String),
}

/// Validated loopback-only bind endpoint (`127.0.0.1` or `::1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopbackEndpoint {
    addr: SocketAddr,
}

impl LoopbackEndpoint {
    pub fn parse(raw: &str) -> Result<Self, LoopbackTransportError> {
        let trimmed = raw.trim();
        let addr: SocketAddr = trimmed.parse().map_err(|e: std::net::AddrParseError| {
            LoopbackTransportError::InvalidAddress(trimmed.to_string(), e.to_string())
        })?;
        Self::from_socket_addr(addr)
    }

    pub fn from_socket_addr(addr: SocketAddr) -> Result<Self, LoopbackTransportError> {
        let is_loopback = match addr.ip() {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => v6.is_loopback(),
        };
        if !is_loopback {
            return Err(LoopbackTransportError::NonLoopbackAddress(addr.to_string()));
        }
        Ok(Self { addr })
    }

    pub fn socket_addr(&self) -> SocketAddr {
        self.addr
    }
}

/// Decodes a UTF-8 JSON-RPC request frame.
pub fn decode_cdp_request(frame_json: &str) -> Result<CdpRequest, CdpRpcError> {
    serde_json::from_str::<CdpRequest>(frame_json).map_err(|err| CdpRpcError {
        code: JSONRPC_PARSE_ERROR,
        message: format!("invalid CDP JSON-RPC request: {err}"),
        data: None,
    })
}

/// Encodes a JSON-RPC response frame.
pub fn encode_cdp_response(response: &CdpResponse) -> Result<String, LoopbackTransportError> {
    serde_json::to_string(response).map_err(|e| LoopbackTransportError::Json(e.to_string()))
}

/// Encodes a JSON-RPC event frame.
pub fn encode_cdp_event(event: &CdpEvent) -> Result<String, LoopbackTransportError> {
    serde_json::to_string(event).map_err(|e| LoopbackTransportError::Json(e.to_string()))
}

/// Per-session enabled CDP domains for event subscription filtering.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DomainSubscriptions {
    pub enabled_domains: BTreeSet<String>,
}

impl DomainSubscriptions {
    pub fn enable(&mut self, domain: &str) {
        self.enabled_domains.insert(domain.to_string());
    }

    pub fn disable(&mut self, domain: &str) {
        self.enabled_domains.remove(domain);
    }

    pub fn is_enabled(&self, domain: &str) -> bool {
        domain == "Target" || self.enabled_domains.contains(domain)
    }
}

/// Emulated device metrics set by `Emulation.setDeviceMetricsOverride`.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceMetricsOverride {
    pub width: i64,
    pub height: i64,
    pub device_scale_factor: f64,
    pub mobile: bool,
}

/// Dispatched synthetic input event captured for headless verification.
#[derive(Clone, Debug, PartialEq)]
pub enum RecordedInputDispatch {
    Key {
        kind: String,
        key: Option<String>,
        text: Option<String>,
        modifiers: i64,
    },
    Mouse {
        kind: String,
        x: f64,
        y: f64,
        button: Option<String>,
        click_count: Option<i64>,
    },
}

/// Per-target inspected page/session state.
#[derive(Clone, Debug)]
pub struct CdpSessionState {
    pub session_id: String,
    pub target_id: String,
    pub frame_id: String,
    pub loader_id: String,
    pub url: String,
    pub title: String,
    pub subscriptions: DomainSubscriptions,
    pub device_metrics: Option<DeviceMetricsOverride>,
    pub dispatched_inputs: Vec<RecordedInputDispatch>,
    pub last_screenshot_png_b64: String,
    pub reload_count: u64,
    pub known_dom_nodes: BTreeSet<i64>,
    pub cpu_profiling_active: bool,
    pub last_seen_network_count: usize,
}

impl CdpSessionState {
    pub fn new(session_id: String, target_id: String, url: String, title: String) -> Self {
        Self {
            session_id,
            target_id: target_id.clone(),
            frame_id: format!("frame-{target_id}"),
            loader_id: format!("loader-{target_id}-1"),
            url,
            title,
            subscriptions: DomainSubscriptions::default(),
            device_metrics: None,
            dispatched_inputs: Vec::new(),
            last_screenshot_png_b64:
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                    .to_string(),
            reload_count: 0,
            known_dom_nodes: BTreeSet::new(),
            cpu_profiling_active: false,
            last_seen_network_count: 0,
        }
    }
}

/// Target descriptor tracked by `CdpRouter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InspectedTarget {
    pub target_id: String,
    pub target_type: String,
    pub title: String,
    pub url: String,
    pub attached_sessions: BTreeSet<String>,
}

/// Mutable host adapter bundle passed into `CdpRouter::dispatch`.
pub struct CdpHostBackend<'a> {
    pub dom_css: Option<&'a mut dyn DomCssDebugPort>,
    pub script: Option<&'a mut dyn ScriptDebugPort>,
    pub network: Option<&'a mut dyn NetworkTracePort>,
    pub etalon: Option<&'a mut dyn EtalonGpuDebugPort>,
    pub webnn: Option<&'a dyn WebNnInspectorPort>,
    pub qualia: Option<&'a dyn QualiaSemanticInspectorPort>,
    pub caller: CallerContext,
    pub qualia_grant: Option<QualiaHostGrant>,
}

impl<'a> CdpHostBackend<'a> {
    pub fn minimal(caller: CallerContext) -> Self {
        Self {
            dom_css: None,
            script: None,
            network: None,
            etalon: None,
            webnn: None,
            qualia: None,
            caller,
            qualia_grant: None,
        }
    }
}

/// Top-level CDP JSON-RPC 2.0 router & multi-target session multiplexer.
#[derive(Debug)]
pub struct CdpRouter {
    next_target_seq: u64,
    next_session_seq: u64,
    default_target_id: String,
    targets: BTreeMap<String, InspectedTarget>,
    sessions: BTreeMap<String, CdpSessionState>,
    pending_events: Vec<CdpEvent>,
}

impl Default for CdpRouter {
    fn default() -> Self {
        Self::new("about:blank", "Clean-Room Browser")
    }
}

impl CdpRouter {
    pub fn new(initial_url: impl Into<String>, initial_title: impl Into<String>) -> Self {
        let target_id = "target-1".to_string();
        let mut targets = BTreeMap::new();
        targets.insert(
            target_id.clone(),
            InspectedTarget {
                target_id: target_id.clone(),
                target_type: "page".to_string(),
                title: initial_title.into(),
                url: initial_url.into(),
                attached_sessions: BTreeSet::new(),
            },
        );
        Self {
            next_target_seq: 2,
            next_session_seq: 1,
            default_target_id: target_id,
            targets,
            sessions: BTreeMap::new(),
            pending_events: Vec::new(),
        }
    }

    pub fn default_target_id(&self) -> &str {
        &self.default_target_id
    }

    pub fn session(&self, session_id: &str) -> Option<&CdpSessionState> {
        self.sessions.get(session_id)
    }

    pub fn session_mut(&mut self, session_id: &str) -> Option<&mut CdpSessionState> {
        self.sessions.get_mut(session_id)
    }

    pub fn drain_events(&mut self) -> Vec<CdpEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Parses and dispatches a raw JSON-RPC 2.0 request frame, returning the response
    /// plus any subscription-filtered events generated by the command.
    pub fn handle_json_frame(
        &mut self,
        raw_json: &str,
        backend: &mut CdpHostBackend<'_>,
    ) -> (CdpResponse, Vec<CdpEvent>) {
        match decode_cdp_request(raw_json) {
            Ok(req) => self.dispatch(req, backend),
            Err(err) => (CdpResponse::err(0, None, err), Vec::new()),
        }
    }

    /// Dispatches a typed `CdpRequest` to `Target`, `Page`, `Emulation`, `Input`,
    /// `DOM`, `CSS`, `Debugger`, `Runtime`, `Profiler`, `HeapProfiler`, `Network`,
    /// `Etalon`, `WebNN`, or `Qualia`.
    pub fn dispatch(
        &mut self,
        req: CdpRequest,
        backend: &mut CdpHostBackend<'_>,
    ) -> (CdpResponse, Vec<CdpEvent>) {
        let session_id_opt = req.session_id.clone();
        let mut raw_events = Vec::new();

        let result = match req.method.as_str() {
            "Browser.getVersion" => Ok(serde_json::json!({
                "protocolVersion": "1.3",
                "product": "CleanRoomBrowser/0.1.0",
                "revision": format!("cdp-{:?}", chromiumoxide_cdp::CURRENT_REVISION),
                "userAgent": "CleanRoomBrowser/0.1 (Etalon)",
                "jsVersion": "V8-158.1"
            })),
            "Target.getTargets" => self.handle_get_targets(),
            "Target.createTarget" => self.handle_create_target(req.params),
            "Target.closeTarget" => self.handle_close_target(req.params),
            "Target.attachToTarget" => self.handle_attach_to_target(req.params, &mut raw_events),
            "Target.detachFromTarget" => {
                self.handle_detach_from_target(req.params, &mut raw_events)
            }
            "Target.sendMessageToTarget" => {
                return self.handle_send_message_to_target(req.id, req.params, backend);
            }
            _ => {
                if !is_known_session_method(&req.method) {
                    Err(CdpRpcError::method_not_found(&req.method))
                } else {
                    let target_session_id = match self.resolve_session_id(session_id_opt.as_deref())
                    {
                        Ok(sid) => sid,
                        Err(err) => {
                            return (CdpResponse::err(req.id, session_id_opt, err), Vec::new());
                        }
                    };
                    self.dispatch_for_session(
                        &target_session_id,
                        &req.method,
                        req.params,
                        backend,
                        &mut raw_events,
                    )
                }
            }
        };

        let filtered = self.filter_and_store_events(raw_events);
        let resp = match result {
            Ok(val) => CdpResponse::ok(req.id, session_id_opt, val),
            Err(err) => CdpResponse::err(req.id, session_id_opt, err),
        };
        (resp, filtered)
    }

    fn resolve_session_id(&self, explicit: Option<&str>) -> Result<String, CdpRpcError> {
        if let Some(sid) = explicit {
            if self.sessions.contains_key(sid) {
                return Ok(sid.to_string());
            }
            return Err(CdpRpcError::invalid_params(format!(
                "unknown CDP sessionId '{sid}'"
            )));
        }
        if let Some(sid) = self
            .targets
            .get(&self.default_target_id)
            .and_then(|t| t.attached_sessions.iter().next())
        {
            return Ok(sid.clone());
        }
        Err(CdpRpcError::invalid_params(
            "no attached target session; call Target.attachToTarget first",
        ))
    }

    fn dispatch_for_session(
        &mut self,
        session_id: &str,
        method: &str,
        params: serde_json::Value,
        backend: &mut CdpHostBackend<'_>,
        events: &mut Vec<CdpEvent>,
    ) -> CdpHandlerResult {
        let mut session = self.sessions.get(session_id).cloned().ok_or_else(|| {
            CdpRpcError::invalid_params(format!("unknown session '{session_id}'"))
        })?;

        let (domain, op) = method
            .split_once('.')
            .ok_or_else(|| CdpRpcError::method_not_found(method))?;

        let outcome = match domain {
            "Page" => self.handle_page(op, params, &mut session, events),
            "Emulation" => self.handle_emulation(op, params, &mut session),
            "Input" => self.handle_input(op, params, &mut session),
            "DOM" => crate::dom_css::handle_dom_method(op, params, &mut session, backend, events),
            "CSS" => crate::dom_css::handle_css_method(op, params, &mut session, backend, events),
            "Debugger" => {
                crate::v8_debug::handle_debugger_method(op, params, &mut session, backend, events)
            }
            "Runtime" => {
                crate::v8_debug::handle_runtime_method(op, params, &mut session, backend, events)
            }
            "Profiler" => {
                crate::v8_debug::handle_profiler_method(op, params, &mut session, backend, events)
            }
            "HeapProfiler" => crate::v8_debug::handle_heap_profiler_method(
                op,
                params,
                &mut session,
                backend,
                events,
            ),
            "Network" => {
                crate::network::handle_network_method(op, params, &mut session, backend, events)
            }
            "Etalon" => {
                crate::etalon_gpu::handle_etalon_method(op, params, &mut session, backend, events)
            }
            "WebNN" => crate::webnn::handle_webnn_method(op, params, &mut session, backend, events),
            "Qualia" => {
                crate::qualia::handle_qualia_method(op, params, &mut session, backend, events)
            }
            _ => Err(CdpRpcError::method_not_found(method)),
        };

        if let Some(target) = self.targets.get_mut(&session.target_id) {
            target.url = session.url.clone();
            target.title = session.title.clone();
        }
        self.sessions.insert(session_id.to_string(), session);
        outcome
    }

    fn filter_and_store_events(&mut self, events: Vec<CdpEvent>) -> Vec<CdpEvent> {
        let mut emitted = Vec::new();
        for ev in events {
            let domain = ev.domain();
            let allowed = match &ev.session_id {
                Some(sid) => self
                    .sessions
                    .get(sid)
                    .is_some_and(|s| s.subscriptions.is_enabled(domain)),
                None => true,
            };
            if allowed {
                emitted.push(ev.clone());
                self.pending_events.push(ev);
            }
        }
        emitted
    }

    fn handle_get_targets(&self) -> CdpHandlerResult {
        let target_infos: Vec<TargetInfo> = self
            .targets
            .values()
            .map(|t| {
                TargetInfo::builder()
                    .target_id(TargetId::from(t.target_id.clone()))
                    .r#type(t.target_type.clone())
                    .title(t.title.clone())
                    .url(t.url.clone())
                    .attached(!t.attached_sessions.is_empty())
                    .can_access_opener(false)
                    .build()
                    .expect("TargetInfo required fields")
            })
            .collect();
        serde_json::to_value(GetTargetsReturns::new(target_infos))
            .map_err(|e| CdpRpcError::internal(e.to_string()))
    }

    fn handle_create_target(&mut self, params: serde_json::Value) -> CdpHandlerResult {
        let parsed: CreateTargetParams = serde_json::from_value(params)
            .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
        let target_id = format!("target-{}", self.next_target_seq);
        self.next_target_seq += 1;
        self.targets.insert(
            target_id.clone(),
            InspectedTarget {
                target_id: target_id.clone(),
                target_type: "page".to_string(),
                title: parsed.url.clone(),
                url: parsed.url,
                attached_sessions: BTreeSet::new(),
            },
        );
        serde_json::to_value(CreateTargetReturns::new(TargetId::from(target_id)))
            .map_err(|e| CdpRpcError::internal(e.to_string()))
    }

    fn handle_close_target(&mut self, params: serde_json::Value) -> CdpHandlerResult {
        let parsed: CloseTargetParams = serde_json::from_value(params)
            .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
        let tid: String = parsed.target_id.into();
        let existed = if let Some(target) = self.targets.remove(&tid) {
            for sid in target.attached_sessions {
                self.sessions.remove(&sid);
            }
            true
        } else {
            false
        };
        let _ = existed;
        serde_json::to_value(CloseTargetReturns {})
            .map_err(|e| CdpRpcError::internal(e.to_string()))
    }

    fn handle_attach_to_target(
        &mut self,
        params: serde_json::Value,
        events: &mut Vec<CdpEvent>,
    ) -> CdpHandlerResult {
        let parsed: AttachToTargetParams = serde_json::from_value(params)
            .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
        let tid: String = parsed.target_id.into();
        let target = self
            .targets
            .get_mut(&tid)
            .ok_or_else(|| CdpRpcError::invalid_params(format!("unknown targetId '{tid}'")))?;

        let session_id = format!("session-{}", self.next_session_seq);
        self.next_session_seq += 1;
        target.attached_sessions.insert(session_id.clone());

        let session_state = CdpSessionState::new(
            session_id.clone(),
            target.target_id.clone(),
            target.url.clone(),
            target.title.clone(),
        );
        self.sessions.insert(session_id.clone(), session_state);

        let info = TargetInfo::builder()
            .target_id(TargetId::from(target.target_id.clone()))
            .r#type(target.target_type.clone())
            .title(target.title.clone())
            .url(target.url.clone())
            .attached(true)
            .can_access_opener(false)
            .build()
            .expect("TargetInfo required fields");
        let attached_event = EventAttachedToTarget {
            session_id: SessionId::from(session_id.clone()),
            target_info: info,
            waiting_for_debugger: false,
        };
        if let Ok(val) = serde_json::to_value(attached_event) {
            events.push(CdpEvent::new("Target.attachedToTarget", val, None));
        }

        serde_json::to_value(AttachToTargetReturns::new(SessionId::from(session_id)))
            .map_err(|e| CdpRpcError::internal(e.to_string()))
    }

    fn handle_detach_from_target(
        &mut self,
        params: serde_json::Value,
        events: &mut Vec<CdpEvent>,
    ) -> CdpHandlerResult {
        let parsed: DetachFromTargetParams = serde_json::from_value(params)
            .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
        let sid: String = parsed
            .session_id
            .ok_or_else(|| CdpRpcError::invalid_params("sessionId is required"))?
            .into();
        let session = self
            .sessions
            .remove(&sid)
            .ok_or_else(|| CdpRpcError::invalid_params(format!("unknown sessionId '{sid}'")))?;
        if let Some(target) = self.targets.get_mut(&session.target_id) {
            target.attached_sessions.remove(&sid);
        }
        let detached = EventDetachedFromTarget {
            session_id: SessionId::from(sid),
        };
        if let Ok(val) = serde_json::to_value(detached) {
            events.push(CdpEvent::new("Target.detachedFromTarget", val, None));
        }
        Ok(serde_json::json!({}))
    }

    fn handle_send_message_to_target(
        &mut self,
        outer_id: u64,
        params: serde_json::Value,
        backend: &mut CdpHostBackend<'_>,
    ) -> (CdpResponse, Vec<CdpEvent>) {
        let parsed: SendMessageToTargetParams = match serde_json::from_value(params) {
            Ok(p) => p,
            Err(e) => {
                return (
                    CdpResponse::err(outer_id, None, CdpRpcError::invalid_params(e.to_string())),
                    Vec::new(),
                );
            }
        };
        let sid: Option<String> = parsed.session_id.map(Into::into);
        let mut inner_req = match decode_cdp_request(&parsed.message) {
            Ok(r) => r,
            Err(err) => return (CdpResponse::err(outer_id, None, err), Vec::new()),
        };
        if inner_req.session_id.is_none() {
            inner_req.session_id = sid.clone();
        }
        let (inner_resp, mut inner_events) = self.dispatch(inner_req, backend);
        if let (Some(session_str), Ok(payload)) = (sid, serde_json::to_string(&inner_resp)) {
            let relayed = EventReceivedMessageFromTarget {
                session_id: SessionId::from(session_str),
                message: payload,
            };
            if let Ok(val) = serde_json::to_value(relayed) {
                let ev = CdpEvent::new("Target.receivedMessageFromTarget", val, None);
                self.pending_events.push(ev.clone());
                inner_events.push(ev);
            }
        }
        (
            CdpResponse::ok(outer_id, None, serde_json::json!({})),
            inner_events,
        )
    }

    fn handle_page(
        &self,
        op: &str,
        params: serde_json::Value,
        session: &mut CdpSessionState,
        events: &mut Vec<CdpEvent>,
    ) -> CdpHandlerResult {
        match op {
            "enable" => {
                session.subscriptions.enable("Page");
                Ok(serde_json::json!({}))
            }
            "disable" => {
                session.subscriptions.disable("Page");
                Ok(serde_json::json!({}))
            }
            "navigate" => {
                let parsed: NavigateParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session.url = parsed.url.clone();
                session.reload_count += 1;
                session.loader_id =
                    format!("loader-{}-{}", session.target_id, session.reload_count);
                events.push(CdpEvent::new(
                    "Page.frameNavigated",
                    serde_json::json!({
                        "frame": {
                            "id": session.frame_id,
                            "loaderId": session.loader_id,
                            "url": session.url,
                            "securityOrigin": session.url,
                            "mimeType": "text/html"
                        }
                    }),
                    Some(session.session_id.clone()),
                ));
                events.push(CdpEvent::new(
                    "Page.loadEventFired",
                    serde_json::json!({ "timestamp": session.reload_count as f64 }),
                    Some(session.session_id.clone()),
                ));
                serde_json::to_value(NavigateReturns::new(FrameId::from(
                    session.frame_id.clone(),
                )))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
            }
            "reload" => {
                let _parsed: ReloadParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session.reload_count += 1;
                events.push(CdpEvent::new(
                    "Page.loadEventFired",
                    serde_json::json!({ "timestamp": session.reload_count as f64 }),
                    Some(session.session_id.clone()),
                ));
                Ok(serde_json::json!({}))
            }
            "captureScreenshot" => {
                let _parsed: CaptureScreenshotParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                serde_json::to_value(CaptureScreenshotReturns::new(
                    session.last_screenshot_png_b64.clone(),
                ))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
            }
            "getFrameTree" => {
                let frame = Frame::builder()
                    .id(FrameId::from(session.frame_id.clone()))
                    .loader_id(session.loader_id.clone())
                    .url(session.url.clone())
                    .domain_and_registry("")
                    .security_origin(session.url.clone())
                    .mime_type("text/html")
                    .build()
                    .expect("Frame required fields");
                let tree = FrameTree::new(frame);
                serde_json::to_value(GetFrameTreeReturns::new(tree))
                    .map_err(|e| CdpRpcError::internal(e.to_string()))
            }
            _ => Err(CdpRpcError::method_not_found(&format!("Page.{op}"))),
        }
    }

    fn handle_emulation(
        &self,
        op: &str,
        params: serde_json::Value,
        session: &mut CdpSessionState,
    ) -> CdpHandlerResult {
        match op {
            "setDeviceMetricsOverride" => {
                let parsed: SetDeviceMetricsOverrideParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session.device_metrics = Some(DeviceMetricsOverride {
                    width: parsed.width,
                    height: parsed.height,
                    device_scale_factor: parsed.device_scale_factor,
                    mobile: parsed.mobile,
                });
                Ok(serde_json::json!({}))
            }
            "clearDeviceMetricsOverride" => {
                let _parsed: ClearDeviceMetricsOverrideParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session.device_metrics = None;
                Ok(serde_json::json!({}))
            }
            _ => Err(CdpRpcError::method_not_found(&format!("Emulation.{op}"))),
        }
    }

    fn handle_input(
        &self,
        op: &str,
        params: serde_json::Value,
        session: &mut CdpSessionState,
    ) -> CdpHandlerResult {
        match op {
            "dispatchKeyEvent" => {
                let parsed: DispatchKeyEventParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session.dispatched_inputs.push(RecordedInputDispatch::Key {
                    kind: format!("{:?}", parsed.r#type),
                    key: parsed.key,
                    text: parsed.text,
                    modifiers: parsed.modifiers.unwrap_or(0),
                });
                Ok(serde_json::json!({}))
            }
            "dispatchMouseEvent" => {
                let parsed: DispatchMouseEventParams = serde_json::from_value(params)
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
                session
                    .dispatched_inputs
                    .push(RecordedInputDispatch::Mouse {
                        kind: format!("{:?}", parsed.r#type),
                        x: parsed.x,
                        y: parsed.y,
                        button: parsed.button.map(|b| format!("{b:?}")),
                        click_count: parsed.click_count,
                    });
                Ok(serde_json::json!({}))
            }
            _ => Err(CdpRpcError::method_not_found(&format!("Input.{op}"))),
        }
    }
}

fn is_known_session_method(method: &str) -> bool {
    let Some((domain, op)) = method.split_once('.') else {
        return false;
    };
    matches!(
        (domain, op),
        (
            "Page",
            "enable" | "disable" | "navigate" | "reload" | "captureScreenshot" | "getFrameTree"
        ) | (
            "Emulation",
            "setDeviceMetricsOverride" | "clearDeviceMetricsOverride"
        ) | ("Input", "dispatchKeyEvent" | "dispatchMouseEvent")
            | (
                "DOM",
                "enable"
                    | "disable"
                    | "getDocument"
                    | "requestChildNodes"
                    | "querySelector"
                    | "querySelectorAll"
                    | "setAttributeValue"
                    | "removeNode"
                    | "getOuterHTML"
                    | "getBoxModel"
                    | "highlightNode"
                    | "hideHighlight"
            )
            | (
                "CSS",
                "enable"
                    | "disable"
                    | "getMatchedStylesForNode"
                    | "getComputedStyleForNode"
                    | "getInlineStylesForNode"
                    | "setStyleTexts"
                    | "addRule"
            )
            | (
                "Debugger",
                "enable"
                    | "disable"
                    | "setBreakpointByUrl"
                    | "removeBreakpoint"
                    | "pause"
                    | "resume"
                    | "stepOver"
                    | "stepInto"
                    | "stepOut"
                    | "evaluateOnCallFrame"
            )
            | (
                "Runtime",
                "enable" | "disable" | "evaluate" | "getProperties"
            )
            | ("Profiler", "enable" | "disable" | "start" | "stop")
            | (
                "HeapProfiler",
                "enable" | "disable" | "takeHeapSnapshot" | "collectGarbage"
            )
            | (
                "Network",
                "enable"
                    | "disable"
                    | "flushWaterfallEvents"
                    | "getWaterfall"
                    | "getResponseBody"
                    | "clearBrowserCache"
                    | "clearBrowserCookies"
                    | "clearTrace"
            )
            | (
                "Etalon",
                "enable"
                    | "disable"
                    | "inspectWgslShader"
                    | "captureFrame"
                    | "getMemoryBudget"
                    | "getResourceHubStats"
                    | "listShaders"
                    | "exportChromeTrace"
            )
            | (
                "WebNN",
                "enable"
                    | "disable"
                    | "listGraphs"
                    | "inspectGraph"
                    | "getTensorStats"
                    | "verifyAccuracy"
            )
            | (
                "Qualia",
                "enable"
                    | "disable"
                    | "inspectSentinel"
                    | "verifyNquinParity"
                    | "querySparql"
                    | "n3Trace"
            )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_caller() -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-test".to_string(),
            pipeline: "pipe-test".to_string(),
            navigation_epoch: [2; 16],
            origin: "https://example.org".to_string(),
            private_browsing: false,
        }
    }

    #[test]
    fn loopback_endpoint_rejects_wildcard_and_external_ips() {
        assert!(LoopbackEndpoint::parse("127.0.0.1:9222").is_ok());
        assert!(LoopbackEndpoint::parse("[::1]:9222").is_ok());
        assert!(matches!(
            LoopbackEndpoint::parse("0.0.0.0:9222"),
            Err(LoopbackTransportError::NonLoopbackAddress(_))
        ));
        assert!(matches!(
            LoopbackEndpoint::parse("192.168.1.50:9222"),
            Err(LoopbackTransportError::NonLoopbackAddress(_))
        ));
    }

    #[test]
    fn router_handles_unknown_method_and_session_multiplexing() {
        let mut router = CdpRouter::new("https://example.org", "Example");
        let mut backend = CdpHostBackend::minimal(test_caller());

        // Unknown method returns JSON-RPC -32601.
        let (resp, _) = router.dispatch(
            CdpRequest {
                id: 1,
                method: "NoSuchDomain.noSuchMethod".to_string(),
                params: serde_json::json!({}),
                session_id: None,
            },
            &mut backend,
        );
        assert_eq!(
            resp.error.as_ref().map(|e| e.code),
            Some(JSONRPC_METHOD_NOT_FOUND)
        );

        // Target.getTargets + Target.attachToTarget + subscription filtering.
        let (targets_resp, _) = router.dispatch(
            CdpRequest {
                id: 2,
                method: "Target.getTargets".to_string(),
                params: serde_json::json!({}),
                session_id: None,
            },
            &mut backend,
        );
        let parsed_targets: GetTargetsReturns =
            serde_json::from_value(targets_resp.result.unwrap()).unwrap();
        assert_eq!(parsed_targets.target_infos.len(), 1);
        let tid = parsed_targets.target_infos[0].target_id.clone();

        let (attach_resp, attach_events) = router.dispatch(
            CdpRequest {
                id: 3,
                method: "Target.attachToTarget".to_string(),
                params: serde_json::json!({ "targetId": tid, "flatten": true }),
                session_id: None,
            },
            &mut backend,
        );
        assert_eq!(attach_events.len(), 1);
        let attach_ret: AttachToTargetReturns =
            serde_json::from_value(attach_resp.result.unwrap()).unwrap();
        let sid: String = attach_ret.session_id.into();

        // Before Page.enable, Page.navigate should not emit Page events to the session.
        let (_, nav_events_before) = router.dispatch(
            CdpRequest {
                id: 4,
                method: "Page.navigate".to_string(),
                params: serde_json::json!({ "url": "https://example.org/one" }),
                session_id: Some(sid.clone()),
            },
            &mut backend,
        );
        assert!(nav_events_before.is_empty());

        // After Page.enable, Page.navigate emits Page.frameNavigated + Page.loadEventFired.
        let _ = router.dispatch(
            CdpRequest {
                id: 5,
                method: "Page.enable".to_string(),
                params: serde_json::json!({}),
                session_id: Some(sid.clone()),
            },
            &mut backend,
        );
        let (_, nav_events_after) = router.dispatch(
            CdpRequest {
                id: 6,
                method: "Page.navigate".to_string(),
                params: serde_json::json!({ "url": "https://example.org/two" }),
                session_id: Some(sid.clone()),
            },
            &mut backend,
        );
        assert_eq!(nav_events_after.len(), 2);
        assert_eq!(nav_events_after[0].method, "Page.frameNavigated");

        // Second target isolation via Target.createTarget + attachToTarget.
        let (t2_resp, _) = router.dispatch(
            CdpRequest {
                id: 7,
                method: "Target.createTarget".to_string(),
                params: serde_json::json!({ "url": "https://second.example" }),
                session_id: None,
            },
            &mut backend,
        );
        let t2: CreateTargetReturns = serde_json::from_value(t2_resp.result.unwrap()).unwrap();
        let (s2_resp, _) = router.dispatch(
            CdpRequest {
                id: 8,
                method: "Target.attachToTarget".to_string(),
                params: serde_json::json!({ "targetId": t2.target_id, "flatten": true }),
                session_id: None,
            },
            &mut backend,
        );
        let s2: AttachToTargetReturns = serde_json::from_value(s2_resp.result.unwrap()).unwrap();
        let sid2: String = s2.session_id.into();
        assert_ne!(sid, sid2);
        assert_eq!(router.session(&sid).unwrap().url, "https://example.org/two");
        assert_eq!(router.session(&sid2).unwrap().url, "https://second.example");
    }
}
