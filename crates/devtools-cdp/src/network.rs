//! CDP `Network.*` Waterfall Inspector over `NetworkTracePort` (`ATP-11B-4`).
//!
//! Emits standard `Network.requestWillBeSent`, `Network.responseReceived`,
//! `Network.dataReceived`, `Network.loadingFinished`, and `Network.loadingFailed`
//! events with HTTP/1.1/2/3 protocol, post-quantum TLS KEM/cipher telemetry,
//! monotonic DNS/connect/TLS/TTFB/download timing bars, and CSP/CORS/Mixed-Content
//! block diagnostics.

use chromiumoxide_cdp::cdp::browser_protocol::network::{
    BlockedReason, EventDataReceived, EventLoadingFailed, EventLoadingFinished,
    GetResponseBodyParams, GetResponseBodyReturns, MonotonicTime, RequestId, ResourceTiming,
    ResourceType,
};
use host_capabilities::net_storage::{FetchDestination, SecurityPolicyVerdict};
use serde::{Deserialize, Serialize};

use crate::ports::{NetworkTraceEntry, NetworkTracePort, PortError};
use crate::protocol::{CdpEvent, CdpHandlerResult, CdpHostBackend, CdpRpcError, CdpSessionState};

/// Waterfall timing summary emitted by `Network.getWaterfall`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetworkWaterfallItem {
    pub request_id: String,
    pub url: String,
    pub method: String,
    pub protocol: String,
    pub status: Option<u16>,
    pub post_quantum_tls: bool,
    pub tls_kea_group: Option<String>,
    pub tls_cipher_suite: Option<String>,
    pub blocked_reason: Option<String>,
    pub dns_ms: f64,
    pub connect_ms: f64,
    pub tls_ms: f64,
    pub ttfb_ms: f64,
    pub download_ms: f64,
    pub total_ms: f64,
    pub encoded_data_length: usize,
}

pub fn handle_network_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            session.subscriptions.enable("Network");
            if let Some(port) = backend.network.as_deref() {
                emit_unseen_network_events(port, session, events);
            }
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("Network");
            return Ok(serde_json::json!({}));
        }
        _ => {}
    }

    let port = backend
        .network
        .as_deref_mut()
        .ok_or_else(|| CdpRpcError::internal("NetworkTracePort is not attached"))?;

    match op {
        "flushWaterfallEvents" => {
            emit_unseen_network_events(port, session, events);
            Ok(serde_json::json!({ "flushed": session.last_seen_network_count }))
        }
        "getWaterfall" => {
            emit_unseen_network_events(port, session, events);
            let items: Vec<NetworkWaterfallItem> =
                port.entries().iter().map(entry_to_waterfall_item).collect();
            serde_json::to_value(serde_json::json!({ "entries": items }))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "getResponseBody" => {
            let parsed: GetResponseBodyParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let req_id: String = parsed.request_id.into();
            let (bytes, force_b64) = port
                .get_response_body(&req_id)
                .map_err(CdpRpcError::from_port_error)?;
            let ret = if force_b64 {
                GetResponseBodyReturns::new(encode_base64(&bytes), true)
            } else if let Ok(utf8) = String::from_utf8(bytes.clone()) {
                GetResponseBodyReturns::new(utf8, false)
            } else {
                GetResponseBodyReturns::new(encode_base64(&bytes), true)
            };
            serde_json::to_value(ret).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "clearBrowserCache" | "clearBrowserCookies" | "clearTrace" => {
            port.clear();
            session.last_seen_network_count = 0;
            Ok(serde_json::json!({}))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("Network.{op}"))),
    }
}

/// Emits CDP `Network.*` lifecycle events for all trace entries recorded since the
/// last flush for `session`.
pub fn emit_unseen_network_events(
    port: &dyn NetworkTracePort,
    session: &mut CdpSessionState,
    events: &mut Vec<CdpEvent>,
) {
    let entries = port.entries();
    if session.last_seen_network_count >= entries.len() {
        return;
    }

    for entry in &entries[session.last_seen_network_count..] {
        let req_id = RequestId::from(entry.request_id.clone());
        let res_type = destination_to_resource_type(entry.destination);

        let req_headers: serde_json::Map<String, serde_json::Value> = entry
            .request_headers
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();

        events.push(CdpEvent::new(
            "Network.requestWillBeSent",
            serde_json::json!({
                "requestId": entry.request_id,
                "loaderId": session.loader_id,
                "documentURL": session.url,
                "request": {
                    "url": entry.url,
                    "method": entry.method,
                    "headers": req_headers,
                    "initialPriority": "High",
                    "referrerPolicy": "strict-origin-when-cross-origin"
                },
                "timestamp": entry.timestamp_ms / 1000.0,
                "wallTime": entry.timestamp_ms / 1000.0,
                "initiator": { "type": "other" },
                "type": res_type
            }),
            Some(session.session_id.clone()),
        ));

        match &entry.security_verdict {
            SecurityPolicyVerdict::Block(reason) => {
                let blocked_enum = classify_blocked_reason(reason);
                let failed = EventLoadingFailed {
                    request_id: req_id,
                    timestamp: MonotonicTime::new(entry.timestamp_ms / 1000.0),
                    r#type: res_type,
                    error_text: reason.clone(),
                    canceled: None,
                    blocked_reason: Some(blocked_enum),
                    cors_error_status: None,
                };
                if let Ok(val) = serde_json::to_value(failed) {
                    events.push(CdpEvent::new(
                        "Network.loadingFailed",
                        val,
                        Some(session.session_id.clone()),
                    ));
                }
                continue;
            }
            SecurityPolicyVerdict::Allow | SecurityPolicyVerdict::UpgradeToHttps => {}
        }

        if let Some(err) = &entry.failed_reason {
            let failed = EventLoadingFailed {
                request_id: req_id,
                timestamp: MonotonicTime::new(entry.timestamp_ms / 1000.0),
                r#type: res_type,
                error_text: err.clone(),
                canceled: None,
                blocked_reason: None,
                cors_error_status: None,
            };
            if let Ok(val) = serde_json::to_value(failed) {
                events.push(CdpEvent::new(
                    "Network.loadingFailed",
                    val,
                    Some(session.session_id.clone()),
                ));
            }
            continue;
        }

        let resp_headers: serde_json::Map<String, serde_json::Value> = entry
            .response_headers
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();

        let timing = to_cdp_resource_timing(entry);
        let security_state = if entry.tls_info.is_some() {
            "secure"
        } else {
            "neutral"
        };

        let security_details = entry.tls_info.as_ref().map(|tls| {
            serde_json::json!({
                "protocol": tls.protocol_version,
                "keyExchange": tls.kea_group_name,
                "keyExchangeGroup": tls.kea_group_name,
                "cipher": tls.cipher_suite,
                "signatureScheme": tls.signature_scheme_name,
                "postQuantumKea": tls.is_post_quantum_kea(),
                "alpnProtocol": tls.alpn_protocol,
                "usedEch": tls.used_ech,
                "certificateId": 0,
                "subjectName": entry.url,
                "sanList": [],
                "issuer": "CleanRoom-TrustRoot",
                "validFrom": 0,
                "validTo": 4102444800_i64,
                "signedCertificateTimestampList": [],
                "certificateTransparencyCompliance": "unknown"
            })
        });

        events.push(CdpEvent::new(
            "Network.responseReceived",
            serde_json::json!({
                "requestId": entry.request_id,
                "loaderId": session.loader_id,
                "timestamp": (entry.timestamp_ms + entry.timing.ttfb_ms) / 1000.0,
                "type": res_type,
                "response": {
                    "url": entry.url,
                    "status": entry.status.unwrap_or(200),
                    "statusText": "OK",
                    "headers": resp_headers,
                    "mimeType": entry.mime_type.as_deref().unwrap_or("application/octet-stream"),
                    "connectionReused": false,
                    "connectionId": 1,
                    "encodedDataLength": entry.encoded_data_length as f64,
                    "protocol": entry.protocol.as_cdp_str(),
                    "timing": timing,
                    "securityState": security_state,
                    "securityDetails": security_details
                }
            }),
            Some(session.session_id.clone()),
        ));

        let data_ev = EventDataReceived {
            request_id: req_id.clone(),
            timestamp: MonotonicTime::new(
                (entry.timestamp_ms + entry.timing.ttfb_ms + entry.timing.download_ms) / 1000.0,
            ),
            data_length: entry.encoded_data_length as i64,
            encoded_data_length: entry.encoded_data_length as i64,
            data: None,
        };
        if let Ok(val) = serde_json::to_value(data_ev) {
            events.push(CdpEvent::new(
                "Network.dataReceived",
                val,
                Some(session.session_id.clone()),
            ));
        }

        let fin_ev = EventLoadingFinished {
            request_id: req_id,
            timestamp: MonotonicTime::new(
                (entry.timestamp_ms + entry.timing.ttfb_ms + entry.timing.download_ms) / 1000.0,
            ),
            encoded_data_length: entry.encoded_data_length as f64,
        };
        if let Ok(val) = serde_json::to_value(fin_ev) {
            events.push(CdpEvent::new(
                "Network.loadingFinished",
                val,
                Some(session.session_id.clone()),
            ));
        }
    }

    session.last_seen_network_count = entries.len();
}

pub fn entry_to_waterfall_item(entry: &NetworkTraceEntry) -> NetworkWaterfallItem {
    let t = &entry.timing;
    let total_ms = t.dns_ms + t.connect_ms + t.tls_ms + t.ttfb_ms + t.download_ms;
    let blocked_reason = match &entry.security_verdict {
        SecurityPolicyVerdict::Block(r) => Some(r.clone()),
        _ => entry.failed_reason.clone(),
    };
    NetworkWaterfallItem {
        request_id: entry.request_id.clone(),
        url: entry.url.clone(),
        method: entry.method.clone(),
        protocol: entry.protocol.as_cdp_str().to_string(),
        status: entry.status,
        post_quantum_tls: entry
            .tls_info
            .as_ref()
            .is_some_and(|tls| tls.is_post_quantum_kea()),
        tls_kea_group: entry
            .tls_info
            .as_ref()
            .map(|tls| tls.kea_group_name.clone()),
        tls_cipher_suite: entry.tls_info.as_ref().map(|tls| tls.cipher_suite.clone()),
        blocked_reason,
        dns_ms: t.dns_ms,
        connect_ms: t.connect_ms,
        tls_ms: t.tls_ms,
        ttfb_ms: t.ttfb_ms,
        download_ms: t.download_ms,
        total_ms,
        encoded_data_length: entry.encoded_data_length,
    }
}

fn to_cdp_resource_timing(entry: &NetworkTraceEntry) -> ResourceTiming {
    let dns_start = 0.0;
    let dns_end = dns_start + entry.timing.dns_ms.max(0.0);
    let connect_start = dns_end;
    let ssl_start = connect_start + entry.timing.connect_ms.max(0.0);
    let ssl_end = ssl_start + entry.timing.tls_ms.max(0.0);
    let connect_end = ssl_end;
    let send_start = connect_end;
    let send_end = send_start + 0.1;
    let receive_headers_start = send_end + entry.timing.ttfb_ms.max(0.0);
    let receive_headers_end = receive_headers_start + entry.timing.download_ms.max(0.0);

    ResourceTiming::builder()
        .request_time(entry.timestamp_ms / 1000.0)
        .proxy_start(-1.0)
        .proxy_end(-1.0)
        .dns_start(dns_start)
        .dns_end(dns_end)
        .connect_start(connect_start)
        .connect_end(connect_end)
        .ssl_start(ssl_start)
        .ssl_end(ssl_end)
        .worker_start(-1.0)
        .worker_ready(-1.0)
        .worker_fetch_start(-1.0)
        .worker_respond_with_settled(-1.0)
        .send_start(send_start)
        .send_end(send_end)
        .push_start(-1.0)
        .push_end(-1.0)
        .receive_headers_start(receive_headers_start)
        .receive_headers_end(receive_headers_end)
        .build()
        .expect("ResourceTiming required fields")
}

fn classify_blocked_reason(reason: &str) -> BlockedReason {
    let lower = reason.to_ascii_lowercase();
    if lower.contains("csp") || lower.contains("content-security-policy") {
        BlockedReason::Csp
    } else if lower.contains("mixed") {
        BlockedReason::MixedContent
    } else if lower.contains("corp") {
        BlockedReason::CorpNotSameOrigin
    } else if lower.contains("coep") {
        BlockedReason::CoepFrameResourceNeedsCoepHeader
    } else if lower.contains("cors") || lower.contains("origin") {
        BlockedReason::Origin
    } else {
        BlockedReason::Other
    }
}

fn destination_to_resource_type(dest: FetchDestination) -> ResourceType {
    match dest {
        FetchDestination::Document | FetchDestination::Frame | FetchDestination::IFrame => {
            ResourceType::Document
        }
        FetchDestination::Script => ResourceType::Script,
        FetchDestination::Style => ResourceType::Stylesheet,
        FetchDestination::Image => ResourceType::Image,
        FetchDestination::Font => ResourceType::Font,
        FetchDestination::Fetch => ResourceType::Fetch,
        FetchDestination::Empty => ResourceType::Other,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// In-memory `NetworkTracePort` collector usable by `browser-shell` and tests.
#[derive(Clone, Debug, Default)]
pub struct InMemoryNetworkTraceCollector {
    entries: Vec<NetworkTraceEntry>,
}

impl InMemoryNetworkTraceCollector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_entry(&mut self, entry: NetworkTraceEntry) {
        self.entries.push(entry);
    }
}

impl NetworkTracePort for InMemoryNetworkTraceCollector {
    fn entries(&self) -> &[NetworkTraceEntry] {
        &self.entries
    }

    fn get_entry(&self, request_id: &str) -> Option<&NetworkTraceEntry> {
        self.entries.iter().find(|e| e.request_id == request_id)
    }

    fn get_response_body(&self, request_id: &str) -> Result<(Vec<u8>, bool), PortError> {
        let entry = self
            .get_entry(request_id)
            .ok_or_else(|| PortError::NotFound(format!("unknown requestId '{request_id}'")))?;
        let body = entry
            .response_body
            .clone()
            .ok_or_else(|| PortError::NotFound(format!("no body captured for '{request_id}'")))?;
        let is_binary = std::str::from_utf8(&body).is_err();
        Ok((body, is_binary))
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{NetworkProtocol, NetworkTimingBreakdown};
    use browser_abi::ipc::CallerContext;
    use host_capabilities::net_storage::FetchRequest;
    use host_capabilities::tls_protocols::{ProtocolRegistry, TlsHandshakeInfo};
    use web_security_policy::{
        CspPolicySet, DocumentSecurityContext, evaluate_fetch_security_policy,
    };

    #[test]
    fn network_waterfall_tracks_h3_pq_tls_and_csp_blocks() {
        let mut collector = InMemoryNetworkTraceCollector::new();
        collector.push_entry(NetworkTraceEntry {
            request_id: "req-1".into(),
            url: "https://cleanroom.example/index.html".into(),
            method: "GET".into(),
            destination: FetchDestination::Document,
            request_headers: vec![("accept".into(), "text/html".into())],
            protocol: NetworkProtocol::Http3,
            tls_info: Some(TlsHandshakeInfo {
                protocol_version: "TLSv1.3".into(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".into(),
                kea_group_name: "X25519MLKEM768".into(),
                signature_scheme_name: "ECDSA_NISTP256_SHA256".into(),
                alpn_protocol: Some("h3".into()),
                certificate_chain_der: vec![],
                used_ech: true,
            }),
            status: Some(200),
            response_headers: vec![("content-type".into(), "text/html".into())],
            mime_type: Some("text/html".into()),
            encoded_data_length: 23,
            timing: NetworkTimingBreakdown {
                dns_ms: 2.0,
                connect_ms: 4.0,
                tls_ms: 5.0,
                ttfb_ms: 10.0,
                download_ms: 3.0,
            },
            security_verdict: SecurityPolicyVerdict::Allow,
            failed_reason: None,
            response_body: Some(b"<h1>CleanRoom H3</h1>".to_vec()),
            timestamp_ms: 1000.0,
        });

        // Evaluate a real CSP block via web-security-policy.
        let csp = CspPolicySet::parse(
            "script-src 'self'",
            web_security_policy::CspPolicySource::Header,
            web_security_policy::CspDisposition::Enforce,
        );
        let ctx = DocumentSecurityContext {
            origin: "https://cleanroom.example".into(),
            csp,
            ..Default::default()
        };
        let blocked_req = FetchRequest {
            url: "https://evil.invalid/tracker.js".into(),
            method: "GET".into(),
            destination: FetchDestination::Script,
            headers: vec![],
            body: None,
            solid_content_negotiation: false,
        };
        let verdict = evaluate_fetch_security_policy(
            &ctx,
            &blocked_req,
            &ProtocolRegistry::with_internal_protocols(),
        );
        assert!(matches!(verdict, SecurityPolicyVerdict::Block(_)));

        collector.push_entry(NetworkTraceEntry {
            request_id: "req-2".into(),
            url: blocked_req.url,
            method: blocked_req.method,
            destination: blocked_req.destination,
            request_headers: vec![],
            protocol: NetworkProtocol::Http2,
            tls_info: None,
            status: None,
            response_headers: vec![],
            mime_type: None,
            encoded_data_length: 0,
            timing: NetworkTimingBreakdown::default(),
            security_verdict: verdict,
            failed_reason: None,
            response_body: None,
            timestamp_ms: 1030.0,
        });

        let mut session = CdpSessionState::new(
            "s-net".into(),
            "t-net".into(),
            "https://cleanroom.example".into(),
            "Net".into(),
        );
        let mut backend = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://cleanroom.example".into(),
            private_browsing: false,
        });
        backend.network = Some(&mut collector);
        let mut events = Vec::new();

        handle_network_method(
            "enable",
            serde_json::json!({}),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();

        assert!(
            events
                .iter()
                .any(|e| e.method == "Network.requestWillBeSent")
        );
        let resp_ev = events
            .iter()
            .find(|e| e.method == "Network.responseReceived")
            .unwrap();
        assert_eq!(resp_ev.params["response"]["protocol"], "h3");
        assert_eq!(
            resp_ev.params["response"]["securityDetails"]["postQuantumKea"],
            true
        );
        // Monotonic timing breakdown check.
        let timing = &resp_ev.params["response"]["timing"];
        assert!(timing["dnsEnd"].as_f64().unwrap() <= timing["connectStart"].as_f64().unwrap());
        assert!(timing["sslEnd"].as_f64().unwrap() <= timing["sendStart"].as_f64().unwrap());
        assert!(
            timing["receiveHeadersStart"].as_f64().unwrap()
                <= timing["receiveHeadersEnd"].as_f64().unwrap()
        );

        let fail_ev = events
            .iter()
            .find(|e| e.method == "Network.loadingFailed")
            .unwrap();
        assert_eq!(fail_ev.params["blockedReason"], "csp");

        let body_val = handle_network_method(
            "getResponseBody",
            serde_json::json!({ "requestId": "req-1" }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert_eq!(body_val["body"], "<h1>CleanRoom H3</h1>");
        assert_eq!(body_val["base64Encoded"], false);
    }
}
