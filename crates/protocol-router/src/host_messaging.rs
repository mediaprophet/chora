// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Lifecycle-managed `HostMessaging` router and origin gate (`ATP-12A-3`, Spec 05).
//!
//! Decoupled from provenance-cleared `wp9_wp12_chora_messaging.rs` onto
//! `url::{Origin, Url}`, `browser_abi::ipc`, `host_capabilities::messaging`, and `ipc_broker`.

use std::time::{Duration, Instant};

pub use browser_abi::ipc::{
    CallerContext, MAX_CHANNEL_BYTES, MAX_DEADLINE_SECS, MAX_PAYLOAD_BYTES, MAX_PENDING,
    MAX_REPLY_BYTES, Nonce, ReplyError, validate_channel_name,
};
pub use host_capabilities::messaging::{
    ActiveRouteSnapshot, CancellationToken, HostMessageRequestHandle, HostMessagingEligibility,
    HostMessagingService, PendingHostRequests, bound_reply, validate_host_messaging_eligibility,
};
use host_capabilities::qualia_bridge::{QualiaHostGrant, ensure_qualia_caller_authorized};
use ipc_broker::messaging_broker::{
    ChannelHandlerRegistry, HostMessageSubmission, HostMessagingBroker,
};
use url::{Origin, Url};

type ReplyCallback = Box<dyn FnOnce(Nonce, Result<String, ReplyError>) + Send>;

/// Validates `channel` and `payload` byte bounds and ASCII channel character set (Spec 05 §2).
pub fn validate_host_message(channel: &str, payload: &str) -> Result<(), ReplyError> {
    if channel.len() > MAX_CHANNEL_BYTES || payload.len() > MAX_PAYLOAD_BYTES {
        return Err(ReplyError::TooLarge);
    }
    validate_channel_name(channel)
}

/// Bounds an outgoing reply body to `MAX_REPLY_BYTES = 64 KiB` (Spec 05 §2).
pub fn bound_host_reply(reply: Result<String, ReplyError>) -> Result<String, ReplyError> {
    match reply {
        Ok(body) => {
            bound_reply(&body)?;
            Ok(body)
        }
        Err(err) => Err(err),
    }
}

/// Validates authoritative `pipeline_url` origin equality against `doc_origin` using `url::{Origin, Url}`.
///
/// Permits ONLY `http` and `https` tuple origins; rejects opaque origins, `blob:`, `data:`,
/// `about:blank`, `qualia://`, `solid://`, `file://`, and scheme/host/port mismatches with
/// [`ReplyError::InvalidContext`].
pub fn validate_host_document_origin(
    doc_origin: &Origin,
    pipeline_url: &Url,
) -> Result<Origin, ReplyError> {
    let origin = pipeline_url.origin();
    let pipeline_http = matches!(pipeline_url.scheme(), "http" | "https");
    let origin_http =
        matches!(&origin, Origin::Tuple(scheme, _, _) if scheme == "http" || scheme == "https");
    if !pipeline_http || !origin_http || &origin != doc_origin {
        return Err(ReplyError::InvalidContext);
    }
    Ok(origin)
}

/// Explicit Qualia-scheme origin elevation check gated on `QualiaHostGrant`.
///
/// Separate from standard `HostMessaging` (`http`/`https` only): Old-Web documents never reach this
/// path, and `qualia://`/`webizen://`/`sanctuary://` requires an explicit matching `QualiaHostGrant`.
/// Note: because WHATWG `url::Url::origin()` treats non-special schemes as opaque, this computes
/// the canonical `{scheme}://{host}[:port]` tuple directly and verifies it against `reported_origin`,
/// `caller.origin`, and `grant.allowed_origin`.
pub fn validate_qualia_elevated_origin(
    reported_origin: &str,
    pipeline_url: &Url,
    caller: &CallerContext,
    grant: Option<&QualiaHostGrant>,
) -> Result<String, ReplyError> {
    let scheme = pipeline_url.scheme().to_ascii_lowercase();
    if !matches!(scheme.as_str(), "qualia" | "webizen" | "sanctuary") {
        return Err(ReplyError::InvalidContext);
    }
    let Some(host) = pipeline_url.host_str().filter(|h| !h.is_empty()) else {
        return Err(ReplyError::InvalidContext);
    };
    let canonical = match pipeline_url.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    };
    if reported_origin != canonical || caller.origin != canonical {
        return Err(ReplyError::InvalidContext);
    }
    ensure_qualia_caller_authorized(caller, grant).map_err(|_| ReplyError::Denied)?;
    Ok(canonical)
}

/// Engine-supplied document eligibility parameters for `HostMessaging` (Spec 05 §3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDocumentEligibility {
    pub is_window: bool,
    pub is_top_level: bool,
    pub is_fully_active: bool,
    pub sandboxing_flags_empty: bool,
    pub pipeline_url: Url,
    pub script_reported_origin: Origin,
}

impl HostDocumentEligibility {
    /// Validates both `url::Origin` exact tuple matching and frozen `HostMessagingEligibility`.
    pub fn validate(&self) -> Result<(HostMessagingEligibility, Origin), ReplyError> {
        let authoritative =
            validate_host_document_origin(&self.script_reported_origin, &self.pipeline_url)?;
        let auth_str = authoritative.ascii_serialization();
        let reported_str = self.script_reported_origin.ascii_serialization();
        let elig = HostMessagingEligibility {
            is_window: self.is_window,
            is_top_level: self.is_top_level,
            is_fully_active: self.is_fully_active,
            sandboxing_flags_empty: self.sandboxing_flags_empty,
            url_scheme: self.pipeline_url.scheme().to_string(),
            origin_scheme: match &authoritative {
                Origin::Tuple(s, _, _) => s.clone(),
                Origin::Opaque(_) => String::new(),
            },
            script_reported_origin: reported_str,
            authoritative_origin: auth_str,
        };
        validate_host_messaging_eligibility(&elig)?;
        Ok((elig, authoritative))
    }
}

/// Origin-gated, epoch-tracked `HostMessaging` router wrapping `HostMessagingBroker` and
/// fail-closed `ChannelHandlerRegistry` (`default-deny.https.html` semantics).
#[derive(Default)]
pub struct HostMessagingGate {
    broker: HostMessagingBroker,
    handlers: ChannelHandlerRegistry,
}

impl HostMessagingGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_channel<F>(&mut self, channel: impl Into<String>, handler: F)
    where
        F: Fn(&CallerContext, &str) -> Result<String, ReplyError> + Send + 'static,
    {
        self.handlers.register(channel, handler);
    }

    pub fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)> {
        self.broker.sync_routes(active)
    }

    pub fn active_epoch(&self, webview: &str) -> Option<Nonce> {
        self.broker.active_epoch(webview)
    }

    pub fn pending_count(&self) -> usize {
        self.broker.pending_count()
    }

    pub fn next_wait_duration(&self, now: Instant) -> Option<Duration> {
        self.broker.next_wait_duration(now)
    }

    pub fn expire(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)> {
        self.broker.expire(now)
    }

    pub fn cancel_for_webview(
        &mut self,
        webview: &str,
        reason: ReplyError,
    ) -> Vec<(Nonce, ReplyError)> {
        self.broker.cancel_for_webview(webview, reason)
    }

    pub fn shutdown(&mut self) -> Vec<(Nonce, ReplyError)> {
        self.broker.shutdown()
    }

    /// Submits an async request and returns an RAII [`HostMessageRequestHandle`] whose
    /// `Drop` defaults to `Err(ReplyError::Denied)` (`"host denied the message"`).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_handle(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        doc: &HostDocumentEligibility,
        channel: &str,
        payload: &str,
        now: Instant,
        responder: ReplyCallback,
    ) -> Result<HostMessageRequestHandle, ReplyError> {
        if let Err(err) = validate_host_message(channel, payload) {
            responder(id, Err(err));
            return Err(err);
        }
        let (elig, _) = match doc.validate() {
            Ok(ok) => ok,
            Err(err) => {
                responder(id, Err(err));
                return Err(err);
            }
        };
        self.broker.dispatch_request(
            HostMessageSubmission {
                id,
                caller,
                eligibility: &elig,
                channel,
                payload,
                now,
            },
            responder,
        )
    }

    /// Synchronously validates eligibility/bounds, admits the request in `HostMessagingBroker`,
    /// invokes the registered channel handler (or fails closed with `ReplyError::Denied`),
    /// and completes the bounded pending slot.
    pub fn dispatch_registered(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        doc: &HostDocumentEligibility,
        channel: &str,
        payload: &str,
        now: Instant,
    ) -> Result<String, ReplyError> {
        validate_host_message(channel, payload)?;
        let (elig, _) = doc.validate()?;
        if self.broker.is_shutting_down() {
            return Err(ReplyError::Unavailable);
        }
        if caller.origin != elig.authoritative_origin {
            return Err(ReplyError::InvalidContext);
        }
        let _token = self
            .broker
            .submit(id, caller, &elig, channel, payload, now)?;
        let result = self.handlers.invoke(caller, channel, payload);
        let bounded = bound_host_reply(result);
        let _ = self.broker.complete(id, bounded.clone());
        bounded
    }

    /// Completes an outstanding handle-backed pending request by `id`.
    pub fn complete(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool {
        self.broker.complete(id, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use host_capabilities::qualia_bridge::DelegationMode;
    use std::sync::{Arc, Mutex};

    fn top_level_doc(url: &str) -> HostDocumentEligibility {
        let parsed = Url::parse(url).unwrap();
        let origin = parsed.origin();
        HostDocumentEligibility {
            is_window: true,
            is_top_level: true,
            is_fully_active: true,
            sandboxing_flags_empty: true,
            pipeline_url: parsed,
            script_reported_origin: origin,
        }
    }

    fn caller_for(origin: &str, epoch: Nonce) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            navigation_epoch: epoch,
            origin: origin.into(),
            private_browsing: false,
        }
    }

    #[test]
    fn origin_validation_uses_exact_scheme_host_port_and_rejects_opaque_and_non_http() {
        let pipeline = Url::parse("https://example.test/page").unwrap();
        assert_eq!(
            validate_host_document_origin(&pipeline.origin(), &pipeline),
            Ok(pipeline.origin())
        );

        let other = Url::parse("https://other.test/page").unwrap();
        assert_eq!(
            validate_host_document_origin(&other.origin(), &pipeline),
            Err(ReplyError::InvalidContext)
        );

        let different_port = Url::parse("https://example.test:8443/").unwrap();
        assert_eq!(
            validate_host_document_origin(&different_port.origin(), &pipeline),
            Err(ReplyError::InvalidContext)
        );

        let first = Origin::new_opaque();
        let second = Origin::new_opaque();
        assert_ne!(first, second);
        assert_eq!(
            validate_host_document_origin(&first, &pipeline),
            Err(ReplyError::InvalidContext)
        );

        for non_http in [
            "blob:https://example.test/00000000-0000-0000-0000-000000000001",
            "data:text/html,hello",
            "about:blank",
            "qualia://poet/canvas",
        ] {
            let url = Url::parse(non_http).unwrap();
            assert_eq!(
                validate_host_document_origin(&url.origin(), &url),
                Err(ReplyError::InvalidContext),
                "expected InvalidContext for {non_http}"
            );
        }
    }

    #[test]
    fn qualia_origin_elevation_requires_explicit_grant() {
        let q_url = Url::parse("qualia://poet/canvas").unwrap();
        let caller = caller_for("qualia://poet", [2; 16]);
        assert_eq!(
            validate_qualia_elevated_origin("qualia://poet", &q_url, &caller, None),
            Err(ReplyError::Denied)
        );

        let grant = QualiaHostGrant {
            allowed_origin: "qualia://poet".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        };
        assert_eq!(
            validate_qualia_elevated_origin("qualia://poet", &q_url, &caller, Some(&grant)),
            Ok("qualia://poet".to_string())
        );

        // Spoofed origin rejected fail-closed
        assert_eq!(
            validate_qualia_elevated_origin("qualia://evil", &q_url, &caller, Some(&grant)),
            Err(ReplyError::InvalidContext)
        );
    }

    #[test]
    fn message_and_reply_limits_and_default_deny_wpt_semantics() {
        assert_eq!(
            validate_host_message("app.read", &"x".repeat(MAX_PAYLOAD_BYTES)),
            Ok(())
        );
        let err =
            validate_host_message("app.read", &"x".repeat(MAX_PAYLOAD_BYTES + 1)).unwrap_err();
        assert_eq!(err, ReplyError::TooLarge);
        assert_eq!(
            err.canonical_message(),
            "host message exceeds its size limit"
        );

        let bad_chan = validate_host_message("identity\nspoof", "body").unwrap_err();
        assert_eq!(bad_chan, ReplyError::Denied);
        assert_eq!(bad_chan.canonical_message(), "host denied the message");

        assert_eq!(
            bound_host_reply(Ok("x".repeat(MAX_REPLY_BYTES + 1))),
            Err(ReplyError::TooLarge)
        );

        // default-deny.https.html behaviors
        let mut gate = HostMessagingGate::new();
        let t0 = Instant::now();
        gate.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            url: "https://example.test/app".into(),
        }]);
        let epoch = gate.active_epoch("wv-1").unwrap();
        let doc = top_level_doc("https://example.test/app");
        let caller = caller_for("https://example.test", epoch);

        // 1. Unhandled channel fails closed even if payload attempts origin spoof
        let denied = gate
            .dispatch_registered(
                [1; 16],
                &caller,
                &doc,
                "test.echo",
                r#"{"origin":"https://spoof.invalid"}"#,
                t0,
            )
            .unwrap_err();
        assert_eq!(denied, ReplyError::Denied);
        assert_eq!(denied.canonical_message(), "host denied the message");

        // 2. Subframe (iframe / srcdoc) rejected with InvalidContext
        let mut iframe = top_level_doc("https://example.test/app");
        iframe.is_top_level = false;
        let iframe_err = gate
            .dispatch_registered([2; 16], &caller, &iframe, "test.echo", "child", t0)
            .unwrap_err();
        assert_eq!(iframe_err, ReplyError::InvalidContext);
        assert_eq!(
            iframe_err.canonical_message(),
            "document is not eligible for host messaging"
        );

        // 3. Dropping HostMessageRequestHandle defaults to Denied ("host denied the message")
        let log: Arc<Mutex<Vec<Result<String, ReplyError>>>> = Arc::new(Mutex::new(Vec::new()));
        let log_clone = Arc::clone(&log);
        {
            let _handle = gate
                .submit_handle(
                    [3; 16],
                    &caller,
                    &doc,
                    "test.echo",
                    "{}",
                    t0,
                    Box::new(move |_, res| log_clone.lock().unwrap().push(res)),
                )
                .unwrap();
        }
        assert_eq!(log.lock().unwrap().as_slice(), &[Err(ReplyError::Denied)]);
    }

    #[test]
    fn same_document_url_change_rotates_epoch_and_cancels_pending_and_30s_expiry_fires() {
        let mut gate = HostMessagingGate::new();
        let t0 = Instant::now();
        gate.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            url: "https://example.test/home".into(),
        }]);
        let epoch1 = gate.active_epoch("wv-1").unwrap();
        let doc1 = top_level_doc("https://example.test/home");
        let caller1 = caller_for("https://example.test", epoch1);

        for i in 0..MAX_PENDING {
            let mut id = [0u8; 16];
            id[0] = (i + 1) as u8;
            let _h = gate
                .submit_handle(
                    id,
                    &caller1,
                    &doc1,
                    "test.echo",
                    "{}",
                    t0,
                    Box::new(|_, _| {}),
                )
                .unwrap();
            // Note: dropping _h immediately runs Drop unless forgotten/held; test pending_count using PendingHostRequests directly:
        }

        // Verify PendingHostRequests 64-cap, same-doc epoch rotation, and 30s timeout directly via gate.broker:
        let mut pending = PendingHostRequests::new();
        pending.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            url: "https://example.test/home".into(),
        }]);
        let e1 = pending.active_epoch("wv-1").unwrap();
        let c1 = caller_for("https://example.test", e1);
        let mut toks = Vec::new();
        for i in 0..MAX_PENDING {
            let mut id = [0u8; 16];
            id[0] = (i + 1) as u8;
            toks.push(pending.admit(id, &c1, "ping", "{}", t0).unwrap());
        }
        assert_eq!(
            pending
                .admit([0xAA; 16], &c1, "ping", "{}", t0)
                .unwrap_err(),
            ReplyError::Busy
        );

        let cancelled = pending.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            url: "https://example.test/home#frag".into(),
        }]);
        assert_eq!(cancelled.len(), MAX_PENDING);
        assert!(toks.iter().all(|t| t.is_cancelled()));

        let e2 = pending.active_epoch("wv-1").unwrap();
        assert_ne!(e1, e2);
        let c2 = caller_for("https://example.test", e2);
        let t_tok = pending.admit([0xBB; 16], &c2, "ping", "{}", t0).unwrap();
        assert!(pending.expire(t0 + Duration::from_secs(29)).is_empty());
        assert_eq!(
            pending.expire(t0 + Duration::from_secs(30)),
            vec![([0xBB; 16], ReplyError::TimedOut)]
        );
        assert!(t_tok.is_cancelled());
    }
}
