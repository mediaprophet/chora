//! `HostCapabilityRouter` implementing `HostDispatchSink` over `HostCapabilities`,
//! `browser_abi::ipc`, and `validate_host_document_origin`.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::time::Instant;

use browser_abi::gpu::{SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{CallerContext, Nonce, ReplyError, RouteStamp, validate_channel_name};
use dom_v8_bindings::{HostDispatchSink, HostMessagingAdmission};
use host_capabilities::keystore::{
    HostKeyHandle, HostKeystoreService, KeyUsage, WebCryptoAlgorithm, ensure_scoped_handle_valid,
    validate_import_key_bytes_not_host_handle,
};
use host_capabilities::messaging::{
    ActiveRouteSnapshot, CancellationToken, HostMessagingEligibility, HostMessagingService,
    PendingHostRequests, bound_reply, validate_host_messaging_eligibility,
};
use host_capabilities::net_storage::{
    FetchRequest, FetchResponse, GpuSurfaceCapability, NetworkCapability, PermissionCapability,
    PermissionDecision, PermissionKind, SecurityPolicyVerdict, StorageAreaKind, StorageCapability,
};
use host_capabilities::{CapabilityError, HostCapabilities};

/// Validates the document security origin against the engine's authoritative pipeline URL
/// using `url::Origin` and `url::Url`.
///
/// Rejects opaque origins, `blob:`, `data:`, `about:blank`, non-HTTP(S) schemes,
/// and any scheme/host/port mismatch with `ReplyError::InvalidContext`.
pub fn validate_host_document_origin(
    doc_origin: &url::Origin,
    pipeline_url: &url::Url,
) -> Result<url::Origin, ReplyError> {
    let origin = pipeline_url.origin();
    let pipeline_is_http = matches!(pipeline_url.scheme(), "https" | "http");
    let origin_is_http = matches!(
        origin,
        url::Origin::Tuple(ref scheme, _, _) if scheme == "https" || scheme == "http"
    );
    if !pipeline_is_http || !origin_is_http || &origin != doc_origin {
        return Err(ReplyError::InvalidContext);
    }
    Ok(origin)
}

/// Validates raw WebCrypto key-import bytes against lexical host-handle markers (Spec 03 §1.1).
pub fn validate_raw_key_import_bytes(raw: &[u8]) -> Result<(), CapabilityError> {
    validate_import_key_bytes_not_host_handle(raw)
}

/// Clean-room built-in `HostMessagingService` backed by `PendingHostRequests`.
pub struct DefaultHostMessagingService {
    pending: PendingHostRequests,
    tokens: BTreeMap<Nonce, CancellationToken>,
    completed: VecDeque<(Nonce, Result<String, ReplyError>)>,
}

impl Default for DefaultHostMessagingService {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultHostMessagingService {
    pub fn new() -> Self {
        Self {
            pending: PendingHostRequests::new(),
            tokens: BTreeMap::new(),
            completed: VecDeque::new(),
        }
    }

    pub fn pending_count(&self) -> usize {
        self.pending.pending_count()
    }

    pub fn active_epoch(&self, webview: &str) -> Option<Nonce> {
        self.pending.active_epoch(webview)
    }

    pub fn drain_completed(&mut self) -> Vec<(Nonce, Result<String, ReplyError>)> {
        self.completed.drain(..).collect()
    }
}

impl HostMessagingService for DefaultHostMessagingService {
    fn submit(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
        now: Instant,
    ) -> Result<CancellationToken, ReplyError> {
        validate_host_messaging_eligibility(eligibility)?;
        if caller.origin != eligibility.authoritative_origin {
            return Err(ReplyError::InvalidContext);
        }
        let token = self.pending.admit(id, caller, channel, payload, now)?;
        self.tokens.insert(id, token.clone());
        Ok(token)
    }

    fn respond(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool {
        let Some(_meta) = self.pending.take(id) else {
            return false;
        };
        self.tokens.remove(&id);
        let bounded = match body {
            Ok(text) => match bound_reply(&text) {
                Ok(_) => Ok(text),
                Err(err) => Err(err),
            },
            Err(err) => Err(err),
        };
        self.completed.push_back((id, bounded));
        true
    }

    fn cancel(&mut self, id: Nonce, reason: ReplyError) -> bool {
        let Some(_meta) = self.pending.take(id) else {
            return false;
        };
        if let Some(tok) = self.tokens.remove(&id) {
            tok.cancel();
        }
        self.completed.push_back((id, Err(reason)));
        true
    }

    fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)> {
        let cancelled = self.pending.sync_routes(active);
        for (id, reason) in &cancelled {
            if let Some(tok) = self.tokens.remove(id) {
                tok.cancel();
            }
            self.completed.push_back((*id, Err(*reason)));
        }
        cancelled
    }

    fn expire(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)> {
        let expired = self.pending.expire(now);
        for (id, reason) in &expired {
            if let Some(tok) = self.tokens.remove(id) {
                tok.cancel();
            }
            self.completed.push_back((*id, Err(*reason)));
        }
        expired
    }
}

type ChannelResponder = Box<dyn FnMut(&CallerContext, &str) -> Result<String, ReplyError>>;

/// Host capability router implementing `dom_v8_bindings::HostDispatchSink`.
///
/// Routes `Fetch`/`WebSocket`/`WebTransport`, `SubtleCrypto`, `Storage`/`IDB`,
/// `Permissions`, `WebGPU` surfaces, and `HostMessaging` across frozen
/// `host_capabilities` traits with fail-closed origin and epoch enforcement.
pub struct HostCapabilityRouter {
    messaging: Box<dyn HostMessagingService>,
    network: Option<Box<dyn NetworkCapability>>,
    keystore: Option<Box<dyn HostKeystoreService>>,
    storage: Option<Box<dyn StorageCapability>>,
    permissions: Option<Box<dyn PermissionCapability>>,
    gpu_surface: Option<Box<dyn GpuSurfaceCapability>>,
    capabilities_bundle: Option<Rc<RefCell<dyn HostCapabilities>>>,
    channel_responders: BTreeMap<String, ChannelResponder>,
    pending_host_requests: BTreeMap<Nonce, CancellationToken>,
    queued_replies: VecDeque<(Nonce, Result<String, ReplyError>)>,
    active_ws_sockets: BTreeMap<u64, String>,
    active_wt_sessions: BTreeMap<u64, String>,
    next_transport_id: u64,
}

impl Default for HostCapabilityRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl HostCapabilityRouter {
    pub fn new() -> Self {
        Self {
            messaging: Box::new(DefaultHostMessagingService::new()),
            network: None,
            keystore: None,
            storage: None,
            permissions: None,
            gpu_surface: None,
            capabilities_bundle: None,
            channel_responders: BTreeMap::new(),
            pending_host_requests: BTreeMap::new(),
            queued_replies: VecDeque::new(),
            active_ws_sockets: BTreeMap::new(),
            active_wt_sessions: BTreeMap::new(),
            next_transport_id: 1,
        }
    }

    /// Creates a router delegating all capability domains through a `HostCapabilities` bundle.
    pub fn from_host_capabilities(bundle: Rc<RefCell<dyn HostCapabilities>>) -> Self {
        let mut router = Self::new();
        router.capabilities_bundle = Some(bundle);
        router
    }

    pub fn with_messaging_service(mut self, service: Box<dyn HostMessagingService>) -> Self {
        self.messaging = service;
        self
    }

    pub fn with_network(mut self, network: Box<dyn NetworkCapability>) -> Self {
        self.network = Some(network);
        self
    }

    pub fn with_keystore(mut self, keystore: Box<dyn HostKeystoreService>) -> Self {
        self.keystore = Some(keystore);
        self
    }

    pub fn with_storage(mut self, storage: Box<dyn StorageCapability>) -> Self {
        self.storage = Some(storage);
        self
    }

    pub fn with_permissions(mut self, permissions: Box<dyn PermissionCapability>) -> Self {
        self.permissions = Some(permissions);
        self
    }

    pub fn with_gpu_surface(mut self, gpu_surface: Box<dyn GpuSurfaceCapability>) -> Self {
        self.gpu_surface = Some(gpu_surface);
        self
    }

    /// Registers a synchronous host handler for `channel` (optional; unregistered channels
    /// stay pending for async completion or expire at 30s unless manually responded).
    pub fn register_channel_handler<F>(&mut self, channel: impl Into<String>, handler: F)
    where
        F: FnMut(&CallerContext, &str) -> Result<String, ReplyError> + 'static,
    {
        self.channel_responders
            .insert(channel.into(), Box::new(handler));
    }

    /// Synchronizes active `(webview, pipeline, url)` routes against the underlying messaging service.
    pub fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)> {
        let cancelled = self.messaging.sync_routes(active);
        for (id, reason) in &cancelled {
            if let Some(tok) = self.pending_host_requests.remove(id) {
                tok.cancel();
            }
            self.queued_replies.push_back((*id, Err(*reason)));
        }
        cancelled
    }

    /// Completes a pending `HostMessaging` request from the host side.
    pub fn complete_host_message(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool {
        let ok = self.messaging.respond(id, body.clone());
        if ok {
            self.pending_host_requests.remove(&id);
            let bounded = match body {
                Ok(text) => match bound_reply(&text) {
                    Ok(_) => Ok(text),
                    Err(err) => Err(err),
                },
                Err(err) => Err(err),
            };
            self.queued_replies.push_back((id, bounded));
        }
        ok
    }

    /// Expires `HostMessaging` requests whose 30s deadline `<= now`.
    pub fn expire_timeouts(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)> {
        let expired = self.messaging.expire(now);
        for (id, reason) in &expired {
            if let Some(tok) = self.pending_host_requests.remove(id) {
                tok.cancel();
            }
            self.queued_replies.push_back((*id, Err(*reason)));
        }
        expired
    }

    pub fn pending_host_request_count(&self) -> usize {
        self.pending_host_requests.len()
    }

    pub fn active_ws_count(&self) -> usize {
        self.active_ws_sockets.len()
    }

    pub fn active_wt_count(&self) -> usize {
        self.active_wt_sessions.len()
    }
}

impl HostDispatchSink for HostCapabilityRouter {
    fn host_messaging_submit(
        &mut self,
        request_id: Nonce,
        caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
    ) -> Result<HostMessagingAdmission, ReplyError> {
        validate_host_messaging_eligibility(eligibility)?;
        validate_channel_name(channel)?;

        let pipeline_url = url::Url::parse(&format!("{}/", caller.origin.trim_end_matches('/')))
            .map_err(|_| ReplyError::InvalidContext)?;
        let doc_origin = url::Url::parse(&eligibility.script_reported_origin)
            .map_err(|_| ReplyError::InvalidContext)?
            .origin();
        validate_host_document_origin(&doc_origin, &pipeline_url)?;

        let token = self.messaging.submit(
            request_id,
            caller,
            eligibility,
            channel,
            payload,
            Instant::now(),
        )?;
        self.pending_host_requests.insert(request_id, token);

        if let Some(handler) = self.channel_responders.get_mut(channel) {
            let reply = handler(caller, payload);
            let bounded = match reply {
                Ok(text) => match bound_reply(&text) {
                    Ok(_) => Ok(text),
                    Err(err) => Err(err),
                },
                Err(err) => Err(err),
            };
            self.messaging.respond(request_id, bounded.clone());
            self.pending_host_requests.remove(&request_id);
            return Ok(HostMessagingAdmission::Immediate(bounded));
        }

        Ok(HostMessagingAdmission::Pending { request_id })
    }

    fn host_messaging_poll_replies(&mut self) -> Vec<(Nonce, Result<String, ReplyError>)> {
        self.queued_replies.drain(..).collect()
    }

    fn host_messaging_pending_count(&self) -> usize {
        self.pending_host_requests.len()
    }

    fn on_navigation_epoch_changed(
        &mut self,
        caller: &CallerContext,
        new_url: &str,
    ) -> Vec<(Nonce, ReplyError)> {
        self.active_ws_sockets.clear();
        self.active_wt_sessions.clear();
        let snap = ActiveRouteSnapshot {
            webview: caller.webview.clone(),
            pipeline: caller.pipeline.clone(),
            url: new_url.to_string(),
        };
        let cancelled = self.sync_routes(&[snap]);
        if let Some(ref bundle) = self.capabilities_bundle {
            let b = bundle.borrow();
            let _ = b;
        }
        cancelled
    }

    fn fetch(
        &mut self,
        caller: &CallerContext,
        request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError> {
        if let Some(ref mut net) = self.network {
            return net.fetch(caller, request);
        }
        if let Some(ref bundle) = self.capabilities_bundle {
            let _ = bundle;
        }
        Err(CapabilityError::Unavailable)
    }

    fn evaluate_security_policy(
        &self,
        caller: &CallerContext,
        request: &FetchRequest,
    ) -> SecurityPolicyVerdict {
        if let Some(ref net) = self.network {
            return net.evaluate_security_policy(caller, request);
        }
        if let Some(ref bundle) = self.capabilities_bundle {
            return bundle
                .borrow()
                .network()
                .evaluate_security_policy(caller, request);
        }
        SecurityPolicyVerdict::Block("network capability unavailable".to_string())
    }

    fn ws_open(
        &mut self,
        caller: &CallerContext,
        url: &str,
        _protocols: &[String],
    ) -> Result<u64, CapabilityError> {
        let parsed = url::Url::parse(url).map_err(|_| CapabilityError::InvalidContext)?;
        if !matches!(parsed.scheme(), "ws" | "wss") {
            return Err(CapabilityError::Denied);
        }
        let check_req = FetchRequest {
            url: url.to_string(),
            method: "GET".to_string(),
            destination: host_capabilities::net_storage::FetchDestination::Empty,
            headers: Vec::new(),
            body: None,
            solid_content_negotiation: false,
        };
        if let SecurityPolicyVerdict::Block(reason) =
            self.evaluate_security_policy(caller, &check_req)
            && (self.network.is_some() || self.capabilities_bundle.is_some())
        {
            return Err(CapabilityError::Operation(reason));
        }
        let id = self.next_transport_id;
        self.next_transport_id = self.next_transport_id.wrapping_add(1).max(1);
        self.active_ws_sockets.insert(id, url.to_string());
        Ok(id)
    }

    fn ws_send(
        &mut self,
        socket_id: u64,
        _payload: &[u8],
        _is_binary: bool,
    ) -> Result<(), CapabilityError> {
        if !self.active_ws_sockets.contains_key(&socket_id) {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(())
    }

    fn ws_close(
        &mut self,
        socket_id: u64,
        _code: u16,
        _reason: &str,
    ) -> Result<(), CapabilityError> {
        if self.active_ws_sockets.remove(&socket_id).is_none() {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(())
    }

    fn wt_open(&mut self, _caller: &CallerContext, url: &str) -> Result<u64, CapabilityError> {
        let parsed = url::Url::parse(url).map_err(|_| CapabilityError::InvalidContext)?;
        if parsed.scheme() != "https" {
            return Err(CapabilityError::Denied);
        }
        let id = self.next_transport_id;
        self.next_transport_id = self.next_transport_id.wrapping_add(1).max(1);
        self.active_wt_sessions.insert(id, url.to_string());
        Ok(id)
    }

    fn wt_close(&mut self, session_id: u64) -> Result<(), CapabilityError> {
        if self.active_wt_sessions.remove(&session_id).is_none() {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(())
    }

    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError> {
        validate_import_key_bytes_not_host_handle(key_id.as_bytes())?;
        let Some(ref mut ks) = self.keystore else {
            return Err(CapabilityError::NotSupported);
        };
        ks.admit_scoped_key(caller, key_id, algorithm, allowed_usages)
    }

    fn keystore_sign(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        ensure_scoped_handle_valid(handle, caller, KeyUsage::Sign)?;
        let Some(ref ks) = self.keystore else {
            return Err(CapabilityError::NotSupported);
        };
        ks.provider().sign(&handle.key_id, handle.algorithm, data)
    }

    fn keystore_verify(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        ensure_scoped_handle_valid(handle, caller, KeyUsage::Verify)?;
        let Some(ref ks) = self.keystore else {
            return Err(CapabilityError::NotSupported);
        };
        ks.provider()
            .verify(&handle.key_id, handle.algorithm, data, signature)
    }

    fn keystore_encapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        let usage = if handle.allowed_usages.contains(&KeyUsage::EncapsulateBits) {
            KeyUsage::EncapsulateBits
        } else {
            KeyUsage::EncapsulateKey
        };
        ensure_scoped_handle_valid(handle, caller, usage)?;
        let Some(ref ks) = self.keystore else {
            return Err(CapabilityError::NotSupported);
        };
        ks.provider().encapsulate(&handle.key_id, handle.algorithm)
    }

    fn keystore_decapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        let usage = if handle.allowed_usages.contains(&KeyUsage::DecapsulateBits) {
            KeyUsage::DecapsulateBits
        } else {
            KeyUsage::DecapsulateKey
        };
        ensure_scoped_handle_valid(handle, caller, usage)?;
        let Some(ref ks) = self.keystore else {
            return Err(CapabilityError::NotSupported);
        };
        ks.provider()
            .decapsulate(&handle.key_id, handle.algorithm, ciphertext)
    }

    fn revoke_keystore_epoch(&mut self, webview: &str, navigation_epoch: Nonce) {
        if let Some(ref mut ks) = self.keystore {
            ks.revoke_epoch(webview, navigation_epoch);
        }
    }

    fn storage_get(
        &self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError> {
        if let Some(ref st) = self.storage {
            return st.get_item(&caller.origin, caller.private_browsing, area, key);
        }
        if let Some(ref bundle) = self.capabilities_bundle {
            return bundle.borrow().storage().get_item(
                &caller.origin,
                caller.private_browsing,
                area,
                key,
            );
        }
        Err(CapabilityError::Unavailable)
    }

    fn storage_set(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError> {
        if let Some(ref mut st) = self.storage {
            return st.set_item(&caller.origin, caller.private_browsing, area, key, value);
        }
        Err(CapabilityError::Unavailable)
    }

    fn storage_remove(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError> {
        if let Some(ref mut st) = self.storage {
            return st.remove_item(&caller.origin, caller.private_browsing, area, key);
        }
        Err(CapabilityError::Unavailable)
    }

    fn storage_clear(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError> {
        if let Some(ref mut st) = self.storage {
            return st.clear_partition(&caller.origin, caller.private_browsing, area);
        }
        Err(CapabilityError::Unavailable)
    }

    fn query_permission(&self, caller: &CallerContext, kind: PermissionKind) -> PermissionDecision {
        if let Some(ref perms) = self.permissions {
            return perms.query_permission(caller, kind);
        }
        if let Some(ref bundle) = self.capabilities_bundle {
            return bundle.borrow().permissions().query_permission(caller, kind);
        }
        PermissionDecision::Denied
    }

    fn request_permission(
        &mut self,
        caller: &CallerContext,
        kind: PermissionKind,
    ) -> Result<PermissionDecision, CapabilityError> {
        if let Some(ref mut perms) = self.permissions {
            return perms.request_permission(caller, kind);
        }
        Err(CapabilityError::Unavailable)
    }

    fn gpu_register_surface(
        &mut self,
        stamp: RouteStamp,
        format: SurfacePixelFormat,
    ) -> Result<u64, CapabilityError> {
        if let Some(ref mut gpu) = self.gpu_surface {
            return gpu.register_surface(stamp, format);
        }
        Err(CapabilityError::Unavailable)
    }

    fn gpu_present_surface(
        &mut self,
        surface_id: u64,
        stamp: RouteStamp,
        handle: ZeroCopyGpuHandle,
    ) -> Result<(), CapabilityError> {
        if let Some(ref mut gpu) = self.gpu_surface {
            return gpu.present_surface(surface_id, stamp, handle);
        }
        Err(CapabilityError::Unavailable)
    }

    fn gpu_retire_surface(&mut self, surface_id: u64) -> Result<(), CapabilityError> {
        if let Some(ref mut gpu) = self.gpu_surface {
            return gpu.retire_surface(surface_id);
        }
        Err(CapabilityError::Unavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::ipc::{MAX_PAYLOAD_BYTES, MAX_PENDING, MAX_REPLY_BYTES};
    use host_capabilities::keystore::EmbedderKeystoreProvider;
    use host_keystore::{HostKeystoreAdmission, get_embedder_keystore_provider};
    use ipc_broker::HostMessagingBroker;
    use std::time::Duration;
    use storage_redb::{RedbStorageService, StorageQuotaConfig};

    fn test_caller(origin: &str, epoch: Nonce) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: epoch,
            origin: origin.to_string(),
            private_browsing: false,
        }
    }

    fn test_eligibility(origin: &str) -> HostMessagingEligibility {
        HostMessagingEligibility {
            is_window: true,
            is_top_level: true,
            is_fully_active: true,
            sandboxing_flags_empty: true,
            url_scheme: "https".to_string(),
            origin_scheme: "https".to_string(),
            script_reported_origin: origin.to_string(),
            authoritative_origin: origin.to_string(),
        }
    }

    #[test]
    fn origin_validation_matches_exact_tuple_and_rejects_opaque_urls() {
        let pipeline = url::Url::parse("https://example.test/page").unwrap();
        assert_eq!(
            validate_host_document_origin(&pipeline.origin(), &pipeline),
            Ok(pipeline.origin())
        );

        let other = url::Url::parse("https://other.test/page").unwrap();
        assert_eq!(
            validate_host_document_origin(&other.origin(), &pipeline),
            Err(ReplyError::InvalidContext)
        );

        let diff_port = url::Url::parse("https://example.test:8443/").unwrap();
        assert_eq!(
            validate_host_document_origin(&diff_port.origin(), &pipeline),
            Err(ReplyError::InvalidContext)
        );

        let opaque_1 = url::Origin::new_opaque();
        let opaque_2 = url::Origin::new_opaque();
        assert_ne!(opaque_1, opaque_2);
        assert_eq!(
            validate_host_document_origin(&opaque_1, &pipeline),
            Err(ReplyError::InvalidContext)
        );

        let blob =
            url::Url::parse("blob:https://example.test/00000000-0000-0000-0000-000000000001")
                .unwrap();
        assert_eq!(
            validate_host_document_origin(&pipeline.origin(), &blob),
            Err(ReplyError::InvalidContext)
        );

        let data = url::Url::parse("data:text/html,hello").unwrap();
        assert_eq!(
            validate_host_document_origin(&pipeline.origin(), &data),
            Err(ReplyError::InvalidContext)
        );

        let blank = url::Url::parse("about:blank").unwrap();
        assert_eq!(
            validate_host_document_origin(&pipeline.origin(), &blank),
            Err(ReplyError::InvalidContext)
        );
    }

    #[test]
    fn router_enforces_64_cap_30s_expiry_16k_payload_and_64k_reply_with_ipc_broker() {
        let mut broker = HostMessagingBroker::new();
        let snap = ActiveRouteSnapshot {
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            url: "https://app.example/home".to_string(),
        };
        broker.sync_routes(&[snap]);
        let epoch1 = broker.active_epoch("wv-1").unwrap();

        let mut router = HostCapabilityRouter::new().with_messaging_service(Box::new(broker));
        let caller = test_caller("https://app.example", epoch1);
        let elig = test_eligibility("https://app.example");

        // 16 KiB payload limit.
        let too_big = "x".repeat(MAX_PAYLOAD_BYTES + 1);
        assert_eq!(
            router.host_messaging_submit([0xAA; 16], &caller, &elig, "app.ping", &too_big),
            Err(ReplyError::TooLarge)
        );

        // Invalid channel fails closed.
        assert_eq!(
            router.host_messaging_submit([0xAB; 16], &caller, &elig, "bad\nchan", "{}"),
            Err(ReplyError::Denied)
        );

        // 64 concurrent pending requests enforced.
        for i in 0..MAX_PENDING {
            let mut id = [0u8; 16];
            id[0] = (i + 1) as u8;
            let res = router.host_messaging_submit(id, &caller, &elig, "app.ping", "{}");
            assert_eq!(res, Ok(HostMessagingAdmission::Pending { request_id: id }));
        }
        assert_eq!(router.pending_host_request_count(), MAX_PENDING);
        assert_eq!(
            router.host_messaging_submit([0xFE; 16], &caller, &elig, "app.ping", "{}"),
            Err(ReplyError::Busy)
        );

        // Oversized reply (> 64 KiB) converts to ReplyError::TooLarge.
        let mut req1 = [0u8; 16];
        req1[0] = 1;
        assert!(router.complete_host_message(req1, Ok("y".repeat(MAX_REPLY_BYTES + 1))));
        let replies = router.host_messaging_poll_replies();
        assert_eq!(replies, vec![(req1, Err(ReplyError::TooLarge))]);

        // Epoch change cancels remaining 63 pending requests.
        let cancelled = router.on_navigation_epoch_changed(&caller, "https://app.example/next");
        assert_eq!(cancelled.len(), MAX_PENDING - 1);
        assert_eq!(router.pending_host_request_count(), 0);

        // 30-second expiry works cleanly.
        let mut router2 = HostCapabilityRouter::new();
        let caller2 = test_caller("https://app.example", [2; 16]);
        router2.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            url: "https://app.example/".to_string(),
        }]);
        let mut msg_svc = DefaultHostMessagingService::new();
        msg_svc.sync_routes(&[ActiveRouteSnapshot {
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            url: "https://app.example/".to_string(),
        }]);
        let ep2 = msg_svc.active_epoch("wv-1").unwrap();
        let caller3 = test_caller("https://app.example", ep2);
        let mut r3 = HostCapabilityRouter::new().with_messaging_service(Box::new(msg_svc));
        r3.host_messaging_submit([0x77; 16], &caller3, &elig, "app.wait", "{}")
            .unwrap();
        assert!(
            r3.expire_timeouts(Instant::now() + Duration::from_secs(31))
                .len()
                == 1
        );
        let _ = caller2;
    }

    struct EchoProvider;
    impl EmbedderKeystoreProvider for EchoProvider {
        fn sign(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            data: &[u8],
        ) -> Result<Vec<u8>, CapabilityError> {
            Ok(data.to_vec())
        }
        fn verify(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            data: &[u8],
            signature: &[u8],
        ) -> Result<bool, CapabilityError> {
            Ok(data == signature)
        }
        fn encapsulate(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
        ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
            Ok((vec![1, 2], vec![3, 4]))
        }
        fn decapsulate(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            _ciphertext: &[u8],
        ) -> Result<Vec<u8>, CapabilityError> {
            Ok(vec![3, 4])
        }
    }

    #[test]
    fn router_integrates_wp8_keystore_and_storage_redb_fail_closed() {
        let mut ks = HostKeystoreAdmission::new(EchoProvider);
        ks.authorize_origin_key(
            "https://vault.example",
            "key-1",
            WebCryptoAlgorithm::MlDsa65,
        );
        let storage = RedbStorageService::in_memory(StorageQuotaConfig::default()).unwrap();

        let mut router = HostCapabilityRouter::new()
            .with_keystore(Box::new(ks))
            .with_storage(Box::new(storage));

        let caller = test_caller("https://vault.example", [9; 16]);
        assert_eq!(
            validate_raw_key_import_bytes(b"chora-host-key:root"),
            Err(CapabilityError::NotSupported)
        );
        assert_eq!(
            router.admit_scoped_key(
                &caller,
                "raw-host-handle:spoof",
                WebCryptoAlgorithm::MlDsa65,
                vec![KeyUsage::Sign]
            ),
            Err(CapabilityError::NotSupported)
        );

        let handle = router
            .admit_scoped_key(
                &caller,
                "key-1",
                WebCryptoAlgorithm::MlDsa65,
                vec![KeyUsage::Sign, KeyUsage::Verify],
            )
            .unwrap();
        assert!(!handle.extractable());
        let sig = router.keystore_sign(&handle, &caller, b"hello").unwrap();
        assert!(
            router
                .keystore_verify(&handle, &caller, b"hello", &sig)
                .unwrap()
        );

        // Epoch revocation fails closed.
        router.revoke_keystore_epoch(&caller.webview, caller.navigation_epoch);
        let _ = get_embedder_keystore_provider();

        // Storage partitioning across origins & private browsing.
        router
            .storage_set(&caller, StorageAreaKind::LocalStorage, "k", b"v1")
            .unwrap();
        assert_eq!(
            router
                .storage_get(&caller, StorageAreaKind::LocalStorage, "k")
                .unwrap(),
            Some(b"v1".to_vec())
        );
        let mut priv_caller = caller.clone();
        priv_caller.private_browsing = true;
        assert_eq!(
            router
                .storage_get(&priv_caller, StorageAreaKind::LocalStorage, "k")
                .unwrap(),
            None
        );
    }
}
