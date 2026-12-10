//! Lifecycle-managed `HostMessaging` capability contracts and bounded pending-request state machine.

use browser_abi::ipc::{
    CallerContext, MAX_DEADLINE_SECS, MAX_PAYLOAD_BYTES, MAX_PENDING, MAX_REPLY_BYTES, Nonce,
    ReplyError, validate_channel_name,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

/// Content-side and constellation-side eligibility tuple for `HostMessaging` (Spec 05 §3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMessagingEligibility {
    pub is_window: bool,
    pub is_top_level: bool,
    pub is_fully_active: bool,
    pub sandboxing_flags_empty: bool,
    pub url_scheme: String,
    pub origin_scheme: String,
    pub script_reported_origin: String,
    pub authoritative_origin: String,
}

/// Validates that a document is an active, top-level, unsandboxed HTTP(S) Window whose
/// authoritative origin matches the script-reported origin.
pub fn validate_host_messaging_eligibility(
    eligibility: &HostMessagingEligibility,
) -> Result<(), ReplyError> {
    if !eligibility.is_window
        || !eligibility.is_top_level
        || !eligibility.is_fully_active
        || !eligibility.sandboxing_flags_empty
    {
        return Err(ReplyError::InvalidContext);
    }
    let url_http = eligibility.url_scheme.eq_ignore_ascii_case("http")
        || eligibility.url_scheme.eq_ignore_ascii_case("https");
    let origin_http = eligibility.origin_scheme.eq_ignore_ascii_case("http")
        || eligibility.origin_scheme.eq_ignore_ascii_case("https");
    if !url_http
        || !origin_http
        || eligibility.authoritative_origin.is_empty()
        || eligibility.authoritative_origin != eligibility.script_reported_origin
    {
        return Err(ReplyError::InvalidContext);
    }
    Ok(())
}

/// Enforces the 64 KiB `MAX_REPLY_BYTES` ceiling before delivering a reply to content.
pub fn bound_reply(body: &str) -> Result<&str, ReplyError> {
    if body.len() > MAX_REPLY_BYTES {
        return Err(ReplyError::TooLarge);
    }
    Ok(body)
}

/// Atomic cancellation flag shared weakly with `PendingHostRequests` so retained handles
/// never keep WebViews alive and can abort in-flight work immediately on drop/navigation.
#[derive(Clone, Debug)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn downgrade(&self) -> Weak<AtomicBool> {
        Arc::downgrade(&self.cancelled)
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Active route snapshot supplied by the engine turn loop to `PendingHostRequests::sync_routes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRouteSnapshot {
    pub webview: String,
    pub pipeline: String,
    pub url: String,
}

/// Metadata stored for each in-flight host message request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingRequestMeta {
    pub id: Nonce,
    pub webview: String,
    pub pipeline: String,
    pub navigation_epoch: Nonce,
    pub channel: String,
    pub deadline: Instant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveRouteState {
    pipeline: String,
    url: String,
    navigation_epoch: Nonce,
}

struct PendingEntry {
    meta: PendingRequestMeta,
    token: Weak<AtomicBool>,
}

/// Bounded (`MAX_PENDING = 64`), deadline-enforced (`MAX_DEADLINE_SECS = 30`) host request table.
pub struct PendingHostRequests {
    routes: BTreeMap<String, ActiveRouteState>,
    pending: BTreeMap<Nonce, PendingEntry>,
    epoch_counter: u128,
}

impl Default for PendingHostRequests {
    fn default() -> Self {
        Self::new()
    }
}

impl PendingHostRequests {
    pub fn new() -> Self {
        Self {
            routes: BTreeMap::new(),
            pending: BTreeMap::new(),
            epoch_counter: 1,
        }
    }

    fn next_epoch(&mut self) -> Nonce {
        let val = self.epoch_counter;
        self.epoch_counter = self.epoch_counter.wrapping_add(1).max(1);
        val.to_le_bytes()
    }

    /// Returns the currently active `navigation_epoch` for `webview`, if any.
    pub fn active_epoch(&self, webview: &str) -> Option<Nonce> {
        self.routes.get(webview).map(|r| r.navigation_epoch)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Synchronizes active `(webview, pipeline, url)` routes and rotates `navigation_epoch`
    /// whenever `pipeline` OR exact `url` changes (including same-document URL changes).
    /// Returns cancelled `(request_id, ReplyError::Cancelled)` pairs and marks their tokens cancelled.
    pub fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)> {
        let mut next_routes = BTreeMap::new();
        for snap in active {
            let epoch = match self.routes.get(&snap.webview) {
                Some(existing)
                    if existing.pipeline == snap.pipeline && existing.url == snap.url =>
                {
                    existing.navigation_epoch
                }
                _ => self.next_epoch(),
            };
            next_routes.insert(
                snap.webview.clone(),
                ActiveRouteState {
                    pipeline: snap.pipeline.clone(),
                    url: snap.url.clone(),
                    navigation_epoch: epoch,
                },
            );
        }
        self.routes = next_routes;

        let mut cancelled_ids = Vec::new();
        let mut stale_keys = Vec::new();
        for (id, entry) in &self.pending {
            let matches_route = self.routes.get(&entry.meta.webview).is_some_and(|r| {
                r.pipeline == entry.meta.pipeline
                    && r.navigation_epoch == entry.meta.navigation_epoch
            });
            if !matches_route {
                stale_keys.push(*id);
            }
        }
        for id in stale_keys {
            if let Some(entry) = self.pending.remove(&id) {
                if let Some(flag) = entry.token.upgrade() {
                    flag.store(true, Ordering::Release);
                }
                cancelled_ids.push((id, ReplyError::Cancelled));
            }
        }
        cancelled_ids
    }

    /// Admits a bounded host request against the active route epoch and returns a `CancellationToken`.
    pub fn admit(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        channel: &str,
        payload: &str,
        now: Instant,
    ) -> Result<CancellationToken, ReplyError> {
        validate_channel_name(channel)?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(ReplyError::TooLarge);
        }
        let route = self
            .routes
            .get(&caller.webview)
            .ok_or(ReplyError::InvalidContext)?;
        if route.pipeline != caller.pipeline || route.navigation_epoch != caller.navigation_epoch {
            return Err(ReplyError::InvalidContext);
        }
        if self.pending.len() >= MAX_PENDING {
            return Err(ReplyError::Busy);
        }
        if self.pending.contains_key(&id) {
            return Err(ReplyError::InvalidContext);
        }

        let token = CancellationToken::new();
        let meta = PendingRequestMeta {
            id,
            webview: caller.webview.clone(),
            pipeline: caller.pipeline.clone(),
            navigation_epoch: caller.navigation_epoch,
            channel: channel.to_string(),
            deadline: now + Duration::from_secs(MAX_DEADLINE_SECS),
        };
        self.pending.insert(
            id,
            PendingEntry {
                meta,
                token: token.downgrade(),
            },
        );
        Ok(token)
    }

    /// Returns the shortest remaining wait duration until the next request deadline.
    pub fn next_wait_duration(&self, now: Instant) -> Option<Duration> {
        self.pending
            .values()
            .map(|e| e.meta.deadline.saturating_duration_since(now))
            .min()
    }

    /// Expires all pending requests whose `deadline <= now`, returning `ReplyError::TimedOut`.
    pub fn expire(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)> {
        let mut expired = Vec::new();
        let keys: Vec<Nonce> = self
            .pending
            .iter()
            .filter(|(_, e)| e.meta.deadline <= now)
            .map(|(k, _)| *k)
            .collect();
        for id in keys {
            if let Some(entry) = self.pending.remove(&id) {
                if let Some(flag) = entry.token.upgrade() {
                    flag.store(true, Ordering::Release);
                }
                expired.push((id, ReplyError::TimedOut));
            }
        }
        expired
    }

    /// Atomically removes and returns a pending request for unique consumption on reply or cancel.
    pub fn take(&mut self, id: Nonce) -> Option<PendingRequestMeta> {
        self.pending.remove(&id).map(|e| e.meta)
    }

    /// Cancels all pending requests belonging to `webview` with `reason`.
    pub fn cancel_for_webview(
        &mut self,
        webview: &str,
        reason: ReplyError,
    ) -> Vec<(Nonce, ReplyError)> {
        let keys: Vec<Nonce> = self
            .pending
            .iter()
            .filter(|(_, e)| e.meta.webview == webview)
            .map(|(k, _)| *k)
            .collect();
        let mut out = Vec::with_capacity(keys.len());
        for id in keys {
            if let Some(entry) = self.pending.remove(&id) {
                if let Some(flag) = entry.token.upgrade() {
                    flag.store(true, Ordering::Release);
                }
                out.push((id, reason));
            }
        }
        out
    }

    /// Cancels every pending request across all WebViews (e.g., on engine shutdown).
    pub fn cancel_all(&mut self, reason: ReplyError) -> Vec<(Nonce, ReplyError)> {
        let all = core::mem::take(&mut self.pending);
        let mut out = Vec::with_capacity(all.len());
        for (id, entry) in all {
            if let Some(flag) = entry.token.upgrade() {
                flag.store(true, Ordering::Release);
            }
            out.push((id, reason));
        }
        out
    }
}

type ReplyCallback = Box<dyn FnOnce(Nonce, Result<String, ReplyError>) + Send>;

/// RAII host-side handle for an incoming page message request.
///
/// Dropping without responding or cancelling when `!is_cancelled()` automatically
/// sends `Err(ReplyError::Denied)` (fail-closed default).
pub struct HostMessageRequestHandle {
    id: Nonce,
    token: CancellationToken,
    responder: Option<ReplyCallback>,
    responded: bool,
}

impl HostMessageRequestHandle {
    pub fn new(id: Nonce, token: CancellationToken, responder: ReplyCallback) -> Self {
        Self {
            id,
            token,
            responder: Some(responder),
            responded: false,
        }
    }

    pub fn id(&self) -> Nonce {
        self.id
    }

    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    pub fn respond(mut self, result: Result<String, ReplyError>) {
        self.responded = true;
        if self.is_cancelled() {
            return;
        }
        let bounded = match result {
            Ok(body) => match bound_reply(&body) {
                Ok(_) => Ok(body),
                Err(err) => Err(err),
            },
            Err(err) => Err(err),
        };
        if let Some(cb) = self.responder.take() {
            cb(self.id, bounded);
        }
    }

    pub fn cancel(mut self) {
        self.responded = true;
        self.token.cancel();
        if let Some(cb) = self.responder.take() {
            cb(self.id, Err(ReplyError::Cancelled));
        }
    }
}

impl Drop for HostMessageRequestHandle {
    fn drop(&mut self) {
        if !self.responded
            && !self.is_cancelled()
            && let Some(cb) = self.responder.take()
        {
            cb(self.id, Err(ReplyError::Denied));
        }
    }
}

/// Service interface managing bounded, origin-scoped host messaging.
pub trait HostMessagingService {
    fn submit(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
        now: Instant,
    ) -> Result<CancellationToken, ReplyError>;
    fn respond(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool;
    fn cancel(&mut self, id: Nonce, reason: ReplyError) -> bool;
    fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)>;
    fn expire(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn valid_eligibility() -> HostMessagingEligibility {
        HostMessagingEligibility {
            is_window: true,
            is_top_level: true,
            is_fully_active: true,
            sandboxing_flags_empty: true,
            url_scheme: "https".to_string(),
            origin_scheme: "https".to_string(),
            script_reported_origin: "https://app.example:443".to_string(),
            authoritative_origin: "https://app.example:443".to_string(),
        }
    }

    fn caller_for(epoch: Nonce) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: epoch,
            origin: "https://app.example:443".to_string(),
            private_browsing: false,
        }
    }

    #[test]
    fn eligibility_denies_subframes_sandboxed_non_http_and_origin_mismatch() {
        assert_eq!(
            validate_host_messaging_eligibility(&valid_eligibility()),
            Ok(())
        );

        let mut iframe = valid_eligibility();
        iframe.is_top_level = false;
        assert_eq!(
            validate_host_messaging_eligibility(&iframe),
            Err(ReplyError::InvalidContext)
        );

        let mut sandboxed = valid_eligibility();
        sandboxed.sandboxing_flags_empty = false;
        assert_eq!(
            validate_host_messaging_eligibility(&sandboxed),
            Err(ReplyError::InvalidContext)
        );

        let mut blob_url = valid_eligibility();
        blob_url.url_scheme = "blob".to_string();
        assert_eq!(
            validate_host_messaging_eligibility(&blob_url),
            Err(ReplyError::InvalidContext)
        );

        let mut spoofed_origin = valid_eligibility();
        spoofed_origin.script_reported_origin = "https://evil.example".to_string();
        assert_eq!(
            validate_host_messaging_eligibility(&spoofed_origin),
            Err(ReplyError::InvalidContext)
        );
    }

    #[test]
    fn pending_requests_enforce_64_cap_30s_expiry_and_same_doc_url_rotation() {
        let mut pending = PendingHostRequests::new();
        let t0 = Instant::now();
        let snap1 = ActiveRouteSnapshot {
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            url: "https://app.example/home".to_string(),
        };
        assert!(pending.sync_routes(&[snap1]).is_empty());
        let epoch1 = pending.active_epoch("wv-1").unwrap();
        let caller = caller_for(epoch1);

        let mut tokens = Vec::new();
        for i in 0..MAX_PENDING {
            let mut id = [0u8; 16];
            id[0] = (i + 1) as u8;
            let tok = pending.admit(id, &caller, "ping", "{}", t0).unwrap();
            tokens.push((id, tok));
        }
        assert_eq!(pending.pending_count(), MAX_PENDING);
        assert!(matches!(
            pending.admit([0xFE; 16], &caller, "ping", "{}", t0),
            Err(ReplyError::Busy)
        ));

        // Same-document pushState / fragment URL change rotates epoch and cancels all in-flight
        let snap2 = ActiveRouteSnapshot {
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            url: "https://app.example/home#section2".to_string(),
        };
        let cancelled = pending.sync_routes(&[snap2]);
        assert_eq!(cancelled.len(), MAX_PENDING);
        assert!(cancelled.iter().all(|(_, r)| *r == ReplyError::Cancelled));
        assert!(tokens.iter().all(|(_, tok)| tok.is_cancelled()));
        let epoch2 = pending.active_epoch("wv-1").unwrap();
        assert_ne!(epoch1, epoch2);

        // 30-second deadline expiration
        let caller2 = caller_for(epoch2);
        let req_id = [0x99; 16];
        let tok2 = pending.admit(req_id, &caller2, "ping", "{}", t0).unwrap();
        assert_eq!(
            pending.next_wait_duration(t0 + Duration::from_secs(10)),
            Some(Duration::from_secs(20))
        );
        assert!(pending.expire(t0 + Duration::from_secs(29)).is_empty());
        let expired = pending.expire(t0 + Duration::from_secs(30));
        assert_eq!(expired, vec![(req_id, ReplyError::TimedOut)]);
        assert!(tok2.is_cancelled());
        assert_eq!(pending.take(req_id), None);
    }

    #[test]
    fn request_handle_drop_defaults_to_denied_and_cancelled_suppresses_reply() {
        type ReplyLog = Arc<Mutex<Vec<(Nonce, Result<String, ReplyError>)>>>;
        let log: ReplyLog = Arc::new(Mutex::new(Vec::new()));

        // Drop without responding -> ReplyError::Denied
        let id1 = [1u8; 16];
        let tok1 = CancellationToken::new();
        let log1 = Arc::clone(&log);
        {
            let _handle = HostMessageRequestHandle::new(
                id1,
                tok1,
                Box::new(move |id, res| {
                    log1.lock().unwrap().push((id, res));
                }),
            );
        }
        assert_eq!(
            log.lock().unwrap().as_slice(),
            &[(id1, Err(ReplyError::Denied))]
        );

        // Reply larger than 64 KiB -> TooLarge
        let id2 = [2u8; 16];
        let tok2 = CancellationToken::new();
        let log2 = Arc::clone(&log);
        let handle2 = HostMessageRequestHandle::new(
            id2,
            tok2,
            Box::new(move |id, res| {
                log2.lock().unwrap().push((id, res));
            }),
        );
        handle2.respond(Ok("x".repeat(MAX_REPLY_BYTES + 1)));
        assert_eq!(
            log.lock().unwrap().last().unwrap(),
            &(id2, Err(ReplyError::TooLarge))
        );

        // Cancelled token suppresses respond() and Drop()
        let before_len = log.lock().unwrap().len();
        let id3 = [3u8; 16];
        let tok3 = CancellationToken::new();
        tok3.cancel();
        let log3 = Arc::clone(&log);
        let handle3 = HostMessageRequestHandle::new(
            id3,
            tok3,
            Box::new(move |id, res| {
                log3.lock().unwrap().push((id, res));
            }),
        );
        handle3.respond(Ok("ignored".to_string()));
        assert_eq!(log.lock().unwrap().len(), before_len);
    }
}
