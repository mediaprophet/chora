// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Authoritative `HostMessagingBroker` enforcing Spec 05 lifecycle, eligibility,
//! bounded concurrency (`64`), 30-second timeout, same-doc URL epoch rotation,
//! and fail-closed `HostMessageRequestHandle` drop-defaults-to-`Denied`.

use crate::message_lifecycle::PendingRequests;
use browser_abi::ipc::{CallerContext, MAX_DEADLINE_SECS, MAX_PENDING, Nonce, ReplyError};
use host_capabilities::messaging::{
    ActiveRouteSnapshot, CancellationToken, HostMessageRequestHandle, HostMessagingEligibility,
    HostMessagingService, PendingHostRequests, bound_reply, validate_host_messaging_eligibility,
};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

type ReplyCallback = Box<dyn FnOnce(Nonce, Result<String, ReplyError>) + Send>;
type ChannelHandler = Box<dyn Fn(&CallerContext, &str) -> Result<String, ReplyError> + Send>;

/// Borrowed submission parameters for [`HostMessagingBroker::dispatch_request`]
/// and [`HostMessagingBroker::submit_with_callback`].
pub struct HostMessageSubmission<'a> {
    pub id: Nonce,
    pub caller: &'a CallerContext,
    pub eligibility: &'a HostMessagingEligibility,
    pub channel: &'a str,
    pub payload: &'a str,
    pub now: Instant,
}

/// Route-bound host messaging broker uniting `PendingHostRequests`,
/// `PendingRequests` responder ownership, and `HostMessageRequestHandle`.
pub struct HostMessagingBroker {
    state: PendingHostRequests,
    responders: PendingRequests<Nonce, (String, String, Nonce), ReplyCallback>,
    shutting_down: bool,
}

impl Default for HostMessagingBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMessagingBroker {
    pub fn new() -> Self {
        Self {
            state: PendingHostRequests::new(),
            responders: PendingRequests::new(MAX_PENDING, Duration::from_secs(MAX_DEADLINE_SECS)),
            shutting_down: false,
        }
    }

    pub fn active_epoch(&self, webview: &str) -> Option<Nonce> {
        self.state.active_epoch(webview)
    }

    pub fn pending_count(&self) -> usize {
        self.state.pending_count()
    }

    pub fn next_wait_duration(&self, now: Instant) -> Option<Duration> {
        self.state.next_wait_duration(now)
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
    }

    /// Submits an engine-supplied `CallerContext` + `HostMessagingEligibility` and binds
    /// a `ReplyCallback`, returning an RAII `HostMessageRequestHandle` whose `Drop`
    /// defaults to `ReplyError::Denied` if neither `respond` nor `cancel` was called.
    pub fn dispatch_request(
        &mut self,
        submission: HostMessageSubmission<'_>,
        responder: ReplyCallback,
    ) -> Result<HostMessageRequestHandle, ReplyError> {
        let HostMessageSubmission {
            id,
            caller,
            eligibility,
            channel,
            payload,
            now,
        } = submission;
        if self.shutting_down {
            responder(id, Err(ReplyError::Unavailable));
            return Err(ReplyError::Unavailable);
        }
        if let Err(err) = validate_host_messaging_eligibility(eligibility) {
            responder(id, Err(err));
            return Err(err);
        }
        // Authoritative origin check: caller.origin must match validated eligibility.authoritative_origin.
        if caller.origin != eligibility.authoritative_origin {
            responder(id, Err(ReplyError::InvalidContext));
            return Err(ReplyError::InvalidContext);
        }
        let token = match self.state.admit(id, caller, channel, payload, now) {
            Ok(tok) => tok,
            Err(err) => {
                responder(id, Err(err));
                return Err(err);
            }
        };

        let route_key = (
            caller.webview.clone(),
            caller.pipeline.clone(),
            caller.navigation_epoch,
        );
        // Track an internal completion slot so timeout/navigation can reject via `responder`
        // if the caller hasn't already consumed the handle, while giving the caller the RAII handle.
        let _ = self
            .responders
            .insert(id, route_key, Box::new(|_, _| {}), now);

        Ok(HostMessageRequestHandle::new(id, token, responder))
    }

    /// Dispatches a `Control::PageRequest` using an authoritative route-backed responder map
    /// that completes either when the host calls `respond_pending` or when timeout/navigation fires.
    pub fn submit_with_callback(
        &mut self,
        submission: HostMessageSubmission<'_>,
        on_reply: ReplyCallback,
    ) -> Result<CancellationToken, ReplyError> {
        let HostMessageSubmission {
            id,
            caller,
            eligibility,
            channel,
            payload,
            now,
        } = submission;
        if self.shutting_down {
            on_reply(id, Err(ReplyError::Unavailable));
            return Err(ReplyError::Unavailable);
        }
        if let Err(err) = validate_host_messaging_eligibility(eligibility) {
            on_reply(id, Err(err));
            return Err(err);
        }
        if caller.origin != eligibility.authoritative_origin {
            on_reply(id, Err(ReplyError::InvalidContext));
            return Err(ReplyError::InvalidContext);
        }
        let token = match self.state.admit(id, caller, channel, payload, now) {
            Ok(tok) => tok,
            Err(err) => {
                on_reply(id, Err(err));
                return Err(err);
            }
        };
        let route_key = (
            caller.webview.clone(),
            caller.pipeline.clone(),
            caller.navigation_epoch,
        );
        if let Err(cb) = self.responders.insert(id, route_key, on_reply, now) {
            let _ = self.state.take(id);
            cb(id, Err(ReplyError::Busy));
            return Err(ReplyError::Busy);
        }
        Ok(token)
    }

    /// Delivers a host reply for `id` (enforcing `MAX_REPLY_BYTES = 64 KiB`).
    pub fn complete(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool {
        let Some(_meta) = self.state.take(id) else {
            return false;
        };
        if let Some(req) = self.responders.take(id) {
            let bounded = match body {
                Ok(text) => match bound_reply(&text) {
                    Ok(_) => Ok(text),
                    Err(err) => Err(err),
                },
                Err(err) => Err(err),
            };
            (req.responder)(id, bounded);
        }
        true
    }

    /// Cancels all pending requests for `webview` with `reason`.
    pub fn cancel_for_webview(
        &mut self,
        webview: &str,
        reason: ReplyError,
    ) -> Vec<(Nonce, ReplyError)> {
        let cancelled = self.state.cancel_for_webview(webview, reason);
        for (id, err) in &cancelled {
            if let Some(req) = self.responders.take(*id) {
                (req.responder)(*id, Err(*err));
            }
        }
        cancelled
    }

    /// Shuts down the broker, cancelling every pending request with `ReplyError::Unavailable`.
    pub fn shutdown(&mut self) -> Vec<(Nonce, ReplyError)> {
        self.shutting_down = true;
        let cancelled = self.state.cancel_all(ReplyError::Unavailable);
        for (id, err) in &cancelled {
            if let Some(req) = self.responders.take(*id) {
                (req.responder)(*id, Err(*err));
            }
        }
        cancelled
    }
}

impl HostMessagingService for HostMessagingBroker {
    fn submit(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
        now: Instant,
    ) -> Result<CancellationToken, ReplyError> {
        if self.shutting_down {
            return Err(ReplyError::Unavailable);
        }
        validate_host_messaging_eligibility(eligibility)?;
        if caller.origin != eligibility.authoritative_origin {
            return Err(ReplyError::InvalidContext);
        }
        self.state.admit(id, caller, channel, payload, now)
    }

    fn respond(&mut self, id: Nonce, body: Result<String, ReplyError>) -> bool {
        self.complete(id, body)
    }

    fn cancel(&mut self, id: Nonce, reason: ReplyError) -> bool {
        let Some(_meta) = self.state.take(id) else {
            return false;
        };
        if let Some(req) = self.responders.take(id) {
            (req.responder)(id, Err(reason));
        }
        true
    }

    fn sync_routes(&mut self, active: &[ActiveRouteSnapshot]) -> Vec<(Nonce, ReplyError)> {
        let cancelled = self.state.sync_routes(active);
        for (id, err) in &cancelled {
            if let Some(req) = self.responders.take(*id) {
                (req.responder)(*id, Err(*err));
            }
        }
        cancelled
    }

    fn expire(&mut self, now: Instant) -> Vec<(Nonce, ReplyError)> {
        let expired = self.state.expire(now);
        for (id, err) in &expired {
            if let Some(req) = self.responders.take(*id) {
                (req.responder)(*id, Err(*err));
            }
        }
        expired
    }
}

/// Channel-handler registry mapping channel names to synchronous host handlers.
/// Unregistered channels fail closed with `ReplyError::Denied`.
#[derive(Default)]
pub struct ChannelHandlerRegistry {
    handlers: BTreeMap<String, ChannelHandler>,
}

impl ChannelHandlerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<F>(&mut self, channel: impl Into<String>, handler: F)
    where
        F: Fn(&CallerContext, &str) -> Result<String, ReplyError> + Send + 'static,
    {
        self.handlers.insert(channel.into(), Box::new(handler));
    }

    /// Invokes a registered handler or fails closed with `ReplyError::Denied`
    /// (body text never grants authority).
    pub fn invoke(
        &self,
        caller: &CallerContext,
        channel: &str,
        payload: &str,
    ) -> Result<String, ReplyError> {
        let Some(handler) = self.handlers.get(channel) else {
            return Err(ReplyError::Denied);
        };
        let reply = handler(caller, payload)?;
        bound_reply(&reply)?;
        Ok(reply)
    }
}
