//! Fail-closed per-origin permission prompt queue implementing
//! `host_capabilities::net_storage::PermissionCapability`.

use std::collections::{HashMap, VecDeque};

use browser_abi::ipc::CallerContext;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{PermissionCapability, PermissionDecision, PermissionKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::persistence::ProfilePersistence;

/// Explicit user choice resolving a queued permission prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermissionGrantChoice {
    AllowOnce,
    AllowAlways,
    Deny,
}

/// Queued permission prompt waiting for explicit human confirmation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPermissionPrompt {
    pub id: u64,
    pub origin: String,
    pub kind: PermissionKind,
    pub private_browsing: bool,
    pub requested_at_ms: u64,
}

/// Errors emitted by `PermissionPromptQueue`.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum PermissionQueueError {
    #[error("permission prompt {0} not found")]
    NotFound(u64),
    #[error("persistence failure: {0}")]
    Persistence(String),
}

/// Fail-closed per-origin permission prompt queue.
///
/// - Never auto-grants permissions for background/unfocused windows or untrusted origins.
/// - `AllowOnce` is strictly session-ephemeral.
/// - `AllowAlways` is only persisted to `ProfilePersistence` when `!private_browsing`.
#[derive(Debug, Default)]
pub struct PermissionPromptQueue {
    next_prompt_id: u64,
    window_focused: bool,
    pending: VecDeque<PendingPermissionPrompt>,
    session_grants: HashMap<(String, PermissionKind, bool), PermissionDecision>,
    persistent_cache: HashMap<(String, PermissionKind), PermissionDecision>,
}

impl PermissionPromptQueue {
    pub fn new(window_focused: bool) -> Self {
        Self {
            next_prompt_id: 1,
            window_focused,
            pending: VecDeque::new(),
            session_grants: HashMap::new(),
            persistent_cache: HashMap::new(),
        }
    }

    pub fn set_window_focused(&mut self, focused: bool) {
        self.window_focused = focused;
    }

    pub fn is_window_focused(&self) -> bool {
        self.window_focused
    }

    pub fn pending_prompts(&self) -> &VecDeque<PendingPermissionPrompt> {
        &self.pending
    }

    /// Loads persisted non-private permission decisions from `ProfilePersistence`.
    pub fn sync_from_persistence(
        &mut self,
        origin: &str,
        kind: PermissionKind,
        persistence: &ProfilePersistence,
    ) {
        if let Some(decision) = persistence.query_permission(origin, kind, false) {
            self.persistent_cache
                .insert((origin.to_string(), kind), decision);
        }
    }

    /// Enqueues a permission request if the window is focused and the origin is eligible;
    /// otherwise fails closed with `PermissionDecision::Denied`.
    pub fn enqueue_request(
        &mut self,
        caller: &CallerContext,
        kind: PermissionKind,
        now_ms: u64,
    ) -> Result<PermissionDecision, CapabilityError> {
        if !is_origin_eligible(&caller.origin) {
            return Ok(PermissionDecision::Denied);
        }
        let existing = self.query_permission(caller, kind);
        if existing != PermissionDecision::Prompt {
            return Ok(existing);
        }
        // Fail closed for background / unfocused windows
        if !self.window_focused {
            return Ok(PermissionDecision::Denied);
        }

        if !self.pending.iter().any(|p| {
            p.origin == caller.origin
                && p.kind == kind
                && p.private_browsing == caller.private_browsing
        }) {
            let id = self.next_prompt_id;
            self.next_prompt_id = self.next_prompt_id.saturating_add(1);
            self.pending.push_back(PendingPermissionPrompt {
                id,
                origin: caller.origin.clone(),
                kind,
                private_browsing: caller.private_browsing,
                requested_at_ms: now_ms,
            });
        }
        Ok(PermissionDecision::Prompt)
    }

    /// Resolves a queued prompt using explicit user decision (`AllowOnce`, `AllowAlways`, `Deny`).
    pub fn resolve_prompt(
        &mut self,
        prompt_id: u64,
        choice: PermissionGrantChoice,
        persistence: Option<&mut ProfilePersistence>,
    ) -> Result<PermissionDecision, PermissionQueueError> {
        let pos = self
            .pending
            .iter()
            .position(|p| p.id == prompt_id)
            .ok_or(PermissionQueueError::NotFound(prompt_id))?;
        let prompt = self.pending.remove(pos).expect("index valid");

        let decision = match choice {
            PermissionGrantChoice::AllowOnce | PermissionGrantChoice::AllowAlways => {
                PermissionDecision::Granted
            }
            PermissionGrantChoice::Deny => PermissionDecision::Denied,
        };

        match choice {
            PermissionGrantChoice::AllowOnce => {
                self.session_grants.insert(
                    (prompt.origin, prompt.kind, prompt.private_browsing),
                    decision,
                );
            }
            PermissionGrantChoice::AllowAlways | PermissionGrantChoice::Deny => {
                self.session_grants.insert(
                    (prompt.origin.clone(), prompt.kind, prompt.private_browsing),
                    decision,
                );
                if !prompt.private_browsing {
                    self.persistent_cache
                        .insert((prompt.origin.clone(), prompt.kind), decision);
                    if let Some(persist) = persistence {
                        persist
                            .set_permission_decision(&prompt.origin, prompt.kind, decision, false)
                            .map_err(|e| PermissionQueueError::Persistence(e.to_string()))?;
                    }
                }
            }
        }

        Ok(decision)
    }

    /// Clears all ephemeral private-browsing session decisions on private session close.
    pub fn clear_private_decisions(&mut self) {
        self.session_grants
            .retain(|(_, _, is_private), _| !*is_private);
        self.pending.retain(|p| !p.private_browsing);
    }
}

impl PermissionCapability for PermissionPromptQueue {
    fn query_permission(&self, caller: &CallerContext, kind: PermissionKind) -> PermissionDecision {
        if !is_origin_eligible(&caller.origin) {
            return PermissionDecision::Denied;
        }
        if let Some(&d) =
            self.session_grants
                .get(&(caller.origin.clone(), kind, caller.private_browsing))
        {
            return d;
        }
        if !caller.private_browsing
            && let Some(&d) = self.persistent_cache.get(&(caller.origin.clone(), kind))
        {
            return d;
        }
        PermissionDecision::Prompt
    }

    fn request_permission(
        &mut self,
        caller: &CallerContext,
        kind: PermissionKind,
    ) -> Result<PermissionDecision, CapabilityError> {
        self.enqueue_request(caller, kind, 0)
    }
}

fn is_origin_eligible(origin: &str) -> bool {
    let trimmed = origin.trim();
    !trimmed.is_empty()
        && trimmed != "null"
        && (trimmed.starts_with("https://")
            || trimmed.starts_with("http://localhost")
            || trimmed.starts_with("http://127.0.0.1")
            || trimmed.starts_with("qualia://")
            || trimmed.starts_with("solid://"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_caller(origin: &str, private_browsing: bool) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv1".to_string(),
            pipeline: "p1".to_string(),
            navigation_epoch: [2; 16],
            origin: origin.to_string(),
            private_browsing,
        }
    }

    #[test]
    fn permission_queue_fails_closed_for_background_untrusted_and_private_mode() {
        let mut persist = ProfilePersistence::in_memory().unwrap();
        let mut queue = PermissionPromptQueue::new(false);

        let trusted = mk_caller("https://app.example", false);
        // Unfocused background window MUST deny without prompting
        assert_eq!(
            queue
                .request_permission(&trusted, PermissionKind::Camera)
                .unwrap(),
            PermissionDecision::Denied
        );
        assert!(queue.pending_prompts().is_empty());

        // Focus window and test untrusted origin -> Denied
        queue.set_window_focused(true);
        let untrusted = mk_caller("null", false);
        assert_eq!(
            queue
                .request_permission(&untrusted, PermissionKind::Geolocation)
                .unwrap(),
            PermissionDecision::Denied
        );

        // Trusted origin -> Prompt -> AllowAlways persists when !private_browsing
        assert_eq!(
            queue
                .enqueue_request(&trusted, PermissionKind::ClipboardRead, 100)
                .unwrap(),
            PermissionDecision::Prompt
        );
        let pid = queue.pending_prompts().front().unwrap().id;
        assert_eq!(
            queue
                .resolve_prompt(pid, PermissionGrantChoice::AllowAlways, Some(&mut persist))
                .unwrap(),
            PermissionDecision::Granted
        );
        assert_eq!(
            persist.query_permission("https://app.example", PermissionKind::ClipboardRead, false),
            Some(PermissionDecision::Granted)
        );

        // Private mode AllowAlways stays strictly ephemeral and NEVER hits persistence
        let priv_caller = mk_caller("https://app.example", true);
        assert_eq!(
            queue.query_permission(&priv_caller, PermissionKind::ClipboardRead),
            PermissionDecision::Prompt
        );
        queue
            .enqueue_request(&priv_caller, PermissionKind::ClipboardRead, 200)
            .unwrap();
        let priv_pid = queue.pending_prompts().front().unwrap().id;
        queue
            .resolve_prompt(
                priv_pid,
                PermissionGrantChoice::AllowAlways,
                Some(&mut persist),
            )
            .unwrap();
        assert_eq!(
            queue.query_permission(&priv_caller, PermissionKind::ClipboardRead),
            PermissionDecision::Granted
        );
        assert_eq!(
            persist.query_permission("https://app.example", PermissionKind::ClipboardRead, true),
            None
        );

        queue.clear_private_decisions();
        assert_eq!(
            queue.query_permission(&priv_caller, PermissionKind::ClipboardRead),
            PermissionDecision::Prompt
        );
    }
}
