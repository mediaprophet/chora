// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! WebID-TLS client identity with **session reuse**.
//!
//! WebID-TLS presents an X.509 client certificate whose SAN is the person's
//! WebID. rustls already accepts a `ResolvesClientCert` on
//! [`crate::connector::TlsConfiguration`]. What WWW users cannot tolerate is a
//! certificate picker on **every** HTTP request.
//!
//! This session remembers the choice:
//!
//! - **Use** a named identity for this origin (or for the whole session when
//!   the key is [`SESSION_WIDE`]).
//! - **Decline** mTLS for this origin, and do not ask again until
//!   [`WebIdTlsSession::forget`].
//!
//! The embedder (Qualia host, or a Solid-only shell) supplies the actual
//! certificate bytes through `EmbedderKeystoreProvider`. This type only
//! records *whether to prompt*.

use std::collections::HashMap;
use std::sync::Mutex;

/// Cache key meaning "one WebID cert for every Solid origin this session".
pub const SESSION_WIDE: &str = "*";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WebIdTlsChoice {
    /// Embedder identity id (keystore handle, not the cert bytes).
    UseIdentity(String),
    /// Person declined. Do not pop up again this session.
    Decline,
}

#[derive(Debug, Default)]
pub struct WebIdTlsSession {
    remembered: Mutex<HashMap<String, WebIdTlsChoice>>,
}

impl WebIdTlsSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a previous choice without prompting.
    pub fn remembered(&self, origin: &str) -> Option<WebIdTlsChoice> {
        let map = self.remembered.lock().unwrap();
        map.get(origin)
            .cloned()
            .or_else(|| map.get(SESSION_WIDE).cloned())
    }

    /// Prompt at most once per origin (or session-wide). `ask` is skipped when
    /// a choice is already stored.
    pub fn choose(
        &self,
        origin: &str,
        ask: impl FnOnce() -> Option<WebIdTlsChoice>,
    ) -> Option<WebIdTlsChoice> {
        if let Some(existing) = self.remembered(origin) {
            return match existing {
                WebIdTlsChoice::Decline => None,
                other => Some(other),
            };
        }
        let choice = ask()?;
        self.remembered
            .lock()
            .unwrap()
            .insert(origin.to_string(), choice.clone());
        match choice {
            WebIdTlsChoice::Decline => None,
            other => Some(other),
        }
    }

    /// Remember one WebID certificate for every origin this session.
    pub fn remember_session_wide(&self, identity_id: String) {
        self.remembered
            .lock()
            .unwrap()
            .insert(SESSION_WIDE.to_string(), WebIdTlsChoice::UseIdentity(identity_id));
    }

    pub fn forget(&self, origin: &str) {
        self.remembered.lock().unwrap().remove(origin);
    }

    pub fn forget_all(&self) {
        self.remembered.lock().unwrap().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn second_request_does_not_prompt() {
        let session = WebIdTlsSession::new();
        let prompts = AtomicU32::new(0);
        let ask = || {
            prompts.fetch_add(1, Ordering::SeqCst);
            Some(WebIdTlsChoice::UseIdentity("webid:alice".into()))
        };
        let first = session.choose("https://pod.example", ask);
        let second = session.choose("https://pod.example", || {
            prompts.fetch_add(1, Ordering::SeqCst);
            panic!("must not prompt again");
        });
        assert_eq!(first, second);
        assert_eq!(prompts.load(Ordering::SeqCst), 1);
        assert_eq!(
            session.remembered("https://pod.example"),
            Some(WebIdTlsChoice::UseIdentity("webid:alice".into()))
        );
    }

    #[test]
    fn decline_is_sticky_for_the_session() {
        let session = WebIdTlsSession::new();
        assert!(
            session
                .choose("https://pod.example", || Some(WebIdTlsChoice::Decline))
                .is_none()
        );
        assert!(
            session
                .choose("https://pod.example", || panic!("must not re-prompt"))
                .is_none()
        );
    }

    #[test]
    fn session_wide_webid_covers_every_origin() {
        let session = WebIdTlsSession::new();
        session.remember_session_wide("webid:alice".into());
        assert_eq!(
            session.remembered("https://other.example"),
            Some(WebIdTlsChoice::UseIdentity("webid:alice".into()))
        );
        session.forget_all();
        assert!(session.remembered("https://other.example").is_none());
    }
}
