// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Dual social-web backend: this engine speaks Solid on its own.
//!
//! Tim Berners-Lee's WWW included a read-write web (an edit path, not
//! browse-only). Solid is that protocol family. **webizen-WWW-engine**
//! implements it as ordinary HTTP/LDP/WebID, with **no** Qualia crates
//! in this tree.
//!
//! Two equally valid hosts:
//!
//! 1. **Solid-native** — any Solid pod (Community Solid Server, NSS, a
//!    personal pod). Identity is a WebID. Writes are HTTP PUT/PATCH/POST.
//!    Users who never install QualiaDB still get social-web behaviour.
//! 2. **Qualia-plugged** — the Webizen product injects a host backend
//!    through this trait and the existing embedder seams
//!    (`EmbedderKeystoreProvider`, `ProtocolHandler`, `WebViewDelegate`).
//!    QualiaDB stays in Ring B (CC-BY-NC-ND-4.0). This clean-room crate is governed by CC-BY-NC-ND-4.0 (transitioning to Permissive Commons).
//!
//! The engine must keep working if the Qualia plug is absent.

use crate::solid::webid_tls::WebIdTlsSession;

/// Which identity fabric the current page is talking to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocialWebMode {
    /// W3C Solid / LDP / WebID against whatever origin the page named.
    SolidNative,
    /// Host (QualiaDB in the Webizen product) is supplying identity and storage.
    HostPlugged,
}

/// Read-write web verb. These map onto HTTP as Solid Protocol requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidWriteMethod {
    /// Create or replace an RDF or binary resource.
    Put,
    /// N3 / SPARQL-update patch of an RDF resource.
    Patch,
    /// Create inside an LDP Basic Container (`Slug`, `Link: rel=type`).
    Post,
    /// Remove a resource.
    Delete,
}

/// One write the page or chrome asked for. The engine (or host) performs it
/// over HTTP; this struct is the protocol-level intent, not a Qualia type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolidWriteRequest {
    pub method: SolidWriteMethod,
    pub url: String,
    pub content_type: String,
    pub body: Vec<u8>,
    /// Lost-update guard (`If-Match` with the current ETag).
    pub if_match: Option<String>,
    /// Container POST suggested name.
    pub slug: Option<String>,
    /// `Link: <ldp:Resource>; rel="type"` (or BasicContainer) on POST.
    pub link_type: Option<String>,
}

impl SolidWriteRequest {
    pub fn http_method(&self) -> &'static str {
        match self.method {
            SolidWriteMethod::Put => "PUT",
            SolidWriteMethod::Patch => "PATCH",
            SolidWriteMethod::Post => "POST",
            SolidWriteMethod::Delete => "DELETE",
        }
    }
}

/// Host-optional social-web services. Default is Solid-native (no host).
///
/// A Qualia embedder implements this in **its** crate and installs it on the
/// engine. This trait must not mention Qualia types.
pub trait SocialWebBackend: Send + Sync {
    fn mode(&self) -> SocialWebMode {
        SocialWebMode::SolidNative
    }

    /// WebID IRI for the current person, if they have one.
    fn webid(&self) -> Option<String> {
        None
    }

    /// WebID-TLS session used for client certificates. Must reuse a choice
    /// so the person is not prompted on every request.
    fn webid_tls(&self) -> &WebIdTlsSession;

    /// Whether this host can satisfy a write locally (Qualia vault) instead
    /// of sending it to a remote pod. Solid-native backends return false.
    fn intercepts_writes(&self) -> bool {
        false
    }
}

/// Built-in backend: any Solid origin, session-scoped WebID-TLS, no Qualia.
#[derive(Debug, Default)]
pub struct SolidNativeBackend {
    tls: WebIdTlsSession,
    webid: std::sync::Mutex<Option<String>>,
}

impl SolidNativeBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_webid(&self, webid: Option<String>) {
        *self.webid.lock().unwrap() = webid;
    }
}

impl SocialWebBackend for SolidNativeBackend {
    fn webid(&self) -> Option<String> {
        self.webid.lock().unwrap().clone()
    }

    fn webid_tls(&self) -> &WebIdTlsSession {
        &self.tls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_native_is_independent_of_a_host_plug() {
        let backend = SolidNativeBackend::new();
        assert_eq!(backend.mode(), SocialWebMode::SolidNative);
        assert!(!backend.intercepts_writes());
        assert!(backend.webid().is_none());
        backend.set_webid(Some("https://alice.example/profile/card#me".into()));
        assert_eq!(
            backend.webid().as_deref(),
            Some("https://alice.example/profile/card#me")
        );
    }

    #[test]
    fn write_methods_are_http() {
        let put = SolidWriteRequest {
            method: SolidWriteMethod::Put,
            url: "https://alice.example/notes/1".into(),
            content_type: crate::solid::MEDIA_TURTLE.into(),
            body: b"<#> a <https://www.w3.org/ns/ldp#Resource> .".to_vec(),
            if_match: Some("\"etag-1\"".into()),
            slug: None,
            link_type: None,
        };
        assert_eq!(put.http_method(), "PUT");
        assert_eq!(SolidWriteMethod::Patch, SolidWriteMethod::Patch);
        assert_eq!(
            SolidWriteRequest {
                method: SolidWriteMethod::Post,
                url: "https://alice.example/notes/".into(),
                content_type: crate::solid::MEDIA_TURTLE.into(),
                body: vec![],
                if_match: None,
                slug: Some("2".into()),
                link_type: Some(crate::solid::LDP_RESOURCE.into()),
            }
            .http_method(),
            "POST"
        );
    }
}
