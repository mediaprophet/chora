// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Native Solid Protocol / LDP / WebID-TLS client support (Spec 04 §2),
//! adapted from provenance-cleared `vendor/first-party-chora-cleared/wp7_wp12_solid/`
//! onto `host_capabilities::tls_protocols` and `rustls`.

use std::fmt;
use std::sync::{Arc, Mutex};

use browser_abi::ipc::CallerContext;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{FetchDestination, FetchRequest, NetworkCapability};
pub use host_capabilities::tls_protocols::{
    ACCEPT_SOLID_DOCUMENT, SPARQL_UPDATE_MEDIA_TYPE, SocialWebBackend, SolidDiscovery,
    SolidWriteMethod, SolidWriteRequest, WebIdTlsChoice, WebIdTlsSession, is_rdf_media_type,
};
use rustls::SignatureScheme;
use rustls::client::ResolvesClientCert;
use rustls::sign::CertifiedKey;

/// LDP namespace.
pub const NS_LDP: &str = "http://www.w3.org/ns/ldp#";
/// Solid terms namespace.
pub const NS_SOLID: &str = "http://www.w3.org/ns/solid/terms#";
/// ACL namespace (WAC).
pub const NS_ACL: &str = "http://www.w3.org/ns/auth/acl#";

pub const LDP_RESOURCE: &str = "http://www.w3.org/ns/ldp#Resource";
pub const LDP_RDF_SOURCE: &str = "http://www.w3.org/ns/ldp#RDFSource";
pub const LDP_NON_RDF_SOURCE: &str = "http://www.w3.org/ns/ldp#NonRDFSource";
pub const LDP_CONTAINER: &str = "http://www.w3.org/ns/ldp#Container";
pub const LDP_BASIC_CONTAINER: &str = "http://www.w3.org/ns/ldp#BasicContainer";
pub const LDP_INBOX: &str = "http://www.w3.org/ns/ldp#inbox";
pub const SOLID_STORAGE: &str = "http://www.w3.org/ns/solid/terms#storage";
pub const SOLID_TYPE_INDEX: &str = "http://www.w3.org/ns/solid/terms#typeIndex";

pub const MEDIA_TURTLE: &str = "text/turtle";
pub const MEDIA_JSON_LD: &str = "application/ld+json";
pub const MEDIA_N3: &str = "text/n3";
pub const MEDIA_NTRIPLES: &str = "application/n-triples";

/// Parses all `Link` headers in a response header list (supporting relative IRI targets like `<.acl>`).
pub fn solid_discovery_from_headers(headers: &[(String, String)]) -> SolidDiscovery {
    let joined = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("link"))
        .map(|(_, v)| v.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    SolidDiscovery::parse_link_header(&joined)
}

/// Maps `SolidWriteMethod` to its HTTP verb.
pub const fn solid_write_http_method(method: SolidWriteMethod) -> &'static str {
    match method {
        SolidWriteMethod::Put => "PUT",
        SolidWriteMethod::Patch => "PATCH",
        SolidWriteMethod::Post => "POST",
        SolidWriteMethod::Delete => "DELETE",
    }
}

/// Dispatches a `SolidWriteRequest` over HTTP via `NetworkCapability` (`Solid-native` mode)
/// or via `SocialWebBackend::submit_write` when `intercepts_writes()` is true (`HostPlugged` mode).
pub fn execute_solid_write(
    network: &mut dyn NetworkCapability,
    backend: &mut dyn SocialWebBackend,
    caller: &CallerContext,
    write: SolidWriteRequest,
) -> Result<host_capabilities::tls_protocols::ProtocolResponse, CapabilityError> {
    if backend.intercepts_writes() {
        return backend.submit_write(write);
    }

    let mut headers = Vec::new();
    if !write.content_type.is_empty() {
        headers.push(("Content-Type".to_string(), write.content_type));
    }
    if let Some(if_match) = write.if_match {
        headers.push(("If-Match".to_string(), if_match));
    }
    if let Some(slug) = write.slug {
        headers.push(("Slug".to_string(), slug));
    }
    if let Some(link_type) = write.link_type {
        headers.push(("Link".to_string(), format!("<{link_type}>; rel=\"type\"")));
    }

    let resp = network.fetch(
        caller,
        FetchRequest {
            url: write.url,
            method: solid_write_http_method(write.method).to_string(),
            destination: FetchDestination::Fetch,
            headers,
            body: Some(write.body),
            solid_content_negotiation: true,
        },
    )?;

    let content_type = resp
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();

    Ok(host_capabilities::tls_protocols::ProtocolResponse {
        status: resp.status,
        content_type,
        headers: resp.headers,
        body: resp.body,
    })
}

/// Built-in Solid-native `SocialWebBackend` (no Qualia dependency; writes execute over HTTP).
#[derive(Debug, Default)]
pub struct SolidNativeBackend {
    webid: Option<String>,
}

impl SolidNativeBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_webid(&mut self, webid: Option<String>) {
        self.webid = webid;
    }
}

impl SocialWebBackend for SolidNativeBackend {
    fn is_host_plugged(&self) -> bool {
        false
    }

    fn webid(&self) -> Option<&str> {
        self.webid.as_deref()
    }

    fn intercepts_writes(&self) -> bool {
        false
    }

    fn submit_write(
        &mut self,
        _req: SolidWriteRequest,
    ) -> Result<host_capabilities::tls_protocols::ProtocolResponse, CapabilityError> {
        Err(CapabilityError::NotSupported)
    }
}

type PromptChoiceFn = dyn Fn(&str) -> Option<WebIdTlsChoice> + Send + Sync;
type KeyLookupFn = dyn Fn(&str) -> Option<Arc<CertifiedKey>> + Send + Sync;

/// Bridges `WebIdTlsSession` prompt-at-most-once selection onto `rustls::client::ResolvesClientCert`.
pub struct WebIdClientCertResolver {
    origin: String,
    session: Arc<Mutex<WebIdTlsSession>>,
    prompt_choice: Arc<PromptChoiceFn>,
    lookup_key: Arc<KeyLookupFn>,
}

impl fmt::Debug for WebIdClientCertResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebIdClientCertResolver")
            .field("origin", &self.origin)
            .finish()
    }
}

impl WebIdClientCertResolver {
    pub fn new(
        origin: impl Into<String>,
        session: Arc<Mutex<WebIdTlsSession>>,
        prompt_choice: impl Fn(&str) -> Option<WebIdTlsChoice> + Send + Sync + 'static,
        lookup_key: impl Fn(&str) -> Option<Arc<CertifiedKey>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            origin: origin.into(),
            session,
            prompt_choice: Arc::new(prompt_choice),
            lookup_key: Arc::new(lookup_key),
        }
    }
}

impl ResolvesClientCert for WebIdClientCertResolver {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        let identity_id = {
            let mut session = self.session.lock().ok()?;
            session.choose(&self.origin, || (self.prompt_choice)(&self.origin))?
        };
        (self.lookup_key)(&identity_id)
    }

    fn has_certs(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::BrowserNetworkService;
    use crate::tls::{CACertificates, CRYPTO_PROVIDER_CACHE, TlsConfiguration};
    use host_capabilities::tls_protocols::ProtocolRegistry;
    use rcgen::{
        BasicConstraints, CertificateParams, CertifiedIssuer, ExtendedKeyUsagePurpose, IsCa,
        KeyPair,
    };
    use rustls::pki_types::{PrivatePkcs8KeyDer, ServerName};
    use rustls::{ClientConnection, RootCertStore, ServerConfig, ServerConnection};
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn relative_link_discovery_and_native_backend_mode() {
        let headers = vec![
            ("Link".into(), r#"<.acl>; rel="acl""#.into()),
            (
                "Link".into(),
                r#"</inbox/>; rel="http://www.w3.org/ns/ldp#inbox", <http://www.w3.org/ns/ldp#BasicContainer>; rel="type""#.into(),
            ),
            (
                "Link".into(),
                r#"</storage/>; rel="http://www.w3.org/ns/solid/terms#storage""#.into(),
            ),
        ];
        let disc = solid_discovery_from_headers(&headers);
        assert_eq!(disc.acl.as_deref(), Some(".acl"));
        assert_eq!(disc.inbox.as_deref(), Some("/inbox/"));
        assert_eq!(disc.storage.as_deref(), Some("/storage/"));
        assert!(disc.is_ldp_container());

        let mut backend = SolidNativeBackend::new();
        assert!(!backend.is_host_plugged());
        assert!(!backend.intercepts_writes());
        backend.set_webid(Some("https://alice.example/profile/card#me".into()));
        assert_eq!(
            backend.webid(),
            Some("https://alice.example/profile/card#me")
        );
    }

    #[test]
    fn webid_tls_session_prompts_once_and_reuses_client_cert_across_mtls_handshakes() {
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_key = KeyPair::generate().unwrap();
        let issuer = CertifiedIssuer::self_signed(ca_params, ca_key).unwrap();

        let mut leaf_params = CertificateParams::new(vec!["localhost".into()]).unwrap();
        leaf_params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let leaf_key = KeyPair::generate().unwrap();
        let leaf = leaf_params.signed_by(&leaf_key, &issuer).unwrap();
        let ca = issuer.as_ref().clone();

        let certified_key = Arc::new(
            CertifiedKey::from_der(
                vec![leaf.der().clone()],
                PrivatePkcs8KeyDer::from(leaf_key.serialize_der()).into(),
                &CRYPTO_PROVIDER_CACHE,
            )
            .unwrap(),
        );

        let prompts = Arc::new(AtomicUsize::new(0));
        let prompts_clone = Arc::clone(&prompts);
        let session = Arc::new(Mutex::new(WebIdTlsSession::new(false)));
        let key_clone = Arc::clone(&certified_key);

        let resolver: Arc<dyn ResolvesClientCert> = Arc::new(WebIdClientCertResolver::new(
            "https://pod.example",
            Arc::clone(&session),
            move |_origin| {
                prompts_clone.fetch_add(1, Ordering::SeqCst);
                Some(WebIdTlsChoice::UseIdentity("webid:alice".into()))
            },
            move |id| {
                if id == "webid:alice" {
                    Some(Arc::clone(&key_clone))
                } else {
                    None
                }
            },
        ));

        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            client_cert_resolver: Some(resolver),
            ..Default::default()
        };
        let net = BrowserNetworkService::try_new(&tls, ProtocolRegistry::with_internal_protocols())
            .unwrap();
        let client_cfg = net.profile_state(false).snapshot().tls_client_config;

        let mut roots = RootCertStore::empty();
        roots.add(ca.der().clone()).unwrap();
        let server_cfg = Arc::new(
            ServerConfig::builder_with_provider(CRYPTO_PROVIDER_CACHE.clone())
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_client_cert_verifier(
                    rustls::server::WebPkiClientVerifier::builder_with_provider(
                        Arc::new(roots),
                        CRYPTO_PROVIDER_CACHE.clone(),
                    )
                    .build()
                    .unwrap(),
                )
                .with_single_cert(
                    vec![leaf.der().clone()],
                    PrivatePkcs8KeyDer::from(leaf_key.serialize_der()).into(),
                )
                .unwrap(),
        );

        // Two separate mTLS handshakes reuse the cached WebIdTlsSession choice -> prompt count == 1!
        for _ in 0..2 {
            let mut client = ClientConnection::new(
                Arc::clone(&client_cfg),
                ServerName::try_from("localhost").unwrap(),
            )
            .unwrap();
            let mut server = ServerConnection::new(Arc::clone(&server_cfg)).unwrap();
            for _ in 0..32 {
                let mut buf = Vec::new();
                client.write_tls(&mut buf).unwrap();
                if !buf.is_empty() {
                    server.read_tls(&mut Cursor::new(buf)).unwrap();
                    server.process_new_packets().unwrap();
                }
                let mut buf = Vec::new();
                server.write_tls(&mut buf).unwrap();
                if !buf.is_empty() {
                    client.read_tls(&mut Cursor::new(buf)).unwrap();
                    client.process_new_packets().unwrap();
                }
                if !client.is_handshaking() && !server.is_handshaking() {
                    break;
                }
            }
            assert!(!client.is_handshaking() && !server.is_handshaking());
        }

        assert_eq!(prompts.load(Ordering::SeqCst), 1);
    }
}
