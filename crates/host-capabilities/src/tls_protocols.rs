//! Post-quantum TLS host control, custom protocol registry, and native Solid/LDP/WebID-TLS contracts (Specs 02 & 04).

use crate::CapabilityError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Host-controlled TLS root store trust policy (Spec 02 §2.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RootTrustPolicy {
    EmbedderRootsOnly,
    EmbedderAndWebPki,
    EmbedderAndPlatform,
    #[default]
    Default,
}

/// Scope of a live host TLS root reload (Spec 02 §5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TlsReloadScope {
    FutureConnections,
    ImmediateRevocation,
}

/// Embedder certificate verification hook decision (Spec 02 §3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CertVerifyDecision {
    Allow,
    Deny(String),
    DeferToStandard,
}

/// Per-connection TLS handshake telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TlsHandshakeInfo {
    pub protocol_version: String,
    pub cipher_suite: String,
    pub kea_group_name: String,
    pub signature_scheme_name: String,
    pub alpn_protocol: Option<String>,
    pub certificate_chain_der: Vec<Vec<u8>>,
    pub used_ech: bool,
}

impl TlsHandshakeInfo {
    /// Returns `true` for `X25519MLKEM768`, `secp256r1MLKEM768`, `MLKEM*`, or `*Kyber*`.
    pub fn is_post_quantum_kea(&self) -> bool {
        let lower = self.kea_group_name.to_ascii_lowercase();
        lower.contains("mlkem") || lower.contains("kyber")
    }
}

/// Host-owned certificate verification override hook.
pub trait EmbedderCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity_der: &[u8],
        intermediates_der: &[&[u8]],
        server_name: &str,
        ocsp_response: &[u8],
        standard_verify_ok: bool,
    ) -> CertVerifyDecision;
}

/// Live host TLS control boundary (`TlsReloadScope::ImmediateRevocation` fails closed with `NotSupported`).
pub trait HostTlsControl {
    fn reload_roots(
        &mut self,
        scope: TlsReloadScope,
        pem_or_der_roots: &[u8],
    ) -> Result<u64, CapabilityError>;
    fn current_generation(&self) -> u64;
}

/// Schemes that MUST NEVER be overridden by custom protocol handlers (Spec 04 §1.1).
pub const FORBIDDEN_PROTOCOL_SCHEMES: [&str; 4] = ["http", "https", "chrome", "about"];

/// Errors returned when registering a custom protocol handler.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ProtocolRegisterError {
    #[error("forbidden protocol scheme '{0}' cannot be overridden")]
    ForbiddenScheme(String),
    #[error("protocol scheme '{0}' is already registered")]
    SchemeAlreadyRegistered(String),
    #[error("invalid protocol scheme '{0}'")]
    InvalidScheme(String),
}

/// HTTP-shaped response produced by a custom protocol handler.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolResponse {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Custom protocol handler contract (`qualia://`, `solid://`, `webizen://`, etc.).
pub trait ProtocolHandler: Send + Sync {
    fn load(&self, url: &str) -> Result<ProtocolResponse, CapabilityError>;

    fn is_fetchable(&self) -> bool {
        false
    }

    fn is_secure(&self) -> bool {
        false
    }

    fn privileged_paths(&self) -> &[&str] {
        &[]
    }
}

/// Built-in stub handler for `data`, `blob`, `file` defaults.
struct InternalSchemeHandler;

impl ProtocolHandler for InternalSchemeHandler {
    fn load(&self, _url: &str) -> Result<ProtocolResponse, CapabilityError> {
        Err(CapabilityError::NotSupported)
    }
}

/// Registry enforcing built-in schemes, forbidden overrides, and duplicate rejection.
#[derive(Default)]
pub struct ProtocolRegistry {
    handlers: BTreeMap<String, Arc<dyn ProtocolHandler>>,
}

impl ProtocolRegistry {
    /// Creates a registry pre-populated with internal `data`, `blob`, and `file` schemes.
    pub fn with_internal_protocols() -> Self {
        let mut reg = Self::default();
        for scheme in ["data", "blob", "file"] {
            reg.handlers
                .insert(scheme.to_string(), Arc::new(InternalSchemeHandler));
        }
        reg
    }

    pub fn register(
        &mut self,
        scheme: &str,
        handler: Arc<dyn ProtocolHandler>,
    ) -> Result<(), ProtocolRegisterError> {
        let normalized = scheme.trim().to_ascii_lowercase();
        if normalized.is_empty()
            || !normalized
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            return Err(ProtocolRegisterError::InvalidScheme(scheme.to_string()));
        }
        if FORBIDDEN_PROTOCOL_SCHEMES.contains(&normalized.as_str()) {
            return Err(ProtocolRegisterError::ForbiddenScheme(normalized));
        }
        if self.handlers.contains_key(&normalized) {
            return Err(ProtocolRegisterError::SchemeAlreadyRegistered(normalized));
        }
        self.handlers.insert(normalized, handler);
        Ok(())
    }

    pub fn get(&self, scheme: &str) -> Option<&dyn ProtocolHandler> {
        self.handlers
            .get(&scheme.trim().to_ascii_lowercase())
            .map(Arc::as_ref)
    }

    /// Merges another registry, skipping forbidden schemes and keeping existing handlers.
    pub fn merge(&mut self, other: ProtocolRegistry) {
        for (scheme, handler) in other.handlers {
            if FORBIDDEN_PROTOCOL_SCHEMES.contains(&scheme.as_str()) {
                continue;
            }
            self.handlers.entry(scheme).or_insert(handler);
        }
    }
}

/// Default Solid content negotiation `Accept` header for document requests (Spec 04 §2.2).
pub const ACCEPT_SOLID_DOCUMENT: &str = "text/html,application/xhtml+xml,application/xml;q=0.9,text/turtle;q=0.88,application/ld+json;q=0.87,text/n3;q=0.86,*/*;q=0.8";

/// Media type for Solid SPARQL Update `PATCH` requests.
pub const SPARQL_UPDATE_MEDIA_TYPE: &str = "application/sparql-update";

/// Recognizes RDF media types after stripping `;` parameters (Spec 04 §2.3).
pub fn is_rdf_media_type(content_type: &str) -> bool {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(
        base.as_str(),
        "text/turtle"
            | "application/ld+json"
            | "text/n3"
            | "application/n-triples"
            | "application/n3"
    )
}

/// Extracted Solid / LDP discovery metadata from RFC 8288 `Link` headers (Spec 04 §2.4).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolidDiscovery {
    pub acl: Option<String>,
    pub describedby: Option<String>,
    pub types: Vec<String>,
    pub inbox: Option<String>,
    pub storage: Option<String>,
    pub type_index: Option<String>,
}

impl SolidDiscovery {
    /// Parses RFC 8288 `Link` header values, including relative IRI references such as
    /// `<.acl>` and `</inbox/>`.
    pub fn parse_link_header(header: &str) -> Self {
        let mut discovery = Self::default();
        for entry in split_link_entries(header) {
            let trimmed = entry.trim();
            if !trimmed.starts_with('<') {
                continue;
            }
            let Some(close_idx) = trimmed.find('>') else {
                continue;
            };
            let target = trimmed[1..close_idx].trim();
            if target.is_empty() {
                continue;
            }
            let rest = &trimmed[close_idx + 1..];
            let mut rel: Option<String> = None;
            for param in rest.split(';') {
                let p = param.trim();
                if p.is_empty() {
                    continue;
                }
                let Some((k, v)) = p.split_once('=') else {
                    continue;
                };
                let key = k.trim().to_ascii_lowercase();
                let val = unquote_param_value(v.trim());
                if key == "rel"
                    && rel.is_none()
                    && let Some(first_token) = val.split_whitespace().next()
                {
                    rel = Some(first_token.to_string());
                }
            }
            let Some(rel_val) = rel else {
                continue;
            };
            match rel_val.as_str() {
                "acl" if discovery.acl.is_none() => discovery.acl = Some(target.to_string()),
                "describedby" if discovery.describedby.is_none() => {
                    discovery.describedby = Some(target.to_string())
                }
                "type" => {
                    if !discovery.types.iter().any(|t| t == target) {
                        discovery.types.push(target.to_string());
                    }
                }
                "http://www.w3.org/ns/ldp#inbox" if discovery.inbox.is_none() => {
                    discovery.inbox = Some(target.to_string())
                }
                "http://www.w3.org/ns/solid/terms#storage" if discovery.storage.is_none() => {
                    discovery.storage = Some(target.to_string())
                }
                "http://www.w3.org/ns/solid/terms#typeIndex" if discovery.type_index.is_none() => {
                    discovery.type_index = Some(target.to_string())
                }
                _ => {}
            }
        }
        discovery
    }

    pub fn is_ldp_container(&self) -> bool {
        self.types.iter().any(|t| {
            t == "http://www.w3.org/ns/ldp#BasicContainer"
                || t == "http://www.w3.org/ns/ldp#Container"
        })
    }

    pub fn is_rdf_source(&self) -> bool {
        self.types.iter().any(|t| {
            t == "http://www.w3.org/ns/ldp#RDFSource" || t == "http://www.w3.org/ns/ldp#Resource"
        })
    }
}

fn split_link_entries(header: &str) -> Vec<&str> {
    let mut entries = Vec::new();
    let mut in_quotes = false;
    let mut in_angles = false;
    let mut escaped = false;
    let mut start = 0;

    for (idx, ch) in header.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_quotes && ch == '\\' {
            escaped = true;
            continue;
        }
        match ch {
            '"' if !in_angles => in_quotes = !in_quotes,
            '<' if !in_quotes => in_angles = true,
            '>' if !in_quotes => in_angles = false,
            ',' if !in_quotes && !in_angles => {
                entries.push(&header[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= header.len() {
        entries.push(&header[start..]);
    }
    entries
}

fn unquote_param_value(raw: &str) -> &str {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

/// Solid LDP write HTTP verb (Spec 04 §2.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolidWriteMethod {
    Put,
    Patch,
    Post,
    Delete,
}

/// Read-Write Web write intent decoupled from Qualia types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolidWriteRequest {
    pub method: SolidWriteMethod,
    pub url: String,
    pub content_type: String,
    pub body: Vec<u8>,
    pub if_match: Option<String>,
    pub slug: Option<String>,
    pub link_type: Option<String>,
}

/// Seam separating Solid-native HTTP behavior from optional QualiaDB host interception (Spec 04 §2.1).
pub trait SocialWebBackend {
    fn is_host_plugged(&self) -> bool;
    fn webid(&self) -> Option<&str>;
    fn intercepts_writes(&self) -> bool;
    fn submit_write(&mut self, req: SolidWriteRequest)
    -> Result<ProtocolResponse, CapabilityError>;
}

/// WebID-TLS client certificate selection choice (Spec 04 §2.6).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WebIdTlsChoice {
    UseIdentity(String),
    Decline,
}

/// Prompt-at-most-once WebID-TLS session cache keyed by origin (with optional `"*"` session-wide wildcard).
#[derive(Clone, Debug, Default)]
pub struct WebIdTlsSession {
    remember_session_wide: bool,
    choices: BTreeMap<String, WebIdTlsChoice>,
}

impl WebIdTlsSession {
    pub const SESSION_WIDE: &'static str = "*";

    pub fn new(remember_session_wide: bool) -> Self {
        Self {
            remember_session_wide,
            choices: BTreeMap::new(),
        }
    }

    pub fn remembered(&self, origin: &str) -> Option<&WebIdTlsChoice> {
        if let Some(exact) = self.choices.get(origin) {
            return Some(exact);
        }
        if self.remember_session_wide {
            return self.choices.get(Self::SESSION_WIDE);
        }
        None
    }

    pub fn choose<F>(&mut self, origin: &str, ask: F) -> Option<String>
    where
        F: FnOnce() -> Option<WebIdTlsChoice>,
    {
        if let Some(cached) = self.remembered(origin) {
            return match cached {
                WebIdTlsChoice::UseIdentity(id) => Some(id.clone()),
                WebIdTlsChoice::Decline => None,
            };
        }
        let chosen = ask()?;
        let key = if self.remember_session_wide {
            Self::SESSION_WIDE.to_string()
        } else {
            origin.to_string()
        };
        self.choices.insert(key, chosen.clone());
        match chosen {
            WebIdTlsChoice::UseIdentity(id) => Some(id),
            WebIdTlsChoice::Decline => None,
        }
    }

    pub fn forget(&mut self, origin: &str) {
        self.choices.remove(origin);
    }

    pub fn forget_all(&mut self) {
        self.choices.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyHandler;
    impl ProtocolHandler for DummyHandler {
        fn load(&self, url: &str) -> Result<ProtocolResponse, CapabilityError> {
            Ok(ProtocolResponse {
                status: 200,
                content_type: "text/plain".to_string(),
                headers: Vec::new(),
                body: url.as_bytes().to_vec(),
            })
        }

        fn is_fetchable(&self) -> bool {
            true
        }

        fn is_secure(&self) -> bool {
            true
        }
    }

    struct MockTlsController {
        generation: u64,
    }

    impl HostTlsControl for MockTlsController {
        fn reload_roots(
            &mut self,
            scope: TlsReloadScope,
            pem_or_der_roots: &[u8],
        ) -> Result<u64, CapabilityError> {
            match scope {
                TlsReloadScope::ImmediateRevocation => Err(CapabilityError::NotSupported),
                TlsReloadScope::FutureConnections => {
                    if pem_or_der_roots.is_empty() {
                        return Err(CapabilityError::Operation("empty root bundle".to_string()));
                    }
                    self.generation += 1;
                    Ok(self.generation)
                }
            }
        }

        fn current_generation(&self) -> u64 {
            self.generation
        }
    }

    #[test]
    fn protocol_registry_forbids_builtin_overrides_and_duplicates() {
        let mut reg = ProtocolRegistry::with_internal_protocols();
        assert!(reg.get("data").is_some());
        assert!(reg.get("blob").is_some());
        assert!(reg.get("file").is_some());

        for scheme in FORBIDDEN_PROTOCOL_SCHEMES {
            assert_eq!(
                reg.register(scheme, Arc::new(DummyHandler)),
                Err(ProtocolRegisterError::ForbiddenScheme(scheme.to_string()))
            );
        }
        assert_eq!(
            reg.register("HTTPS", Arc::new(DummyHandler)),
            Err(ProtocolRegisterError::ForbiddenScheme("https".to_string()))
        );
        reg.register("qualia", Arc::new(DummyHandler)).unwrap();
        assert_eq!(
            reg.register("qualia", Arc::new(DummyHandler)),
            Err(ProtocolRegisterError::SchemeAlreadyRegistered(
                "qualia".to_string()
            ))
        );
        let h = reg.get("qualia").unwrap();
        assert!(h.is_fetchable());
        assert!(h.is_secure());
    }

    #[test]
    fn solid_discovery_parses_relative_links_and_rdf_media_types() {
        assert!(is_rdf_media_type("text/turtle; charset=utf-8"));
        assert!(is_rdf_media_type("APPLICATION/LD+JSON"));
        assert!(!is_rdf_media_type("text/html"));

        let header = r#"<.acl>; rel="acl", </inbox/>; rel="http://www.w3.org/ns/ldp#inbox", <http://www.w3.org/ns/ldp#BasicContainer>; rel="type", <http://www.w3.org/ns/ldp#RDFSource>; rel="type", <http://www.w3.org/ns/ldp#BasicContainer>; rel="type", </storage/>; rel="http://www.w3.org/ns/solid/terms#storage""#;
        let disc = SolidDiscovery::parse_link_header(header);
        assert_eq!(disc.acl.as_deref(), Some(".acl"));
        assert_eq!(disc.inbox.as_deref(), Some("/inbox/"));
        assert_eq!(disc.storage.as_deref(), Some("/storage/"));
        assert_eq!(disc.types.len(), 2);
        assert!(disc.is_ldp_container());
        assert!(disc.is_rdf_source());
    }

    #[test]
    fn webid_tls_session_caches_and_forgets_and_tls_reload_checks_scope() {
        let mut session = WebIdTlsSession::new(false);
        let mut prompts = 0;
        let id1 = session.choose("https://pod.example", || {
            prompts += 1;
            Some(WebIdTlsChoice::UseIdentity("webid-1".to_string()))
        });
        let id2 = session.choose("https://pod.example", || {
            prompts += 1;
            Some(WebIdTlsChoice::UseIdentity("webid-2".to_string()))
        });
        assert_eq!(prompts, 1);
        assert_eq!(id1.as_deref(), Some("webid-1"));
        assert_eq!(id2.as_deref(), Some("webid-1"));

        session.forget("https://pod.example");
        let id3 = session.choose("https://pod.example", || {
            prompts += 1;
            Some(WebIdTlsChoice::Decline)
        });
        assert_eq!(prompts, 2);
        assert_eq!(id3, None);

        let mut tls = MockTlsController { generation: 1 };
        assert_eq!(
            tls.reload_roots(TlsReloadScope::ImmediateRevocation, b"PEM"),
            Err(CapabilityError::NotSupported)
        );
        assert_eq!(tls.current_generation(), 1);
        assert_eq!(
            tls.reload_roots(
                TlsReloadScope::FutureConnections,
                b"-----BEGIN CERTIFICATE-----"
            ),
            Ok(2)
        );
        assert!(
            TlsHandshakeInfo {
                protocol_version: "TLSv1.3".to_string(),
                cipher_suite: "TLS13_AES_256_GCM_SHA384".to_string(),
                kea_group_name: "X25519MLKEM768".to_string(),
                signature_scheme_name: "ECDSA_NISTP256_SHA256".to_string(),
                alpn_protocol: Some("h2".to_string()),
                certificate_chain_der: Vec::new(),
                used_ech: false,
            }
            .is_post_quantum_kea()
        );
    }
}
