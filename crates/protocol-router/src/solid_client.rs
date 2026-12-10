// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Custom protocol registry (`registerProtocolHandler`, `FORBIDDEN_PROTOCOL_SCHEMES`)
//! and Solid/LDP/WebID-TLS client routing (`ATP-12A-2`, Spec 04).

use std::sync::Arc;

use browser_abi::ipc::CallerContext;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{FetchDestination, FetchRequest, NetworkCapability};
pub use host_capabilities::tls_protocols::{
    ACCEPT_SOLID_DOCUMENT, FORBIDDEN_PROTOCOL_SCHEMES, ProtocolHandler, ProtocolRegisterError,
    ProtocolRegistry, ProtocolResponse, SPARQL_UPDATE_MEDIA_TYPE, SocialWebBackend, SolidDiscovery,
    SolidWriteMethod, SolidWriteRequest, WebIdTlsChoice, WebIdTlsSession, is_rdf_media_type,
};
use net_http3::protocols::{
    PageContentHandlerRegistry, ProtocolSubstitutionError, SyncClosureProtocolHandler,
};
use net_http3::solid::{SolidNativeBackend, execute_solid_write, solid_discovery_from_headers};
use url::Url;
use web_security_policy::is_url_potentially_trustworthy;

use crate::ports::{SolidAccessMode, SolidAclCheckRequest, SolidReadRequest, SolidVaultPort};
use crate::router::RouterError;

/// Custom protocol registry combining `ProtocolRegistry` (`data`/`blob`/`file`/`qualia`/`solid`)
/// with HTML `registerProtocolHandler` `%s` template substitution.
pub struct ProtocolRouterRegistry {
    registry: ProtocolRegistry,
    page_handlers: PageContentHandlerRegistry,
}

impl Default for ProtocolRouterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ProtocolRouterRegistry {
    pub fn new() -> Self {
        Self {
            registry: ProtocolRegistry::with_internal_protocols(),
            page_handlers: PageContentHandlerRegistry::new(),
        }
    }

    /// Registers default `qualia`, `webizen`, `sanctuary`, and `solid` handlers
    /// (`is_fetchable() = true`, `is_secure() = true`).
    pub fn with_qualia_solid_defaults() -> Result<Self, ProtocolRegisterError> {
        let mut this = Self::new();
        for scheme in ["qualia", "webizen", "sanctuary"] {
            let s = scheme.to_string();
            let handler = Arc::new(
                SyncClosureProtocolHandler::new(move |url| {
                    Ok((
                        200,
                        "application/vnd.qualia.resource".to_string(),
                        format!("{s}:{url}").into_bytes(),
                    ))
                })
                .with_fetchable(true)
                .with_secure(true),
            );
            this.registry.register(scheme, handler)?;
        }
        let solid_handler = Arc::new(
            SyncClosureProtocolHandler::new(|url| {
                Ok((200, "text/turtle".to_string(), url.as_bytes().to_vec()))
            })
            .with_fetchable(true)
            .with_secure(true),
        );
        this.registry.register("solid", solid_handler)?;
        Ok(this)
    }

    pub fn register_scheme(
        &mut self,
        scheme: &str,
        handler: Arc<dyn ProtocolHandler>,
    ) -> Result<(), ProtocolRegisterError> {
        self.registry.register(scheme, handler)
    }

    pub fn get_scheme(&self, scheme: &str) -> Option<&dyn ProtocolHandler> {
        self.registry.get(scheme)
    }

    pub fn registry(&self) -> &ProtocolRegistry {
        &self.registry
    }

    pub fn is_potentially_trustworthy(&self, url: &str) -> bool {
        is_url_potentially_trustworthy(url, &self.registry)
    }

    /// Registers an HTML `registerProtocolHandler` `%s` template, rejecting forbidden schemes.
    pub fn register_page_content_handler(
        &mut self,
        scheme: &str,
        template_url: &str,
    ) -> Result<(), RouterError> {
        let normalized = scheme.trim().to_ascii_lowercase();
        if FORBIDDEN_PROTOCOL_SCHEMES.contains(&normalized.as_str()) {
            return Err(RouterError::Solid(
                ProtocolRegisterError::ForbiddenScheme(normalized).to_string(),
            ));
        }
        self.page_handlers
            .register_page_content_handler(&normalized, template_url)
            .map_err(|e| RouterError::Solid(e.to_string()))
    }

    /// Resolves a URL through a registered `registerProtocolHandler` `%s` template,
    /// stripping username/password credentials and asserting an `http`/`https` target.
    pub fn resolve_page_content_handler(
        &self,
        input_url: &str,
    ) -> Result<String, ProtocolSubstitutionError> {
        self.page_handlers.resolve(input_url)
    }

    pub fn load_custom_url(&self, url_str: &str) -> Result<ProtocolResponse, CapabilityError> {
        let parsed = Url::parse(url_str)
            .map_err(|e| CapabilityError::Operation(format!("invalid URL '{url_str}': {e}")))?;
        let Some(handler) = self.registry.get(parsed.scheme()) else {
            return Err(CapabilityError::NotSupported);
        };
        handler.load(parsed.as_str())
    }
}

/// Resolved Solid discovery targets with relative IRIs (such as `<.acl>` and `</inbox/>`)
/// resolved against the resource's base URL.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedSolidDiscovery {
    pub raw: SolidDiscovery,
    pub acl_url: Option<String>,
    pub describedby_url: Option<String>,
    pub inbox_url: Option<String>,
    pub storage_url: Option<String>,
    pub type_index_url: Option<String>,
}

fn resolve_optional_iri(base: &Url, target: Option<&str>) -> Option<String> {
    target.and_then(|t| base.join(t).ok()).map(String::from)
}

/// Solid/LDP/WebID-TLS client coordinating content negotiation (`Accept` toggle),
/// RFC 8288 `Link` discovery, `WebIdTlsSession`, and `SolidNative` vs `HostPlugged` routing.
pub struct SolidClient {
    pub network_solid_content_negotiation: bool,
    pub native_backend: SolidNativeBackend,
    pub webid_session: WebIdTlsSession,
}

impl Default for SolidClient {
    fn default() -> Self {
        Self::new(true, false)
    }
}

impl SolidClient {
    pub fn new(network_solid_content_negotiation: bool, remember_webid_session_wide: bool) -> Self {
        Self {
            network_solid_content_negotiation,
            native_backend: SolidNativeBackend::new(),
            webid_session: WebIdTlsSession::new(remember_webid_session_wide),
        }
    }

    /// Computes the `Accept` header per Spec 04 §2.2:
    /// - Explicit caller `Accept` is preserved unchanged.
    /// - Disabled when `network_solid_content_negotiation == false` (WPT mode) or `is_prefetch == true`.
    /// - Applied for `Document`, `Frame`, and `IFrame` destinations.
    pub fn accept_header_for(
        &self,
        destination: FetchDestination,
        is_prefetch: bool,
        explicit_accept: Option<&str>,
    ) -> Option<String> {
        if let Some(explicit) = explicit_accept {
            return Some(explicit.to_string());
        }
        if self.network_solid_content_negotiation
            && !is_prefetch
            && matches!(
                destination,
                FetchDestination::Document | FetchDestination::Frame | FetchDestination::IFrame
            )
        {
            return Some(ACCEPT_SOLID_DOCUMENT.to_string());
        }
        None
    }

    /// Parses RFC 8288 `Link` headers and resolves relative targets against `base_url`.
    pub fn discover_from_headers(
        &self,
        base_url: &Url,
        headers: &[(String, String)],
    ) -> ResolvedSolidDiscovery {
        let raw = solid_discovery_from_headers(headers);
        ResolvedSolidDiscovery {
            acl_url: resolve_optional_iri(base_url, raw.acl.as_deref()),
            describedby_url: resolve_optional_iri(base_url, raw.describedby.as_deref()),
            inbox_url: resolve_optional_iri(base_url, raw.inbox.as_deref()),
            storage_url: resolve_optional_iri(base_url, raw.storage.as_deref()),
            type_index_url: resolve_optional_iri(base_url, raw.type_index.as_deref()),
            raw,
        }
    }

    /// Reads a Solid resource via `HostPlugged` vault interception when `vault.intercepts_uri(url)`
    /// is true, or over HTTP via `NetworkCapability` (`SolidNative` / remote pods).
    #[allow(clippy::too_many_arguments)]
    pub fn read_resource(
        &self,
        network: &mut dyn NetworkCapability,
        vault: Option<&dyn SolidVaultPort>,
        caller: &CallerContext,
        url: &str,
        destination: FetchDestination,
        is_prefetch: bool,
        explicit_accept: Option<&str>,
        actor_webid: Option<&str>,
    ) -> Result<ProtocolResponse, CapabilityError> {
        let accept = self.accept_header_for(destination, is_prefetch, explicit_accept);

        if let Some(v) = vault
            && v.is_host_plugged()
            && v.intercepts_uri(url)
        {
            let allowed = v.check_wac_access(&SolidAclCheckRequest {
                resource_url: url.to_string(),
                actor_webid: actor_webid.map(ToString::to_string),
                mode: SolidAccessMode::Read,
            })?;
            if !allowed {
                return Err(CapabilityError::Denied);
            }
            return v.read_resource(&SolidReadRequest {
                url: url.to_string(),
                accept: accept.unwrap_or_else(|| ACCEPT_SOLID_DOCUMENT.to_string()),
                actor_webid: actor_webid.map(ToString::to_string),
            });
        }

        let mut headers = Vec::new();
        if let Some(accept_val) = accept {
            headers.push(("Accept".to_string(), accept_val));
        }
        let resp = network.fetch(
            caller,
            FetchRequest {
                url: url.to_string(),
                method: "GET".to_string(),
                destination,
                headers,
                body: None,
                solid_content_negotiation: self.network_solid_content_negotiation && !is_prefetch,
            },
        )?;
        let content_type = resp
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.clone())
            .unwrap_or_default();
        Ok(ProtocolResponse {
            status: resp.status,
            content_type,
            headers: resp.headers,
            body: resp.body,
        })
    }

    /// Writes a Solid resource via `HostPlugged` vault interception when `vault.intercepts_uri`
    /// and `vault.intercepts_writes` are true (after WAC check), or over HTTP via `execute_solid_write`.
    pub fn write_resource(
        &mut self,
        network: &mut dyn NetworkCapability,
        vault: Option<&mut dyn SolidVaultPort>,
        caller: &CallerContext,
        write: SolidWriteRequest,
        actor_webid: Option<&str>,
    ) -> Result<ProtocolResponse, CapabilityError> {
        if let Some(v) = vault
            && v.is_host_plugged()
            && v.intercepts_uri(&write.url)
            && v.intercepts_writes()
        {
            let mode = match write.method {
                SolidWriteMethod::Post => SolidAccessMode::Append,
                SolidWriteMethod::Put | SolidWriteMethod::Patch | SolidWriteMethod::Delete => {
                    SolidAccessMode::Write
                }
            };
            let allowed = v.check_wac_access(&SolidAclCheckRequest {
                resource_url: write.url.clone(),
                actor_webid: actor_webid.map(ToString::to_string),
                mode,
            })?;
            if !allowed {
                return Err(CapabilityError::Denied);
            }
            return v.submit_write(write);
        }

        execute_solid_write(network, &mut self.native_backend, caller, write)
    }

    pub fn select_webid<F>(&mut self, origin: &str, ask: F) -> Option<String>
    where
        F: FnOnce() -> Option<WebIdTlsChoice>,
    {
        self.webid_session.choose(origin, ask)
    }

    pub fn remembered_webid(&self, origin: &str) -> Option<&WebIdTlsChoice> {
        self.webid_session.remembered(origin)
    }

    pub fn forget_webid(&mut self, origin: &str) {
        self.webid_session.forget(origin);
    }

    pub fn forget_all_webids(&mut self) {
        self.webid_session.forget_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use host_capabilities::net_storage::{FetchResponse, ResponseTainting, SecurityPolicyVerdict};
    use std::collections::BTreeMap;

    #[test]
    fn protocol_registry_rejects_forbidden_schemes_and_strips_credentials_in_substitution() {
        let mut reg = ProtocolRouterRegistry::with_qualia_solid_defaults().unwrap();
        for forbidden in FORBIDDEN_PROTOCOL_SCHEMES {
            assert!(matches!(
                reg.register_scheme(
                    forbidden,
                    Arc::new(SyncClosureProtocolHandler::new(|_| Ok((
                        200,
                        "text/plain".into(),
                        vec![]
                    ))))
                ),
                Err(ProtocolRegisterError::ForbiddenScheme(_))
            ));
            assert!(matches!(
                reg.register_page_content_handler(forbidden, "https://app.example/open?u=%s"),
                Err(RouterError::Solid(_))
            ));
        }

        for scheme in ["qualia", "webizen", "sanctuary", "solid"] {
            let h = reg.get_scheme(scheme).unwrap();
            assert!(h.is_fetchable());
            assert!(h.is_secure());
        }
        assert!(reg.is_potentially_trustworthy("qualia://poet/canvas"));
        assert!(reg.is_potentially_trustworthy("solid://local/pod"));

        reg.register_page_content_handler("web+solid", "https://viewer.example/open?iri=%s")
            .unwrap();
        let resolved = reg
            .resolve_page_content_handler("web+solid://alice:secret123@pod.example/card#me")
            .unwrap();
        assert_eq!(
            resolved,
            "https://viewer.example/open?iri=//pod.example/card#me"
        );
        assert!(!resolved.contains("alice"));
        assert!(!resolved.contains("secret123"));
    }

    #[test]
    fn solid_accept_toggle_respects_wpt_and_prefetch_and_resolves_relative_links() {
        let solid_on = SolidClient::new(true, false);
        assert_eq!(
            solid_on.accept_header_for(FetchDestination::Document, false, None),
            Some(ACCEPT_SOLID_DOCUMENT.to_string())
        );
        // Ignored on prefetch
        assert_eq!(
            solid_on.accept_header_for(FetchDestination::Document, true, None),
            None
        );
        // Explicit Accept wins
        assert_eq!(
            solid_on.accept_header_for(FetchDestination::Document, false, Some("application/json")),
            Some("application/json".to_string())
        );

        let wpt_off = SolidClient::new(false, false);
        assert_eq!(
            wpt_off.accept_header_for(FetchDestination::Document, false, None),
            None
        );

        let base = Url::parse("https://pod.example/alice/notes/note1.ttl").unwrap();
        let headers = vec![
            ("Link".into(), r#"<.acl>; rel="acl""#.into()),
            (
                "Link".into(),
                r#"</inbox/>; rel="http://www.w3.org/ns/ldp#inbox", </storage/>; rel="http://www.w3.org/ns/solid/terms#storage""#.into(),
            ),
        ];
        let disc = solid_on.discover_from_headers(&base, &headers);
        assert_eq!(
            disc.acl_url.as_deref(),
            Some("https://pod.example/alice/notes/.acl")
        );
        assert_eq!(
            disc.inbox_url.as_deref(),
            Some("https://pod.example/inbox/")
        );
        assert_eq!(
            disc.storage_url.as_deref(),
            Some("https://pod.example/storage/")
        );
    }

    struct FakeNetwork {
        calls: Vec<FetchRequest>,
    }
    impl NetworkCapability for FakeNetwork {
        fn fetch(
            &mut self,
            _caller: &CallerContext,
            request: FetchRequest,
        ) -> Result<FetchResponse, CapabilityError> {
            self.calls.push(request);
            Ok(FetchResponse {
                status: 200,
                tainting: ResponseTainting::Basic,
                headers: vec![("Content-Type".into(), "text/turtle".into())],
                body: b"<> a <http://www.w3.org/ns/ldp#Resource> .".to_vec(),
            })
        }

        fn evaluate_security_policy(
            &self,
            _caller: &CallerContext,
            _request: &FetchRequest,
        ) -> SecurityPolicyVerdict {
            SecurityPolicyVerdict::Allow
        }
    }

    struct FakeVault {
        store: BTreeMap<String, Vec<u8>>,
        allow_write: bool,
    }
    impl SocialWebBackend for FakeVault {
        fn is_host_plugged(&self) -> bool {
            true
        }
        fn webid(&self) -> Option<&str> {
            Some("https://alice.local/profile/card#me")
        }
        fn intercepts_writes(&self) -> bool {
            true
        }
        fn submit_write(
            &mut self,
            req: SolidWriteRequest,
        ) -> Result<ProtocolResponse, CapabilityError> {
            self.store.insert(req.url, req.body);
            Ok(ProtocolResponse {
                status: 201,
                content_type: req.content_type,
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
    }
    impl SolidVaultPort for FakeVault {
        fn intercepts_uri(&self, url: &str) -> bool {
            url.starts_with("solid://local-pod/")
        }
        fn read_resource(
            &self,
            request: &SolidReadRequest,
        ) -> Result<ProtocolResponse, CapabilityError> {
            let body = self
                .store
                .get(&request.url)
                .cloned()
                .ok_or(CapabilityError::Unavailable)?;
            Ok(ProtocolResponse {
                status: 200,
                content_type: "text/turtle".into(),
                headers: Vec::new(),
                body,
            })
        }
        fn check_wac_access(
            &self,
            request: &SolidAclCheckRequest,
        ) -> Result<bool, CapabilityError> {
            Ok(match request.mode {
                SolidAccessMode::Write | SolidAccessMode::Append => self.allow_write,
                SolidAccessMode::Read | SolidAccessMode::Control => true,
            })
        }
    }

    #[test]
    fn host_plugged_intercepts_local_pod_while_remote_pods_use_http() {
        let mut client = SolidClient::default();
        let mut net = FakeNetwork { calls: Vec::new() };
        let mut vault = FakeVault {
            store: BTreeMap::new(),
            allow_write: true,
        };
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            navigation_epoch: [2; 16],
            origin: "https://app.example".into(),
            private_browsing: false,
        };

        let webid = vault.webid().map(ToString::to_string);

        // Local pod write intercepted by HostPlugged vault (zero network HTTP calls)
        let write_local = SolidWriteRequest {
            method: SolidWriteMethod::Put,
            url: "solid://local-pod/note.ttl".into(),
            content_type: "text/turtle".into(),
            body: b"@prefix ex: <https://example.org/> .".to_vec(),
            if_match: None,
            slug: None,
            link_type: None,
        };
        let resp = client
            .write_resource(
                &mut net,
                Some(&mut vault),
                &caller,
                write_local,
                webid.as_deref(),
            )
            .unwrap();
        assert_eq!(resp.status, 201);
        assert!(net.calls.is_empty());

        // Local pod read intercepted by HostPlugged vault
        let read_local = client
            .read_resource(
                &mut net,
                Some(&vault),
                &caller,
                "solid://local-pod/note.ttl",
                FetchDestination::Document,
                false,
                None,
                webid.as_deref(),
            )
            .unwrap();
        assert_eq!(read_local.body, b"@prefix ex: <https://example.org/> .");
        assert!(net.calls.is_empty());

        // WAC write denial fails closed
        vault.allow_write = false;
        let denied = client.write_resource(
            &mut net,
            Some(&mut vault),
            &caller,
            SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/note.ttl".into(),
                content_type: "text/turtle".into(),
                body: b"nope".to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            },
            webid.as_deref(),
        );
        assert_eq!(denied, Err(CapabilityError::Denied));

        // Remote pod write goes over HTTP even when HostPlugged vault is attached
        let remote_write = SolidWriteRequest {
            method: SolidWriteMethod::Patch,
            url: "https://remote-pod.example/inbox/msg.ttl".into(),
            content_type: SPARQL_UPDATE_MEDIA_TYPE.into(),
            body: b"INSERT DATA { <a> <b> <c> }".to_vec(),
            if_match: None,
            slug: None,
            link_type: None,
        };
        let remote_resp = client
            .write_resource(
                &mut net,
                Some(&mut vault),
                &caller,
                remote_write,
                webid.as_deref(),
            )
            .unwrap();
        assert_eq!(remote_resp.status, 200);
        assert_eq!(net.calls.len(), 1);
        assert_eq!(net.calls[0].method, "PATCH");
    }
}
