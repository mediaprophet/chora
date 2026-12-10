// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Host `NetworkCapability` combining `web-security-policy`, profile-isolated `HttpState`,
//! `TlsController`, HTTP/1.1/2/3, WebSockets, and Solid content negotiation.

use std::collections::BTreeMap;
use std::sync::Arc;

use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    FetchDestination, FetchRequest, FetchResponse, NetworkCapability, ResponseTainting,
    SecurityPolicyVerdict,
};
use host_capabilities::tls_protocols::{ACCEPT_SOLID_DOCUMENT, ProtocolRegistry};
use web_security_policy::{
    CredentialsMode, DocumentSecurityContext, FetchMode, check_orb_corb, evaluate_cors_response,
    evaluate_fetch_security_policy,
};

use crate::client::{DEFAULT_WPT_DOCUMENT_ACCEPT, send_http_request};
use crate::controller::{HttpState, NetworkProfileId, TlsController};
use crate::protocols::PageContentHandlerRegistry;
use crate::tls::{TlsConfiguration, TlsConfigurationError};

/// Host-owned networking service implementing `host_capabilities::net_storage::NetworkCapability`.
pub struct BrowserNetworkService {
    public: Arc<HttpState>,
    private: Arc<HttpState>,
    protocols: ProtocolRegistry,
    page_content_handlers: PageContentHandlerRegistry,
    contexts: BTreeMap<String, DocumentSecurityContext>,
    runtime: tokio::runtime::Runtime,
}

impl BrowserNetworkService {
    pub fn try_new(
        tls: &TlsConfiguration,
        protocols: ProtocolRegistry,
    ) -> Result<Self, TlsConfigurationError> {
        let public = HttpState::try_new(NetworkProfileId::Public, tls)?;
        let private = HttpState::try_new(NetworkProfileId::Private, tls)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| TlsConfigurationError::VerifierBuild(e.to_string()))?;
        Ok(Self {
            public,
            private,
            protocols,
            page_content_handlers: PageContentHandlerRegistry::new(),
            contexts: BTreeMap::new(),
            runtime,
        })
    }

    pub fn page_content_handlers_mut(&mut self) -> &mut PageContentHandlerRegistry {
        &mut self.page_content_handlers
    }

    pub fn tls_controller(&self) -> TlsController {
        TlsController::new(&self.public, &self.private)
    }

    pub fn profile_state(&self, private_browsing: bool) -> &Arc<HttpState> {
        if private_browsing {
            &self.private
        } else {
            &self.public
        }
    }

    pub fn set_security_context(
        &mut self,
        origin_or_pipeline: String,
        context: DocumentSecurityContext,
    ) {
        self.contexts.insert(origin_or_pipeline, context);
    }

    pub fn protocols(&self) -> &ProtocolRegistry {
        &self.protocols
    }

    pub fn protocols_mut(&mut self) -> &mut ProtocolRegistry {
        &mut self.protocols
    }

    /// Computes the outgoing request headers, injecting Solid vs WPT `Accept` when absent.
    pub fn prepare_request_headers(
        &self,
        caller: &browser_abi::ipc::CallerContext,
        request: &FetchRequest,
    ) -> Vec<(String, String)> {
        let mut headers = request.headers.clone();
        let has_accept = headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("accept"));
        if !has_accept
            && matches!(
                request.destination,
                FetchDestination::Document | FetchDestination::Frame | FetchDestination::IFrame
            )
        {
            let accept_value = if request.solid_content_negotiation {
                ACCEPT_SOLID_DOCUMENT
            } else {
                DEFAULT_WPT_DOCUMENT_ACCEPT
            };
            headers.push(("Accept".to_string(), accept_value.to_string()));
        }

        let state = self.profile_state(caller.private_browsing);
        if !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("cookie"))
            && let Ok(jar) = state.cookies.lock()
            && let Ok(Some(cookie_hdr)) =
                jar.cookie_header_for_request(&request.url, &caller.origin)
        {
            headers.push(("Cookie".to_string(), cookie_hdr));
        }

        headers
    }

    fn context_for_caller(
        &self,
        caller: &browser_abi::ipc::CallerContext,
    ) -> DocumentSecurityContext {
        self.contexts
            .get(&caller.pipeline)
            .or_else(|| self.contexts.get(&caller.origin))
            .cloned()
            .unwrap_or_else(|| DocumentSecurityContext {
                origin: caller.origin.clone(),
                ..Default::default()
            })
    }
}

impl NetworkCapability for BrowserNetworkService {
    fn evaluate_security_policy(
        &self,
        caller: &browser_abi::ipc::CallerContext,
        request: &FetchRequest,
    ) -> SecurityPolicyVerdict {
        let context = self.context_for_caller(caller);
        evaluate_fetch_security_policy(&context, request, &self.protocols)
    }

    fn fetch(
        &mut self,
        caller: &browser_abi::ipc::CallerContext,
        mut request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError> {
        // Substitute registered page content handler (`registerProtocolHandler` `%s` + credential strip)
        if let Ok(resolved_url) = self.page_content_handlers.resolve(&request.url) {
            request.url = resolved_url;
        }

        match self.evaluate_security_policy(caller, &request) {
            SecurityPolicyVerdict::Allow => {}
            SecurityPolicyVerdict::Block(_) => return Err(CapabilityError::Denied),
            SecurityPolicyVerdict::UpgradeToHttps => {
                if let Some(rest) = request.url.strip_prefix("http://") {
                    request.url = format!("https://{rest}");
                }
            }
        }

        let parsed = url::Url::parse(&request.url)
            .map_err(|e| CapabilityError::Operation(format!("invalid URL: {e}")))?;

        // Custom protocol dispatch (`qualia://`, `solid://`, etc.)
        if let Some(handler) = self.protocols.get(parsed.scheme()) {
            if !handler.is_fetchable() && request.destination != FetchDestination::Document {
                return Err(CapabilityError::Denied);
            }
            let resp = handler.load(&request.url)?;
            let mut headers = resp.headers;
            if !resp.content_type.is_empty()
                && !headers
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            {
                headers.push(("Content-Type".to_string(), resp.content_type));
            }
            return Ok(FetchResponse {
                status: resp.status,
                tainting: ResponseTainting::Basic,
                headers,
                body: resp.body,
            });
        }

        let headers = self.prepare_request_headers(caller, &request);
        let state = Arc::clone(self.profile_state(caller.private_browsing));
        let snapshot = state.snapshot();
        let req_url = request.url.clone();
        let req_method = request.method.clone();
        let req_body = request.body.clone();

        let raw = self
            .runtime
            .block_on(send_http_request(
                &snapshot,
                &req_url,
                &req_method,
                &headers,
                req_body,
            ))
            .map_err(|e| CapabilityError::Operation(e.to_string()))?;

        // Persist Set-Cookie headers in profile-scoped CHIPS jar
        if let Ok(mut jar) = state.cookies.lock() {
            for (k, v) in &raw.headers {
                if k.eq_ignore_ascii_case("set-cookie") {
                    let _ = jar.store_set_cookie(&request.url, &caller.origin, v);
                }
            }
        }

        let mode = self
            .context_for_caller(caller)
            .fetch_mode
            .unwrap_or(FetchMode::Cors);
        let tainting = evaluate_cors_response(
            &caller.origin,
            &request.url,
            mode,
            CredentialsMode::SameOrigin,
            &raw.headers,
        )
        .map_err(|_| CapabilityError::Denied)?;

        let prefix_len = raw.body.len().min(64);
        check_orb_corb(tainting, &raw.headers, &raw.body[..prefix_len])
            .map_err(|_| CapabilityError::Denied)?;

        Ok(FetchResponse {
            status: raw.status,
            tainting,
            headers: raw.headers,
            body: raw.body,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::decode_response_text;
    use crate::h3_client::send_h3_request;
    use crate::tls::{CACertificates, CRYPTO_PROVIDER_CACHE};
    use crate::websocket::connect_websocket;
    use browser_abi::ipc::CallerContext;
    use futures_util::{SinkExt, StreamExt};
    use host_capabilities::tls_protocols::{HostTlsControl, TlsReloadScope};
    use http::{Response, StatusCode};
    use http_body_util::Full;
    use hyper::service::service_fn;
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use rcgen::{BasicConstraints, Certificate, CertificateParams, CertifiedIssuer, IsCa, KeyPair};
    use rustls::pki_types::PrivatePkcs8KeyDer;
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;
    use tungstenite::Message;
    use web_security_policy::{CspDisposition, CspPolicySet, CspPolicySource};

    fn test_certs() -> (Certificate, Certificate, KeyPair) {
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_key = KeyPair::generate().unwrap();
        let issuer = CertifiedIssuer::self_signed(ca_params, ca_key).unwrap();

        let mut leaf_params =
            CertificateParams::new(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
        leaf_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "localhost");
        let leaf_key = KeyPair::generate().unwrap();
        let leaf = leaf_params.signed_by(&leaf_key, &issuer).unwrap();
        (issuer.as_ref().clone(), leaf, leaf_key)
    }

    fn caller(origin: &str, private: bool) -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            navigation_epoch: [2; 16],
            origin: origin.into(),
            private_browsing: private,
        }
    }

    #[test]
    fn network_capability_enforces_csp_mixed_content_cors_and_wpt_accept_parity() {
        let (ca, leaf, leaf_key) = test_certs();
        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            ..Default::default()
        };

        // Start a real loopback HTTPS (H1/H2) server on an ephemeral port
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server_cfg = {
            let mut cfg =
                rustls::ServerConfig::builder_with_provider(CRYPTO_PROVIDER_CACHE.clone())
                    .with_safe_default_protocol_versions()
                    .unwrap()
                    .with_no_client_auth()
                    .with_single_cert(
                        vec![leaf.der().clone()],
                        PrivatePkcs8KeyDer::from(leaf_key.serialize_der()).into(),
                    )
                    .unwrap();
            cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            Arc::new(cfg)
        };

        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                listener.set_nonblocking(true).unwrap();
                let listener = TcpListener::from_std(listener).unwrap();
                let acceptor = TlsAcceptor::from(server_cfg);
                for _ in 0..4 {
                    let Ok((tcp, _)) = listener.accept().await else {
                        break;
                    };
                    let acceptor = acceptor.clone();
                    tokio::spawn(async move {
                        if let Ok(tls_stream) = acceptor.accept(tcp).await {
                            let io = TokioIo::new(tls_stream);
                            let svc = service_fn(
                                |req: http::Request<hyper::body::Incoming>| async move {
                                    let accept = req
                                        .headers()
                                        .get("accept")
                                        .and_then(|v| v.to_str().ok())
                                        .unwrap_or("")
                                        .to_string();
                                    let resp = Response::builder()
                                        .status(StatusCode::OK)
                                        .header("Content-Type", "text/plain; charset=utf-8")
                                        .header("Access-Control-Allow-Origin", "*")
                                        .body(Full::new(bytes::Bytes::from(accept)))
                                        .unwrap();
                                    Ok::<_, hyper::Error>(resp)
                                },
                            );
                            let _ =
                                hyper_util::server::conn::auto::Builder::new(TokioExecutor::new())
                                    .serve_connection(io, svc)
                                    .await;
                        }
                    });
                }
            });
        });

        let mut net =
            BrowserNetworkService::try_new(&tls, ProtocolRegistry::with_internal_protocols())
                .unwrap();
        let origin = format!("https://127.0.0.1:{port}");
        let mut ctx = DocumentSecurityContext {
            origin: origin.clone(),
            csp: CspPolicySet::parse(
                "default-src 'self'",
                CspPolicySource::Header,
                CspDisposition::Enforce,
            ),
            ..Default::default()
        };
        ctx.fetch_mode = Some(FetchMode::Cors);
        net.set_security_context("pipe-1".into(), ctx);

        let c = caller(&origin, false);

        // Mixed content script blocked before network
        let mixed = net.evaluate_security_policy(
            &c,
            &FetchRequest {
                url: "http://evil.example/script.js".into(),
                method: "GET".into(),
                destination: FetchDestination::Script,
                headers: vec![],
                body: None,
                solid_content_negotiation: false,
            },
        );
        assert!(matches!(mixed, SecurityPolicyVerdict::Block(_)));

        // CSP blocks disallowed cross-origin fetch
        let blocked = net.fetch(
            &c,
            FetchRequest {
                url: "https://other.example/data.json".into(),
                method: "GET".into(),
                destination: FetchDestination::Fetch,
                headers: vec![],
                body: None,
                solid_content_negotiation: false,
            },
        );
        assert_eq!(blocked, Err(CapabilityError::Denied));

        // Same-origin WPT mode (`solid_content_negotiation = false`) sends exact WPT Accept
        let wpt_resp = net
            .fetch(
                &c,
                FetchRequest {
                    url: format!("{origin}/index.html"),
                    method: "GET".into(),
                    destination: FetchDestination::Document,
                    headers: vec![],
                    body: None,
                    solid_content_negotiation: false,
                },
            )
            .unwrap();
        assert_eq!(wpt_resp.status, 200);
        assert_eq!(wpt_resp.tainting, ResponseTainting::Basic);
        let (text, enc) = decode_response_text(Some("text/plain; charset=utf-8"), &wpt_resp.body);
        assert_eq!(enc, "UTF-8");
        assert_eq!(text, DEFAULT_WPT_DOCUMENT_ACCEPT);

        // Solid mode (`solid_content_negotiation = true`) sends ACCEPT_SOLID_DOCUMENT
        let solid_resp = net
            .fetch(
                &c,
                FetchRequest {
                    url: format!("{origin}/pod"),
                    method: "GET".into(),
                    destination: FetchDestination::Document,
                    headers: vec![],
                    body: None,
                    solid_content_negotiation: true,
                },
            )
            .unwrap();
        assert_eq!(
            String::from_utf8(solid_resp.body).unwrap(),
            ACCEPT_SOLID_DOCUMENT
        );
    }

    #[test]
    fn loopback_http3_and_websocket_survive_tls_reload() {
        let (ca, leaf, leaf_key) = test_certs();
        let (ca2, _, _) = test_certs();
        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            ..Default::default()
        };
        let net = BrowserNetworkService::try_new(&tls, ProtocolRegistry::with_internal_protocols())
            .unwrap();
        let mut ctl = net.tls_controller();

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            // 1. Loopback HTTP/3 server
            let mut h3_tls =
                rustls::ServerConfig::builder_with_provider(CRYPTO_PROVIDER_CACHE.clone())
                    .with_safe_default_protocol_versions()
                    .unwrap()
                    .with_no_client_auth()
                    .with_single_cert(
                        vec![leaf.der().clone()],
                        PrivatePkcs8KeyDer::from(leaf_key.serialize_der()).into(),
                    )
                    .unwrap();
            h3_tls.alpn_protocols = vec![b"h3".to_vec()];
            let quic_srv_cfg = quinn::ServerConfig::with_crypto(Arc::new(
                quinn::crypto::rustls::QuicServerConfig::try_from(h3_tls).unwrap(),
            ));
            let srv_ep =
                quinn::Endpoint::server(quic_srv_cfg, "127.0.0.1:0".parse().unwrap()).unwrap();
            let h3_addr = srv_ep.local_addr().unwrap();

            tokio::spawn(async move {
                if let Some(incoming) = srv_ep.accept().await
                    && let Ok(conn) = incoming.await
                    && let Ok(mut h3_conn) =
                        h3::server::Connection::new(h3_quinn::Connection::new(conn)).await
                {
                    while let Ok(Some(resolver)) = h3_conn.accept().await {
                        if let Ok((_, mut stream)) = resolver.resolve_request().await {
                            let resp = Response::builder().status(StatusCode::OK).body(()).unwrap();
                            let _ = stream.send_response(resp).await;
                            let _ = stream
                                .send_data(bytes::Bytes::from_static(b"hello-h3"))
                                .await;
                            let _ = stream.finish().await;
                        }
                    }
                }
            });

            let snap = net.profile_state(false).snapshot();
            let h3_resp = send_h3_request(
                &snap,
                h3_addr,
                &format!("https://localhost:{}/test", h3_addr.port()),
                "GET",
                &[],
                None,
            )
            .await
            .unwrap();
            assert_eq!(h3_resp.status, 200);
            assert_eq!(h3_resp.negotiated_alpn.as_deref(), Some("h3"));
            assert_eq!(h3_resp.body, b"hello-h3");

            // 2. Loopback WSS server: open WebSocket survives root reload on captured snapshot
            let ws_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let ws_port = ws_listener.local_addr().unwrap().port();
            let ws_srv_cfg = Arc::new(
                rustls::ServerConfig::builder_with_provider(CRYPTO_PROVIDER_CACHE.clone())
                    .with_safe_default_protocol_versions()
                    .unwrap()
                    .with_no_client_auth()
                    .with_single_cert(
                        vec![leaf.der().clone()],
                        PrivatePkcs8KeyDer::from(leaf_key.serialize_der()).into(),
                    )
                    .unwrap(),
            );
            tokio::spawn(async move {
                let acceptor = TlsAcceptor::from(ws_srv_cfg);
                if let Ok((tcp, _)) = ws_listener.accept().await
                    && let Ok(tls_stream) = acceptor.accept(tcp).await
                    && let Ok(mut ws) = tokio_tungstenite::accept_async(tls_stream).await
                {
                    while let Some(Ok(msg)) = ws.next().await {
                        if msg.is_text() || msg.is_binary() {
                            let _ = ws.send(msg).await;
                        }
                    }
                }
            });

            let (mut ws_client, _) =
                connect_websocket(&snap, &format!("wss://127.0.0.1:{ws_port}/ws"))
                    .await
                    .unwrap();

            // Reload roots to ca2 while WebSocket is open!
            assert_eq!(
                ctl.reload_roots(TlsReloadScope::FutureConnections, ca2.pem().as_bytes())
                    .unwrap(),
                2
            );

            // Existing open WebSocket continues exchanging frames
            ws_client
                .send(Message::Text("ping-after-reload".into()))
                .await
                .unwrap();
            let reply = ws_client.next().await.unwrap().unwrap();
            assert_eq!(reply, Message::Text("ping-after-reload".into()));
        });
    }

    #[test]
    fn custom_protocol_fetch_exemptions_and_page_content_handler_dispatch() {
        let (ca, _, _) = test_certs();
        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            ..Default::default()
        };
        let mut protocols = ProtocolRegistry::with_internal_protocols();
        protocols
            .register(
                "qualia",
                Arc::new(crate::protocols::SyncClosureProtocolHandler::new(|url| {
                    Ok((
                        200,
                        "text/turtle".to_string(),
                        format!("loaded:{url}").into_bytes(),
                    ))
                })),
            )
            .unwrap();

        let mut net = BrowserNetworkService::try_new(&tls, protocols).unwrap();
        let origin = "https://app.example".to_string();
        net.set_security_context(
            "pipe-1".into(),
            DocumentSecurityContext {
                origin: origin.clone(),
                csp: CspPolicySet::parse(
                    "default-src 'self' qualia:",
                    CspPolicySource::Header,
                    CspDisposition::Enforce,
                ),
                ..Default::default()
            },
        );
        let c = caller(&origin, false);

        // `qualia://` bypasses Mixed Content because `is_secure() == true` and fetch block because `is_fetchable() == true`
        let resp = net
            .fetch(
                &c,
                FetchRequest {
                    url: "qualia://commons/world.ttl".into(),
                    method: "GET".into(),
                    destination: FetchDestination::Fetch,
                    headers: vec![],
                    body: None,
                    solid_content_negotiation: false,
                },
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.tainting, ResponseTainting::Basic);
        assert_eq!(resp.body, b"loaded:qualia://commons/world.ttl");

        // Page content handler substitution strips credentials and fails closed if target unreachable or blocked
        net.page_content_handlers_mut()
            .register_page_content_handler("web+pod", "https://viewer.example/open?u=%s")
            .unwrap();
        let blocked = net.fetch(
            &c,
            FetchRequest {
                url: "web+pod://user:pass@alice.example/card".into(),
                method: "GET".into(),
                destination: FetchDestination::Fetch,
                headers: vec![],
                body: None,
                solid_content_negotiation: false,
            },
        );
        // Blocked by CSP `default-src 'self' qualia:` because substituted URL is `https://viewer.example/...`!
        assert_eq!(blocked, Err(CapabilityError::Denied));
    }
}
