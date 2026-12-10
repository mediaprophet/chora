// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! End-to-end integration tests for `protocol-router` (`ATP-12A-4`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use browser_abi::ipc::{CallerContext, ExecutionProfile, Nonce, ReplyError, RouteStamp};
use browser_abi::script::ScriptEngineKind;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    FetchDestination, FetchRequest, FetchResponse, NetworkCapability, ResponseTainting,
    SecurityPolicyVerdict,
};
use host_capabilities::qualia_bridge::{DelegationMode, QualiaHostGrant};
use host_capabilities::tls_protocols::{
    ACCEPT_SOLID_DOCUMENT, FORBIDDEN_PROTOCOL_SCHEMES, ProtocolRegisterError, ProtocolResponse,
    SPARQL_UPDATE_MEDIA_TYPE, SocialWebBackend, SolidWriteMethod, SolidWriteRequest,
    WebIdTlsChoice,
};
use protocol_router::compat_client::{CompatClientConfig, CompatTabClient};
use protocol_router::host_messaging::{
    ActiveRouteSnapshot, HostDocumentEligibility, HostMessagingGate, MAX_PAYLOAD_BYTES,
    validate_qualia_elevated_origin,
};
use protocol_router::ports::{
    DualWebViewportPort, NativeViewportDescriptor, QapExtensionDescriptor,
    QapExtensionInvokeRequest, QapExtensionInvokeResult, QapExtensionPort, QualiaViewportKind,
    SolidAccessMode, SolidAclCheckRequest, SolidReadRequest, SolidVaultPort,
    ViewportDispatchRequest, ViewportPayloadKind,
};
use protocol_router::router::{CompatAllowlist, DualWebRouter, RouteTarget, RouterError};
use protocol_router::solid_client::{ProtocolRouterRegistry, SolidClient};
use protocol_router::webext::{
    ExtensionMessageChannel, ExtensionPartitionKey, ExtensionStorageArea, WebExtEngine, WebExtError,
};
use url::Url;

struct MockViewport;
impl DualWebViewportPort for MockViewport {
    fn dispatch_viewport(
        &mut self,
        request: ViewportDispatchRequest,
    ) -> Result<NativeViewportDescriptor, CapabilityError> {
        let payload = match request.kind {
            QualiaViewportKind::Etalon10dScene => ViewportPayloadKind::Etalon10dScene {
                has_holo_0306: true,
                container_bytes: request.payload_bytes.as_ref().map_or(0, Vec::len),
                scene_uri: request.url.clone(),
            },
            QualiaViewportKind::Q42Knowledge => ViewportPayloadKind::Q42Knowledge {
                volume_generation: 3,
                block_count: 1,
                quin_count: 2,
                verified_parity: true,
            },
            QualiaViewportKind::AetherQap => ViewportPayloadKind::AetherQap {
                qap_id: "demo.qap".into(),
                entrypoint: Some("main.vibe".into()),
                manifest_digest_hex: "00".repeat(32),
                layers: vec!["L0".into(), "L6QuantumPhysics".into()],
            },
            QualiaViewportKind::VibeScriptModule => ViewportPayloadKind::VibeScriptModule {
                source_name: "entry.vibe".into(),
                required_capabilities: vec!["graph.read".into()],
                evaluation_json: Some("{\"ok\":true}".into()),
                receipt_quins: None,
            },
            QualiaViewportKind::QualiaSchemeResource => ViewportPayloadKind::QualiaResource {
                uri: request.url.clone(),
                content_type: "application/vnd.qualia.resource".into(),
                body: request.payload_bytes.unwrap_or_default(),
            },
        };
        Ok(NativeViewportDescriptor {
            target_url: request.url,
            kind: request.kind,
            payload,
            headers: Vec::new(),
        })
    }
}

struct MockNetwork {
    seen_accepts: Vec<Option<String>>,
    seen_methods: Vec<String>,
}

impl NetworkCapability for MockNetwork {
    fn fetch(
        &mut self,
        _caller: &CallerContext,
        request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError> {
        let accept = request
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("accept"))
            .map(|(_, v)| v.clone());
        self.seen_accepts.push(accept);
        self.seen_methods.push(request.method);
        Ok(FetchResponse {
            status: 200,
            tainting: ResponseTainting::Basic,
            headers: vec![
                ("Content-Type".into(), "text/turtle".into()),
                (
                    "Link".into(),
                    r#"<.acl>; rel="acl", </inbox/>; rel="http://www.w3.org/ns/ldp#inbox""#.into(),
                ),
            ],
            body: b"@prefix solid: <http://www.w3.org/ns/solid/terms#> .".to_vec(),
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

struct MockSolidVault {
    docs: BTreeMap<String, Vec<u8>>,
    writable: bool,
}

impl SocialWebBackend for MockSolidVault {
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
        self.docs.insert(req.url, req.body);
        Ok(ProtocolResponse {
            status: 201,
            content_type: req.content_type,
            headers: Vec::new(),
            body: Vec::new(),
        })
    }
}

impl SolidVaultPort for MockSolidVault {
    fn intercepts_uri(&self, url: &str) -> bool {
        url.starts_with("solid://local-pod/")
    }
    fn read_resource(
        &self,
        request: &SolidReadRequest,
    ) -> Result<ProtocolResponse, CapabilityError> {
        let body = self
            .docs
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
    fn check_wac_access(&self, request: &SolidAclCheckRequest) -> Result<bool, CapabilityError> {
        Ok(match request.mode {
            SolidAccessMode::Write | SolidAccessMode::Append => self.writable,
            SolidAccessMode::Read | SolidAccessMode::Control => true,
        })
    }
}

struct MockQapExtPort {
    staged: BTreeMap<String, QapExtensionDescriptor>,
}

impl QapExtensionPort for MockQapExtPort {
    fn stage_qap_extension(
        &mut self,
        qap_id: &str,
        _qap_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError> {
        let desc = QapExtensionDescriptor {
            qap_id: qap_id.to_string(),
            version: "1.2.0".into(),
            host_permissions: vec!["https://docs.example/*".into()],
            api_permissions: vec!["storage".into()],
            active: false,
            qecp_verified: false,
        };
        self.staged.insert(qap_id.to_string(), desc.clone());
        Ok(desc)
    }

    fn activate_qap_extension(
        &mut self,
        qap_id: &str,
        _principal_did: &str,
        trusted_pk_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, CapabilityError> {
        if trusted_pk_bytes.is_empty() {
            return Err(CapabilityError::Denied);
        }
        let d = self
            .staged
            .get_mut(qap_id)
            .ok_or(CapabilityError::Unavailable)?;
        d.active = true;
        d.qecp_verified = true;
        Ok(d.clone())
    }

    fn inspect_extension(&self, qap_id: &str) -> Result<QapExtensionDescriptor, CapabilityError> {
        self.staged
            .get(qap_id)
            .cloned()
            .ok_or(CapabilityError::Unavailable)
    }

    fn route_extension_message(
        &mut self,
        request: QapExtensionInvokeRequest,
    ) -> Result<QapExtensionInvokeResult, CapabilityError> {
        Ok(QapExtensionInvokeResult {
            qap_id: request.qap_id,
            response_json: format!(r#"{{"channel":"{}"}}"#, request.channel),
            receipt_quins: None,
        })
    }
}

fn caller_for(origin: &str, epoch: Nonce) -> CallerContext {
    CallerContext {
        engine_instance: [1; 16],
        webview: "wv-1".into(),
        pipeline: "pipe-1".into(),
        navigation_epoch: epoch,
        origin: origin.into(),
        private_browsing: false,
    }
}

#[test]
fn dual_web_router_separates_v8_qualia_solid_and_compat_targets() {
    let mut router = DualWebRouter::default();
    router
        .allow_compat_origin("https://legacy.corp.example", "legacy intranet")
        .unwrap();

    // Old-Web -> V8 sandboxed
    let v8 = router
        .classify(
            "https://modern.example/index.html",
            Some("text/html"),
            None,
            None,
        )
        .unwrap();
    assert!(matches!(
        v8,
        RouteTarget::SandboxedV8Tab {
            engine: ScriptEngineKind::V8JavaScript,
            profile: ExecutionProfile::RequireSandbox,
            allows_vibescript_host_namespaces: false,
            ..
        }
    ));

    // Legacy allowlisted HTTP(S) -> CompatHelperTab
    let compat = router
        .classify(
            "https://legacy.corp.example/app",
            Some("text/html"),
            None,
            None,
        )
        .unwrap();
    assert!(matches!(compat, RouteTarget::CompatHelperTab { .. }));

    // Qualia artifacts on allowlisted origin STILL route to NativeQualiaViewport (never downgraded)
    let mut port = MockViewport;
    let caller = caller_for("qualia://poet", [2; 16]);
    for (url, ct) in [
        ("https://legacy.corp.example/model.10d", None),
        ("qualia://poet/atlas.q42", None),
        ("sanctuary://vault/app.qap", None),
        ("webizen://scripts/main.vibe", Some("text/x-vibescript")),
    ] {
        let desc = router
            .dispatch_native_viewport(&mut port, url, ct, caller.clone(), None, Some(vec![0; 16]))
            .unwrap();
        assert_eq!(desc.target_url, url);
    }

    // CompatTabClient refuses non-HTTP(S) schemes before spawning any helper process
    let allowlist = CompatAllowlist::new();
    let client_cfg = CompatClientConfig::new(
        PathBuf::from("nonexistent-helper.exe"),
        RouteStamp {
            session: [1; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        },
    );
    assert!(matches!(
        CompatTabClient::launch(client_cfg, "qualia://poet/app", &allowlist, false),
        Err(RouterError::ForbiddenCompatScheme(_))
    ));
}

#[test]
fn solid_protocol_registry_content_negotiation_and_host_plugged_vs_http() {
    let mut reg = ProtocolRouterRegistry::with_qualia_solid_defaults().unwrap();
    for scheme in FORBIDDEN_PROTOCOL_SCHEMES {
        assert!(matches!(
            reg.register_scheme(
                scheme,
                Arc::new(net_http3::protocols::SyncClosureProtocolHandler::new(
                    |_| Ok((200, "text/plain".into(), vec![]))
                ))
            ),
            Err(ProtocolRegisterError::ForbiddenScheme(_))
        ));
    }
    reg.register_page_content_handler("web+solid", "https://pod.example/open?iri=%s")
        .unwrap();
    let sub = reg
        .resolve_page_content_handler("web+solid://user:pw@remote.example/card#me")
        .unwrap();
    assert!(!sub.contains("user") && !sub.contains("pw"));

    let mut net = MockNetwork {
        seen_accepts: Vec::new(),
        seen_methods: Vec::new(),
    };
    let mut vault = MockSolidVault {
        docs: BTreeMap::new(),
        writable: true,
    };
    let caller = caller_for("https://app.example", [3; 16]);

    // Solid mode on -> sends ACCEPT_SOLID_DOCUMENT; WPT mode off -> omits Accept
    let mut solid_on = SolidClient::new(true, false);
    let resp = solid_on
        .read_resource(
            &mut net,
            Some(&vault),
            &caller,
            "https://remote.example/pod/card.ttl",
            FetchDestination::Document,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(net.seen_accepts[0].as_deref(), Some(ACCEPT_SOLID_DOCUMENT));
    let disc = solid_on.discover_from_headers(
        &Url::parse("https://remote.example/pod/card.ttl").unwrap(),
        &resp.headers,
    );
    assert_eq!(
        disc.acl_url.as_deref(),
        Some("https://remote.example/pod/.acl")
    );
    assert_eq!(
        disc.inbox_url.as_deref(),
        Some("https://remote.example/inbox/")
    );

    let wpt_off = SolidClient::new(false, false);
    wpt_off
        .read_resource(
            &mut net,
            Some(&vault),
            &caller,
            "https://remote.example/wpt",
            FetchDestination::Document,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(net.seen_accepts[1], None);

    let webid = vault.webid().map(ToString::to_string);

    // HostPlugged intercepts local pod writes without HTTP
    solid_on
        .write_resource(
            &mut net,
            Some(&mut vault),
            &caller,
            SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/item.ttl".into(),
                content_type: "text/turtle".into(),
                body: b"<a> <b> <c> .".to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            },
            webid.as_deref(),
        )
        .unwrap();
    assert_eq!(net.seen_methods.len(), 2); // still only the 2 remote reads

    // Remote write uses HTTP PATCH
    solid_on
        .write_resource(
            &mut net,
            Some(&mut vault),
            &caller,
            SolidWriteRequest {
                method: SolidWriteMethod::Patch,
                url: "https://remote.example/pod/item.ttl".into(),
                content_type: SPARQL_UPDATE_MEDIA_TYPE.into(),
                body: b"INSERT DATA { <a> <b> <c> }".to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            },
            webid.as_deref(),
        )
        .unwrap();
    assert_eq!(net.seen_methods.last().map(String::as_str), Some("PATCH"));

    // WebIdTlsSession caches choice once
    let mut prompts = 0;
    let first = solid_on.select_webid("https://remote.example", || {
        prompts += 1;
        Some(WebIdTlsChoice::UseIdentity("id-1".into()))
    });
    let second = solid_on.select_webid("https://remote.example", || {
        prompts += 1;
        Some(WebIdTlsChoice::UseIdentity("id-2".into()))
    });
    assert_eq!(prompts, 1);
    assert_eq!(first, second);
}

#[test]
fn host_messaging_gate_and_webext_mv2_mv3_and_qap_extensions_work_end_to_end() {
    let mut gate = HostMessagingGate::new();
    let t0 = Instant::now();
    gate.sync_routes(&[ActiveRouteSnapshot {
        webview: "wv-1".into(),
        pipeline: "pipe-1".into(),
        url: "https://app.example/home".into(),
    }]);
    let epoch = gate.active_epoch("wv-1").unwrap();
    let caller = caller_for("https://app.example", epoch);
    let url = Url::parse("https://app.example/home").unwrap();
    let doc = HostDocumentEligibility {
        is_window: true,
        is_top_level: true,
        is_fully_active: true,
        sandboxing_flags_empty: true,
        pipeline_url: url.clone(),
        script_reported_origin: url.origin(),
    };

    // Default deny on unregistered channel
    assert_eq!(
        gate.dispatch_registered([1; 16], &caller, &doc, "unknown.chan", "{}", t0),
        Err(ReplyError::Denied)
    );

    // Oversized payload denied
    assert_eq!(
        gate.dispatch_registered(
            [2; 16],
            &caller,
            &doc,
            "ok.chan",
            &"x".repeat(MAX_PAYLOAD_BYTES + 1),
            t0
        ),
        Err(ReplyError::TooLarge)
    );

    // Registered handler succeeds
    gate.register_channel("ok.chan", |c, body| Ok(format!("{}:{body}", c.origin)));
    let reply = gate
        .dispatch_registered([3; 16], &caller, &doc, "ok.chan", "hi", t0)
        .unwrap();
    assert_eq!(reply, "https://app.example:hi");

    // Dropped handle defaults to Denied
    let drop_log = Arc::new(Mutex::new(Vec::new()));
    let drop_clone = Arc::clone(&drop_log);
    {
        let _h = gate
            .submit_handle(
                [4; 16],
                &caller,
                &doc,
                "async.chan",
                "{}",
                t0,
                Box::new(move |_, res| drop_clone.lock().unwrap().push(res)),
            )
            .unwrap();
    }
    assert_eq!(
        drop_log.lock().unwrap().as_slice(),
        &[Err(ReplyError::Denied)]
    );

    // Qualia elevation requires explicit grant
    let q_url = Url::parse("qualia://poet/app").unwrap();
    let q_caller = caller_for("qualia://poet", epoch);
    assert_eq!(
        validate_qualia_elevated_origin("qualia://poet", &q_url, &q_caller, None),
        Err(ReplyError::Denied)
    );
    let grant = QualiaHostGrant {
        allowed_origin: "qualia://poet".to_string(),
        allow_private_browsing: false,
        max_delegation_mode: DelegationMode::BoundedDelegation,
    };
    assert!(
        validate_qualia_elevated_origin("qualia://poet", &q_url, &q_caller, Some(&grant)).is_ok()
    );

    // Expiration after 30s idle on a retained handle cancels the handle and emits TimedOut
    let h_timeout = gate
        .submit_handle(
            [5; 16],
            &caller,
            &doc,
            "slow.chan",
            "{}",
            t0,
            Box::new(|_, _| {}),
        )
        .unwrap();
    let expired = gate.expire(t0 + Duration::from_secs(31));
    assert!(
        expired.contains(&([5; 16], ReplyError::TimedOut)),
        "expected [5; 16] TimedOut in {expired:?}"
    );
    assert!(h_timeout.is_cancelled());

    // WebExtensions MV3 + partitioned cookie/storage + PeerGuard + .qap extension port
    let mut webext = WebExtEngine::new();
    webext
        .install_manifest(
            "ext-a",
            r#"{
                "manifest_version": 3,
                "name": "Reader",
                "version": "1.0",
                "permissions": ["storage", "cookies"],
                "host_permissions": ["https://*.example.org/*"],
                "background": { "service_worker": "bg.js" },
                "action": { "default_title": "Reader" }
            }"#,
        )
        .unwrap();
    assert!(
        webext
            .has_host_permission("ext-a", "https://sub.example.org/doc")
            .unwrap()
    );
    assert!(
        !webext
            .has_host_permission("ext-a", "https://other.invalid/doc")
            .unwrap()
    );

    let p1 = ExtensionPartitionKey {
        extension_id: "ext-a".into(),
        private_browsing: false,
    };
    let p2 = ExtensionPartitionKey {
        extension_id: "ext-a".into(),
        private_browsing: true,
    };
    let cookie_url = Url::parse("https://sub.example.org/doc").unwrap();
    webext
        .cookies
        .set_cookie_header(&p1, &cookie_url, "k=v; Secure; Path=/")
        .unwrap();
    assert_eq!(
        webext.cookies.cookies_for_url(&p1, &cookie_url, true).len(),
        1
    );
    assert_eq!(
        webext.cookies.cookies_for_url(&p2, &cookie_url, true).len(),
        0
    );
    webext
        .storage
        .set_item(&p1, ExtensionStorageArea::Session, "s", b"1".to_vec())
        .unwrap();
    assert_eq!(
        webext
            .storage
            .get_item(&p2, ExtensionStorageArea::Session, "s"),
        None
    );

    let mut ext_chan = ExtensionMessageChannel::new(
        "ext-a",
        RouteStamp {
            session: [8; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        },
    );
    assert!(
        ext_chan
            .send_runtime_message([1; 16], &caller, "ext.ping", "{}")
            .is_ok()
    );

    let mut qap_port = MockQapExtPort {
        staged: BTreeMap::new(),
    };
    webext
        .stage_qap_extension(&mut qap_port, "reader.qap", b"QAP\0")
        .unwrap();
    let qap_req = QapExtensionInvokeRequest {
        qap_id: "reader.qap".into(),
        caller,
        grant: None,
        channel: "reader.summarize".into(),
        payload_json: "{}".into(),
    };
    assert!(matches!(
        webext.route_qap_extension_message(
            &mut qap_port,
            qap_req.clone(),
            Some("https://docs.example/a")
        ),
        Err(WebExtError::QuarantinedOrUnverified(_))
    ));
    webext
        .activate_qap_extension(&mut qap_port, "reader.qap", "did:q42:bob", b"pk")
        .unwrap();
    let ok = webext
        .route_qap_extension_message(&mut qap_port, qap_req, Some("https://docs.example/a"))
        .unwrap();
    assert_eq!(ok.response_json, r#"{"channel":"reader.summarize"}"#);
}
