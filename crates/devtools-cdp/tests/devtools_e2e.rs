#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use browser_abi::dom::{DomMutationSink, NodeId};
use browser_abi::ipc::CallerContext;
use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutBox, LayoutRect, LayoutSize};
use browser_abi::script::ScriptHost;
use browser_abi::style::{ComputedStyle, RgbaColor};
use chromiumoxide_cdp::cdp::browser_protocol::target::{AttachToTargetReturns, GetTargetsReturns};
use devtools_cdp::ports::{
    CssMatchedRule, CssStyleDeclarationProperty, DomCssDebugPort, NetworkProtocol,
    NetworkTimingBreakdown, NetworkTraceEntry, NodeHighlightOverlay, PROLOG_SENTINEL_LIMIT_BYTES,
    PortError, WebNnAccuracyDiff, WebNnGraphSnapshot, WebNnOpNode, WebNnTensorDesc,
};
use devtools_cdp::{
    CDP_CAPABILITY_DENIED, CdpHostBackend, CdpRequest, CdpRouter, InMemoryNetworkTraceCollector,
    InMemoryWebNnInspector, JSONRPC_METHOD_NOT_FOUND, JsV8ScriptDebugAdapter,
    LiveEtalonGpuDebugAdapter, LoopbackEndpoint, SanctuaryQualiaInspectorAdapter,
};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind, parse_html_document};
use host_capabilities::net_storage::{
    FetchDestination, FetchRequest, MlDeviceType, MlPowerPreference, SecurityPolicyVerdict,
};
use host_capabilities::qualia_bridge::{DelegationMode, QualiaHostGrant};
use host_capabilities::tls_protocols::{ProtocolRegistry, TlsHandshakeInfo};
use js_v8_host::realm::JsV8Host;
use web_security_policy::{
    CspDisposition, CspPolicySet, CspPolicySource, DocumentSecurityContext,
    evaluate_fetch_security_policy,
};

struct E2eDomCssPort {
    tree: DocumentTree,
    style_host: DocumentStyleHost,
    boxes: BTreeMap<NodeId, LayoutBox>,
    inline_styles: BTreeMap<NodeId, Vec<CssStyleDeclarationProperty>>,
    rules: Vec<CssMatchedRule>,
    highlight: Option<NodeHighlightOverlay>,
}

impl E2eDomCssPort {
    fn from_html(html: &str) -> Self {
        let mut tree = parse_html_document(html);
        let mut style_host = DocumentStyleHost::new();
        style_host.resolve_styles(&mut tree, &[]);
        Self {
            tree,
            style_host,
            boxes: BTreeMap::new(),
            inline_styles: BTreeMap::new(),
            rules: vec![CssMatchedRule {
                style_sheet_id: "author-1".into(),
                selector_text: "#hero".into(),
                origin: "regular".into(),
                specificity: [1, 0, 0],
                properties: vec![CssStyleDeclarationProperty {
                    name: "color".into(),
                    value: "#112233".into(),
                    important: false,
                    disabled: false,
                }],
            }],
            highlight: None,
        }
    }

    fn find_first_by_id(&self, target_id: &str) -> Option<NodeId> {
        let mut stack = vec![self.tree.root_node_id()];
        while let Some(nid) = stack.pop() {
            if let Some(node) = self.tree.node(nid)
                && let NodeKind::Element(data) = &node.kind
                && data.id() == Some(target_id)
            {
                return Some(nid);
            }
            for &cid in self.tree.children(nid).iter().rev() {
                stack.push(cid);
            }
        }
        None
    }
}

impl DomCssDebugPort for E2eDomCssPort {
    fn document_tree(&self) -> &DocumentTree {
        &self.tree
    }

    fn document_tree_mut(&mut self) -> &mut DocumentTree {
        &mut self.tree
    }

    fn style_host(&self) -> &DocumentStyleHost {
        &self.style_host
    }

    fn style_host_mut(&mut self) -> &mut DocumentStyleHost {
        &mut self.style_host
    }

    fn layout_box(&self, node: NodeId) -> Option<LayoutBox> {
        self.boxes.get(&node).cloned()
    }

    fn root_layout_box(&self) -> Option<&LayoutBox> {
        self.boxes.values().next()
    }

    fn matched_rules(&self, _node: NodeId) -> Vec<CssMatchedRule> {
        self.rules.clone()
    }

    fn computed_style(&self, node: NodeId) -> Option<ComputedStyle> {
        self.style_host.resolved_style(node).map(|r| r.base.clone())
    }

    fn inline_style(&self, node: NodeId) -> Vec<CssStyleDeclarationProperty> {
        self.inline_styles.get(&node).cloned().unwrap_or_default()
    }

    fn set_inline_style(
        &mut self,
        node: NodeId,
        name: &str,
        value: &str,
    ) -> Result<Vec<CssStyleDeclarationProperty>, PortError> {
        let (out, css_text) = {
            let entry = self.inline_styles.entry(node).or_default();
            if let Some(existing) = entry.iter_mut().find(|p| p.name == name) {
                existing.value = value.to_string();
            } else {
                entry.push(CssStyleDeclarationProperty {
                    name: name.to_string(),
                    value: value.to_string(),
                    important: false,
                    disabled: false,
                });
            }
            let css_text = entry
                .iter()
                .map(|p| format!("{}: {};", p.name, p.value))
                .collect::<Vec<_>>()
                .join(" ");
            (entry.clone(), css_text)
        };
        self.set_attribute(node, "style", &css_text)?;
        Ok(out)
    }

    fn add_stylesheet_rule(
        &mut self,
        style_sheet_id: &str,
        rule_text: &str,
    ) -> Result<CssMatchedRule, PortError> {
        let (sel, body) = rule_text
            .split_once('{')
            .ok_or_else(|| PortError::InvalidArgument("missing '{'".into()))?;
        let decl = body.trim_end_matches('}').trim();
        let props = decl
            .split(';')
            .filter_map(|p| p.split_once(':'))
            .map(|(n, v)| CssStyleDeclarationProperty {
                name: n.trim().to_string(),
                value: v.trim().to_string(),
                important: false,
                disabled: false,
            })
            .collect();
        let rule = CssMatchedRule {
            style_sheet_id: style_sheet_id.to_string(),
            selector_text: sel.trim().to_string(),
            origin: "regular".into(),
            specificity: [0, 1, 0],
            properties: props,
        };
        self.rules.push(rule.clone());
        Ok(rule)
    }

    fn set_attribute(&mut self, node: NodeId, name: &str, value: &str) -> Result<(), PortError> {
        if self.tree.node(node).is_none() {
            return Err(PortError::NotFound(format!("DOM node {node:?} not found")));
        }
        self.tree.set_attribute(node, name, None, Some(value));
        self.style_host.resolve_styles(&mut self.tree, &[]);
        Ok(())
    }

    fn remove_node(&mut self, node: NodeId) -> Result<(), PortError> {
        let parent = self
            .tree
            .parent(node)
            .ok_or_else(|| PortError::NotFound("cannot remove root".into()))?;
        self.tree
            .remove_child(parent, node)
            .map_err(|e| PortError::NotFound(e.to_string()))?;
        let _ = self.tree.flush_mutations();
        self.style_host.resolve_styles(&mut self.tree, &[]);
        Ok(())
    }

    fn highlight_node(
        &mut self,
        node: Option<NodeId>,
        rect: Option<LayoutRect>,
        color: Option<RgbaColor>,
    ) {
        self.highlight = rect.map(|r| NodeHighlightOverlay {
            node,
            rect: r,
            content_color: color.unwrap_or(RgbaColor::new(111, 168, 220, 168)),
            padding_color: RgbaColor::new(147, 196, 125, 168),
            border_color: RgbaColor::new(255, 229, 153, 168),
            margin_color: RgbaColor::new(246, 178, 107, 168),
        });
    }

    fn current_highlight(&self) -> Option<NodeHighlightOverlay> {
        self.highlight.clone()
    }
}

#[test]
fn multi_domain_cdp_etalon_webnn_qualia_and_live_v8_e2e() {
    // 0. Loopback-only guard check.
    assert!(LoopbackEndpoint::parse("127.0.0.1:9222").is_ok());
    assert!(LoopbackEndpoint::parse("0.0.0.0:9222").is_err());

    // 1. Setup real DOM+CSS, live JsV8Host, NetworkTrace, Etalon Noop+Profiler, WebNN, and Qualia.
    let html = r#"<!DOCTYPE html><html><head><style>#hero { color: #112233; }</style></head><body><section id="hero" class="banner">Welcome</section><input id="secret" type="password" value="top-secret-pw"></body></html>"#;
    let mut dom_port = E2eDomCssPort::from_html(html);
    let hero_id = dom_port.find_first_by_id("hero").expect("#hero exists");
    dom_port.boxes.insert(
        hero_id,
        LayoutBox {
            node: hero_id,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(10.0, 16.0, 320.0, 80.0),
            padding: BoxEdges {
                top: 4.0,
                right: 8.0,
                bottom: 4.0,
                left: 8.0,
            },
            border: BoxEdges {
                top: 1.0,
                right: 1.0,
                bottom: 1.0,
                left: 1.0,
            },
            margin: BoxEdges {
                top: 0.0,
                right: 0.0,
                bottom: 12.0,
                left: 0.0,
            },
            content_size: LayoutSize {
                width: 302.0,
                height: 70.0,
            },
            baseline: None,
            children: Vec::new(),
        },
    );

    let mut v8_host = JsV8Host::new();
    let realm = v8_host
        .create_realm(browser_abi::script::ScriptRealmConfig {
            origin: "https://e2e.example".into(),
            private_browsing: false,
            navigation_epoch: [1; 16],
            max_heap_bytes: 32 * 1024 * 1024,
            max_ticks: 1_000_000,
        })
        .unwrap();
    let mut v8_adapter = JsV8ScriptDebugAdapter::new(v8_host, realm);

    let mut net_collector = InMemoryNetworkTraceCollector::new();
    net_collector.push_entry(NetworkTraceEntry {
        request_id: "net-h3-1".into(),
        url: "https://e2e.example/".into(),
        method: "GET".into(),
        destination: FetchDestination::Document,
        request_headers: vec![("accept".into(), "text/html".into())],
        protocol: NetworkProtocol::Http3,
        tls_info: Some(TlsHandshakeInfo {
            protocol_version: "TLSv1.3".into(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".into(),
            kea_group_name: "X25519MLKEM768".into(),
            signature_scheme_name: "ECDSA_NISTP256_SHA256".into(),
            alpn_protocol: Some("h3".into()),
            certificate_chain_der: vec![],
            used_ech: true,
        }),
        status: Some(200),
        response_headers: vec![("content-type".into(), "text/html".into())],
        mime_type: Some("text/html".into()),
        encoded_data_length: html.len(),
        timing: NetworkTimingBreakdown {
            dns_ms: 1.2,
            connect_ms: 2.5,
            tls_ms: 3.1,
            ttfb_ms: 8.4,
            download_ms: 1.8,
        },
        security_verdict: SecurityPolicyVerdict::Allow,
        failed_reason: None,
        response_body: Some(html.as_bytes().to_vec()),
        timestamp_ms: 5000.0,
    });

    let csp = CspPolicySet::parse(
        "script-src 'self'",
        CspPolicySource::Header,
        CspDisposition::Enforce,
    );
    let sec_ctx = DocumentSecurityContext {
        origin: "https://e2e.example".into(),
        csp,
        ..Default::default()
    };
    let blocked_verdict = evaluate_fetch_security_policy(
        &sec_ctx,
        &FetchRequest {
            url: "https://blocked.invalid/bad.js".into(),
            method: "GET".into(),
            destination: FetchDestination::Script,
            headers: vec![],
            body: None,
            solid_content_negotiation: false,
        },
        &ProtocolRegistry::with_internal_protocols(),
    );
    net_collector.push_entry(NetworkTraceEntry {
        request_id: "net-csp-2".into(),
        url: "https://blocked.invalid/bad.js".into(),
        method: "GET".into(),
        destination: FetchDestination::Script,
        request_headers: vec![],
        protocol: NetworkProtocol::Http2,
        tls_info: None,
        status: None,
        response_headers: vec![],
        mime_type: None,
        encoded_data_length: 0,
        timing: NetworkTimingBreakdown::default(),
        security_verdict: blocked_verdict,
        failed_reason: None,
        response_body: None,
        timestamp_ms: 5020.0,
    });

    let mut etalon_adapter = LiveEtalonGpuDebugAdapter::new_noop(1024 * 1024 * 1024).unwrap();
    let wgsl_shader = r#"
@group(0) @binding(0) var<uniform> view_proj: mat4x4<f32>;
@vertex fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return view_proj * vec4<f32>(pos, 0.0, 1.0);
}
"#;
    etalon_adapter.register_wgsl_shader("quad.wgsl", wgsl_shader);

    let mut webnn_reg = InMemoryWebNnInspector::new();
    webnn_reg.insert_graph(WebNnGraphSnapshot {
        graph_id: "vision-encoder".into(),
        device: MlDeviceType::Gpu,
        power: MlPowerPreference::HighPerformance,
        nodes: vec![WebNnOpNode {
            id: "op-0".into(),
            op_type: "fusedMatmulGelu".into(),
            inputs: vec!["tokens".into(), "weights".into()],
            outputs: vec!["hidden".into()],
            fused_from: vec!["matmul".into(), "add".into(), "gelu".into()],
            attributes_json: "{}".into(),
        }],
        tensors: vec![WebNnTensorDesc {
            name: "weights".into(),
            dtype: "float16".into(),
            shape: vec![768, 768],
            byte_size: 1_179_648,
            p64_zero_copy: true,
        }],
        p64_total_bytes: 1_179_648,
        wgsl_vs_cpu_diff: vec![WebNnAccuracyDiff {
            op_id: "op-0".into(),
            max_atol: 1.0e-5,
            max_rtol: 1.0e-4,
            within_tolerance: true,
        }],
    });

    let qualia_adapter = SanctuaryQualiaInspectorAdapter::default();

    let mut router = CdpRouter::new("https://e2e.example/", "E2E");
    let mut backend = CdpHostBackend {
        dom_css: Some(&mut dom_port),
        script: Some(&mut v8_adapter),
        network: Some(&mut net_collector),
        etalon: Some(&mut etalon_adapter),
        webnn: Some(&webnn_reg),
        qualia: Some(&qualia_adapter),
        caller: CallerContext {
            engine_instance: [7; 16],
            webview: "wv-e2e".into(),
            pipeline: "pipe-e2e".into(),
            navigation_epoch: [3; 16],
            origin: "https://e2e.example".into(),
            private_browsing: false,
        },
        qualia_grant: Some(QualiaHostGrant {
            allowed_origin: "qualia://poet".into(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        }),
    };

    // 2. Attach target session & enable domains.
    let (t_resp, _) = router.dispatch(
        CdpRequest {
            id: 1,
            method: "Target.getTargets".into(),
            params: serde_json::json!({}),
            session_id: None,
        },
        &mut backend,
    );
    let targets: GetTargetsReturns = serde_json::from_value(t_resp.result.unwrap()).unwrap();
    let tid = targets.target_infos[0].target_id.clone();

    let (a_resp, _) = router.dispatch(
        CdpRequest {
            id: 2,
            method: "Target.attachToTarget".into(),
            params: serde_json::json!({ "targetId": tid, "flatten": true }),
            session_id: None,
        },
        &mut backend,
    );
    let attach: AttachToTargetReturns = serde_json::from_value(a_resp.result.unwrap()).unwrap();
    let sid: String = attach.session_id.into();

    let mut next_id = 10u64;
    let mut call = |router: &mut CdpRouter,
                    method: &str,
                    params: serde_json::Value,
                    b: &mut CdpHostBackend<'_>| {
        next_id += 1;
        router.dispatch(
            CdpRequest {
                id: next_id,
                method: method.to_string(),
                params,
                session_id: Some(sid.clone()),
            },
            b,
        )
    };

    for dom in [
        "Page.enable",
        "DOM.enable",
        "CSS.enable",
        "Debugger.enable",
        "Runtime.enable",
        "Profiler.enable",
        "HeapProfiler.enable",
        "Network.enable",
        "Etalon.enable",
        "WebNN.enable",
    ] {
        let (r, _) = call(&mut router, dom, serde_json::json!({}), &mut backend);
        assert!(r.error.is_none(), "{dom} failed: {:?}", r.error);
    }

    // 3. Page + Emulation + Input + Target.sendMessageToTarget tunnel.
    let (nav_r, nav_ev) = call(
        &mut router,
        "Page.navigate",
        serde_json::json!({ "url": "https://e2e.example/app" }),
        &mut backend,
    );
    assert!(nav_r.error.is_none());
    assert!(nav_ev.iter().any(|e| e.method == "Page.frameNavigated"));

    let (em_r, _) = call(
        &mut router,
        "Emulation.setDeviceMetricsOverride",
        serde_json::json!({ "width": 1440, "height": 900, "deviceScaleFactor": 2.0, "mobile": false }),
        &mut backend,
    );
    assert!(em_r.error.is_none());

    let (inp_r, _) = call(
        &mut router,
        "Input.dispatchKeyEvent",
        serde_json::json!({ "type": "keyDown", "key": "Enter" }),
        &mut backend,
    );
    assert!(inp_r.error.is_none());

    let tunnel_inner = serde_json::json!({
        "id": 999,
        "method": "Page.captureScreenshot",
        "params": {}
    })
    .to_string();
    let (tun_r, tun_ev) = router.dispatch(
        CdpRequest {
            id: 90,
            method: "Target.sendMessageToTarget".into(),
            params: serde_json::json!({ "sessionId": sid, "message": tunnel_inner }),
            session_id: None,
        },
        &mut backend,
    );
    assert!(tun_r.error.is_none());
    assert!(
        tun_ev
            .iter()
            .any(|e| e.method == "Target.receivedMessageFromTarget")
    );

    // 4. DOM & CSS inspection + live style mutation + password redaction.
    let (doc_r, _) = call(
        &mut router,
        "DOM.getDocument",
        serde_json::json!({ "depth": 3 }),
        &mut backend,
    );
    let root_node_id = doc_r.result.unwrap()["root"]["nodeId"].as_i64().unwrap();

    let (q_r, _) = call(
        &mut router,
        "DOM.querySelector",
        serde_json::json!({ "nodeId": root_node_id, "selector": "#hero" }),
        &mut backend,
    );
    let queried_hero = q_r.result.unwrap()["nodeId"].as_i64().unwrap();
    assert_eq!(queried_hero, hero_id.0 as i64);

    let (bm_r, _) = call(
        &mut router,
        "DOM.getBoxModel",
        serde_json::json!({ "nodeId": queried_hero }),
        &mut backend,
    );
    assert_eq!(bm_r.result.unwrap()["model"]["width"], 320);

    let (outer_r, _) = call(
        &mut router,
        "DOM.getOuterHTML",
        serde_json::json!({ "nodeId": root_node_id }),
        &mut backend,
    );
    let outer_html = outer_r.result.unwrap()["outerHTML"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(!outer_html.contains("top-secret-pw"));
    assert!(outer_html.contains("••••••••"));

    let (css_edit_r, css_ev) = call(
        &mut router,
        "CSS.setStyleTexts",
        serde_json::json!({
            "edits": [{
                "styleSheetId": format!("inline-{}", queried_hero),
                "range": { "startLine": 0, "startColumn": 0, "endLine": 0, "endColumn": 0 },
                "text": "color: #00aa55;"
            }]
        }),
        &mut backend,
    );
    assert!(css_edit_r.error.is_none());
    assert!(css_ev.iter().any(|e| e.method == "CSS.styleSheetChanged"));

    // 5. Live V8 Debugger / Runtime / Profiler / HeapProfiler.
    let (bp_r, _) = call(
        &mut router,
        "Debugger.setBreakpointByUrl",
        serde_json::json!({ "lineNumber": 0, "url": "eval://cdp" }),
        &mut backend,
    );
    assert!(bp_r.error.is_none());

    let (pstart_r, _) = call(
        &mut router,
        "Profiler.start",
        serde_json::json!({}),
        &mut backend,
    );
    assert!(pstart_r.error.is_none());

    let (eval_r, eval_ev) = call(
        &mut router,
        "Runtime.evaluate",
        serde_json::json!({ "expression": "globalThis.e2eVal = 100 + 23; globalThis.e2eVal" }),
        &mut backend,
    );
    assert_eq!(eval_r.result.unwrap()["result"]["value"], 123);
    assert!(eval_ev.iter().any(|e| e.method == "Debugger.paused"));

    let (cf_r, _) = call(
        &mut router,
        "Debugger.evaluateOnCallFrame",
        serde_json::json!({ "callFrameId": "cf-0", "expression": "globalThis.e2eVal * 2" }),
        &mut backend,
    );
    assert_eq!(cf_r.result.unwrap()["result"]["value"], 246);

    let _ = call(
        &mut router,
        "Debugger.stepOver",
        serde_json::json!({}),
        &mut backend,
    );
    let _ = call(
        &mut router,
        "Debugger.resume",
        serde_json::json!({}),
        &mut backend,
    );

    let (pstop_r, _) = call(
        &mut router,
        "Profiler.stop",
        serde_json::json!({}),
        &mut backend,
    );
    assert!(
        !pstop_r.result.unwrap()["profile"]["nodes"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let (heap_r, heap_ev) = call(
        &mut router,
        "HeapProfiler.takeHeapSnapshot",
        serde_json::json!({}),
        &mut backend,
    );
    assert!(
        heap_r.result.unwrap()["totalHeapSizeBytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        heap_ev
            .iter()
            .any(|e| e.method == "HeapProfiler.addHeapSnapshotChunk")
    );

    // 6. Network waterfall & body retrieval.
    let (wf_r, _) = call(
        &mut router,
        "Network.getWaterfall",
        serde_json::json!({}),
        &mut backend,
    );
    let entries = wf_r.result.unwrap()["entries"].as_array().unwrap().clone();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["protocol"], "h3");
    assert_eq!(entries[0]["post_quantum_tls"], true);
    assert!(entries[1]["blocked_reason"].as_str().is_some());

    let (body_r, _) = call(
        &mut router,
        "Network.getResponseBody",
        serde_json::json!({ "requestId": "net-h3-1" }),
        &mut backend,
    );
    assert!(
        body_r.result.unwrap()["body"]
            .as_str()
            .unwrap()
            .contains("Welcome")
    );

    // 7. Etalon GPU Frame Inspector + Chrome Trace JSON + Prism WGSL reflection.
    let (cap_r, _) = call(
        &mut router,
        "Etalon.captureFrame",
        serde_json::json!({}),
        &mut backend,
    );
    assert_eq!(
        cap_r.result.unwrap()["family_counts"]
            .as_array()
            .unwrap()
            .len(),
        25
    );

    let (trace_r, _) = call(
        &mut router,
        "Etalon.exportChromeTrace",
        serde_json::json!({}),
        &mut backend,
    );
    assert!(
        trace_r.result.unwrap()["chromeTraceJson"]
            .as_str()
            .unwrap()
            .contains("etalon-frame")
    );

    let (wgsl_r, _) = call(
        &mut router,
        "Etalon.inspectWgslShader",
        serde_json::json!({ "label": "quad.wgsl", "source": wgsl_shader }),
        &mut backend,
    );
    assert_eq!(wgsl_r.result.unwrap()["valid"], true);

    // 8. WebNN Inspector.
    let (wnn_r, _) = call(
        &mut router,
        "WebNN.inspectGraph",
        serde_json::json!({ "graphId": "vision-encoder" }),
        &mut backend,
    );
    let wnn_val = wnn_r.result.unwrap();
    assert_eq!(wnn_val["p64_total_bytes"], 1_179_648);
    assert_eq!(
        wnn_val["nodes"][0]["fused_from"].as_array().unwrap().len(),
        3
    );

    let (acc_r, _) = call(
        &mut router,
        "WebNN.verifyAccuracy",
        serde_json::json!({ "graphId": "vision-encoder" }),
        &mut backend,
    );
    assert_eq!(acc_r.result.unwrap()["allWithinTolerance"], true);

    // 9. QualiaDB Inspector: fail-closed denial on https://e2e.example, then grant on qualia://poet.
    let (q_denied, _) = call(
        &mut router,
        "Qualia.inspectSentinel",
        serde_json::json!({}),
        &mut backend,
    );
    assert_eq!(q_denied.error.unwrap().code, CDP_CAPABILITY_DENIED);

    backend.caller.origin = "qualia://poet".into();
    let (q_en, _) = call(
        &mut router,
        "Qualia.enable",
        serde_json::json!({}),
        &mut backend,
    );
    assert!(q_en.error.is_none());

    let (q_snap, _) = call(
        &mut router,
        "Qualia.inspectSentinel",
        serde_json::json!({}),
        &mut backend,
    );
    let q_val = q_snap.result.unwrap();
    assert_eq!(q_val["sentinel"]["within_limit"], true);
    assert_eq!(
        q_val["sentinel"]["limit_bytes"].as_u64().unwrap(),
        PROLOG_SENTINEL_LIMIT_BYTES as u64
    );

    let (q_par, _) = call(
        &mut router,
        "Qualia.verifyNquinParity",
        serde_json::json!({}),
        &mut backend,
    );
    assert_eq!(q_par.result.unwrap()["allParityValid"], true);

    let (q_sp, _) = call(
        &mut router,
        "Qualia.querySparql",
        serde_json::json!({ "query": "SELECT ?s ?p ?o WHERE { ?s ?p \"L6QuantumPhysics\" }" }),
        &mut backend,
    );
    assert_eq!(q_sp.result.unwrap()["rows"].as_array().unwrap().len(), 1);

    // 10. Unknown method returns JSON-RPC -32601.
    let (unk_r, _) = call(
        &mut router,
        "Unknown.method",
        serde_json::json!({}),
        &mut backend,
    );
    assert_eq!(unk_r.error.unwrap().code, JSONRPC_METHOD_NOT_FOUND);
}
