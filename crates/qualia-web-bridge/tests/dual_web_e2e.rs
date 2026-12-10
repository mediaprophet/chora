// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Full Dual-Web + QECP `.qap`/`.qar` Quarantine/Rollback + VibeScript + Solid Vault + `work-graph` E2E (`ATP-12B-6`).

use browser_abi::ipc::{CallerContext, ExecutionProfile};
use browser_abi::script::{ScriptEngineKind, ScriptHost, ScriptRealmConfig};
use host_capabilities::CapabilityError;
use host_capabilities::qualia_bridge::{QualiaBridgeCapability, QualiaHostGrant};
use host_capabilities::tls_protocols::{SocialWebBackend, SolidWriteMethod, SolidWriteRequest};
use net_http3::solid::execute_solid_write;
use protocol_router::ports::{
    QapExtensionInvokeRequest, QualiaViewportKind, SolidAccessMode, SolidAclCheckRequest,
    SolidReadRequest, SolidVaultPort, ViewportPayloadKind,
};
use protocol_router::router::{DualWebRouter, RouteTarget, RouterError};
use protocol_router::webext::{WebExtEngine, WebExtError};
use qualia_app_contract::DelegationMode;
use qualia_web_bridge::{
    BridgeError, HostPluggedSolidVault, NativeQualiaBridge, PROLOG_SENTINEL_MAX_BYTES,
    QAP_COLLECTED_STAGING_URI, QAP_FLAG_CBOR_LD_MANIFEST, QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
    QAP_FLAG_LIVE_VIBE_OVERLAY_READY, QapContainerWriter, QapEntrySectionKind,
    QapManifestDescriptor, QapStagingState, QecpKeypair, SanctuaryQuarantineManager,
    VibeScriptHost, WorkGraphBridge, build_minimal_holo_10d_v2, ldp_to_quins,
};
use storage_redb::sanctuary::Q42VolumeHeaderV3;
use vibescript_abi::NQuin48;

fn caller(origin: &str, private_browsing: bool) -> CallerContext {
    CallerContext {
        engine_instance: [0xA1; 16],
        webview: "wv-e2e".to_string(),
        pipeline: "pipe-e2e".to_string(),
        navigation_epoch: [0xB2; 16],
        origin: origin.to_string(),
        private_browsing,
    }
}

fn grant(origin: &str, allow_private: bool) -> QualiaHostGrant {
    QualiaHostGrant {
        allowed_origin: origin.to_string(),
        allow_private_browsing: allow_private,
        max_delegation_mode: DelegationMode::BoundedDelegation,
    }
}

fn build_signed_qap(
    kp: &QecpKeypair,
    qap_id: &str,
    version: &str,
    vibe_source: &str,
    host_permissions: Vec<String>,
) -> Vec<u8> {
    let mut manifest =
        QapManifestDescriptor::new_compliant(qap_id, "E2E QAP", version, "vibe/main.vibe");
    manifest.required_capabilities = vec!["ClinicalRisk.framingham".to_string()];
    manifest.host_permissions = host_permissions;
    manifest.api_permissions = vec!["storage".to_string()];

    let mut writer = QapContainerWriter::new(
        QAP_FLAG_CBOR_LD_MANIFEST
            | QAP_FLAG_LIVE_VIBE_OVERLAY_READY
            | QAP_FLAG_L0_L6_HIERARCHY_DECLARED,
    );
    writer.add_entry(
        "manifest/qap.q42.yaml",
        QapEntrySectionKind::YamlLdQ42Manifest,
        manifest.to_yaml_text().into_bytes(),
    );
    writer.add_entry(
        "manifest/qap_manifest.cborld",
        QapEntrySectionKind::CborLdBinaryManifest,
        manifest.to_cbor_ld_bytes().unwrap(),
    );
    writer.add_entry(
        "vibe/main.vibe",
        QapEntrySectionKind::VibeScriptModule,
        vibe_source.as_bytes().to_vec(),
    );
    writer
        .sign_and_seal(kp, "did:q42:person:timothy-holborn")
        .unwrap()
}

#[test]
fn e2e_dual_web_routing_separates_old_web_from_qualia_viewports_and_solid_vault() {
    let router = DualWebRouter::default();
    let mut bridge = NativeQualiaBridge::new();
    let mut vault = HostPluggedSolidVault::in_memory(
        "solid://local-pod",
        "https://alice.example/profile/card#me",
    )
    .unwrap();

    // 1. Old-Web HTTP(S) routes to SandboxedV8Tab with VibeScript namespaces disabled
    let old_web = router
        .classify(
            "https://example.org/app.html",
            Some("text/html"),
            None,
            Some(&vault),
        )
        .unwrap();
    assert!(matches!(
        old_web,
        RouteTarget::SandboxedV8Tab {
            engine: ScriptEngineKind::V8JavaScript,
            profile: ExecutionProfile::RequireSandbox,
            allows_vibescript_host_namespaces: false,
            ..
        }
    ));

    // Old-Web origin cannot invoke QualiaBridgeCapability or DualWebViewportPort
    let old_caller = caller("https://example.org", false);
    assert_eq!(
        bridge.describe_session(&old_caller).unwrap_err(),
        CapabilityError::InvalidContext
    );

    // 2. .10d (HOLO 0x0306) & .q42 (Q42VOL\0\0 v3) & .vibe route to NativeQualiaViewport
    let qualia_caller = caller("qualia://poet", false);
    let qualia_grant = grant("qualia://poet", false);
    bridge.register_grant(qualia_grant.clone());
    assert!(bridge.describe_session(&qualia_caller).is_ok());

    let holo_10d = build_minimal_holo_10d_v2();
    let d_10d = router
        .dispatch_native_viewport(
            &mut bridge,
            "qualia://poet/forest.10d",
            Some("application/vnd.qualia.10d"),
            qualia_caller.clone(),
            Some(qualia_grant.clone()),
            Some(holo_10d),
        )
        .unwrap();
    assert_eq!(d_10d.kind, QualiaViewportKind::Etalon10dScene);
    assert!(matches!(
        d_10d.payload,
        ViewportPayloadKind::Etalon10dScene {
            has_holo_0306: true,
            ..
        }
    ));

    let mut q42 = Q42VolumeHeaderV3::new(12);
    q42.add_block(
        "qualia://poet/species/eucalypt",
        b"corymbia-aparrerinja",
        500,
    );
    let d_q42 = router
        .dispatch_native_viewport(
            &mut bridge,
            "qualia://poet/species.q42",
            Some("application/vnd.qualia.q42"),
            qualia_caller.clone(),
            Some(qualia_grant.clone()),
            Some(q42.encode_cbor().unwrap()),
        )
        .unwrap();
    assert!(matches!(
        d_q42.payload,
        ViewportPayloadKind::Q42Knowledge {
            volume_generation: 12,
            block_count: 1,
            quin_count: 1,
            verified_parity: true,
        }
    ));

    let vibe_src = r#"
        requires [ capability("ClinicalRisk.framingham") ];
        effect fn main() {
            capability.invoke("ClinicalRisk.framingham", { "age": 50 })
        }
    "#;
    let d_vibe = router
        .dispatch_native_viewport(
            &mut bridge,
            "qualia://poet/risk.vibe",
            Some("text/x-vibescript"),
            qualia_caller,
            Some(qualia_grant),
            Some(vibe_src.as_bytes().to_vec()),
        )
        .unwrap();
    match d_vibe.payload {
        ViewportPayloadKind::VibeScriptModule {
            required_capabilities,
            receipt_quins,
            ..
        } => {
            assert_eq!(
                required_capabilities,
                vec!["ClinicalRisk.framingham".to_string()]
            );
            let [q0, q1] = receipt_quins.expect("NQuin48 receipt");
            assert!(q0.verify_parity());
            assert!(q1.verify_parity());
        }
        other => panic!("unexpected payload: {other:?}"),
    }

    // 3. solid:// local pod routes to SolidResource with HostPlugged=true
    assert!(vault.is_host_plugged());
    assert!(vault.intercepts_writes());
    let solid_route = router
        .classify("solid://local-pod/journal.ttl", None, None, Some(&vault))
        .unwrap();
    assert!(matches!(
        solid_route,
        RouteTarget::SolidResource {
            use_host_plugged: true,
            ..
        }
    ));

    // Never allow Qualia/Solid into CompatHelperTab
    assert!(matches!(
        router.classify("qualia://poet/app.qap", None, None, None),
        Ok(RouteTarget::NativeQualiaViewport { .. })
    ));
    assert!(matches!(
        protocol_router::router::CompatTabOverride::new("solid://local-pod", "bad"),
        Err(RouterError::ForbiddenCompatScheme(_))
    ));

    // Solid local write via net_http3::solid::execute_solid_write + WAC read verification
    let mut unused_net = RejectNet;
    let caller_solid = caller("solid://local-pod", false);
    let write_resp = execute_solid_write(
        &mut unused_net,
        &mut vault,
        &caller_solid,
        SolidWriteRequest {
            method: SolidWriteMethod::Put,
            url: "solid://local-pod/journal.ttl".to_string(),
            content_type: "text/turtle".to_string(),
            body: b"<#entry1> <http://schema.org/text> \"Co-op milestone\" .".to_vec(),
            if_match: None,
            slug: None,
            link_type: None,
        },
    )
    .unwrap();
    assert_eq!(write_resp.status, 201);

    let read_resp = vault
        .read_resource(&SolidReadRequest {
            url: "solid://local-pod/journal.ttl".to_string(),
            accept: "text/turtle".to_string(),
            actor_webid: Some("https://alice.example/profile/card#me".to_string()),
        })
        .unwrap();
    assert_eq!(read_resp.status, 200);
    assert!(
        !vault
            .check_wac_access(&SolidAclCheckRequest {
                resource_url: "solid://local-pod/journal.ttl".to_string(),
                actor_webid: Some("https://intruder.example/card#me".to_string()),
                mode: SolidAccessMode::Read,
            })
            .unwrap()
    );
}

struct RejectNet;

impl host_capabilities::net_storage::NetworkCapability for RejectNet {
    fn fetch(
        &mut self,
        _caller: &browser_abi::ipc::CallerContext,
        _request: host_capabilities::net_storage::FetchRequest,
    ) -> Result<host_capabilities::net_storage::FetchResponse, host_capabilities::CapabilityError>
    {
        panic!(
            "NetworkCapability::fetch MUST NOT be called when HostPlugged intercepts local pod writes"
        );
    }

    fn evaluate_security_policy(
        &self,
        _caller: &browser_abi::ipc::CallerContext,
        _request: &host_capabilities::net_storage::FetchRequest,
    ) -> host_capabilities::net_storage::SecurityPolicyVerdict {
        host_capabilities::net_storage::SecurityPolicyVerdict::Allow
    }
}

#[test]
fn e2e_qap_quarantine_activation_qar_rollback_webext_vibe_overlay_and_work_graph() {
    let kp = QecpKeypair::from_seed_pair([0x71; 32], [0x82; 32]).unwrap();
    let qap_v1 = build_signed_qap(
        &kp,
        "coop-ext",
        "1.0.0",
        r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                capability.invoke("ClinicalRisk.framingham", { "ver": 1 })
            }
        "#,
        vec!["https://allowed.example/*".to_string()],
    );
    let qap_v2 = build_signed_qap(
        &kp,
        "coop-ext",
        "2.0.0",
        r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                capability.invoke("ClinicalRisk.framingham", { "ver": 2 })
            }
        "#,
        vec!["https://allowed.example/*".to_string()],
    );

    // 1. WebExtEngine + NativeQualiaBridge QapExtensionPort: collect != activate
    let webext = WebExtEngine::new();
    let mut bridge = NativeQualiaBridge::new();
    let caller_ctx = caller("qualia://webext", false);
    let grant_ctx = grant("qualia://webext", false);

    let staged = webext
        .stage_qap_extension(&mut bridge, "coop-ext", &qap_v1)
        .unwrap();
    assert!(!staged.active);

    // Execution blocked while quarantined in CollectedUnactivated
    assert!(matches!(
        webext.route_qap_extension_message(
            &mut bridge,
            QapExtensionInvokeRequest {
                qap_id: "coop-ext".to_string(),
                caller: caller_ctx.clone(),
                grant: Some(grant_ctx.clone()),
                channel: "eval".to_string(),
                payload_json: "{}".to_string(),
            },
            Some("https://allowed.example/page"),
        ),
        Err(WebExtError::QuarantinedOrUnverified(_))
    ));

    // Natural-person activation verifies QECP and enables execution
    let active_desc = webext
        .activate_qap_extension(
            &mut bridge,
            "coop-ext",
            "did:q42:person:alice",
            &kp.public_key().to_wire_bytes(),
        )
        .unwrap();
    assert!(active_desc.active);
    assert!(active_desc.qecp_verified);

    // Host permission check still enforces deny on non-allowed URLs
    assert!(matches!(
        webext.route_qap_extension_message(
            &mut bridge,
            QapExtensionInvokeRequest {
                qap_id: "coop-ext".to_string(),
                caller: caller_ctx.clone(),
                grant: Some(grant_ctx.clone()),
                channel: "eval".to_string(),
                payload_json: "{}".to_string(),
            },
            Some("https://denied.example/page"),
        ),
        Err(WebExtError::HostPermissionDenied { .. })
    ));

    // Allowed host executes VibeScript and returns parity-valid NQuin48 receipts
    let ok_res = webext
        .route_qap_extension_message(
            &mut bridge,
            QapExtensionInvokeRequest {
                qap_id: "coop-ext".to_string(),
                caller: caller_ctx,
                grant: Some(grant_ctx),
                channel: "eval".to_string(),
                payload_json: "{}".to_string(),
            },
            Some("https://allowed.example/page"),
        )
        .unwrap();
    let [q0, q1] = ok_res.receipt_quins.unwrap();
    assert!(q0.verify_parity());
    assert!(q1.verify_parity());

    // 2. Full SanctuaryQuarantineManager upgrade -> .qar archival -> rollback + work-graph emit
    let mut mgr = SanctuaryQuarantineManager::new();
    let rec_s = mgr.collect_qap("coop-ext", qap_v1, 10_000).unwrap();
    assert_eq!(rec_s.state, QapStagingState::CollectedUnactivated);
    assert!(rec_s.staging_uri.starts_with(QAP_COLLECTED_STAGING_URI));
    assert!(matches!(
        mgr.ensure_executable("coop-ext"),
        Err(BridgeError::QuarantinedUnactivated(_))
    ));

    let act1 = mgr
        .activate_by_natural_person("coop-ext", "did:q42:person:alice", kp.public_key(), 10_010)
        .unwrap();
    mgr.collect_qap("coop-ext", qap_v2, 20_000).unwrap();
    let act2 = mgr
        .activate_by_natural_person("coop-ext", "did:q42:person:alice", kp.public_key(), 20_010)
        .unwrap();
    let qar_bytes = act2.superseded_qar_bytes.expect(".qar cold archive");
    assert_eq!(
        mgr.ensure_executable("coop-ext").unwrap().manifest.version,
        "2.0.0"
    );

    let rb = mgr
        .rollback_from_qar("coop-ext", &qar_bytes, kp.public_key(), 20_020)
        .unwrap();
    assert_eq!(rb.restored_version, "1.0.0");
    assert_eq!(
        mgr.ensure_executable("coop-ext").unwrap().manifest.version,
        "1.0.0"
    );

    // 3. Live VibeScript overlay + E300 enforcement + work-graph Present-honesty emit
    let mut vibe = VibeScriptHost::new();
    let realm = vibe
        .create_realm(ScriptRealmConfig {
            origin: "qualia://coop-ext".to_string(),
            private_browsing: false,
            navigation_epoch: [3; 16],
            max_heap_bytes: PROLOG_SENTINEL_MAX_BYTES,
            max_ticks: 5_000,
        })
        .unwrap();
    vibe.install_overlay_for_realm(
        realm,
        "vibe/main.vibe",
        r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                capability.invoke("ClinicalRisk.framingham", { "overlay": true })
            }
        "#,
    )
    .unwrap();
    let eval_rep = vibe
        .eval_vibe_report(realm, "vibe/main.vibe", "let unused = 0;")
        .unwrap();
    assert!(eval_rep.used_overlay);
    let (rq0, rq1) = eval_rep.receipt_quins.unwrap();

    let mut wg = WorkGraphBridge::default();
    wg.record_qap_manifest(act1.manifest);
    wg.record_receipt(
        "sanctuary://qap/active/coop-ext",
        "ClinicalRisk.framingham",
        [NQuin48::from(rq0), NQuin48::from(rq1)],
        20_030,
    )
    .unwrap();
    let bundle = wg.emit_bundle(20_040);
    assert!(bundle.nquads.contains("ClinicalRisk.framingham"));
    assert!(bundle.json.contains("\"thisEmit\": \"Present\""));
    assert_eq!(bundle.verified_receipt_count, 1);

    // Verify ldp_to_quins parity
    let quins = ldp_to_quins("solid://local-pod/journal.ttl", b"<#a> <#b> <#c> .", 1).unwrap();
    assert!(quins[0].verify_parity());
}
