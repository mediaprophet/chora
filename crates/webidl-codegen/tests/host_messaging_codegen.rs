#![forbid(unsafe_code)]

use std::path::Path;
use std::process::Command;

use webidl_codegen::{
    CodegenConfig, CodegenError, IdlTypeIr, extract_webidl_from_bikeshed, generate_from_files,
    generate_rust_module, parse_webidl,
};

#[test]
fn parses_host_messaging_and_merges_partial_navigator() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let host_messaging_path = manifest_dir.join("../../specs/extracted/HostMessaging.webidl");
    let raw = std::fs::read_to_string(&host_messaging_path)
        .expect("specs/extracted/HostMessaging.webidl should exist");

    let ir = parse_webidl(&raw).expect("HostMessaging.webidl must parse cleanly");
    let resolved = ir.resolved_interfaces();
    assert_eq!(resolved.len(), 2);

    let hm = resolved
        .iter()
        .find(|i| i.name == "HostMessaging")
        .expect("HostMessaging interface");
    assert_eq!(hm.extended_attrs.exposed, vec!["Window".to_string()]);
    assert_eq!(hm.operations.len(), 1);
    let req = &hm.operations[0];
    assert_eq!(req.name.as_deref(), Some("request"));
    assert_eq!(
        req.return_type,
        IdlTypeIr::Promise(Box::new(IdlTypeIr::DomString))
    );
    assert_eq!(req.args.len(), 2);
    assert_eq!(req.args[0].name, "channel");
    assert_eq!(req.args[0].ty, IdlTypeIr::DomString);
    assert_eq!(req.args[1].name, "payload");
    assert_eq!(req.args[1].ty, IdlTypeIr::DomString);

    let nav = resolved
        .iter()
        .find(|i| i.name == "Navigator")
        .expect("partial interface Navigator promoted into resolved interfaces");
    assert_eq!(nav.attributes.len(), 1);
    let host_attr = &nav.attributes[0];
    assert_eq!(host_attr.name, "host");
    assert!(host_attr.readonly);
    assert!(host_attr.extended_attrs.same_object);
    assert_eq!(
        host_attr.ty,
        IdlTypeIr::Interface("HostMessaging".to_string())
    );
}

#[test]
fn parses_w3c_dom_bikeshed_event_target_and_event_blocks() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dom_bs_path = manifest_dir.join("../../specs/w3c/dom/dom.bs");
    let dom_bs = std::fs::read_to_string(&dom_bs_path).expect("specs/w3c/dom/dom.bs should exist");
    let extracted = extract_webidl_from_bikeshed(&dom_bs);
    assert!(extracted.contains("interface EventTarget"));
    assert!(extracted.contains("interface Event {"));

    let fixture_path = manifest_dir.join("tests/fixtures/dom_event_target.webidl");
    let fixture_src = std::fs::read_to_string(&fixture_path).expect("fixture exists");
    let ir = parse_webidl(&fixture_src).expect("EventTarget/Event WebIDL must parse");

    let resolved = ir.resolved_interfaces();
    let event_target = resolved
        .iter()
        .find(|i| i.name == "EventTarget")
        .expect("EventTarget");
    assert_eq!(event_target.extended_attrs.exposed, vec!["*".to_string()]);
    assert_eq!(event_target.constructors.len(), 1);
    assert_eq!(event_target.operations.len(), 3);

    let event = resolved.iter().find(|i| i.name == "Event").expect("Event");
    assert_eq!(event.extended_attrs.exposed, vec!["*".to_string()]);
    assert_eq!(event.consts.len(), 4);
    assert!(
        event
            .attributes
            .iter()
            .any(|a| a.name == "target" && a.ty.is_nullable())
    );
}

#[test]
fn generated_module_matches_compiled_smoke_fixture() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let hm_path = manifest_dir.join("../../specs/extracted/HostMessaging.webidl");
    let dom_path = manifest_dir.join("tests/fixtures/dom_event_target.webidl");

    let bundle = generate_from_files(&[&hm_path, &dom_path], &CodegenConfig::default())
        .expect("generate_from_files succeeds");

    let checked_in = include_str!("generated/host_messaging_and_dom.rs");
    assert_eq!(
        bundle.rust_source.replace("\r\n", "\n"),
        checked_in.replace("\r\n", "\n"),
        "checked-in generated smoke module must match live emitter output"
    );
}

#[test]
fn safe_only_mode_omits_v8_types_and_unsafe_blocks() {
    let ir = parse_webidl(
        r#"
        [Exposed=Window]
        interface HostMessaging {
            Promise<DOMString> request(DOMString channel, DOMString payload);
        };
        "#,
    )
    .unwrap();

    let cfg = CodegenConfig {
        crate_import: "browser_abi".to_string(),
        gc_tag_start: 10,
        emit_v8_bindings: false,
    };
    let code = generate_rust_module(&ir, &cfg).unwrap();
    assert!(code.contains("pub struct HostMessagingState"));
    assert!(code.contains("impl browser_abi::gc::GcTraced for HostMessagingState"));
    assert!(!code.contains("unsafe"));
    assert!(!code.contains("v8::"));
}

#[test]
fn cli_generates_output_deterministically() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let hm_path = manifest_dir.join("../../specs/extracted/HostMessaging.webidl");
    let dom_path = manifest_dir.join("tests/fixtures/dom_event_target.webidl");

    let output = Command::new(env!("CARGO_BIN_EXE_webidl-codegen"))
        .arg(&hm_path)
        .arg(&dom_path)
        .output()
        .expect("run webidl-codegen CLI");

    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    let checked_in = include_str!("generated/host_messaging_and_dom.rs");
    assert_eq!(
        stdout.replace("\r\n", "\n"),
        checked_in.replace("\r\n", "\n")
    );
}

#[test]
fn rejects_invalid_inputs_and_configs_without_panicking() {
    let trailing = parse_webidl("interface Valid {}; definitely not valid webidl @@@");
    assert!(matches!(trailing, Err(CodegenError::TrailingInput { .. })));

    let dup = parse_webidl("interface Foo {}; interface Foo {};");
    assert!(matches!(dup, Err(CodegenError::DuplicateInterface(n)) if n == "Foo"));

    let ir = parse_webidl("interface One {};").unwrap();
    let bad_tag = generate_rust_module(
        &ir,
        &CodegenConfig {
            gc_tag_start: 0,
            ..Default::default()
        },
    );
    assert!(matches!(bad_tag, Err(CodegenError::InvalidConfig(_))));

    let empty_import = generate_rust_module(
        &ir,
        &CodegenConfig {
            crate_import: "   ".to_string(),
            ..Default::default()
        },
    );
    assert!(matches!(empty_import, Err(CodegenError::InvalidConfig(_))));
}
