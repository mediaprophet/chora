//! Real WPT `testharness.js` runner tests (`ATP-9C-8`).

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use browser_abi::ipc::{CallerContext, Nonce, ReplyError};
use dom_v8_bindings::bridge::{HostDispatchSink, HostMessagingAdmission};
use dom_v8_bindings::graphics_host::wpt_harness::{WptRunConfig, run_wpt_file, run_wpt_inline_js};
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{
    HostKeyHandle, HostKeystoreService, KeyUsage, WebCryptoAlgorithm,
};
use host_capabilities::messaging::{HostMessagingEligibility, validate_host_messaging_eligibility};
use host_keystore::{HostKeystoreAdmission, InMemoryOsKeychain, SanctuaryKeychain};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn wpt_root() -> PathBuf {
    repo_root().join("suites").join("wpt")
}

struct KeystoreWptSink {
    admission: HostKeystoreAdmission<SanctuaryKeychain>,
}

impl KeystoreWptSink {
    fn new() -> Self {
        let mut os_kc = InMemoryOsKeychain::default();
        let kc = SanctuaryKeychain::initialize(&mut os_kc, "wpt-vault", b"wpt-passphrase")
            .expect("init SanctuaryKeychain");
        Self {
            admission: HostKeystoreAdmission::new(kc),
        }
    }
}

impl HostDispatchSink for KeystoreWptSink {
    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError> {
        self.admission
            .admit_scoped_key(caller, key_id, algorithm, allowed_usages)
    }

    fn keystore_sign(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        host_capabilities::keystore::ensure_scoped_handle_valid(handle, caller, KeyUsage::Sign)?;
        self.admission
            .provider()
            .sign(&handle.key_id, handle.algorithm, data)
    }

    fn keystore_verify(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        host_capabilities::keystore::ensure_scoped_handle_valid(handle, caller, KeyUsage::Verify)?;
        self.admission
            .provider()
            .verify(&handle.key_id, handle.algorithm, data, signature)
    }
}

struct DefaultDenyHostSink;

impl HostDispatchSink for DefaultDenyHostSink {
    fn host_messaging_submit(
        &mut self,
        _request_id: Nonce,
        _caller: &CallerContext,
        eligibility: &HostMessagingEligibility,
        _channel: &str,
        payload: &str,
    ) -> Result<HostMessagingAdmission, ReplyError> {
        validate_host_messaging_eligibility(eligibility)?;
        if payload.len() > browser_abi::ipc::MAX_PAYLOAD_BYTES {
            return Err(ReplyError::TooLarge);
        }
        Err(ReplyError::Denied)
    }
}

#[test]
fn wpt_original_unscoped_host_handles_passes() {
    let path = repo_root()
        .join("vendor")
        .join("first-party-chora-cleared")
        .join("wpt_original")
        .join("unscoped-host-handles.https.any.js");
    let mut cfg = WptRunConfig::with_defaults(wpt_root());
    cfg.sink = Rc::new(RefCell::new(KeystoreWptSink::new()));
    let report = run_wpt_file(&path, &cfg).expect("run unscoped-host-handles.https.any.js");
    assert_eq!(
        report.harness_status, 0,
        "harness error: {:?} ({:?})",
        report.harness_message, report.subtests
    );
    assert_eq!(report.subtests.len(), 3, "subtests: {:?}", report.subtests);
    assert!(
        report.all_passed(),
        "failed subtests: {:?}",
        report.subtests
    );
}

#[test]
fn wpt_original_default_deny_passes() {
    let path = repo_root()
        .join("vendor")
        .join("first-party-chora-cleared")
        .join("wpt_original")
        .join("default-deny.https.html");
    let mut cfg = WptRunConfig::with_defaults(wpt_root());
    cfg.sink = Rc::new(RefCell::new(DefaultDenyHostSink));
    let report = run_wpt_file(&path, &cfg).expect("run default-deny.https.html");
    assert_eq!(
        report.harness_status, 0,
        "harness error: {:?} ({:?})",
        report.harness_message, report.subtests
    );
    assert_eq!(report.subtests.len(), 3, "subtests: {:?}", report.subtests);
    assert!(
        report.all_passed(),
        "failed subtests: {:?}",
        report.subtests
    );
}

#[test]
fn wpt_targeted_official_suites_and_subsystems_pass() {
    let cfg = WptRunConfig::with_defaults(wpt_root());
    let official_files = [
        "html/webappapis/microtask-queuing/queue-microtask.any.js",
        "WebCryptoAPI/digest/digest.https.any.js",
        "IndexedDB/key_valid.any.js",
        "fetch/api/headers/headers-basic.any.js",
    ];

    for rel in official_files {
        let path = wpt_root().join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
        let report = run_wpt_file(&path, &cfg).unwrap_or_else(|e| panic!("{rel}: {e}"));
        assert_eq!(
            report.harness_status, 0,
            "{rel} harness failed: {:?}",
            report.harness_message
        );
        assert!(
            report.passed > 0 && report.failed == 0,
            "{rel} failures (passed={}, failed={}): {:?}",
            report.passed,
            report.failed,
            report
                .subtests
                .iter()
                .filter(|s| s.status != 0)
                .collect::<Vec<_>>()
        );
    }

    // Targeted WPT testharness checks for UIEvents, Encoding, URL, URLPattern, Streams, and WebSockets
    let targeted = run_wpt_inline_js(
        "targeted-web-apis.any.js",
        r#"
        test(() => {
            const ev = new UIEvent("click", { detail: 2, bubbles: true });
            assert_equals(ev.type, "click");
            assert_equals(ev.detail, 2);
            assert_true(ev.bubbles);
        }, "UIEvent constructor preserves detail and bubbles");

        test(() => {
            const enc = new TextEncoder();
            const dec = new TextDecoder("utf-8");
            const bytes = enc.encode("clean-room-\u03BB");
            assert_equals(dec.decode(bytes), "clean-room-\u03BB");
        }, "TextEncoder/TextDecoder UTF-8 round-trip");

        test(() => {
            const u = new URL("https://example.com:8443/a/b?k=1#frag");
            assert_equals(u.hostname, "example.com");
            assert_equals(u.port, "8443");
            assert_equals(u.searchParams.get("k"), "1");
            const p = new URLPattern({ pathname: "/books/:id" });
            assert_equals(p.exec("https://example.com/books/42").pathname.groups.id, "42");
        }, "URL & URLPattern matching");

        promise_test(async () => {
            const rs = new ReadableStream({
                start(controller) {
                    controller.enqueue("chunk1");
                    controller.close();
                }
            });
            const r = rs.getReader();
            const c1 = await r.read();
            assert_false(c1.done);
            assert_equals(c1.value, "chunk1");
            const c2 = await r.read();
            assert_true(c2.done);
        }, "ReadableStream start/enqueue/read");

        test(() => {
            assert_equals(WebSocket.CONNECTING, 0);
            assert_equals(WebSocket.OPEN, 1);
            assert_equals(WebSocket.CLOSING, 2);
            assert_equals(WebSocket.CLOSED, 3);
        }, "WebSocket constants match specification");
        "#,
        &cfg,
    )
    .expect("run targeted-web-apis");
    assert!(
        targeted.all_passed(),
        "targeted WPT failures: {:?}",
        targeted.subtests
    );
}
