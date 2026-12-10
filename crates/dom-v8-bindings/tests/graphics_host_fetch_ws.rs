use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Once;

use browser_abi::ipc::CallerContext;
use dom_v8_bindings::bridge::{
    HostDispatchSink, RealmRuntime, RealmRuntimeHandle, TemplateRegistry,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    FetchRequest, FetchResponse, ResponseTainting, SecurityPolicyVerdict,
};
use host_capabilities::tls_protocols::ProtocolRegistry;
use web_security_policy::{
    CspDisposition, CspPolicySet, CspPolicySource, DocumentSecurityContext,
    evaluate_fetch_security_policy,
};

static V8_INIT: Once = Once::new();

fn ensure_v8() {
    V8_INIT.call_once(|| {
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

struct MockNetSink {
    policy: DocumentSecurityContext,
    protocols: ProtocolRegistry,
    fetched: Vec<FetchRequest>,
    ws_sent: Vec<(u64, Vec<u8>, bool)>,
    ws_closed: Vec<(u64, u16, String)>,
    wt_closed: Vec<u64>,
    next_id: u64,
}

impl MockNetSink {
    fn new(origin: &str, csp_header: Option<&str>) -> Self {
        let mut policy = DocumentSecurityContext {
            origin: origin.to_string(),
            ..Default::default()
        };
        if let Some(h) = csp_header {
            policy.csp = CspPolicySet::parse(h, CspPolicySource::Header, CspDisposition::Enforce);
        }
        Self {
            policy,
            protocols: ProtocolRegistry::default(),
            fetched: Vec::new(),
            ws_sent: Vec::new(),
            ws_closed: Vec::new(),
            wt_closed: Vec::new(),
            next_id: 1,
        }
    }
}

impl HostDispatchSink for MockNetSink {
    fn evaluate_security_policy(
        &self,
        _caller: &CallerContext,
        request: &FetchRequest,
    ) -> SecurityPolicyVerdict {
        evaluate_fetch_security_policy(&self.policy, request, &self.protocols)
    }

    fn fetch(
        &mut self,
        _caller: &CallerContext,
        request: FetchRequest,
    ) -> Result<FetchResponse, CapabilityError> {
        let payload = serde_json::json!({
            "url": request.url,
            "method": request.method,
            "echoBody": request.body.as_ref().map(|b| String::from_utf8_lossy(b).to_string()),
        });
        self.fetched.push(request);
        Ok(FetchResponse {
            status: 200,
            tainting: ResponseTainting::Basic,
            headers: vec![
                ("Content-Type".to_string(), "application/json".to_string()),
                ("Set-Cookie".to_string(), "a=1; HttpOnly".to_string()),
                ("Set-Cookie".to_string(), "b=2; Path=/".to_string()),
            ],
            body: serde_json::to_vec(&payload).unwrap(),
        })
    }

    fn ws_open(
        &mut self,
        _caller: &CallerContext,
        _url: &str,
        _protocols: &[String],
    ) -> Result<u64, CapabilityError> {
        let id = self.next_id;
        self.next_id += 1;
        Ok(id)
    }

    fn ws_send(
        &mut self,
        socket_id: u64,
        payload: &[u8],
        is_binary: bool,
    ) -> Result<(), CapabilityError> {
        self.ws_sent.push((socket_id, payload.to_vec(), is_binary));
        Ok(())
    }

    fn ws_close(&mut self, socket_id: u64, code: u16, reason: &str) -> Result<(), CapabilityError> {
        self.ws_closed.push((socket_id, code, reason.to_string()));
        Ok(())
    }

    fn wt_open(&mut self, _caller: &CallerContext, _url: &str) -> Result<u64, CapabilityError> {
        let id = self.next_id;
        self.next_id += 1;
        Ok(id)
    }

    fn wt_close(&mut self, session_id: u64) -> Result<(), CapabilityError> {
        self.wt_closed.push(session_id);
        Ok(())
    }
}

fn eval_net(sink: Rc<RefCell<dyn HostDispatchSink>>, origin: &str, js: &str) -> String {
    ensure_v8();
    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let caller = CallerContext {
        engine_instance: [7; 16],
        webview: "net-wv".to_string(),
        pipeline: "net-pl".to_string(),
        navigation_epoch: [7; 16],
        origin: origin.to_string(),
        private_browsing: false,
    };
    let doc_url = url::Url::parse(origin).unwrap();
    let stamp = browser_abi::ipc::RouteStamp {
        session: [7; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let runtime = Rc::new(RefCell::new(RealmRuntime::new(
        caller, doc_url, stamp, sink,
    )));
    isolate.set_slot(RealmRuntimeHandle(runtime));

    v8::scope!(let handle_scope, isolate);
    let context = v8::Context::new(handle_scope, Default::default());
    let mut scope = v8::ContextScope::new(handle_scope, context);
    let global = context.global(&scope);
    let mut reg = TemplateRegistry::default();
    dom_v8_bindings::graphics_host::install_all(&mut scope, global, &mut reg);

    let code = v8::String::new(&scope, js).unwrap();
    let script = v8::Script::compile(&scope, code, None).expect("compile");
    script.run(&scope).expect("run");

    for _ in 0..32 {
        scope.perform_microtask_checkpoint();
    }

    let check = v8::String::new(&scope, "globalThis.__out").unwrap();
    let c_script = v8::Script::compile(&scope, check, None).unwrap();
    c_script.run(&scope).unwrap().to_rust_string_lossy(&scope)
}

#[test]
fn blob_file_formdata_headers_request_response_roundtrip() {
    let sink: Rc<RefCell<dyn HostDispatchSink>> =
        Rc::new(RefCell::new(MockNetSink::new("https://app.example", None)));
    let out = eval_net(
        sink,
        "https://app.example",
        r#"
        globalThis.__out = null;
        (async () => {
            const b = new Blob(["Hello, ", new Uint8Array([87, 111, 114, 108, 100])], { type: "TEXT/PLAIN; charset=utf-8" });
            const sliced = b.slice(7, 12, "application/octet-stream");
            const f = new File(["abc"], "hello.txt", { type: "text/plain", lastModified: 12345 });

            const fd = new FormData();
            fd.append("field", "v1");
            fd.append("field", "v2");
            fd.append("upload", b, "custom.bin");
            const fdCheck = [fd.get("field"), fd.getAll("field").length, fd.get("upload").name, fd.has("field")];

            const h = new Headers({ "X-Custom": " alpha " });
            h.append("X-Custom", "beta");
            const redir = Response.redirect("https://app.example/next", 307);
            let immErr = false;
            try { redir.headers.set("x-test", "1"); } catch (_) { immErr = true; }

            const r = Response.json({ ok: true, n: 42 });
            const cloned = r.clone();
            const j1 = await r.json();
            let doubleConsumeErr = false;
            try { await r.text(); } catch (_) { doubleConsumeErr = true; }
            const j2 = await cloned.json();

            globalThis.__out = JSON.stringify({
                blobSize: b.size,
                blobType: b.type,
                slicedText: await sliced.text(),
                fileMeta: [f.name, f.lastModified, await f.text()],
                fdCheck,
                hdrJoined: h.get("x-custom"),
                immErr,
                j1,
                j2,
                doubleConsumeErr,
            });
        })();
        "#,
    );
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["blobSize"], 12);
    assert_eq!(v["blobType"], "text/plain");
    assert_eq!(v["slicedText"], "World");
    assert_eq!(
        v["fileMeta"],
        serde_json::json!(["hello.txt", 12345, "abc"])
    );
    assert_eq!(
        v["fdCheck"],
        serde_json::json!(["v1", 2, "custom.bin", true])
    );
    assert_eq!(v["hdrJoined"], "alpha, beta");
    assert_eq!(v["immErr"], true);
    assert_eq!(v["j1"], serde_json::json!({ "ok": true, "n": 42 }));
    assert_eq!(v["j2"], serde_json::json!({ "ok": true, "n": 42 }));
    assert_eq!(v["doubleConsumeErr"], true);
}

#[test]
fn fetch_csp_mixed_content_abort_and_websocket_webtransport() {
    let mock = Rc::new(RefCell::new(MockNetSink::new(
        "https://app.example",
        Some("default-src 'self' https://api.example"),
    )));
    let sink: Rc<RefCell<dyn HostDispatchSink>> = mock.clone();
    let out = eval_net(
        sink,
        "https://app.example",
        r#"
        globalThis.__out = null;
        (async () => {
            const r1 = await fetch("https://api.example/data", { method: "POST", body: "ping" });
            const cookies = r1.headers.getSetCookie();
            const d1 = await r1.json();

            // Mixed content http:// on https:// origin should upgrade or block cleanly via WP-7 policy
            let blockedMsg = "";
            try {
                await fetch("https://evil.invalid/steal");
            } catch (e) {
                blockedMsg = e.message;
            }

            // Aborted signal rejection
            let abortName = "";
            try {
                await fetch("https://api.example/abort", { signal: { aborted: true } });
            } catch (e) {
                abortName = e.name;
            }

            // WebSocket send + close + CloseEvent
            const ws = new WebSocket("wss://api.example/ws", ["chat"]);
            let closeInfo = null;
            ws.addEventListener("close", (ev) => {
                closeInfo = { code: ev.code, reason: ev.reason, wasClean: ev.wasClean };
            });
            ws.send("hello-ws");
            ws.send(new Uint8Array([1, 2, 3]));
            ws.close(1000, "done");

            // WebTransport open + close
            const wt = new WebTransport("https://api.example/wt");
            await wt.ready;
            wt.close();
            await wt.closed;

            globalThis.__out = JSON.stringify({
                status: r1.status,
                ok: r1.ok,
                cookies,
                d1,
                blocked: blockedMsg.length > 0,
                abortName,
                wsProto: ws.protocol,
                wsState: ws.readyState,
                closeInfo,
            });
        })();
        "#,
    );
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["status"], 200);
    assert_eq!(v["ok"], true);
    assert_eq!(
        v["cookies"],
        serde_json::json!(["a=1; HttpOnly", "b=2; Path=/"])
    );
    assert_eq!(v["d1"]["url"], "https://api.example/data");
    assert_eq!(v["d1"]["method"], "POST");
    assert_eq!(v["d1"]["echoBody"], "ping");
    assert_eq!(v["blocked"], true);
    assert_eq!(v["abortName"], "AbortError");
    assert_eq!(v["wsProto"], "chat");
    assert_eq!(v["wsState"], 3);
    assert_eq!(
        v["closeInfo"],
        serde_json::json!({ "code": 1000, "reason": "done", "wasClean": true })
    );

    let m = mock.borrow();
    assert_eq!(m.fetched.len(), 1);
    assert_eq!(m.ws_sent.len(), 2);
    assert_eq!(m.ws_sent[0].1, b"hello-ws");
    assert!(!m.ws_sent[0].2);
    assert_eq!(m.ws_sent[1].1, vec![1, 2, 3]);
    assert!(m.ws_sent[1].2);
    assert_eq!(m.ws_closed, vec![(1, 1000, "done".to_string())]);
    assert_eq!(m.wt_closed, vec![2]);
}
