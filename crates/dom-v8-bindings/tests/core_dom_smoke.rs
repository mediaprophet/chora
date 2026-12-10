use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, Once};

use browser_abi::ipc::{CallerContext, Nonce, ReplyError, RouteStamp};
use dom_v8_bindings::core_dom::host_messaging::{
    flush_host_messaging_replies, reject_cancelled_promises, validate_host_document_origin,
};
use dom_v8_bindings::core_dom::observers::{
    flush_intersection_observers, flush_mutation_observers, flush_resize_observers,
};
use dom_v8_bindings::{
    HostDispatchSink, HostMessagingAdmission, NullHostDispatchSink, RealmRuntime,
    RealmRuntimeHandle, TemplateRegistry, install_core_dom_bindings,
};
use host_capabilities::messaging::HostMessagingEligibility;

static V8_INIT: Once = Once::new();
static TEST_MUTEX: Mutex<()> = Mutex::new(());

fn ensure_v8() {
    V8_INIT.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

fn test_caller(origin: &str) -> CallerContext {
    CallerContext {
        engine_instance: [0x11; 16],
        webview: "wv-test".to_string(),
        pipeline: "pipe-test".to_string(),
        navigation_epoch: [0x22; 16],
        origin: origin.to_string(),
        private_browsing: false,
    }
}

fn test_stamp() -> RouteStamp {
    RouteStamp {
        session: [0x11; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    }
}

#[derive(Default)]
struct MockHostSink {
    pub auto_reply: Option<Result<String, ReplyError>>,
    pub pending_queue: BTreeMap<Nonce, String>,
    pub ready_replies: Vec<(Nonce, Result<String, ReplyError>)>,
    pub submitted: Vec<(String, String)>,
    pub busy: bool,
    pub epoch_changes: Vec<String>,
}

impl HostDispatchSink for MockHostSink {
    fn host_messaging_submit(
        &mut self,
        request_id: Nonce,
        _caller: &CallerContext,
        _eligibility: &HostMessagingEligibility,
        channel: &str,
        payload: &str,
    ) -> Result<HostMessagingAdmission, ReplyError> {
        if self.busy {
            return Err(ReplyError::Busy);
        }
        self.submitted
            .push((channel.to_string(), payload.to_string()));
        if let Some(res) = self.auto_reply.clone() {
            return Ok(HostMessagingAdmission::Immediate(res));
        }
        self.pending_queue.insert(request_id, channel.to_string());
        Ok(HostMessagingAdmission::Pending { request_id })
    }

    fn host_messaging_poll_replies(&mut self) -> Vec<(Nonce, Result<String, ReplyError>)> {
        std::mem::take(&mut self.ready_replies)
    }

    fn host_messaging_pending_count(&self) -> usize {
        self.pending_queue.len()
    }

    fn on_navigation_epoch_changed(
        &mut self,
        _caller: &CallerContext,
        new_url: &str,
    ) -> Vec<(Nonce, ReplyError)> {
        self.epoch_changes.push(new_url.to_string());
        let drained = std::mem::take(&mut self.pending_queue);
        drained
            .into_keys()
            .map(|nonce| (nonce, ReplyError::Cancelled))
            .collect()
    }
}

fn with_test_realm(
    url_str: &str,
    sink: Rc<RefCell<dyn HostDispatchSink>>,
    f: impl FnOnce(&mut v8::PinScope<'_, '_>, &RealmRuntimeHandle),
) {
    let _guard = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_v8();

    let mut isolate =
        v8::Isolate::new(v8::CreateParams::default().heap_limits(0, 64 * 1024 * 1024));
    assert!(isolate.get_cpp_heap().is_some(), "CppHeap must be active");
    isolate.set_microtasks_policy(v8::MicrotasksPolicy::Explicit);

    let url = url::Url::parse(url_str).expect("valid test URL");
    let origin = url.origin().ascii_serialization();
    let rt = RealmRuntimeHandle::new(RealmRuntime::new(
        test_caller(&origin),
        url,
        test_stamp(),
        sink,
    ));
    isolate.set_slot(rt.clone());

    let counters = rt.0.borrow().lifecycle_counters.clone();

    {
        v8::scope!(handle_scope, &mut isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        let mut reg = TemplateRegistry::new();
        install_core_dom_bindings(scope, global, &mut reg);
        scope.as_mut().set_slot(reg);

        f(scope, &rt);

        flush_all(scope);
        rt.0.borrow_mut().clear_v8_handles();
    }

    let _ = isolate.remove_slot::<TemplateRegistry>();
    let _ =
        isolate.remove_slot::<dom_v8_bindings::core_dom::event_target::TemplateRegistryWrapper>();
    let _ = isolate.remove_slot::<dom_v8_bindings::core_dom::observers::ObserverRegistryHandle>();
    let _ = isolate.remove_slot::<RealmRuntimeHandle>();

    isolate.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
    isolate.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);

    let spawned = counters.spawned_count.load(Ordering::SeqCst);
    let dropped = counters.drop_calls.load(Ordering::SeqCst);
    assert_eq!(
        dropped, spawned,
        "all cppgc wrappers must be finalized on isolate teardown (spawned={spawned}, dropped={dropped})"
    );
}

fn eval_str(scope: &mut v8::PinScope<'_, '_>, code: &str) -> Result<String, String> {
    v8::tc_scope!(tc, scope);
    let src = v8::String::new(tc, code).expect("v8 string");
    let Some(script) = v8::Script::compile(tc, src, None) else {
        let msg = tc
            .exception()
            .and_then(|e| e.to_string(tc))
            .map(|s| s.to_rust_string_lossy(tc))
            .unwrap_or_else(|| "compile error".to_string());
        return Err(msg);
    };
    match script.run(tc) {
        Some(val) => {
            let s = val
                .to_string(tc)
                .map(|s| s.to_rust_string_lossy(tc))
                .unwrap_or_default();
            Ok(s)
        }
        None => {
            let msg = tc
                .exception()
                .and_then(|e| e.to_string(tc))
                .map(|s| s.to_rust_string_lossy(tc))
                .unwrap_or_else(|| "runtime exception".to_string());
            Err(msg)
        }
    }
}

fn eval_ok(scope: &mut v8::PinScope<'_, '_>, code: &str) -> String {
    eval_str(scope, code).unwrap_or_else(|e| panic!("JS failed: {e}\nSource:\n{code}"))
}

fn flush_all(scope: &mut v8::PinScope<'_, '_>) {
    scope.perform_microtask_checkpoint();
    flush_mutation_observers(scope);
    flush_resize_observers(scope);
    flush_intersection_observers(scope);
    flush_host_messaging_replies(scope);
    scope.perform_microtask_checkpoint();
}

#[test]
fn atp_9b_2_events_capture_bubble_abort_passive_and_subclasses() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/app", sink, |scope, _rt| {
        let out = eval_ok(
            scope,
            r#"
            const log = [];
            const parent = document.createElement("div");
            const child = document.createElement("span");
            parent.appendChild(child);
            document.body.appendChild(parent);

            const ac = new AbortController();
            const dupFn = () => log.push("dup");
            child.addEventListener("ping", dupFn);
            child.addEventListener("ping", dupFn); // dedup

            parent.addEventListener("ping", (e) => {
                log.push("p-cap:" + e.eventPhase + ":" + e.detail.k);
            }, true);
            parent.addEventListener("ping", (e) => {
                log.push("p-bub:" + e.eventPhase);
            });
            child.addEventListener("ping", {
                handleEvent(e) {
                    log.push("handleEvent:" + e.eventPhase + ":same=" + (e.target === child));
                }
            });
            child.addEventListener("ping", () => log.push("once"), { once: true });
            child.addEventListener("ping", () => log.push("aborted"), { signal: ac.signal });

            ac.abort("done");
            const ce = new CustomEvent("ping", { bubbles: true, cancelable: true, detail: { k: 42 } });
            child.dispatchEvent(ce);
            child.dispatchEvent(new CustomEvent("ping", { bubbles: true, detail: { k: 99 } }));

            // Passive preventDefault ignored; active preventDefault sets defaultPrevented
            let passiveResult = null;
            let activeResult = null;
            child.addEventListener("touch", (e) => { e.preventDefault(); passiveResult = e.defaultPrevented; }, { passive: true });
            child.dispatchEvent(new Event("touch", { cancelable: true }));
            child.addEventListener("click2", (e) => { e.preventDefault(); activeResult = e.defaultPrevented; });
            const notCanceled = child.dispatchEvent(new Event("click2", { cancelable: true }));

            // stopImmediatePropagation + subclasses
            const imm = [];
            child.addEventListener("imm", (e) => { imm.push(1); e.stopImmediatePropagation(); });
            child.addEventListener("imm", () => imm.push(2));
            child.dispatchEvent(new Event("imm"));

            const me = new MouseEvent("click", { bubbles: true, clientX: 12, clientY: 34, button: 2 });
            const ke = new KeyboardEvent("keydown", { key: "Enter", code: "Enter", ctrlKey: true });
            const fe = new FocusEvent("focus", { relatedTarget: parent });
            const ie = new InputEvent("input", { data: "abc", inputType: "insertText" });

            JSON.stringify({
                log,
                passiveResult,
                activeResult,
                notCanceled,
                imm,
                mouse: [me.clientX, me.clientY, me.button, me instanceof UIEvent, me instanceof Event],
                key: [ke.key, ke.code, ke.ctrlKey, ke instanceof UIEvent],
                focusRel: fe.relatedTarget === parent,
                input: [ie.data, ie.inputType],
                abortSignal: [ac.signal.aborted, ac.signal.reason]
            });
            "#,
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            parsed["log"],
            serde_json::json!([
                "p-cap:1:42",
                "dup",
                "handleEvent:2:same=true",
                "once",
                "p-bub:3",
                "p-cap:1:99",
                "dup",
                "handleEvent:2:same=true",
                "p-bub:3"
            ])
        );
        assert_eq!(parsed["passiveResult"], false);
        assert_eq!(parsed["activeResult"], true);
        assert_eq!(parsed["notCanceled"], false);
        assert_eq!(parsed["imm"], serde_json::json!([1]));
        assert_eq!(parsed["mouse"], serde_json::json!([12, 34, 2, true, true]));
        assert_eq!(
            parsed["key"],
            serde_json::json!(["Enter", "Enter", true, true])
        );
        assert_eq!(parsed["focusRel"], true);
        assert_eq!(parsed["input"], serde_json::json!(["abc", "insertText"]));
        assert_eq!(parsed["abortSignal"], serde_json::json!([true, "done"]));
    });
}

#[test]
fn atp_9b_3_and_4_dom_tree_selectors_html_and_wrapper_identity() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/dom", sink, |scope, _rt| {
        let out = eval_ok(
            scope,
            r###"
            const root = document.createElement("section");
            root.id = "main";
            root.classList.add("alpha", "beta");
            root.classList.toggle("beta");
            root.classList.replace("alpha", "gamma");
            document.body.appendChild(root);

            root.innerHTML = `<div class="card active" data-id="7"><p class="label">Hello <b>World</b></p></div><span class="tail">end</span>`;

            const card = document.querySelector("#main > .card.active");
            const b = card.querySelector("b");
            const list = root.querySelectorAll("div, span");
            const sameIdentity = card.firstElementChild.parentNode === card && document.getElementById("main") === root;

            let hierErr = null;
            try { b.appendChild(root); } catch (e) { hierErr = e.name; }
            let notFoundErr = null;
            try { root.removeChild(document.createElement("u")); } catch (e) { notFoundErr = e.name; }

            const frag = document.createDocumentFragment();
            const t1 = document.createTextNode("one");
            const c1 = document.createComment("note");
            frag.append(t1, c1);
            root.prepend(frag);

            const cloned = card.cloneNode(true);
            const hasAttr = card.matches(".card[data-id='7']") && b.closest(".card") === card;

            JSON.stringify({
                cls: root.className,
                listLen: list.length,
                sameIdentity,
                hierErr,
                notFoundErr,
                hasAttr,
                bText: b.textContent,
                fragAfterPrepend: frag.childNodes.length,
                firstNodeType: root.firstChild.nodeType,
                clonedBold: cloned.querySelector("b").textContent,
                clonedDistinct: cloned !== card,
                outerCardStarts: card.outerHTML.startsWith("<div"),
                rectWidthType: typeof card.getBoundingClientRect().width
            });
            "###,
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["cls"], "gamma");
        assert_eq!(parsed["listLen"], 2);
        assert_eq!(parsed["sameIdentity"], true);
        assert_eq!(parsed["hierErr"], "HierarchyRequestError");
        assert_eq!(parsed["notFoundErr"], "NotFoundError");
        assert_eq!(parsed["hasAttr"], true);
        assert_eq!(parsed["bText"], "World");
        assert_eq!(parsed["fragAfterPrepend"], 0);
        assert_eq!(parsed["firstNodeType"], 3);
        assert_eq!(parsed["clonedBold"], "World");
        assert_eq!(parsed["clonedDistinct"], true);
        assert_eq!(parsed["outerCardStarts"], true);
        assert_eq!(parsed["rectWidthType"], "number");
    });
}

#[test]
fn atp_9b_5_shadow_root_retargeting_range_walker_domimpl() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/shadow", sink, |scope, _rt| {
        let out = eval_ok(
            scope,
            r#"
            const host = document.createElement("x-widget");
            const closedHost = document.createElement("x-closed");
            document.body.append(host, closedHost);

            const openSr = host.attachShadow({ mode: "open" });
            const closedSr = closedHost.attachShadow({ mode: "closed" });
            const innerBtn = document.createElement("button");
            innerBtn.textContent = "Inside";
            openSr.appendChild(innerBtn);

            let hostSawTarget = null;
            let hostSawNonComposed = 0;
            host.addEventListener("boom", (e) => { hostSawTarget = e.target; });
            host.addEventListener("secret", () => { hostSawNonComposed += 1; });

            innerBtn.dispatchEvent(new Event("boom", { bubbles: true, composed: true }));
            innerBtn.dispatchEvent(new Event("secret", { bubbles: true, composed: false }));

            // Range extractContents / cloneContents / deleteContents
            const box = document.createElement("p");
            const a = document.createElement("i"); a.textContent = "A";
            const b = document.createElement("u"); b.textContent = "B";
            const c = document.createElement("b"); c.textContent = "C";
            box.append(a, b, c);
            const rng = document.createRange();
            rng.setStart(box, 1);
            rng.setEnd(box, 3);
            const clonedFrag = rng.cloneContents();
            const extractedFrag = rng.extractContents();

            // TreeWalker + NodeIterator
            const tw = document.createTreeWalker(clonedFrag, NodeFilter.SHOW_ELEMENT, (n) =>
                n.tagName === "B" ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP
            );
            const walked = [];
            while (tw.nextNode()) walked.push(tw.currentNode.tagName);

            const ni = document.createNodeIterator(extractedFrag, NodeFilter.SHOW_ELEMENT);
            const iterTags = [];
            let cur;
            while ((cur = ni.nextNode())) iterTags.push(cur.tagName);

            const subDoc = document.implementation.createHTMLDocument("Sub");
            const exc = new DOMException("bad", "SyntaxError");

            JSON.stringify({
                openAccessible: host.shadowRoot === openSr,
                closedHidden: closedHost.shadowRoot === null,
                retargetedToHost: hostSawTarget === host,
                hostSawNonComposed,
                boxRemaining: box.innerHTML,
                walked,
                iterTags,
                subTitle: subDoc.title,
                excOk: exc instanceof Error && exc.name === "SyntaxError"
            });
            "#,
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["openAccessible"], true);
        assert_eq!(parsed["closedHidden"], true);
        assert_eq!(parsed["retargetedToHost"], true);
        assert_eq!(parsed["hostSawNonComposed"], 0);
        assert_eq!(parsed["boxRemaining"], "<i>A</i>");
        assert_eq!(parsed["walked"], serde_json::json!(["B"]));
        assert_eq!(parsed["iterTags"], serde_json::json!(["U", "B"]));
        assert_eq!(parsed["subTitle"], "Sub");
        assert_eq!(parsed["excOk"], true);
    });
}

#[test]
fn atp_9b_6_window_history_computed_style_layout_and_message_channel() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/page?a=1#h", sink, |scope, rt| {
        let initial_epoch = rt.0.borrow().caller.navigation_epoch;
        eval_ok(
            scope,
            r#"
            const el = document.createElement("div");
            el.setAttribute("style", "display: flex; color: #ff0000; padding-top: 12px;");
            document.body.appendChild(el);
            const cs = getComputedStyle(el);
            const rect = el.getBoundingClientRect();

            history.pushState({ view: 2 }, "", "/page2?x=9#sec");

            const b64 = btoa("hello webizen");
            const decoded = atob(b64);

            const mc = new MessageChannel();
            globalThis.__winReceived = [];
            mc.port1.onmessage = (e) => globalThis.__winReceived.push(e.data.msg + ":" + e.data.buf.byteLength);
            mc.port1.start();
            const ab = new ArrayBuffer(8);
            mc.port2.postMessage({ msg: "ok", buf: ab }, [ab]);

            globalThis.__winCheck = {
                sameWin: window === self && self === globalThis,
                href: location.href,
                histLen: history.length,
                histState: history.state,
                display: cs.getPropertyValue("display"),
                color: cs.color,
                rectH: typeof rect.height,
                decoded,
                abDetached: ab.byteLength
            };
            "#,
        );
        flush_all(scope);
        let out = eval_ok(
            scope,
            "globalThis.__winCheck.received = globalThis.__winReceived; JSON.stringify(globalThis.__winCheck);",
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let after_epoch = rt.0.borrow().caller.navigation_epoch;
        assert_ne!(
            after_epoch, initial_epoch,
            "pushState must rotate navigation_epoch"
        );
        assert_eq!(parsed["sameWin"], true);
        assert_eq!(parsed["href"], "https://example.test/page2?x=9#sec");
        assert_eq!(parsed["histLen"], 2);
        assert_eq!(parsed["histState"], serde_json::json!({ "view": 2 }));
        assert_eq!(parsed["display"], "flex");
        assert_eq!(parsed["color"], "rgb(255, 0, 0)");
        assert_eq!(parsed["rectH"], "number");
        assert_eq!(parsed["decoded"], "hello webizen");
        assert_eq!(parsed["received"], serde_json::json!(["ok:8"]));
        assert_eq!(parsed["abDetached"], 0);
    });
}

#[test]
fn atp_9b_7_observers_microtask_batching_resize_and_intersection() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/obs", sink, |scope, _rt| {
        eval_ok(
            scope,
            r#"
            globalThis.__obsResults = { muts: [], resizes: 0, intersections: 0, taken: 0 };
            const target = document.createElement("div");
            target.setAttribute("data-v", "old");
            target.setAttribute("style", "width: 120px; height: 40px;");
            document.body.appendChild(target);

            const mo = new MutationObserver((records) => {
                for (const r of records) {
                    globalThis.__obsResults.muts.push({
                        type: r.type,
                        attr: r.attributeName,
                        old: r.oldValue,
                        val: r.target.getAttribute(r.attributeName)
                    });
                }
            });
            mo.observe(target, {
                attributes: true,
                attributeOldValue: true,
                attributeFilter: ["data-v"]
            });

            const ro = new ResizeObserver((entries) => {
                globalThis.__obsResults.resizes += entries.length;
            });
            ro.observe(target);

            const io = new IntersectionObserver((entries) => {
                globalThis.__obsResults.intersections += entries.length;
            });
            io.observe(target);

            target.setAttribute("data-ignore", "1");
            target.setAttribute("data-v", "new1");
            target.setAttribute("data-v", "new2");
            "#,
        );
        flush_all(scope);

        let out = eval_ok(
            scope,
            r#"
            const t2 = document.createElement("span");
            document.body.appendChild(t2);
            const mo2 = new MutationObserver(() => {});
            mo2.observe(t2, { attributes: true });
            t2.setAttribute("id", "x");
            globalThis.__obsResults.taken = mo2.takeRecords().length;
            mo2.disconnect();
            JSON.stringify(globalThis.__obsResults);
            "#,
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            parsed["muts"],
            serde_json::json!([
                { "type": "attributes", "attr": "data-v", "old": "old", "val": "new2" },
                { "type": "attributes", "attr": "data-v", "old": "new1", "val": "new2" }
            ])
        );
        assert!(parsed["resizes"].as_u64().unwrap() >= 1);
        assert!(parsed["intersections"].as_u64().unwrap() >= 1);
        assert_eq!(parsed["taken"], 1);
    });
}

#[test]
fn atp_9b_8_web_builtins_encoding_url_streams_and_structured_clone() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/builtins", sink, |scope, _rt| {
        eval_ok(
            scope,
            r#"
            const te = new TextEncoder();
            const encoded = te.encode("café");
            const intoBuf = new Uint8Array(4);
            const intoRes = te.encodeInto("café", intoBuf);

            const td1252 = new TextDecoder("windows-1252");
            const dec1252 = td1252.decode(new Uint8Array([0x80, 0xE9]));
            const tdFatal = new TextDecoder("utf-8", { fatal: true });
            let fatalThrew = false;
            try { tdFatal.decode(new Uint8Array([0xFF])); } catch (e) { fatalThrew = e instanceof TypeError; }

            const tdStream = new TextDecoder("utf-8");
            const part1 = tdStream.decode(new Uint8Array([0xF0, 0x9F]), { stream: true });
            const part2 = tdStream.decode(new Uint8Array([0x98, 0x80]));

            const u = new URL("https://example.test/a/b?x=1&y=2#frag");
            u.searchParams.set("x", "9");
            u.searchParams.append("z", "3");
            const pat = new URLPattern({ pathname: "/users/:id" });
            const patMatch = pat.exec("https://example.test/users/42");

            // Streams: Readable -> Transform -> Writable + tee()
            const chunksOut = [];
            const rs = new ReadableStream({
                start(ctrl) {
                    ctrl.enqueue("hello ");
                    ctrl.enqueue("world");
                    ctrl.close();
                }
            });
            const [b1, b2] = rs.tee();
            const ts = new TransformStream({
                transform(chunk, ctrl) { ctrl.enqueue(chunk.toUpperCase()); }
            });
            const ws = new WritableStream({
                write(chunk) { chunksOut.push(chunk); }
            });

            globalThis.__streamSummary = { b2First: null };
            b1.pipeThrough(ts).pipeTo(ws);
            b2.getReader().read().then((r) => { globalThis.__streamSummary.b2First = r.value; });

            // structuredClone: cycles, transfer detachment, fail-closed host CryptoKey rejection
            const cyclic = { name: "loop" };
            cyclic.self = cyclic;
            const ab = new ArrayBuffer(16);
            const clonedCyclic = structuredClone({ cyclic, ab }, { transfer: [ab] });

            let hostKeyErr = null;
            const fakeHostKey = { extractable: false, constructor: { name: "CryptoKey" } };
            try { structuredClone(fakeHostKey); } catch (e) { hostKeyErr = e.name; }

            globalThis.__builtinCheck = {
                encodedLen: encoded.length,
                intoRes,
                dec1252,
                fatalThrew,
                streamJoined: part1 + part2,
                urlHref: u.href,
                patUserId: patMatch.pathname.groups.id,
                chunksOut,
                cyclicOk: clonedCyclic.cyclic.self === clonedCyclic.cyclic && clonedCyclic.ab.byteLength === 16,
                abDetached: ab.byteLength === 0,
                hostKeyErr
            };
            "#,
        );
        flush_all(scope);
        let out = eval_ok(
            scope,
            r#"
            globalThis.__builtinCheck.b2First = globalThis.__streamSummary.b2First;
            JSON.stringify(globalThis.__builtinCheck);
            "#,
        );
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["encodedLen"], 5);
        assert_eq!(
            parsed["intoRes"],
            serde_json::json!({ "read": 3, "written": 3 })
        );
        assert_eq!(parsed["dec1252"], "€é");
        assert_eq!(parsed["fatalThrew"], true);
        assert_eq!(parsed["streamJoined"], "😀");
        assert_eq!(
            parsed["urlHref"],
            "https://example.test/a/b?x=9&y=2&z=3#frag"
        );
        assert_eq!(parsed["patUserId"], "42");
        assert_eq!(parsed["chunksOut"], serde_json::json!(["HELLO ", "WORLD"]));
        assert_eq!(parsed["b2First"], "hello ");
        assert_eq!(parsed["cyclicOk"], true);
        assert_eq!(parsed["abDetached"], true);
        assert_eq!(parsed["hostKeyErr"], "DataCloneError");
    });
}

#[test]
fn atp_9b_9_host_messaging_origin_gates_replies_and_epoch_cancellation() {
    // 1. Opaque/about:blank document MUST fail closed without hitting host sink.
    let sink_opaque = Rc::new(RefCell::new(MockHostSink::default()));
    let sink_opaque_dyn: Rc<RefCell<dyn HostDispatchSink>> = sink_opaque.clone();
    with_test_realm("about:blank", sink_opaque_dyn, |scope, rt| {
        assert!(rt.0.borrow().validate_host_messaging().is_err());
        let bad_url = url::Url::parse("about:blank").unwrap();
        assert!(validate_host_document_origin(&bad_url.origin(), &bad_url).is_err());
        eval_ok(
            scope,
            r#"
            globalThis.__opaqueErr = null;
            navigator.host.request("sys", "ping").catch((e) => { globalThis.__opaqueErr = e; });
            "#,
        );
        flush_all(scope);
        let err = eval_ok(scope, "globalThis.__opaqueErr");
        assert_eq!(err, "document is not eligible for host messaging");
        assert!(sink_opaque.borrow().submitted.is_empty());
    });

    // 2. Valid HTTPS origin: payload cap, Busy rejection, host reply resolution, pushState cancellation.
    let sink = Rc::new(RefCell::new(MockHostSink::default()));
    let sink_dyn: Rc<RefCell<dyn HostDispatchSink>> = sink.clone();
    with_test_realm("https://example.test/app", sink_dyn, |scope, rt| {
        eval_ok(
            scope,
            r#"
            globalThis.__hm = { tooLarge: null, badChan: null, busy: null, okReply: null, choraReply: null, cancelled: null };
            const big = "x".repeat(16 * 1024 + 1);
            navigator.host.request("sys", big).catch((e) => { globalThis.__hm.tooLarge = e; });
            navigator.chora.request("", "hi").catch((e) => { globalThis.__hm.badChan = e; });
            navigator.host.request("sys", "ok-pending").then((r) => { globalThis.__hm.okReply = r; });
            navigator.chora.request("chan.a", "chora-pending").then((r) => { globalThis.__hm.choraReply = r; });
            "#,
        );
        flush_all(scope);

        // Deliver replies for the 2 queued requests
        {
            let mut s = sink.borrow_mut();
            assert_eq!(s.submitted.len(), 2);
            let nonces: Vec<Nonce> = s.pending_queue.keys().copied().collect();
            s.pending_queue.clear();
            s.ready_replies
                .push((nonces[0], Ok("host-pong".to_string())));
            s.ready_replies
                .push((nonces[1], Ok("chora-pong".to_string())));
            s.busy = true;
        }
        flush_all(scope);

        // Busy submission rejected; enqueue a non-busy pending request then pushState to cancel it.
        eval_ok(
            scope,
            r#"
            navigator.host.request("sys", "while-busy").catch((e) => { globalThis.__hm.busy = e; });
            "#,
        );
        sink.borrow_mut().busy = false;
        eval_ok(
            scope,
            r#"
            navigator.host.request("sys", "will-cancel").catch((e) => { globalThis.__hm.cancelled = e; });
            "#,
        );
        flush_all(scope);

        let stale_err = ReplyError::Cancelled;
        let _ = stale_err;
        // history.pushState rotates epoch and notifies sink -> cancels remaining pending promise.
        eval_ok(scope, r#"history.pushState({}, "", "/nav2");"#);
        reject_cancelled_promises(scope, Vec::new());
        // Verify pending promise settled from pushState directly
        let _ = rt;
        flush_all(scope);

        let out = eval_ok(scope, "JSON.stringify(globalThis.__hm)");
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["tooLarge"], "host message exceeds its size limit");
        assert_eq!(parsed["badChan"], "host denied the message");
        assert_eq!(parsed["okReply"], "host-pong");
        assert_eq!(parsed["choraReply"], "chora-pong");
        assert_eq!(parsed["busy"], "too many pending host messages");
        assert_eq!(parsed["cancelled"], "message route was cancelled");
        assert_eq!(
            sink.borrow().epoch_changes,
            vec!["https://example.test/nav2"]
        );
    });
}

#[test]
fn spa_document_element_listener_cycle_gc_zero_leak() {
    let sink = Rc::new(RefCell::new(NullHostDispatchSink));
    with_test_realm("https://example.test/gc", sink, |scope, rt| {
        let counters = rt.0.borrow().lifecycle_counters.clone();
        eval_ok(
            scope,
            r#"
            function spawnChurn(count) {
                for (let i = 0; i < count; i++) {
                    const div = document.createElement("div");
                    const span = document.createElement("span");
                    div.appendChild(span);
                    document.body.appendChild(div);
                    const payload = { doc: document, hostDiv: div, seq: i };
                    span.addEventListener("click", (e) => {
                        if (e.target === payload.hostDiv) {
                            payload.doc.title = String(payload.seq);
                        }
                    });
                    span.dispatchEvent(new CustomEvent("click", { bubbles: true, detail: payload }));
                    document.body.removeChild(div);
                }
            }
            spawnChurn(150);
            gc();
            gc();
            "#,
        );
        scope.perform_microtask_checkpoint();
        // Run churn once to settle baseline, then verify a second identical churn leaks 0 wrappers.
        let spawned_before = counters.spawned_count.load(Ordering::SeqCst);
        let dropped_before = counters.drop_calls.load(Ordering::SeqCst);
        eval_ok(scope, "spawnChurn(150); gc(); gc();");
        scope.perform_microtask_checkpoint();

        let spawned_after = counters.spawned_count.load(Ordering::SeqCst);
        let dropped_after = counters.drop_calls.load(Ordering::SeqCst);
        let spawned_delta = spawned_after - spawned_before;
        let dropped_delta = dropped_after - dropped_before;
        assert!(
            spawned_delta >= 450,
            "expected >=450 churned wrappers, got {spawned_delta}"
        );
        assert_eq!(
            dropped_delta, spawned_delta,
            "detached Document -> Element -> EventListener -> Document cycles must collect cleanly (spawned={spawned_delta}, dropped={dropped_delta}, before_dropped={dropped_before}, before_spawned={spawned_before})"
        );
    });
}
