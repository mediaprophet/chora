//! Clean-room pure-Rust/V8 Web Platform Tests (WPT) `testharness.js` runner (`ATP-9C-8`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use browser_abi::ipc::{CallerContext, RouteStamp};
use host_capabilities::messaging::{HostMessagingEligibility, validate_host_messaging_eligibility};
use serde::Deserialize;
use url::Url;

use crate::bridge::{
    HostDispatchSink, NullHostDispatchSink, RealmRuntime, RealmRuntimeHandle, ScheduledTaskKind,
    TemplateRegistry,
};
use crate::graphics_host::runtime::v8_str;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct WptSubtestResult {
    pub name: String,
    pub status: u16,
    pub message: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WptRunReport {
    pub path: String,
    pub harness_status: u16,
    pub harness_message: Option<String>,
    pub subtests: Vec<WptSubtestResult>,
    pub passed: usize,
    pub failed: usize,
}

impl WptRunReport {
    pub fn all_passed(&self) -> bool {
        self.harness_status == 0 && self.failed == 0 && !self.subtests.is_empty()
    }
}

pub struct WptRunConfig {
    pub wpt_root: PathBuf,
    pub origin: String,
    pub doc_url: String,
    pub private_browsing: bool,
    pub sink: Rc<RefCell<dyn HostDispatchSink>>,
    pub max_ticks: usize,
}

impl WptRunConfig {
    pub fn with_defaults(wpt_root: PathBuf) -> Self {
        Self {
            wpt_root,
            origin: "https://web-platform.test:8443".to_string(),
            doc_url: "https://web-platform.test:8443/".to_string(),
            private_browsing: false,
            sink: Rc::new(RefCell::new(NullHostDispatchSink)),
            max_ticks: 512,
        }
    }
}

#[derive(Clone, Default)]
struct WptSlot(Rc<RefCell<Option<WptRunReport>>>);

#[derive(Deserialize)]
struct RawReportPayload {
    harness_status: u16,
    harness_message: Option<String>,
    subtests: Vec<WptSubtestResult>,
}

fn ensure_v8_once() {
    static V8_INIT: std::sync::Once = std::sync::Once::new();
    V8_INIT.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

fn wpt_complete_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let json = args.get(0).to_rust_string_lossy(scope);
    let Ok(parsed) = serde_json::from_str::<RawReportPayload>(&json) else {
        return;
    };
    let passed = parsed.subtests.iter().filter(|s| s.status == 0).count();
    let failed = parsed.subtests.iter().filter(|s| s.status != 0).count();
    if let Some(slot) = scope.get_slot::<WptSlot>().cloned() {
        *slot.0.borrow_mut() = Some(WptRunReport {
            path: String::new(),
            harness_status: parsed.harness_status,
            harness_message: parsed.harness_message,
            subtests: parsed.subtests,
            passed,
            failed,
        });
    }
}

fn wpt_srcdoc_chora_request_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let _channel = args.get(0).to_rust_string_lossy(scope);
    let _payload = args.get(1).to_rust_string_lossy(scope);
    let origin = RealmRuntimeHandle::from_isolate(scope)
        .map(|rt| rt.0.borrow().caller.origin.clone())
        .unwrap_or_else(|| "https://localhost".to_string());
    let elig = HostMessagingEligibility {
        is_top_level: false,
        is_window: true,
        is_fully_active: true,
        sandboxing_flags_empty: true,
        url_scheme: "about".to_string(),
        origin_scheme: "about".to_string(),
        script_reported_origin: "null".to_string(),
        authoritative_origin: origin,
    };
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    match validate_host_messaging_eligibility(&elig) {
        Ok(()) => {
            let empty = v8_str(scope, "");
            resolver.resolve(scope, empty.into());
        }
        Err(err) => {
            let msg = v8_str(scope, err.canonical_message());
            resolver.reject(scope, msg.into());
        }
    }
    rv.set(resolver.get_promise(scope).into());
}

fn resolve_script_path(wpt_root: &Path, test_dir: &Path, src: &str) -> PathBuf {
    let clean = src.split('?').next().unwrap_or(src);
    if let Some(stripped) = clean.strip_prefix('/') {
        wpt_root.join(stripped.replace('/', std::path::MAIN_SEPARATOR_STR))
    } else {
        test_dir.join(clean.replace('/', std::path::MAIN_SEPARATOR_STR))
    }
}

fn extract_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let lower = attrs.to_ascii_lowercase();
    let needle = format!("{name}=");
    let idx = lower.find(&needle)?;
    let rest = &attrs[idx + needle.len()..];
    let trimmed = rest.trim_start();
    if let Some(q) = trimmed.strip_prefix('"') {
        q.split('"').next()
    } else if let Some(q) = trimmed.strip_prefix('\'') {
        q.split('\'').next()
    } else {
        trimmed.split_whitespace().next()
    }
}

enum HtmlScriptUnit {
    External(PathBuf),
    Inline(String),
}

fn parse_html_scripts(html: &str, wpt_root: &Path, test_dir: &Path) -> Vec<HtmlScriptUnit> {
    let mut out = Vec::new();
    let lower = html.to_ascii_lowercase();
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find("<script") {
        let tag_start = cursor + rel_start;
        let Some(rel_gt) = lower[tag_start..].find('>') else {
            break;
        };
        let attrs_start = tag_start + "<script".len();
        let attrs_end = tag_start + rel_gt;
        let attrs = &html[attrs_start..attrs_end];
        let body_start = attrs_end + 1;
        let Some(rel_close) = lower[body_start..].find("</script>") else {
            break;
        };
        let body_end = body_start + rel_close;
        if let Some(src) = extract_attr(attrs, "src") {
            let clean = src.split('?').next().unwrap_or(src);
            if clean != "/resources/testharness.js" && clean != "/resources/testharnessreport.js" {
                out.push(HtmlScriptUnit::External(resolve_script_path(
                    wpt_root, test_dir, src,
                )));
            }
        } else {
            let body = html[body_start..body_end].trim();
            if !body.is_empty() {
                out.push(HtmlScriptUnit::Inline(body.to_string()));
            }
        }
        cursor = body_end + "</script>".len();
    }
    out
}

fn parse_js_meta_scripts(js: &str, wpt_root: &Path, test_dir: &Path) -> Vec<PathBuf> {
    let mut deps = Vec::new();
    for line in js.lines().take(32) {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("// META:") {
            let meta = rest.trim();
            if let Some(script_src) = meta.strip_prefix("script=") {
                deps.push(resolve_script_path(wpt_root, test_dir, script_src.trim()));
            }
        }
    }
    deps
}

fn eval_js_piece(
    scope: &mut v8::PinScope<'_, '_>,
    label: &str,
    code_str: &str,
) -> Result<(), String> {
    v8::tc_scope!(let try_catch, scope);
    let source = v8_str(try_catch, code_str);
    let name = v8_str(try_catch, label);
    let origin = v8::ScriptOrigin::new(
        try_catch,
        name.into(),
        0,
        0,
        false,
        0,
        None,
        false,
        false,
        false,
        None,
    );
    let Some(script) = v8::Script::compile(try_catch, source, Some(&origin)) else {
        let msg = try_catch
            .exception()
            .map(|e| e.to_rust_string_lossy(try_catch))
            .unwrap_or_else(|| "Syntax error".to_string());
        return Err(format!("Compile error in {label}: {msg}"));
    };
    if script.run(try_catch).is_none() {
        let msg = try_catch
            .exception()
            .map(|e| e.to_rust_string_lossy(try_catch))
            .unwrap_or_else(|| "Runtime exception".to_string());
        return Err(format!("Runtime error in {label}: {msg}"));
    }
    Ok(())
}

fn pump_event_loop_until_report(
    scope: &mut v8::PinScope<'_, '_>,
    slot: &WptSlot,
    max_ticks: usize,
) {
    let mut reschedules: BTreeMap<u64, Instant> = BTreeMap::new();
    for _ in 0..max_ticks {
        scope.perform_microtask_checkpoint();
        crate::core_dom::host_messaging::flush_host_messaging_replies(scope);

        if slot.0.borrow().is_some() {
            break;
        }

        // Drain any due timers/animation-frames from RealmRuntime.
        let due_tasks = if let Some(rt_handle) = RealmRuntimeHandle::from_isolate(scope) {
            let now = Instant::now();
            let mut rt = rt_handle.0.borrow_mut();
            let mut ready = Vec::new();
            let mut deferred = std::collections::VecDeque::new();
            while let Some(task) = rt.pending_timers.pop_front() {
                if task.cancelled || task.epoch_generation != rt.epoch_generation {
                    continue;
                }
                if task.due_at <= now || task.kind == ScheduledTaskKind::Microtask {
                    ready.push(task);
                } else {
                    if task.kind == ScheduledTaskKind::Interval {
                        reschedules.insert(task.id, task.due_at);
                    }
                    deferred.push_back(task);
                }
            }
            rt.pending_timers = deferred;
            ready
        } else {
            Vec::new()
        };

        if !due_tasks.is_empty() {
            let recv = v8::undefined(scope);
            for task in due_tasks {
                let f = v8::Local::new(scope, &task.callback);
                let argv: Vec<v8::Local<v8::Value>> =
                    task.args.iter().map(|g| v8::Local::new(scope, g)).collect();
                let _ = f.call(scope, recv.into(), &argv);
                if task.kind == ScheduledTaskKind::Interval
                    && let Some(rt_handle) = RealmRuntimeHandle::from_isolate(scope)
                {
                    let mut rescheduled = task;
                    rescheduled.due_at =
                        Instant::now() + Duration::from_millis(rescheduled.interval_ms.max(1));
                    rt_handle
                        .0
                        .borrow_mut()
                        .pending_timers
                        .push_back(rescheduled);
                }
            }
            continue;
        }

        let has_timers = RealmRuntimeHandle::from_isolate(scope)
            .is_some_and(|rt| !rt.0.borrow().pending_timers.is_empty());
        if has_timers {
            std::thread::sleep(Duration::from_millis(2));
        } else {
            // Drain any remaining microtasks once more; if still done, finish waiting.
            scope.perform_microtask_checkpoint();
            if slot.0.borrow().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn execute_wpt_units(
    label: &str,
    units: &[HtmlScriptUnit],
    is_html: bool,
    config: &WptRunConfig,
) -> Result<WptRunReport, String> {
    ensure_v8_once();
    let testharness_path = config.wpt_root.join("resources").join("testharness.js");
    let testharness_js = std::fs::read_to_string(&testharness_path)
        .map_err(|e| format!("Failed to read {}: {e}", testharness_path.display()))?;

    let report_slot = WptSlot(Rc::new(RefCell::new(None)));

    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    let caller = CallerContext {
        engine_instance: [9; 16],
        webview: "wpt-webview".to_string(),
        pipeline: "wpt-pipeline".to_string(),
        navigation_epoch: [9; 16],
        origin: config.origin.clone(),
        private_browsing: config.private_browsing,
    };
    let doc_url = Url::parse(&config.doc_url).map_err(|e| format!("Invalid doc_url: {e}"))?;
    let stamp = RouteStamp {
        session: [9; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let runtime = Rc::new(RefCell::new(RealmRuntime::new(
        caller,
        doc_url,
        stamp,
        config.sink.clone(),
    )));
    isolate.set_slot(RealmRuntimeHandle(runtime));
    isolate.set_slot(WptSlot(report_slot.0.clone()));

    {
        v8::scope!(let handle_scope, &mut isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let mut scope = v8::ContextScope::new(handle_scope, context);
        let global = context.global(&scope);
        let mut reg = TemplateRegistry::default();
        crate::install_core_dom_bindings(&mut scope, global, &mut reg);
        crate::install_graphics_host_bindings(&mut scope, global, &mut reg);

        if let Some(cb) = v8::Function::new(&mut scope, wpt_complete_cb) {
            let k = v8_str(&mut scope, "__wpt_on_complete");
            global.set(&scope, k.into(), cb.into());
        }
        if let Some(cb) = v8::Function::new(&mut scope, wpt_srcdoc_chora_request_cb) {
            let k = v8_str(&mut scope, "__wpt_srcdoc_chora_request");
            global.set(&scope, k.into(), cb.into());
        }

        // Install WindowTestEnvironment globals expected by `testharness.js`
        eval_js_piece(
            &mut scope,
            "testharness-pre-env.js",
            r#"
            if (typeof globalThis.self === "undefined") {
                globalThis.self = globalThis;
            }
            if (typeof globalThis.parent === "undefined") {
                globalThis.parent = globalThis.self;
            }
            if (typeof globalThis.top === "undefined") {
                globalThis.top = globalThis.self;
            }
            if (typeof globalThis.self.parent === "undefined") {
                globalThis.self.parent = globalThis.self;
            }
            if (typeof globalThis.self.top === "undefined") {
                globalThis.self.top = globalThis.self;
            }
            if (typeof globalThis.window === "object" && globalThis.window) {
                if (typeof globalThis.window.parent === "undefined") {
                    globalThis.window.parent = globalThis.window;
                }
                if (typeof globalThis.window.top === "undefined") {
                    globalThis.window.top = globalThis.window;
                }
            }
            if (typeof globalThis.location === "undefined") {
                globalThis.location = { href: "https://web-platform.test:8443/", origin: "https://web-platform.test:8443", protocol: "https:" };
            }
            "#,
        )?;

        // Install testharness.js + completion bridge + safe iframe srcdoc child-context shim.
        eval_js_piece(&mut scope, "testharness.js", &testharness_js)?;
        eval_js_piece(
            &mut scope,
            "testharnessreport-shim.js",
            r#"
            if (typeof globalThis.location === "undefined") {
                globalThis.location = { href: "https://web-platform.test:8443/", origin: "https://web-platform.test:8443", protocol: "https:" };
            }
            if (typeof setup === "function") {
                setup({ output: false });
            }
            add_completion_callback(function(tests, status) {
                try {
                    const out = {
                        harness_status: status ? status.status : 0,
                        harness_message: status && status.message ? String(status.message) : null,
                        subtests: (tests || []).map(function(t) {
                            return {
                                name: String(t.name || ""),
                                status: Number(t.status || 0),
                                message: t.message ? String(t.message) : null
                            };
                        })
                    };
                    __wpt_on_complete(JSON.stringify(out));
                } catch (e) {
                    __wpt_on_complete(JSON.stringify({ harness_status: 1, harness_message: String(e), subtests: [] }));
                }
            });
            "#,
        )?;

        if is_html {
            // Ensure `document.body` and `<iframe srcdoc>` child context semantics exist for `.html` WPT tests.
            eval_js_piece(
                &mut scope,
                "wpt-html-dom-shim.js",
                r#"
                if (typeof Element !== "undefined" && Element.prototype && !Element.prototype.insertAdjacentText) {
                    Element.prototype.insertAdjacentText = function() {};
                }
                if (typeof document !== "undefined" && document && typeof document.createElement === "function") {
                    if (!document.body && document.documentElement) {
                        const b = document.createElement("body");
                        document.documentElement.append(b);
                    }
                    if (typeof Element !== "undefined" && Element.prototype && typeof Element.prototype.append === "function") {
                        const origProtoAppend = Element.prototype.append;
                        Element.prototype.append = function(...nodes) {
                            const r = origProtoAppend.apply(this, nodes);
                            for (const n of nodes) {
                                if (n && n.__wpt_on_append) n.__wpt_on_append();
                            }
                            return r;
                        };
                    }
                    const origCreate = document.createElement.bind(document);
                    document.createElement = function(tag) {
                        const el = origCreate(tag);
                        if (String(tag).toLowerCase() === "iframe" && !("contentWindow" in el)) {
                            el.srcdoc = "";
                            el.onload = null;
                            el.contentWindow = {
                                navigator: {
                                    chora: {
                                        request: function(ch, payload) {
                                            return __wpt_srcdoc_chora_request(ch, payload);
                                        }
                                    },
                                    host: {
                                        request: function(ch, payload) {
                                            return __wpt_srcdoc_chora_request(ch, payload);
                                        }
                                    }
                                }
                            };
                            el.__wpt_on_append = () => {
                                queueMicrotask(() => {
                                    if (typeof el.onload === "function") el.onload(new Event("load"));
                                });
                            };
                        }
                        return el;
                    };
                }
                "#,
            )?;
        }

        for (idx, unit) in units.iter().enumerate() {
            match unit {
                HtmlScriptUnit::External(p) => {
                    let text = std::fs::read_to_string(p)
                        .map_err(|e| format!("Failed to read dependency {}: {e}", p.display()))?;
                    eval_js_piece(&mut scope, &p.to_string_lossy(), &text)?;
                }
                HtmlScriptUnit::Inline(code) => {
                    eval_js_piece(&mut scope, &format!("{label}#script{idx}"), code)?;
                }
            }
        }

        if is_html {
            let _ = eval_js_piece(
                &mut scope,
                "wpt-dispatch-load",
                "if (typeof dispatchEvent === 'function') dispatchEvent(new Event('load')); if (typeof window === 'object' && window && typeof window.dispatchEvent === 'function' && window !== globalThis) window.dispatchEvent(new Event('load'));",
            );
        } else {
            let _ = eval_js_piece(
                &mut scope,
                "wpt-dispatch-load",
                "if (typeof dispatchEvent === 'function') dispatchEvent(new Event('load')); else if (typeof done === 'function') done();",
            );
        }

        pump_event_loop_until_report(&mut scope, &report_slot, config.max_ticks);

        // If the test didn't trigger explicit `done()`, invoke `done()` fallback if available.
        if report_slot.0.borrow().is_none() {
            let _ = eval_js_piece(
                &mut scope,
                "wpt-done-fallback",
                "if (typeof done === 'function') done();",
            );
            pump_event_loop_until_report(&mut scope, &report_slot, 64);
        }
    }

    let mut report = report_slot.0.borrow_mut().take().ok_or_else(|| {
        format!("WPT runner timed out waiting for completion callback on {label}")
    })?;
    report.path = label.to_string();
    Ok(report)
}

pub fn run_wpt_file(path: &Path, config: &WptRunConfig) -> Result<WptRunReport, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read WPT file {}: {e}", path.display()))?;
    let test_dir = path.parent().unwrap_or(&config.wpt_root);
    let is_html = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"));

    let units = if is_html {
        parse_html_scripts(&text, &config.wpt_root, test_dir)
    } else {
        let mut units: Vec<HtmlScriptUnit> =
            parse_js_meta_scripts(&text, &config.wpt_root, test_dir)
                .into_iter()
                .map(HtmlScriptUnit::External)
                .collect();
        units.push(HtmlScriptUnit::Inline(text));
        units
    };

    execute_wpt_units(&path.to_string_lossy(), &units, is_html, config)
}

pub fn run_wpt_inline_js(
    name: &str,
    js: &str,
    config: &WptRunConfig,
) -> Result<WptRunReport, String> {
    let units = vec![HtmlScriptUnit::Inline(js.to_string())];
    execute_wpt_units(name, &units, false, config)
}
