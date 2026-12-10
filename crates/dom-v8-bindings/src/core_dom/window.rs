//! W3C HTML `Window`, `Location`, `History`, `Navigator`, `Performance`, `console`,
//! `CSSStyleDeclaration` (`getComputedStyle` over `css-cascade`), `atob`/`btoa`, Timers,
//! `MessageChannel`, and `MessagePort` (`ATP-9B-6`).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use browser_abi::dom::{DomMutationSink, NodeId};
use browser_abi::ipc::Nonce;
use browser_abi::style::{DisplayMode, LengthPercentageAuto, OverflowMode, PositionMode};

use crate::bridge::{ScheduledTask, ScheduledTaskKind, TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    DomWrapperKind, get_obj_prop, get_private_bool, get_private_str, get_private_u32,
    get_private_u64, get_private_val, get_runtime, illegal_constructor_callback, next_object_id,
    set_obj_prop, set_private_bool, set_private_str, set_private_u32, set_private_val,
    set_proto_accessor, set_proto_accessor_rw, set_proto_method, stamp_wrapper,
    take_core_lifecycle, throw_dom_exception, throw_type_error, to_rust_string, unwrap_element_id,
    v8_str,
};
use crate::core_dom::dom_tree::get_or_create_node_wrapper;
use crate::core_dom::event_target::{create_event_instance, dispatch_event_on_target};
use crate::core_webidl;

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    // Window : EventTarget
    let win_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    win_tmpl.set_class_name(v8_str(scope, "Window"));
    reg.register(scope, "Window", win_tmpl);

    // Location
    let loc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    loc_tmpl.set_class_name(v8_str(scope, "Location"));
    let loc_proto = loc_tmpl.prototype_template(scope);
    set_proto_accessor_rw(scope, loc_proto, "href", loc_get_href, loc_set_href);
    set_proto_accessor(scope, loc_proto, "origin", loc_get_origin);
    set_proto_accessor_rw(
        scope,
        loc_proto,
        "protocol",
        loc_get_protocol,
        loc_set_protocol,
    );
    set_proto_accessor_rw(scope, loc_proto, "host", loc_get_host, loc_set_host);
    set_proto_accessor_rw(
        scope,
        loc_proto,
        "hostname",
        loc_get_hostname,
        loc_set_hostname,
    );
    set_proto_accessor_rw(scope, loc_proto, "port", loc_get_port, loc_set_port);
    set_proto_accessor_rw(
        scope,
        loc_proto,
        "pathname",
        loc_get_pathname,
        loc_set_pathname,
    );
    set_proto_accessor_rw(scope, loc_proto, "search", loc_get_search, loc_set_search);
    set_proto_accessor_rw(scope, loc_proto, "hash", loc_get_hash, loc_set_hash);
    set_proto_method(scope, loc_proto, "assign", loc_assign);
    set_proto_method(scope, loc_proto, "replace", loc_replace);
    set_proto_method(scope, loc_proto, "reload", loc_reload);
    set_proto_method(scope, loc_proto, "toString", loc_get_href);
    reg.register(scope, "Location", loc_tmpl);

    // History
    let hist_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    hist_tmpl.set_class_name(v8_str(scope, "History"));
    let hist_proto = hist_tmpl.prototype_template(scope);
    set_proto_accessor(scope, hist_proto, "length", hist_get_length);
    set_proto_accessor_rw(
        scope,
        hist_proto,
        "scrollRestoration",
        hist_get_scroll_restoration,
        hist_set_scroll_restoration,
    );
    set_proto_accessor(scope, hist_proto, "state", hist_get_state);
    set_proto_method(scope, hist_proto, "go", hist_go);
    set_proto_method(scope, hist_proto, "back", hist_back);
    set_proto_method(scope, hist_proto, "forward", hist_forward);
    set_proto_method(scope, hist_proto, "pushState", hist_push_state);
    set_proto_method(scope, hist_proto, "replaceState", hist_replace_state);
    reg.register(scope, "History", hist_tmpl);

    // Navigator (host/chora attached by host_messaging.rs)
    let nav_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    nav_tmpl.set_class_name(v8_str(scope, "Navigator"));
    let nav_proto = nav_tmpl.prototype_template(scope);
    set_proto_accessor(scope, nav_proto, "userAgent", nav_get_user_agent);
    set_proto_accessor(scope, nav_proto, "language", nav_get_language);
    set_proto_accessor(scope, nav_proto, "onLine", nav_get_online);
    set_proto_accessor(
        scope,
        nav_proto,
        "hardwareConcurrency",
        nav_get_hw_concurrency,
    );
    reg.register(scope, "Navigator", nav_tmpl);

    // Performance : EventTarget
    let perf_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    perf_tmpl.set_class_name(v8_str(scope, "Performance"));
    let perf_proto = perf_tmpl.prototype_template(scope);
    set_proto_method(scope, perf_proto, "now", perf_now);
    set_proto_accessor(scope, perf_proto, "timeOrigin", perf_time_origin);
    reg.register(scope, "Performance", perf_tmpl);

    // CSSStyleDeclaration
    let css_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    css_tmpl.set_class_name(v8_str(scope, "CSSStyleDeclaration"));
    css_tmpl
        .instance_template(scope)
        .set_named_property_handler(
            v8::NamedPropertyHandlerConfiguration::new()
                .getter(css_named_getter)
                .setter(css_named_setter),
        );
    let css_proto = css_tmpl.prototype_template(scope);
    set_proto_accessor_rw(
        scope,
        css_proto,
        "cssText",
        css_get_css_text,
        css_set_css_text,
    );
    set_proto_accessor(scope, css_proto, "length", css_get_length);
    set_proto_method(scope, css_proto, "item", css_item);
    set_proto_method(scope, css_proto, "getPropertyValue", css_get_property_value);
    set_proto_method(scope, css_proto, "setProperty", css_set_property);
    set_proto_method(scope, css_proto, "removeProperty", css_remove_property);
    reg.register(scope, "CSSStyleDeclaration", css_tmpl);

    // MessagePort : EventTarget
    let mp_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    mp_tmpl.set_class_name(v8_str(scope, "MessagePort"));
    let mp_proto = mp_tmpl.prototype_template(scope);
    set_proto_method(scope, mp_proto, "postMessage", mp_post_message);
    set_proto_method(scope, mp_proto, "start", mp_start);
    set_proto_method(scope, mp_proto, "close", mp_close);
    set_proto_accessor_rw(
        scope,
        mp_proto,
        "onmessage",
        mp_get_onmessage,
        mp_set_onmessage,
    );
    reg.register(scope, "MessagePort", mp_tmpl);

    // MessageChannel
    let mc_tmpl = v8::FunctionTemplate::new(scope, message_channel_constructor_callback);
    mc_tmpl.set_class_name(v8_str(scope, "MessageChannel"));
    let mc_proto = mc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, mc_proto, "port1", mc_get_port1);
    set_proto_accessor(scope, mc_proto, "port2", mc_get_port2);
    reg.register(scope, "MessageChannel", mc_tmpl);
}

pub fn wire_inheritance(scope: &mut v8::PinScope<'_, '_>, reg: &TemplateRegistry) {
    reg.inherit(scope, "Window", "EventTarget");
    reg.inherit(scope, "Performance", "EventTarget");
    reg.inherit(scope, "MessagePort", "EventTarget");
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "Window",
        "Location",
        "History",
        "Navigator",
        "Performance",
        "CSSStyleDeclaration",
        "MessagePort",
        "MessageChannel",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }

    // Mark global as Window EventTarget and install window === self === globalThis.
    set_private_bool(scope, global, "__is_window_global__", true);
    crate::core_dom::common::set_private_u64(scope, global, "__core_dom_id__", 1);
    set_obj_prop(scope, global, "window", global.into());
    set_obj_prop(scope, global, "self", global.into());

    // Attach EventTarget methods directly on global so window.addEventListener(...) works
    // even when Context::new used default global ObjectTemplate.
    if let Some(et_tmpl) = reg.get(scope, "EventTarget")
        && let Some(et_fn) = et_tmpl.get_function(scope)
    {
        let pk = v8_str(scope, "prototype");
        if let Some(proto_v) = et_fn.get(scope, pk.into())
            && let Ok(proto) = v8::Local::<v8::Object>::try_from(proto_v)
        {
            for m in ["addEventListener", "removeEventListener", "dispatchEvent"] {
                if let Some(mv) = get_obj_prop(scope, proto, m) {
                    set_obj_prop(scope, global, m, mv);
                }
            }
        }
    }

    // document
    if let Some(rt) = get_runtime(scope) {
        let root_id = {
            let mut r = rt.0.borrow_mut();
            let root_id = r.dom.root_node_id();
            if r.dom.document_element().is_none() {
                let html = r.dom.create_element("html", None);
                let head = r.dom.create_element("head", None);
                let body = r.dom.create_element("body", None);
                let _ = r.dom.append_child(root_id, html);
                let _ = r.dom.append_child(html, head);
                let _ = r.dom.append_child(html, body);
                let _ = r.dom.flush_mutations();
            }
            root_id
        };
        if let Some(doc_obj) = get_or_create_node_wrapper(scope, root_id) {
            set_obj_prop(scope, global, "document", doc_obj.into());
        }
    }

    // location
    if let Some(loc_obj) = create_location_object(scope, reg) {
        set_obj_prop(scope, global, "location", loc_obj.into());
    }

    // history
    if let Some(hist_obj) = create_history_object(scope, reg) {
        set_obj_prop(scope, global, "history", hist_obj.into());
    }

    // navigator
    if let Some(nav_obj) = create_navigator_object(scope, reg) {
        set_obj_prop(scope, global, "navigator", nav_obj.into());
    }

    // performance
    if let Some(perf_obj) = create_performance_object(scope, reg) {
        set_obj_prop(scope, global, "performance", perf_obj.into());
    }

    // console
    let console_obj = create_console_object(scope);
    set_obj_prop(scope, global, "console", console_obj.into());

    // origin & isSecureContext
    let (origin_str, is_secure) = get_runtime(scope)
        .map(|rt| {
            let r = rt.0.borrow();
            let orig = r.document_url.origin().ascii_serialization();
            let sec = matches!(r.document_url.scheme(), "https" | "wss")
                || r.document_url.host_str() == Some("localhost")
                || r.document_url.host_str() == Some("127.0.0.1");
            (orig, sec)
        })
        .unwrap_or_else(|| ("null".to_string(), false));
    let orig_v = v8_str(scope, &origin_str).into();
    let sec_v = v8::Boolean::new(scope, is_secure).into();
    set_obj_prop(scope, global, "origin", orig_v);
    set_obj_prop(scope, global, "isSecureContext", sec_v);

    // Window global methods
    install_global_fn(scope, global, "getComputedStyle", win_get_computed_style);
    install_global_fn(scope, global, "btoa", win_btoa);
    install_global_fn(scope, global, "atob", win_atob);
    install_global_fn(scope, global, "setTimeout", win_set_timeout);
    install_global_fn(scope, global, "clearTimeout", win_clear_timer);
    install_global_fn(scope, global, "setInterval", win_set_interval);
    install_global_fn(scope, global, "clearInterval", win_clear_timer);
    install_global_fn(scope, global, "queueMicrotask", win_queue_microtask);
    install_global_fn(
        scope,
        global,
        "requestAnimationFrame",
        win_request_animation_frame,
    );
    install_global_fn(scope, global, "cancelAnimationFrame", win_clear_timer);
}

fn install_global_fn(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    name: &str,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let fn_v = v8::FunctionTemplate::new(scope, cb)
        .get_function(scope)
        .expect("window global function");
    set_obj_prop(scope, global, name, fn_v.into());
}

// --- Location ---

fn create_location_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "Location")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::LocationState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::LOCATION_GC_TAG }, core_webidl::LocationWrapper>(
        scope,
        obj,
        core_webidl::LocationWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    Some(obj)
}

fn loc_update_url(scope: &mut v8::PinScope<'_, '_>, new_url: url::Url) {
    if let Some(rt) = get_runtime(scope) {
        let mut r = rt.0.borrow_mut();
        let next_epoch = next_epoch_nonce(r.epoch_generation + 1);
        let cancelled = r.rotate_navigation_epoch(next_epoch, Some(new_url));
        drop(r);
        crate::core_dom::host_messaging::reject_cancelled_promises(scope, cancelled);
    }
}

fn loc_get_href(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .map(|rt| rt.0.borrow().document_url.to_string())
        .unwrap_or_else(|| "about:blank".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_href(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let parsed =
        rt.0.borrow()
            .document_url
            .join(&raw)
            .or_else(|_| url::Url::parse(&raw));
    match parsed {
        Ok(u) => loc_update_url(scope, u),
        Err(e) => throw_dom_exception(scope, "SyntaxError", &format!("Invalid URL '{raw}': {e}")),
    }
}

fn loc_get_origin(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .map(|rt| rt.0.borrow().document_url.origin().ascii_serialization())
        .unwrap_or_else(|| "null".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn loc_get_protocol(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .map(|rt| format!("{}:", rt.0.borrow().document_url.scheme()))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_protocol(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let scheme = raw.trim_end_matches(':');
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        if u.set_scheme(scheme).is_ok() {
            loc_update_url(scope, u);
        }
    }
}

fn loc_get_host(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .map(|rt| {
            let r = rt.0.borrow();
            let host = r.document_url.host_str().unwrap_or("");
            match r.document_url.port() {
                Some(p) => format!("{host}:{p}"),
                None => host.to_string(),
            }
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_host(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        let (h, p) = match raw.split_once(':') {
            Some((h, p)) => (h, p.parse::<u16>().ok()),
            None => (raw.as_str(), None),
        };
        if u.set_host(Some(h)).is_ok() {
            let _ = u.set_port(p);
            loc_update_url(scope, u);
        }
    }
}

fn loc_get_hostname(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .and_then(|rt| rt.0.borrow().document_url.host_str().map(str::to_string))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_hostname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        if u.set_host(Some(&raw)).is_ok() {
            loc_update_url(scope, u);
        }
    }
}

fn loc_get_port(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .and_then(|rt| rt.0.borrow().document_url.port().map(|p| p.to_string()))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_port(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        let port = if raw.is_empty() {
            None
        } else {
            raw.parse::<u16>().ok()
        };
        if u.set_port(port).is_ok() {
            loc_update_url(scope, u);
        }
    }
}

fn loc_get_pathname(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .map(|rt| rt.0.borrow().document_url.path().to_string())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_pathname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        u.set_path(&raw);
        loc_update_url(scope, u);
    }
}

fn loc_get_search(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .document_url
                .query()
                .filter(|q| !q.is_empty())
                .map(|q| format!("?{q}"))
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_search(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let trimmed = raw.strip_prefix('?').unwrap_or(&raw);
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        u.set_query((!trimmed.is_empty()).then_some(trimmed));
        loc_update_url(scope, u);
    }
}

fn loc_get_hash(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .document_url
                .fragment()
                .filter(|f| !f.is_empty())
                .map(|f| format!("#{f}"))
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn loc_set_hash(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let trimmed = raw.strip_prefix('#').unwrap_or(&raw);
    if let Some(rt) = get_runtime(scope) {
        let mut u = rt.0.borrow().document_url.clone();
        u.set_fragment((!trimmed.is_empty()).then_some(trimmed));
        loc_update_url(scope, u);
    }
}

fn loc_assign(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    loc_set_href(scope, args, rv);
}

fn loc_replace(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    rv: v8::ReturnValue,
) {
    loc_set_href(scope, args, rv);
}

fn loc_reload(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(rt) = get_runtime(scope) {
        let u = rt.0.borrow().document_url.clone();
        loc_update_url(scope, u);
    }
}

// --- History ---

fn next_epoch_nonce(epoch_gen: u64) -> Nonce {
    let mut n = [0u8; 16];
    n[..8].copy_from_slice(&epoch_gen.to_le_bytes());
    n[8] = 0xA5;
    n
}

fn create_history_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "History")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::HistoryState {
        gc_slot_id: id,
        length: 1,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::HISTORY_GC_TAG }, core_webidl::HistoryWrapper>(
        scope,
        obj,
        core_webidl::HistoryWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    let entries = v8::Array::new(scope, 1);
    let initial_entry = v8::Object::new(scope);
    let url_str = get_runtime(scope)
        .map(|rt| rt.0.borrow().document_url.to_string())
        .unwrap_or_else(|| "about:blank".to_string());
    let u_v = v8_str(scope, &url_str).into();
    let null_v = v8::null(scope).into();
    set_obj_prop(scope, initial_entry, "url", u_v);
    set_obj_prop(scope, initial_entry, "state", null_v);
    let _ = entries.set_index(scope, 0, initial_entry.into());
    set_private_val(scope, obj, "__hist_entries__", entries.into());
    set_private_u32(scope, obj, "__hist_index__", 0);
    set_private_str(scope, obj, "__hist_scroll__", "auto");
    Some(obj)
}

fn hist_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let len = get_private_val(scope, args.this(), "__hist_entries__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .map(|a| a.length())
        .unwrap_or(1);
    rv.set(v8::Integer::new_from_unsigned(scope, len).into());
}

fn hist_get_scroll_restoration(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_private_str(scope, args.this(), "__hist_scroll__")
        .unwrap_or_else(|| "auto".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn hist_set_scroll_restoration(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let s = to_rust_string(scope, args.get(0));
    if s == "auto" || s == "manual" {
        set_private_str(scope, args.this(), "__hist_scroll__", &s);
    }
}

fn hist_get_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let idx = get_private_u32(scope, this, "__hist_index__").unwrap_or(0);
    if let Some(arr) = get_private_val(scope, this, "__hist_entries__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        && let Some(entry_v) = arr.get_index(scope, idx)
        && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_v)
        && let Some(st) = get_obj_prop(scope, entry, "state")
    {
        rv.set(st);
        return;
    }
    rv.set(v8::null(scope).into());
}

fn hist_navigate_delta(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    delta: i32,
) {
    if delta == 0 {
        return;
    }
    let Some(arr) = get_private_val(scope, this, "__hist_entries__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
    else {
        return;
    };
    let cur = get_private_u32(scope, this, "__hist_index__").unwrap_or(0) as i64;
    let next = cur + i64::from(delta);
    if next < 0 || next >= i64::from(arr.length()) {
        return;
    }
    set_private_u32(scope, this, "__hist_index__", next as u32);
    if let Some(entry_v) = arr.get_index(scope, next as u32)
        && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_v)
        && let Some(u_v) = get_obj_prop(scope, entry, "url")
    {
        let url_str = to_rust_string(scope, u_v);
        if let Ok(parsed) = url::Url::parse(&url_str) {
            loc_update_url(scope, parsed);
        }
    }
}

fn hist_go(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let delta = args.get(0).int32_value(scope).unwrap_or(0);
    hist_navigate_delta(scope, args.this(), delta);
}

fn hist_back(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    hist_navigate_delta(scope, args.this(), -1);
}

fn hist_forward(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    hist_navigate_delta(scope, args.this(), 1);
}

fn hist_push_or_replace(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    push: bool,
) {
    let this = args.this();
    let data = args.get(0);
    let url_arg = args.get(2);
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let cur_url = rt.0.borrow().document_url.clone();
    let resolved_url = if args.length() >= 3 && !url_arg.is_undefined() && !url_arg.is_null() {
        let raw = to_rust_string(scope, url_arg);
        match cur_url.join(&raw) {
            Ok(u) => {
                if u.origin() != cur_url.origin() {
                    throw_dom_exception(
                        scope,
                        "SecurityError",
                        "Failed to execute history state change across origins.",
                    );
                    return;
                }
                u
            }
            Err(e) => {
                throw_dom_exception(scope, "SyntaxError", &format!("Invalid URL: {e}"));
                return;
            }
        }
    } else {
        cur_url
    };

    let arr = get_private_val(scope, this, "__hist_entries__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .unwrap_or_else(|| v8::Array::new(scope, 0));
    let cur_idx = get_private_u32(scope, this, "__hist_index__").unwrap_or(0);

    let entry = v8::Object::new(scope);
    let u_v = v8_str(scope, resolved_url.as_str()).into();
    set_obj_prop(scope, entry, "url", u_v);
    set_obj_prop(scope, entry, "state", data);

    if push {
        let new_idx = cur_idx + 1;
        // Truncate forward entries if any.
        let new_arr = v8::Array::new(scope, (new_idx + 1) as i32);
        for i in 0..=cur_idx {
            if let Some(item) = arr.get_index(scope, i) {
                let _ = new_arr.set_index(scope, i, item);
            }
        }
        let _ = new_arr.set_index(scope, new_idx, entry.into());
        set_private_val(scope, this, "__hist_entries__", new_arr.into());
        set_private_u32(scope, this, "__hist_index__", new_idx);
    } else {
        let _ = arr.set_index(scope, cur_idx, entry.into());
    }

    loc_update_url(scope, resolved_url);
}

fn hist_push_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    hist_push_or_replace(scope, args, true);
}

fn hist_replace_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    hist_push_or_replace(scope, args, false);
}

// --- Navigator ---

fn create_navigator_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "Navigator")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::NavigatorState {
        gc_slot_id: id,
        user_agent: "Mozilla/5.0 Webizen/0.1".to_string(),
        language: "en-US".to_string(),
        on_line: true,
        hardware_concurrency: 4,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::NAVIGATOR_GC_TAG }, core_webidl::NavigatorWrapper>(
        scope,
        obj,
        core_webidl::NavigatorWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    Some(obj)
}

fn nav_get_user_agent(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "Mozilla/5.0 Webizen/0.1").into());
}

fn nav_get_language(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "en-US").into());
}

fn nav_get_online(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Boolean::new(scope, true).into());
}

fn nav_get_hw_concurrency(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    rv.set(v8::Integer::new_from_unsigned(scope, cores).into());
}

// --- Performance ---

#[derive(Clone)]
struct PerfOriginSlot(Instant);

fn create_performance_object<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    if scope.get_slot::<PerfOriginSlot>().is_none() {
        scope.set_slot(PerfOriginSlot(Instant::now()));
    }
    let tmpl = reg.get(scope, "Performance")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::PerformanceState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::PERFORMANCE_GC_TAG }, core_webidl::PerformanceWrapper>(
        scope,
        obj,
        core_webidl::PerformanceWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, obj, DomWrapperKind::Performance, id);
    Some(obj)
}

fn perf_now(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let ms = scope
        .get_slot::<PerfOriginSlot>()
        .map(|o| o.0.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    rv.set(v8::Number::new(scope, ms).into());
}

fn perf_time_origin(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Number::new(scope, 1_700_000_000_000.0).into());
}

// --- console ---

fn create_console_object<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Object> {
    let obj = v8::Object::new(scope);
    for name in ["log", "info", "warn", "error", "debug", "clear"] {
        let f = v8::FunctionTemplate::new(scope, console_noop_cb)
            .get_function(scope)
            .expect("console fn");
        set_obj_prop(scope, obj, name, f.into());
    }
    let assert_f = v8::FunctionTemplate::new(scope, console_noop_cb)
        .get_function(scope)
        .expect("console assert");
    set_obj_prop(scope, obj, "assert", assert_f.into());
    obj
}

fn console_noop_cb(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

// --- CSSStyleDeclaration & getComputedStyle ---

pub fn create_inline_style_declaration<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    el_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "CSSStyleDeclaration")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::CSSStyleDeclarationState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::CSS_STYLE_DECLARATION_GC_TAG },
        core_webidl::CSSStyleDeclarationWrapper,
    >(
        scope,
        obj,
        core_webidl::CSSStyleDeclarationWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__css_el__", el_id.0);
    set_private_bool(scope, obj, "__css_computed__", false);
    Some(obj)
}

fn create_computed_style_declaration<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    el_id: NodeId,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "CSSStyleDeclaration")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::CSSStyleDeclarationState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::CSS_STYLE_DECLARATION_GC_TAG },
        core_webidl::CSSStyleDeclarationWrapper,
    >(
        scope,
        obj,
        core_webidl::CSSStyleDeclarationWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    crate::core_dom::common::set_private_u64(scope, obj, "__css_el__", el_id.0);
    set_private_bool(scope, obj, "__css_computed__", true);
    Some(obj)
}

fn win_get_computed_style(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    crate::core_dom::observers::route_pending_dom_mutations(scope);
    let Ok(el_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'getComputedStyle': parameter 1 is not of type 'Element'.",
        );
        return;
    };
    let Some(nid) = unwrap_element_id(scope, el_obj) else {
        throw_type_error(
            scope,
            "Failed to execute 'getComputedStyle': parameter 1 is not of type 'Element'.",
        );
        return;
    };
    if let Some(rt) = get_runtime(scope) {
        let mut r = rt.0.borrow_mut();
        let crate::bridge::RealmRuntime {
            ref mut dom,
            ref mut styles,
            ..
        } = *r;
        styles.resolve_styles(dom, &[]);
    }
    if let Some(decl) = create_computed_style_declaration(scope, nid) {
        rv.set(decl.into());
    }
}

fn camel_to_kebab(prop: &str) -> String {
    if prop.starts_with("--") {
        return prop.to_string();
    }
    let mut out = String::with_capacity(prop.len() + 4);
    for ch in prop.chars() {
        if ch.is_ascii_uppercase() {
            out.push('-');
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_inline_style_map(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for decl in raw.split(';') {
        let trimmed = decl.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let canon = if key.starts_with("--") {
                key.to_string()
            } else {
                key.to_ascii_lowercase()
            };
            let val = v.trim().to_string();
            if !canon.is_empty() && !val.is_empty() {
                map.insert(canon, val);
            }
        }
    }
    map
}

fn serialize_inline_style_map(map: &BTreeMap<String, String>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn format_rgba(c: browser_abi::style::RgbaColor) -> String {
    if c.a == 255 {
        format!("rgb({}, {}, {})", c.r, c.g, c.b)
    } else {
        let alpha = f64::from(c.a) / 255.0;
        format!("rgba({}, {}, {}, {:.3})", c.r, c.g, c.b, alpha)
    }
}

fn format_lpa(lpa: LengthPercentageAuto) -> String {
    match lpa {
        LengthPercentageAuto::Auto => "auto".to_string(),
        LengthPercentageAuto::Px(px) => format!("{px}px"),
        LengthPercentageAuto::Percent(p) => format!("{p}%"),
    }
}

fn lookup_computed_property(
    scope: &mut v8::PinScope<'_, '_>,
    nid: NodeId,
    prop_kebab: &str,
) -> String {
    crate::core_dom::observers::route_pending_dom_mutations(scope);
    let Some(rt) = get_runtime(scope) else {
        return String::new();
    };
    {
        let mut r = rt.0.borrow_mut();
        let crate::bridge::RealmRuntime {
            ref mut dom,
            ref mut styles,
            ..
        } = *r;
        styles.resolve_styles(dom, &[]);
    }
    let r = rt.0.borrow();
    let Some(st) = r.styles.resolved_style(nid) else {
        return String::new();
    };
    if prop_kebab.starts_with("--") {
        return st
            .base
            .custom_properties
            .get(prop_kebab)
            .cloned()
            .unwrap_or_default();
    }
    match prop_kebab {
        "display" => match st.base.display {
            DisplayMode::Block => "block",
            DisplayMode::Inline => "inline",
            DisplayMode::InlineBlock => "inline-block",
            DisplayMode::Flex => "flex",
            DisplayMode::InlineFlex => "inline-flex",
            DisplayMode::Grid => "grid",
            DisplayMode::InlineGrid => "inline-grid",
            DisplayMode::Table => "table",
            DisplayMode::TableRow => "table-row",
            DisplayMode::TableCell => "table-cell",
            DisplayMode::ListItem => "list-item",
            DisplayMode::Contents => "contents",
            DisplayMode::None => "none",
        }
        .to_string(),
        "position" => match st.base.position {
            PositionMode::Static => "static",
            PositionMode::Relative => "relative",
            PositionMode::Absolute => "absolute",
            PositionMode::Fixed => "fixed",
            PositionMode::Sticky => "sticky",
        }
        .to_string(),
        "color" => format_rgba(st.base.color),
        "background-color" => format_rgba(st.base.background_color),
        "font-size" => format!("{}px", st.base.font_size_px),
        "line-height" => format!("{}px", st.base.line_height_px),
        "width" => format_lpa(st.base.width),
        "height" => format_lpa(st.base.height),
        "min-width" => format_lpa(st.base.min_width),
        "min-height" => format_lpa(st.base.min_height),
        "max-width" => format_lpa(st.base.max_width),
        "max-height" => format_lpa(st.base.max_height),
        "margin-top" => format_lpa(st.base.margin.top),
        "margin-right" => format_lpa(st.base.margin.right),
        "margin-bottom" => format_lpa(st.base.margin.bottom),
        "margin-left" => format_lpa(st.base.margin.left),
        "padding-top" => format!("{}px", st.base.padding.top),
        "padding-right" => format!("{}px", st.base.padding.right),
        "padding-bottom" => format!("{}px", st.base.padding.bottom),
        "padding-left" => format!("{}px", st.base.padding.left),
        "border-top-width" => format!("{}px", st.base.border_width.top),
        "border-right-width" => format!("{}px", st.base.border_width.right),
        "border-bottom-width" => format!("{}px", st.base.border_width.bottom),
        "border-left-width" => format!("{}px", st.base.border_width.left),
        "opacity" => format!("{}", st.base.opacity),
        "z-index" => match st.base.z_index {
            Some(z) => z.to_string(),
            None => "auto".to_string(),
        },
        "overflow-x" => match st.base.overflow_x {
            OverflowMode::Visible => "visible",
            OverflowMode::Hidden => "hidden",
            OverflowMode::Scroll => "scroll",
            OverflowMode::Auto => "auto",
            OverflowMode::Clip => "clip",
        }
        .to_string(),
        "overflow-y" => match st.base.overflow_y {
            OverflowMode::Visible => "visible",
            OverflowMode::Hidden => "hidden",
            OverflowMode::Scroll => "scroll",
            OverflowMode::Auto => "auto",
            OverflowMode::Clip => "clip",
        }
        .to_string(),
        "visibility" => format!("{:?}", st.visibility).to_ascii_lowercase(),
        _ => String::new(),
    }
}

fn css_read_prop(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    prop: &str,
) -> String {
    let Some(el) = get_private_u64(scope, this, "__css_el__").map(NodeId) else {
        return String::new();
    };
    let is_computed = get_private_bool(scope, this, "__css_computed__").unwrap_or(false);
    let kebab = camel_to_kebab(prop);
    if is_computed {
        lookup_computed_property(scope, el, &kebab)
    } else {
        let raw = get_runtime(scope)
            .and_then(|rt| {
                rt.0.borrow()
                    .dom
                    .node(el)?
                    .as_element_data()?
                    .attr("style")
                    .map(str::to_string)
            })
            .unwrap_or_default();
        parse_inline_style_map(&raw)
            .get(&kebab)
            .cloned()
            .unwrap_or_default()
    }
}

fn css_write_prop(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    prop: &str,
    val: &str,
) {
    if get_private_bool(scope, this, "__css_computed__").unwrap_or(false) {
        throw_dom_exception(
            scope,
            "NoModificationAllowedError",
            "Computed CSSStyleDeclaration is read-only.",
        );
        return;
    }
    let Some(el) = get_private_u64(scope, this, "__css_el__").map(NodeId) else {
        return;
    };
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let kebab = camel_to_kebab(prop);
    let raw =
        rt.0.borrow()
            .dom
            .node(el)
            .and_then(|n| n.as_element_data())
            .and_then(|d| d.attr("style"))
            .unwrap_or("")
            .to_string();
    let mut map = parse_inline_style_map(&raw);
    if val.trim().is_empty() {
        map.remove(&kebab);
    } else {
        map.insert(kebab, val.trim().to_string());
    }
    let serialized = serialize_inline_style_map(&map);
    rt.0.borrow_mut()
        .dom
        .set_attribute(el, "style", None, Some(&serialized));
    rt.0.borrow_mut().microtask_dirty = true;
}

fn css_named_getter(
    scope: &mut v8::PinScope<'_, '_>,
    name: v8::Local<'_, v8::Name>,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    let key = to_rust_string(scope, name.into());
    if matches!(
        key.as_str(),
        "cssText" | "length" | "item" | "getPropertyValue" | "setProperty" | "removeProperty"
    ) {
        return v8::Intercepted::kNo;
    }
    let val = css_read_prop(scope, args.holder(), &key);
    rv.set(v8_str(scope, &val).into());
    v8::Intercepted::kYes
}

fn css_named_setter(
    scope: &mut v8::PinScope<'_, '_>,
    name: v8::Local<'_, v8::Name>,
    value: v8::Local<'_, v8::Value>,
    args: v8::PropertyCallbackArguments,
    mut rv: v8::ReturnValue<v8::Boolean>,
) -> v8::Intercepted {
    let key = to_rust_string(scope, name.into());
    if matches!(
        key.as_str(),
        "cssText" | "length" | "item" | "getPropertyValue" | "setProperty" | "removeProperty"
    ) {
        return v8::Intercepted::kNo;
    }
    let val = to_rust_string(scope, value);
    css_write_prop(scope, args.holder(), &key, &val);
    rv.set_bool(true);
    v8::Intercepted::kYes
}

fn css_get_css_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(el) = get_private_u64(scope, args.this(), "__css_el__").map(NodeId) else {
        return;
    };
    let s = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(el)?
                .as_element_data()?
                .attr("style")
                .map(str::to_string)
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn css_set_css_text(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if get_private_bool(scope, args.this(), "__css_computed__").unwrap_or(false) {
        throw_dom_exception(
            scope,
            "NoModificationAllowedError",
            "Computed CSSStyleDeclaration is read-only.",
        );
        return;
    }
    let Some(el) = get_private_u64(scope, args.this(), "__css_el__").map(NodeId) else {
        return;
    };
    let val = to_rust_string(scope, args.get(0));
    if let Some(rt) = get_runtime(scope) {
        rt.0.borrow_mut()
            .dom
            .set_attribute(el, "style", None, Some(&val));
    }
}

fn css_get_length(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(el) = get_private_u64(scope, args.this(), "__css_el__").map(NodeId) else {
        return;
    };
    let raw = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(el)?
                .as_element_data()?
                .attr("style")
                .map(str::to_string)
        })
        .unwrap_or_default();
    let len = parse_inline_style_map(&raw).len() as u32;
    rv.set(v8::Integer::new_from_unsigned(scope, len).into());
}

fn css_item(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let idx = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let Some(el) = get_private_u64(scope, args.this(), "__css_el__").map(NodeId) else {
        return;
    };
    let raw = get_runtime(scope)
        .and_then(|rt| {
            rt.0.borrow()
                .dom
                .node(el)?
                .as_element_data()?
                .attr("style")
                .map(str::to_string)
        })
        .unwrap_or_default();
    let map = parse_inline_style_map(&raw);
    let key = map.keys().nth(idx).cloned().unwrap_or_default();
    rv.set(v8_str(scope, &key).into());
}

fn css_get_property_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let prop = to_rust_string(scope, args.get(0));
    let val = css_read_prop(scope, args.this(), &prop);
    rv.set(v8_str(scope, &val).into());
}

fn css_set_property(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let prop = to_rust_string(scope, args.get(0));
    let val = to_rust_string(scope, args.get(1));
    css_write_prop(scope, args.this(), &prop, &val);
}

fn css_remove_property(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let prop = to_rust_string(scope, args.get(0));
    let old = css_read_prop(scope, args.this(), &prop);
    css_write_prop(scope, args.this(), &prop, "");
    rv.set(v8_str(scope, &old).into());
}

// --- atob / btoa ---

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn win_btoa(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "Failed to execute 'btoa': 1 argument required.");
        return;
    }
    let s = to_rust_string(scope, args.get(0));
    let mut bytes = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp > 0xFF {
            throw_dom_exception(
                scope,
                "InvalidCharacterError",
                "The string to be encoded contains characters outside of the Latin1 range.",
            );
            return;
        }
        bytes.push(cp as u8);
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        out.push(B64_ALPHA[(b0 >> 2) as usize] as char);
        out.push(B64_ALPHA[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHA[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHA[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    rv.set(v8_str(scope, &out).into());
}

fn win_atob(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(scope, "Failed to execute 'atob': 1 argument required.");
        return;
    }
    let raw = to_rust_string(scope, args.get(0));
    let mut clean: Vec<u8> = raw
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0C'))
        .collect();
    if clean.len().is_multiple_of(4) {
        while clean.last() == Some(&b'=') {
            clean.pop();
        }
    }
    if clean.len() % 4 == 1 {
        throw_dom_exception(
            scope,
            "InvalidCharacterError",
            "The string to be decoded is not correctly encoded.",
        );
        return;
    }
    let mut vals = Vec::with_capacity(clean.len());
    for b in clean {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                throw_dom_exception(
                    scope,
                    "InvalidCharacterError",
                    "The string to be decoded contains invalid characters.",
                );
                return;
            }
        };
        vals.push(v);
    }
    let mut out_bytes = Vec::with_capacity(vals.len() * 3 / 4);
    for chunk in vals.chunks(4) {
        let a = chunk[0];
        let b = chunk[1];
        out_bytes.push((a << 2) | (b >> 4));
        if chunk.len() > 2 {
            let c = chunk[2];
            out_bytes.push((b << 4) | (c >> 2));
            if chunk.len() > 3 {
                let d = chunk[3];
                out_bytes.push((c << 6) | d);
            }
        }
    }
    let out: String = out_bytes.into_iter().map(char::from).collect();
    rv.set(v8_str(scope, &out).into());
}

// --- Timers & queueMicrotask ---

fn schedule_timer_task(
    scope: &mut v8::PinScope<'_, '_>,
    args: &v8::FunctionCallbackArguments,
    kind: ScheduledTaskKind,
) -> u64 {
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        return 0;
    };
    let delay_ms = if matches!(kind, ScheduledTaskKind::AnimationFrame) {
        16
    } else {
        args.get(1).number_value(scope).unwrap_or(0.0).max(0.0) as u64
    };
    let mut extra_args = Vec::new();
    if !matches!(kind, ScheduledTaskKind::AnimationFrame) {
        for i in 2..args.length() {
            extra_args.push(v8::Global::new(scope, args.get(i)));
        }
    }
    let Some(rt) = get_runtime(scope) else {
        return 0;
    };
    let task = ScheduledTask {
        id: 0,
        kind,
        epoch_generation: 0,
        delay_ms,
        due_at: Instant::now() + Duration::from_millis(delay_ms),
        interval_ms: if matches!(kind, ScheduledTaskKind::Interval) {
            delay_ms
        } else {
            0
        },
        callback: v8::Global::new(scope, cb),
        args: extra_args,
        cancelled: false,
    };
    rt.0.borrow_mut().schedule_task(task)
}

fn win_set_timeout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let id = schedule_timer_task(scope, &args, ScheduledTaskKind::Timeout);
    rv.set(v8::Integer::new(scope, id as i32).into());
}

fn win_set_interval(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let id = schedule_timer_task(scope, &args, ScheduledTaskKind::Interval);
    rv.set(v8::Integer::new(scope, id as i32).into());
}

fn win_request_animation_frame(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let id = schedule_timer_task(scope, &args, ScheduledTaskKind::AnimationFrame);
    rv.set(v8::Integer::new_from_unsigned(scope, id as u32).into());
}

fn win_clear_timer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let id = args.get(0).uint32_value(scope).unwrap_or(0) as u64;
    if id > 0
        && let Some(rt) = get_runtime(scope)
    {
        rt.0.borrow_mut().cancel_task(id);
    }
}

fn win_queue_microtask(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(func) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'queueMicrotask': parameter 1 is not of type 'Function'.",
        );
        return;
    };
    scope.enqueue_microtask(func);
}

// --- MessageChannel & MessagePort ---

fn make_message_port<'s>(scope: &mut v8::PinScope<'s, '_>) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "MessagePort")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::MessagePortState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::MESSAGE_PORT_GC_TAG }, core_webidl::MessagePortWrapper>(
        scope,
        obj,
        core_webidl::MessagePortWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    stamp_wrapper(scope, obj, DomWrapperKind::MessagePort, id);
    set_private_bool(scope, obj, "__mp_started__", false);
    set_private_bool(scope, obj, "__mp_closed__", false);
    let queue = v8::Array::new(scope, 0);
    set_private_val(scope, obj, "__mp_queue__", queue.into());
    Some(obj)
}

fn message_channel_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::MessageChannelState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::MESSAGE_CHANNEL_GC_TAG }, core_webidl::MessageChannelWrapper>(
        scope,
        this,
        core_webidl::MessageChannelWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    let (Some(p1), Some(p2)) = (make_message_port(scope), make_message_port(scope)) else {
        return;
    };
    set_private_val(scope, p1, "__mp_peer__", p2.into());
    set_private_val(scope, p2, "__mp_peer__", p1.into());
    set_private_val(scope, this, "__mc_port1__", p1.into());
    set_private_val(scope, this, "__mc_port2__", p2.into());
    rv.set(this.into());
}

fn mc_get_port1(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__mc_port1__") {
        rv.set(v);
    }
}

fn mc_get_port2(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__mc_port2__") {
        rv.set(v);
    }
}

fn flush_port_queue(scope: &mut v8::PinScope<'_, '_>, port: v8::Local<'_, v8::Object>) {
    if !get_private_bool(scope, port, "__mp_started__").unwrap_or(false)
        || get_private_bool(scope, port, "__mp_closed__").unwrap_or(false)
    {
        return;
    }
    let Some(q_v) = get_private_val(scope, port, "__mp_queue__") else {
        return;
    };
    let Ok(q) = v8::Local::<v8::Array>::try_from(q_v) else {
        return;
    };
    let len = q.length();
    if len == 0 {
        return;
    }
    let empty = v8::Array::new(scope, 0);
    set_private_val(scope, port, "__mp_queue__", empty.into());

    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned();
    for i in 0..len {
        if let Some(item_v) = q.get_index(scope, i)
            && let Some(ref rw) = reg_w
            && let Some(ev) =
                create_event_instance(scope, &rw.0, "message", false, false, false, true)
        {
            if let Ok(item_obj) = v8::Local::<v8::Object>::try_from(item_v) {
                if let Some(data) = get_obj_prop(scope, item_obj, "data") {
                    set_obj_prop(scope, ev, "data", data);
                }
                if let Some(ports) = get_obj_prop(scope, item_obj, "ports") {
                    set_obj_prop(scope, ev, "ports", ports);
                }
            }
            if let Some(onmsg_v) = get_private_val(scope, port, "__mp_onmessage__")
                && let Ok(func) = v8::Local::<v8::Function>::try_from(onmsg_v)
            {
                let _ = func.call(scope, port.into(), &[ev.into()]);
            }
            let _ = dispatch_event_on_target(scope, port, ev);
        }
    }
}

fn mp_post_message(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__mp_closed__").unwrap_or(false) {
        return;
    }
    let transfer_arr = v8::Local::<v8::Array>::try_from(args.get(1)).ok();
    let cloned_data = match crate::core_dom::web_builtins::structured_clone_value(
        scope,
        args.get(0),
        transfer_arr,
    ) {
        Ok(v) => v,
        Err((name, msg)) => {
            throw_dom_exception(scope, name, &msg);
            return;
        }
    };

    let Some(peer_v) = get_private_val(scope, this, "__mp_peer__") else {
        return;
    };
    let Ok(peer) = v8::Local::<v8::Object>::try_from(peer_v) else {
        return;
    };
    if get_private_bool(scope, peer, "__mp_closed__").unwrap_or(false) {
        return;
    }

    let transferred_ports = v8::Array::new(scope, 0);
    if let Some(t_arr) = transfer_arr {
        let mut p_idx = 0u32;
        for i in 0..t_arr.length() {
            if let Some(tv) = t_arr.get_index(scope, i)
                && let Ok(to) = v8::Local::<v8::Object>::try_from(tv)
                && get_private_u32(scope, to, "__core_dom_kind__")
                    == Some(DomWrapperKind::MessagePort as u32)
            {
                // Entangle a new port for the receiver and close the old transferred port.
                if let Some(new_port) = make_message_port(scope) {
                    if let Some(old_peer) = get_private_val(scope, to, "__mp_peer__") {
                        set_private_val(scope, new_port, "__mp_peer__", old_peer);
                        if let Ok(op_obj) = v8::Local::<v8::Object>::try_from(old_peer) {
                            set_private_val(scope, op_obj, "__mp_peer__", new_port.into());
                        }
                    }
                    set_private_bool(scope, to, "__mp_closed__", true);
                    let _ = transferred_ports.set_index(scope, p_idx, new_port.into());
                    p_idx += 1;
                }
            }
        }
    }

    let packet = v8::Object::new(scope);
    set_obj_prop(scope, packet, "data", cloned_data);
    set_obj_prop(scope, packet, "ports", transferred_ports.into());

    if let Some(q_v) = get_private_val(scope, peer, "__mp_queue__")
        && let Ok(q) = v8::Local::<v8::Array>::try_from(q_v)
    {
        let idx = q.length();
        let _ = q.set_index(scope, idx, packet.into());
    }

    // Deliver on next microtask if started, so postMessage is always asynchronous.
    if get_private_bool(scope, peer, "__mp_started__").unwrap_or(false) {
        let peer_g = v8::Global::new(scope, peer);
        if let Some(rt) = get_runtime(scope) {
            let fn_tmpl = v8::FunctionTemplate::new(
                scope,
                |scope: &mut v8::PinScope<'_, '_>,
                 args: v8::FunctionCallbackArguments,
                 _rv: v8::ReturnValue| {
                    if let Ok(p) = v8::Local::<v8::Object>::try_from(args.get(0)) {
                        flush_port_queue(scope, p);
                    }
                },
            );
            let _ = peer_g;
            if let Some(cb) = fn_tmpl.get_function(scope) {
                let bound_k = v8_str(scope, "bind");
                if let Some(bind_v) = cb.get(scope, bound_k.into())
                    && let Ok(bind_fn) = v8::Local::<v8::Function>::try_from(bind_v)
                    && let Some(bound_res) = bind_fn.call(
                        scope,
                        cb.into(),
                        &[v8::undefined(scope).into(), peer.into()],
                    )
                    && let Ok(bound) = v8::Local::<v8::Function>::try_from(bound_res)
                {
                    let task = ScheduledTask {
                        id: 0,
                        kind: ScheduledTaskKind::Timeout,
                        epoch_generation: 0,
                        delay_ms: 0,
                        due_at: Instant::now(),
                        interval_ms: 0,
                        callback: v8::Global::new(scope, bound),
                        args: Vec::new(),
                        cancelled: false,
                    };
                    rt.0.borrow_mut().schedule_task(task);
                    scope.enqueue_microtask(bound);
                }
            }
        }
    }
}

fn mp_start(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    set_private_bool(scope, this, "__mp_started__", true);
    flush_port_queue(scope, this);
}

fn mp_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    set_private_bool(scope, args.this(), "__mp_closed__", true);
}

fn mp_get_onmessage(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__mp_onmessage__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn mp_set_onmessage(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    set_private_val(scope, this, "__mp_onmessage__", args.get(0));
    set_private_bool(scope, this, "__mp_started__", true);
    flush_port_queue(scope, this);
}
