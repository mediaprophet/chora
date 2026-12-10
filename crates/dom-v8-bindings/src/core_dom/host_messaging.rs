//! Lifecycle-managed `HostMessaging` (`navigator.host`) & WPT-compat `ChoraMessaging`
//! (`navigator.chora`) bindings (`ATP-9B-9`).

use std::sync::atomic::{AtomicU64, Ordering};

use browser_abi::ipc::{MAX_PAYLOAD_BYTES, MAX_PENDING, Nonce, ReplyError, validate_channel_name};
use host_capabilities::messaging::bound_reply;

use crate::bridge::{HostMessagingAdmission, TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    get_obj_prop, get_private_val, get_runtime, illegal_constructor_callback, next_object_id,
    set_private_val, set_proto_accessor, set_proto_method, take_core_lifecycle, to_rust_string,
    v8_str,
};
use crate::core_webidl;

static NEXT_REQUEST_NONCE: AtomicU64 = AtomicU64::new(1);

fn next_request_id() -> Nonce {
    let n = NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&n.to_le_bytes());
    out[8] = 0x4B;
    out
}

/// Validates document security origin against the engine's authoritative pipeline URL
/// using `url::Origin` + `url::Url` (rejecting opaque origins, `blob:`, `data:`, `about:blank`,
/// and any scheme/host/port mismatch).
pub fn validate_host_document_origin(
    document_origin: &url::Origin,
    pipeline_url: &url::Url,
) -> Result<url::Origin, ReplyError> {
    let origin = pipeline_url.origin();
    if !matches!(pipeline_url.scheme(), "https" | "http")
        || !origin.is_tuple()
        || &origin != document_origin
    {
        return Err(ReplyError::InvalidContext);
    }
    Ok(origin)
}

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    let hm_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    hm_tmpl.set_class_name(v8_str(scope, "HostMessaging"));
    let hm_proto = hm_tmpl.prototype_template(scope);
    set_proto_method(scope, hm_proto, "request", host_messaging_request_cb);
    reg.register(scope, "HostMessaging", hm_tmpl);

    let cm_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    cm_tmpl.set_class_name(v8_str(scope, "ChoraMessaging"));
    let cm_proto = cm_tmpl.prototype_template(scope);
    set_proto_method(scope, cm_proto, "request", host_messaging_request_cb);
    reg.register(scope, "ChoraMessaging", cm_tmpl);

    // Attach `[SameObject] readonly attribute HostMessaging host` and `chora` on Navigator prototype.
    if let Some(nav_tmpl) = reg.get(scope, "Navigator") {
        let nav_proto = nav_tmpl.prototype_template(scope);
        set_proto_accessor(scope, nav_proto, "host", nav_get_host);
        set_proto_accessor(scope, nav_proto, "chora", nav_get_chora);
    }
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in ["HostMessaging", "ChoraMessaging"] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }

    // Eagerly attach cached host/chora objects onto `navigator` if present.
    if let Some(nav_v) = get_obj_prop(scope, global, "navigator")
        && let Ok(nav) = v8::Local::<v8::Object>::try_from(nav_v)
    {
        if let Some(h) = create_host_messaging_obj(scope, reg) {
            set_private_val(scope, nav, "__nav_host__", h.into());
        }
        if let Some(c) = create_chora_messaging_obj(scope, reg) {
            set_private_val(scope, nav, "__nav_chora__", c.into());
        }
    }
}

fn create_host_messaging_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "HostMessaging")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::HostMessagingState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::HOST_MESSAGING_GC_TAG }, core_webidl::HostMessagingWrapper>(
        scope,
        obj,
        core_webidl::HostMessagingWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    Some(obj)
}

fn create_chora_messaging_obj<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "ChoraMessaging")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut s = core_webidl::ChoraMessagingState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::CHORA_MESSAGING_GC_TAG }, core_webidl::ChoraMessagingWrapper>(
        scope,
        obj,
        core_webidl::ChoraMessagingWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    Some(obj)
}

fn nav_get_host(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(cached) = get_private_val(scope, this, "__nav_host__") {
        rv.set(cached);
        return;
    }
    if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(h) = create_host_messaging_obj(scope, &reg_w.0)
    {
        set_private_val(scope, this, "__nav_host__", h.into());
        rv.set(h.into());
    }
}

fn nav_get_chora(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(cached) = get_private_val(scope, this, "__nav_chora__") {
        rv.set(cached);
        return;
    }
    if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(c) = create_chora_messaging_obj(scope, &reg_w.0)
    {
        set_private_val(scope, this, "__nav_chora__", c.into());
        rv.set(c.into());
    }
}

fn reject_with_reply_error(
    scope: &mut v8::PinScope<'_, '_>,
    resolver: &v8::PromiseResolver,
    err: ReplyError,
) {
    let msg = v8_str(scope, err.canonical_message());
    resolver.reject(scope, msg.into());
}

fn host_messaging_request_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(resolver) = v8::PromiseResolver::new(scope) else {
        return;
    };
    let promise = resolver.get_promise(scope);
    rv.set(promise.into());

    if args.length() < 2 {
        reject_with_reply_error(scope, &resolver, ReplyError::Denied);
        return;
    }
    let channel = to_rust_string(scope, args.get(0));
    let payload = to_rust_string(scope, args.get(1));

    let Some(rt) = get_runtime(scope) else {
        reject_with_reply_error(scope, &resolver, ReplyError::Unavailable);
        return;
    };

    // Content-side preconditions (Spec 05 §2 & §3.1)
    let admission_res = {
        let mut r = rt.0.borrow_mut();
        if r.validate_host_messaging().is_err()
            || validate_host_document_origin(&r.document_url.origin(), &r.document_url).is_err()
        {
            Err(ReplyError::InvalidContext)
        } else if let Err(err) = validate_channel_name(&channel) {
            Err(err)
        } else if payload.len() > MAX_PAYLOAD_BYTES {
            Err(ReplyError::TooLarge)
        } else if r.pending_host_promises.len() >= MAX_PENDING {
            Err(ReplyError::Busy)
        } else {
            let req_id = next_request_id();
            let sink = r.capability_sink.clone();
            let caller = r.caller.clone();
            let elig = r.eligibility.clone();
            let res = sink
                .borrow_mut()
                .host_messaging_submit(req_id, &caller, &elig, &channel, &payload);
            match res {
                Ok(HostMessagingAdmission::Pending { request_id }) => {
                    r.pending_host_promises
                        .insert(request_id, v8::Global::new(scope, resolver));
                    return;
                }
                Ok(HostMessagingAdmission::Immediate(reply)) => match reply {
                    Ok(body) => match bound_reply(&body) {
                        Ok(_) => Ok(body),
                        Err(e) => Err(e),
                    },
                    Err(e) => Err(e),
                },
                Err(e) => Err(e),
            }
        }
    };

    match admission_res {
        Ok(body) => {
            let v = v8_str(scope, &body).into();
            resolver.resolve(scope, v);
        }
        Err(err) => {
            reject_with_reply_error(scope, &resolver, err);
        }
    }
}

/// Polls `HostDispatchSink::host_messaging_poll_replies` and resolves/rejects matching Promises.
pub fn flush_host_messaging_replies(scope: &mut v8::PinScope<'_, '_>) {
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    let replies = {
        let r = rt.0.borrow();
        let sink = r.capability_sink.clone();
        sink.borrow_mut().host_messaging_poll_replies()
    };
    for (req_id, outcome) in replies {
        let resolver_g = rt.0.borrow_mut().pending_host_promises.remove(&req_id);
        if let Some(g) = resolver_g {
            let resolver = v8::Local::new(scope, g);
            match outcome {
                Ok(body) => match bound_reply(&body) {
                    Ok(bounded) => {
                        let v = v8_str(scope, bounded).into();
                        resolver.resolve(scope, v);
                    }
                    Err(err) => reject_with_reply_error(scope, &resolver, err),
                },
                Err(err) => reject_with_reply_error(scope, &resolver, err),
            }
        }
    }
}

/// Rejects any `pending_host_promises` cancelled by navigation epoch rotation.
pub fn reject_cancelled_promises(
    scope: &mut v8::PinScope<'_, '_>,
    cancelled: Vec<(Nonce, ReplyError)>,
) {
    if cancelled.is_empty() {
        return;
    }
    let Some(rt) = get_runtime(scope) else {
        return;
    };
    for (req_id, err) in cancelled {
        let resolver_g = rt.0.borrow_mut().pending_host_promises.remove(&req_id);
        if let Some(g) = resolver_g {
            let resolver = v8::Local::new(scope, g);
            reject_with_reply_error(scope, &resolver, err);
        }
    }
}
