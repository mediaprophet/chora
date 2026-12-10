//! W3C DOM `EventTarget`, `Event`, `CustomEvent`, `UIEvent`, `MouseEvent`, `KeyboardEvent`,
//! `FocusEvent`, `InputEvent`, `AbortController`, and `AbortSignal` (`ATP-9B-2`).

use browser_abi::dom::{EventDispatch, EventTargetId, NodeId};

use crate::bridge::{TemplateRegistry, allocate_and_wrap};
use crate::core_dom::common::{
    DomWrapperKind, create_dom_exception, get_obj_prop, get_private_bool, get_private_str,
    get_private_u32, get_private_val, get_runtime, illegal_constructor_callback, is_event_object,
    next_object_id, set_const_u32, set_obj_prop, set_private_bool, set_private_str,
    set_private_u32, set_private_val, set_proto_accessor, set_proto_accessor_rw, set_proto_method,
    set_static_method, stamp_wrapper, take_core_lifecycle, throw_dom_exception, throw_type_error,
    to_rust_string, unwrap_event_target_id, unwrap_node_id, v8_str,
};
use crate::core_webidl;

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    // EventTarget
    let et_tmpl = v8::FunctionTemplate::new(scope, event_target_constructor_callback);
    et_tmpl.set_class_name(v8_str(scope, "EventTarget"));
    let et_proto = et_tmpl.prototype_template(scope);
    set_proto_method(scope, et_proto, "addEventListener", add_event_listener_cb);
    set_proto_method(
        scope,
        et_proto,
        "removeEventListener",
        remove_event_listener_cb,
    );
    set_proto_method(scope, et_proto, "dispatchEvent", dispatch_event_cb);
    reg.register(scope, "EventTarget", et_tmpl);

    // Event
    let ev_tmpl = v8::FunctionTemplate::new(scope, event_constructor_callback);
    ev_tmpl.set_class_name(v8_str(scope, "Event"));
    let ev_proto = ev_tmpl.prototype_template(scope);
    set_const_u32(scope, ev_tmpl, ev_proto, "NONE", 0);
    set_const_u32(scope, ev_tmpl, ev_proto, "CAPTURING_PHASE", 1);
    set_const_u32(scope, ev_tmpl, ev_proto, "AT_TARGET", 2);
    set_const_u32(scope, ev_tmpl, ev_proto, "BUBBLING_PHASE", 3);
    set_proto_accessor(scope, ev_proto, "type", event_get_type);
    set_proto_accessor(scope, ev_proto, "target", event_get_target);
    set_proto_accessor(scope, ev_proto, "srcElement", event_get_target);
    set_proto_accessor(scope, ev_proto, "currentTarget", event_get_current_target);
    set_proto_accessor(scope, ev_proto, "eventPhase", event_get_phase);
    set_proto_accessor(scope, ev_proto, "bubbles", event_get_bubbles);
    set_proto_accessor(scope, ev_proto, "cancelable", event_get_cancelable);
    set_proto_accessor(
        scope,
        ev_proto,
        "defaultPrevented",
        event_get_default_prevented,
    );
    set_proto_accessor(scope, ev_proto, "composed", event_get_composed);
    set_proto_accessor(scope, ev_proto, "isTrusted", event_get_is_trusted);
    set_proto_accessor(scope, ev_proto, "timeStamp", event_get_timestamp);
    set_proto_accessor_rw(
        scope,
        ev_proto,
        "cancelBubble",
        event_get_cancel_bubble,
        event_set_cancel_bubble,
    );
    set_proto_accessor_rw(
        scope,
        ev_proto,
        "returnValue",
        event_get_return_value,
        event_set_return_value,
    );
    set_proto_method(scope, ev_proto, "composedPath", event_composed_path);
    set_proto_method(scope, ev_proto, "stopPropagation", event_stop_propagation);
    set_proto_method(
        scope,
        ev_proto,
        "stopImmediatePropagation",
        event_stop_immediate_propagation,
    );
    set_proto_method(scope, ev_proto, "preventDefault", event_prevent_default);
    reg.register(scope, "Event", ev_tmpl);

    // CustomEvent : Event
    let ce_tmpl = v8::FunctionTemplate::new(scope, custom_event_constructor_callback);
    ce_tmpl.set_class_name(v8_str(scope, "CustomEvent"));
    let ce_proto = ce_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ce_proto, "detail", custom_event_get_detail);
    reg.register(scope, "CustomEvent", ce_tmpl);

    // UIEvent : Event
    let ui_tmpl = v8::FunctionTemplate::new(scope, ui_event_constructor_callback);
    ui_tmpl.set_class_name(v8_str(scope, "UIEvent"));
    let ui_proto = ui_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ui_proto, "view", ui_event_get_view);
    set_proto_accessor(scope, ui_proto, "detail", ui_event_get_detail);
    reg.register(scope, "UIEvent", ui_tmpl);

    // MouseEvent : UIEvent
    let mouse_tmpl = v8::FunctionTemplate::new(scope, mouse_event_constructor_callback);
    mouse_tmpl.set_class_name(v8_str(scope, "MouseEvent"));
    let mouse_proto = mouse_tmpl.prototype_template(scope);
    set_proto_accessor(scope, mouse_proto, "screenX", mouse_get_screen_x);
    set_proto_accessor(scope, mouse_proto, "screenY", mouse_get_screen_y);
    set_proto_accessor(scope, mouse_proto, "clientX", mouse_get_client_x);
    set_proto_accessor(scope, mouse_proto, "clientY", mouse_get_client_y);
    set_proto_accessor(scope, mouse_proto, "ctrlKey", mod_get_ctrl);
    set_proto_accessor(scope, mouse_proto, "shiftKey", mod_get_shift);
    set_proto_accessor(scope, mouse_proto, "altKey", mod_get_alt);
    set_proto_accessor(scope, mouse_proto, "metaKey", mod_get_meta);
    set_proto_accessor(scope, mouse_proto, "button", mouse_get_button);
    set_proto_accessor(scope, mouse_proto, "buttons", mouse_get_buttons);
    set_proto_accessor(
        scope,
        mouse_proto,
        "relatedTarget",
        event_get_related_target,
    );
    reg.register(scope, "MouseEvent", mouse_tmpl);

    // KeyboardEvent : UIEvent
    let kb_tmpl = v8::FunctionTemplate::new(scope, keyboard_event_constructor_callback);
    kb_tmpl.set_class_name(v8_str(scope, "KeyboardEvent"));
    let kb_proto = kb_tmpl.prototype_template(scope);
    set_const_u32(scope, kb_tmpl, kb_proto, "DOM_KEY_LOCATION_STANDARD", 0);
    set_const_u32(scope, kb_tmpl, kb_proto, "DOM_KEY_LOCATION_LEFT", 1);
    set_const_u32(scope, kb_tmpl, kb_proto, "DOM_KEY_LOCATION_RIGHT", 2);
    set_const_u32(scope, kb_tmpl, kb_proto, "DOM_KEY_LOCATION_NUMPAD", 3);
    set_proto_accessor(scope, kb_proto, "key", kb_get_key);
    set_proto_accessor(scope, kb_proto, "code", kb_get_code);
    set_proto_accessor(scope, kb_proto, "location", kb_get_location);
    set_proto_accessor(scope, kb_proto, "ctrlKey", mod_get_ctrl);
    set_proto_accessor(scope, kb_proto, "shiftKey", mod_get_shift);
    set_proto_accessor(scope, kb_proto, "altKey", mod_get_alt);
    set_proto_accessor(scope, kb_proto, "metaKey", mod_get_meta);
    set_proto_accessor(scope, kb_proto, "repeat", kb_get_repeat);
    set_proto_accessor(scope, kb_proto, "isComposing", kb_get_is_composing);
    set_proto_method(scope, kb_proto, "getModifierState", kb_get_modifier_state);
    reg.register(scope, "KeyboardEvent", kb_tmpl);

    // FocusEvent : UIEvent
    let focus_tmpl = v8::FunctionTemplate::new(scope, focus_event_constructor_callback);
    focus_tmpl.set_class_name(v8_str(scope, "FocusEvent"));
    let focus_proto = focus_tmpl.prototype_template(scope);
    set_proto_accessor(
        scope,
        focus_proto,
        "relatedTarget",
        event_get_related_target,
    );
    reg.register(scope, "FocusEvent", focus_tmpl);

    // InputEvent : UIEvent
    let input_tmpl = v8::FunctionTemplate::new(scope, input_event_constructor_callback);
    input_tmpl.set_class_name(v8_str(scope, "InputEvent"));
    let input_proto = input_tmpl.prototype_template(scope);
    set_proto_accessor(scope, input_proto, "data", input_get_data);
    set_proto_accessor(scope, input_proto, "isComposing", input_get_is_composing);
    set_proto_accessor(scope, input_proto, "inputType", input_get_input_type);
    reg.register(scope, "InputEvent", input_tmpl);

    // AbortSignal : EventTarget
    let sig_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    sig_tmpl.set_class_name(v8_str(scope, "AbortSignal"));
    set_static_method(scope, sig_tmpl, "abort", abort_signal_static_abort);
    set_static_method(scope, sig_tmpl, "timeout", abort_signal_static_timeout);
    set_static_method(scope, sig_tmpl, "any", abort_signal_static_any);
    let sig_proto = sig_tmpl.prototype_template(scope);
    set_proto_accessor(scope, sig_proto, "aborted", abort_signal_get_aborted);
    set_proto_accessor(scope, sig_proto, "reason", abort_signal_get_reason);
    set_proto_accessor_rw(
        scope,
        sig_proto,
        "onabort",
        abort_signal_get_onabort,
        abort_signal_set_onabort,
    );
    set_proto_method(
        scope,
        sig_proto,
        "throwIfAborted",
        abort_signal_throw_if_aborted,
    );
    reg.register(scope, "AbortSignal", sig_tmpl);

    // AbortController
    let ac_tmpl = v8::FunctionTemplate::new(scope, abort_controller_constructor_callback);
    ac_tmpl.set_class_name(v8_str(scope, "AbortController"));
    let ac_proto = ac_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ac_proto, "signal", abort_controller_get_signal);
    set_proto_method(scope, ac_proto, "abort", abort_controller_abort);
    reg.register(scope, "AbortController", ac_tmpl);
}

pub fn wire_inheritance(scope: &mut v8::PinScope<'_, '_>, reg: &TemplateRegistry) {
    reg.inherit(scope, "CustomEvent", "Event");
    reg.inherit(scope, "UIEvent", "Event");
    reg.inherit(scope, "MouseEvent", "UIEvent");
    reg.inherit(scope, "KeyboardEvent", "UIEvent");
    reg.inherit(scope, "FocusEvent", "UIEvent");
    reg.inherit(scope, "InputEvent", "UIEvent");
    reg.inherit(scope, "AbortSignal", "EventTarget");
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "EventTarget",
        "Event",
        "CustomEvent",
        "UIEvent",
        "MouseEvent",
        "KeyboardEvent",
        "FocusEvent",
        "InputEvent",
        "AbortSignal",
        "AbortController",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }
}

fn event_target_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(
            scope,
            "Failed to construct 'EventTarget': Please use the 'new' operator.",
        );
        return;
    }
    let this = args.this();
    let id = next_object_id();
    let mut state = core_webidl::EventTargetState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::EventTargetWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::EVENT_TARGET_GC_TAG }, core_webidl::EventTargetWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::EventTarget, id);
    rv.set(this.into());
}

fn init_event_slots(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    ev_type: &str,
    init_val: Option<v8::Local<'_, v8::Object>>,
    is_trusted: bool,
) {
    let mut bubbles = false;
    let mut cancelable = false;
    let mut composed = false;
    if let Some(dict) = init_val {
        if let Some(v) = get_obj_prop(scope, dict, "bubbles") {
            bubbles = v.boolean_value(scope);
        }
        if let Some(v) = get_obj_prop(scope, dict, "cancelable") {
            cancelable = v.boolean_value(scope);
        }
        if let Some(v) = get_obj_prop(scope, dict, "composed") {
            composed = v.boolean_value(scope);
        }
    }
    set_private_str(scope, obj, "__ev_type__", ev_type);
    set_private_bool(scope, obj, "__ev_bubbles__", bubbles);
    set_private_bool(scope, obj, "__ev_cancelable__", cancelable);
    set_private_bool(scope, obj, "__ev_composed__", composed);
    set_private_bool(scope, obj, "__ev_default_prevented__", false);
    set_private_bool(scope, obj, "__ev_stop_prop__", false);
    set_private_bool(scope, obj, "__ev_stop_imm__", false);
    set_private_bool(scope, obj, "__ev_dispatching__", false);
    set_private_bool(scope, obj, "__ev_is_trusted__", is_trusted);
    set_private_u32(scope, obj, "__ev_phase__", 0);
    let ts = v8::Number::new(scope, 0.0).into();
    set_private_val(scope, obj, "__ev_timestamp__", ts);
}

/// Helper to construct a new `Event` JS object from Rust (e.g., for `AbortSignal` or `MessagePort`).
pub fn create_event_instance<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
    ev_type: &str,
    bubbles: bool,
    cancelable: bool,
    composed: bool,
    is_trusted: bool,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "Event")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut state = core_webidl::EventState {
        gc_slot_id: id,
        r#type: ev_type.to_string(),
        bubbles,
        cancelable,
        composed,
        is_trusted,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(obj.into()));
    let wrapper = core_webidl::EventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::EVENT_GC_TAG }, core_webidl::EventWrapper>(
        scope, obj, wrapper,
    );
    stamp_wrapper(scope, obj, DomWrapperKind::Event, id);
    init_event_slots(scope, obj, ev_type, None, is_trusted);
    set_private_bool(scope, obj, "__ev_bubbles__", bubbles);
    set_private_bool(scope, obj, "__ev_cancelable__", cancelable);
    set_private_bool(scope, obj, "__ev_composed__", composed);
    Some(obj)
}

fn event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(
            scope,
            "Failed to construct 'Event': Please use the 'new' operator.",
        );
        return;
    }
    if args.length() < 1 {
        throw_type_error(scope, "Failed to construct 'Event': 1 argument required.");
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::EventState {
        gc_slot_id: id,
        r#type: ev_type.clone(),
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::EventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::EVENT_GC_TAG }, core_webidl::EventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::Event, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    rv.set(this.into());
}

fn custom_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to construct 'CustomEvent': 1 argument required.",
        );
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::CustomEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::CustomEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::CUSTOM_EVENT_GC_TAG }, core_webidl::CustomEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::CustomEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    let detail = init_obj
        .and_then(|d| get_obj_prop(scope, d, "detail"))
        .unwrap_or_else(|| v8::null(scope).into());
    set_private_val(scope, this, "__ev_detail__", detail);
    rv.set(this.into());
}

fn init_ui_slots(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    init_obj: Option<v8::Local<'_, v8::Object>>,
) {
    if let Some(d) = init_obj {
        if let Some(v) = get_obj_prop(scope, d, "view") {
            set_private_val(scope, this, "__ui_view__", v);
        }
        if let Some(v) = get_obj_prop(scope, d, "detail")
            && let Some(n) = v.int32_value(scope)
        {
            set_private_u32(scope, this, "__ui_detail__", n as u32);
        }
    }
}

fn init_modifier_slots(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    init_obj: Option<v8::Local<'_, v8::Object>>,
) {
    if let Some(d) = init_obj {
        for (prop, key) in [
            ("ctrlKey", "__mod_ctrl__"),
            ("shiftKey", "__mod_shift__"),
            ("altKey", "__mod_alt__"),
            ("metaKey", "__mod_meta__"),
        ] {
            if let Some(v) = get_obj_prop(scope, d, prop) {
                set_private_bool(scope, this, key, v.boolean_value(scope));
            }
        }
    }
}

fn ui_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(scope, "Failed to construct 'UIEvent': 1 argument required.");
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::UIEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::UIEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::UI_EVENT_GC_TAG }, core_webidl::UIEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::UiEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    init_ui_slots(scope, this, init_obj);
    rv.set(this.into());
}

fn mouse_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to construct 'MouseEvent': 1 argument required.",
        );
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::MouseEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    if let Some(d) = init_obj {
        state.screen_x = get_obj_prop(scope, d, "screenX")
            .and_then(|v| v.int32_value(scope))
            .unwrap_or(0);
        state.screen_y = get_obj_prop(scope, d, "screenY")
            .and_then(|v| v.int32_value(scope))
            .unwrap_or(0);
        state.client_x = get_obj_prop(scope, d, "clientX")
            .and_then(|v| v.int32_value(scope))
            .unwrap_or(0);
        state.client_y = get_obj_prop(scope, d, "clientY")
            .and_then(|v| v.int32_value(scope))
            .unwrap_or(0);
        state.button = get_obj_prop(scope, d, "button")
            .and_then(|v| v.int32_value(scope))
            .unwrap_or(0) as i16;
        state.buttons = get_obj_prop(scope, d, "buttons")
            .and_then(|v| v.uint32_value(scope))
            .unwrap_or(0) as u16;
        if let Some(rt) = get_obj_prop(scope, d, "relatedTarget") {
            set_private_val(scope, this, "__ev_related_target__", rt);
        }
    }
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::MouseEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::MOUSE_EVENT_GC_TAG }, core_webidl::MouseEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::MouseEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    init_ui_slots(scope, this, init_obj);
    init_modifier_slots(scope, this, init_obj);
    rv.set(this.into());
}

fn keyboard_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to construct 'KeyboardEvent': 1 argument required.",
        );
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::KeyboardEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    if let Some(d) = init_obj {
        if let Some(v) = get_obj_prop(scope, d, "key") {
            state.key = to_rust_string(scope, v);
        }
        if let Some(v) = get_obj_prop(scope, d, "code") {
            state.code = to_rust_string(scope, v);
        }
        state.location = get_obj_prop(scope, d, "location")
            .and_then(|v| v.uint32_value(scope))
            .unwrap_or(0);
        state.repeat = get_obj_prop(scope, d, "repeat")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
        state.is_composing = get_obj_prop(scope, d, "isComposing")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
    }
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::KeyboardEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::KEYBOARD_EVENT_GC_TAG }, core_webidl::KeyboardEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::KeyboardEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    init_ui_slots(scope, this, init_obj);
    init_modifier_slots(scope, this, init_obj);
    rv.set(this.into());
}

fn focus_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to construct 'FocusEvent': 1 argument required.",
        );
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::FocusEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    if let Some(d) = init_obj
        && let Some(rt) = get_obj_prop(scope, d, "relatedTarget")
    {
        set_private_val(scope, this, "__ev_related_target__", rt);
    }
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::FocusEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::FOCUS_EVENT_GC_TAG }, core_webidl::FocusEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::FocusEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    init_ui_slots(scope, this, init_obj);
    rv.set(this.into());
}

fn input_event_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to construct 'InputEvent': 1 argument required.",
        );
        return;
    }
    let this = args.this();
    let ev_type = to_rust_string(scope, args.get(0));
    let init_obj = v8::Local::<v8::Object>::try_from(args.get(1)).ok();
    let id = next_object_id();
    let mut state = core_webidl::InputEventState {
        gc_slot_id: id,
        ..Default::default()
    };
    if let Some(d) = init_obj {
        if let Some(v) = get_obj_prop(scope, d, "data") {
            state.data = if v.is_null() {
                None
            } else {
                Some(to_rust_string(scope, v))
            };
        }
        state.is_composing = get_obj_prop(scope, d, "isComposing")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
        if let Some(v) = get_obj_prop(scope, d, "inputType") {
            state.input_type = to_rust_string(scope, v);
        }
    }
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::InputEventWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::INPUT_EVENT_GC_TAG }, core_webidl::InputEventWrapper>(
        scope, this, wrapper,
    );
    stamp_wrapper(scope, this, DomWrapperKind::InputEvent, id);
    init_event_slots(scope, this, &ev_type, init_obj, false);
    init_ui_slots(scope, this, init_obj);
    rv.set(this.into());
}

// --- Event property getters/setters & methods ---

fn event_get_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if !is_event_object(scope, this) {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let s = get_private_str(scope, this, "__ev_type__").unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn event_get_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if !is_event_object(scope, this) {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let v = get_private_val(scope, this, "__ev_target__").unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn event_get_current_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if !is_event_object(scope, this) {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let v = get_private_val(scope, this, "__ev_current_target__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn event_get_phase(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if !is_event_object(scope, this) {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let p = get_private_u32(scope, this, "__ev_phase__").unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, p).into());
}

fn event_get_bubbles(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let b = get_private_bool(scope, this, "__ev_bubbles__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_get_cancelable(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let b = get_private_bool(scope, this, "__ev_cancelable__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_get_default_prevented(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let b = get_private_bool(scope, this, "__ev_default_prevented__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_get_composed(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let b = get_private_bool(scope, this, "__ev_composed__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_get_is_trusted(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let b = get_private_bool(scope, this, "__ev_is_trusted__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_get_timestamp(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let v = get_private_val(scope, this, "__ev_timestamp__")
        .unwrap_or_else(|| v8::Number::new(scope, 0.0).into());
    rv.set(v);
}

fn event_get_cancel_bubble(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__ev_stop_prop__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn event_set_cancel_bubble(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if args.get(0).boolean_value(scope) {
        set_private_bool(scope, args.this(), "__ev_stop_prop__", true);
    }
}

fn event_get_return_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let prevented =
        get_private_bool(scope, args.this(), "__ev_default_prevented__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, !prevented).into());
}

fn event_set_return_value(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if !args.get(0).boolean_value(scope) {
        do_prevent_default(scope, args.this());
    }
}

fn event_composed_path(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(val) = get_private_val(scope, this, "__ev_composed_path__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        let out = v8::Array::new(scope, arr.length() as i32);
        for i in 0..arr.length() {
            if let Some(el) = arr.get_index(scope, i) {
                let _ = out.set_index(scope, i, el);
            }
        }
        rv.set(out.into());
        return;
    }
    rv.set(v8::Array::new(scope, 0).into());
}

fn event_stop_propagation(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    set_private_bool(scope, args.this(), "__ev_stop_prop__", true);
}

fn event_stop_immediate_propagation(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    set_private_bool(scope, this, "__ev_stop_prop__", true);
    set_private_bool(scope, this, "__ev_stop_imm__", true);
}

fn do_prevent_default(scope: &mut v8::PinScope<'_, '_>, ev: v8::Local<'_, v8::Object>) {
    let cancelable = get_private_bool(scope, ev, "__ev_cancelable__").unwrap_or(false);
    let in_passive = get_private_bool(scope, ev, "__ev_in_passive__").unwrap_or(false);
    if cancelable && !in_passive {
        set_private_bool(scope, ev, "__ev_default_prevented__", true);
    }
}

fn event_prevent_default(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    do_prevent_default(scope, args.this());
}

fn custom_event_get_detail(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__ev_detail__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn ui_event_get_view(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__ui_view__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn ui_event_get_detail(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let d = get_private_u32(scope, args.this(), "__ui_detail__").unwrap_or(0) as i32;
    rv.set(v8::Integer::new(scope, d).into());
}

fn mouse_get_screen_x(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.screen_x).unwrap_or(0);
    rv.set(v8::Integer::new(scope, val).into());
}

fn mouse_get_screen_y(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.screen_y).unwrap_or(0);
    rv.set(v8::Integer::new(scope, val).into());
}

fn mouse_get_client_x(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.client_x).unwrap_or(0);
    rv.set(v8::Integer::new(scope, val).into());
}

fn mouse_get_client_y(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.client_y).unwrap_or(0);
    rv.set(v8::Integer::new(scope, val).into());
}

fn mouse_get_button(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.button).unwrap_or(0);
    rv.set(v8::Integer::new(scope, i32::from(val)).into());
}

fn mouse_get_buttons(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_mouse_event_state(scope, args.this(), |s| s.buttons).unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, u32::from(val)).into());
}

fn event_get_related_target(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__ev_related_target__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn mod_get_ctrl(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__mod_ctrl__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn mod_get_shift(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__mod_shift__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn mod_get_alt(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__mod_alt__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn mod_get_meta(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__mod_meta__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn kb_get_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = core_webidl::with_keyboard_event_state(scope, args.this(), |s| s.key.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn kb_get_code(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = core_webidl::with_keyboard_event_state(scope, args.this(), |s| s.code.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn kb_get_location(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let loc =
        core_webidl::with_keyboard_event_state(scope, args.this(), |s| s.location).unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, loc).into());
}

fn kb_get_repeat(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b =
        core_webidl::with_keyboard_event_state(scope, args.this(), |s| s.repeat).unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn kb_get_is_composing(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = core_webidl::with_keyboard_event_state(scope, args.this(), |s| s.is_composing)
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn kb_get_modifier_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let key_arg = to_rust_string(scope, args.get(0));
    let this = args.this();
    let res = match key_arg.as_str() {
        "Control" => get_private_bool(scope, this, "__mod_ctrl__").unwrap_or(false),
        "Shift" => get_private_bool(scope, this, "__mod_shift__").unwrap_or(false),
        "Alt" => get_private_bool(scope, this, "__mod_alt__").unwrap_or(false),
        "Meta" => get_private_bool(scope, this, "__mod_meta__").unwrap_or(false),
        _ => false,
    };
    rv.set(v8::Boolean::new(scope, res).into());
}

fn input_get_data(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = core_webidl::with_input_event_state(scope, args.this(), |s| s.data.clone()).flatten();
    match val {
        Some(s) => rv.set(v8_str(scope, &s).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn input_get_is_composing(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = core_webidl::with_input_event_state(scope, args.this(), |s| s.is_composing)
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn input_get_input_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = core_webidl::with_input_event_state(scope, args.this(), |s| s.input_type.clone())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

// --- Listener registration & W3C EventTarget dispatch ---

fn parse_listener_options<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    opt: v8::Local<'_, v8::Value>,
) -> (bool, bool, bool, Option<v8::Local<'s, v8::Object>>) {
    if opt.is_undefined() || opt.is_null() {
        return (false, false, false, None);
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(opt)
        && !opt.is_boolean()
    {
        let capture = get_obj_prop(scope, obj, "capture")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
        let once = get_obj_prop(scope, obj, "once")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
        let passive = get_obj_prop(scope, obj, "passive")
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false);
        let signal = get_obj_prop(scope, obj, "signal")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok());
        (capture, once, passive, signal)
    } else {
        (opt.boolean_value(scope), false, false, None)
    }
}

fn get_or_init_listener_array<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    target: v8::Local<'_, v8::Object>,
) -> v8::Local<'s, v8::Array> {
    if let Some(val) = get_private_val(scope, target, "__event_listeners__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        return arr;
    }
    let arr = v8::Array::new(scope, 0);
    set_private_val(scope, target, "__event_listeners__", arr.into());
    arr
}

fn add_event_listener_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(target_id) = unwrap_event_target_id(scope, this) else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    if args.length() < 2 {
        return;
    }
    let ev_type = to_rust_string(scope, args.get(0));
    let cb_val = args.get(1);
    if cb_val.is_null() || cb_val.is_undefined() {
        return;
    }
    let is_callable_or_obj = cb_val.is_function() || cb_val.is_object();
    if !is_callable_or_obj {
        return;
    }

    let (capture, once, passive, signal_opt) = parse_listener_options(scope, args.get(2));

    // If AbortSignal is already aborted, do not register.
    if let Some(sig) = signal_opt
        && is_abort_signal(scope, sig)
        && get_private_bool(scope, sig, "__abort_aborted__").unwrap_or(false)
    {
        return;
    }

    let arr = get_or_init_listener_array(scope, this);
    let len = arr.length();
    // Deduplicate identical (type, callback, capture).
    for i in 0..len {
        if let Some(entry_val) = arr.get_index(scope, i)
            && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
        {
            let e_type = get_obj_prop(scope, entry, "type")
                .map(|v| to_rust_string(scope, v))
                .unwrap_or_default();
            let e_cap = get_obj_prop(scope, entry, "capture")
                .map(|v| v.boolean_value(scope))
                .unwrap_or(false);
            let e_cb = get_obj_prop(scope, entry, "cb");
            if e_type == ev_type
                && e_cap == capture
                && e_cb.is_some_and(|c| c.strict_equals(cb_val))
            {
                return;
            }
        }
    }

    // Also register listener slot on OilpanDomHeap when target is a Node so `dom-core`
    // tracks listener presence.
    let slot_id = if unwrap_node_id(scope, this).is_some()
        && let Some(rt) = get_runtime(scope)
    {
        let mut r = rt.0.borrow_mut();
        r.dom
            .add_listener_slot(EventTargetId(target_id), &ev_type, capture)
    } else {
        0
    };

    let entry = v8::Object::new(scope);
    let t_v = v8_str(scope, &ev_type).into();
    let cap_v = v8::Boolean::new(scope, capture).into();
    let once_v = v8::Boolean::new(scope, once).into();
    let pass_v = v8::Boolean::new(scope, passive).into();
    let slot_v = v8::BigInt::new_from_u64(scope, slot_id).into();
    set_obj_prop(scope, entry, "type", t_v);
    set_obj_prop(scope, entry, "cb", cb_val);
    set_obj_prop(scope, entry, "capture", cap_v);
    set_obj_prop(scope, entry, "once", once_v);
    set_obj_prop(scope, entry, "passive", pass_v);
    set_obj_prop(scope, entry, "slot_id", slot_v);
    let _ = arr.set_index(scope, len, entry.into());

    // Bind AbortSignal cleanup: store (target, entry) on signal's __abort_cleanups__ array.
    if let Some(sig) = signal_opt
        && is_abort_signal(scope, sig)
    {
        let cleanups = if let Some(v) = get_private_val(scope, sig, "__abort_cleanups__")
            && let Ok(a) = v8::Local::<v8::Array>::try_from(v)
        {
            a
        } else {
            let a = v8::Array::new(scope, 0);
            set_private_val(scope, sig, "__abort_cleanups__", a.into());
            a
        };
        let rec = v8::Object::new(scope);
        set_obj_prop(scope, rec, "target", this.into());
        set_obj_prop(scope, rec, "type", t_v);
        set_obj_prop(scope, rec, "cb", cb_val);
        set_obj_prop(scope, rec, "capture", cap_v);
        let idx = cleanups.length();
        let _ = cleanups.set_index(scope, idx, rec.into());
    }
}

fn remove_listener_from_target(
    scope: &mut v8::PinScope<'_, '_>,
    target: v8::Local<'_, v8::Object>,
    ev_type: &str,
    cb_val: v8::Local<'_, v8::Value>,
    capture: bool,
) {
    let Some(val) = get_private_val(scope, target, "__event_listeners__") else {
        return;
    };
    let Ok(arr) = v8::Local::<v8::Array>::try_from(val) else {
        return;
    };
    let len = arr.length();
    let new_arr = v8::Array::new(scope, 0);
    let mut new_idx = 0u32;
    let mut removed_slot: Option<u64> = None;

    for i in 0..len {
        if let Some(entry_val) = arr.get_index(scope, i)
            && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
        {
            let e_type = get_obj_prop(scope, entry, "type")
                .map(|v| to_rust_string(scope, v))
                .unwrap_or_default();
            let e_cap = get_obj_prop(scope, entry, "capture")
                .map(|v| v.boolean_value(scope))
                .unwrap_or(false);
            let e_cb = get_obj_prop(scope, entry, "cb");
            if removed_slot.is_none()
                && e_type == ev_type
                && e_cap == capture
                && e_cb.is_some_and(|c| c.strict_equals(cb_val))
            {
                removed_slot = get_obj_prop(scope, entry, "slot_id")
                    .and_then(|v| v8::Local::<v8::BigInt>::try_from(v).ok())
                    .map(|bi| bi.u64_value().0)
                    .or(Some(0));
                continue;
            }
            let _ = new_arr.set_index(scope, new_idx, entry.into());
            new_idx += 1;
        }
    }
    set_private_val(scope, target, "__event_listeners__", new_arr.into());

    if let Some(slot_id) = removed_slot
        && slot_id > 0
        && let Some(nid) = unwrap_node_id(scope, target)
        && let Some(rt) = get_runtime(scope)
    {
        let mut r = rt.0.borrow_mut();
        r.dom.remove_listener_slot(EventTargetId(nid.0), slot_id);
    }
}

fn remove_event_listener_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if unwrap_event_target_id(scope, this).is_none() || args.length() < 2 {
        return;
    }
    let ev_type = to_rust_string(scope, args.get(0));
    let cb_val = args.get(1);
    if cb_val.is_null() || cb_val.is_undefined() {
        return;
    }
    let (capture, _, _, _) = parse_listener_options(scope, args.get(2));
    remove_listener_from_target(scope, this, &ev_type, cb_val, capture);
}

fn invoke_js_listener(
    scope: &mut v8::PinScope<'_, '_>,
    current_target: v8::Local<'_, v8::Object>,
    event_obj: v8::Local<'_, v8::Object>,
    entry: v8::Local<'_, v8::Object>,
) {
    let Some(cb_val) = get_obj_prop(scope, entry, "cb") else {
        return;
    };
    let passive = get_obj_prop(scope, entry, "passive")
        .map(|v| v.boolean_value(scope))
        .unwrap_or(false);

    if passive {
        set_private_bool(scope, event_obj, "__ev_in_passive__", true);
    }

    if let Ok(func) = v8::Local::<v8::Function>::try_from(cb_val) {
        let _ = func.call(scope, current_target.into(), &[event_obj.into()]);
    } else if let Ok(listener_obj) = v8::Local::<v8::Object>::try_from(cb_val) {
        let k = v8_str(scope, "handleEvent");
        if let Some(he_val) = listener_obj.get(scope, k.into())
            && let Ok(he_fn) = v8::Local::<v8::Function>::try_from(he_val)
        {
            let _ = he_fn.call(scope, listener_obj.into(), &[event_obj.into()]);
        }
    }

    if passive {
        set_private_bool(scope, event_obj, "__ev_in_passive__", false);
    }
}

fn collect_matching_entries<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    target: v8::Local<'_, v8::Object>,
    ev_type: &str,
    capture_filter: Option<bool>,
) -> Vec<v8::Local<'s, v8::Object>> {
    let Some(val) = get_private_val(scope, target, "__event_listeners__") else {
        return Vec::new();
    };
    let Ok(arr) = v8::Local::<v8::Array>::try_from(val) else {
        return Vec::new();
    };
    let mut matched = Vec::new();
    for i in 0..arr.length() {
        if let Some(entry_val) = arr.get_index(scope, i)
            && let Ok(entry) = v8::Local::<v8::Object>::try_from(entry_val)
        {
            let e_type = get_obj_prop(scope, entry, "type")
                .map(|v| to_rust_string(scope, v))
                .unwrap_or_default();
            let e_cap = get_obj_prop(scope, entry, "capture")
                .map(|v| v.boolean_value(scope))
                .unwrap_or(false);
            if e_type == ev_type && capture_filter.is_none_or(|c| c == e_cap) {
                matched.push(entry);
            }
        }
    }
    matched
}

/// Computes the W3C DOM event propagation path `[root, ..., parent, target]` including
/// ShadowRoot crossings & retargeting rules.
/// Returns `(path_wrappers, retargeted_targets_per_entry)` in root->target order.
fn build_js_propagation_path<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    target_in: v8::Local<'_, v8::Object>,
    composed: bool,
) -> Vec<(v8::Local<'s, v8::Object>, v8::Local<'s, v8::Object>)> {
    let target = v8::Local::new(scope, target_in);
    // Check if target is a Node in DocumentTree (or ShadowRoot).
    let Some(target_nid) = unwrap_node_id(scope, target) else {
        return vec![(target, target)];
    };

    // Walk up via dom_tree + shadow host pointers.
    let mut chain_nids: Vec<(NodeId, bool)> = Vec::new(); // (node_id, is_shadow_root)
    let mut cur = Some(target_nid);
    let mut visited = 0usize;

    while let Some(nid) = cur {
        if visited > 65_536 {
            break;
        }
        visited += 1;
        let wrapper = crate::core_dom::dom_tree::get_or_create_node_wrapper(scope, nid);
        let is_shadow = wrapper.is_some_and(|w| {
            get_private_u32(scope, w, "__core_dom_kind__")
                == Some(DomWrapperKind::ShadowRoot as u32)
        });
        chain_nids.push((nid, is_shadow));

        // Check parent in DocumentTree
        let parent_nid = get_runtime(scope).and_then(|rt| rt.0.borrow().dom.parent(nid));
        if parent_nid.is_some() {
            cur = parent_nid;
        } else if is_shadow {
            if !composed {
                // Non-composed events stop at ShadowRoot!
                break;
            }
            // Cross ShadowRoot -> host element
            cur = wrapper
                .and_then(|w| get_private_val(scope, w, "__shadow_host__"))
                .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                .and_then(|host| unwrap_node_id(scope, host));
        } else {
            cur = None;
        }
    }

    // Reverse to [root, ..., parent, target]
    chain_nids.reverse();

    // Compute retargeted `event.target` for each hop: when crossing out of a ShadowRoot,
    // target becomes the shadow host of the outermost shadow boundary enclosing target
    // relative to that node.
    let mut out = Vec::with_capacity(chain_nids.len());
    // Identify shadow-root segments from root to target:
    // Collect shadow hosts crossed AFTER a given index (i.e. closer to target).
    let mut shadow_hosts_from_root: Vec<(usize, NodeId)> = Vec::new();
    for i in 0..chain_nids.len() {
        if chain_nids[i].1 && i > 0 {
            shadow_hosts_from_root.push((i, chain_nids[i - 1].0));
        }
    }

    for (idx, &(nid, _)) in chain_nids.iter().enumerate() {
        let Some(cur_wrapper) = crate::core_dom::dom_tree::get_or_create_node_wrapper(scope, nid)
        else {
            continue;
        };
        // Find the outermost shadow root index > idx (i.e. node `idx` is outside that shadow tree).
        let retargeted_nid = shadow_hosts_from_root
            .iter()
            .find(|&&(sr_idx, _)| idx < sr_idx)
            .map(|&(_, host_nid)| host_nid)
            .unwrap_or(target_nid);
        let retargeted_obj = if retargeted_nid == target_nid {
            target
        } else {
            crate::core_dom::dom_tree::get_or_create_node_wrapper(scope, retargeted_nid)
                .unwrap_or(target)
        };
        out.push((cur_wrapper, retargeted_obj));
    }

    if out.is_empty() {
        out.push((target, target));
    }
    out
}

/// Dispatches an `Event` JS object at `target` through Capturing -> AtTarget -> Bubbling.
pub fn dispatch_event_on_target(
    scope: &mut v8::PinScope<'_, '_>,
    target: v8::Local<'_, v8::Object>,
    event_obj: v8::Local<'_, v8::Object>,
) -> Result<bool, &'static str> {
    if !is_event_object(scope, event_obj) {
        return Err("TypeError: parameter 1 is not of type 'Event'.");
    }
    if get_private_bool(scope, event_obj, "__ev_dispatching__").unwrap_or(false) {
        return Err("InvalidStateError: The event is already being dispatched.");
    }
    let ev_type = get_private_str(scope, event_obj, "__ev_type__").unwrap_or_default();
    if ev_type.is_empty() {
        return Err("InvalidStateError: The event has not been initialized.");
    }

    let bubbles = get_private_bool(scope, event_obj, "__ev_bubbles__").unwrap_or(false);
    let composed = get_private_bool(scope, event_obj, "__ev_composed__").unwrap_or(false);

    set_private_bool(scope, event_obj, "__ev_dispatching__", true);
    set_private_bool(scope, event_obj, "__ev_stop_prop__", false);
    set_private_bool(scope, event_obj, "__ev_stop_imm__", false);

    let path = build_js_propagation_path(scope, target, composed);
    let target_idx = path.len() - 1;

    // Populate composedPath() array (`target -> ... -> root`, matching W3C DOM).
    let cp_arr = v8::Array::new(scope, path.len() as i32);
    for (idx, (node_obj, _)) in path.iter().rev().enumerate() {
        let _ = cp_arr.set_index(scope, idx as u32, (*node_obj).into());
    }
    set_private_val(scope, event_obj, "__ev_composed_path__", cp_arr.into());

    // Phase 1: Capturing (root -> ... -> parent, excluding target)
    for &(cur_target, retargeted) in &path[..target_idx] {
        if get_private_bool(scope, event_obj, "__ev_stop_prop__").unwrap_or(false) {
            break;
        }
        set_private_u32(scope, event_obj, "__ev_phase__", 1);
        set_private_val(scope, event_obj, "__ev_target__", retargeted.into());
        set_private_val(scope, event_obj, "__ev_current_target__", cur_target.into());

        let listeners = collect_matching_entries(scope, cur_target, &ev_type, Some(true));
        for entry in listeners {
            if get_private_bool(scope, event_obj, "__ev_stop_imm__").unwrap_or(false) {
                break;
            }
            if get_obj_prop(scope, entry, "once").is_some_and(|v| v.boolean_value(scope))
                && let Some(cb) = get_obj_prop(scope, entry, "cb")
            {
                remove_listener_from_target(scope, cur_target, &ev_type, cb, true);
            }
            invoke_js_listener(scope, cur_target, event_obj, entry);
        }
    }

    // Phase 2: AtTarget
    if !get_private_bool(scope, event_obj, "__ev_stop_prop__").unwrap_or(false) {
        let (cur_target, retargeted) = path[target_idx];
        set_private_u32(scope, event_obj, "__ev_phase__", 2);
        set_private_val(scope, event_obj, "__ev_target__", retargeted.into());
        set_private_val(scope, event_obj, "__ev_current_target__", cur_target.into());

        let listeners = collect_matching_entries(scope, cur_target, &ev_type, None);
        for entry in listeners {
            if get_private_bool(scope, event_obj, "__ev_stop_imm__").unwrap_or(false) {
                break;
            }
            let cap = get_obj_prop(scope, entry, "capture")
                .map(|v| v.boolean_value(scope))
                .unwrap_or(false);
            if get_obj_prop(scope, entry, "once").is_some_and(|v| v.boolean_value(scope))
                && let Some(cb) = get_obj_prop(scope, entry, "cb")
            {
                remove_listener_from_target(scope, cur_target, &ev_type, cb, cap);
            }
            invoke_js_listener(scope, cur_target, event_obj, entry);
        }
    }

    // Phase 3: Bubbling (parent -> ... -> root)
    if bubbles && !get_private_bool(scope, event_obj, "__ev_stop_prop__").unwrap_or(false) {
        for &(cur_target, retargeted) in path[..target_idx].iter().rev() {
            if get_private_bool(scope, event_obj, "__ev_stop_prop__").unwrap_or(false) {
                break;
            }
            set_private_u32(scope, event_obj, "__ev_phase__", 3);
            set_private_val(scope, event_obj, "__ev_target__", retargeted.into());
            set_private_val(scope, event_obj, "__ev_current_target__", cur_target.into());

            let listeners = collect_matching_entries(scope, cur_target, &ev_type, Some(false));
            for entry in listeners {
                if get_private_bool(scope, event_obj, "__ev_stop_imm__").unwrap_or(false) {
                    break;
                }
                if get_obj_prop(scope, entry, "once").is_some_and(|v| v.boolean_value(scope))
                    && let Some(cb) = get_obj_prop(scope, entry, "cb")
                {
                    remove_listener_from_target(scope, cur_target, &ev_type, cb, false);
                }
                invoke_js_listener(scope, cur_target, event_obj, entry);
            }
        }
    }

    set_private_u32(scope, event_obj, "__ev_phase__", 0);
    let null_v: v8::Local<v8::Value> = v8::null(scope).into();
    set_private_val(scope, event_obj, "__ev_current_target__", null_v);
    let empty_arr = v8::Array::new(scope, 0);
    set_private_val(scope, event_obj, "__ev_composed_path__", empty_arr.into());
    set_private_bool(scope, event_obj, "__ev_dispatching__", false);

    let default_prevented =
        get_private_bool(scope, event_obj, "__ev_default_prevented__").unwrap_or(false);
    Ok(!default_prevented)
}

fn dispatch_event_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if unwrap_event_target_id(scope, this).is_none() {
        throw_type_error(scope, "Illegal invocation");
        return;
    }
    let Ok(ev_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "Failed to execute 'dispatchEvent': parameter 1 is not of type 'Event'.",
        );
        return;
    };
    match dispatch_event_on_target(scope, this, ev_obj) {
        Ok(not_canceled) => rv.set(v8::Boolean::new(scope, not_canceled).into()),
        Err(msg) if msg.starts_with("InvalidStateError:") => {
            throw_dom_exception(scope, "InvalidStateError", msg);
        }
        Err(msg) => {
            throw_type_error(scope, msg);
        }
    }
}

// --- AbortController & AbortSignal ---

fn is_abort_signal(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> bool {
    get_private_u32(scope, obj, "__core_dom_kind__") == Some(DomWrapperKind::AbortSignal as u32)
}

fn create_abort_signal_instance<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reg: &TemplateRegistry,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = reg.get(scope, "AbortSignal")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let id = next_object_id();
    let mut state = core_webidl::AbortSignalState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(obj.into()));
    let wrapper = core_webidl::AbortSignalWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::ABORT_SIGNAL_GC_TAG }, core_webidl::AbortSignalWrapper>(
        scope, obj, wrapper,
    );
    stamp_wrapper(scope, obj, DomWrapperKind::AbortSignal, id);
    set_private_bool(scope, obj, "__abort_aborted__", false);
    Some(obj)
}

pub fn trigger_abort_signal(
    scope: &mut v8::PinScope<'_, '_>,
    reg: &TemplateRegistry,
    sig: v8::Local<'_, v8::Object>,
    reason: Option<v8::Local<'_, v8::Value>>,
) {
    if get_private_bool(scope, sig, "__abort_aborted__").unwrap_or(false) {
        return;
    }
    let resolved_reason = match reason {
        Some(r) if !r.is_undefined() => r,
        _ => create_dom_exception(scope, "AbortError", "signal is aborted without reason"),
    };
    set_private_bool(scope, sig, "__abort_aborted__", true);
    set_private_val(scope, sig, "__abort_reason__", resolved_reason);

    // Run listener cleanups attached to this AbortSignal.
    if let Some(val) = get_private_val(scope, sig, "__abort_cleanups__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        for i in 0..arr.length() {
            if let Some(rec_v) = arr.get_index(scope, i)
                && let Ok(rec) = v8::Local::<v8::Object>::try_from(rec_v)
                && let Some(target) = get_obj_prop(scope, rec, "target")
                    .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                && let Some(t) = get_obj_prop(scope, rec, "type").map(|v| to_rust_string(scope, v))
                && let Some(cb) = get_obj_prop(scope, rec, "cb")
            {
                let cap = get_obj_prop(scope, rec, "capture")
                    .map(|v| v.boolean_value(scope))
                    .unwrap_or(false);
                remove_listener_from_target(scope, target, &t, cb, cap);
            }
        }
    }

    // Cascade to dependent AbortSignal.any() signals.
    if let Some(val) = get_private_val(scope, sig, "__abort_dependents__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        for i in 0..arr.length() {
            if let Some(dep_v) = arr.get_index(scope, i)
                && let Ok(dep) = v8::Local::<v8::Object>::try_from(dep_v)
            {
                trigger_abort_signal(scope, reg, dep, Some(resolved_reason));
            }
        }
    }

    // Invoke `onabort` and dispatch `abort` Event.
    if let Some(ev) = create_event_instance(scope, reg, "abort", false, false, false, true) {
        if let Some(onabort_val) = get_private_val(scope, sig, "__abort_onabort__")
            && let Ok(func) = v8::Local::<v8::Function>::try_from(onabort_val)
        {
            set_private_val(scope, ev, "__ev_target__", sig.into());
            set_private_val(scope, ev, "__ev_current_target__", sig.into());
            set_private_u32(scope, ev, "__ev_phase__", 2);
            let _ = func.call(scope, sig.into(), &[ev.into()]);
        }
        let _ = dispatch_event_on_target(scope, sig, ev);
    }
}

fn abort_controller_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(
            scope,
            "Failed to construct 'AbortController': Please use the 'new' operator.",
        );
        return;
    }
    let this = args.this();
    let id = next_object_id();
    let mut state = core_webidl::AbortControllerState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(this.into()));
    let wrapper = core_webidl::AbortControllerWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<
        { core_webidl::ABORT_CONTROLLER_GC_TAG },
        core_webidl::AbortControllerWrapper,
    >(scope, this, wrapper);

    // Create associated AbortSignal using global AbortSignal template or isolate slot.
    let global = scope.get_current_context().global(scope);
    let sig_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    let _ = sig_tmpl;
    if let Some(reg_ref) = scope.get_slot::<TemplateRegistryWrapper>() {
        let reg = reg_ref.clone();
        if let Some(sig) = create_abort_signal_instance(scope, &reg.0) {
            set_private_val(scope, this, "__ac_signal__", sig.into());
        }
    } else {
        // Fallback: create AbortSignal from global.AbortSignal prototype if TemplateRegistryWrapper isn't slotted
        let sig_obj = make_abort_signal_from_global(scope, global);
        if let Some(sig) = sig_obj {
            set_private_val(scope, this, "__ac_signal__", sig.into());
        }
    }
    rv.set(this.into());
}

/// Safe clonable wrapper around `std::rc::Rc<TemplateRegistry>` stored in `Isolate` slot if needed.
#[derive(Clone)]
pub struct TemplateRegistryWrapper(pub std::rc::Rc<TemplateRegistry>);

fn make_abort_signal_from_global<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    global: v8::Local<'_, v8::Object>,
) -> Option<v8::Local<'s, v8::Object>> {
    let tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    let sig_k = v8_str(scope, "AbortSignal");
    if let Some(ctor_v) = global.get(scope, sig_k.into())
        && let Ok(ctor) = v8::Local::<v8::Object>::try_from(ctor_v)
    {
        let proto_k = v8_str(scope, "prototype");
        if let Some(proto_v) = ctor.get(scope, proto_k.into()) {
            let _ = obj.set_prototype(scope, proto_v);
        }
    }
    let id = next_object_id();
    let mut state = core_webidl::AbortSignalState {
        gc_slot_id: id,
        ..Default::default()
    };
    state.js_wrapper.reset(scope, Some(obj.into()));
    let wrapper = core_webidl::AbortSignalWrapper {
        inner: v8::cppgc::GcCell::new(state),
        lifecycle: take_core_lifecycle(scope),
    };
    allocate_and_wrap::<{ core_webidl::ABORT_SIGNAL_GC_TAG }, core_webidl::AbortSignalWrapper>(
        scope, obj, wrapper,
    );
    stamp_wrapper(scope, obj, DomWrapperKind::AbortSignal, id);
    set_private_bool(scope, obj, "__abort_aborted__", false);
    Some(obj)
}

fn make_event_from_global<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ev_type: &str,
) -> Option<v8::Local<'s, v8::Object>> {
    let global = scope.get_current_context().global(scope);
    let ev_k = v8_str(scope, "Event");
    let ctor_v = global.get(scope, ev_k.into())?;
    let ctor = v8::Local::<v8::Function>::try_from(ctor_v).ok()?;
    let t = v8_str(scope, ev_type).into();
    let obj = ctor.new_instance(scope, &[t])?;
    set_private_bool(scope, obj, "__ev_is_trusted__", true);
    Some(obj)
}

fn abort_controller_get_signal(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ac_signal__") {
        rv.set(v);
    } else {
        rv.set(v8::undefined(scope).into());
    }
}

fn abort_controller_abort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(sig_v) = get_private_val(scope, args.this(), "__ac_signal__") else {
        return;
    };
    let Ok(sig) = v8::Local::<v8::Object>::try_from(sig_v) else {
        return;
    };
    let reason = if args.length() >= 1 && !args.get(0).is_undefined() {
        Some(args.get(0))
    } else {
        None
    };
    trigger_abort_signal_without_reg(scope, sig, reason);
}

fn trigger_abort_signal_without_reg(
    scope: &mut v8::PinScope<'_, '_>,
    sig: v8::Local<'_, v8::Object>,
    reason: Option<v8::Local<'_, v8::Value>>,
) {
    if get_private_bool(scope, sig, "__abort_aborted__").unwrap_or(false) {
        return;
    }
    let resolved_reason = match reason {
        Some(r) if !r.is_undefined() => r,
        _ => create_dom_exception(scope, "AbortError", "signal is aborted without reason"),
    };
    set_private_bool(scope, sig, "__abort_aborted__", true);
    set_private_val(scope, sig, "__abort_reason__", resolved_reason);

    if let Some(val) = get_private_val(scope, sig, "__abort_cleanups__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        for i in 0..arr.length() {
            if let Some(rec_v) = arr.get_index(scope, i)
                && let Ok(rec) = v8::Local::<v8::Object>::try_from(rec_v)
                && let Some(target) = get_obj_prop(scope, rec, "target")
                    .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                && let Some(t) = get_obj_prop(scope, rec, "type").map(|v| to_rust_string(scope, v))
                && let Some(cb) = get_obj_prop(scope, rec, "cb")
            {
                let cap = get_obj_prop(scope, rec, "capture")
                    .map(|v| v.boolean_value(scope))
                    .unwrap_or(false);
                remove_listener_from_target(scope, target, &t, cb, cap);
            }
        }
    }

    if let Some(val) = get_private_val(scope, sig, "__abort_dependents__")
        && let Ok(arr) = v8::Local::<v8::Array>::try_from(val)
    {
        for i in 0..arr.length() {
            if let Some(dep_v) = arr.get_index(scope, i)
                && let Ok(dep) = v8::Local::<v8::Object>::try_from(dep_v)
            {
                trigger_abort_signal_without_reg(scope, dep, Some(resolved_reason));
            }
        }
    }

    if let Some(ev) = make_event_from_global(scope, "abort") {
        if let Some(onabort_val) = get_private_val(scope, sig, "__abort_onabort__")
            && let Ok(func) = v8::Local::<v8::Function>::try_from(onabort_val)
        {
            set_private_val(scope, ev, "__ev_target__", sig.into());
            set_private_val(scope, ev, "__ev_current_target__", sig.into());
            set_private_u32(scope, ev, "__ev_phase__", 2);
            let _ = func.call(scope, sig.into(), &[ev.into()]);
        }
        let _ = dispatch_event_on_target(scope, sig, ev);
    }
}

fn abort_signal_get_aborted(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__abort_aborted__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn abort_signal_get_reason(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__abort_reason__")
        .unwrap_or_else(|| v8::undefined(scope).into());
    rv.set(v);
}

fn abort_signal_get_onabort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__abort_onabort__")
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(v);
}

fn abort_signal_set_onabort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    set_private_val(scope, args.this(), "__abort_onabort__", args.get(0));
}

fn abort_signal_throw_if_aborted(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__abort_aborted__").unwrap_or(false) {
        let reason = get_private_val(scope, this, "__abort_reason__").unwrap_or_else(|| {
            create_dom_exception(scope, "AbortError", "signal is aborted without reason")
        });
        scope.throw_exception(reason);
    }
}

fn abort_signal_static_abort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let global = scope.get_current_context().global(scope);
    if let Some(sig) = make_abort_signal_from_global(scope, global) {
        let reason = if args.length() >= 1 && !args.get(0).is_undefined() {
            args.get(0)
        } else {
            create_dom_exception(scope, "AbortError", "signal is aborted without reason")
        };
        set_private_bool(scope, sig, "__abort_aborted__", true);
        set_private_val(scope, sig, "__abort_reason__", reason);
        rv.set(sig.into());
    }
}

fn abort_signal_static_timeout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let global = scope.get_current_context().global(scope);
    let _ms = args.get(0).number_value(scope).unwrap_or(0.0);
    if let Some(sig) = make_abort_signal_from_global(scope, global) {
        rv.set(sig.into());
    }
}

fn abort_signal_static_any(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let global = scope.get_current_context().global(scope);
    let Some(composite) = make_abort_signal_from_global(scope, global) else {
        return;
    };
    let Ok(arr) = v8::Local::<v8::Array>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "AbortSignal.any requires a sequence of AbortSignal objects.",
        );
        return;
    };
    for i in 0..arr.length() {
        if let Some(item_v) = arr.get_index(scope, i)
            && let Ok(sig) = v8::Local::<v8::Object>::try_from(item_v)
            && is_abort_signal(scope, sig)
        {
            if get_private_bool(scope, sig, "__abort_aborted__").unwrap_or(false) {
                let reason = get_private_val(scope, sig, "__abort_reason__");
                trigger_abort_signal_without_reg(scope, composite, reason);
                break;
            }
            let deps = if let Some(v) = get_private_val(scope, sig, "__abort_dependents__")
                && let Ok(a) = v8::Local::<v8::Array>::try_from(v)
            {
                a
            } else {
                let a = v8::Array::new(scope, 0);
                set_private_val(scope, sig, "__abort_dependents__", a.into());
                a
            };
            let idx = deps.length();
            let _ = deps.set_index(scope, idx, composite.into());
        }
    }
    rv.set(composite.into());
}
