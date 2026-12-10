//! Shared safe V8 helpers, `Private` slot accessors, `DOMException`, and `RealmRuntime` utilities.

use std::sync::atomic::{AtomicU64, Ordering};

use browser_abi::dom::NodeId;

use crate::bridge::RealmRuntimeHandle;
use crate::core_webidl;

static NEXT_PRIVATE_OBJECT_ID: AtomicU64 = AtomicU64::new(100_000);

/// Allocates a process-unique non-zero ID for non-Node `EventTarget`s and internal wrappers.
pub fn next_object_id() -> u64 {
    NEXT_PRIVATE_OBJECT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Discriminator stored in an unforgeable `v8::Private` slot to support safe base-class
/// prototype dispatch across `cppgc` inheritance hierarchies (`EventTarget -> Node -> Element`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DomWrapperKind {
    EventTarget = 1,
    Window = 2,
    AbortSignal = 3,
    MessagePort = 4,
    Performance = 5,
    Document = 10,
    DocumentFragment = 11,
    ShadowRoot = 12,
    Element = 13,
    HtmlElement = 14,
    HtmlTemplateElement = 15,
    HtmlSlotElement = 16,
    Text = 17,
    Comment = 18,
    DocumentType = 19,
    Attr = 20,
    Event = 30,
    CustomEvent = 31,
    UiEvent = 32,
    MouseEvent = 33,
    KeyboardEvent = 34,
    FocusEvent = 35,
    InputEvent = 36,
    DomException = 40,
    DomRectReadOnly = 41,
    DomRect = 42,
    Range = 43,
}

impl DomWrapperKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            1 => Self::EventTarget,
            2 => Self::Window,
            3 => Self::AbortSignal,
            4 => Self::MessagePort,
            5 => Self::Performance,
            10 => Self::Document,
            11 => Self::DocumentFragment,
            12 => Self::ShadowRoot,
            13 => Self::Element,
            14 => Self::HtmlElement,
            15 => Self::HtmlTemplateElement,
            16 => Self::HtmlSlotElement,
            17 => Self::Text,
            18 => Self::Comment,
            19 => Self::DocumentType,
            20 => Self::Attr,
            30 => Self::Event,
            31 => Self::CustomEvent,
            32 => Self::UiEvent,
            33 => Self::MouseEvent,
            34 => Self::KeyboardEvent,
            35 => Self::FocusEvent,
            36 => Self::InputEvent,
            40 => Self::DomException,
            41 => Self::DomRectReadOnly,
            42 => Self::DomRect,
            43 => Self::Range,
            _ => return None,
        })
    }

    pub fn is_node(self) -> bool {
        matches!(
            self,
            Self::Document
                | Self::DocumentFragment
                | Self::ShadowRoot
                | Self::Element
                | Self::HtmlElement
                | Self::HtmlTemplateElement
                | Self::HtmlSlotElement
                | Self::Text
                | Self::Comment
                | Self::DocumentType
                | Self::Attr
        )
    }

    pub fn is_element(self) -> bool {
        matches!(
            self,
            Self::Element | Self::HtmlElement | Self::HtmlTemplateElement | Self::HtmlSlotElement
        )
    }

    pub fn is_event(self) -> bool {
        matches!(
            self,
            Self::Event
                | Self::CustomEvent
                | Self::UiEvent
                | Self::MouseEvent
                | Self::KeyboardEvent
                | Self::FocusEvent
                | Self::InputEvent
        )
    }
}

#[inline]
pub fn v8_str<'s>(scope: &mut v8::PinScope<'s, '_>, s: &str) -> v8::Local<'s, v8::String> {
    v8::String::new(scope, s).unwrap_or_else(|| v8::String::empty(scope))
}

#[inline]
pub fn to_rust_string(scope: &mut v8::PinScope<'_, '_>, val: v8::Local<'_, v8::Value>) -> String {
    val.to_rust_string_lossy(scope)
}

pub fn private_key<'s>(scope: &mut v8::PinScope<'s, '_>, name: &str) -> v8::Local<'s, v8::Private> {
    let key = v8_str(scope, name);
    v8::Private::for_api(scope, Some(key))
}

pub fn set_private_val(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: v8::Local<'_, v8::Value>,
) {
    let key = private_key(scope, name);
    let _ = obj.set_private(scope, key, val);
}

pub fn get_private_val<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<v8::Local<'s, v8::Value>> {
    let key = private_key(scope, name);
    obj.get_private(scope, key).filter(|v| !v.is_undefined())
}

pub fn set_private_u32(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: u32,
) {
    let v = v8::Integer::new_from_unsigned(scope, val).into();
    set_private_val(scope, obj, name, v);
}

pub fn get_private_u32(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<u32> {
    get_private_val(scope, obj, name).and_then(|v| v.uint32_value(scope))
}

pub fn set_private_u64(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: u64,
) {
    let v = v8::BigInt::new_from_u64(scope, val).into();
    set_private_val(scope, obj, name, v);
}

pub fn get_private_u64(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<u64> {
    get_private_val(scope, obj, name).and_then(|v| {
        if let Ok(bi) = v8::Local::<v8::BigInt>::try_from(v) {
            Some(bi.u64_value().0)
        } else {
            v.integer_value(scope).map(|n| n as u64)
        }
    })
}

pub fn set_private_bool(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: bool,
) {
    let v = v8::Boolean::new(scope, val).into();
    set_private_val(scope, obj, name, v);
}

pub fn get_private_bool(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<bool> {
    get_private_val(scope, obj, name).map(|v| v.boolean_value(scope))
}

pub fn set_private_str(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: &str,
) {
    let v = v8_str(scope, val).into();
    set_private_val(scope, obj, name, v);
}

pub fn get_private_str(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<String> {
    get_private_val(scope, obj, name).map(|v| to_rust_string(scope, v))
}

pub fn get_runtime(scope: &mut v8::PinScope<'_, '_>) -> Option<RealmRuntimeHandle> {
    RealmRuntimeHandle::from_isolate(scope)
}

/// Records a wrapper spawn on `RealmRuntime.lifecycle_counters` and returns a
/// `core_webidl::WrapperLifecycleCounters` sharing the same `trace_calls`/`drop_calls` atomics.
pub fn take_core_lifecycle(
    scope: &mut v8::PinScope<'_, '_>,
) -> Option<core_webidl::WrapperLifecycleCounters> {
    let rt = get_runtime(scope)?;
    let lc = &rt.0.borrow().lifecycle_counters;
    lc.record_spawn();
    Some(core_webidl::WrapperLifecycleCounters {
        trace_calls: lc.trace_calls.clone(),
        drop_calls: lc.drop_calls.clone(),
    })
}

pub fn throw_type_error(scope: &mut v8::PinScope<'_, '_>, msg: &str) {
    let s = v8_str(scope, msg);
    let exc = v8::Exception::type_error(scope, s);
    scope.throw_exception(exc);
}

pub fn throw_range_error(scope: &mut v8::PinScope<'_, '_>, msg: &str) {
    let s = v8_str(scope, msg);
    let exc = v8::Exception::range_error(scope, s);
    scope.throw_exception(exc);
}

pub fn throw_error(scope: &mut v8::PinScope<'_, '_>, msg: &str) {
    let s = v8_str(scope, msg);
    let exc = v8::Exception::error(scope, s);
    scope.throw_exception(exc);
}

pub fn dom_exception_code(name: &str) -> u16 {
    match name {
        "IndexSizeError" => 1,
        "HierarchyRequestError" => 3,
        "WrongDocumentError" => 4,
        "InvalidCharacterError" => 5,
        "NoModificationAllowedError" => 7,
        "NotFoundError" => 8,
        "NotSupportedError" => 9,
        "InUseAttributeError" => 10,
        "InvalidStateError" => 11,
        "SyntaxError" => 12,
        "InvalidModificationError" => 13,
        "NamespaceError" => 14,
        "InvalidAccessError" => 15,
        "TypeMismatchError" => 17,
        "SecurityError" => 18,
        "NetworkError" => 19,
        "AbortError" => 20,
        "URLMismatchError" => 21,
        "QuotaExceededError" => 22,
        "TimeoutError" => 23,
        "InvalidNodeTypeError" => 24,
        "DataCloneError" => 25,
        _ => 0,
    }
}

pub fn create_dom_exception<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    message: &str,
) -> v8::Local<'s, v8::Value> {
    let global = scope.get_current_context().global(scope);
    let ctor_key = v8_str(scope, "DOMException");
    if let Some(ctor_val) = global.get(scope, ctor_key.into())
        && let Ok(ctor) = v8::Local::<v8::Function>::try_from(ctor_val)
    {
        let msg_v = v8_str(scope, message).into();
        let name_v = v8_str(scope, name).into();
        if let Some(inst) = ctor.new_instance(scope, &[msg_v, name_v]) {
            return inst.into();
        }
    }
    let msg_v = v8_str(scope, message);
    let err = v8::Exception::error(scope, msg_v);
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(err) {
        let name_k = v8_str(scope, "name");
        let name_v = v8_str(scope, name);
        let _ = obj.set(scope, name_k.into(), name_v.into());
        let code_k = v8_str(scope, "code");
        let code_v = v8::Integer::new_from_unsigned(scope, u32::from(dom_exception_code(name)));
        let _ = obj.set(scope, code_k.into(), code_v.into());
    }
    err
}

pub fn throw_dom_exception(scope: &mut v8::PinScope<'_, '_>, name: &str, message: &str) {
    let exc = create_dom_exception(scope, name, message);
    scope.throw_exception(exc);
}

pub fn set_proto_method(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let k = v8_str(scope, name);
    let fn_tmpl = v8::FunctionTemplate::new(scope, cb);
    proto.set(k.into(), fn_tmpl.into());
}

pub fn set_static_method(
    scope: &mut v8::PinScope<'_, '_>,
    tmpl: v8::Local<'_, v8::FunctionTemplate>,
    name: &str,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let k = v8_str(scope, name);
    let fn_tmpl = v8::FunctionTemplate::new(scope, cb);
    tmpl.set(k.into(), fn_tmpl.into());
}

pub fn set_proto_accessor(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    getter: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let k = v8_str(scope, name);
    let g = v8::FunctionTemplate::new(scope, getter);
    proto.set_accessor_property(k.into(), Some(g), None, v8::PropertyAttribute::NONE);
}

pub fn set_proto_accessor_rw(
    scope: &mut v8::PinScope<'_, '_>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    getter: impl v8::MapFnTo<v8::FunctionCallback>,
    setter: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let k = v8_str(scope, name);
    let g = v8::FunctionTemplate::new(scope, getter);
    let s = v8::FunctionTemplate::new(scope, setter);
    proto.set_accessor_property(k.into(), Some(g), Some(s), v8::PropertyAttribute::NONE);
}

pub fn set_const_u32(
    scope: &mut v8::PinScope<'_, '_>,
    tmpl: v8::Local<'_, v8::FunctionTemplate>,
    proto: v8::Local<'_, v8::ObjectTemplate>,
    name: &str,
    val: u32,
) {
    let k = v8_str(scope, name);
    let v: v8::Local<v8::Data> = v8::Integer::new_from_unsigned(scope, val).into();
    tmpl.set_with_attr(
        k.into(),
        v,
        v8::PropertyAttribute::READ_ONLY | v8::PropertyAttribute::DONT_DELETE,
    );
    proto.set_with_attr(
        k.into(),
        v,
        v8::PropertyAttribute::READ_ONLY | v8::PropertyAttribute::DONT_DELETE,
    );
}

pub fn get_obj_prop<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
) -> Option<v8::Local<'s, v8::Value>> {
    let k = v8_str(scope, name);
    obj.get(scope, k.into()).filter(|v| !v.is_undefined())
}

pub fn set_obj_prop(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    val: v8::Local<'_, v8::Value>,
) {
    let k = v8_str(scope, name);
    let _ = obj.set(scope, k.into(), val);
}

/// Validates that `obj` is a genuine `cppgc`-wrapped core DOM object matching `kind`
/// and returns its `(DomWrapperKind, slot_id)`.
pub fn verify_wrapper_kind(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<(DomWrapperKind, u64)> {
    let raw_kind = get_private_u32(scope, obj, "__core_dom_kind__")?;
    let kind = DomWrapperKind::from_u32(raw_kind)?;
    let verified = match kind {
        DomWrapperKind::EventTarget => {
            core_webidl::with_event_target_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Window => core_webidl::with_window_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::AbortSignal => {
            core_webidl::with_abort_signal_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::MessagePort => {
            core_webidl::with_message_port_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Performance => {
            core_webidl::with_performance_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Document => core_webidl::with_document_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::DocumentFragment => {
            core_webidl::with_document_fragment_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::ShadowRoot => {
            core_webidl::with_shadow_root_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Element => core_webidl::with_element_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::HtmlElement => {
            core_webidl::with_html_element_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::HtmlTemplateElement => {
            core_webidl::with_html_template_element_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::HtmlSlotElement => {
            core_webidl::with_html_slot_element_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Text => core_webidl::with_text_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::Comment => core_webidl::with_comment_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::DocumentType => {
            core_webidl::with_document_type_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::Attr => core_webidl::with_attr_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::Event => core_webidl::with_event_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::CustomEvent => {
            core_webidl::with_custom_event_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::UiEvent => core_webidl::with_ui_event_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::MouseEvent => {
            core_webidl::with_mouse_event_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::KeyboardEvent => {
            core_webidl::with_keyboard_event_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::FocusEvent => {
            core_webidl::with_focus_event_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::InputEvent => {
            core_webidl::with_input_event_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::DomException => {
            core_webidl::with_dom_exception_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::DomRectReadOnly => {
            core_webidl::with_dom_rect_read_only_state(scope, obj, |s| s.gc_slot_id)
        }
        DomWrapperKind::DomRect => core_webidl::with_dom_rect_state(scope, obj, |s| s.gc_slot_id),
        DomWrapperKind::Range => core_webidl::with_range_state(scope, obj, |s| s.gc_slot_id),
    };
    verified.map(|id| (kind, id))
}

pub fn unwrap_node_id(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<NodeId> {
    let (kind, id) = verify_wrapper_kind(scope, obj)?;
    if kind.is_node() {
        Some(NodeId(id))
    } else {
        None
    }
}

pub fn unwrap_element_id(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<NodeId> {
    let (kind, id) = verify_wrapper_kind(scope, obj)?;
    if kind.is_element() {
        Some(NodeId(id))
    } else {
        None
    }
}

pub fn unwrap_event_target_id(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<u64> {
    if get_private_bool(scope, obj, "__is_window_global__") == Some(true) {
        return get_private_u64(scope, obj, "__core_dom_id__").or(Some(1));
    }
    let (kind, id) = verify_wrapper_kind(scope, obj)?;
    if kind.is_node()
        || matches!(
            kind,
            DomWrapperKind::EventTarget
                | DomWrapperKind::Window
                | DomWrapperKind::AbortSignal
                | DomWrapperKind::MessagePort
                | DomWrapperKind::Performance
        )
    {
        Some(id)
    } else {
        None
    }
}

/// Tags an object with its unforgeable `DomWrapperKind` and object/node ID.
pub fn stamp_wrapper(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    kind: DomWrapperKind,
    slot_id: u64,
) {
    set_private_u32(scope, obj, "__core_dom_kind__", kind as u32);
    set_private_u64(scope, obj, "__core_dom_id__", slot_id);
}

/// Checks if `obj` is a genuine wrapped object of any `Event` class.
pub fn is_event_object(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> bool {
    verify_wrapper_kind(scope, obj).is_some_and(|(k, _)| k.is_event())
}

/// Helper to create a plain JS object with an array wrapper or empty array.
pub fn illegal_constructor_callback(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    throw_type_error(scope, "Illegal constructor");
}
