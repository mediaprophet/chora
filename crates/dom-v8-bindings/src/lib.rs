#![deny(unsafe_code)]

//! Clean-room `v8::cppgc` DOM, Web APIs, Canvas2D, Etalon WebGPU, WebCrypto, Storage,
//! Fetch/WebSocket, and `HostMessaging` bindings (`WP-9`).

pub mod bridge;
pub mod core_dom;
pub mod core_webidl;
pub mod graphics_host;
pub mod graphics_host_webidl;

pub use bridge::{
    HostDispatchSink, HostMessagingAdmission, MicrotaskFlushHook, NullHostDispatchSink,
    PromiseRejectionRecord, RealmRuntime, RealmRuntimeHandle, ScheduledTask, ScheduledTaskKind,
    TemplateRegistry, WrapperLifecycleCounters, allocate_and_wrap, create_uint8_array_from_slice,
    read_array_buffer_view_bytes, with_wrapped,
};

/// Installs Core DOM, Events, Window, Observers, Web builtins, and `HostMessaging` bindings.
pub fn install_core_dom_bindings(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    core_dom::install_all(scope, global, reg);
}

/// Installs Canvas2D, Etalon WebGPU, WebCrypto, Storage/IDB, and Fetch/WebSocket bindings.
pub fn install_graphics_host_bindings(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    graphics_host::install_all(scope, global, reg);
}
