//! Canvas2D, Etalon WebGPU, WebCrypto, Storage/IndexedDB, Fetch/WebSocket, and WPT bindings (`Worker 9C`).

pub mod canvas2d;
pub mod fetch_ws;
pub mod runtime;
pub mod storage;
pub mod webcrypto;
pub mod webcrypto_primitives;
pub mod webgpu;
pub mod wpt_harness;

use crate::bridge::TemplateRegistry;

pub fn install_all(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    let tmpl = crate::graphics_host_webidl::install_graphics_host_seed_template(scope);
    reg.register(scope, "GraphicsHostSeed", tmpl);

    runtime::GraphicsHostRegistryHandle::get_or_init(scope);
    canvas2d::install(scope, global, reg);
    webgpu::install(scope, global, reg);
    webcrypto::install(scope, global, reg);
    storage::install(scope, global, reg);
    fetch_ws::install(scope, global, reg);
    runtime::register_graphics_templates(scope, reg);
}

pub fn webgpu_create_canvas_context<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    canvas: v8::Local<'_, v8::Object>,
) -> Option<v8::Local<'s, v8::Object>> {
    webgpu::create_canvas_context(scope, canvas)
}
