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
    install_webassembly_streaming(scope);
}

fn install_webassembly_streaming(scope: &mut v8::PinScope<'_, '_>) {
    const WASM_STREAMING_SHIM: &str = r#"(function () {
  if (typeof WebAssembly !== 'object' || WebAssembly === null) return;
  if (typeof WebAssembly.compileStreaming !== 'function') {
    WebAssembly.compileStreaming = async function compileStreaming(source) {
      const response = await source;
      if (!response || typeof response.arrayBuffer !== 'function') {
        throw new TypeError('WebAssembly.compileStreaming requires a Response or Promise<Response>');
      }
      if ('ok' in response && !response.ok) {
        throw new TypeError('WebAssembly.compileStreaming failed: HTTP ' + response.status);
      }
      const bytes = await response.arrayBuffer();
      return WebAssembly.compile(bytes);
    };
  }
  if (typeof WebAssembly.instantiateStreaming !== 'function') {
    WebAssembly.instantiateStreaming = async function instantiateStreaming(source, importObject) {
      const response = await source;
      if (!response || typeof response.arrayBuffer !== 'function') {
        throw new TypeError('WebAssembly.instantiateStreaming requires a Response or Promise<Response>');
      }
      if ('ok' in response && !response.ok) {
        throw new TypeError('WebAssembly.instantiateStreaming failed: HTTP ' + response.status);
      }
      const bytes = await response.arrayBuffer();
      return WebAssembly.instantiate(bytes, importObject);
    };
  }
})();"#;
    if let Some(code) = v8::String::new(scope, WASM_STREAMING_SHIM)
        && let Some(script) = v8::Script::compile(scope, code, None)
    {
        let _ = script.run(scope);
    }
}

pub fn webgpu_create_canvas_context<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    canvas: v8::Local<'_, v8::Object>,
) -> Option<v8::Local<'s, v8::Object>> {
    webgpu::create_canvas_context(scope, canvas)
}
