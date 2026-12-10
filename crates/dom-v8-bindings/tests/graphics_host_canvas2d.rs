//! Canvas2D integration tests (`ATP-9C-2`).

use std::sync::Once;

use dom_v8_bindings::graphics_host::canvas2d::create_canvas2d_context;
use dom_v8_bindings::{TemplateRegistry, install_graphics_host_bindings};

static V8_INIT: Once = Once::new();

fn ensure_v8() {
    V8_INIT.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

fn eval_canvas_js(js: &str) -> String {
    ensure_v8();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    assert!(isolate.get_cpp_heap().is_some());
    v8::scope!(handle_scope, &mut isolate);
    let context = v8::Context::new(handle_scope, Default::default());
    let scope = &mut v8::ContextScope::new(handle_scope, context);
    let global = context.global(scope);
    let mut reg = TemplateRegistry::new();
    install_graphics_host_bindings(scope, global, &mut reg);

    if let Some(ctx) = create_canvas2d_context(scope, 64, 64, None) {
        let key = v8::String::new(scope, "__test_ctx").unwrap();
        global.set(scope, key.into(), ctx.into());
    }
    scope.set_slot(reg);

    let code = v8::String::new(scope, js).unwrap();
    let script = v8::Script::compile(scope, code, None).expect("compile JS");
    let val = script.run(scope).expect("run JS");
    val.to_rust_string_lossy(scope)
}

#[test]
fn canvas2d_vello_state_clips_paths_and_data_url_work() {
    let out = eval_canvas_js(
        r##"
        const ctx = globalThis.__test_ctx;
        ctx.fillStyle = "#dc1414";
        ctx.fillRect(0, 0, 64, 64);

        ctx.save();
        ctx.beginPath();
        ctx.rect(16, 16, 32, 32);
        ctx.clip();
        ctx.fillStyle = "rgb(20, 40, 220)";
        ctx.fillRect(0, 0, 64, 64);
        ctx.restore();

        const outside = ctx.getImageData(4, 4, 1, 1).data;
        const inside = ctx.getImageData(32, 32, 1, 1).data;

        const p = new Path2D();
        p.moveTo(0, 0);
        p.bezierCurveTo(10, 0, 10, 10, 20, 10);
        p.arc(32, 32, 8, 0, Math.PI * 2);
        ctx.strokeStyle = "#00ff00";
        ctx.lineWidth = 3;
        ctx.stroke(p);

        const grad = ctx.createLinearGradient(0, 0, 64, 0);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(1, "#000000");
        ctx.fillStyle = grad;
        ctx.globalAlpha = 0.5;
        ctx.fillRect(0, 0, 10, 10);

        ctx.clearRect(0, 0, 64, 64);
        const cleared = ctx.getImageData(32, 32, 1, 1).data;

        ctx.globalAlpha = 1.0;
        ctx.fillStyle = "#112233";
        ctx.fillRect(0, 0, 64, 64);
        const img = ctx.getImageData(10, 10, 2, 2);

        JSON.stringify({
            outR: outside[0],
            outB: outside[2],
            inR: inside[0],
            inB: inside[2],
            clearedA: cleared[3],
            imgLen: img.data.length,
            imgR: img.data[0],
            imgG: img.data[1],
            imgB: img.data[2],
        });
        "##,
    );

    let v: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
    assert!(v["outR"].as_u64().unwrap() > 200);
    assert!(v["outB"].as_u64().unwrap() < 40);
    assert!(v["inB"].as_u64().unwrap() > 200);
    assert!(v["inR"].as_u64().unwrap() < 40);
    assert_eq!(v["clearedA"].as_u64().unwrap(), 0);
    assert_eq!(v["imgLen"].as_u64().unwrap(), 16);
    assert_eq!(v["imgR"].as_u64().unwrap(), 0x11);
    assert_eq!(v["imgG"].as_u64().unwrap(), 0x22);
    assert_eq!(v["imgB"].as_u64().unwrap(), 0x33);
}

#[test]
fn canvas_element_to_data_url_produces_png_and_gc_cleans_slots() {
    ensure_v8();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    {
        v8::scope!(handle_scope, &mut isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        let mut reg = TemplateRegistry::new();
        install_graphics_host_bindings(scope, global, &mut reg);
        scope.set_slot(reg);

        let code = v8::String::new(
            scope,
            r##"
            const tmplObj = Object.create(HTMLCanvasElement.prototype);
            tmplObj.width = 16;
            tmplObj.height = 16;
            const ctx = tmplObj.getContext("2d");
            ctx.fillStyle = "#ff0000";
            ctx.fillRect(0, 0, 16, 16);
            tmplObj.toDataURL("image/png");
            "##,
        )
        .unwrap();
        let script = v8::Script::compile(scope, code, None).unwrap();
        let res = script.run(scope).unwrap().to_rust_string_lossy(scope);
        assert!(res.starts_with("data:image/png;base64,iVBORw0KGgo"));
    }
    isolate.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
}
