//! Etalon WebGPU JS lifecycle & conformance tests (`ATP-9C-3` & `ATP-9C-4`).

use std::sync::Once;

use browser_abi::gpu::{GpuResourceFamily, SurfacePixelFormat, ZeroCopyGpuHandle};
use dom_v8_bindings::graphics_host::webgpu::{
    test_gpu_canvas_present_zero_copy, test_gpu_live_count, test_set_next_adapter_closed,
    test_set_next_early_device_loss,
};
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

fn eval_webgpu_js(
    js: &str,
    setup: impl FnOnce(&mut v8::Isolate),
) -> (serde_json::Value, usize, usize) {
    ensure_v8();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    setup(&mut isolate);

    let result = {
        v8::scope!(handle_scope, &mut isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        let mut reg = TemplateRegistry::new();
        install_graphics_host_bindings(scope, global, &mut reg);

        let full_js = format!(
            "globalThis.__out = null; (async () => {{ {js} }})().then(v => {{ globalThis.__out = JSON.stringify(v); }}).catch(e => {{ globalThis.__out = JSON.stringify({{ __err: String(e) }}); }});"
        );
        let code = v8::String::new(scope, &full_js).unwrap();
        let script = v8::Script::compile(scope, code, None).expect("compile JS");
        let _ = script.run(scope).expect("run JS");
        scope.perform_microtask_checkpoint();

        let out_k = v8::String::new(scope, "__out").unwrap();
        let out_v = global
            .get(scope, out_k.into())
            .expect("__out must exist")
            .to_rust_string_lossy(scope);
        serde_json::from_str::<serde_json::Value>(&out_v).expect("valid JSON output")
    };

    let live_before_gc = test_gpu_live_count(&mut isolate, GpuResourceFamily::Buffer);
    isolate.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
    let live_after_gc = test_gpu_live_count(&mut isolate, GpuResourceFamily::Buffer);
    (result, live_before_gc, live_after_gc)
}

#[test]
fn webgpu_device_ready_early_loss_closed_device_and_canvas_transient_rejection() {
    let (res, _, _) = eval_webgpu_js(
        r#"
        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();
        const lostInfo = await device.lost;

        // Canvas TRANSIENT_ATTACHMENT must throw TypeError
        const canvas = Object.create(HTMLCanvasElement.prototype);
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext("webgpu");
        let transientRejected = false;
        try {
            ctx.configure({
                device,
                format: "bgra8unorm",
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TRANSIENT_ATTACHMENT,
            });
        } catch (e) {
            transientRejected = e instanceof TypeError;
        }
        ctx.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
        const tex = ctx.getCurrentTexture();

        return {
            lostReason: lostInfo.reason,
            lostMessage: lostInfo.message,
            transientRejected,
            texWidth: tex.width,
            texFormat: tex.format,
        };
        "#,
        |iso| {
            test_set_next_early_device_loss(iso, Some("early-gpu-loss".to_string()));
        },
    );

    assert_eq!(res["lostReason"], "unknown");
    assert_eq!(res["lostMessage"], "early-gpu-loss");
    assert_eq!(res["transientRejected"], true);
    assert_eq!(res["texWidth"], 64);
    assert_eq!(res["texFormat"], "rgba8unorm");
}

#[test]
fn webgpu_closed_device_resolves_lost_and_async_pipeline_without_error_noise() {
    let (res, _, _) = eval_webgpu_js(
        r#"
        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();
        const lost = await device.lost;
        device.pushErrorScope("validation");
        const sm = device.createShaderModule({ code: "SYNTAX_ERROR" });
        const popped = await device.popErrorScope();
        const pipe = await device.createComputePipelineAsync({
            layout: "auto",
            compute: { module: sm, entryPoint: "main" },
        });
        return {
            reason: lost.reason,
            poppedIsNull: popped === null,
            hasPipeline: pipe !== null && typeof pipe === "object",
        };
        "#,
        |iso| {
            test_set_next_adapter_closed(iso, true);
        },
    );

    assert_eq!(res["reason"], "unknown");
    assert_eq!(res["poppedIsNull"], true);
    assert_eq!(res["hasPipeline"], true);
}

#[test]
fn webgpu_buffer_map_fifo_error_scopes_and_owner_first_gc_retirement() {
    let (res, live_before_gc, live_after_gc) = eval_webgpu_js(
        r#"
        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();

        // Validation scope catches bad shader on live device
        device.pushErrorScope("validation");
        const badSm = device.createShaderModule({ code: "SYNTAX_ERROR" });
        const valErr = await device.popErrorScope();

        // Live device rejects invalid createComputePipelineAsync with GPUPipelineError
        let asyncRejected = false;
        try {
            await device.createComputePipelineAsync({
                layout: "auto",
                compute: { module: badSm, entryPoint: "main" },
            });
        } catch (e) {
            asyncRejected = e instanceof GPUPipelineError && e.reason === "validation";
        }

        // Buffer mapAsync -> getMappedRange -> unmap -> onSubmittedWorkDone shared FIFO
        const order = [];
        const buf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
        });
        const p1 = buf.mapAsync(GPUMapMode.WRITE).then(() => {
            order.push("mapAsync");
            const ab = buf.getMappedRange(0, 16);
            new Uint8Array(ab).set([1, 2, 3, 4]);
            buf.unmap();
        });
        const p2 = device.queue.onSubmittedWorkDone().then(() => {
            order.push("onSubmittedWorkDone");
        });
        await Promise.all([p1, p2]);

        // Uncaptured error event on live device
        let uncapturedMsg = null;
        device.addEventListener("uncapturederror", (ev) => {
            uncapturedMsg = ev.error.message;
        });
        device.createBuffer({ size: 0, usage: 0 });

        return {
            valErrMsg: valErr ? valErr.message : null,
            asyncRejected,
            order,
            uncapturedMsg,
        };
        "#,
        |_| {},
    );

    assert!(res["valErrMsg"].as_str().is_some());
    assert_eq!(res["asyncRejected"], true);
    assert_eq!(
        res["order"],
        serde_json::json!(["mapAsync", "onSubmittedWorkDone"])
    );
    assert!(res["uncapturedMsg"].as_str().is_some());
    assert!(live_before_gc >= 1);
    assert_eq!(
        live_after_gc, 0,
        "GC must retire GPUBuffer IDs back to ContentIdentityHub"
    );

    // Verify zero-copy GPU handle presentation API directly
    ensure_v8();
    let mut iso = v8::Isolate::new(v8::CreateParams::default());
    {
        v8::scope!(hs, &mut iso);
        let ctx = v8::Context::new(hs, Default::default());
        let scope = &mut v8::ContextScope::new(hs, ctx);
        let global = ctx.global(scope);
        let mut reg = TemplateRegistry::new();
        install_graphics_host_bindings(scope, global, &mut reg);
        let code = v8::String::new(
            scope,
            r#"
            const c = Object.create(HTMLCanvasElement.prototype);
            c.width = 32; c.height = 32;
            const gctx = c.getContext("webgpu");
            gctx.configure({ device: {}, format: "bgra8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
            "#,
        )
        .unwrap();
        let script = v8::Script::compile(scope, code, None).unwrap();
        let _ = script.run(scope).unwrap();
    }
    let promoted = test_gpu_canvas_present_zero_copy(
        &mut iso,
        ZeroCopyGpuHandle::DxgiSharedHandle {
            handle: 0xCAFE,
            width: 32,
            height: 32,
            format: SurfacePixelFormat::Bgra8Unorm,
        },
    )
    .unwrap();
    assert!(promoted);
}
