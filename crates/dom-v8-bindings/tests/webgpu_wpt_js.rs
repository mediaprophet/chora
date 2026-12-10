//! Etalon WebGPU behavioral suite executed via WPT `testharness.js` (`ATP-9C-8`).

use std::path::PathBuf;

use dom_v8_bindings::graphics_host::wpt_harness::{WptRunConfig, run_wpt_inline_js};

fn wpt_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .join("suites")
        .join("wpt")
}

#[test]
fn webgpu_wpt_testharness_behavioral_suite_passes() {
    let cfg = WptRunConfig::with_defaults(wpt_root());
    let report = run_wpt_inline_js(
        "webgpu-behavioral.https.any.js",
        r#"
        test(() => {
            assert_true("gpu" in navigator);
            assert_true(GPUBufferUsage.MAP_READ !== 0);
            assert_true(GPUBufferUsage.COPY_DST !== 0);
            assert_true(GPUTextureUsage.RENDER_ATTACHMENT !== 0);
            assert_true(GPUShaderStage.COMPUTE !== 0);
        }, "navigator.gpu and WebGPU bitflag namespaces are exposed");

        promise_test(async () => {
            const adapter = await navigator.gpu.requestAdapter();
            assert_not_equals(adapter, null);
            const device = await adapter.requestDevice({ label: "wpt-device" });
            assert_equals(device.label, "wpt-device");
            assert_true(device.limits.maxTextureDimension2D >= 2048);

            const buf = device.createBuffer({
                size: 16,
                usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
                mappedAtCreation: true
            });
            new Uint8Array(buf.getMappedRange()).set([1, 2, 3, 4, 5, 6, 7, 8]);
            buf.unmap();

            const dst = device.createBuffer({
                size: 16,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            });
            const enc = device.createCommandEncoder();
            enc.copyBufferToBuffer(buf, 0, dst, 0, 16);
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();

            await dst.mapAsync(GPUMapMode.READ);
            const read = new Uint8Array(dst.getMappedRange());
            assert_equals(read[0], 1);
            assert_equals(read[3], 4);
            dst.unmap();
        }, "WebGPU adapter/device buffer copy + FIFO mapAsync round-trip");

        promise_test(async () => {
            const adapter = await navigator.gpu.requestAdapter();
            const device = await adapter.requestDevice();
            device.pushErrorScope("validation");
            // Zero-sized or invalid texture usage / shader check produces validation error on invalid shader
            const sm = device.createShaderModule({ code: "@compute @workgroup_size(1) fn main() {}" });
            const info = await sm.getCompilationInfo();
            assert_true(Array.isArray(info.messages));

            const tex = device.createTexture({
                size: [4, 4, 1],
                format: "rgba8unorm",
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
            });
            const view = tex.createView();
            assert_not_equals(view, null);
            const err = await device.popErrorScope();
            assert_equals(err, null);

            let lostInfo = null;
            device.lost.then((li) => { lostInfo = li; });
            device.destroy();
            const awaitedLost = await device.lost;
            assert_equals(awaitedLost.reason, "destroyed");
            assert_not_equals(lostInfo, null);
        }, "WebGPU shader compilation, texture view, error scopes, and device.lost on destroy");
        "#,
        &cfg,
    )
    .expect("run webgpu-behavioral");

    assert_eq!(
        report.harness_status, 0,
        "WebGPU WPT harness error: {:?}",
        report.harness_message
    );
    assert_eq!(report.subtests.len(), 3);
    assert!(
        report.all_passed(),
        "WebGPU WPT failures: {:?}",
        report.subtests
    );
}
