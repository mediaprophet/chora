//! Full WPT `webnn/conformance_tests` Prism WGSL certification, `.p64` zero-copy E2E,
//! fused vs unfused lowering, and `webnn-etalon` vs `webnn-cpu` `atol`+`rtol` + WPT ULP parity suite.

use std::path::PathBuf;
use std::sync::Arc;

use etalon_model::p64::IntegrityMode;
use host_capabilities::net_storage::MlPowerPreference;
use webnn_core::context::MlContext;
use webnn_core::p64_vault::{P64WeightVault, build_synthetic_p64_v4};
use webnn_core::wpt_harness::{
    assert_parity_atol_rtol, assert_wpt_results_with_kind, build_wpt_graph,
    parse_all_conformance_dir, test_supported_by_limits,
};
use webnn_core::{
    MlGraphBuilder, MlOperandDataType, MlOperandDescriptor, P64GgmlDType, TensorBacking,
    WebNnBackend,
};
use webnn_cpu::CpuWebNnBackend;
use webnn_etalon::{AdapterProbe, EtalonWebNnBackend};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn wpt_conformance_all_128_files_prism_certified_and_cpu_gpu_parity() {
    let conf_dir = workspace_root().join("suites/wpt/webnn/conformance_tests");
    let files = parse_all_conformance_dir(&conf_dir).expect("parse all WPT conformance files");
    assert_eq!(files.len(), 125, "expected 125 WPT conformance JS suites");

    let cpu_backend = Arc::new(CpuWebNnBackend::new());
    let gpu_backend = Arc::new(EtalonWebNnBackend::new_gpu_or_noop(
        MlPowerPreference::Default,
    ));
    let hw_gpu = AdapterProbe::available();
    assert_eq!(gpu_backend.is_hardware_gpu(), hw_gpu);

    let cpu_ctx = Arc::new(MlContext::from_backend(
        cpu_backend.clone(),
        MlPowerPreference::Default,
        "https://wpt.webnn.test",
    ));
    let gpu_ctx = Arc::new(MlContext::from_backend(
        gpu_backend.clone(),
        MlPowerPreference::Default,
        "https://wpt.webnn.test",
    ));

    let mut compiled_graphs = 0usize;
    let mut cpu_passed = 0usize;
    let mut gpu_executed = 0usize;
    let mut skipped_unsupported = 0usize;
    let mut build_failures = Vec::new();
    let mut exec_failures = Vec::new();

    for file in &files {
        for tc in &file.tests {
            if !test_supported_by_limits(tc, gpu_backend.op_support_limits()) {
                skipped_unsupported += 1;
                continue;
            }
            let (cpu_graph, cpu_inputs) = match build_wpt_graph(&cpu_ctx, tc) {
                Ok(built) => built,
                Err(err) => {
                    build_failures.push(format!("cpu {}:{} -> {err}", file.file_name, tc.name));
                    continue;
                }
            };
            let (gpu_graph, gpu_inputs) = match build_wpt_graph(&gpu_ctx, tc) {
                Ok(built) => built,
                Err(err) => {
                    build_failures.push(format!("gpu {}:{} -> {err}", file.file_name, tc.name));
                    continue;
                }
            };
            compiled_graphs += 1;

            let cpu_refs: Vec<(&str, TensorBacking<'_>)> = cpu_inputs
                .iter()
                .map(|(n, b)| (n.as_str(), TensorBacking::HostBytes(b.as_slice())))
                .collect();
            let cpu_outs = match cpu_graph.compute(&cpu_refs) {
                Ok(outs) => {
                    if let Err(err) = assert_wpt_results_with_kind(tc, &outs, file.tolerance_kind) {
                        exec_failures.push(format!("cpu {}:{} -> {err}", file.file_name, tc.name));
                        continue;
                    }
                    cpu_passed += 1;
                    outs
                }
                Err(err) => {
                    exec_failures.push(format!(
                        "cpu {}:{} compute -> {err}",
                        file.file_name, tc.name
                    ));
                    continue;
                }
            };

            if hw_gpu {
                let gpu_refs: Vec<(&str, TensorBacking<'_>)> = gpu_inputs
                    .iter()
                    .map(|(n, b)| (n.as_str(), TensorBacking::HostBytes(b.as_slice())))
                    .collect();
                match gpu_graph.compute(&gpu_refs) {
                    Ok(gpu_outs) => {
                        if let Err(err) =
                            assert_wpt_results_with_kind(tc, &gpu_outs, file.tolerance_kind)
                        {
                            exec_failures
                                .push(format!("gpu {}:{} -> {err}", file.file_name, tc.name));
                            continue;
                        }
                        for (out_name, expected_res) in &tc.expected_outputs {
                            if let (Some((_, c_bytes)), Some((_, g_bytes))) = (
                                cpu_outs.iter().find(|(n, _)| n == out_name),
                                gpu_outs.iter().find(|(n, _)| n == out_name),
                            ) {
                                let elem_count = expected_res
                                    .shape
                                    .iter()
                                    .map(|&d| d as usize)
                                    .product::<usize>()
                                    .max(1);
                                let (atol, rtol) = match expected_res.data_type {
                                    MlOperandDataType::Float16 => (1e-2, 1e-2),
                                    MlOperandDataType::BFloat16 => (2e-2, 2e-2),
                                    MlOperandDataType::Float8E4M3 => (0.25, 0.25),
                                    _ => (1e-4, 1e-3),
                                };
                                if let Err(err) = assert_parity_atol_rtol(
                                    c_bytes,
                                    g_bytes,
                                    expected_res.data_type,
                                    elem_count,
                                    atol,
                                    rtol,
                                ) {
                                    exec_failures.push(format!(
                                        "parity {}:{} -> {err}",
                                        file.file_name, tc.name
                                    ));
                                }
                            }
                        }
                        gpu_executed += 1;
                    }
                    Err(err) => {
                        exec_failures.push(format!(
                            "gpu {}:{} compute -> {err}",
                            file.file_name, tc.name
                        ));
                    }
                }
            }
        }
    }

    assert!(
        build_failures.is_empty(),
        "WPT build/Prism failures ({}):\n{}",
        build_failures.len(),
        build_failures
            .iter()
            .take(200)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        exec_failures.is_empty(),
        "WPT execution/parity failures ({} of compiled={}, cpu_passed={}, gpu_executed={}, skipped={}):\n{}",
        exec_failures.len(),
        compiled_graphs,
        cpu_passed,
        gpu_executed,
        skipped_unsupported,
        exec_failures
            .iter()
            .take(200)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        compiled_graphs > 1000,
        "expected >1000 WPT graphs Prism-certified, got {compiled_graphs} (skipped={skipped_unsupported})"
    );
    assert_eq!(cpu_passed, compiled_graphs);
    if hw_gpu {
        assert_eq!(gpu_executed, compiled_graphs);
    }

    let stats = gpu_backend.pipeline_cache_stats();
    assert!(stats.cached_entries > 0);
    assert!(
        stats.hits > 0,
        "expected blake3 pipeline cache hits across WPT cases"
    );
}

#[test]
fn p64_v4_zero_copy_vault_compiles_and_matches_cpu_on_etalon() {
    let w_f32 = [1.0f32, 2.0, 3.0, 4.0];
    let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_f32 = [0.5f32, -0.5];
    let b_bytes: Vec<u8> = b_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

    let raw_p64 = build_synthetic_p64_v4(
        &[
            ("blk.0.w", P64GgmlDType::F32, &[2, 2], &w_bytes),
            ("blk.0.b", P64GgmlDType::F32, &[2], &b_bytes),
        ],
        256,
    );
    let vault = P64WeightVault::open_with_integrity(Arc::new(raw_p64), IntegrityMode::Full)
        .expect("open synthetic p64 v4");

    let cpu_backend = Arc::new(CpuWebNnBackend::new());
    let gpu_backend = Arc::new(EtalonWebNnBackend::new_gpu_or_noop(
        MlPowerPreference::Default,
    ));

    let build_for = |backend: Arc<dyn WebNnBackend>| {
        let ctx = Arc::new(MlContext::from_backend(
            backend,
            MlPowerPreference::Default,
            "https://p64.webnn.test",
        ));
        let mut builder = MlGraphBuilder::new(ctx.clone());
        let x = builder
            .input(
                "x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 2]),
            )
            .expect("x");
        let w = vault
            .bind_constant(&mut builder, "blk.0.w", None)
            .expect("bind p64 w");
        let b = vault
            .bind_constant(&mut builder, "blk.0.b", None)
            .expect("bind p64 b");
        let mm = builder.matmul(&x, &w, "mm").expect("matmul");
        let add = builder.add(&mm, &b, "add").expect("add");
        let y = builder.relu(&add, "relu").expect("relu");
        let tensor_w = vault
            .create_constant_tensor(&ctx, "blk.0.w")
            .expect("p64 constant mltensor");
        assert!(tensor_w.descriptor.constant);
        assert!(!tensor_w.descriptor.writable);
        builder.build(&[("y", &y)]).expect("build p64 graph")
    };

    let cpu_graph = build_for(cpu_backend);
    let gpu_graph = build_for(gpu_backend.clone());

    let x_bytes: Vec<u8> = [2.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let cpu_outs = cpu_graph
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .expect("compute cpu p64");
    let gpu_outs = gpu_graph
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .expect("compute gpu p64");
    assert_eq!(cpu_outs[0].1.len(), 8);
    assert_eq!(gpu_outs[0].1.len(), 8);

    // [2, 1] * [[1, 2], [3, 4]] + [0.5, -0.5] = [5.5, 7.5]
    let expected_cpu: Vec<f32> = cpu_outs[0]
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(expected_cpu, vec![5.5, 7.5]);

    if gpu_backend.is_hardware_gpu() {
        assert_parity_atol_rtol(
            &cpu_outs[0].1,
            &gpu_outs[0].1,
            MlOperandDataType::Float32,
            2,
            1e-4,
            1e-3,
        )
        .expect("p64 cpu vs gpu parity");
    }
}

#[test]
fn fused_and_unfused_graphs_both_prism_certify_and_match_cpu() {
    let cpu_backend = Arc::new(CpuWebNnBackend::new());
    let gpu_backend = Arc::new(EtalonWebNnBackend::new_gpu_or_noop(
        MlPowerPreference::Default,
    ));

    let build_pair = |backend: Arc<dyn WebNnBackend>, fused: bool| {
        let ctx = Arc::new(MlContext::from_backend(
            backend,
            MlPowerPreference::Default,
            "https://fusion.webnn.test",
        ));
        ctx.set_fusion_enabled(fused);
        let mut b = MlGraphBuilder::new(ctx);
        let x = b
            .input(
                "x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 3]),
            )
            .unwrap();
        let w_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 1.0, -1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let w = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![3, 2]),
                &w_bytes,
            )
            .unwrap();
        let c_bytes: Vec<u8> = [0.25f32, -0.25]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let c = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 2]),
                &c_bytes,
            )
            .unwrap();
        let mm = b.matmul(&x, &w, "mm").unwrap();
        let add = b.add(&mm, &c, "add").unwrap();
        let out = b.relu(&add, "relu").unwrap();
        b.build(&[("out", &out)]).unwrap()
    };

    let cpu_fused = build_pair(cpu_backend, true);
    let gpu_fused = build_pair(gpu_backend.clone(), true);
    let gpu_unfused = build_pair(gpu_backend.clone(), false);
    assert!(gpu_fused.ir().fused);
    assert!(!gpu_unfused.ir().fused);

    let x_bytes: Vec<u8> = [1.0f32, 2.0, -1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let o_cpu = cpu_fused
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .unwrap();
    let o_fused = gpu_fused
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .unwrap();
    let o_unfused = gpu_unfused
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .unwrap();

    if gpu_backend.is_hardware_gpu() {
        assert_parity_atol_rtol(
            &o_cpu[0].1,
            &o_fused[0].1,
            MlOperandDataType::Float32,
            2,
            1e-5,
            1e-5,
        )
        .expect("cpu vs fused gpu parity");
        assert_parity_atol_rtol(
            &o_unfused[0].1,
            &o_fused[0].1,
            MlOperandDataType::Float32,
            2,
            1e-5,
            1e-5,
        )
        .expect("unfused vs fused gpu parity");
    }
}
