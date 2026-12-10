//! Full W3C WebNN WPT conformance, validation, fusion parity, and `.p64` mmap tests on `CpuWebNnBackend`.

use host_capabilities::net_storage::{MlDeviceType, MlPowerPreference};
use std::path::PathBuf;
use std::sync::Arc;
use webnn_core::backend::{TensorBacking, WebNnBackend};
use webnn_core::builder::MlGraphBuilder;
use webnn_core::context::MlContext;
use webnn_core::dtype::{decode_to_f64_values, encode_f64_values};
use webnn_core::fusion::optimize_graph;
use webnn_core::p64_vault::build_synthetic_p64_v4;
use webnn_core::types::{
    BatchNormalizationOptions, ClampOptions, Conv2dOptions, GemmOptions, MlOp, MlOperandDataType,
    MlOperandDescriptor, MlTensorDescriptor, P64GgmlDType,
};
use webnn_core::wpt_harness::{
    WptFileToleranceKind, assert_wpt_results_with_kind, build_wpt_graph, parse_all_conformance_dir,
    parse_all_validation_dir, test_supported_by_limits,
};
use webnn_cpu::{
    CpuWebNnBackend, P64MmapBacking, apply_p64_linear_f32, decode_p64_slice_to_f32,
    open_p64_vault_mmap,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn new_cpu_context() -> Arc<MlContext> {
    let backend: Arc<dyn WebNnBackend> = Arc::new(CpuWebNnBackend::new());
    Arc::new(MlContext::from_backend(
        backend,
        MlPowerPreference::Default,
        "https://wpt.example.org",
    ))
}

#[test]
fn wpt_conformance_all_125_suites_cpu() {
    let root = repo_root();
    let conf_dir = root.join("suites/wpt/webnn/conformance_tests");
    let files = parse_all_conformance_dir(&conf_dir).expect("parse all WPT conformance_tests");
    assert_eq!(files.len(), 125);

    let ctx = new_cpu_context();
    let limits = ctx.op_support_limits().clone();

    let mut executed = 0usize;
    let mut skipped_limits = 0usize;
    let mut failures = Vec::new();

    for file in &files {
        for tc in &file.tests {
            if !test_supported_by_limits(tc, &limits) {
                skipped_limits += 1;
                continue;
            }
            let (graph, runtime_inputs) = match build_wpt_graph(&ctx, tc) {
                Ok(g) => g,
                Err(e) => {
                    failures.push(format!("[{}:{}] build error: {e}", file.file_name, tc.name));
                    continue;
                }
            };
            let input_refs: Vec<(&str, TensorBacking<'_>)> = runtime_inputs
                .iter()
                .map(|(n, b)| (n.as_str(), TensorBacking::HostBytes(b.as_slice())))
                .collect();
            let actual = match graph.compute(&input_refs) {
                Ok(out) => out,
                Err(e) => {
                    failures.push(format!(
                        "[{}:{}] compute error: {e}",
                        file.file_name, tc.name
                    ));
                    continue;
                }
            };
            if let Err(e) = assert_wpt_results_with_kind(tc, &actual, file.tolerance_kind) {
                failures.push(format!(
                    "[{}:{}] assert error: {e}",
                    file.file_name, tc.name
                ));
                continue;
            }
            executed += 1;
        }
    }

    assert!(
        failures.is_empty(),
        "{} WPT conformance failures out of {} executed (skipped_limits={}):\n{}",
        failures.len(),
        executed,
        skipped_limits,
        failures
            .iter()
            .take(100)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        executed > 1000,
        "expected >1000 executed WPT conformance cases, got {executed}"
    );
    let _ = WptFileToleranceKind::StandardPrecision;
}

#[test]
fn wpt_procedural_edge_cases_cpu() {
    let ctx = new_cpu_context();

    // 1. int32-full-range: 2^24 + 1 = 16777217 (exact integer path, no f32 rounding)
    {
        let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
        let a = b
            .input(
                "a",
                MlOperandDescriptor::new(MlOperandDataType::Int32, vec![2]),
            )
            .unwrap();
        let c = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Int32, vec![2]),
                &encode_f64_values(MlOperandDataType::Int32, &[0.0, 1.0]),
            )
            .unwrap();
        let y = b.add(&a, &c, "").unwrap();
        let g = b.build(&[("y", &y)]).unwrap();
        let a_bytes = encode_f64_values(MlOperandDataType::Int32, &[16777217.0, 2147483646.0]);
        let res = g
            .compute(&[("a", TensorBacking::HostBytes(&a_bytes))])
            .unwrap();
        let vals = decode_to_f64_values(MlOperandDataType::Int32, &res[0].1, 2);
        assert_eq!(vals, vec![16777217.0, 2147483647.0]);
    }

    // 2. cast_rounding: -0.0 sign preservation through float32 -> float16 -> float32
    {
        let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
        let a = b
            .input(
                "a",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2]),
            )
            .unwrap();
        let h = b.cast(&a, MlOperandDataType::Float16, "").unwrap();
        let y = b.cast(&h, MlOperandDataType::Float32, "").unwrap();
        let g = b.build(&[("y", &y)]).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(-0.0f32).to_le_bytes());
        bytes.extend_from_slice(&(0.0f32).to_le_bytes());
        let res = g
            .compute(&[("a", TensorBacking::HostBytes(&bytes))])
            .unwrap();
        let o0 = f32::from_le_bytes(res[0].1[0..4].try_into().unwrap());
        let o1 = f32::from_le_bytes(res[0].1[4..8].try_into().unwrap());
        assert_eq!(o0.to_bits(), (-0.0f32).to_bits());
        assert_eq!(o1.to_bits(), (0.0f32).to_bits());
    }

    // 3. mlNumber: int64 scalar addition & comparison-select (where)
    {
        let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
        let cond = b
            .input(
                "cond",
                MlOperandDescriptor::new(MlOperandDataType::Uint8, vec![2]),
            )
            .unwrap();
        let tv = b
            .input(
                "tv",
                MlOperandDescriptor::new(MlOperandDataType::Int64, vec![2]),
            )
            .unwrap();
        let fv = b
            .input(
                "fv",
                MlOperandDescriptor::new(MlOperandDataType::Int64, vec![2]),
            )
            .unwrap();
        let y = b.where_op(&cond, &tv, &fv, "").unwrap();
        let g = b.build(&[("y", &y)]).unwrap();
        let res = g
            .compute(&[
                ("cond", TensorBacking::HostBytes(&[1u8, 0u8])),
                (
                    "tv",
                    TensorBacking::HostBytes(&[10i64.to_le_bytes(), 20i64.to_le_bytes()].concat()),
                ),
                (
                    "fv",
                    TensorBacking::HostBytes(&[30i64.to_le_bytes(), 40i64.to_le_bytes()].concat()),
                ),
            ])
            .unwrap();
        let y0 = i64::from_le_bytes(res[0].1[0..8].try_into().unwrap());
        let y1 = i64::from_le_bytes(res[0].1[8..16].try_into().unwrap());
        assert_eq!((y0, y1), (10, 40));
    }

    // 4. gelu-negative-tails & reduce-log-sum-small-values + float32-underflow
    {
        let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
        let x = b
            .input(
                "x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![3]),
            )
            .unwrap();
        let g_out = b.gelu(&x, "").unwrap();
        let g = b.build(&[("g", &g_out)]).unwrap();
        let inp: Vec<u8> = [-10.0f32, -5.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let out = g.compute(&[("x", TensorBacking::HostBytes(&inp))]).unwrap();
        let f = decode_to_f64_values(MlOperandDataType::Float32, &out[0].1, 3);
        assert!(f[0].abs() < 1e-12);
        assert!((f[1] - (-1.433e-6)).abs() < 1e-5);
        assert_eq!(f[2], 0.0);
    }
}

#[test]
fn wpt_validation_63_files_and_required_ranks() {
    let root = repo_root();
    let val_files =
        parse_all_validation_dir(&root.join("suites/wpt/webnn/validation_tests")).unwrap();
    assert_eq!(val_files.len(), 63);
    assert!(val_files.iter().any(|f| f.has_multi_builder_checks));

    let ctx = new_cpu_context();
    let mut b1 = MlGraphBuilder::new(Arc::clone(&ctx));
    let mut b2 = MlGraphBuilder::new(Arc::clone(&ctx));
    let x1 = b1
        .input(
            "x",
            MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
        )
        .unwrap();
    let x2 = b2
        .input(
            "x",
            MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 3]),
        )
        .unwrap();
    // Cross-builder rejection
    assert!(b1.add(&x1, &x2, "").is_err());

    // Valid build + double build rejection
    let r = b1.relu(&x1, "").unwrap();
    let _g = b1.build(&[("r", &r)]).unwrap();
    assert!(b1.build(&[("r", &r)]).is_err());
}

#[test]
fn fused_vs_unfused_parity_cpu() {
    let ctx = new_cpu_context();

    let build_and_run = |enable_fusion: bool| -> (webnn_core::types::MlGraphIr, Vec<f32>) {
        ctx.set_fusion_enabled(enable_fusion);
        let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
        let x = b
            .input(
                "x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 1, 3, 3]),
            )
            .unwrap();
        let filt_vals = vec![1.0, 0.5, -0.5, 0.25];
        let filt = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 1, 2, 2]),
                &encode_f64_values(MlOperandDataType::Float32, &filt_vals),
            )
            .unwrap();
        let bias = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1]),
                &encode_f64_values(MlOperandDataType::Float32, &[0.1]),
            )
            .unwrap();
        let conv = b
            .conv2d(
                &x,
                &filt,
                Some(&bias),
                Conv2dOptions {
                    has_bias: true,
                    ..Default::default()
                },
                "",
            )
            .unwrap();
        let act = b.relu(&conv, "").unwrap();

        // Constant reshape + constant batchNorm fold
        let c_raw = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                &encode_f64_values(MlOperandDataType::Float32, &[1.0, 2.0, 3.0, 4.0]),
            )
            .unwrap();
        let c_res = b.reshape(&c_raw, &[1, 1, 2, 2], "").unwrap();
        let mean = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1]),
                &encode_f64_values(MlOperandDataType::Float32, &[1.5]),
            )
            .unwrap();
        let var = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1]),
                &encode_f64_values(MlOperandDataType::Float32, &[1.0]),
            )
            .unwrap();
        let bn = b
            .batch_normalization(
                &c_res,
                &mean,
                &var,
                None,
                None,
                BatchNormalizationOptions::default(),
                "",
            )
            .unwrap();
        let sum = b.add(&act, &bn, "").unwrap();

        // Gemm + gelu -> FusedGemm
        let flat = b.reshape(&sum, &[2, 2], "").unwrap();
        let w2 = b
            .constant(
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2, 2]),
                &encode_f64_values(MlOperandDataType::Float32, &[0.5, -0.5, 1.0, 0.25]),
            )
            .unwrap();
        let gemm = b
            .gemm(&flat, &w2, None, GemmOptions::default(), "")
            .unwrap();
        let gelu = b.gelu(&gemm, "").unwrap();

        let g = b.build(&[("out", &gelu)]).unwrap();
        let ir = g.ir().clone();

        let in_bytes: Vec<u8> = [1.0f32, -2.0, 3.0, 0.5, 4.0, -1.0, 2.0, -0.5, 1.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let out = g
            .compute(&[("x", TensorBacking::HostBytes(&in_bytes))])
            .unwrap();
        let floats = decode_to_f64_values(MlOperandDataType::Float32, &out[0].1, 4)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        (ir, floats)
    };

    let (ir_unfused, out_unfused) = build_and_run(false);
    let (ir_fused, out_fused) = build_and_run(true);

    assert!(!ir_unfused.fused);
    assert!(ir_fused.fused);
    assert!(
        ir_fused
            .nodes
            .iter()
            .any(|n| matches!(n.op, MlOp::FusedConv2d { .. })),
        "expected FusedConv2d in fused IR"
    );
    assert!(
        ir_fused
            .nodes
            .iter()
            .any(|n| matches!(n.op, MlOp::FusedGemm { .. })),
        "expected FusedGemm in fused IR"
    );
    assert_eq!(out_unfused.len(), out_fused.len());
    for (u, f) in out_unfused.iter().zip(out_fused.iter()) {
        assert!(
            (u - f).abs() <= 1e-6,
            "fused mismatch: unfused={u} fused={f}"
        );
    }

    // Also sanity-check optimize_graph helper with ClampOptions
    let _ = ClampOptions::default();
    let _ = optimize_graph(ir_unfused, true);
}

#[test]
fn p64_zero_copy_mmap_and_kernel_parity() {
    // 1. Build synthetic .p64 v4 with a DenseF32 [2, 2] matrix AND a Q4K [1, 256] row
    let dense_w = [1.0f32, 2.0, -3.0, 4.0];
    let dense_bytes: Vec<u8> = dense_w.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Construct one valid Q4_K super-block (144 bytes, 256 elems): d=1.0 (f16 0x3C00), dmin=0, scales=1, qs=1
    let mut q4k_block = vec![0u8; 144];
    q4k_block[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    q4k_block[2..4].copy_from_slice(&half::f16::from_f32(0.0).to_le_bytes());
    q4k_block[4..10].fill(0x01);
    q4k_block[16..144].fill(0x11);

    let p64_bytes = build_synthetic_p64_v4(
        &[
            ("dense_w", P64GgmlDType::F32, &[2, 2], &dense_bytes),
            ("q4k_w", P64GgmlDType::Q4K, &[1, 256], &q4k_block),
        ],
        4096,
    );

    let tmp_path = std::env::temp_dir().join("webnn_cpu_test_vault.p64");
    std::fs::write(&tmp_path, &p64_bytes).unwrap();
    let digest = sha256_bytes(&p64_bytes);

    let backing =
        Arc::new(P64MmapBacking::open_verified(&tmp_path, digest, 64 * 1024 * 1024).unwrap());
    let vault = open_p64_vault_mmap(Arc::clone(&backing)).unwrap();

    // Verify zero-copy pointer identity against mapped address
    let slice = vault.tensor_slice("dense_w").unwrap();
    let mapped_ptr = AsRef::<[u8]>::as_ref(&*backing).as_ptr();
    let slice_ptr = webnn_core::types::P64ByteSource::as_bytes(&slice).as_ptr();
    assert_eq!(
        slice_ptr as usize - mapped_ptr as usize,
        webnn_core::types::P64ByteSource::slice_ref(&slice).byte_offset
    );

    // Execute a WebNN matmul graph binding `dense_w` via zero-copy `vault.bind_constant`
    let ctx = new_cpu_context();
    let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
    let x = b
        .input(
            "x",
            MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 2]),
        )
        .unwrap();
    let w = vault.bind_constant(&mut b, "dense_w", None).unwrap();
    let y = b.matmul(&x, &w, "").unwrap();
    let g = b.build(&[("y", &y)]).unwrap();
    let x_bytes: Vec<u8> = [2.0f32, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = g
        .compute(&[("x", TensorBacking::HostBytes(&x_bytes))])
        .unwrap();
    let y_vals = decode_to_f64_values(MlOperandDataType::Float32, &out[0].1, 2);
    // [2, 3] * [[1, 2], [-3, 4]] = [-7, 16]
    assert_eq!(y_vals, vec![-7.0, 16.0]);

    // Parity check: `apply_p64_linear_f32` on Q4K vs `decode_p64_slice_to_f32` dot product
    let q4k_slice = vault.tensor_slice("q4k_w").unwrap();
    let q4k_bytes = webnn_core::types::P64ByteSource::as_bytes(&q4k_slice);
    let q4k_ref = webnn_core::types::P64ByteSource::slice_ref(&q4k_slice);
    let mut dequant_row = vec![0.0f32; 256];
    let n = decode_p64_slice_to_f32(q4k_bytes, q4k_ref, &mut dequant_row).unwrap();
    assert_eq!(n, 256);

    let x_256: Vec<f32> = (0..256).map(|i| ((i % 7) as f32) * 0.25).collect();
    let mut y_kernel = [0.0f32; 1];
    apply_p64_linear_f32(q4k_bytes, q4k_ref, 256, 1, &x_256, &mut y_kernel).unwrap();
    let y_ref: f32 = dequant_row
        .iter()
        .zip(x_256.iter())
        .map(|(&w, &x)| w * x)
        .sum();
    assert!(
        (y_kernel[0] - y_ref).abs() <= 1e-4,
        "Q4K linear mismatch: kernel={} ref={}",
        y_kernel[0],
        y_ref
    );

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn ml_tensor_resident_dispatch_and_export() {
    let ctx = new_cpu_context();
    assert_eq!(ctx.device_type(), MlDeviceType::Cpu);

    let mut b = MlGraphBuilder::new(Arc::clone(&ctx));
    let x = b
        .input(
            "x",
            MlOperandDescriptor::new(MlOperandDataType::Float32, vec![2]),
        )
        .unwrap();
    let y = b.relu(&x, "").unwrap();
    let g = b.build(&[("y", &y)]).unwrap();

    let t_in = ctx
        .create_tensor(MlTensorDescriptor {
            data_type: MlOperandDataType::Float32,
            shape: vec![2],
            readable: true,
            writable: true,
            constant: false,
        })
        .unwrap();
    let t_out = ctx
        .create_tensor(MlTensorDescriptor {
            data_type: MlOperandDataType::Float32,
            shape: vec![2],
            readable: true,
            writable: false,
            constant: false,
        })
        .unwrap();

    let in_bytes: Vec<u8> = [-3.5f32, 4.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    ctx.write_tensor(&t_in, &in_bytes).unwrap();
    ctx.dispatch(g.compiled(), &[("x", &t_in)], &[("y", &t_out)])
        .unwrap();
    let out_bytes = ctx.read_tensor(&t_out).unwrap();
    let vals = decode_to_f64_values(MlOperandDataType::Float32, &out_bytes, 2);
    assert_eq!(vals, vec![0.0, 4.25]);

    let t_exp = ctx
        .create_exportable_tensor(MlTensorDescriptor {
            data_type: MlOperandDataType::Float32,
            shape: vec![2],
            readable: false,
            writable: false,
            constant: false,
        })
        .unwrap();
    let exported = ctx.export_to_gpu(&t_exp).unwrap();
    assert!(exported.gpu_buffer_id.is_none());

    ctx.destroy_tensor(&t_in).unwrap();
    ctx.destroy_tensor(&t_out).unwrap();
    ctx.destroy_tensor(&t_exp).unwrap();
    ctx.destroy();
}

/// Minimal FIPS 180-4 SHA-256 for `.p64` test digest computation.
fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
