use super::*;
use browser_abi::ipc::{CallerContext, Nonce};
use browser_abi::script::{
    GcControl, ScriptEngineKind, ScriptEvalRequest, ScriptHost, ScriptHostError, ScriptRealmConfig,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::WasmCapability;

fn caller(origin: &str, private_browsing: bool, epoch: Nonce) -> CallerContext {
    CallerContext {
        engine_instance: [1; 16],
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        navigation_epoch: epoch,
        origin: origin.to_string(),
        private_browsing,
    }
}

#[test]
fn wasmtime_pooling_limits_and_slot_reuse() {
    let pool = WasmtimePoolConfig {
        total_core_instances: 2,
        total_memories: 4,
        total_tables: 4,
        total_gc_heaps: 2,
        max_memories_per_module: 4,
        max_tables_per_module: 4,
        max_memory_bytes: 2 * 1024 * 1024,
        ..WasmtimePoolConfig::default()
    };
    let mut host = WasmtimeHost::new(pool).expect("pooling engine initializes");
    let c = caller("https://wasm.example", false, [1; 16]);
    let wat = br#"(module (memory (export "mem") 1) (func (export "add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))"#;
    let mod_id = host.compile_module(&c, wat).unwrap();

    let inst1 = host.instantiate_sandboxed(&c, mod_id).unwrap();
    let inst2 = host.instantiate_sandboxed(&c, mod_id).unwrap();
    // 3rd concurrent instance exceeds pool limit of 2.
    assert_eq!(
        host.instantiate_sandboxed(&c, mod_id),
        Err(CapabilityError::TooLarge)
    );

    // Release one slot and instantiate again.
    host.drop_instance(&c, inst1).unwrap();
    let inst3 = host.instantiate_sandboxed(&c, mod_id).unwrap();
    let (res, fuel) = host
        .call_export(
            &c,
            inst3,
            "add",
            &[WasmScalar::I32(20), WasmScalar::I32(22)],
        )
        .unwrap();
    assert_eq!(res, vec![WasmScalar::I32(42)]);
    assert!(fuel > 0);
    host.drop_instance(&c, inst2).unwrap();
    host.drop_instance(&c, inst3).unwrap();
}

#[test]
fn wasmtime_cross_origin_and_epoch_isolation_fail_closed() {
    let mut host = WasmtimeHost::with_default_pool().unwrap();
    let c_a = caller("https://a.example", false, [1; 16]);
    let c_b = caller("https://b.example", false, [1; 16]);
    let c_priv = caller("https://a.example", true, [1; 16]);
    let c_empty = caller("", false, [1; 16]);
    let c_zero_epoch = caller("https://a.example", false, [0; 16]);

    assert_eq!(
        host.compile_module(&c_empty, b"(module)"),
        Err(CapabilityError::InvalidContext)
    );
    assert_eq!(
        host.compile_module(&c_zero_epoch, b"(module)"),
        Err(CapabilityError::InvalidContext)
    );

    let mod_id = host
        .compile_module(
            &c_a,
            b"(module (func (export \"ok\") (result i32) i32.const 7))",
        )
        .unwrap();
    assert_eq!(
        host.instantiate_sandboxed(&c_b, mod_id),
        Err(CapabilityError::InvalidContext)
    );
    assert_eq!(
        host.instantiate_sandboxed(&c_priv, mod_id),
        Err(CapabilityError::InvalidContext)
    );

    let inst_id = host.instantiate_sandboxed(&c_a, mod_id).unwrap();
    // Cross-origin cannot call into another origin's instance.
    assert_eq!(
        host.call_export(&c_b, inst_id, "ok", &[]),
        Err(CapabilityError::InvalidContext)
    );
    // Epoch rotation revokes access.
    let c_a_next = caller("https://a.example", false, [2; 16]);
    assert_eq!(
        host.instantiate_sandboxed(&c_a_next, mod_id),
        Err(CapabilityError::InvalidContext)
    );
}

#[test]
fn wasmtime_fuel_exhaustion_heap_limit_and_no_wasi() {
    let mut host = WasmtimeHost::with_default_pool().unwrap();
    assert_eq!(host.engine_kind(), ScriptEngineKind::WebAssembly);
    assert!(!host.allows_vibescript_host_namespaces());

    let realm = host
        .create_realm(ScriptRealmConfig {
            origin: "https://loop.example".to_string(),
            private_browsing: false,
            navigation_epoch: [3; 16],
            max_heap_bytes: 2 * 65_536,
            max_ticks: 50,
        })
        .unwrap();

    // Infinite loop hits TickBudgetExhausted.
    let loop_wat = r#"(module (func (export "main") (loop br 0)))"#;
    let err = host
        .eval_source(ScriptEvalRequest {
            realm,
            source_name: "main".to_string(),
            source_utf8: loop_wat.to_string(),
        })
        .unwrap_err();
    assert_eq!(err, ScriptHostError::TickBudgetExhausted);

    // Memory exceeding realm max_heap_bytes fails with HeapLimitExceeded.
    let big_mem_wat = r#"(module (memory (export "mem") 8) (func (export "main")))"#;
    let err_mem = host
        .eval_source(ScriptEvalRequest {
            realm,
            source_name: "main".to_string(),
            source_utf8: big_mem_wat.to_string(),
        })
        .unwrap_err();
    assert_eq!(err_mem, ScriptHostError::HeapLimitExceeded);

    // Ambient WASI import fails closed (zero host imports in linker).
    let wasi_wat = br#"(module (import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32))))"#;
    let c = caller("https://loop.example", false, [3; 16]);
    let mod_wasi = host.compile_module(&c, wasi_wat).unwrap();
    assert!(host.instantiate_sandboxed(&c, mod_wasi).is_err());

    // Navigation epoch rotation + teardown lifecycle.
    host.notify_navigation_epoch(realm, [4; 16]).unwrap();
    let ok_wat =
        r#"(module (memory (export "mem") 1) (func (export "main") (result i32) i32.const 99))"#;
    let ok = host
        .eval_source(ScriptEvalRequest {
            realm,
            source_name: "main".to_string(),
            source_utf8: ok_wat.to_string(),
        })
        .unwrap();
    assert!(ok.value_json.unwrap().contains("99"));
    let gc = host.gc_collect(realm).unwrap();
    assert_eq!(gc.used_bytes, 65_536);
    assert_eq!(host.heap_stats(realm).unwrap().object_count, 1);

    host.teardown_realm(realm).unwrap();
    assert_eq!(
        host.heap_stats(realm),
        Err(ScriptHostError::UnknownRealm(realm))
    );
}

#[test]
fn wpt_wasm_multimemory_validation_traps_and_serialization() {
    let mut host = WasmtimeHost::with_default_pool().unwrap();
    let c = caller("https://wpt.example", false, [5; 16]);

    // WPT create_multiple_memory alignment.
    let multi_mem_wat = br#"
        (module
            (memory (export "m1") 1)
            (memory (export "m2") 1)
            (data (memory 0) (i32.const 0) "hello")
            (data (memory 1) (i32.const 0) "world")
            (func (export "trap_oob") (result i32) (i32.load (i32.const 1048576)))
            (func (export "trap_unreachable") unreachable)
        )
    "#;
    let mod_id = host.compile_module(&c, multi_mem_wat).unwrap();
    let inst_id = host.instantiate_sandboxed(&c, mod_id).unwrap();
    assert_eq!(host.exported_memory_count(&c, inst_id).unwrap(), 2);
    assert_eq!(host.read_memory(&c, inst_id, "m1", 0, 5).unwrap(), b"hello");
    assert_eq!(host.read_memory(&c, inst_id, "m2", 0, 5).unwrap(), b"world");

    // Traps fail cleanly with RuntimeError without panicking.
    assert!(matches!(
        host.call_export(&c, inst_id, "trap_oob", &[]),
        Err(CapabilityError::Operation(msg)) if msg.contains("RuntimeError")
    ));
    assert!(matches!(
        host.call_export(&c, inst_id, "trap_unreachable", &[]),
        Err(CapabilityError::Operation(msg)) if msg.contains("RuntimeError")
    ));

    // Malformed Wasm bytes fail with CompileError.
    assert!(matches!(
        host.compile_module(&c, &[0x00, 0x61, 0x73, 0x6d, 0xFF, 0x00, 0x00, 0x00]),
        Err(CapabilityError::Operation(msg)) if msg.contains("CompileError")
    ));

    // Origin-bound module clone / saboteur rejection.
    let mut env = host.clone_module_bytes(&c, multi_mem_wat).unwrap();
    let c_other = caller("https://evil.example", false, [5; 16]);
    assert_eq!(
        host.import_cloned_module(&c_other, &env),
        Err(CapabilityError::InvalidContext)
    );
    // Corrupt payload byte (saboteur) -> DataCloneError.
    env.precompiled_bytes[0] ^= 0xFF;
    assert!(matches!(
        host.import_cloned_module(&c, &env),
        Err(CapabilityError::Operation(msg)) if msg.contains("DataCloneError")
    ));
}

#[test]
fn wasmi_micro_host_deterministic_fuel_and_gc_control() {
    let mut micro = WasmiMicroHost::default();
    assert_eq!(micro.engine_kind(), ScriptEngineKind::WebAssembly);

    let c = caller("https://micro.example", false, [7; 16]);
    let wat = br#"
        (module
            (memory (export "m1") 1)
            (memory (export "m2") 1)
            (func (export "inc") (param i32) (result i32)
                local.get 0
                i32.const 1
                i32.add)
        )
    "#;
    micro.validate_module(wat).unwrap();
    let mod_id = micro.compile_module(&c, wat).unwrap();
    let inst_id = micro.instantiate_sandboxed(&c, mod_id).unwrap();
    assert_eq!(micro.exported_memory_count(&c, inst_id).unwrap(), 2);

    let (vals, fuel1) = micro
        .call_export(&c, inst_id, "inc", &[WasmScalar::I32(41)])
        .unwrap();
    assert_eq!(vals, vec![WasmScalar::I32(42)]);

    // Deterministic fuel across fresh instantiation.
    let inst_id2 = micro.instantiate_sandboxed(&c, mod_id).unwrap();
    let (vals2, fuel2) = micro
        .call_export(&c, inst_id2, "inc", &[WasmScalar::I32(41)])
        .unwrap();
    assert_eq!(vals2, vec![WasmScalar::I32(42)]);
    assert_eq!(fuel1, fuel2);

    // ScriptHost + GcControl via WasmiMicroHost.
    let realm = micro
        .create_realm(ScriptRealmConfig {
            origin: "https://micro.example".to_string(),
            private_browsing: false,
            navigation_epoch: [8; 16],
            max_heap_bytes: 131_072,
            max_ticks: 20,
        })
        .unwrap();

    let inf = r#"(module (func (export "main") (loop br 0)))"#;
    assert_eq!(
        micro.eval_source(ScriptEvalRequest {
            realm,
            source_name: "main".to_string(),
            source_utf8: inf.to_string(),
        }),
        Err(ScriptHostError::TickBudgetExhausted)
    );

    let ok = micro
        .eval_source(ScriptEvalRequest {
            realm,
            source_name: "main".to_string(),
            source_utf8: r#"(module (memory (export "mem") 1) (func (export "main") (result i32) i32.const 123))"#.to_string(),
        })
        .unwrap();
    assert!(ok.value_json.unwrap().contains("123"));
    assert_eq!(micro.heap_stats(realm).unwrap().used_bytes, 65_536);

    micro.notify_navigation_epoch(realm, [9; 16]).unwrap();
    assert_eq!(micro.heap_stats(realm).unwrap().used_bytes, 0);
    micro.teardown_realm(realm).unwrap();
}
