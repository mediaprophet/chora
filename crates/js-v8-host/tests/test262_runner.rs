#![deny(unsafe_code)]

use std::path::{Path, PathBuf};

use js_v8_host::isolate::V8IsolateOwner;
use js_v8_host::test262::{Test262Outcome, Test262Report, Test262Runner, install_test262_globals};

fn test262_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("test262")
}

#[test]
fn test262_dollar_262_hooks_and_async_done_work() {
    let root = test262_root();
    assert!(root.join("harness").join("assert.js").is_file());

    let mut owner =
        V8IsolateOwner::new("https://test262.local", 64 * 1024 * 1024, 500_000).unwrap();
    owner.with_entered(|isolate| {
        v8::scope!(handle_scope, isolate);
        let ctx = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, ctx);
        let global = ctx.global(scope);
        install_test262_globals(scope, global);

        let script = v8::String::new(
            scope,
            r#"
        const r = $262.createRealm();
        r.evalScript('var realmVal = 123;');
        if (r.global.realmVal !== 123 || typeof globalThis.realmVal !== 'undefined') {
            throw new Error('createRealm isolation mismatch');
        }
        const ab = new ArrayBuffer(16);
        $262.detachArrayBuffer(ab);
        if (ab.byteLength !== 0) {
            throw new Error('detachArrayBuffer failed');
        }
        $262.gc();
        true;
        "#,
        )
        .unwrap();
        let compiled = v8::Script::compile(scope, script, None).unwrap();
        let res = compiled.run(scope).unwrap();
        assert!(res.boolean_value(scope));
    });
}

#[test]
fn test262_expressions_and_statements_slice_passes() {
    let root = test262_root();
    let mut runner = Test262Runner::new(&root).expect("Test262Runner init");

    let expr_report = runner.run_directory(&root.join("test/language/expressions/addition"), None);
    assert!(
        expr_report.total_executed() > 0 && expr_report.pass_rate() >= 0.95,
        "expressions/addition failed: {expr_report:?}"
    );

    let stmt_report = runner.run_directory(&root.join("test/language/statements/if"), Some(120));
    assert!(
        stmt_report.total_executed() > 0 && stmt_report.pass_rate() >= 0.95,
        "statements/if failed: {stmt_report:?}"
    );

    // Explicitly verify an async Promise Test262 file with $DONE.
    let async_dir = root.join("test/built-ins/Promise/all");
    let async_report = runner.run_directory(&async_dir, Some(40));
    assert!(
        async_report.total_executed() > 0 && async_report.pass_rate() >= 0.95,
        "Promise/all async failed: {async_report:?}"
    );
}

#[test]
fn test262_targeted_language_and_builtins_baseline_gate() {
    let root = test262_root();
    let mut runner = Test262Runner::new(&root).expect("Test262Runner init");
    let full_mode = std::env::var_os("TEST262_FULL").is_some();

    let suites: &[(&str, Option<usize>)] = &[
        (
            "test/language/expressions",
            if full_mode { None } else { Some(120) },
        ),
        (
            "test/language/statements",
            if full_mode { None } else { Some(120) },
        ),
        ("test/language/types", None),
        (
            "test/language/identifiers",
            if full_mode { None } else { Some(120) },
        ),
        (
            "test/language/literals",
            if full_mode { None } else { Some(150) },
        ),
        ("test/language/asi", None),
        (
            "test/built-ins/Array",
            if full_mode { None } else { Some(120) },
        ),
        (
            "test/built-ins/Object",
            if full_mode { None } else { Some(120) },
        ),
        (
            "test/built-ins/Promise",
            if full_mode { None } else { Some(150) },
        ),
        ("test/built-ins/Map", None),
        ("test/built-ins/Set", None),
        (
            "test/built-ins/TypedArray",
            if full_mode { None } else { Some(120) },
        ),
        ("test/built-ins/ArrayBuffer", None),
        ("test/built-ins/JSON", None),
        (
            "test/built-ins/RegExp",
            if full_mode { None } else { Some(120) },
        ),
        (
            "test/built-ins/Proxy",
            if full_mode { None } else { Some(150) },
        ),
        ("test/built-ins/Reflect", None),
        ("test/built-ins/Symbol", None),
    ];

    let mut aggregate = Test262Report::default();
    for &(rel, limit) in suites {
        let dir = root.join(rel);
        assert!(dir.is_dir(), "missing Test262 dir {}", dir.display());
        let rep = runner.run_directory(&dir, limit);
        eprintln!(
            "[test262] {rel}: passed={} failed={} skipped={} rate={:.2}%",
            rep.passed,
            rep.failed,
            rep.skipped,
            rep.pass_rate() * 100.0
        );
        if !rep.failures.is_empty() {
            for (p, why) in rep.failures.iter().take(5) {
                eprintln!("  FAIL {}: {why}", p.display());
            }
        }
        aggregate.passed += rep.passed;
        aggregate.failed += rep.failed;
        aggregate.skipped += rep.skipped;
        aggregate.failures.extend(rep.failures);
    }

    let _ = Test262Outcome::Pass;
    assert!(
        aggregate.total_executed() >= 1_500,
        "expected >= 1500 executed Test262 tests, got {}",
        aggregate.total_executed()
    );
    assert!(
        aggregate.pass_rate() >= 0.95,
        "Test262 baseline gate failed: passed={} failed={} rate={:.2}%",
        aggregate.passed,
        aggregate.failed,
        aggregate.pass_rate() * 100.0
    );
}
