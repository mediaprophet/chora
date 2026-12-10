//! Test262 YAML frontmatter parser, harness loader, `$262` host hook, and runner (`ATP-9A-6`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::event_loop::EventLoopDriver;
use crate::isolate::V8IsolateOwner;

/// Phase at which a negative Test262 test is expected to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NegativePhase {
    Parse,
    Early,
    Resolution,
    Runtime,
}

/// Expected failure metadata from a Test262 `negative:` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NegativeExpectation {
    pub phase: NegativePhase,
    pub error_type: String,
}

/// Parsed `/*--- ... ---*/` YAML frontmatter metadata from a Test262 test file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Test262Frontmatter {
    pub negative: Option<NegativeExpectation>,
    pub flags: BTreeSet<String>,
    pub includes: Vec<String>,
    pub features: Vec<String>,
}

impl Test262Frontmatter {
    pub fn is_raw(&self) -> bool {
        self.flags.contains("raw")
    }

    pub fn is_module(&self) -> bool {
        self.flags.contains("module")
    }

    pub fn is_async(&self) -> bool {
        self.flags.contains("async")
    }

    pub fn is_only_strict(&self) -> bool {
        self.flags.contains("onlyStrict")
    }

    pub fn is_no_strict(&self) -> bool {
        self.flags.contains("noStrict")
    }
}

/// Parses Test262 YAML frontmatter delimited by `/*---` and `---*/`.
pub fn parse_frontmatter(source: &str) -> Test262Frontmatter {
    let mut meta = Test262Frontmatter::default();
    let Some(start) = source.find("/*---") else {
        return meta;
    };
    let rest = &source[start + 5..];
    let Some(end) = rest.find("---*/") else {
        return meta;
    };
    let yaml = &rest[..end];

    let lines: Vec<&str> = yaml.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        let indent = line.len() - line.trim_start().len();

        if let Some((raw_key, raw_val)) = trimmed.split_once(':') {
            let key = raw_key.trim();
            let val = raw_val.trim();

            match key {
                "flags" => {
                    if val.starts_with('[') {
                        meta.flags.extend(parse_inline_list(val));
                        i += 1;
                    } else {
                        let (items, next_i) = parse_block_list(&lines, i + 1, indent);
                        meta.flags.extend(items);
                        i = next_i;
                    }
                }
                "includes" => {
                    if val.starts_with('[') {
                        meta.includes.extend(parse_inline_list(val));
                        i += 1;
                    } else {
                        let (items, next_i) = parse_block_list(&lines, i + 1, indent);
                        meta.includes.extend(items);
                        i = next_i;
                    }
                }
                "features" => {
                    if val.starts_with('[') {
                        meta.features.extend(parse_inline_list(val));
                        i += 1;
                    } else {
                        let (items, next_i) = parse_block_list(&lines, i + 1, indent);
                        meta.features.extend(items);
                        i = next_i;
                    }
                }
                "negative" => {
                    let mut phase = NegativePhase::Runtime;
                    let mut error_type = String::new();
                    let mut j = i + 1;
                    while j < lines.len() {
                        let sub = lines[j];
                        let sub_trim = sub.trim();
                        if sub_trim.is_empty() || sub_trim.starts_with('#') {
                            j += 1;
                            continue;
                        }
                        let sub_indent = sub.len() - sub.trim_start().len();
                        if sub_indent <= indent {
                            break;
                        }
                        if let Some((sk, sv)) = sub_trim.split_once(':') {
                            match sk.trim() {
                                "phase" => {
                                    phase = match sv.trim() {
                                        "parse" => NegativePhase::Parse,
                                        "early" => NegativePhase::Early,
                                        "resolution" => NegativePhase::Resolution,
                                        _ => NegativePhase::Runtime,
                                    };
                                }
                                "type" => {
                                    error_type =
                                        sv.trim().trim_matches('"').trim_matches('\'').to_string();
                                }
                                _ => {}
                            }
                        }
                        j += 1;
                    }
                    meta.negative = Some(NegativeExpectation { phase, error_type });
                    i = j;
                }
                _ => {
                    i += 1;
                }
            }
        } else {
            i += 1;
        }
    }

    meta
}

fn parse_inline_list(val: &str) -> Vec<String> {
    let inner = val.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_block_list(lines: &[&str], start: usize, parent_indent: usize) -> (Vec<String>, usize) {
    let mut items = Vec::new();
    let mut idx = start;
    while idx < lines.len() {
        let line = lines[idx];
        let trim = line.trim();
        if trim.is_empty() || trim.starts_with('#') {
            idx += 1;
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent <= parent_indent && !trim.starts_with('-') {
            break;
        }
        if let Some(rest) = trim.strip_prefix('-') {
            let item = rest.trim().trim_matches('"').trim_matches('\'').to_string();
            if !item.is_empty() {
                items.push(item);
            }
            idx += 1;
        } else {
            break;
        }
    }
    (items, idx)
}

/// Cached loader for `suites/test262/harness/*.js`.
pub struct HarnessCache {
    harness_dir: PathBuf,
    files: BTreeMap<String, String>,
}

impl HarnessCache {
    pub fn new(test262_root: &Path) -> Self {
        Self {
            harness_dir: test262_root.join("harness"),
            files: BTreeMap::new(),
        }
    }

    pub fn get(&mut self, name: &str) -> Result<&str, String> {
        if !self.files.contains_key(name) {
            let path = self.harness_dir.join(name);
            let content = fs::read_to_string(&path)
                .map_err(|e| format!("failed to read harness {}: {e}", path.display()))?;
            self.files.insert(name.to_string(), content);
        }
        Ok(self.files.get(name).map(String::as_str).unwrap_or(""))
    }
}

/// Outcome of executing a single Test262 file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Test262Outcome {
    Pass,
    Fail(String),
    Skip(String),
}

/// Aggregated execution report across a Test262 suite slice.
#[derive(Clone, Debug, Default)]
pub struct Test262Report {
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub failures: Vec<(PathBuf, String)>,
}

impl Test262Report {
    pub fn total_executed(&self) -> usize {
        self.passed + self.failed
    }

    pub fn pass_rate(&self) -> f64 {
        let total = self.total_executed();
        if total == 0 {
            1.0
        } else {
            (self.passed as f64) / (total as f64)
        }
    }
}

/// Installs the Test262 `$262` host hook and `print` function on `global`.
pub fn install_test262_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
) {
    let host_obj = v8::Object::new(scope);

    if let Some(k) = v8::String::new(scope, "global") {
        host_obj.set(scope, k.into(), global.into());
    }
    if let Some(k) = v8::String::new(scope, "createRealm") {
        let f = v8::Function::new(scope, host262_create_realm).unwrap();
        host_obj.set(scope, k.into(), f.into());
    }
    if let Some(k) = v8::String::new(scope, "gc") {
        let f = v8::Function::new(scope, host262_gc).unwrap();
        host_obj.set(scope, k.into(), f.into());
    }
    if let Some(k) = v8::String::new(scope, "detachArrayBuffer") {
        let f = v8::Function::new(scope, host262_detach_array_buffer).unwrap();
        host_obj.set(scope, k.into(), f.into());
    }
    if let Some(k) = v8::String::new(scope, "evalScript") {
        let f = v8::Function::new(scope, host262_eval_script).unwrap();
        host_obj.set(scope, k.into(), f.into());
    }

    if let Some(k) = v8::String::new(scope, "$262") {
        global.set(scope, k.into(), host_obj.into());
    }
    if let Some(k) = v8::String::new(scope, "print") {
        let f = v8::Function::new(scope, host262_print).unwrap();
        global.set(scope, k.into(), f.into());
    }
}

fn host262_print(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::undefined(scope).into());
}

fn host262_gc(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    scope.request_garbage_collection_for_testing(v8::GarbageCollectionType::Full);
    rv.set(v8::undefined(scope).into());
}

fn host262_detach_array_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(args.get(0)) {
        let _ = ab.detach(None);
    }
    rv.set(v8::undefined(scope).into());
}

fn host262_create_realm(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let parent_token = scope.get_current_context().get_security_token(scope);
    let new_ctx = v8::Context::new(scope, Default::default());
    new_ctx.set_security_token(parent_token);
    let new_scope = &mut v8::ContextScope::new(scope, new_ctx);
    let new_global = new_ctx.global(new_scope);
    install_test262_globals(new_scope, new_global);
    if let Some(k) = v8::String::new(new_scope, "$262")
        && let Some(val) = new_global.get(new_scope, k.into())
    {
        rv.set(val);
    }
}

fn host262_eval_script(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let source = args.get(0).to_rust_string_lossy(scope);
    let target_ctx = args
        .this()
        .get_creation_context(scope)
        .unwrap_or_else(|| scope.get_current_context());
    let ctx_scope = &mut v8::ContextScope::new(scope, target_ctx);
    let Some(code) = v8::String::new(ctx_scope, &source) else {
        return;
    };
    let Some(script) = v8::Script::compile(ctx_scope, code, None) else {
        return;
    };
    if let Some(val) = script.run(ctx_scope) {
        rv.set(val);
    }
}

/// Features intentionally skipped because they require host APIs or flags outside V8's core ES profile.
const SKIPPED_FEATURES: &[&str] = &[
    "IsHTMLDDA",
    "CanBlockIsFalse",
    "source-phase-imports-module-source",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VariantMode {
    Raw,
    Sloppy,
    Strict,
    Module,
}

/// Clean-room Test262 execution engine backed by `V8IsolateOwner`.
pub struct Test262Runner {
    harness: HarnessCache,
    owner: V8IsolateOwner,
    max_ticks_per_test: u64,
}

impl Test262Runner {
    pub fn new(test262_root: &Path) -> Result<Self, String> {
        let owner = V8IsolateOwner::new("https://test262.local", 128 * 1024 * 1024, 500_000)
            .map_err(|e| format!("failed to initialize V8IsolateOwner: {e}"))?;
        Ok(Self {
            harness: HarnessCache::new(test262_root),
            owner,
            max_ticks_per_test: 500_000,
        })
    }

    /// Executes a single Test262 file across its applicable strict/sloppy/module variants.
    pub fn run_file(&mut self, path: &Path) -> Test262Outcome {
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("_FIXTURE"))
        {
            return Test262Outcome::Skip("fixture".to_string());
        }

        let source = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => return Test262Outcome::Fail(format!("read error: {e}")),
        };
        let meta = parse_frontmatter(&source);

        for feat in &meta.features {
            if SKIPPED_FEATURES.contains(&feat.as_str()) {
                return Test262Outcome::Skip(format!("unsupported feature {feat}"));
            }
        }
        if meta.flags.contains("CanBlockIsFalse") {
            return Test262Outcome::Skip("CanBlockIsFalse".to_string());
        }

        let mut harness_scripts = Vec::new();
        if !meta.is_raw() {
            match self.harness.get("assert.js") {
                Ok(s) => harness_scripts.push(("assert.js".to_string(), s.to_string())),
                Err(e) => return Test262Outcome::Fail(e),
            }
            match self.harness.get("sta.js") {
                Ok(s) => harness_scripts.push(("sta.js".to_string(), s.to_string())),
                Err(e) => return Test262Outcome::Fail(e),
            }
            for inc in &meta.includes {
                match self.harness.get(inc) {
                    Ok(s) => harness_scripts.push((inc.clone(), s.to_string())),
                    Err(e) => return Test262Outcome::Fail(e),
                }
            }
        }

        let variants = if meta.is_module() {
            vec![VariantMode::Module]
        } else if meta.is_raw() {
            vec![VariantMode::Raw]
        } else if meta.is_only_strict() {
            vec![VariantMode::Strict]
        } else if meta.is_no_strict() {
            vec![VariantMode::Sloppy]
        } else {
            vec![VariantMode::Sloppy, VariantMode::Strict]
        };

        for variant in variants {
            match self.run_variant(path, &source, &meta, &harness_scripts, variant) {
                Test262Outcome::Pass => {}
                other => return other,
            }
        }
        Test262Outcome::Pass
    }

    /// Walks `dir` recursively in sorted order and executes all `.js` tests.
    pub fn run_directory(&mut self, dir: &Path, limit: Option<usize>) -> Test262Report {
        let mut files = Vec::new();
        collect_js_files(dir, &mut files);
        files.sort();
        if let Some(max) = limit {
            files.truncate(max);
        }

        let mut report = Test262Report::default();
        for path in files {
            match self.run_file(&path) {
                Test262Outcome::Pass => report.passed += 1,
                Test262Outcome::Skip(_) => report.skipped += 1,
                Test262Outcome::Fail(reason) => {
                    report.failed += 1;
                    report.failures.push((path, reason));
                }
            }
        }
        report
    }

    fn run_variant(
        &mut self,
        path: &Path,
        source: &str,
        meta: &Test262Frontmatter,
        harness_scripts: &[(String, String)],
        variant: VariantMode,
    ) -> Test262Outcome {
        let is_async = meta.is_async();
        let negative = meta.negative.clone();
        let test_dir = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let test_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("test.js")
            .to_string();

        let body = match variant {
            VariantMode::Strict => format!("\"use strict\";\n{source}"),
            _ => source.to_string(),
        };

        let run_res = self
            .owner
            .run_with_watchdog(Some(self.max_ticks_per_test), |isolate| {
                v8::scope!(handle_scope, isolate);
                let ctx = v8::Context::new(handle_scope, Default::default());
                let scope = &mut v8::ContextScope::new(handle_scope, ctx);
                let global = ctx.global(scope);
                install_test262_globals(scope, global);

                if is_async {
                    let done_shim = r#"
                    var __t262_done = false;
                    var __t262_done_err = undefined;
                    var __t262_has_err = false;
                    function $DONE(err) {
                        __t262_done = true;
                        if (err !== undefined && err !== null) {
                            __t262_has_err = true;
                            __t262_done_err = err;
                        }
                    }
                "#;
                    if let Err(msg) = eval_plain_script(scope, "$DONE_shim.js", done_shim) {
                        return Test262Outcome::Fail(format!("$DONE shim failed: {msg}"));
                    }
                }

                for (h_name, h_src) in harness_scripts {
                    if let Err(msg) = eval_plain_script(scope, h_name, h_src) {
                        return Test262Outcome::Fail(format!("harness `{h_name}` failed: {msg}"));
                    }
                }

                if variant == VariantMode::Module {
                    return evaluate_module_variant(
                        scope,
                        &test_dir,
                        &test_name,
                        &body,
                        negative.as_ref(),
                    );
                }

                let compile_res = compile_script_with_name(scope, &test_name, &body);
                let script = match compile_res {
                    Ok(s) => {
                        if let Some(ref neg) = negative
                            && matches!(neg.phase, NegativePhase::Parse | NegativePhase::Early)
                        {
                            return Test262Outcome::Fail(format!(
                                "expected {:?} error `{}`, but compilation succeeded",
                                neg.phase, neg.error_type
                            ));
                        }
                        s
                    }
                    Err(err_msg) => {
                        return verify_negative_or_fail(
                            negative.as_ref(),
                            &[NegativePhase::Parse, NegativePhase::Early],
                            &err_msg,
                        );
                    }
                };

                let run_outcome = run_compiled_script(scope, script);
                scope.perform_microtask_checkpoint();
                if is_async {
                    EventLoopDriver::run_until_idle(scope, 16, Duration::from_millis(50));
                }

                match run_outcome {
                    Ok(()) => {
                        if is_async {
                            let done_status = read_async_done_status(scope);
                            match done_status {
                                AsyncDoneStatus::DoneOk => {
                                    if let Some(ref neg) = negative {
                                        Test262Outcome::Fail(format!(
                                            "expected {:?} error `{}`, but async test passed",
                                            neg.phase, neg.error_type
                                        ))
                                    } else {
                                        Test262Outcome::Pass
                                    }
                                }
                                AsyncDoneStatus::DoneError(err_msg) => verify_negative_or_fail(
                                    negative.as_ref(),
                                    &[NegativePhase::Runtime],
                                    &err_msg,
                                ),
                                AsyncDoneStatus::NotCalled => Test262Outcome::Fail(
                                    "async test finished without calling $DONE".to_string(),
                                ),
                            }
                        } else if let Some(ref neg) = negative {
                            Test262Outcome::Fail(format!(
                                "expected {:?} error `{}`, but script succeeded ({variant:?})",
                                neg.phase, neg.error_type
                            ))
                        } else {
                            Test262Outcome::Pass
                        }
                    }
                    Err(err_msg) => verify_negative_or_fail(
                        negative.as_ref(),
                        &[NegativePhase::Runtime],
                        &err_msg,
                    ),
                }
            });

        match run_res {
            Ok((outcome, _)) => outcome,
            Err(e) => Test262Outcome::Fail(format!("isolate error: {e}")),
        }
    }
}

fn compile_script_with_name<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    source: &str,
) -> Result<v8::Local<'s, v8::Script>, String> {
    let compiled = {
        v8::tc_scope!(try_catch, scope);
        let code = v8::String::new(try_catch, source)
            .ok_or_else(|| "failed to allocate script string".to_string())?;
        let res_name =
            v8::String::new(try_catch, name).unwrap_or_else(|| v8::String::empty(try_catch));
        let origin = v8::ScriptOrigin::new(
            try_catch,
            res_name.into(),
            0,
            0,
            false,
            -1,
            None,
            false,
            false,
            false,
            None,
        );
        if let Some(script) = v8::Script::compile(try_catch, code, Some(&origin)) {
            Ok(v8::Global::new(try_catch, script))
        } else {
            let msg = try_catch.exception().map_or_else(
                || "SyntaxError".to_string(),
                |v| v.to_rust_string_lossy(try_catch),
            );
            Err(msg)
        }
    };
    compiled.map(|g| v8::Local::new(scope, g))
}

fn run_compiled_script(
    scope: &mut v8::PinScope<'_, '_>,
    script: v8::Local<'_, v8::Script>,
) -> Result<(), String> {
    v8::tc_scope!(try_catch, scope);
    if script.run(try_catch).is_some() {
        Ok(())
    } else {
        let msg = try_catch.exception().map_or_else(
            || "Error".to_string(),
            |v| v.to_rust_string_lossy(try_catch),
        );
        Err(msg)
    }
}

fn eval_plain_script(
    scope: &mut v8::PinScope<'_, '_>,
    name: &str,
    source: &str,
) -> Result<(), String> {
    let script = compile_script_with_name(scope, name, source)?;
    run_compiled_script(scope, script)
}

enum AsyncDoneStatus {
    DoneOk,
    DoneError(String),
    NotCalled,
}

fn read_async_done_status(scope: &mut v8::PinScope<'_, '_>) -> AsyncDoneStatus {
    let global = scope.get_current_context().global(scope);
    let done = v8::String::new(scope, "__t262_done")
        .and_then(|k| global.get(scope, k.into()))
        .map(|v| v.boolean_value(scope))
        .unwrap_or(false);
    if !done {
        return AsyncDoneStatus::NotCalled;
    }
    let has_err = v8::String::new(scope, "__t262_has_err")
        .and_then(|k| global.get(scope, k.into()))
        .map(|v| v.boolean_value(scope))
        .unwrap_or(false);
    if !has_err {
        return AsyncDoneStatus::DoneOk;
    }
    let err_str = v8::String::new(scope, "__t262_done_err")
        .and_then(|k| global.get(scope, k.into()))
        .map(|v| v.to_rust_string_lossy(scope))
        .unwrap_or_else(|| "Error".to_string());
    AsyncDoneStatus::DoneError(err_str)
}

fn evaluate_module_variant(
    scope: &mut v8::PinScope<'_, '_>,
    test_dir: &Path,
    test_name: &str,
    source: &str,
    negative: Option<&NegativeExpectation>,
) -> Test262Outcome {
    let compiled_global = {
        v8::tc_scope!(try_catch, scope);
        let Some(code) = v8::String::new(try_catch, source) else {
            return Test262Outcome::Fail("failed to allocate module string".to_string());
        };
        let res_name =
            v8::String::new(try_catch, test_name).unwrap_or_else(|| v8::String::empty(try_catch));
        let origin = v8::ScriptOrigin::new(
            try_catch,
            res_name.into(),
            0,
            0,
            false,
            -1,
            None,
            false,
            false,
            true,
            None,
        );
        let mut src = v8::script_compiler::Source::new(code, Some(&origin));
        match v8::script_compiler::compile_module(try_catch, &mut src) {
            Some(m) => Ok(v8::Global::new(try_catch, m)),
            None => Err(try_catch.exception().map_or_else(
                || "SyntaxError".to_string(),
                |v| v.to_rust_string_lossy(try_catch),
            )),
        }
    };

    let module = match compiled_global {
        Ok(g) => v8::Local::new(scope, g),
        Err(err_msg) => {
            return verify_negative_or_fail(
                negative,
                &[NegativePhase::Parse, NegativePhase::Early],
                &err_msg,
            );
        }
    };

    if let Some(neg) = negative
        && matches!(neg.phase, NegativePhase::Parse | NegativePhase::Early)
    {
        return Test262Outcome::Fail(format!(
            "expected {:?} error `{}`, but module compiled",
            neg.phase, neg.error_type
        ));
    }

    // Store module search directory in isolate slot for relative `./` imports.
    scope
        .as_mut()
        .set_slot(crate::v8_ffi::ModuleResolverDirSlot(test_dir.to_path_buf()));

    let inst_res = {
        v8::tc_scope!(try_catch, scope);
        if module
            .instantiate_module(try_catch, crate::v8_ffi::module_resolve_relative_trampoline)
            .unwrap_or(false)
        {
            Ok(())
        } else {
            Err(try_catch.exception().map_or_else(
                || "SyntaxError".to_string(),
                |v| v.to_rust_string_lossy(try_catch),
            ))
        }
    };

    if let Err(err_msg) = inst_res {
        return verify_negative_or_fail(
            negative,
            &[
                NegativePhase::Resolution,
                NegativePhase::Early,
                NegativePhase::Parse,
            ],
            &err_msg,
        );
    }

    if let Some(neg) = negative
        && neg.phase == NegativePhase::Resolution
    {
        return Test262Outcome::Fail(format!(
            "expected resolution error `{}`, but instantiation succeeded",
            neg.error_type
        ));
    }

    let eval_res = {
        v8::tc_scope!(try_catch, scope);
        if let Some(val) = module.evaluate(try_catch) {
            try_catch.perform_microtask_checkpoint();
            if let Ok(promise) = v8::Local::<v8::Promise>::try_from(val)
                && promise.state() == v8::PromiseState::Rejected
            {
                let err_str = promise.result(try_catch).to_rust_string_lossy(try_catch);
                Err(err_str)
            } else {
                Ok(())
            }
        } else {
            Err(try_catch.exception().map_or_else(
                || "Error".to_string(),
                |v| v.to_rust_string_lossy(try_catch),
            ))
        }
    };

    match eval_res {
        Ok(()) => {
            if let Some(neg) = negative {
                Test262Outcome::Fail(format!(
                    "expected {:?} error `{}`, but module evaluated cleanly",
                    neg.phase, neg.error_type
                ))
            } else {
                Test262Outcome::Pass
            }
        }
        Err(err_msg) => verify_negative_or_fail(negative, &[NegativePhase::Runtime], &err_msg),
    }
}

fn verify_negative_or_fail(
    negative: Option<&NegativeExpectation>,
    allowed_phases: &[NegativePhase],
    actual_error: &str,
) -> Test262Outcome {
    let Some(neg) = negative else {
        return Test262Outcome::Fail(format!("unexpected error: {actual_error}"));
    };
    if !allowed_phases.contains(&neg.phase) {
        return Test262Outcome::Fail(format!(
            "expected error in phase {:?}, but failed in {:?}: {actual_error}",
            neg.phase, allowed_phases,
        ));
    }
    if neg.error_type.is_empty()
        || actual_error.contains(&neg.error_type)
        || neg.error_type == "Test262Error" && actual_error.contains("Test262")
    {
        Test262Outcome::Pass
    } else {
        Test262Outcome::Fail(format!(
            "expected negative error type `{}`, got `{actual_error}`",
            neg.error_type
        ))
    }
}

fn collect_js_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_js_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("js") {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_test262_yaml_frontmatter_variants() {
        let src = r#"/*---
description: Async negative test
esid: sec-test
negative:
  phase: runtime
  type: TypeError
flags: [onlyStrict, async]
includes:
  - propertyHelper.js
  - compareArray.js
features: [BigInt, Promise]
---*/
assert.throws(TypeError, () => {});
"#;
        let meta = parse_frontmatter(src);
        assert_eq!(
            meta.negative,
            Some(NegativeExpectation {
                phase: NegativePhase::Runtime,
                error_type: "TypeError".to_string()
            })
        );
        assert!(meta.is_only_strict());
        assert!(meta.is_async());
        assert_eq!(meta.includes, vec!["propertyHelper.js", "compareArray.js"]);
        assert_eq!(meta.features, vec!["BigInt", "Promise"]);
    }
}
