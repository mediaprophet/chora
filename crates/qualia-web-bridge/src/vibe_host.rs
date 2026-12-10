// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room VibeScript host engine (`ScriptEngineKind::VibeScript`), `E300` capability gate,
//! `vibescript-abi` Sentinel admission/receipt lifecycle, and live `.vibe` hot-reload overlay (`ATP-12B-4`).

use crate::error::BridgeError;
use browser_abi::gc::GcHeapStats;
use browser_abi::ipc::Nonce;
use browser_abi::script::{
    GcControl, ScriptEngineKind, ScriptEvalOutcome, ScriptEvalRequest, ScriptHost, ScriptHostError,
    ScriptRealmConfig, ScriptRealmId,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::{BTreeMap, BTreeSet};
use vibescript_abi::{
    AdmissionRequest, AdmissionTicket, CompletionStatus, EffectSet, ExecutionMode,
    ExecutionReceiptHeader, NQuin48, PreparedCallHandle, RegistryGeneration, ResourceEnvelope,
    SentinelPolicyGate, StableFuncId, VibeOpCode, VibeTrap, q_hash_str,
};

/// 42 MiB Prolog Sentinel hot-path arena cap (`vibescript-abi` / QualiaDB invariant).
pub const PROLOG_SENTINEL_MAX_BYTES: usize = 42 * 1024 * 1024;

/// Evaluation report emitted by [`VibeHostAdapter::evaluate_module`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VibeEvalReport {
    pub value_json: Option<String>,
    pub ticks_used: u64,
    pub declared_capabilities: Vec<String>,
    pub invoked_capabilities: Vec<String>,
    pub receipt_quins: Option<(NQuin48Bytes, NQuin48Bytes)>,
    pub used_overlay: bool,
}

/// Serializable `[u64; 6]` mirror of [`NQuin48`] for reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NQuin48Bytes(pub [u64; 6]);

impl From<NQuin48> for NQuin48Bytes {
    fn from(q: NQuin48) -> Self {
        Self(q.0)
    }
}

impl From<NQuin48Bytes> for NQuin48 {
    fn from(b: NQuin48Bytes) -> Self {
        NQuin48(b.0)
    }
}

/// Clean adapter seam decoupling `qualia-web-bridge` from the concrete VibeScript engine.
///
/// If Coordinator later enables `qualiaDB/crates/vibe` behind workspace patches, an adapter
/// implementing this trait drops in with zero API change.
pub trait VibeHostAdapter: Send + Sync {
    fn evaluate_module(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
        max_ticks: u64,
        allowed_capabilities: Option<&BTreeSet<String>>,
    ) -> Result<VibeEvalReport, BridgeError>;

    fn install_overlay(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
    ) -> Result<(), BridgeError>;

    fn clear_overlay(&mut self, realm: ScriptRealmId, source_name: &str) -> bool;
}

/// Deterministic `SentinelPolicyGate` enforcing the 42 MiB Prolog Sentinel budget,
/// policy generations, resource bounds, and `NQuin48` receipt sealing.
#[derive(Debug)]
pub struct BuiltInSentinelGate {
    alive: bool,
    policy_generation: u64,
    next_ticket_id: u64,
    max_scratch_bytes: u32,
    admitted: BTreeMap<u64, AdmissionTicket>,
    committed: Vec<(ExecutionReceiptHeader, [NQuin48; 2])>,
}

impl Default for BuiltInSentinelGate {
    fn default() -> Self {
        Self {
            alive: true,
            policy_generation: 1,
            next_ticket_id: 1,
            max_scratch_bytes: PROLOG_SENTINEL_MAX_BYTES as u32,
            admitted: BTreeMap::new(),
            committed: Vec::new(),
        }
    }
}

impl BuiltInSentinelGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_alive(&mut self, alive: bool) {
        self.alive = alive;
    }

    pub fn bump_policy_generation(&mut self) -> u64 {
        self.policy_generation = self.policy_generation.saturating_add(1);
        self.policy_generation
    }

    pub fn committed_receipts(&self) -> &[(ExecutionReceiptHeader, [NQuin48; 2])] {
        &self.committed
    }
}

impl SentinelPolicyGate for BuiltInSentinelGate {
    fn is_controller_alive(&self) -> bool {
        self.alive
    }

    fn current_policy_generation(&self) -> u64 {
        self.policy_generation
    }

    fn admit_call(&mut self, request: &AdmissionRequest) -> Result<AdmissionTicket, VibeTrap> {
        if !self.alive {
            return Err(VibeTrap::SentinelUnavailable);
        }
        if request.declared_envelope.max_scratch_bytes > self.max_scratch_bytes {
            return Err(VibeTrap::ResourceEnvelopeExceeded);
        }
        if request.mode == ExecutionMode::GovernedApplication
            && request
                .requested_effects
                .contains_all(EffectSet::EXTERNAL_NET)
        {
            return Err(VibeTrap::EffectNotPermittedInMode);
        }
        let ticket_id = self.next_ticket_id;
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        let ticket = AdmissionTicket {
            ticket_id,
            policy_generation: self.policy_generation,
            actor_did_hash: request.actor_did_hash,
            context_world_hash: request.context_world_hash,
            granted_effects: request.requested_effects,
            approved_envelope: request.declared_envelope,
            expiry_lamport: request.lamport_timestamp.saturating_add(1_000),
            simulated: matches!(request.mode, ExecutionMode::SimulatedGovernanceTest),
        };
        self.admitted.insert(ticket_id, ticket);
        Ok(ticket)
    }

    fn validate_post_execution(
        &mut self,
        ticket: &AdmissionTicket,
        _opcode: VibeOpCode,
        ticks_consumed: u64,
        output_bytes_written: usize,
        _output_digest: u64,
    ) -> Result<(), VibeTrap> {
        if !self.alive {
            return Err(VibeTrap::SentinelUnavailable);
        }
        if ticket.policy_generation != self.policy_generation {
            return Err(VibeTrap::MidExecutionPolicyRevoked);
        }
        if ticks_consumed > ticket.approved_envelope.max_ticks {
            return Err(VibeTrap::TickBudgetExhausted);
        }
        if output_bytes_written > ticket.approved_envelope.max_output_bytes as usize {
            return Err(VibeTrap::OutputBufferTooSmall);
        }
        Ok(())
    }

    fn commit_receipt(
        &mut self,
        receipt: &ExecutionReceiptHeader,
    ) -> Result<[NQuin48; 2], VibeTrap> {
        if !self.alive {
            return Err(VibeTrap::ReceiptPersistenceFailed);
        }
        let quins = receipt.to_audit_nquins();
        if !quins[0].verify_parity() || !quins[1].verify_parity() {
            return Err(VibeTrap::InvalidQuinParity);
        }
        self.admitted.remove(&receipt.ticket_id);
        self.committed.push((*receipt, quins));
        Ok(quins)
    }
}

#[derive(Clone, Debug)]
struct RealmState {
    config: ScriptRealmConfig,
    allowed_capabilities: Option<BTreeSet<String>>,
    overlays: BTreeMap<String, String>,
    heap_used_bytes: usize,
    object_count: usize,
    eval_count: u64,
}

/// Clean-room VibeScript host engine (`ScriptEngineKind::VibeScript`) implementing
/// `ScriptHost`, `GcControl`, `VibeHostAdapter`, `E300` capability enforcement,
/// `vibescript-abi` Sentinel lifecycle, and live `.vibe` hot-reload overlays.
pub struct VibeScriptHost {
    next_realm_id: u64,
    realms: BTreeMap<ScriptRealmId, RealmState>,
    sentinel: BuiltInSentinelGate,
    lamport_clock: u64,
    #[allow(clippy::type_complexity)]
    custom_invoker:
        Option<Box<dyn Fn(&str, &JsonValue) -> Result<JsonValue, BridgeError> + Send + Sync>>,
}

impl Default for VibeScriptHost {
    fn default() -> Self {
        Self::new()
    }
}

impl VibeScriptHost {
    pub fn new() -> Self {
        Self {
            next_realm_id: 1,
            realms: BTreeMap::new(),
            sentinel: BuiltInSentinelGate::new(),
            lamport_clock: 1,
            custom_invoker: None,
        }
    }

    pub fn with_capability_invoker<F>(mut self, invoker: F) -> Self
    where
        F: Fn(&str, &JsonValue) -> Result<JsonValue, BridgeError> + Send + Sync + 'static,
    {
        self.custom_invoker = Some(Box::new(invoker));
        self
    }

    pub fn sentinel(&self) -> &BuiltInSentinelGate {
        &self.sentinel
    }

    pub fn sentinel_mut(&mut self) -> &mut BuiltInSentinelGate {
        &mut self.sentinel
    }

    /// Restricts a realm to an explicit allow-list of capability IDs (e.g. from `.qap` manifest).
    pub fn set_realm_allowed_capabilities(
        &mut self,
        realm: ScriptRealmId,
        caps: BTreeSet<String>,
    ) -> Result<(), ScriptHostError> {
        let state = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        state.allowed_capabilities = Some(caps);
        Ok(())
    }

    /// Installs or replaces a live `.vibe` overlay for `(realm, source_name)` without Rust rebuild.
    pub fn install_overlay_for_realm(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
    ) -> Result<(), BridgeError> {
        self.install_overlay(realm, source_name, source_utf8)
    }

    /// Evaluates a `.vibe` module with full `VibeEvalReport` diagnostics and `NQuin48` receipts.
    pub fn eval_vibe_report(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
    ) -> Result<VibeEvalReport, BridgeError> {
        let (max_ticks, allowed_caps) = {
            let state = self
                .realms
                .get(&realm)
                .ok_or_else(|| BridgeError::VibeScript(format!("unknown realm {realm:?}")))?;
            (state.config.max_ticks, state.allowed_capabilities.clone())
        };
        self.evaluate_module(
            realm,
            source_name,
            source_utf8,
            max_ticks,
            allowed_caps.as_ref(),
        )
    }

    fn invoke_governed_capability(
        &mut self,
        origin: &str,
        cap_id: &str,
        args: &JsonValue,
        ticks_remaining: u64,
    ) -> Result<(JsonValue, [NQuin48; 2]), BridgeError> {
        self.lamport_clock = self.lamport_clock.saturating_add(1);
        let ts = self.lamport_clock;
        let provider_iri = format!(
            "https://qualiadb.org/ext/{}",
            cap_id.split('.').next().unwrap_or("core")
        );
        let func_iri = format!("https://qualiadb.org/ext/{cap_id}");
        let stable_id = StableFuncId::new(1, (q_hash_str(cap_id) & 0xFFFF) as u16);
        let handle = PreparedCallHandle {
            opcode: VibeOpCode::pack(1, stable_id),
            registry_generation: RegistryGeneration::INITIAL,
            reserved: 0,
            provider_iri_hash: q_hash_str(&provider_iri),
            func_iri_hash: q_hash_str(&func_iri),
            contract_digest: crate::qecp::sha256_bytes(cap_id.as_bytes()),
        };

        let req = AdmissionRequest {
            handle,
            actor_did_hash: q_hash_str(origin),
            context_world_hash: q_hash_str(origin),
            lamport_timestamp: ts,
            mode: ExecutionMode::GovernedApplication,
            requested_effects: EffectSet::GRAPH_READ,
            declared_envelope: ResourceEnvelope::hot_zero_heap(ticks_remaining.max(16), 64 * 1024),
            input_fingerprint: q_hash_str(&args.to_string()),
        };

        let ticket = self
            .sentinel
            .admit_call(&req)
            .map_err(|t| BridgeError::VibeScript(format!("Sentinel admit rejected: {t:?}")))?;

        let result_val = if let Some(custom) = &self.custom_invoker {
            custom(cap_id, args)?
        } else {
            default_capability_dispatch(cap_id, args)
        };

        let encoded = result_val.to_string();
        let output_digest = q_hash_str(&encoded);
        self.sentinel
            .validate_post_execution(&ticket, handle.opcode, 4, encoded.len(), output_digest)
            .map_err(|t| BridgeError::VibeScript(format!("Sentinel validate failed: {t:?}")))?;

        let receipt = ExecutionReceiptHeader {
            ticket_id: ticket.ticket_id,
            actor_did_hash: req.actor_did_hash,
            provider_iri_hash: handle.provider_iri_hash,
            func_iri_hash: handle.func_iri_hash,
            stable_id,
            mode: ExecutionMode::GovernedApplication,
            status: CompletionStatus::Committed,
            simulated: false,
            reserved: [0; 5],
            policy_generation: ticket.policy_generation,
            registry_generation: RegistryGeneration::INITIAL,
            ticks_consumed: 4,
            output_bytes_written: encoded.len() as u32,
            trap_code: 0,
            failure_stage: 0,
            input_output_fold_hash: req.input_fingerprint ^ output_digest,
            lamport_timestamp: ts + 1,
        };
        let quins = self
            .sentinel
            .commit_receipt(&receipt)
            .map_err(|t| BridgeError::VibeScript(format!("Sentinel commit failed: {t:?}")))?;
        Ok((result_val, quins))
    }
}

fn default_capability_dispatch(cap_id: &str, args: &JsonValue) -> JsonValue {
    let mut map = JsonMap::new();
    map.insert(
        "capability".to_string(),
        JsonValue::String(cap_id.to_string()),
    );
    map.insert("status".to_string(), JsonValue::String("ok".to_string()));
    map.insert("input".to_string(), args.clone());
    JsonValue::Object(map)
}

impl VibeHostAdapter for VibeScriptHost {
    fn evaluate_module(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
        max_ticks: u64,
        allowed_capabilities: Option<&BTreeSet<String>>,
    ) -> Result<VibeEvalReport, BridgeError> {
        let (origin, overlay_opt) = {
            let state = self
                .realms
                .get(&realm)
                .ok_or_else(|| BridgeError::VibeScript(format!("unknown realm {realm:?}")))?;
            (
                state.config.origin.clone(),
                state.overlays.get(source_name).cloned(),
            )
        };
        let (effective_src, used_overlay) = match overlay_opt {
            Some(ref ov) => (ov.as_str(), true),
            None => (source_utf8, false),
        };

        let program = parse_vibe_module(effective_src)?;
        let declared_set: BTreeSet<String> =
            program.declared_capabilities.iter().cloned().collect();

        // Check static E300 capability declarations across all capability.invoke sites.
        for invoked in &program.referenced_capabilities {
            if !declared_set.contains(invoked) {
                return Err(BridgeError::UndeclaredCapability(format!(
                    "E300: capability '{invoked}' invoked without 'requires [ capability(\"{invoked}\") ];'"
                )));
            }
            if let Some(allowed) = allowed_capabilities
                && !allowed.contains(invoked)
            {
                return Err(BridgeError::UnauthorizedCaller(format!(
                    "capability '{invoked}' is not permitted in realm policy"
                )));
            }
        }

        let mut env = EvalEnv {
            vars: BTreeMap::new(),
            functions: program.functions.clone(),
            declared_capabilities: declared_set,
            allowed_capabilities: allowed_capabilities.cloned(),
            ticks_used: 0,
            max_ticks,
            invoked_capabilities: Vec::new(),
            last_quins: None,
        };

        let mut last_val = JsonValue::Null;
        for stmt in &program.top_level {
            last_val = eval_stmt(stmt, &mut env, self, &origin, true)?;
        }

        // If `main` function exists and no explicit top-level non-null result was produced, call `main()`.
        if (program.top_level.is_empty() || matches!(last_val, JsonValue::Null))
            && let Some(main_fn) = program.functions.get("main").cloned()
        {
            last_val = eval_function_call(&main_fn, &[], &mut env, self, &origin)?;
        }

        if let Some(state) = self.realms.get_mut(&realm) {
            state.heap_used_bytes = effective_src.len().saturating_add(env.vars.len() * 64);
            state.object_count = env.vars.len().saturating_add(env.functions.len());
            state.eval_count = state.eval_count.saturating_add(1);
            if state.heap_used_bytes > state.config.max_heap_bytes {
                return Err(BridgeError::SentinelBudgetExceeded(
                    "realm heap exceeded configured limit".into(),
                ));
            }
        }

        Ok(VibeEvalReport {
            value_json: Some(last_val.to_string()),
            ticks_used: env.ticks_used,
            declared_capabilities: program.declared_capabilities,
            invoked_capabilities: env.invoked_capabilities,
            receipt_quins: env
                .last_quins
                .map(|[a, b]| (NQuin48Bytes::from(a), NQuin48Bytes::from(b))),
            used_overlay,
        })
    }

    fn install_overlay(
        &mut self,
        realm: ScriptRealmId,
        source_name: &str,
        source_utf8: &str,
    ) -> Result<(), BridgeError> {
        let state = self
            .realms
            .get_mut(&realm)
            .ok_or_else(|| BridgeError::VibeScript(format!("unknown realm {realm:?}")))?;
        state
            .overlays
            .insert(source_name.to_string(), source_utf8.to_string());
        Ok(())
    }

    fn clear_overlay(&mut self, realm: ScriptRealmId, source_name: &str) -> bool {
        self.realms
            .get_mut(&realm)
            .and_then(|s| s.overlays.remove(source_name))
            .is_some()
    }
}

impl ScriptHost for VibeScriptHost {
    fn engine_kind(&self) -> ScriptEngineKind {
        ScriptEngineKind::VibeScript
    }

    fn create_realm(
        &mut self,
        config: ScriptRealmConfig,
    ) -> Result<ScriptRealmId, ScriptHostError> {
        if config.max_heap_bytes == 0 || config.max_heap_bytes > PROLOG_SENTINEL_MAX_BYTES {
            return Err(ScriptHostError::HeapLimitExceeded);
        }
        let id = ScriptRealmId(self.next_realm_id);
        self.next_realm_id = self.next_realm_id.saturating_add(1);
        self.realms.insert(
            id,
            RealmState {
                config,
                allowed_capabilities: None,
                overlays: BTreeMap::new(),
                heap_used_bytes: 0,
                object_count: 0,
                eval_count: 0,
            },
        );
        Ok(id)
    }

    fn eval_source(
        &mut self,
        request: ScriptEvalRequest,
    ) -> Result<ScriptEvalOutcome, ScriptHostError> {
        let (max_ticks, allowed) = {
            let state = self
                .realms
                .get(&request.realm)
                .ok_or(ScriptHostError::UnknownRealm(request.realm))?;
            (state.config.max_ticks, state.allowed_capabilities.clone())
        };
        let report = self
            .evaluate_module(
                request.realm,
                &request.source_name,
                &request.source_utf8,
                max_ticks,
                allowed.as_ref(),
            )
            .map_err(ScriptHostError::from)?;
        Ok(ScriptEvalOutcome {
            value_json: report.value_json,
            exception: None,
            ticks_used: report.ticks_used,
        })
    }

    fn notify_navigation_epoch(
        &mut self,
        realm: ScriptRealmId,
        new_epoch: Nonce,
    ) -> Result<(), ScriptHostError> {
        let state = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        state.config.navigation_epoch = new_epoch;
        Ok(())
    }

    fn teardown_realm(&mut self, realm: ScriptRealmId) -> Result<(), ScriptHostError> {
        self.realms
            .remove(&realm)
            .map(|_| ())
            .ok_or(ScriptHostError::UnknownRealm(realm))
    }

    fn gc_collect(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let state = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        state.heap_used_bytes = state.overlays.values().map(String::len).sum();
        Ok(GcHeapStats {
            used_bytes: state.heap_used_bytes,
            allocated_bytes: state.config.max_heap_bytes,
            object_count: state.object_count,
        })
    }
}

impl GcControl for VibeScriptHost {
    fn collect_garbage(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        self.gc_collect(realm)
    }

    fn heap_stats(&self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let state = self
            .realms
            .get(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(GcHeapStats {
            used_bytes: state.heap_used_bytes,
            allocated_bytes: state.config.max_heap_bytes,
            object_count: state.object_count,
        })
    }
}

// ============================================================================
// Clean-Room VibeScript 0.1 / 0.2 Parser & Bounded Evaluator
// ============================================================================

#[derive(Clone, Debug)]
struct VibeFn {
    params: Vec<String>,
    body: Vec<Stmt>,
    is_effect: bool,
}

#[derive(Clone, Debug)]
struct ParsedModule {
    declared_capabilities: Vec<String>,
    referenced_capabilities: Vec<String>,
    functions: BTreeMap<String, VibeFn>,
    top_level: Vec<Stmt>,
}

#[derive(Clone, Debug)]
enum Stmt {
    Let { name: String, expr: Expr },
    Return(Expr),
    Expr(Expr),
}

#[derive(Clone, Debug)]
enum Expr {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
    Array(Vec<Expr>),
    Object(Vec<(String, Expr)>),
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    CapabilityInvoke {
        cap_id: String,
        arg: Box<Expr>,
    },
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
}

struct EvalEnv {
    vars: BTreeMap<String, JsonValue>,
    functions: BTreeMap<String, VibeFn>,
    declared_capabilities: BTreeSet<String>,
    allowed_capabilities: Option<BTreeSet<String>>,
    ticks_used: u64,
    max_ticks: u64,
    invoked_capabilities: Vec<String>,
    last_quins: Option<[NQuin48; 2]>,
}

impl EvalEnv {
    fn tick(&mut self) -> Result<(), BridgeError> {
        self.ticks_used = self.ticks_used.saturating_add(1);
        if self.ticks_used > self.max_ticks {
            return Err(BridgeError::TickBudgetExhausted);
        }
        Ok(())
    }
}

fn eval_stmt(
    stmt: &Stmt,
    env: &mut EvalEnv,
    host: &mut VibeScriptHost,
    origin: &str,
    in_effect_context: bool,
) -> Result<JsonValue, BridgeError> {
    env.tick()?;
    match stmt {
        Stmt::Let { name, expr } => {
            let val = eval_expr(expr, env, host, origin, in_effect_context)?;
            env.vars.insert(name.clone(), val.clone());
            Ok(val)
        }
        Stmt::Return(expr) | Stmt::Expr(expr) => {
            eval_expr(expr, env, host, origin, in_effect_context)
        }
    }
}

fn eval_function_call(
    func: &VibeFn,
    arg_vals: &[JsonValue],
    env: &mut EvalEnv,
    host: &mut VibeScriptHost,
    origin: &str,
) -> Result<JsonValue, BridgeError> {
    env.tick()?;
    let saved_vars = env.vars.clone();
    for (param, val) in func.params.iter().zip(arg_vals.iter()) {
        env.vars.insert(param.clone(), val.clone());
    }
    let mut last = JsonValue::Null;
    for stmt in &func.body {
        last = eval_stmt(stmt, env, host, origin, func.is_effect)?;
        if matches!(stmt, Stmt::Return(_)) {
            break;
        }
    }
    env.vars = saved_vars;
    Ok(last)
}

fn eval_expr(
    expr: &Expr,
    env: &mut EvalEnv,
    host: &mut VibeScriptHost,
    origin: &str,
    in_effect_context: bool,
) -> Result<JsonValue, BridgeError> {
    env.tick()?;
    match expr {
        Expr::Null => Ok(JsonValue::Null),
        Expr::Bool(b) => Ok(JsonValue::Bool(*b)),
        Expr::Int(i) => Ok(JsonValue::Number((*i).into())),
        Expr::Float(f) => Ok(serde_json::Number::from_f64(*f)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null)),
        Expr::Str(s) => Ok(JsonValue::String(s.clone())),
        Expr::Ident(name) => env
            .vars
            .get(name)
            .cloned()
            .ok_or_else(|| BridgeError::VibeScript(format!("undefined identifier '{name}'"))),
        Expr::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_expr(item, env, host, origin, in_effect_context)?);
            }
            Ok(JsonValue::Array(out))
        }
        Expr::Object(entries) => {
            let mut map = JsonMap::new();
            for (k, v) in entries {
                map.insert(
                    k.clone(),
                    eval_expr(v, env, host, origin, in_effect_context)?,
                );
            }
            Ok(JsonValue::Object(map))
        }
        Expr::Binary { op, left, right } => {
            let l = eval_expr(left, env, host, origin, in_effect_context)?;
            let r = eval_expr(right, env, host, origin, in_effect_context)?;
            eval_binary(*op, l, r)
        }
        Expr::Call { callee, args } => {
            let func =
                env.functions.get(callee).cloned().ok_or_else(|| {
                    BridgeError::VibeScript(format!("unknown function '{callee}'"))
                })?;
            let mut arg_vals = Vec::with_capacity(args.len());
            for a in args {
                arg_vals.push(eval_expr(a, env, host, origin, in_effect_context)?);
            }
            eval_function_call(&func, &arg_vals, env, host, origin)
        }
        Expr::CapabilityInvoke { cap_id, arg } => {
            if !in_effect_context {
                return Err(BridgeError::UndeclaredCapability(format!(
                    "E300: capability.invoke('{cap_id}') requires an 'effect fn' or governed top-level block"
                )));
            }
            if !env.declared_capabilities.contains(cap_id) {
                return Err(BridgeError::UndeclaredCapability(format!(
                    "E300: capability '{cap_id}' not declared in 'requires [ capability(...) ];'"
                )));
            }
            if let Some(allowed) = &env.allowed_capabilities
                && !allowed.contains(cap_id)
            {
                return Err(BridgeError::UnauthorizedCaller(format!(
                    "capability '{cap_id}' denied by realm policy"
                )));
            }
            let arg_val = eval_expr(arg, env, host, origin, in_effect_context)?;
            let (res, quins) =
                host.invoke_governed_capability(origin, cap_id, &arg_val, env.max_ticks)?;
            env.invoked_capabilities.push(cap_id.clone());
            env.last_quins = Some(quins);
            Ok(res)
        }
    }
}

fn eval_binary(op: BinOp, l: JsonValue, r: JsonValue) -> Result<JsonValue, BridgeError> {
    match op {
        BinOp::Eq => Ok(JsonValue::Bool(l == r)),
        BinOp::Ne => Ok(JsonValue::Bool(l != r)),
        BinOp::Add => match (l, r) {
            (JsonValue::Number(a), JsonValue::Number(b)) => {
                if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                    Ok(JsonValue::Number((ia.saturating_add(ib)).into()))
                } else {
                    let fa = a.as_f64().unwrap_or(0.0);
                    let fb = b.as_f64().unwrap_or(0.0);
                    Ok(serde_json::Number::from_f64(fa + fb)
                        .map(JsonValue::Number)
                        .unwrap_or(JsonValue::Null))
                }
            }
            (JsonValue::String(a), JsonValue::String(b)) => {
                Ok(JsonValue::String(format!("{a}{b}")))
            }
            (JsonValue::String(a), other) => Ok(JsonValue::String(format!("{a}{other}"))),
            _ => Err(BridgeError::VibeScript(
                "unsupported operands for '+'".into(),
            )),
        },
        BinOp::Sub => num_op(l, r, |a, b| a - b, |a, b| a - b),
        BinOp::Mul => num_op(l, r, |a, b| a * b, |a, b| a * b),
        BinOp::Div => {
            if r.as_f64() == Some(0.0) || r.as_i64() == Some(0) {
                return Err(BridgeError::VibeScript("division by zero".into()));
            }
            num_op(l, r, |a, b| a / b, |a, b| a / b)
        }
    }
}

fn num_op(
    l: JsonValue,
    r: JsonValue,
    int_op: impl FnOnce(i64, i64) -> i64,
    float_op: impl FnOnce(f64, f64) -> f64,
) -> Result<JsonValue, BridgeError> {
    match (l, r) {
        (JsonValue::Number(a), JsonValue::Number(b)) => {
            if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
                Ok(JsonValue::Number(int_op(ia, ib).into()))
            } else {
                let fa = a.as_f64().unwrap_or(0.0);
                let fb = b.as_f64().unwrap_or(0.0);
                Ok(serde_json::Number::from_f64(float_op(fa, fb))
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null))
            }
        }
        _ => Err(BridgeError::VibeScript("expected numeric operands".into())),
    }
}

// ============================================================================
// Tokenizer & Recursive-Descent Parser
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Semi,
    Comma,
    Colon,
    Dot,
    Eq,
    EqEq,
    Ne,
    Plus,
    Minus,
    Star,
    Slash,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, BridgeError> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        match b {
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b':' => {
                out.push(Tok::Colon);
                i += 1;
            }
            b'.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::EqEq);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Ne);
                i += 2;
            }
            b'"' | b'\'' => {
                let quote = b;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            other => s.push(other as char),
                        }
                        i += 1;
                        continue;
                    }
                    if ch == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    let rest = &src[i..];
                    let c = rest.chars().next().ok_or_else(|| {
                        BridgeError::VibeScript("invalid UTF-8 in string literal".into())
                    })?;
                    s.push(c);
                    i += c.len_utf8();
                }
                if !closed {
                    return Err(BridgeError::VibeScript(
                        "unterminated string literal".into(),
                    ));
                }
                out.push(Tok::Str(s));
            }
            c if c.is_ascii_digit() => {
                let start = i;
                let mut has_dot = false;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || (bytes[i] == b'.'
                            && !has_dot
                            && i + 1 < bytes.len()
                            && bytes[i + 1].is_ascii_digit()))
                {
                    if bytes[i] == b'.' {
                        has_dot = true;
                    }
                    i += 1;
                }
                let raw = &src[start..i];
                if has_dot {
                    let v: f64 = raw
                        .parse()
                        .map_err(|_| BridgeError::VibeScript(format!("invalid float '{raw}'")))?;
                    out.push(Tok::Float(v));
                } else {
                    let v: i64 = raw
                        .parse()
                        .map_err(|_| BridgeError::VibeScript(format!("invalid integer '{raw}'")))?;
                    out.push(Tok::Int(v));
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(src[start..i].to_string()));
            }
            other => {
                return Err(BridgeError::VibeScript(format!(
                    "unexpected character '{}'",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    referenced_capabilities: Vec<String>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), BridgeError> {
        match self.next() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(BridgeError::VibeScript(format!(
                "expected {expected:?}, got {other:?}"
            ))),
        }
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_module(&mut self) -> Result<ParsedModule, BridgeError> {
        let mut declared_capabilities = Vec::new();
        let mut functions = BTreeMap::new();
        let mut top_level = Vec::new();

        while let Some(tok) = self.peek().cloned() {
            match tok {
                Tok::Ident(ref kw) if kw == "requires" => {
                    self.next();
                    self.expect(&Tok::LBracket)?;
                    while self.peek() != Some(&Tok::RBracket) {
                        match self.next() {
                            Some(Tok::Ident(ref item)) if item == "capability" => {
                                self.expect(&Tok::LParen)?;
                                match self.next() {
                                    Some(Tok::Str(cap_id)) => {
                                        if !declared_capabilities.contains(&cap_id) {
                                            declared_capabilities.push(cap_id);
                                        }
                                    }
                                    other => {
                                        return Err(BridgeError::VibeScript(format!(
                                            "expected string literal in capability(...), got {other:?}"
                                        )));
                                    }
                                }
                                self.expect(&Tok::RParen)?;
                            }
                            Some(Tok::Str(cap_id)) => {
                                if !declared_capabilities.contains(&cap_id) {
                                    declared_capabilities.push(cap_id);
                                }
                            }
                            other => {
                                return Err(BridgeError::VibeScript(format!(
                                    "invalid requires item {other:?}"
                                )));
                            }
                        }
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RBracket)?;
                    self.eat(&Tok::Semi);
                }
                Tok::Ident(ref kw) if kw == "effect" => {
                    self.next();
                    let (name, func) = self.parse_fn(true)?;
                    functions.insert(name, func);
                }
                Tok::Ident(ref kw) if kw == "fn" => {
                    let (name, func) = self.parse_fn(false)?;
                    functions.insert(name, func);
                }
                _ => {
                    top_level.push(self.parse_stmt()?);
                }
            }
        }

        Ok(ParsedModule {
            declared_capabilities,
            referenced_capabilities: std::mem::take(&mut self.referenced_capabilities),
            functions,
            top_level,
        })
    }

    fn parse_fn(&mut self, is_effect: bool) -> Result<(String, VibeFn), BridgeError> {
        match self.next() {
            Some(Tok::Ident(ref kw)) if kw == "fn" => {}
            other => {
                return Err(BridgeError::VibeScript(format!(
                    "expected 'fn', got {other:?}"
                )));
            }
        }
        let name = match self.next() {
            Some(Tok::Ident(n)) => n,
            other => {
                return Err(BridgeError::VibeScript(format!(
                    "expected function name, got {other:?}"
                )));
            }
        };
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while self.peek() != Some(&Tok::RParen) {
            match self.next() {
                Some(Tok::Ident(p)) => {
                    params.push(p);
                    if self.eat(&Tok::Colon) {
                        let _ = self.next();
                    }
                }
                other => {
                    return Err(BridgeError::VibeScript(format!(
                        "expected parameter name, got {other:?}"
                    )));
                }
            }
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        // Optional return type annotation (`-> Type`)
        if self.eat(&Tok::Minus) {
            // Ignore optional `> Type`
            while self.peek().is_some() && self.peek() != Some(&Tok::LBrace) {
                self.next();
            }
        }
        self.expect(&Tok::LBrace)?;
        let mut body = Vec::new();
        while self.peek() != Some(&Tok::RBrace) {
            if self.peek().is_none() {
                return Err(BridgeError::VibeScript("unterminated function body".into()));
            }
            body.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok((
            name,
            VibeFn {
                params,
                body,
                is_effect,
            },
        ))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, BridgeError> {
        match self.peek().cloned() {
            Some(Tok::Ident(ref kw)) if kw == "let" || kw == "const" => {
                self.next();
                let name = match self.next() {
                    Some(Tok::Ident(n)) => n,
                    other => {
                        return Err(BridgeError::VibeScript(format!(
                            "expected variable name, got {other:?}"
                        )));
                    }
                };
                self.expect(&Tok::Eq)?;
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Let { name, expr })
            }
            Some(Tok::Ident(ref kw)) if kw == "return" => {
                self.next();
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Return(expr))
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, BridgeError> {
        self.parse_eq()
    }

    fn parse_eq(&mut self) -> Result<Expr, BridgeError> {
        let mut left = self.parse_add()?;
        while let Some(tok) = self.peek().cloned() {
            let op = match tok {
                Tok::EqEq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                _ => break,
            };
            self.next();
            let right = self.parse_add()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Expr, BridgeError> {
        let mut left = self.parse_mul()?;
        while let Some(tok) = self.peek().cloned() {
            let op = match tok {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let right = self.parse_mul()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, BridgeError> {
        let mut left = self.parse_primary()?;
        while let Some(tok) = self.peek().cloned() {
            let op = match tok {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let right = self.parse_primary()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_primary(&mut self) -> Result<Expr, BridgeError> {
        match self.next() {
            Some(Tok::Int(v)) => Ok(Expr::Int(v)),
            Some(Tok::Float(v)) => Ok(Expr::Float(v)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Minus) => match self.next() {
                Some(Tok::Int(v)) => Ok(Expr::Int(-v)),
                Some(Tok::Float(v)) => Ok(Expr::Float(-v)),
                other => Err(BridgeError::VibeScript(format!(
                    "expected numeric literal after '-', got {other:?}"
                ))),
            },
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(inner)
            }
            Some(Tok::LBracket) => {
                let mut items = Vec::new();
                while self.peek() != Some(&Tok::RBracket) {
                    items.push(self.parse_expr()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::Array(items))
            }
            Some(Tok::LBrace) => {
                let mut entries = Vec::new();
                while self.peek() != Some(&Tok::RBrace) {
                    let key = match self.next() {
                        Some(Tok::Str(s)) | Some(Tok::Ident(s)) => s,
                        other => {
                            return Err(BridgeError::VibeScript(format!(
                                "expected object key, got {other:?}"
                            )));
                        }
                    };
                    self.expect(&Tok::Colon)?;
                    let val = self.parse_expr()?;
                    entries.push((key, val));
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace)?;
                Ok(Expr::Object(entries))
            }
            Some(Tok::Ident(name)) => {
                if name == "true" {
                    return Ok(Expr::Bool(true));
                }
                if name == "false" {
                    return Ok(Expr::Bool(false));
                }
                if name == "null" {
                    return Ok(Expr::Null);
                }
                if name == "capability" && self.eat(&Tok::Dot) {
                    match self.next() {
                        Some(Tok::Ident(ref method)) if method == "invoke" => {}
                        other => {
                            return Err(BridgeError::VibeScript(format!(
                                "expected 'invoke' after 'capability.', got {other:?}"
                            )));
                        }
                    }
                    self.expect(&Tok::LParen)?;
                    let cap_id = match self.next() {
                        Some(Tok::Str(s)) => s,
                        other => {
                            return Err(BridgeError::VibeScript(format!(
                                "expected capability ID string in capability.invoke(...), got {other:?}"
                            )));
                        }
                    };
                    if !self.referenced_capabilities.contains(&cap_id) {
                        self.referenced_capabilities.push(cap_id.clone());
                    }
                    let arg = if self.eat(&Tok::Comma) {
                        self.parse_expr()?
                    } else {
                        Expr::Object(Vec::new())
                    };
                    self.expect(&Tok::RParen)?;
                    return Ok(Expr::CapabilityInvoke {
                        cap_id,
                        arg: Box::new(arg),
                    });
                }
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while self.peek() != Some(&Tok::RParen) {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    return Ok(Expr::Call { callee: name, args });
                }
                Ok(Expr::Ident(name))
            }
            other => Err(BridgeError::VibeScript(format!(
                "unexpected token in expression: {other:?}"
            ))),
        }
    }
}

fn parse_vibe_module(src: &str) -> Result<ParsedModule, BridgeError> {
    let toks = tokenize(src)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        referenced_capabilities: Vec::new(),
    };
    parser.parse_module()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn realm_cfg() -> ScriptRealmConfig {
        ScriptRealmConfig {
            origin: "qualia://poet".to_string(),
            private_browsing: false,
            navigation_epoch: [1; 16],
            max_heap_bytes: PROLOG_SENTINEL_MAX_BYTES,
            max_ticks: 10_000,
        }
    }

    #[test]
    fn vibescript_e300_gate_live_overlay_and_nquin48_receipt_parity() {
        let mut host = VibeScriptHost::new();
        assert_eq!(host.engine_kind(), ScriptEngineKind::VibeScript);
        assert!(host.allows_vibescript_host_namespaces());

        // > 42 MiB realm limit fails closed
        let mut oversized = realm_cfg();
        oversized.max_heap_bytes = PROLOG_SENTINEL_MAX_BYTES + 1;
        assert_eq!(
            host.create_realm(oversized),
            Err(ScriptHostError::HeapLimitExceeded)
        );

        let realm = host.create_realm(realm_cfg()).unwrap();

        // Undeclared capability fails with E300
        let undeclared = r#"
            effect fn run() {
                capability.invoke("ClinicalRisk.framingham", { "age": 55 })
            }
        "#;
        let err = host
            .eval_vibe_report(realm, "vibe/main.vibe", undeclared)
            .unwrap_err();
        assert!(matches!(err, BridgeError::UndeclaredCapability(ref m) if m.contains("E300")));
        assert_eq!(
            host.eval_source(ScriptEvalRequest {
                realm,
                source_name: "vibe/main.vibe".to_string(),
                source_utf8: undeclared.to_string(),
            }),
            Err(ScriptHostError::CapabilityDenied)
        );

        // Declared capability executes through Sentinel and produces parity-valid NQuin48 receipts
        let declared = r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                let res = capability.invoke("ClinicalRisk.framingham", { "age": 55 });
                return res;
            }
        "#;
        let report = host
            .eval_vibe_report(realm, "vibe/main.vibe", declared)
            .unwrap();
        assert!(!report.used_overlay);
        assert_eq!(
            report.invoked_capabilities,
            vec!["ClinicalRisk.framingham".to_string()]
        );
        let (q0, q1) = report.receipt_quins.expect("NQuin48 receipt minted");
        assert!(NQuin48::from(q0).verify_parity());
        assert!(NQuin48::from(q1).verify_parity());

        // Live .vibe hot-reload overlay swaps behavior without Rust rebuild
        let overlay_src = r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                return { "hot_reloaded": true, "score": 40 + 2 };
            }
        "#;
        host.install_overlay_for_realm(realm, "vibe/main.vibe", overlay_src)
            .unwrap();
        let outcome = host
            .eval_source(ScriptEvalRequest {
                realm,
                source_name: "vibe/main.vibe".to_string(),
                source_utf8: declared.to_string(),
            })
            .unwrap();
        let val: JsonValue = serde_json::from_str(outcome.value_json.as_deref().unwrap()).unwrap();
        assert_eq!(val["hot_reloaded"], JsonValue::Bool(true));
        assert_eq!(val["score"], JsonValue::from(42));
    }

    #[test]
    fn vibescript_pure_fn_denies_capability_and_enforces_tick_and_realm_policy() {
        let mut host = VibeScriptHost::new();
        let mut cfg = realm_cfg();
        cfg.max_ticks = 5;
        let tight_realm = host.create_realm(cfg).unwrap();
        assert_eq!(
            host.eval_source(ScriptEvalRequest {
                realm: tight_realm,
                source_name: "loop.vibe".to_string(),
                source_utf8: "let a = 1 + 2; let b = a + 3; let c = b + 4;".to_string(),
            }),
            Err(ScriptHostError::TickBudgetExhausted)
        );

        let realm = host.create_realm(realm_cfg()).unwrap();
        let pure_fn_invoke = r#"
            requires [ capability("ClinicalRisk.framingham") ];
            fn main() {
                capability.invoke("ClinicalRisk.framingham", { "age": 55 })
            }
        "#;
        assert!(matches!(
            host.eval_vibe_report(realm, "pure.vibe", pure_fn_invoke),
            Err(BridgeError::UndeclaredCapability(ref m)) if m.contains("E300")
        ));

        let mut allowed = BTreeSet::new();
        allowed.insert("Other.safe".to_string());
        host.set_realm_allowed_capabilities(realm, allowed).unwrap();
        let denied_by_policy = r#"
            requires [ capability("ClinicalRisk.framingham") ];
            effect fn main() {
                capability.invoke("ClinicalRisk.framingham", { "age": 55 })
            }
        "#;
        assert!(matches!(
            host.eval_vibe_report(realm, "policy.vibe", denied_by_policy),
            Err(BridgeError::UnauthorizedCaller(_))
        ));
    }
}
