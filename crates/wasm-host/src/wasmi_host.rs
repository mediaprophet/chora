use crate::config::WasmScalar;
use crate::registry::{ModuleRegistry, OriginEpochScope};
use browser_abi::gc::GcHeapStats;
use browser_abi::ipc::{CallerContext, Nonce};
use browser_abi::script::{
    GcControl, ScriptEngineKind, ScriptEvalOutcome, ScriptEvalRequest, ScriptHost, ScriptHostError,
    ScriptRealmConfig, ScriptRealmId,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::WasmCapability;
use std::collections::BTreeMap;
use wasmi::{
    Config as WasmiConfig, Engine as WasmiEngine, Instance as WasmiInstance, Linker as WasmiLinker,
    Module as WasmiModule, ResourceLimiter, Store as WasmiStore, StoreLimits, StoreLimitsBuilder,
    Val as WasmiVal,
};

struct WasmiStoreState {
    limits: StoreLimits,
}

struct WasmiInstanceRecord {
    scope: OriginEpochScope,
    store: WasmiStore<WasmiStoreState>,
    instance: WasmiInstance,
}

struct WasmiRealmState {
    config: ScriptRealmConfig,
    instances: Vec<u64>,
    last_used_bytes: usize,
    total_fuel_used: u64,
}

/// Pure-Rust deterministic micro-sandbox WebAssembly interpreter (`wasmi` 2.0.5).
///
/// Uses zero JIT RWX pages, enforces deterministic fuel metering, `wasmi::Module::validate`,
/// `StoreLimits` memory/table bounds, and `(origin, private_browsing, navigation_epoch)` isolation.
pub struct WasmiMicroHost {
    engine: WasmiEngine,
    default_max_memory_bytes: usize,
    default_fuel: u64,
    modules: ModuleRegistry<WasmiModule>,
    instances: BTreeMap<u64, WasmiInstanceRecord>,
    next_instance_id: u64,
    realms: BTreeMap<ScriptRealmId, WasmiRealmState>,
    next_realm_id: u64,
}

impl Default for WasmiMicroHost {
    fn default() -> Self {
        Self::new(16 * 1024 * 1024, 1_000_000)
    }
}

impl WasmiMicroHost {
    pub fn new(default_max_memory_bytes: usize, default_fuel: u64) -> Self {
        let mut cfg = WasmiConfig::default();
        cfg.consume_fuel(true);
        cfg.compilation_mode(wasmi::CompilationMode::Eager);
        cfg.wasm_simd(true);
        cfg.wasm_multi_memory(true);
        let engine = WasmiEngine::new(&cfg);
        Self {
            engine,
            default_max_memory_bytes,
            default_fuel,
            modules: ModuleRegistry::default(),
            instances: BTreeMap::new(),
            next_instance_id: 1,
            realms: BTreeMap::new(),
            next_realm_id: 1,
        }
    }

    pub fn validate_module(&self, wasm_bytes: &[u8]) -> Result<(), CapabilityError> {
        if wasm_bytes.starts_with(b"\0asm") {
            WasmiModule::validate(&self.engine, wasm_bytes)
                .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))
        } else {
            let text = std::str::from_utf8(wasm_bytes).map_err(|_| {
                CapabilityError::Operation("CompileError: invalid Wasm magic".to_string())
            })?;
            WasmiModule::new(&self.engine, text)
                .map(|_| ())
                .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))
        }
    }

    pub fn instantiate_with_limits(
        &mut self,
        caller: &CallerContext,
        module_id: u64,
        max_heap_bytes: usize,
        fuel_budget: u64,
    ) -> Result<u64, CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let entry = self.modules.get_for_caller(caller, module_id)?;
        let module = entry.module.clone();

        let limits = StoreLimitsBuilder::new()
            .memory_size(max_heap_bytes.min(self.default_max_memory_bytes))
            .memories(8)
            .tables(8)
            .instances(1)
            .build();
        let mut store = WasmiStore::new(&self.engine, WasmiStoreState { limits });
        store.limiter(|s| &mut s.limits as &mut dyn ResourceLimiter);
        store
            .set_fuel(fuel_budget)
            .map_err(|e| CapabilityError::Operation(format!("fuel config failed: {e}")))?;

        let linker = WasmiLinker::new(&self.engine);
        let instance = linker
            .instantiate_and_start(&mut store, &module)
            .map_err(map_wasmi_err)?;

        let id = self.next_instance_id;
        self.next_instance_id = self.next_instance_id.saturating_add(1);
        self.instances.insert(
            id,
            WasmiInstanceRecord {
                scope,
                store,
                instance,
            },
        );
        Ok(id)
    }

    pub fn call_export(
        &mut self,
        caller: &CallerContext,
        instance_id: u64,
        export_name: &str,
        args: &[WasmScalar],
    ) -> Result<(Vec<WasmScalar>, u64), CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .instances
            .get_mut(&instance_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != scope {
            return Err(CapabilityError::InvalidContext);
        }

        let func = record
            .instance
            .get_func(&record.store, export_name)
            .ok_or_else(|| {
                CapabilityError::Operation(format!("LinkError: missing export `{export_name}`"))
            })?;
        let ty = func.ty(&record.store);
        let result_len = ty.results().len();
        let wasmi_args: Vec<WasmiVal> = args.iter().copied().map(scalar_to_wasmi).collect();
        let mut results = vec![WasmiVal::I32(0); result_len];

        let fuel_before = record.store.get_fuel().unwrap_or(0);
        func.call(&mut record.store, &wasmi_args, &mut results)
            .map_err(map_wasmi_err)?;
        let fuel_after = record.store.get_fuel().unwrap_or(0);
        let fuel_used = fuel_before.saturating_sub(fuel_after);

        let mut out = Vec::with_capacity(results.len());
        for val in results {
            out.push(wasmi_to_scalar(val)?);
        }
        Ok((out, fuel_used))
    }

    pub fn exported_memory_count(
        &self,
        caller: &CallerContext,
        instance_id: u64,
    ) -> Result<usize, CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .instances
            .get(&instance_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != scope {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(record
            .instance
            .exports(&record.store)
            .filter_map(|e| e.into_memory())
            .count())
    }

    fn revoke_scope(&mut self, origin: &str, private_browsing: bool, epoch: Nonce) {
        self.modules.revoke_epoch(origin, private_browsing, epoch);
        self.instances.retain(|_, inst| {
            !(inst.scope.origin == origin
                && inst.scope.private_browsing == private_browsing
                && inst.scope.navigation_epoch == epoch)
        });
    }

    fn realm_caller(cfg: &ScriptRealmConfig) -> CallerContext {
        CallerContext {
            engine_instance: [0x5B; 16],
            webview: "wasmi-micro".to_string(),
            pipeline: "wasmi-pipeline".to_string(),
            navigation_epoch: cfg.navigation_epoch,
            origin: cfg.origin.clone(),
            private_browsing: cfg.private_browsing,
        }
    }
}

impl WasmCapability for WasmiMicroHost {
    fn compile_module(
        &mut self,
        caller: &CallerContext,
        wasm_bytes: &[u8],
    ) -> Result<u64, CapabilityError> {
        let _ = OriginEpochScope::from_caller(caller)?;
        let module = if wasm_bytes.starts_with(b"\0asm") {
            WasmiModule::validate(&self.engine, wasm_bytes)
                .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))?;
            WasmiModule::new(&self.engine, wasm_bytes)
        } else {
            let text = std::str::from_utf8(wasm_bytes).map_err(|_| {
                CapabilityError::Operation("CompileError: invalid Wasm magic".to_string())
            })?;
            WasmiModule::new(&self.engine, text)
        }
        .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))?;
        self.modules.insert(caller, wasm_bytes.len(), module)
    }

    fn instantiate_sandboxed(
        &mut self,
        caller: &CallerContext,
        module_id: u64,
    ) -> Result<u64, CapabilityError> {
        self.instantiate_with_limits(
            caller,
            module_id,
            self.default_max_memory_bytes,
            self.default_fuel,
        )
    }
}

impl ScriptHost for WasmiMicroHost {
    fn engine_kind(&self) -> ScriptEngineKind {
        ScriptEngineKind::WebAssembly
    }

    fn create_realm(
        &mut self,
        config: ScriptRealmConfig,
    ) -> Result<ScriptRealmId, ScriptHostError> {
        if config.origin.is_empty() || config.navigation_epoch == [0u8; 16] {
            return Err(ScriptHostError::CapabilityDenied);
        }
        let id = ScriptRealmId(self.next_realm_id);
        self.next_realm_id = self.next_realm_id.saturating_add(1);
        self.realms.insert(
            id,
            WasmiRealmState {
                config,
                instances: Vec::new(),
                last_used_bytes: 0,
                total_fuel_used: 0,
            },
        );
        Ok(id)
    }

    fn eval_source(
        &mut self,
        request: ScriptEvalRequest,
    ) -> Result<ScriptEvalOutcome, ScriptHostError> {
        let realm_cfg = self
            .realms
            .get(&request.realm)
            .ok_or(ScriptHostError::UnknownRealm(request.realm))?
            .config
            .clone();

        let caller = Self::realm_caller(&realm_cfg);
        let module_id = self
            .compile_module(&caller, request.source_utf8.as_bytes())
            .map_err(map_cap_to_script)?;
        let inst_id = self
            .instantiate_with_limits(
                &caller,
                module_id,
                realm_cfg.max_heap_bytes,
                realm_cfg.max_ticks.max(1),
            )
            .map_err(map_cap_to_script)?;

        let entry_name = if request.source_name.is_empty() {
            "main"
        } else {
            request.source_name.as_str()
        };

        let call_res = self.call_export(&caller, inst_id, entry_name, &[]);

        let used_bytes = if let Some(rec) = self.instances.get(&inst_id) {
            rec.instance
                .exports(&rec.store)
                .filter_map(|e| e.into_memory())
                .map(|m| m.data(&rec.store).len())
                .sum()
        } else {
            0
        };

        if let Some(realm) = self.realms.get_mut(&request.realm) {
            realm.instances.push(inst_id);
            realm.last_used_bytes = used_bytes;
        }

        match call_res {
            Ok((vals, fuel_used)) => {
                if let Some(realm) = self.realms.get_mut(&request.realm) {
                    realm.total_fuel_used = realm.total_fuel_used.saturating_add(fuel_used);
                }
                Ok(ScriptEvalOutcome {
                    value_json: serde_json::to_string(&vals).ok(),
                    exception: None,
                    ticks_used: fuel_used,
                })
            }
            Err(err) => Err(map_cap_to_script(err)),
        }
    }

    fn notify_navigation_epoch(
        &mut self,
        realm: ScriptRealmId,
        new_epoch: Nonce,
    ) -> Result<(), ScriptHostError> {
        if new_epoch == [0u8; 16] {
            return Err(ScriptHostError::CapabilityDenied);
        }
        let (origin, private_browsing, old_epoch, old_instances) = {
            let state = self
                .realms
                .get_mut(&realm)
                .ok_or(ScriptHostError::UnknownRealm(realm))?;
            let old = state.config.navigation_epoch;
            state.config.navigation_epoch = new_epoch;
            let insts = std::mem::take(&mut state.instances);
            state.last_used_bytes = 0;
            (
                state.config.origin.clone(),
                state.config.private_browsing,
                old,
                insts,
            )
        };
        for inst_id in old_instances {
            self.instances.remove(&inst_id);
        }
        self.revoke_scope(&origin, private_browsing, old_epoch);
        Ok(())
    }

    fn teardown_realm(&mut self, realm: ScriptRealmId) -> Result<(), ScriptHostError> {
        let state = self
            .realms
            .remove(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        for inst_id in state.instances {
            self.instances.remove(&inst_id);
        }
        self.revoke_scope(
            &state.config.origin,
            state.config.private_browsing,
            state.config.navigation_epoch,
        );
        Ok(())
    }

    fn gc_collect(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        self.collect_garbage(realm)
    }
}

impl GcControl for WasmiMicroHost {
    fn collect_garbage(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let state = self
            .realms
            .get(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(GcHeapStats {
            used_bytes: state.last_used_bytes,
            allocated_bytes: state.config.max_heap_bytes,
            object_count: state.instances.len(),
        })
    }

    fn heap_stats(&self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let state = self
            .realms
            .get(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        Ok(GcHeapStats {
            used_bytes: state.last_used_bytes,
            allocated_bytes: state.config.max_heap_bytes,
            object_count: state.instances.len(),
        })
    }
}

fn scalar_to_wasmi(v: WasmScalar) -> WasmiVal {
    match v {
        WasmScalar::I32(x) => WasmiVal::I32(x),
        WasmScalar::I64(x) => WasmiVal::I64(x),
        WasmScalar::F32(x) => WasmiVal::F32(x.into()),
        WasmScalar::F64(x) => WasmiVal::F64(x.into()),
    }
}

fn wasmi_to_scalar(v: WasmiVal) -> Result<WasmScalar, CapabilityError> {
    match v {
        WasmiVal::I32(x) => Ok(WasmScalar::I32(x)),
        WasmiVal::I64(x) => Ok(WasmScalar::I64(x)),
        WasmiVal::F32(x) => Ok(WasmScalar::F32(x.into())),
        WasmiVal::F64(x) => Ok(WasmScalar::F64(x.into())),
        _ => Err(CapabilityError::NotSupported),
    }
}

fn map_wasmi_err(err: wasmi::Error) -> CapabilityError {
    let msg = err.to_string();
    if msg.contains("fuel") || msg.contains("OutOfFuel") {
        CapabilityError::TimedOut
    } else if msg.contains("memory") || msg.contains("limit") || msg.contains("exceed") {
        CapabilityError::TooLarge
    } else {
        CapabilityError::Operation(format!("RuntimeError: {msg}"))
    }
}

fn map_cap_to_script(err: CapabilityError) -> ScriptHostError {
    match err {
        CapabilityError::TimedOut => ScriptHostError::TickBudgetExhausted,
        CapabilityError::TooLarge => ScriptHostError::HeapLimitExceeded,
        _ => ScriptHostError::CapabilityDenied,
    }
}
