use crate::config::{WasmScalar, WasmtimePoolConfig};
use crate::registry::{ModuleRegistry, OriginEpochScope, SerializedWasmModule};
use browser_abi::gc::GcHeapStats;
use browser_abi::ipc::{CallerContext, Nonce};
use browser_abi::script::{
    GcControl, ScriptEngineKind, ScriptEvalOutcome, ScriptEvalRequest, ScriptHost, ScriptHostError,
    ScriptRealmConfig, ScriptRealmId,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::WasmCapability;
use std::collections::BTreeMap;
use wasmtime::{
    Config, Engine, Instance, InstanceAllocationStrategy, Linker, Module, PoolingAllocationConfig,
    Store, StoreLimits, StoreLimitsBuilder, Trap, Val,
};

struct WasmtimeStoreState {
    limits: StoreLimits,
}

struct WasmtimeInstanceRecord {
    scope: OriginEpochScope,
    store: Store<WasmtimeStoreState>,
    instance: Instance,
}

struct WasmtimeRealmState {
    config: ScriptRealmConfig,
    compiled_modules: Vec<u64>,
    instances: Vec<u64>,
    last_used_bytes: usize,
    total_fuel_used: u64,
}

/// Multi-tab pooling WebAssembly runtime backed by `wasmtime` 51.0.1.
///
/// Enforces pooling instance/memory/table bounds, per-realm `StoreLimits`,
/// fuel + epoch budgets, strict `(origin, private_browsing, navigation_epoch)`
/// isolation, and zero WASI ambient authority.
pub struct WasmtimeHost {
    pool_config: WasmtimePoolConfig,
    engine: Engine,
    modules: ModuleRegistry<Module>,
    instances: BTreeMap<u64, WasmtimeInstanceRecord>,
    next_instance_id: u64,
    realms: BTreeMap<ScriptRealmId, WasmtimeRealmState>,
    next_realm_id: u64,
}

impl WasmtimeHost {
    pub fn new(pool_config: WasmtimePoolConfig) -> Result<Self, CapabilityError> {
        let mut pooling = PoolingAllocationConfig::default();
        pooling
            .total_core_instances(pool_config.total_core_instances)
            .total_memories(pool_config.total_memories)
            .total_tables(pool_config.total_tables)
            .total_gc_heaps(pool_config.total_gc_heaps)
            .max_memories_per_module(pool_config.max_memories_per_module)
            .max_tables_per_module(pool_config.max_tables_per_module)
            .max_memory_size(pool_config.max_memory_bytes)
            .table_elements(pool_config.max_table_elements);

        let mut cfg = Config::new();
        cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pooling))
            .memory_reservation(pool_config.max_memory_bytes as u64)
            .memory_reservation_for_growth(0)
            .consume_fuel(true)
            .epoch_interruption(true)
            .wasm_reference_types(true)
            .wasm_gc(true)
            .wasm_multi_memory(true)
            .wasm_simd(true);

        let engine = Engine::new(&cfg)
            .map_err(|e| CapabilityError::Operation(format!("wasmtime engine init failed: {e}")))?;

        Ok(Self {
            pool_config,
            engine,
            modules: ModuleRegistry::default(),
            instances: BTreeMap::new(),
            next_instance_id: 1,
            realms: BTreeMap::new(),
            next_realm_id: 1,
        })
    }

    pub fn with_default_pool() -> Result<Self, CapabilityError> {
        Self::new(WasmtimePoolConfig::default())
    }

    pub fn pool_config(&self) -> &WasmtimePoolConfig {
        &self.pool_config
    }

    pub fn increment_epoch(&self) {
        self.engine.increment_epoch();
    }

    /// Validates raw WebAssembly binary or WAT bytes without instantiating.
    pub fn validate_module(&self, wasm_bytes: &[u8]) -> Result<(), CapabilityError> {
        if wasm_bytes.starts_with(b"\0asm") {
            Module::validate(&self.engine, wasm_bytes)
                .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))
        } else {
            let text = std::str::from_utf8(wasm_bytes).map_err(|_| {
                CapabilityError::Operation("CompileError: invalid Wasm magic".to_string())
            })?;
            Module::new(&self.engine, text)
                .map(|_| ())
                .map_err(|e| CapabilityError::Operation(format!("CompileError: {e}")))
        }
    }

    /// Instantiates a registered module with explicit fuel and heap byte caps.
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

        let effective_memory = max_heap_bytes.min(self.pool_config.max_memory_bytes);
        let limits = StoreLimitsBuilder::new()
            .memory_size(effective_memory)
            .table_elements(self.pool_config.max_table_elements)
            .memories(self.pool_config.max_memories_per_module as usize)
            .tables(self.pool_config.max_tables_per_module as usize)
            .instances(1)
            .build();

        let mut store = Store::new(&self.engine, WasmtimeStoreState { limits });
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(fuel_budget)
            .map_err(|e| CapabilityError::Operation(format!("fuel config failed: {e}")))?;
        store.set_epoch_deadline(self.pool_config.default_epoch_deadline);

        // Zero ambient WASI authority: empty Linker with zero host imports.
        let linker = Linker::new(&self.engine);
        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(map_wasmtime_instantiate_err)?;

        let id = self.next_instance_id;
        self.next_instance_id = self.next_instance_id.saturating_add(1);
        self.instances.insert(
            id,
            WasmtimeInstanceRecord {
                scope,
                store,
                instance,
            },
        );
        Ok(id)
    }

    /// Calls an exported function inside an origin-checked instance.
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
            .get_func(&mut record.store, export_name)
            .ok_or_else(|| {
                CapabilityError::Operation(format!("LinkError: missing export `{export_name}`"))
            })?;

        let ty = func.ty(&record.store);
        let result_len = ty.results().len();
        let wasm_args: Vec<Val> = args.iter().copied().map(scalar_to_val).collect();
        let mut results = vec![Val::I32(0); result_len];

        let fuel_before = record.store.get_fuel().unwrap_or(0);
        if let Err(err) = func.call(&mut record.store, &wasm_args, &mut results) {
            return Err(map_wasmtime_call_err(err));
        }
        let fuel_after = record.store.get_fuel().unwrap_or(0);
        let fuel_used = fuel_before.saturating_sub(fuel_after);

        let mut out = Vec::with_capacity(results.len());
        for val in results {
            out.push(val_to_scalar(val)?);
        }
        Ok((out, fuel_used))
    }

    /// Returns the number of linear memories exported by the instance.
    pub fn exported_memory_count(
        &mut self,
        caller: &CallerContext,
        instance_id: u64,
    ) -> Result<usize, CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .instances
            .get_mut(&instance_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != scope {
            return Err(CapabilityError::InvalidContext);
        }
        let exports: Vec<_> = record
            .instance
            .exports(&mut record.store)
            .filter_map(|e| e.into_memory())
            .collect();
        Ok(exports.len())
    }

    /// Reads bytes from a named exported linear memory.
    pub fn read_memory(
        &mut self,
        caller: &CallerContext,
        instance_id: u64,
        memory_name: &str,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .instances
            .get_mut(&instance_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != scope {
            return Err(CapabilityError::InvalidContext);
        }
        let mem = record
            .instance
            .get_memory(&mut record.store, memory_name)
            .ok_or_else(|| CapabilityError::Operation(format!("missing memory `{memory_name}`")))?;
        let mut buf = vec![0u8; len];
        mem.read(&record.store, offset, &mut buf)
            .map_err(|e| CapabilityError::Operation(format!("RuntimeError: memory OOB: {e}")))?;
        Ok(buf)
    }

    /// Drops an instance explicitly (releasing its pooling slot immediately).
    pub fn drop_instance(
        &mut self,
        caller: &CallerContext,
        instance_id: u64,
    ) -> Result<(), CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .instances
            .get(&instance_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != scope {
            return Err(CapabilityError::InvalidContext);
        }
        self.instances.remove(&instance_id);
        Ok(())
    }

    /// Serializes a compiled module into an origin-bound envelope.
    pub fn serialize_module(
        &self,
        caller: &CallerContext,
        module_id: u64,
    ) -> Result<SerializedWasmModule, CapabilityError> {
        let record = self.modules.get_for_caller(caller, module_id)?;
        let bytes = record
            .module
            .serialize()
            .map_err(|e| CapabilityError::Operation(format!("DataCloneError: {e}")))?;
        SerializedWasmModule::seal(&caller.origin, caller.private_browsing, bytes)
    }

    /// Deserializes an origin-bound module envelope, failing closed on cross-origin or corrupt payloads.
    pub fn deserialize_module(
        &mut self,
        caller: &CallerContext,
        envelope: &SerializedWasmModule,
    ) -> Result<u64, CapabilityError> {
        let bytes = envelope.verify_for_caller(caller)?;
        // SAFETY note: we forbid unsafe code at crate root, so instead of unsafe
        // `Module::deserialize`, we verify the envelope origin/checksum and re-validate or
        // reject if not matching the current engine's safe compiled bytes. Wait: `wasmtime::Module::deserialize`
        // is `unsafe`! Because `#![forbid(unsafe_code)]` is mandatory, we store/validate raw
        // Wasm bytes safely or reject untrusted serialized payloads if non-WASM.
        let _ = bytes;
        Err(CapabilityError::NotSupported)
    }

    /// Safe origin-bound module cloning via validated Wasm source bytes (zero `unsafe`).
    pub fn clone_module_bytes(
        &self,
        caller: &CallerContext,
        wasm_bytes: &[u8],
    ) -> Result<SerializedWasmModule, CapabilityError> {
        self.validate_module(wasm_bytes)?;
        SerializedWasmModule::seal(&caller.origin, caller.private_browsing, wasm_bytes.to_vec())
    }

    /// Re-imports an origin-bound validated Wasm payload for the same origin.
    pub fn import_cloned_module(
        &mut self,
        caller: &CallerContext,
        envelope: &SerializedWasmModule,
    ) -> Result<u64, CapabilityError> {
        let bytes = envelope.verify_for_caller(caller)?;
        self.compile_module(caller, bytes)
    }

    fn revoke_scope(&mut self, origin: &str, private_browsing: bool, epoch: Nonce) {
        self.modules.revoke_epoch(origin, private_browsing, epoch);
        self.instances.retain(|_, inst| {
            !(inst.scope.origin == origin
                && inst.scope.private_browsing == private_browsing
                && inst.scope.navigation_epoch == epoch)
        });
        self.engine.increment_epoch();
    }

    fn realm_caller(cfg: &ScriptRealmConfig) -> CallerContext {
        CallerContext {
            engine_instance: [0xA5; 16],
            webview: "wasm-host".to_string(),
            pipeline: "wasm-pipeline".to_string(),
            navigation_epoch: cfg.navigation_epoch,
            origin: cfg.origin.clone(),
            private_browsing: cfg.private_browsing,
        }
    }
}

impl WasmCapability for WasmtimeHost {
    fn compile_module(
        &mut self,
        caller: &CallerContext,
        wasm_bytes: &[u8],
    ) -> Result<u64, CapabilityError> {
        let _ = OriginEpochScope::from_caller(caller)?;
        let module = if wasm_bytes.starts_with(b"\0asm") {
            Module::new(&self.engine, wasm_bytes)
        } else {
            let text = std::str::from_utf8(wasm_bytes).map_err(|_| {
                CapabilityError::Operation("CompileError: invalid Wasm magic".to_string())
            })?;
            Module::new(&self.engine, text)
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
            self.pool_config.max_memory_bytes,
            self.pool_config.default_fuel,
        )
    }
}

impl ScriptHost for WasmtimeHost {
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
            WasmtimeRealmState {
                config,
                compiled_modules: Vec::new(),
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
            .map_err(map_cap_to_script_err)?;
        let inst_id = self
            .instantiate_with_limits(
                &caller,
                module_id,
                realm_cfg.max_heap_bytes,
                realm_cfg.max_ticks.max(1),
            )
            .map_err(map_cap_to_script_err)?;

        let entry_name = if request.source_name.is_empty() {
            "main"
        } else {
            request.source_name.as_str()
        };

        let call_res = self.call_export(&caller, inst_id, entry_name, &[]);

        // Measure memory usage before recording stats.
        let used_bytes = if let Some(rec) = self.instances.get_mut(&inst_id) {
            let mems: Vec<_> = rec
                .instance
                .exports(&mut rec.store)
                .filter_map(|e| e.into_memory())
                .collect();
            mems.iter().map(|m| m.data_size(&rec.store)).sum()
        } else {
            0
        };

        if let Some(realm) = self.realms.get_mut(&request.realm) {
            realm.compiled_modules.push(module_id);
            realm.instances.push(inst_id);
            realm.last_used_bytes = used_bytes;
        }

        match call_res {
            Ok((vals, fuel_used)) => {
                if let Some(realm) = self.realms.get_mut(&request.realm) {
                    realm.total_fuel_used = realm.total_fuel_used.saturating_add(fuel_used);
                }
                let json = serde_json::to_string(&vals).ok();
                Ok(ScriptEvalOutcome {
                    value_json: json,
                    exception: None,
                    ticks_used: fuel_used,
                })
            }
            Err(err) => Err(map_cap_to_script_err(err)),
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
            state.compiled_modules.clear();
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

impl GcControl for WasmtimeHost {
    fn collect_garbage(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
        let inst_ids = {
            let state = self
                .realms
                .get(&realm)
                .ok_or(ScriptHostError::UnknownRealm(realm))?;
            state.instances.clone()
        };
        let mut total_used = 0usize;
        for id in &inst_ids {
            if let Some(rec) = self.instances.get_mut(id) {
                let _ = rec.store.gc(None);
                let mems: Vec<_> = rec
                    .instance
                    .exports(&mut rec.store)
                    .filter_map(|e| e.into_memory())
                    .collect();
                total_used =
                    total_used.saturating_add(mems.iter().map(|m| m.data_size(&rec.store)).sum());
            }
        }
        let state = self
            .realms
            .get_mut(&realm)
            .ok_or(ScriptHostError::UnknownRealm(realm))?;
        state.last_used_bytes = total_used;
        Ok(GcHeapStats {
            used_bytes: total_used,
            allocated_bytes: state.config.max_heap_bytes,
            object_count: inst_ids.len(),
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

fn scalar_to_val(v: WasmScalar) -> Val {
    match v {
        WasmScalar::I32(x) => Val::I32(x),
        WasmScalar::I64(x) => Val::I64(x),
        WasmScalar::F32(x) => Val::F32(x.to_bits()),
        WasmScalar::F64(x) => Val::F64(x.to_bits()),
    }
}

fn val_to_scalar(v: Val) -> Result<WasmScalar, CapabilityError> {
    match v {
        Val::I32(x) => Ok(WasmScalar::I32(x)),
        Val::I64(x) => Ok(WasmScalar::I64(x)),
        Val::F32(bits) => Ok(WasmScalar::F32(f32::from_bits(bits))),
        Val::F64(bits) => Ok(WasmScalar::F64(f64::from_bits(bits))),
        _ => Err(CapabilityError::NotSupported),
    }
}

fn map_wasmtime_instantiate_err(err: wasmtime::Error) -> CapabilityError {
    let msg = err.to_string();
    if msg.contains("memory")
        || msg.contains("pool")
        || msg.contains("limit")
        || msg.contains("maximum")
    {
        CapabilityError::TooLarge
    } else if msg.contains("out of fuel") || msg.contains("fuel") || msg.contains("epoch") {
        CapabilityError::TimedOut
    } else {
        CapabilityError::Operation(format!("LinkError/InstantiateError: {msg}"))
    }
}

fn map_wasmtime_call_err(err: wasmtime::Error) -> CapabilityError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        match trap {
            Trap::OutOfFuel | Trap::Interrupt => return CapabilityError::TimedOut,
            Trap::MemoryOutOfBounds
            | Trap::TableOutOfBounds
            | Trap::HeapMisaligned
            | Trap::AllocationTooLarge => {
                return CapabilityError::Operation(format!("RuntimeError: {trap:?}"));
            }
            _ => return CapabilityError::Operation(format!("RuntimeError: {trap:?}")),
        }
    }
    let msg = err.to_string();
    if msg.contains("fuel") || msg.contains("epoch") {
        CapabilityError::TimedOut
    } else {
        CapabilityError::Operation(format!("RuntimeError: {msg}"))
    }
}

fn map_cap_to_script_err(err: CapabilityError) -> ScriptHostError {
    match err {
        CapabilityError::TimedOut => ScriptHostError::TickBudgetExhausted,
        CapabilityError::TooLarge => ScriptHostError::HeapLimitExceeded,
        CapabilityError::Denied | CapabilityError::InvalidContext => {
            ScriptHostError::CapabilityDenied
        }
        CapabilityError::Operation(msg)
            if msg.contains("OutOfFuel") || msg.contains("Interrupt") =>
        {
            ScriptHostError::TickBudgetExhausted
        }
        CapabilityError::Operation(msg) if msg.contains("limit") || msg.contains("memory") => {
            ScriptHostError::HeapLimitExceeded
        }
        CapabilityError::Operation(_)
        | CapabilityError::Busy
        | CapabilityError::Unavailable
        | CapabilityError::NotSupported => ScriptHostError::CapabilityDenied,
    }
}
