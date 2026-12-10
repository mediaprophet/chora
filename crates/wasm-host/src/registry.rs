use browser_abi::ipc::{CallerContext, Nonce};
use host_capabilities::CapabilityError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Origin- and epoch-scoped scope key for WebAssembly modules and instances.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OriginEpochScope {
    pub origin: String,
    pub private_browsing: bool,
    pub navigation_epoch: Nonce,
}

impl OriginEpochScope {
    pub fn from_caller(caller: &CallerContext) -> Result<Self, CapabilityError> {
        if caller.origin.is_empty() || caller.navigation_epoch == [0u8; 16] {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(Self {
            origin: caller.origin.clone(),
            private_browsing: caller.private_browsing,
            navigation_epoch: caller.navigation_epoch,
        })
    }
}

/// Registered compiled module metadata paired with an opaque engine module payload `M`.
#[derive(Clone, Debug)]
pub struct CompiledModuleRecord<M> {
    pub scope: OriginEpochScope,
    pub webview: String,
    pub wasm_len: usize,
    pub module: M,
}

/// Origin-isolated compiled module registry.
///
/// Cross-origin, cross-private-browsing, or stale-epoch lookups fail closed with
/// `CapabilityError::InvalidContext`.
#[derive(Debug)]
pub struct ModuleRegistry<M> {
    next_id: u64,
    modules: BTreeMap<u64, CompiledModuleRecord<M>>,
}

impl<M> Default for ModuleRegistry<M> {
    fn default() -> Self {
        Self {
            next_id: 1,
            modules: BTreeMap::new(),
        }
    }
}

impl<M> ModuleRegistry<M> {
    pub fn insert(
        &mut self,
        caller: &CallerContext,
        wasm_len: usize,
        module: M,
    ) -> Result<u64, CapabilityError> {
        let scope = OriginEpochScope::from_caller(caller)?;
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.modules.insert(
            id,
            CompiledModuleRecord {
                scope,
                webview: caller.webview.clone(),
                wasm_len,
                module,
            },
        );
        Ok(id)
    }

    pub fn get_for_caller(
        &self,
        caller: &CallerContext,
        module_id: u64,
    ) -> Result<&CompiledModuleRecord<M>, CapabilityError> {
        let caller_scope = OriginEpochScope::from_caller(caller)?;
        let record = self
            .modules
            .get(&module_id)
            .ok_or(CapabilityError::InvalidContext)?;
        if record.scope != caller_scope {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(record)
    }

    pub fn revoke_epoch(&mut self, origin: &str, private_browsing: bool, epoch: Nonce) -> usize {
        let before = self.modules.len();
        self.modules.retain(|_, rec| {
            !(rec.scope.origin == origin
                && rec.scope.private_browsing == private_browsing
                && rec.scope.navigation_epoch == epoch)
        });
        before.saturating_sub(self.modules.len())
    }

    pub fn count_for_scope(&self, scope: &OriginEpochScope) -> usize {
        self.modules
            .values()
            .filter(|rec| &rec.scope == scope)
            .count()
    }
}

/// Origin-bound serialized module envelope (prevents cross-origin / saboteur deserialization).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedWasmModule {
    pub origin: String,
    pub private_browsing: bool,
    pub precompiled_bytes: Vec<u8>,
    pub checksum_fnv64: u64,
}

impl SerializedWasmModule {
    pub fn seal(
        origin: &str,
        private_browsing: bool,
        precompiled_bytes: Vec<u8>,
    ) -> Result<Self, CapabilityError> {
        if origin.is_empty() || precompiled_bytes.is_empty() {
            return Err(CapabilityError::InvalidContext);
        }
        let checksum_fnv64 = fnv64(origin.as_bytes(), private_browsing, &precompiled_bytes);
        Ok(Self {
            origin: origin.to_string(),
            private_browsing,
            precompiled_bytes,
            checksum_fnv64,
        })
    }

    pub fn verify_for_caller(&self, caller: &CallerContext) -> Result<&[u8], CapabilityError> {
        let _ = OriginEpochScope::from_caller(caller)?;
        if self.origin != caller.origin || self.private_browsing != caller.private_browsing {
            return Err(CapabilityError::InvalidContext);
        }
        let expected = fnv64(
            self.origin.as_bytes(),
            self.private_browsing,
            &self.precompiled_bytes,
        );
        if expected != self.checksum_fnv64 {
            return Err(CapabilityError::Operation(
                "DataCloneError: corrupted serialized WebAssembly.Module".to_string(),
            ));
        }
        Ok(&self.precompiled_bytes)
    }
}

fn fnv64(origin: &[u8], private_browsing: bool, bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in origin {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= u64::from(private_browsing);
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
