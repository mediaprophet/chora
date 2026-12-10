//! Frozen script engine isolation, realm lifecycle, and GC control contracts.

use crate::gc::GcHeapStats;
use crate::ipc::Nonce;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Script execution engine kind.
///
/// `V8JavaScript` is strictly prohibited from accessing `vibescript-abi` host namespaces
/// unless explicitly bridged via `HostCapabilities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScriptEngineKind {
    V8JavaScript,
    WebAssembly,
    VibeScript,
}

/// Opaque script realm identifier within a `ScriptHost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScriptRealmId(pub u64);

/// Realm creation configuration bound to an origin and navigation epoch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRealmConfig {
    pub origin: String,
    pub private_browsing: bool,
    pub navigation_epoch: Nonce,
    pub max_heap_bytes: usize,
    pub max_ticks: u64,
}

/// Source evaluation request targeting a specific realm.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptEvalRequest {
    pub realm: ScriptRealmId,
    pub source_name: String,
    pub source_utf8: String,
}

/// Result of evaluating source inside a `ScriptRealmId`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptEvalOutcome {
    pub value_json: Option<String>,
    pub exception: Option<String>,
    pub ticks_used: u64,
}

/// Errors emitted by `ScriptHost` lifecycle operations.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ScriptHostError {
    #[error("unknown script realm {0:?}")]
    UnknownRealm(ScriptRealmId),
    #[error("heap limit exceeded")]
    HeapLimitExceeded,
    #[error("tick budget exhausted")]
    TickBudgetExhausted,
    #[error("cross-realm or unprivileged namespace access denied")]
    CapabilityDenied,
}

/// Explicit GC control interface exposed by managed script runtimes.
pub trait GcControl {
    fn collect_garbage(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError>;
    fn heap_stats(&self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError>;
}

/// Host contract for V8, WebAssembly, and VibeScript execution realms.
pub trait ScriptHost {
    fn engine_kind(&self) -> ScriptEngineKind;
    fn create_realm(&mut self, config: ScriptRealmConfig)
    -> Result<ScriptRealmId, ScriptHostError>;
    fn eval_source(
        &mut self,
        request: ScriptEvalRequest,
    ) -> Result<ScriptEvalOutcome, ScriptHostError>;
    fn notify_navigation_epoch(
        &mut self,
        realm: ScriptRealmId,
        new_epoch: Nonce,
    ) -> Result<(), ScriptHostError>;
    fn teardown_realm(&mut self, realm: ScriptRealmId) -> Result<(), ScriptHostError>;
    fn gc_collect(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError>;

    /// `V8JavaScript` realms are denied `vibescript-abi` host namespaces by default.
    fn allows_vibescript_host_namespaces(&self) -> bool {
        matches!(self.engine_kind(), ScriptEngineKind::VibeScript)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct MockV8Host {
        next_id: u64,
        realms: BTreeMap<ScriptRealmId, ScriptRealmConfig>,
    }

    impl ScriptHost for MockV8Host {
        fn engine_kind(&self) -> ScriptEngineKind {
            ScriptEngineKind::V8JavaScript
        }

        fn create_realm(
            &mut self,
            config: ScriptRealmConfig,
        ) -> Result<ScriptRealmId, ScriptHostError> {
            self.next_id += 1;
            let id = ScriptRealmId(self.next_id);
            self.realms.insert(id, config);
            Ok(id)
        }

        fn eval_source(
            &mut self,
            request: ScriptEvalRequest,
        ) -> Result<ScriptEvalOutcome, ScriptHostError> {
            if !self.realms.contains_key(&request.realm) {
                return Err(ScriptHostError::UnknownRealm(request.realm));
            }
            Ok(ScriptEvalOutcome {
                value_json: Some("42".to_string()),
                exception: None,
                ticks_used: 10,
            })
        }

        fn notify_navigation_epoch(
            &mut self,
            realm: ScriptRealmId,
            new_epoch: Nonce,
        ) -> Result<(), ScriptHostError> {
            let cfg = self
                .realms
                .get_mut(&realm)
                .ok_or(ScriptHostError::UnknownRealm(realm))?;
            cfg.navigation_epoch = new_epoch;
            Ok(())
        }

        fn teardown_realm(&mut self, realm: ScriptRealmId) -> Result<(), ScriptHostError> {
            self.realms
                .remove(&realm)
                .map(|_| ())
                .ok_or(ScriptHostError::UnknownRealm(realm))
        }

        fn gc_collect(&mut self, realm: ScriptRealmId) -> Result<GcHeapStats, ScriptHostError> {
            if !self.realms.contains_key(&realm) {
                return Err(ScriptHostError::UnknownRealm(realm));
            }
            Ok(GcHeapStats::default())
        }
    }

    #[test]
    fn v8_host_denies_vibescript_namespaces_and_tracks_realm_lifecycle() {
        let mut host = MockV8Host::default();
        assert!(!host.allows_vibescript_host_namespaces());

        let realm = host
            .create_realm(ScriptRealmConfig {
                origin: "https://example.org".to_string(),
                private_browsing: false,
                navigation_epoch: [1; 16],
                max_heap_bytes: 64 * 1024 * 1024,
                max_ticks: 1_000_000,
            })
            .unwrap();
        let outcome = host
            .eval_source(ScriptEvalRequest {
                realm,
                source_name: "inline.js".to_string(),
                source_utf8: "40 + 2".to_string(),
            })
            .unwrap();
        assert_eq!(outcome.value_json.as_deref(), Some("42"));
        host.notify_navigation_epoch(realm, [2; 16]).unwrap();
        assert!(host.gc_collect(realm).is_ok());
        host.teardown_realm(realm).unwrap();
        assert_eq!(
            host.gc_collect(realm),
            Err(ScriptHostError::UnknownRealm(realm))
        );
    }
}
