//! QualiaDB N3/SPARQL/.q42/Sentinel Inspector (`Qualia.*` CDP domain, `ATP-11B-6`)
//! over `QualiaSemanticInspectorPort`.
//!
//! Enforces fail-closed `QualiaHostGrant` authorization so unprivileged Old-Web
//! origins can NEVER inspect `.q42` volumes, `42 MiB` Prolog Sentinel state,
//! `NQuin48` records, `L0..=L6QuantumPhysics` layers, or N3/SPARQL traces.

use browser_abi::ipc::CallerContext;
use host_capabilities::CapabilityError;
use host_capabilities::qualia_bridge::{QualiaHostGrant, ensure_qualia_caller_authorized};
use storage_redb::sanctuary::{NQuin48, Q42VolumeHeaderV3, q_hash_u64};

use crate::ports::{
    N3InferenceStep, PROLOG_SENTINEL_LIMIT_BYTES, PortError, QualiaScaleLayer,
    QualiaSemanticInspectorPort, QualiaVolumeSnapshot, SentinelArenaStatus, SparqlSelectResult,
};
use crate::protocol::{CdpEvent, CdpHandlerResult, CdpHostBackend, CdpRpcError, CdpSessionState};

pub fn handle_qualia_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    _events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            enforce_qualia_grant(&backend.caller, backend.qualia_grant.as_ref())?;
            session.subscriptions.enable("Qualia");
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("Qualia");
            return Ok(serde_json::json!({}));
        }
        _ => {}
    }

    // Fail-closed capability gate before touching any QualiaSemanticInspectorPort method.
    enforce_qualia_grant(&backend.caller, backend.qualia_grant.as_ref())?;

    let port = backend
        .qualia
        .ok_or_else(|| CdpRpcError::internal("QualiaSemanticInspectorPort is not attached"))?;

    match op {
        "inspectSentinel" => {
            let snap = port
                .inspect_sentinel(&backend.caller, backend.qualia_grant.as_ref())
                .map_err(CdpRpcError::from_port_error)?;
            if snap.sentinel.used_bytes > PROLOG_SENTINEL_LIMIT_BYTES {
                return Err(CdpRpcError::internal(format!(
                    "42 MiB Prolog Sentinel bound exceeded: {} > {}",
                    snap.sentinel.used_bytes, PROLOG_SENTINEL_LIMIT_BYTES
                )));
            }
            serde_json::to_value(snap).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "verifyNquinParity" => {
            let quins: Vec<NQuin48> = if let Some(val) = params.get("quins") {
                serde_json::from_value(val.clone())
                    .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?
            } else {
                let snap = port
                    .inspect_sentinel(&backend.caller, backend.qualia_grant.as_ref())
                    .map_err(CdpRpcError::from_port_error)?;
                snap.volume.index_quins
            };
            let (valid_count, failed_count) = port
                .verify_nquin_parity(&backend.caller, backend.qualia_grant.as_ref(), &quins)
                .map_err(CdpRpcError::from_port_error)?;
            Ok(serde_json::json!({
                "total": quins.len(),
                "validCount": valid_count,
                "failedCount": failed_count,
                "allParityValid": failed_count == 0
            }))
        }
        "querySparql" => {
            let query = params
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CdpRpcError::invalid_params("'query' SPARQL string is required"))?;
            let result = port
                .query_sparql(&backend.caller, backend.qualia_grant.as_ref(), query)
                .map_err(CdpRpcError::from_port_error)?;
            serde_json::to_value(result).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "n3Trace" => {
            let trace = port
                .n3_trace(&backend.caller, backend.qualia_grant.as_ref())
                .map_err(CdpRpcError::from_port_error)?;
            serde_json::to_value(serde_json::json!({ "steps": trace }))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("Qualia.{op}"))),
    }
}

fn enforce_qualia_grant(
    caller: &CallerContext,
    grant: Option<&QualiaHostGrant>,
) -> Result<(), CdpRpcError> {
    ensure_qualia_caller_authorized(caller, grant).map_err(|err| match err {
        CapabilityError::Denied => CdpRpcError::capability_denied(
            "Qualia.* inspection denied: missing or private-disallowed QualiaHostGrant",
        ),
        CapabilityError::InvalidContext => CdpRpcError::capability_denied(format!(
            "Qualia.* inspection denied: untrusted caller origin '{}'",
            caller.origin
        )),
        other => CdpRpcError::capability_denied(other.to_string()),
    })
}

/// Sanctuary `.q42` + 42 MiB Sentinel + N3/SPARQL adapter implementing `QualiaSemanticInspectorPort`.
#[derive(Clone, Debug)]
pub struct SanctuaryQualiaInspectorAdapter {
    pub volume: Q42VolumeHeaderV3,
    pub arena_used_bytes: usize,
    pub active_layers: Vec<QualiaScaleLayer>,
    pub n3_steps: Vec<N3InferenceStep>,
    pub triples: Vec<(String, String, String)>,
}

impl Default for SanctuaryQualiaInspectorAdapter {
    fn default() -> Self {
        let mut volume = Q42VolumeHeaderV3::new(1);
        volume.add_block("sanctuary://core/l6-quantum.q42", b"L6QuantumPhysics", 1);
        let q1 = NQuin48::new(
            q_hash_u64("qualia:entity:photon"),
            q_hash_u64("qualia:layer"),
            q_hash_u64("qualia:L6QuantumPhysics"),
            q_hash_u64("sanctuary://core/l6-quantum.q42"),
            1,
        );
        Self {
            volume,
            arena_used_bytes: 2 * 1024 * 1024,
            active_layers: vec![
                QualiaScaleLayer::L0Continuum,
                QualiaScaleLayer::L1RigidArticulated,
                QualiaScaleLayer::L2SoftBodyFluid,
                QualiaScaleLayer::L3MolecularChemical,
                QualiaScaleLayer::L4CellularBiological,
                QualiaScaleLayer::L5EcologicalGeomorphic,
                QualiaScaleLayer::L6QuantumPhysics,
            ],
            n3_steps: vec![N3InferenceStep {
                step: 1,
                rule_id: "n3:l6_quantum_conservation".to_string(),
                premise_count: 2,
                conclusion_nquin: q1,
                layer: QualiaScaleLayer::L6QuantumPhysics,
            }],
            triples: vec![
                (
                    "qualia:entity:photon".to_string(),
                    "qualia:layer".to_string(),
                    "L6QuantumPhysics".to_string(),
                ),
                (
                    "qualia:entity:cell".to_string(),
                    "qualia:layer".to_string(),
                    "L4CellularBiological".to_string(),
                ),
            ],
        }
    }
}

impl SanctuaryQualiaInspectorAdapter {
    fn check_auth(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<(), PortError> {
        ensure_qualia_caller_authorized(caller, grant)
            .map_err(|e| PortError::AccessDenied(e.to_string()))
    }
}

impl QualiaSemanticInspectorPort for SanctuaryQualiaInspectorAdapter {
    fn inspect_sentinel(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<QualiaVolumeSnapshot, PortError> {
        self.check_auth(caller, grant)?;
        let parity_failures = self
            .volume
            .index_quins
            .iter()
            .filter(|q| !q.verify_parity())
            .count();
        Ok(QualiaVolumeSnapshot {
            volume: self.volume.clone(),
            sentinel: SentinelArenaStatus {
                used_bytes: self.arena_used_bytes,
                limit_bytes: PROLOG_SENTINEL_LIMIT_BYTES,
                within_limit: self.arena_used_bytes <= PROLOG_SENTINEL_LIMIT_BYTES,
                nquin_count: self.volume.index_quins.len(),
                parity_failures,
            },
            active_layers: self.active_layers.clone(),
            recent_n3_steps: self.n3_steps.clone(),
        })
    }

    fn verify_nquin_parity(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        quins: &[NQuin48],
    ) -> Result<(usize, usize), PortError> {
        self.check_auth(caller, grant)?;
        let valid = quins.iter().filter(|q| q.verify_parity()).count();
        let failed = quins.len().saturating_sub(valid);
        Ok((valid, failed))
    }

    fn query_sparql(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
        query: &str,
    ) -> Result<SparqlSelectResult, PortError> {
        self.check_auth(caller, grant)?;
        let upper = query.to_ascii_uppercase();
        if !upper.contains("SELECT") {
            return Err(PortError::InvalidArgument(
                "only SPARQL SELECT queries are supported by inspector".to_string(),
            ));
        }

        // Support clean-room `?s ?p ?o` projection with optional substring/literal filter.
        let filter_term = query
            .split('"')
            .nth(1)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let rows = self
            .triples
            .iter()
            .filter(|(s, p, o)| {
                filter_term
                    .is_none_or(|term| s.contains(term) || p.contains(term) || o.contains(term))
            })
            .map(|(s, p, o)| vec![s.clone(), p.clone(), o.clone()])
            .collect();
        Ok(SparqlSelectResult {
            vars: vec!["s".to_string(), "p".to_string(), "o".to_string()],
            rows,
        })
    }

    fn n3_trace(
        &self,
        caller: &CallerContext,
        grant: Option<&QualiaHostGrant>,
    ) -> Result<Vec<N3InferenceStep>, PortError> {
        self.check_auth(caller, grant)?;
        Ok(self.n3_steps.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use host_capabilities::qualia_bridge::DelegationMode;

    fn qualia_caller(origin: &str, private_browsing: bool) -> CallerContext {
        CallerContext {
            engine_instance: [9; 16],
            webview: "wv-q".into(),
            pipeline: "pipe-q".into(),
            navigation_epoch: [8; 16],
            origin: origin.into(),
            private_browsing,
        }
    }

    #[test]
    fn qualia_enforces_grant_fail_closed_42mib_sentinel_nquin_parity_and_sparql() {
        let adapter = SanctuaryQualiaInspectorAdapter::default();
        let mut session = CdpSessionState::new(
            "s-q".into(),
            "t-q".into(),
            "qualia://poet".into(),
            "Qualia".into(),
        );
        let mut events = Vec::new();

        // 1. Old-Web origin without grant or mismatched origin is rejected fail-closed.
        let mut old_web =
            CdpHostBackend::minimal(qualia_caller("https://untrusted.example", false));
        old_web.qualia = Some(&adapter);
        old_web.qualia_grant = Some(QualiaHostGrant {
            allowed_origin: "qualia://poet".into(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        });
        let err = handle_qualia_method(
            "inspectSentinel",
            serde_json::json!({}),
            &mut session,
            &mut old_web,
            &mut events,
        )
        .unwrap_err();
        assert_eq!(err.code, crate::protocol::CDP_CAPABILITY_DENIED);

        // 2. Trusted qualia:// origin with matching grant succeeds.
        let mut trusted = CdpHostBackend::minimal(qualia_caller("qualia://poet", false));
        trusted.qualia = Some(&adapter);
        trusted.qualia_grant = Some(QualiaHostGrant {
            allowed_origin: "qualia://poet".into(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        });

        let snap = handle_qualia_method(
            "inspectSentinel",
            serde_json::json!({}),
            &mut session,
            &mut trusted,
            &mut events,
        )
        .unwrap();
        assert_eq!(snap["sentinel"]["within_limit"], true);
        assert_eq!(
            snap["sentinel"]["limit_bytes"].as_u64().unwrap(),
            PROLOG_SENTINEL_LIMIT_BYTES as u64
        );
        assert!(
            snap["active_layers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l == "L6QuantumPhysics")
        );

        // 3. Verify NQuin48 parity detects tampered bit.
        let mut tampered = adapter.volume.index_quins[0];
        tampered.object ^= 1;
        let parity_res = handle_qualia_method(
            "verifyNquinParity",
            serde_json::json!({ "quins": [adapter.volume.index_quins[0], tampered] }),
            &mut session,
            &mut trusted,
            &mut events,
        )
        .unwrap();
        assert_eq!(parity_res["validCount"], 1);
        assert_eq!(parity_res["failedCount"], 1);
        assert_eq!(parity_res["allParityValid"], false);

        // 4. SPARQL SELECT + N3 trace.
        let sparql = handle_qualia_method(
            "querySparql",
            serde_json::json!({ "query": "SELECT ?s ?p ?o WHERE { ?s ?p \"L6QuantumPhysics\" }" }),
            &mut session,
            &mut trusted,
            &mut events,
        )
        .unwrap();
        assert_eq!(sparql["rows"].as_array().unwrap().len(), 1);
        assert_eq!(sparql["rows"][0][2], "L6QuantumPhysics");

        let trace = handle_qualia_method(
            "n3Trace",
            serde_json::json!({}),
            &mut session,
            &mut trusted,
            &mut events,
        )
        .unwrap();
        assert_eq!(trace["steps"][0]["layer"], "L6QuantumPhysics");
    }
}
