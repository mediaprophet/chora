//! Governed QualiaDB (`qualia-app-contract`) and VibeScript (`vibescript-abi`) host bridge.
//!
//! Strictly gated on verified `CallerContext` and explicit host grant; never callable
//! by unprivileged Old-Web JavaScript realms.

use crate::CapabilityError;
use browser_abi::ipc::CallerContext;
pub use qualia_app_contract::{
    AppAdapter, AppSessionDescriptor, CommandReceipt, CommandRequest, CommandStatus, ContractError,
    DelegationLifecycle, DelegationMode, JobDescriptor, QapPackageSpec, SurfaceDescriptor,
    TaskDelegation,
};
pub use vibescript_abi::{
    AdmissionRequest, AdmissionTicket, ExecutionReceiptHeader, NQuin48, ProviderDescriptor,
    ResourceHandle, SentinelPolicyGate, VibeNamespaceProvider, VibeTrap,
};

/// Explicit host authorization grant required before bridging into QualiaDB / VibeScript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualiaHostGrant {
    pub allowed_origin: String,
    pub allow_private_browsing: bool,
    pub max_delegation_mode: DelegationMode,
}

/// Verifies that `caller` holds an explicit `QualiaHostGrant` before reaching QualiaDB or VibeScript.
pub fn ensure_qualia_caller_authorized(
    caller: &CallerContext,
    grant: Option<&QualiaHostGrant>,
) -> Result<(), CapabilityError> {
    let Some(grant) = grant else {
        return Err(CapabilityError::Denied);
    };
    if caller.origin.is_empty() || caller.origin != grant.allowed_origin {
        return Err(CapabilityError::InvalidContext);
    }
    if caller.private_browsing && !grant.allow_private_browsing {
        return Err(CapabilityError::Denied);
    }
    Ok(())
}

/// Host-authorized bridge uniting `qualia-app-contract` and `vibescript-abi`.
pub trait QualiaBridgeCapability {
    fn describe_session(
        &self,
        caller: &CallerContext,
    ) -> Result<AppSessionDescriptor, CapabilityError>;

    fn execute_command(
        &mut self,
        caller: &CallerContext,
        request: &CommandRequest,
    ) -> Result<CommandReceipt, CapabilityError>;

    fn admit_vibe_call(
        &mut self,
        caller: &CallerContext,
        request: &AdmissionRequest,
    ) -> Result<AdmissionTicket, CapabilityError>;

    fn commit_vibe_receipt(
        &mut self,
        caller: &CallerContext,
        receipt: &ExecutionReceiptHeader,
    ) -> Result<[NQuin48; 2], CapabilityError>;

    fn resolve_qap_package(
        &self,
        caller: &CallerContext,
        qap_id: &str,
    ) -> Result<QapPackageSpec, CapabilityError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use vibescript_abi::{
        CompletionStatus, EffectSet, ExecutionMode, PreparedCallHandle, RegistryGeneration,
        ResourceEnvelope, StableFuncId, VibeOpCode, q_hash_str,
    };

    #[test]
    fn qualia_caller_grant_denies_missing_or_mismatched_origin_and_private_mode() {
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: [2; 16],
            origin: "qualia://poet".to_string(),
            private_browsing: false,
        };
        assert_eq!(
            ensure_qualia_caller_authorized(&caller, None),
            Err(CapabilityError::Denied)
        );

        let grant = QualiaHostGrant {
            allowed_origin: "qualia://poet".to_string(),
            allow_private_browsing: false,
            max_delegation_mode: DelegationMode::BoundedDelegation,
        };
        assert!(ensure_qualia_caller_authorized(&caller, Some(&grant)).is_ok());

        let mut priv_caller = caller.clone();
        priv_caller.private_browsing = true;
        assert_eq!(
            ensure_qualia_caller_authorized(&priv_caller, Some(&grant)),
            Err(CapabilityError::Denied)
        );

        let mut old_web_caller = caller;
        old_web_caller.origin = "https://untrusted.example".to_string();
        assert_eq!(
            ensure_qualia_caller_authorized(&old_web_caller, Some(&grant)),
            Err(CapabilityError::InvalidContext)
        );
    }

    #[test]
    fn vibescript_receipt_and_qualia_qap_contracts_interoperate() {
        let qaps = qualia_app_contract::canonical_core_qaps();
        assert!(qaps.iter().any(|q| q.qap_id == "web-browser"));

        let handle = PreparedCallHandle {
            opcode: VibeOpCode::pack(1, StableFuncId::new(0, 1)),
            registry_generation: RegistryGeneration::INITIAL,
            reserved: 0,
            provider_iri_hash: q_hash_str("https://qualiadb.org/ext/browser"),
            func_iri_hash: q_hash_str("https://qualiadb.org/ext/browser/open"),
            contract_digest: [0xAB; 32],
        };
        let req = AdmissionRequest {
            handle,
            actor_did_hash: q_hash_str("did:q42:alice"),
            context_world_hash: q_hash_str("qualia://poet"),
            lamport_timestamp: 42,
            mode: ExecutionMode::GovernedApplication,
            requested_effects: EffectSet::GRAPH_READ,
            declared_envelope: ResourceEnvelope::hot_zero_heap(100, 64),
            input_fingerprint: 7,
        };
        assert_eq!(req.declared_envelope.max_ticks, 100);

        let receipt = ExecutionReceiptHeader {
            ticket_id: 9,
            actor_did_hash: req.actor_did_hash,
            provider_iri_hash: handle.provider_iri_hash,
            func_iri_hash: handle.func_iri_hash,
            stable_id: StableFuncId::new(0, 1),
            mode: ExecutionMode::GovernedApplication,
            status: CompletionStatus::Committed,
            simulated: false,
            reserved: [0; 5],
            policy_generation: 1,
            registry_generation: RegistryGeneration::INITIAL,
            ticks_consumed: 5,
            output_bytes_written: 16,
            trap_code: 0,
            failure_stage: 0,
            input_output_fold_hash: 0x1234,
            lamport_timestamp: 43,
        };
        let nquins = receipt.to_audit_nquins();
        assert!(nquins[0].verify_parity());
        assert!(nquins[1].verify_parity());
    }
}
