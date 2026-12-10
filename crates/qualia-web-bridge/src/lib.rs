// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room QualiaDB, VibeScript, QECP `.qap`/`.qar` quarantine, and `HostPlugged` Solid vault bridge (`WP-12`).

#![forbid(unsafe_code)]

pub mod error;
pub mod qap_container;
pub mod qecp;
pub mod qualia_bridge;
pub mod quarantine;
pub mod solid_vault;
pub mod vibe_host;
pub mod work_graph_bridge;

pub use error::BridgeError;
pub use protocol_router::ports;
pub use qap_container::{
    MultiScaleLayer, PROLOG_SENTINEL_MAX_MIB, QAP_COLLECTED_STAGING_URI, QAP_ENTRY_ALIGN,
    QAP_FLAG_CBOR_LD_MANIFEST, QAP_FLAG_L0_L6_HIERARCHY_DECLARED, QAP_FLAG_LIVE_VIBE_OVERLAY_READY,
    QAP_FLAG_SIGNED_QECP, QAP_HEADER_LEN, QAP_MAGIC, QAP_SIGNING_DOMAIN, QAP_VERSION,
    QapContainerReader, QapContainerWriter, QapEntrySectionKind, QapManifestDescriptor,
    QapTocEntry, compute_crc32c, compute_qap_signing_payload,
};
pub use qecp::{
    CBOR_LD_TAG, ED25519_PK_LEN, ED25519_SIG_LEN, ML_DSA_65_PK_LEN, ML_DSA_65_SIG_LEN,
    ML_DSA_87_PK_LEN, ML_DSA_87_SIG_LEN, QECP_CONTEXT, QECP_ENVELOPE_VERSION, QECP_PUBKEY_MAGIC,
    QECP_WIRE_MAGIC, QecpAlgorithm, QecpKeypair, QecpPublicKey, QecpSignatureEnvelope,
};
pub use qualia_bridge::{
    FIELD_KIND_HOLOGRAPHIC_PHASE_SPACE, HOLO_MAGIC, MAGIC_10D, NativeQualiaBridge,
    Validated10dMetadata, build_minimal_holo_10d_v2, validate_10d_holographic_v2,
};
pub use quarantine::{
    ActivationOutcome, ManagedQapRecord, QapStagingState, RollbackOutcome,
    SanctuaryQuarantineManager,
};
pub use solid_vault::{
    HostPluggedSolidVault, MAX_LDP_QUINS_PER_DOC, MAX_LDP_RDF_BYTES, PodVaultStore, WacRule,
    compile_wac_rules, ldp_to_quins,
};
pub use vibe_host::{
    BuiltInSentinelGate, PROLOG_SENTINEL_MAX_BYTES, VibeEvalReport, VibeHostAdapter, VibeScriptHost,
};
pub use work_graph_bridge::{IndexedReceiptEntry, WorkGraphBridge, WorkGraphEmitBundle};
