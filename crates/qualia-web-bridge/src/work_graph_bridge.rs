// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! `work-graph` presence indexer & `NQuin48` receipt ledger (`ATP-12B-6`).
//!
//! Uses `work_graph` (`Honesty::presence_index()` — strictly `"Present"`, never inventing
//! `"Live"` or `"Planned"` claims) to emit N-Quads and JSON for activated `.qap` packages
//! and VibeScript `NQuin48` execution receipts.

use crate::error::BridgeError;
use crate::qap_container::QapManifestDescriptor;
use std::collections::BTreeMap;
use vibescript_abi::NQuin48;
use work_graph::emit::{to_json, to_nquads};
use work_graph::model::{CrateNode, FamilyNode, FileNode, Honesty, Project, Sources, WorkGraph};

/// Indexed receipt entry tracked alongside the `work-graph` presence graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedReceiptEntry {
    pub subject_uri: String,
    pub capability_id: String,
    pub quins: [NQuin48; 2],
    pub lamport_timestamp: u64,
}

/// Emitted `work-graph` bundle (`impl-graph.nq` + `impl-graph.json` + verified receipt count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkGraphEmitBundle {
    pub nquads: String,
    pub json: String,
    pub verified_receipt_count: usize,
}

/// Bridges `.qap` manifests and `NQuin48` execution/activation receipts into `work_graph`.
pub struct WorkGraphBridge {
    project_root: String,
    tip_sha: String,
    branch: String,
    manifests: BTreeMap<String, QapManifestDescriptor>,
    receipts: Vec<IndexedReceiptEntry>,
}

impl Default for WorkGraphBridge {
    fn default() -> Self {
        Self::new("sanctuary://work-graph", "clean-room-browser", "wp-12")
    }
}

impl WorkGraphBridge {
    pub fn new(
        project_root: impl Into<String>,
        tip_sha: impl Into<String>,
        branch: impl Into<String>,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            tip_sha: tip_sha.into(),
            branch: branch.into(),
            manifests: BTreeMap::new(),
            receipts: Vec::new(),
        }
    }

    pub fn record_qap_manifest(&mut self, manifest: QapManifestDescriptor) {
        self.manifests.insert(manifest.qap_id.clone(), manifest);
    }

    pub fn record_receipt(
        &mut self,
        subject_uri: impl Into<String>,
        capability_id: impl Into<String>,
        quins: [NQuin48; 2],
        lamport_timestamp: u64,
    ) -> Result<(), BridgeError> {
        if !quins[0].verify_parity() || !quins[1].verify_parity() {
            return Err(BridgeError::WorkGraph(
                "cannot index NQuin48 receipt with invalid Hamming parity".into(),
            ));
        }
        self.receipts.push(IndexedReceiptEntry {
            subject_uri: subject_uri.into(),
            capability_id: capability_id.into(),
            quins,
            lamport_timestamp,
        });
        Ok(())
    }

    pub fn receipts(&self) -> &[IndexedReceiptEntry] {
        &self.receipts
    }

    /// Builds a `work_graph::model::WorkGraph` (`Present`-honesty only) from recorded `.qap`
    /// manifests and verified receipt capability IDs.
    pub fn build_presence_graph(&self, indexed_at_unix: u64) -> WorkGraph {
        let mut files = Vec::new();
        let mut crates = Vec::new();
        let mut invoke_ids = Vec::new();
        let mut family_counts: BTreeMap<String, u32> = BTreeMap::new();

        for manifest in self.manifests.values() {
            let manifest_path = format!("qap/{}/manifest/qap.q42.yaml", manifest.qap_id);
            files.push(FileNode {
                path: manifest_path.clone(),
                lang: "yaml",
            });
            files.push(FileNode {
                path: format!("qap/{}/{}", manifest.qap_id, manifest.entrypoint_vibe),
                lang: "vibe",
            });
            crates.push(CrateNode {
                name: manifest.qap_id.clone(),
                manifest: manifest_path,
            });
            for cap in &manifest.required_capabilities {
                if !invoke_ids.contains(cap) {
                    invoke_ids.push(cap.clone());
                }
            }
        }

        for r in &self.receipts {
            if !invoke_ids.contains(&r.capability_id) {
                invoke_ids.push(r.capability_id.clone());
            }
        }
        invoke_ids.sort();

        for id in &invoke_ids {
            let fam = id.split('.').next().unwrap_or(id.as_str()).to_string();
            *family_counts.entry(fam).or_insert(0) += 1;
        }
        let families = family_counts
            .into_iter()
            .map(|(name, member_count)| FamilyNode { name, member_count })
            .collect();

        WorkGraph {
            honesty: Honesty::presence_index(),
            project: Project {
                root: self.project_root.clone(),
                tip_sha: self.tip_sha.clone(),
                branch: self.branch.clone(),
                dirty: false,
                indexed_at_unix,
            },
            files,
            crates,
            invoke_ids: invoke_ids.clone(),
            catalog_ids: invoke_ids,
            catalog_present: true,
            families,
            doc_pages: Vec::new(),
            doc_cites: Vec::new(),
            sources: Sources {
                all_bound: "qualia-web-bridge/work_graph".to_string(),
                catalog: Some("sanctuary://qap/active".to_string()),
            },
        }
    }

    pub fn emit_bundle(&self, indexed_at_unix: u64) -> WorkGraphEmitBundle {
        let graph = self.build_presence_graph(indexed_at_unix);
        WorkGraphEmitBundle {
            nquads: to_nquads(&graph),
            json: to_json(&graph),
            verified_receipt_count: self.receipts.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vibescript_abi::q_hash_str;

    #[test]
    fn work_graph_bridge_emits_present_honesty_nquads_and_json() {
        let mut wg = WorkGraphBridge::default();
        let mut manifest =
            QapManifestDescriptor::new_compliant("poet", "POET", "1.0.0", "vibe/main.vibe");
        manifest.required_capabilities = vec!["ClinicalRisk.framingham".to_string()];
        wg.record_qap_manifest(manifest);

        let q = NQuin48::from_parts(
            q_hash_str("sanctuary://qap/active/poet"),
            q_hash_str("qualia:vibe:receipt"),
            q_hash_str("ClinicalRisk.framingham"),
            q_hash_str("did:q42:person:alice"),
            42,
        );
        wg.record_receipt(
            "sanctuary://qap/active/poet",
            "ClinicalRisk.framingham",
            [q, q],
            42,
        )
        .unwrap();

        let bundle = wg.emit_bundle(1_760_000_000);
        assert!(bundle.nquads.contains("ClinicalRisk.framingham"));
        assert!(bundle.nquads.contains("emitHonesty"));
        assert!(bundle.json.contains("\"thisEmit\": \"Present\""));
        assert!(!bundle.nquads.contains("ImplGraph."));
        assert_eq!(bundle.verified_receipt_count, 1);
    }
}
