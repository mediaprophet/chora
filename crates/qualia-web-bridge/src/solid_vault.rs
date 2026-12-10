// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! `HostPlugged` Solid/LDP vault backed by `storage-redb`, traversal-safe `PodVaultStore`,
//! `ldp_to_quins` `NQuin48` allocation firewall, and WAC (`acl:Read`/`acl:Write`) compiler (`ATP-12B-6`).

use crate::error::BridgeError;
use crate::qecp::{hex_encode, sha256_bytes};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{StorageAreaKind, StorageCapability};
use host_capabilities::tls_protocols::{
    ProtocolResponse, SocialWebBackend, SolidWriteMethod, SolidWriteRequest,
};
use protocol_router::ports::{
    SolidAccessMode, SolidAclCheckRequest, SolidReadRequest, SolidVaultPort,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use storage_redb::{RedbStorageService, StorageQuotaConfig};
use url::Url;
use vibescript_abi::{NQuin48, q_hash_str};

/// Allocation firewall caps for `ldp_to_quins` inside the 42 MiB Prolog Sentinel.
pub const MAX_LDP_RDF_BYTES: usize = 512 * 1024;
pub const MAX_LDP_QUINS_PER_DOC: usize = 4096;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredVaultResource {
    content_type: String,
    etag: String,
    is_container: bool,
    body: Vec<u8>,
}

/// Compiled WAC authorization rule parsed from a `.acl` Turtle/N3 document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WacRule {
    pub agents: Vec<String>,
    pub public_agent: bool,
    pub access_to: Vec<String>,
    pub defaults: Vec<String>,
    pub modes: HashSet<SolidAccessMode>,
}

/// Traversal-safe `PodVaultStore` backed by `storage_redb::RedbStorageService`.
pub struct PodVaultStore {
    pod_origin: String,
    private_browsing: bool,
    storage: RedbStorageService,
    next_post_seq: u64,
}

impl PodVaultStore {
    pub fn in_memory(pod_origin: impl Into<String>) -> Result<Self, BridgeError> {
        let pod_origin = normalize_pod_prefix(&pod_origin.into())?;
        let storage = RedbStorageService::in_memory(StorageQuotaConfig::default())
            .map_err(|e| BridgeError::Storage(e.to_string()))?;
        Ok(Self {
            pod_origin,
            private_browsing: false,
            storage,
            next_post_seq: 1,
        })
    }

    pub fn open(
        pod_origin: impl Into<String>,
        db_path: impl AsRef<std::path::Path>,
    ) -> Result<Self, BridgeError> {
        let pod_origin = normalize_pod_prefix(&pod_origin.into())?;
        let storage = RedbStorageService::open(db_path, StorageQuotaConfig::default())
            .map_err(|e| BridgeError::Storage(e.to_string()))?;
        Ok(Self {
            pod_origin,
            private_browsing: false,
            storage,
            next_post_seq: 1,
        })
    }

    pub fn pod_origin(&self) -> &str {
        &self.pod_origin
    }

    /// Validates and canonicalizes a Solid pod URI, rejecting any path traversal (`..`, `\`,
    /// `%2e%2e`, NUL, control chars) or cross-pod authority escape.
    pub fn canonicalize_pod_path(&self, raw_url: &str) -> Result<String, BridgeError> {
        if raw_url.is_empty()
            || raw_url.contains('\0')
            || raw_url.contains('\\')
            || raw_url.bytes().any(|b| b.is_ascii_control())
        {
            return Err(BridgeError::InvalidVaultPath(
                "control characters, backslash, or NUL in pod URI".into(),
            ));
        }
        let lower = raw_url.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%5c") {
            return Err(BridgeError::InvalidVaultPath(
                "percent-encoded dot or backslash traversal rejected".into(),
            ));
        }
        for raw_seg in raw_url.split('/') {
            if raw_seg == "." || raw_seg == ".." {
                return Err(BridgeError::InvalidVaultPath(
                    "relative dot segment traversal rejected".into(),
                ));
            }
        }
        let parsed = Url::parse(raw_url)
            .map_err(|e| BridgeError::InvalidVaultPath(format!("invalid pod URL: {e}")))?;
        let prefix_url = Url::parse(&self.pod_origin)
            .map_err(|e| BridgeError::InvalidVaultPath(format!("invalid pod root: {e}")))?;
        if parsed.scheme() != prefix_url.scheme()
            || parsed.host_str() != prefix_url.host_str()
            || parsed.port() != prefix_url.port()
        {
            return Err(BridgeError::InvalidVaultPath(format!(
                "URI '{raw_url}' outside local pod root '{}'",
                self.pod_origin
            )));
        }
        let path = parsed.path();
        if !path.starts_with(prefix_url.path().trim_end_matches('/')) {
            return Err(BridgeError::InvalidVaultPath(format!(
                "URI path '{path}' escapes pod prefix"
            )));
        }
        Ok(format!(
            "{}://{}{}{}",
            parsed.scheme(),
            parsed.host_str().unwrap_or(""),
            parsed.port().map(|p| format!(":{p}")).unwrap_or_default(),
            path
        ))
    }

    fn get_record(&self, key: &str) -> Result<Option<StoredVaultResource>, BridgeError> {
        let bytes_opt = self
            .storage
            .get_item(
                &self.pod_origin,
                self.private_browsing,
                StorageAreaKind::Opfs,
                key,
            )
            .map_err(|e| BridgeError::Storage(e.to_string()))?;
        match bytes_opt {
            Some(bytes) => {
                let rec: StoredVaultResource = serde_json::from_slice(&bytes)
                    .map_err(|e| BridgeError::Storage(format!("corrupt vault record: {e}")))?;
                Ok(Some(rec))
            }
            None => Ok(None),
        }
    }

    fn put_record(&mut self, key: &str, rec: &StoredVaultResource) -> Result<(), BridgeError> {
        let encoded = serde_json::to_vec(rec)
            .map_err(|e| BridgeError::Storage(format!("vault serialize error: {e}")))?;
        self.storage
            .set_item(
                &self.pod_origin,
                self.private_browsing,
                StorageAreaKind::Opfs,
                key,
                &encoded,
            )
            .map_err(|e| BridgeError::Storage(e.to_string()))
    }

    fn delete_record(&mut self, key: &str) -> Result<(), BridgeError> {
        self.storage
            .remove_item(
                &self.pod_origin,
                self.private_browsing,
                StorageAreaKind::Opfs,
                key,
            )
            .map_err(|e| BridgeError::Storage(e.to_string()))
    }
}

fn normalize_pod_prefix(raw: &str) -> Result<String, BridgeError> {
    let parsed = Url::parse(raw.trim())
        .map_err(|e| BridgeError::InvalidVaultPath(format!("invalid pod prefix: {e}")))?;
    if !matches!(parsed.scheme(), "solid" | "http" | "https" | "qualia") {
        return Err(BridgeError::InvalidVaultPath(format!(
            "unsupported pod scheme '{}'",
            parsed.scheme()
        )));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

/// Bounded allocation-firewalled LDP Turtle/N3/N-Triples -> `NQuin48` converter.
///
/// Rejects payloads exceeding `MAX_LDP_RDF_BYTES` or `MAX_LDP_QUINS_PER_DOC` fail-closed
/// to protect the 42 MiB Prolog Sentinel hot-path arena.
pub fn ldp_to_quins(
    graph_uri: &str,
    rdf_bytes: &[u8],
    epoch: u64,
) -> Result<Vec<NQuin48>, BridgeError> {
    if rdf_bytes.len() > MAX_LDP_RDF_BYTES {
        return Err(BridgeError::SentinelBudgetExceeded(format!(
            "LDP RDF payload ({} bytes) exceeds {MAX_LDP_RDF_BYTES}-byte firewall",
            rdf_bytes.len()
        )));
    }
    let text = std::str::from_utf8(rdf_bytes)
        .map_err(|e| BridgeError::InvalidContainer(format!("LDP RDF is not valid UTF-8: {e}")))?;

    let ctx_hash = q_hash_str(graph_uri);
    let mut quins = Vec::new();
    let mut current_subject: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("@prefix") {
            continue;
        }
        // Split `;`-separated predicate-object pairs on a line or `.`-terminated statements.
        let cleaned = line.trim_end_matches('.').trim();
        if cleaned.is_empty() {
            continue;
        }
        let parts: Vec<&str> = cleaned
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        for (idx, part) in parts.iter().enumerate() {
            let tokens = split_rdf_tokens(part);
            if tokens.is_empty() {
                continue;
            }
            let (s, p, o) = if tokens.len() >= 3 {
                current_subject = Some(tokens[0].clone());
                (tokens[0].as_str(), tokens[1].as_str(), tokens[2].as_str())
            } else if tokens.len() == 2 && idx > 0 {
                let subj = current_subject.as_deref().unwrap_or(graph_uri);
                (subj, tokens[0].as_str(), tokens[1].as_str())
            } else if tokens.len() == 2 && current_subject.is_some() {
                (
                    current_subject.as_deref().unwrap_or(graph_uri),
                    tokens[0].as_str(),
                    tokens[1].as_str(),
                )
            } else {
                continue;
            };

            if quins.len() >= MAX_LDP_QUINS_PER_DOC {
                return Err(BridgeError::SentinelBudgetExceeded(format!(
                    "LDP triple count exceeds {MAX_LDP_QUINS_PER_DOC} firewall cap"
                )));
            }
            let quin =
                NQuin48::from_parts(q_hash_str(s), q_hash_str(p), q_hash_str(o), ctx_hash, epoch);
            debug_assert!(quin.verify_parity());
            quins.push(quin);
        }
        if line.ends_with('.') {
            current_subject = None;
        }
    }
    Ok(quins)
}

fn split_rdf_tokens(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut in_angles = false;
    for ch in input.chars() {
        match ch {
            '"' if !in_angles => {
                in_quotes = !in_quotes;
                cur.push(ch);
            }
            '<' if !in_quotes => {
                in_angles = true;
                cur.push(ch);
            }
            '>' if !in_quotes => {
                in_angles = false;
                cur.push(ch);
            }
            c if c.is_whitespace() && !in_quotes && !in_angles => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Parses a Turtle/N3 WAC `.acl` document into compiled [`WacRule`] entries.
pub fn compile_wac_rules(acl_text: &str, acl_doc_url: &str) -> Vec<WacRule> {
    let base_url = Url::parse(acl_doc_url).ok();
    let resolve_iri = |tok: &str| -> String {
        let trimmed = tok.trim().trim_end_matches([',', ';', '.']).trim();
        let inner = if trimmed.starts_with('<') && trimmed.ends_with('>') && trimmed.len() >= 2 {
            &trimmed[1..trimmed.len() - 1]
        } else {
            trimmed
        };
        if let Some(base) = &base_url
            && !inner.contains("://")
            && !inner.starts_with("acl:")
            && !inner.starts_with("foaf:")
            && let Ok(joined) = base.join(inner)
        {
            return joined.to_string();
        }
        inner.to_string()
    };

    let mut rules = Vec::new();
    // Split authorization blocks by `.` outside `<...>` and `"..."`.
    let mut block = String::new();
    let mut in_quotes = false;
    let mut in_angles = false;
    let mut blocks = Vec::new();
    for ch in acl_text.chars() {
        match ch {
            '"' if !in_angles => {
                in_quotes = !in_quotes;
                block.push(ch);
            }
            '<' if !in_quotes => {
                in_angles = true;
                block.push(ch);
            }
            '>' if !in_quotes => {
                in_angles = false;
                block.push(ch);
            }
            '.' if !in_quotes && !in_angles => {
                blocks.push(std::mem::take(&mut block));
            }
            c => block.push(c),
        }
    }
    if !block.trim().is_empty() {
        blocks.push(block);
    }

    for blk in blocks {
        let lines: String = blk
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.starts_with('@') && !t.starts_with('#')
            })
            .collect::<Vec<_>>()
            .join(" ");
        if lines.trim().is_empty() {
            continue;
        }
        let mut rule = WacRule {
            agents: Vec::new(),
            public_agent: false,
            access_to: Vec::new(),
            defaults: Vec::new(),
            modes: HashSet::new(),
        };
        for clause in lines.split(';') {
            let tokens = split_rdf_tokens(clause.trim());
            if tokens.len() < 2 {
                continue;
            }
            // Locate predicate (either tokens[0] or tokens[1] if first clause has subject)
            let (pred, obj_start) = if tokens[0].starts_with("acl:")
                || tokens[0].contains("auth/acl#")
                || tokens[0] == "a"
            {
                (tokens[0].as_str(), 1usize)
            } else if tokens.len() >= 3 {
                (tokens[1].as_str(), 2usize)
            } else {
                continue;
            };
            let objs: Vec<String> = tokens[obj_start..]
                .iter()
                .flat_map(|t| t.split(','))
                .map(|t| t.trim())
                .filter(|t| !t.is_empty())
                .map(resolve_iri)
                .collect();
            match pred {
                "acl:agent" | "<http://www.w3.org/ns/auth/acl#agent>" => {
                    rule.agents.extend(objs);
                }
                "acl:agentClass" | "<http://www.w3.org/ns/auth/acl#agentClass>" => {
                    for o in objs {
                        if o == "foaf:Agent"
                            || o == "http://xmlns.com/foaf/0.1/Agent"
                            || o == "acl:AuthenticatedAgent"
                        {
                            rule.public_agent = true;
                        }
                    }
                }
                "acl:accessTo" | "<http://www.w3.org/ns/auth/acl#accessTo>" => {
                    rule.access_to.extend(objs);
                }
                "acl:default" | "<http://www.w3.org/ns/auth/acl#default>" | "acl:defaultForNew" => {
                    rule.defaults.extend(objs);
                }
                "acl:mode" | "<http://www.w3.org/ns/auth/acl#mode>" => {
                    for o in objs {
                        match o.as_str() {
                            "acl:Read" | "http://www.w3.org/ns/auth/acl#Read" => {
                                rule.modes.insert(SolidAccessMode::Read);
                            }
                            "acl:Write" | "http://www.w3.org/ns/auth/acl#Write" => {
                                rule.modes.insert(SolidAccessMode::Write);
                            }
                            "acl:Append" | "http://www.w3.org/ns/auth/acl#Append" => {
                                rule.modes.insert(SolidAccessMode::Append);
                            }
                            "acl:Control" | "http://www.w3.org/ns/auth/acl#Control" => {
                                rule.modes.insert(SolidAccessMode::Control);
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if !rule.modes.is_empty() {
            rules.push(rule);
        }
    }
    rules
}

/// `HostPlugged` Solid/LDP vault implementing `SocialWebBackend` and `SolidVaultPort`.
pub struct HostPluggedSolidVault {
    store: PodVaultStore,
    owner_webid: String,
    active_webid: Option<String>,
    epoch: u64,
}

impl HostPluggedSolidVault {
    pub fn in_memory(
        pod_origin: impl Into<String>,
        owner_webid: impl Into<String>,
    ) -> Result<Self, BridgeError> {
        let owner = owner_webid.into();
        Ok(Self {
            store: PodVaultStore::in_memory(pod_origin)?,
            active_webid: Some(owner.clone()),
            owner_webid: owner,
            epoch: 1,
        })
    }

    pub fn set_active_webid(&mut self, webid: Option<String>) {
        self.active_webid = webid;
    }

    pub fn pod_origin(&self) -> &str {
        self.store.pod_origin()
    }

    fn effective_acl_for(
        &self,
        canonical_url: &str,
    ) -> Result<Option<(String, Vec<WacRule>)>, BridgeError> {
        let exact_acl = format!("{canonical_url}.acl");
        if let Some(rec) = self.store.get_record(&exact_acl)? {
            let text = std::str::from_utf8(&rec.body)
                .map_err(|e| BridgeError::InvalidContainer(format!("corrupt .acl UTF-8: {e}")))?;
            return Ok(Some((
                exact_acl.clone(),
                compile_wac_rules(text, &exact_acl),
            )));
        }

        // Walk ancestor containers looking for `.acl` with `acl:default`.
        let mut cursor = canonical_url.to_string();
        while cursor.len() >= self.store.pod_origin().len() {
            if let Some(slash) = cursor.rfind('/') {
                let container = if slash < self.store.pod_origin().len() {
                    format!("{}/", self.store.pod_origin())
                } else {
                    cursor[..=slash].to_string()
                };
                let container_acl = format!("{container}.acl");
                if let Some(rec) = self.store.get_record(&container_acl)? {
                    let text = std::str::from_utf8(&rec.body).map_err(|e| {
                        BridgeError::InvalidContainer(format!("corrupt .acl UTF-8: {e}"))
                    })?;
                    return Ok(Some((
                        container_acl.clone(),
                        compile_wac_rules(text, &container_acl),
                    )));
                }
                let trimmed = cursor[..slash].to_string();
                if trimmed.len() < self.store.pod_origin().len() || trimmed == cursor {
                    break;
                }
                cursor = trimmed;
            } else {
                break;
            }
        }
        Ok(None)
    }
}

impl SocialWebBackend for HostPluggedSolidVault {
    fn is_host_plugged(&self) -> bool {
        true
    }

    fn webid(&self) -> Option<&str> {
        self.active_webid.as_deref()
    }

    fn intercepts_writes(&self) -> bool {
        true
    }

    fn submit_write(
        &mut self,
        req: SolidWriteRequest,
    ) -> Result<ProtocolResponse, CapabilityError> {
        let canonical = self
            .store
            .canonicalize_pod_path(&req.url)
            .map_err(CapabilityError::from)?;

        let required_mode = if canonical.ends_with(".acl") {
            SolidAccessMode::Control
        } else {
            match req.method {
                SolidWriteMethod::Post => SolidAccessMode::Append,
                SolidWriteMethod::Put | SolidWriteMethod::Patch | SolidWriteMethod::Delete => {
                    SolidAccessMode::Write
                }
            }
        };

        let allowed = self.check_wac_access(&SolidAclCheckRequest {
            resource_url: canonical.clone(),
            actor_webid: self.active_webid.clone(),
            mode: required_mode,
        })?;
        if !allowed {
            return Err(CapabilityError::Denied);
        }

        // Enforce NQuin48 allocation firewall on RDF writes.
        if host_capabilities::tls_protocols::is_rdf_media_type(&req.content_type) {
            self.epoch = self.epoch.saturating_add(1);
            let _quins =
                ldp_to_quins(&canonical, &req.body, self.epoch).map_err(CapabilityError::from)?;
        }

        match req.method {
            SolidWriteMethod::Put => {
                if let Some(expected_etag) = &req.if_match {
                    match self
                        .store
                        .get_record(&canonical)
                        .map_err(CapabilityError::from)?
                    {
                        Some(existing) if &existing.etag != expected_etag => {
                            return Ok(ProtocolResponse {
                                status: 412,
                                content_type: "text/plain".to_string(),
                                headers: Vec::new(),
                                body: b"Precondition Failed: ETag mismatch".to_vec(),
                            });
                        }
                        None if expected_etag != "*" => {
                            return Ok(ProtocolResponse {
                                status: 412,
                                content_type: "text/plain".to_string(),
                                headers: Vec::new(),
                                body: b"Precondition Failed: resource absent".to_vec(),
                            });
                        }
                        _ => {}
                    }
                }
                let etag = format!("\"{}\"", &hex_encode(&sha256_bytes(&req.body))[..16]);
                let is_container = canonical.ends_with('/')
                    || req
                        .link_type
                        .as_deref()
                        .is_some_and(|t| t.contains("BasicContainer"));
                let rec = StoredVaultResource {
                    content_type: if req.content_type.is_empty() {
                        "text/turtle".to_string()
                    } else {
                        req.content_type
                    },
                    etag: etag.clone(),
                    is_container,
                    body: req.body,
                };
                self.store
                    .put_record(&canonical, &rec)
                    .map_err(CapabilityError::from)?;
                Ok(ProtocolResponse {
                    status: 201,
                    content_type: rec.content_type,
                    headers: vec![
                        ("ETag".to_string(), etag),
                        (
                            "Link".to_string(),
                            format!("<{canonical}.acl>; rel=\"acl\""),
                        ),
                    ],
                    body: Vec::new(),
                })
            }
            SolidWriteMethod::Post => {
                let seq = self.store.next_post_seq;
                self.store.next_post_seq = seq.saturating_add(1);
                let slug = req
                    .slug
                    .as_deref()
                    .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains(".."))
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("item-{seq}.ttl"));
                let base = if canonical.ends_with('/') {
                    canonical.clone()
                } else {
                    format!("{canonical}/")
                };
                let target_uri = self
                    .store
                    .canonicalize_pod_path(&format!("{base}{slug}"))
                    .map_err(CapabilityError::from)?;
                let etag = format!("\"{}\"", &hex_encode(&sha256_bytes(&req.body))[..16]);
                let rec = StoredVaultResource {
                    content_type: if req.content_type.is_empty() {
                        "text/turtle".to_string()
                    } else {
                        req.content_type
                    },
                    etag: etag.clone(),
                    is_container: false,
                    body: req.body,
                };
                self.store
                    .put_record(&target_uri, &rec)
                    .map_err(CapabilityError::from)?;
                Ok(ProtocolResponse {
                    status: 201,
                    content_type: rec.content_type,
                    headers: vec![
                        ("Location".to_string(), target_uri),
                        ("ETag".to_string(), etag),
                    ],
                    body: Vec::new(),
                })
            }
            SolidWriteMethod::Patch => {
                let mut existing = self
                    .store
                    .get_record(&canonical)
                    .map_err(CapabilityError::from)?
                    .unwrap_or(StoredVaultResource {
                        content_type: "text/turtle".to_string(),
                        etag: "\"empty\"".to_string(),
                        is_container: false,
                        body: Vec::new(),
                    });
                if !existing.body.is_empty() && !existing.body.ends_with(b"\n") {
                    existing.body.push(b'\n');
                }
                existing.body.extend_from_slice(&req.body);
                existing.etag = format!("\"{}\"", &hex_encode(&sha256_bytes(&existing.body))[..16]);
                self.store
                    .put_record(&canonical, &existing)
                    .map_err(CapabilityError::from)?;
                Ok(ProtocolResponse {
                    status: 200,
                    content_type: existing.content_type,
                    headers: vec![("ETag".to_string(), existing.etag)],
                    body: Vec::new(),
                })
            }
            SolidWriteMethod::Delete => {
                if self
                    .store
                    .get_record(&canonical)
                    .map_err(CapabilityError::from)?
                    .is_none()
                {
                    return Ok(ProtocolResponse {
                        status: 404,
                        content_type: "text/plain".to_string(),
                        headers: Vec::new(),
                        body: b"Not Found".to_vec(),
                    });
                }
                self.store
                    .delete_record(&canonical)
                    .map_err(CapabilityError::from)?;
                Ok(ProtocolResponse {
                    status: 204,
                    content_type: "text/plain".to_string(),
                    headers: Vec::new(),
                    body: Vec::new(),
                })
            }
        }
    }
}

impl SolidVaultPort for HostPluggedSolidVault {
    fn intercepts_uri(&self, url: &str) -> bool {
        self.store.canonicalize_pod_path(url).is_ok()
    }

    fn read_resource(
        &self,
        request: &SolidReadRequest,
    ) -> Result<ProtocolResponse, CapabilityError> {
        let canonical = self
            .store
            .canonicalize_pod_path(&request.url)
            .map_err(CapabilityError::from)?;
        let allowed = self.check_wac_access(&SolidAclCheckRequest {
            resource_url: canonical.clone(),
            actor_webid: request.actor_webid.clone(),
            mode: SolidAccessMode::Read,
        })?;
        if !allowed {
            return Err(CapabilityError::Denied);
        }
        let Some(rec) = self
            .store
            .get_record(&canonical)
            .map_err(CapabilityError::from)?
        else {
            return Ok(ProtocolResponse {
                status: 404,
                content_type: "text/plain".to_string(),
                headers: Vec::new(),
                body: b"Not Found".to_vec(),
            });
        };
        let ldp_type = if rec.is_container {
            "http://www.w3.org/ns/ldp#BasicContainer"
        } else {
            "http://www.w3.org/ns/ldp#RDFSource"
        };
        Ok(ProtocolResponse {
            status: 200,
            content_type: rec.content_type,
            headers: vec![
                ("ETag".to_string(), rec.etag),
                (
                    "Link".to_string(),
                    format!("<{canonical}.acl>; rel=\"acl\", <{ldp_type}>; rel=\"type\""),
                ),
            ],
            body: rec.body,
        })
    }

    fn check_wac_access(&self, request: &SolidAclCheckRequest) -> Result<bool, CapabilityError> {
        let canonical = self
            .store
            .canonicalize_pod_path(&request.resource_url)
            .map_err(CapabilityError::from)?;

        let acl_opt = self
            .effective_acl_for(&canonical)
            .map_err(CapabilityError::from)?;

        let Some((acl_url, rules)) = acl_opt else {
            // If no .acl exists yet, only the pod owner holds access; all others fail closed.
            return Ok(request.actor_webid.as_deref() == Some(self.owner_webid.as_str()));
        };

        let is_exact_acl = acl_url == format!("{canonical}.acl");
        for rule in rules {
            let scope_matches = if is_exact_acl {
                rule.access_to.iter().any(|t| t == &canonical)
                    || rule
                        .defaults
                        .iter()
                        .any(|d| canonical.starts_with(d.as_str()))
            } else {
                rule.defaults
                    .iter()
                    .any(|d| canonical.starts_with(d.as_str()))
            };
            if !scope_matches {
                continue;
            }
            let mode_matches = rule.modes.contains(&request.mode)
                || (request.mode == SolidAccessMode::Append
                    && rule.modes.contains(&SolidAccessMode::Write));
            if !mode_matches {
                continue;
            }
            if rule.public_agent {
                return Ok(true);
            }
            if let Some(actor) = &request.actor_webid
                && rule.agents.iter().any(|a| a == actor)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_vault_rejects_traversal_enforces_wac_and_nquin48_firewall() {
        let mut vault = HostPluggedSolidVault::in_memory(
            "solid://local-pod",
            "https://alice.example/profile/card#me",
        )
        .unwrap();
        assert!(vault.is_host_plugged());
        assert!(vault.intercepts_writes());
        assert!(vault.intercepts_uri("solid://local-pod/notes.ttl"));
        assert!(!vault.intercepts_uri("https://remote.pod.example/notes.ttl"));

        // Path traversal rejected fail-closed
        for bad_uri in [
            "solid://local-pod/../etc/passwd",
            "solid://local-pod/%2e%2e/secret",
            "solid://local-pod/a\\b",
            "solid://other-pod/notes.ttl",
        ] {
            assert_eq!(
                vault
                    .read_resource(&SolidReadRequest {
                        url: bad_uri.to_string(),
                        accept: "text/turtle".to_string(),
                        actor_webid: Some("https://alice.example/profile/card#me".to_string()),
                    })
                    .unwrap_err(),
                CapabilityError::InvalidContext,
                "expected traversal rejection for {bad_uri}"
            );
        }

        // Write note as pod owner + write .acl allowing Bob Read-only
        vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/notes.ttl".to_string(),
                content_type: "text/turtle".to_string(),
                body: b"<#note> <http://purl.org/dc/terms/title> \"Hello\" .".to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            })
            .unwrap();

        let acl = br#"
            @prefix acl: <http://www.w3.org/ns/auth/acl#> .
            <#owner> a acl:Authorization ;
                acl:agent <https://alice.example/profile/card#me> ;
                acl:accessTo <solid://local-pod/notes.ttl> ;
                acl:mode acl:Read, acl:Write, acl:Control .
            <#bob> a acl:Authorization ;
                acl:agent <https://bob.example/profile/card#me> ;
                acl:accessTo <solid://local-pod/notes.ttl> ;
                acl:mode acl:Read .
        "#;
        vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/notes.ttl.acl".to_string(),
                content_type: "text/turtle".to_string(),
                body: acl.to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            })
            .unwrap();

        // Bob can Read, cannot Write, Eve cannot Read
        assert!(
            vault
                .check_wac_access(&SolidAclCheckRequest {
                    resource_url: "solid://local-pod/notes.ttl".to_string(),
                    actor_webid: Some("https://bob.example/profile/card#me".to_string()),
                    mode: SolidAccessMode::Read,
                })
                .unwrap()
        );
        assert!(
            !vault
                .check_wac_access(&SolidAclCheckRequest {
                    resource_url: "solid://local-pod/notes.ttl".to_string(),
                    actor_webid: Some("https://bob.example/profile/card#me".to_string()),
                    mode: SolidAccessMode::Write,
                })
                .unwrap()
        );
        assert_eq!(
            vault
                .read_resource(&SolidReadRequest {
                    url: "solid://local-pod/notes.ttl".to_string(),
                    accept: "text/turtle".to_string(),
                    actor_webid: Some("https://eve.example/profile/card#me".to_string()),
                })
                .unwrap_err(),
            CapabilityError::Denied
        );

        // NQuin48 allocation firewall verifies parity and bounds oversized RDF payloads
        let quins = ldp_to_quins("solid://local-pod/notes.ttl", b"<#s> <#p> <#o> .", 7).unwrap();
        assert_eq!(quins.len(), 1);
        assert!(quins[0].verify_parity());

        let huge = vec![b'a'; MAX_LDP_RDF_BYTES + 1];
        assert!(matches!(
            ldp_to_quins("solid://local-pod/huge.ttl", &huge, 7),
            Err(BridgeError::SentinelBudgetExceeded(_))
        ));

        // POST with Slug, If-Match 412 mismatch, PATCH, DELETE, and ancestor acl:default inheritance
        let post_resp = vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Post,
                url: "solid://local-pod/inbox/".to_string(),
                content_type: "text/turtle".to_string(),
                body: b"<#m> <#text> \"hi\" .".to_vec(),
                if_match: None,
                slug: Some("msg1.ttl".to_string()),
                link_type: None,
            })
            .unwrap();
        assert_eq!(post_resp.status, 201);
        let created_loc = post_resp
            .headers
            .iter()
            .find(|(k, _)| k == "Location")
            .unwrap()
            .1
            .clone();
        assert_eq!(created_loc, "solid://local-pod/inbox/msg1.ttl");

        let stale = vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/notes.ttl".to_string(),
                content_type: "text/turtle".to_string(),
                body: b"<#note> <#v> \"2\" .".to_vec(),
                if_match: Some("\"wrong-etag\"".to_string()),
                slug: None,
                link_type: None,
            })
            .unwrap();
        assert_eq!(stale.status, 412);

        let patch_resp = vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Patch,
                url: created_loc.clone(),
                content_type: "text/n3".to_string(),
                body: b"<#m> <#extra> \"more\" .".to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            })
            .unwrap();
        assert_eq!(patch_resp.status, 200);

        let del_resp = vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Delete,
                url: created_loc,
                content_type: String::new(),
                body: Vec::new(),
                if_match: None,
                slug: None,
                link_type: None,
            })
            .unwrap();
        assert_eq!(del_resp.status, 204);

        // Container default ACL inheritance
        let inbox_acl = br#"
            @prefix acl: <http://www.w3.org/ns/auth/acl#> .
            @prefix foaf: <http://xmlns.com/foaf/0.1/> .
            <#pub> a acl:Authorization ;
                acl:agentClass foaf:Agent ;
                acl:default <solid://local-pod/public/> ;
                acl:mode acl:Read .
        "#;
        vault
            .submit_write(SolidWriteRequest {
                method: SolidWriteMethod::Put,
                url: "solid://local-pod/public/.acl".to_string(),
                content_type: "text/turtle".to_string(),
                body: inbox_acl.to_vec(),
                if_match: None,
                slug: None,
                link_type: None,
            })
            .unwrap();
        assert!(
            vault
                .check_wac_access(&SolidAclCheckRequest {
                    resource_url: "solid://local-pod/public/doc.ttl".to_string(),
                    actor_webid: None,
                    mode: SolidAccessMode::Read,
                })
                .unwrap()
        );
    }
}
