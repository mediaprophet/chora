// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! WebExtensions MV2/MV3 compatibility engine (`ATP-12A-4`).
//!
//! Covers:
//! - MV2/MV3 `manifest.json` parsing and structural validation
//! - Host-permission & origin-glob matching (never granting access to Qualia/Solid schemes)
//! - Partitioned `cookie` (0.18.3) jar & storage per `(extension_id, private_browsing)`
//! - `PeerGuard`-bounded `runtime.sendMessage` / `tabs.sendMessage`
//! - Signed `.qap` extension routing through [`QapExtensionPort`] (`collect != activate` enforced)

use std::collections::BTreeMap;

use browser_abi::ipc::{
    CallerContext, Control, ControlEnvelope, MAX_PAYLOAD_BYTES, MAX_REPLY_BYTES, Nonce, PeerGuard,
    PeerRole, ProtocolError, ReplyError, RouteStamp, Sequence, WireMessage, validate_channel_name,
};
use cookie::Cookie;
use host_capabilities::CapabilityError;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::Url;

use crate::ports::{
    QapExtensionDescriptor, QapExtensionInvokeRequest, QapExtensionInvokeResult, QapExtensionPort,
};

/// Errors emitted by the WebExtensions compatibility engine.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WebExtError {
    #[error("invalid manifest JSON: {0}")]
    InvalidManifest(String),
    #[error("unsupported manifest_version {0} (expected 2 or 3)")]
    UnsupportedManifestVersion(u8),
    #[error("invalid match pattern '{0}'")]
    InvalidMatchPattern(String),
    #[error("unknown extension '{0}'")]
    UnknownExtension(String),
    #[error("host permission denied for extension '{extension_id}' on '{url}'")]
    HostPermissionDenied { extension_id: String, url: String },
    #[error("API permission '{permission}' denied for extension '{extension_id}'")]
    ApiPermissionDenied {
        extension_id: String,
        permission: String,
    },
    #[error("invalid cookie for '{domain}': {reason}")]
    InvalidCookie { domain: String, reason: String },
    #[error("extension storage quota exceeded for '{0}'")]
    StorageQuotaExceeded(String),
    #[error("IPC / PeerGuard error: {0}")]
    Messaging(String),
    #[error("QAP extension '{0}' is quarantined/unactivated or lacks QECP verification")]
    QuarantinedOrUnverified(String),
    #[error("capability error: {0}")]
    Capability(#[from] CapabilityError),
}

impl From<ProtocolError> for WebExtError {
    fn from(value: ProtocolError) -> Self {
        Self::Messaging(value.to_string())
    }
}

/// Content script injection timing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunAt {
    DocumentStart,
    DocumentEnd,
    #[default]
    DocumentIdle,
}

/// MV2/MV3 `content_scripts` manifest entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentScriptSpec {
    pub matches: Vec<String>,
    #[serde(default)]
    pub exclude_matches: Vec<String>,
    #[serde(default)]
    pub js: Vec<String>,
    #[serde(default)]
    pub css: Vec<String>,
    #[serde(default)]
    pub run_at: RunAt,
}

/// MV2 (`scripts`/`page`/`persistent`) or MV3 (`service_worker`/`type`) background definition.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundSpec {
    #[serde(default)]
    pub scripts: Vec<String>,
    #[serde(default)]
    pub page: Option<String>,
    #[serde(default)]
    pub persistent: Option<bool>,
    #[serde(default)]
    pub service_worker: Option<String>,
    #[serde(rename = "type", default)]
    pub module_type: Option<String>,
}

/// MV2 `browser_action` / MV3 `action` toolbar button metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionSpec {
    #[serde(default)]
    pub default_title: Option<String>,
    #[serde(default)]
    pub default_popup: Option<String>,
    #[serde(default)]
    pub default_icon: serde_json::Value,
}

/// Parsed MV2 or MV3 `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionManifest {
    pub manifest_version: u8,
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub host_permissions: Vec<String>,
    #[serde(default)]
    pub content_scripts: Vec<ContentScriptSpec>,
    #[serde(default)]
    pub background: Option<BackgroundSpec>,
    #[serde(default)]
    pub browser_action: Option<ActionSpec>,
    #[serde(default)]
    pub action: Option<ActionSpec>,
}

impl ExtensionManifest {
    /// Parses and validates an MV2 or MV3 `manifest.json`.
    pub fn parse_json(raw: &str) -> Result<Self, WebExtError> {
        let parsed: Self =
            serde_json::from_str(raw).map_err(|e| WebExtError::InvalidManifest(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn validate(&self) -> Result<(), WebExtError> {
        if !matches!(self.manifest_version, 2 | 3) {
            return Err(WebExtError::UnsupportedManifestVersion(
                self.manifest_version,
            ));
        }
        if self.name.trim().is_empty() || self.version.trim().is_empty() {
            return Err(WebExtError::InvalidManifest(
                "name and version must be non-empty".to_string(),
            ));
        }
        if self.manifest_version == 3
            && let Some(bg) = &self.background
            && bg.service_worker.as_deref().unwrap_or("").is_empty()
            && (!bg.scripts.is_empty() || bg.page.is_some())
        {
            return Err(WebExtError::InvalidManifest(
                "MV3 background must declare service_worker".to_string(),
            ));
        }
        for pat in self.effective_host_patterns() {
            MatchPattern::parse(pat)?;
        }
        for cs in &self.content_scripts {
            if cs.matches.is_empty() {
                return Err(WebExtError::InvalidManifest(
                    "content_scripts entry must declare at least one match pattern".to_string(),
                ));
            }
            for pat in &cs.matches {
                MatchPattern::parse(pat)?;
            }
            for pat in &cs.exclude_matches {
                MatchPattern::parse(pat)?;
            }
        }
        Ok(())
    }

    /// Returns API permissions (excluding MV2 host-glob entries).
    pub fn api_permissions(&self) -> Vec<&str> {
        self.permissions
            .iter()
            .filter(|p| !looks_like_match_pattern(p))
            .map(String::as_str)
            .collect()
    }

    /// Returns host-permission globs from `host_permissions` (MV3) and `permissions` (MV2).
    pub fn effective_host_patterns(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.host_permissions.iter().map(String::as_str).collect();
        if self.manifest_version == 2 {
            for p in &self.permissions {
                if looks_like_match_pattern(p) {
                    out.push(p.as_str());
                }
            }
        }
        out
    }

    pub fn effective_action(&self) -> Option<&ActionSpec> {
        match self.manifest_version {
            2 => self.browser_action.as_ref().or(self.action.as_ref()),
            _ => self.action.as_ref().or(self.browser_action.as_ref()),
        }
    }
}

fn looks_like_match_pattern(s: &str) -> bool {
    s == "<all_urls>" || s.contains("://")
}

/// WebExtension URL match pattern (`<all_urls>` or `scheme://host/path`).
///
/// Explicitly restricted to Old-Web schemes (`http`, `https`, or `file`) so extensions
/// can never obtain host permissions on `qualia://`, `solid://`, `webizen://`, `sanctuary://`,
/// `about:`, or `chrome:`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchPattern {
    AllHttpUrls,
    Parts {
        scheme: MatchScheme,
        host: MatchHost,
        path_glob: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchScheme {
    HttpOrHttps,
    Http,
    Https,
    File,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchHost {
    Any,
    SubdomainAndApex(String),
    Exact(String),
}

impl MatchPattern {
    pub fn parse(raw: &str) -> Result<Self, WebExtError> {
        if raw == "<all_urls>" {
            return Ok(Self::AllHttpUrls);
        }
        let (scheme_raw, rest) = raw
            .split_once("://")
            .ok_or_else(|| WebExtError::InvalidMatchPattern(raw.to_string()))?;
        let scheme = match scheme_raw.to_ascii_lowercase().as_str() {
            "*" => MatchScheme::HttpOrHttps,
            "http" => MatchScheme::Http,
            "https" => MatchScheme::Https,
            "file" => MatchScheme::File,
            _ => return Err(WebExtError::InvalidMatchPattern(raw.to_string())),
        };
        let (host_raw, path_raw) = rest
            .split_once('/')
            .ok_or_else(|| WebExtError::InvalidMatchPattern(raw.to_string()))?;
        let host = if matches!(scheme, MatchScheme::File) {
            if host_raw.is_empty() {
                MatchHost::Any
            } else {
                MatchHost::Exact(host_raw.to_ascii_lowercase())
            }
        } else if host_raw == "*" {
            MatchHost::Any
        } else if let Some(suffix) = host_raw.strip_prefix("*.") {
            if suffix.is_empty() || suffix.contains('*') || suffix.contains(':') {
                return Err(WebExtError::InvalidMatchPattern(raw.to_string()));
            }
            MatchHost::SubdomainAndApex(suffix.to_ascii_lowercase())
        } else {
            if host_raw.is_empty() || host_raw.contains('*') || host_raw.contains(':') {
                return Err(WebExtError::InvalidMatchPattern(raw.to_string()));
            }
            MatchHost::Exact(host_raw.to_ascii_lowercase())
        };
        let path_glob = format!("/{path_raw}");
        Ok(Self::Parts {
            scheme,
            host,
            path_glob,
        })
    }

    pub fn matches(&self, url: &Url) -> bool {
        let url_scheme = url.scheme().to_ascii_lowercase();
        if matches!(
            url_scheme.as_str(),
            "qualia" | "webizen" | "sanctuary" | "solid" | "about" | "chrome" | "data" | "blob"
        ) {
            return false;
        }
        match self {
            Self::AllHttpUrls => matches!(url_scheme.as_str(), "http" | "https"),
            Self::Parts {
                scheme,
                host,
                path_glob,
            } => {
                let scheme_ok = match scheme {
                    MatchScheme::HttpOrHttps => matches!(url_scheme.as_str(), "http" | "https"),
                    MatchScheme::Http => url_scheme == "http",
                    MatchScheme::Https => url_scheme == "https",
                    MatchScheme::File => url_scheme == "file",
                };
                if !scheme_ok {
                    return false;
                }
                let url_host = url.host_str().unwrap_or("").to_ascii_lowercase();
                let host_ok = match host {
                    MatchHost::Any => true,
                    MatchHost::SubdomainAndApex(domain) => {
                        url_host == *domain || url_host.ends_with(&format!(".{domain}"))
                    }
                    MatchHost::Exact(exact) => url_host == *exact,
                };
                if !host_ok {
                    return false;
                }
                glob_match(path_glob, url.path())
            }
        }
    }
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Partition key isolating extension cookies & storage per extension and private-browsing flag.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtensionPartitionKey {
    pub extension_id: String,
    pub private_browsing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExtensionStorageArea {
    Local,
    Sync,
    Session,
}

/// Partitioned extension cookie entry backed by `cookie` `0.18.3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredExtensionCookie {
    pub name: String,
    pub value: String,
    pub domain: String,
    pub path: String,
    pub secure: bool,
    pub http_only: bool,
}

/// Cookie jar partitioned by `(extension_id, private_browsing)` using `cookie 0.18.3`.
#[derive(Debug, Default)]
pub struct ExtensionCookieJar {
    buckets:
        BTreeMap<ExtensionPartitionKey, BTreeMap<(String, String, String), StoredExtensionCookie>>,
}

impl ExtensionCookieJar {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_cookie_header(
        &mut self,
        partition: &ExtensionPartitionKey,
        request_url: &Url,
        set_cookie_header: &str,
    ) -> Result<(), WebExtError> {
        let parsed = Cookie::parse(set_cookie_header).map_err(|e| WebExtError::InvalidCookie {
            domain: request_url.host_str().unwrap_or("").to_string(),
            reason: e.to_string(),
        })?;
        let req_host = request_url
            .host_str()
            .ok_or_else(|| WebExtError::InvalidCookie {
                domain: String::new(),
                reason: "URL lacks host".to_string(),
            })?
            .to_ascii_lowercase();
        let domain = parsed
            .domain()
            .unwrap_or(&req_host)
            .trim_start_matches('.')
            .to_ascii_lowercase();
        if !(req_host == domain || req_host.ends_with(&format!(".{domain}"))) {
            return Err(WebExtError::InvalidCookie {
                domain,
                reason: format!("cookie domain does not match request host '{req_host}'"),
            });
        }
        let path = parsed.path().unwrap_or("/").to_string();
        let entry = StoredExtensionCookie {
            name: parsed.name().to_string(),
            value: parsed.value().to_string(),
            domain: domain.clone(),
            path: path.clone(),
            secure: parsed.secure().unwrap_or(false),
            http_only: parsed.http_only().unwrap_or(false),
        };
        self.buckets
            .entry(partition.clone())
            .or_default()
            .insert((domain, path, entry.name.clone()), entry);
        Ok(())
    }

    pub fn cookies_for_url(
        &self,
        partition: &ExtensionPartitionKey,
        url: &Url,
        include_http_only: bool,
    ) -> Vec<StoredExtensionCookie> {
        let Some(bucket) = self.buckets.get(partition) else {
            return Vec::new();
        };
        let Some(host) = url.host_str().map(str::to_ascii_lowercase) else {
            return Vec::new();
        };
        let is_https = url.scheme().eq_ignore_ascii_case("https");
        let path = url.path();
        bucket
            .values()
            .filter(|c| {
                (!c.secure || is_https)
                    && (include_http_only || !c.http_only)
                    && (host == c.domain || host.ends_with(&format!(".{}", c.domain)))
                    && path.starts_with(&c.path)
            })
            .cloned()
            .collect()
    }

    pub fn clear_partition(&mut self, partition: &ExtensionPartitionKey) {
        self.buckets.remove(partition);
    }
}

/// Partitioned key-value storage per `(extension_id, private_browsing, area)` with byte quota.
#[derive(Debug)]
pub struct ExtensionStoragePartition {
    quota_bytes: usize,
    areas: BTreeMap<(ExtensionPartitionKey, ExtensionStorageArea), BTreeMap<String, Vec<u8>>>,
}

impl Default for ExtensionStoragePartition {
    fn default() -> Self {
        Self::new(5 * 1024 * 1024)
    }
}

impl ExtensionStoragePartition {
    pub fn new(quota_bytes: usize) -> Self {
        Self {
            quota_bytes,
            areas: BTreeMap::new(),
        }
    }

    pub fn set_item(
        &mut self,
        partition: &ExtensionPartitionKey,
        area: ExtensionStorageArea,
        key: impl Into<String>,
        value: Vec<u8>,
    ) -> Result<(), WebExtError> {
        let key_str = key.into();
        let map = self.areas.entry((partition.clone(), area)).or_default();
        let existing_total: usize = map
            .iter()
            .filter(|(k, _)| *k != &key_str)
            .map(|(k, v)| k.len() + v.len())
            .sum();
        if existing_total + key_str.len() + value.len() > self.quota_bytes {
            return Err(WebExtError::StorageQuotaExceeded(
                partition.extension_id.clone(),
            ));
        }
        map.insert(key_str, value);
        Ok(())
    }

    pub fn get_item(
        &self,
        partition: &ExtensionPartitionKey,
        area: ExtensionStorageArea,
        key: &str,
    ) -> Option<&[u8]> {
        self.areas
            .get(&(partition.clone(), area))
            .and_then(|m| m.get(key))
            .map(Vec::as_slice)
    }

    pub fn clear_partition(&mut self, partition: &ExtensionPartitionKey) {
        for area in [
            ExtensionStorageArea::Local,
            ExtensionStorageArea::Sync,
            ExtensionStorageArea::Session,
        ] {
            self.areas.remove(&(partition.clone(), area));
        }
    }
}

/// `PeerGuard`-bounded extension messaging channel (`runtime.sendMessage` / `tabs.sendMessage`).
pub struct ExtensionMessageChannel {
    pub extension_id: String,
    pub stamp: RouteStamp,
    parent_guard: PeerGuard,
    worker_guard: PeerGuard,
    parent_seq: Sequence,
    worker_seq: Sequence,
}

impl ExtensionMessageChannel {
    pub fn new(extension_id: impl Into<String>, stamp: RouteStamp) -> Self {
        Self {
            extension_id: extension_id.into(),
            stamp,
            parent_guard: PeerGuard::new(PeerRole::Parent, stamp.session),
            worker_guard: PeerGuard::new(PeerRole::Worker, stamp.session),
            parent_seq: Sequence::default(),
            worker_seq: Sequence::default(),
        }
    }

    /// Content script -> Extension background (`runtime.sendMessage`), verified by `PeerGuard`.
    pub fn send_runtime_message(
        &mut self,
        id: Nonce,
        caller: &CallerContext,
        channel: &str,
        payload: &str,
    ) -> Result<ControlEnvelope, WebExtError> {
        validate_channel_name(channel)
            .map_err(|e| WebExtError::Messaging(e.canonical_message().to_string()))?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(WebExtError::Messaging(
                ReplyError::TooLarge.canonical_message().to_string(),
            ));
        }
        let seq = self.worker_seq.next()?;
        let env = ControlEnvelope {
            stamp: self.stamp,
            sequence: seq,
            message: Control::PageRequest {
                id,
                caller: caller.clone(),
                channel: channel.to_string(),
                payload: payload.to_string(),
            },
        };
        let verified = self.parent_guard.verify(WireMessage::Control(env))?;
        match verified.into_inner() {
            WireMessage::Control(c) => Ok(c),
            _ => Err(WebExtError::Messaging(
                "unexpected wire message".to_string(),
            )),
        }
    }

    /// Extension background -> Tab (`tabs.sendMessage`), verified by `PeerGuard`.
    pub fn send_tab_reply(
        &mut self,
        id: Nonce,
        result: Result<String, ReplyError>,
    ) -> Result<ControlEnvelope, WebExtError> {
        if let Ok(ref body) = result
            && body.len() > MAX_REPLY_BYTES
        {
            return Err(WebExtError::Messaging(
                ReplyError::TooLarge.canonical_message().to_string(),
            ));
        }
        let seq = self.parent_seq.next()?;
        let env = ControlEnvelope {
            stamp: self.stamp,
            sequence: seq,
            message: Control::PageReply { id, result },
        };
        let verified = self.worker_guard.verify(WireMessage::Control(env))?;
        match verified.into_inner() {
            WireMessage::Control(c) => Ok(c),
            _ => Err(WebExtError::Messaging(
                "unexpected wire message".to_string(),
            )),
        }
    }

    pub fn is_closed(&self) -> bool {
        self.parent_guard.is_closed() || self.worker_guard.is_closed()
    }
}

/// Registered extension runtime state managed by [`WebExtEngine`].
#[derive(Debug)]
pub struct InstalledExtension {
    pub extension_id: String,
    pub manifest: ExtensionManifest,
    host_patterns: Vec<MatchPattern>,
}

/// WebExtensions MV2/MV3 compatibility engine unifying manifest parsing, host-permission enforcement,
/// partitioned cookies/storage, `PeerGuard` messaging, and signed `.qap` extension routing.
#[derive(Default)]
pub struct WebExtEngine {
    extensions: BTreeMap<String, InstalledExtension>,
    pub cookies: ExtensionCookieJar,
    pub storage: ExtensionStoragePartition,
}

impl WebExtEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn install_manifest(
        &mut self,
        extension_id: impl Into<String>,
        manifest_json: &str,
    ) -> Result<(), WebExtError> {
        let ext_id = extension_id.into();
        let manifest = ExtensionManifest::parse_json(manifest_json)?;
        let mut host_patterns = Vec::new();
        for pat in manifest.effective_host_patterns() {
            host_patterns.push(MatchPattern::parse(pat)?);
        }
        self.extensions.insert(
            ext_id.clone(),
            InstalledExtension {
                extension_id: ext_id,
                manifest,
                host_patterns,
            },
        );
        Ok(())
    }

    pub fn get(&self, extension_id: &str) -> Option<&InstalledExtension> {
        self.extensions.get(extension_id)
    }

    pub fn has_api_permission(&self, extension_id: &str, perm: &str) -> Result<bool, WebExtError> {
        let ext = self
            .extensions
            .get(extension_id)
            .ok_or_else(|| WebExtError::UnknownExtension(extension_id.to_string()))?;
        Ok(ext.manifest.api_permissions().contains(&perm))
    }

    pub fn has_host_permission(
        &self,
        extension_id: &str,
        url_str: &str,
    ) -> Result<bool, WebExtError> {
        let ext = self
            .extensions
            .get(extension_id)
            .ok_or_else(|| WebExtError::UnknownExtension(extension_id.to_string()))?;
        let parsed = Url::parse(url_str)
            .map_err(|e| WebExtError::InvalidMatchPattern(format!("{url_str}: {e}")))?;
        Ok(ext.host_patterns.iter().any(|p| p.matches(&parsed)))
    }

    pub fn require_host_permission(
        &self,
        extension_id: &str,
        url_str: &str,
    ) -> Result<(), WebExtError> {
        if self.has_host_permission(extension_id, url_str)? {
            Ok(())
        } else {
            Err(WebExtError::HostPermissionDenied {
                extension_id: extension_id.to_string(),
                url: url_str.to_string(),
            })
        }
    }

    pub fn matching_content_scripts<'a>(
        &'a self,
        extension_id: &str,
        url_str: &str,
    ) -> Result<Vec<&'a ContentScriptSpec>, WebExtError> {
        let ext = self
            .extensions
            .get(extension_id)
            .ok_or_else(|| WebExtError::UnknownExtension(extension_id.to_string()))?;
        let parsed = Url::parse(url_str)
            .map_err(|e| WebExtError::InvalidMatchPattern(format!("{url_str}: {e}")))?;
        let mut matched = Vec::new();
        for cs in &ext.manifest.content_scripts {
            let inc = cs
                .matches
                .iter()
                .filter_map(|p| MatchPattern::parse(p).ok())
                .any(|pat| pat.matches(&parsed));
            let exc = cs
                .exclude_matches
                .iter()
                .filter_map(|p| MatchPattern::parse(p).ok())
                .any(|pat| pat.matches(&parsed));
            if inc && !exc {
                matched.push(cs);
            }
        }
        Ok(matched)
    }

    /// Stages a signed `.qap` extension in Sanctuary quarantine (`CollectedUnactivated`).
    pub fn stage_qap_extension(
        &self,
        port: &mut dyn QapExtensionPort,
        qap_id: &str,
        qap_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, WebExtError> {
        Ok(port.stage_qap_extension(qap_id, qap_bytes)?)
    }

    /// Verifies QECP and activates a staged `.qap` extension before routing messages to it.
    pub fn activate_qap_extension(
        &self,
        port: &mut dyn QapExtensionPort,
        qap_id: &str,
        principal_did: &str,
        trusted_pk_bytes: &[u8],
    ) -> Result<QapExtensionDescriptor, WebExtError> {
        Ok(port.activate_qap_extension(qap_id, principal_did, trusted_pk_bytes)?)
    }

    /// Routes an extension message to a `.qap`-backed extension via [`QapExtensionPort`],
    /// enforcing fail-closed `active && qecp_verified` and optional `target_url` host permissions.
    pub fn route_qap_extension_message(
        &self,
        port: &mut dyn QapExtensionPort,
        request: QapExtensionInvokeRequest,
        target_url: Option<&str>,
    ) -> Result<QapExtensionInvokeResult, WebExtError> {
        let desc = port.inspect_extension(&request.qap_id)?;
        if !desc.active || !desc.qecp_verified {
            return Err(WebExtError::QuarantinedOrUnverified(request.qap_id));
        }
        if let Some(url_str) = target_url {
            let parsed = Url::parse(url_str)
                .map_err(|e| WebExtError::InvalidMatchPattern(format!("{url_str}: {e}")))?;
            let allowed = desc
                .host_permissions
                .iter()
                .filter_map(|raw| MatchPattern::parse(raw).ok())
                .any(|pat| pat.matches(&parsed));
            if !allowed {
                return Err(WebExtError::HostPermissionDenied {
                    extension_id: request.qap_id,
                    url: url_str.to_string(),
                });
            }
        }
        Ok(port.route_extension_message(request)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn mv2_and_mv3_manifest_parsing_and_host_glob_enforcement() {
        let mut engine = WebExtEngine::new();
        let mv2_json = r#"{
            "manifest_version": 2,
            "name": "MV2 Helper",
            "version": "1.0.0",
            "permissions": ["storage", "cookies", "https://*.example.org/*"],
            "background": { "scripts": ["bg.js"], "persistent": false },
            "browser_action": { "default_title": "Helper" },
            "content_scripts": [{
                "matches": ["https://*.example.org/*"],
                "exclude_matches": ["https://admin.example.org/*"],
                "js": ["cs.js"],
                "run_at": "document_end"
            }]
        }"#;
        engine.install_manifest("mv2-ext", mv2_json).unwrap();
        assert!(engine.has_api_permission("mv2-ext", "cookies").unwrap());
        assert!(
            engine
                .has_host_permission("mv2-ext", "https://docs.example.org/a")
                .unwrap()
        );
        assert!(
            !engine
                .has_host_permission("mv2-ext", "https://evil.test/")
                .unwrap()
        );
        assert!(
            !engine
                .has_host_permission("mv2-ext", "qualia://poet/canvas")
                .unwrap()
        );
        assert_eq!(
            engine
                .matching_content_scripts("mv2-ext", "https://docs.example.org/p")
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            engine
                .matching_content_scripts("mv2-ext", "https://admin.example.org/p")
                .unwrap()
                .len(),
            0
        );

        let mv3_json = r#"{
            "manifest_version": 3,
            "name": "MV3 Helper",
            "version": "2.0.0",
            "permissions": ["storage"],
            "host_permissions": ["<all_urls>"],
            "background": { "service_worker": "sw.js", "type": "module" },
            "action": { "default_title": "MV3" }
        }"#;
        engine.install_manifest("mv3-ext", mv3_json).unwrap();
        assert!(
            engine
                .has_host_permission("mv3-ext", "https://any.example/page")
                .unwrap()
        );
        // <all_urls> NEVER grants permission on Qualia/Solid/internal schemes
        for protected in [
            "qualia://poet",
            "solid://pod.example/card",
            "webizen://shell",
            "sanctuary://qap",
        ] {
            assert!(
                !engine.has_host_permission("mv3-ext", protected).unwrap(),
                "<all_urls> must deny {protected}"
            );
        }
    }

    #[test]
    fn extension_cookies_and_storage_are_strictly_partitioned() {
        let mut engine = WebExtEngine::new();
        let url = Url::parse("https://app.example/path").unwrap();
        let p_ext1 = ExtensionPartitionKey {
            extension_id: "ext-1".into(),
            private_browsing: false,
        };
        let p_ext1_priv = ExtensionPartitionKey {
            extension_id: "ext-1".into(),
            private_browsing: true,
        };
        let p_ext2 = ExtensionPartitionKey {
            extension_id: "ext-2".into(),
            private_browsing: false,
        };

        engine
            .cookies
            .set_cookie_header(
                &p_ext1,
                &url,
                "sid=abc123; Path=/; Secure; HttpOnly; SameSite=Strict",
            )
            .unwrap();
        assert_eq!(engine.cookies.cookies_for_url(&p_ext1, &url, true).len(), 1);
        assert_eq!(
            engine.cookies.cookies_for_url(&p_ext1, &url, false).len(),
            0
        );
        assert_eq!(
            engine
                .cookies
                .cookies_for_url(&p_ext1_priv, &url, true)
                .len(),
            0
        );
        assert_eq!(engine.cookies.cookies_for_url(&p_ext2, &url, true).len(), 0);

        engine
            .storage
            .set_item(
                &p_ext1,
                ExtensionStorageArea::Local,
                "token",
                b"v1".to_vec(),
            )
            .unwrap();
        assert_eq!(
            engine
                .storage
                .get_item(&p_ext1, ExtensionStorageArea::Local, "token"),
            Some(b"v1".as_slice())
        );
        assert_eq!(
            engine
                .storage
                .get_item(&p_ext2, ExtensionStorageArea::Local, "token"),
            None
        );
    }

    struct FakeQapExtensionPort {
        entries: BTreeMap<String, QapExtensionDescriptor>,
    }

    impl QapExtensionPort for FakeQapExtensionPort {
        fn stage_qap_extension(
            &mut self,
            qap_id: &str,
            _qap_bytes: &[u8],
        ) -> Result<QapExtensionDescriptor, CapabilityError> {
            let desc = QapExtensionDescriptor {
                qap_id: qap_id.to_string(),
                version: "1.0.0".into(),
                host_permissions: vec!["https://allowed.example/*".into()],
                api_permissions: vec!["storage".into()],
                active: false,
                qecp_verified: false,
            };
            self.entries.insert(qap_id.to_string(), desc.clone());
            Ok(desc)
        }

        fn activate_qap_extension(
            &mut self,
            qap_id: &str,
            _principal_did: &str,
            trusted_pk_bytes: &[u8],
        ) -> Result<QapExtensionDescriptor, CapabilityError> {
            if trusted_pk_bytes.is_empty() {
                return Err(CapabilityError::Denied);
            }
            let entry = self
                .entries
                .get_mut(qap_id)
                .ok_or(CapabilityError::Unavailable)?;
            entry.active = true;
            entry.qecp_verified = true;
            Ok(entry.clone())
        }

        fn inspect_extension(
            &self,
            qap_id: &str,
        ) -> Result<QapExtensionDescriptor, CapabilityError> {
            self.entries
                .get(qap_id)
                .cloned()
                .ok_or(CapabilityError::Unavailable)
        }

        fn route_extension_message(
            &mut self,
            request: QapExtensionInvokeRequest,
        ) -> Result<QapExtensionInvokeResult, CapabilityError> {
            Ok(QapExtensionInvokeResult {
                qap_id: request.qap_id,
                response_json: r#"{"ok":true}"#.into(),
                receipt_quins: None,
            })
        }
    }

    #[test]
    fn qap_extension_routing_denies_quarantined_and_enforces_host_permissions() {
        let engine = WebExtEngine::new();
        let mut port = FakeQapExtensionPort {
            entries: BTreeMap::new(),
        };
        let staged = engine
            .stage_qap_extension(&mut port, "ext.qap", b"QAP\0...")
            .unwrap();
        assert!(!staged.active);

        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            navigation_epoch: [2; 16],
            origin: "https://allowed.example".into(),
            private_browsing: false,
        };
        let req = QapExtensionInvokeRequest {
            qap_id: "ext.qap".into(),
            caller: caller.clone(),
            grant: None,
            channel: "ext.ping".into(),
            payload_json: "{}".into(),
        };
        // Quarantined unactivated extension MUST fail closed
        assert!(matches!(
            engine.route_qap_extension_message(
                &mut port,
                req.clone(),
                Some("https://allowed.example/x")
            ),
            Err(WebExtError::QuarantinedOrUnverified(_))
        ));

        // Activate with trusted key
        engine
            .activate_qap_extension(&mut port, "ext.qap", "did:q42:alice", b"trusted-pk")
            .unwrap();
        // Disallowed host denied
        assert!(matches!(
            engine.route_qap_extension_message(
                &mut port,
                req.clone(),
                Some("https://forbidden.example/x")
            ),
            Err(WebExtError::HostPermissionDenied { .. })
        ));
        // Allowed host succeeds
        let res = engine
            .route_qap_extension_message(&mut port, req, Some("https://allowed.example/x"))
            .unwrap();
        assert_eq!(res.response_json, r#"{"ok":true}"#);
    }

    #[test]
    fn peer_guard_extension_message_channel_round_trips_and_rejects_oversized() {
        let stamp = RouteStamp {
            session: [9; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        };
        let mut chan = ExtensionMessageChannel::new("mv3-ext", stamp);
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".into(),
            pipeline: "pipe-1".into(),
            navigation_epoch: [2; 16],
            origin: "https://example.org".into(),
            private_browsing: false,
        };
        let req = chan
            .send_runtime_message([7; 16], &caller, "ext.query", r#"{"hello":"world"}"#)
            .unwrap();
        assert_eq!(req.sequence, 1);
        let rep = chan.send_tab_reply([7; 16], Ok("ok".into())).unwrap();
        assert_eq!(rep.sequence, 1);
        assert!(
            chan.send_runtime_message(
                [8; 16],
                &caller,
                "ext.query",
                &"a".repeat(MAX_PAYLOAD_BYTES + 1)
            )
            .is_err()
        );
    }
}
