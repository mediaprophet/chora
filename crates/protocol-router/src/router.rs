// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Dual-Web deterministic scheme, media-type, and artifact classifier & router (`ATP-12A-1`).
//!
//! Enforces strict separation between:
//! - Old-Web (`http`/`https`) -> [`RouteTarget::SandboxedV8Tab`] (or explicit allowlisted [`RouteTarget::CompatHelperTab`])
//! - Human-Centric Qualia Web (`qualia://`, `webizen://`, `sanctuary://`, `.qap`, `.q42`, `.10d`, `.vibe`) -> [`RouteTarget::NativeQualiaViewport`]
//! - Read-Write Solid Web (`solid://`, RDF/LDP discovery) -> [`RouteTarget::SolidResource`]
//!
//! Fail-closed invariant: Qualia/Solid schemes and artifacts NEVER auto-downgrade to `CompatHelperTab`.

use std::collections::BTreeMap;

use browser_abi::ipc::{CallerContext, ExecutionProfile};
use browser_abi::script::ScriptEngineKind;
use host_capabilities::CapabilityError;
use host_capabilities::qualia_bridge::QualiaHostGrant;
use host_capabilities::tls_protocols::{SolidDiscovery, is_rdf_media_type};
use mime::Mime;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::Url;

use crate::ports::{
    DualWebViewportPort, NativeViewportDescriptor, QualiaViewportKind, SolidVaultPort,
    ViewportDispatchRequest,
};

/// Errors emitted by the Dual-Web classifier and router.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RouterError {
    #[error("invalid URL '{0}'")]
    InvalidUrl(String),
    #[error("forbidden scheme or Qualia/Solid artifact '{0}' cannot route to CompatHelperTab")]
    ForbiddenCompatScheme(String),
    #[error("unsupported scheme '{0}'")]
    UnsupportedScheme(String),
    #[error("capability error: {0}")]
    Capability(#[from] CapabilityError),
    #[error("solid client error: {0}")]
    Solid(String),
    #[error("compat helper routing error: {0}")]
    Compat(String),
}

/// Explicit host-approved legacy compatibility override entry.
///
/// Only `http://` and `https://` origins are permitted; Qualia/Solid schemes and
/// `.qap`/`.q42`/`.10d`/`.vibe` artifacts are rejected fail-closed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompatTabOverride {
    pub origin: String,
    pub reason: String,
    pub profile: ExecutionProfile,
}

impl CompatTabOverride {
    pub fn new(origin_url: &str, reason: impl Into<String>) -> Result<Self, RouterError> {
        let parsed = Url::parse(origin_url)
            .map_err(|e| RouterError::InvalidUrl(format!("{origin_url}: {e}")))?;
        let scheme = parsed.scheme().to_ascii_lowercase();
        if !matches!(scheme.as_str(), "http" | "https") {
            return Err(RouterError::ForbiddenCompatScheme(scheme));
        }
        if detect_qualia_viewport_kind(&parsed, None).is_some() {
            return Err(RouterError::ForbiddenCompatScheme(parsed.to_string()));
        }
        let reason_str = reason.into();
        if reason_str.trim().is_empty() {
            return Err(RouterError::Compat(
                "CompatTabOverride requires a non-empty reason".to_string(),
            ));
        }
        Ok(Self {
            origin: parsed.origin().ascii_serialization(),
            reason: reason_str,
            profile: ExecutionProfile::RequireSandbox,
        })
    }
}

/// Host-managed allowlist of legacy `http(s)` origins routed to `CompatHelperTab`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompatAllowlist {
    entries: BTreeMap<String, CompatTabOverride>,
}

impl CompatAllowlist {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allow(&mut self, entry: CompatTabOverride) {
        self.entries.insert(entry.origin.clone(), entry);
    }

    pub fn allow_origin(
        &mut self,
        origin_url: &str,
        reason: impl Into<String>,
    ) -> Result<(), RouterError> {
        let entry = CompatTabOverride::new(origin_url, reason)?;
        self.allow(entry);
        Ok(())
    }

    pub fn remove(&mut self, origin: &str) -> bool {
        self.entries.remove(origin).is_some()
    }

    pub fn match_url(&self, url: &Url) -> Option<&CompatTabOverride> {
        if !matches!(url.scheme(), "http" | "https") {
            return None;
        }
        let origin = url.origin().ascii_serialization();
        self.entries.get(&origin)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Deterministic Dual-Web routing decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteTarget {
    SandboxedV8Tab {
        url: Url,
        engine: ScriptEngineKind,
        profile: ExecutionProfile,
        allows_vibescript_host_namespaces: bool,
    },
    NativeQualiaViewport {
        url: Url,
        kind: QualiaViewportKind,
        engine: ScriptEngineKind,
        allows_vibescript_host_namespaces: bool,
    },
    SolidResource {
        url: Url,
        discovery: Option<SolidDiscovery>,
        use_host_plugged: bool,
    },
    CompatHelperTab {
        url: Url,
        override_rule: CompatTabOverride,
    },
}

/// Recognizes Qualia-native schemes (`qualia`, `webizen`, `sanctuary`), artifact extensions
/// (`.qap`, `.q42`, `.10d`, `.vibe`), and Qualia MIME content types.
pub fn detect_qualia_viewport_kind(
    url: &Url,
    content_type: Option<&str>,
) -> Option<QualiaViewportKind> {
    if let Some(raw_ct) = content_type
        && let Ok(parsed_mime) = raw_ct.trim().parse::<Mime>()
    {
        match parsed_mime.essence_str().to_ascii_lowercase().as_str() {
            "application/vnd.qualia.qap" => return Some(QualiaViewportKind::AetherQap),
            "application/vnd.qualia.q42" => return Some(QualiaViewportKind::Q42Knowledge),
            "application/vnd.qualia.10d" => return Some(QualiaViewportKind::Etalon10dScene),
            "text/x-vibescript" | "application/vnd.qualia.vibe" => {
                return Some(QualiaViewportKind::VibeScriptModule);
            }
            _ => {}
        }
    }

    let path_lower = url.path().to_ascii_lowercase();
    if path_lower.ends_with(".qap") {
        return Some(QualiaViewportKind::AetherQap);
    }
    if path_lower.ends_with(".q42") {
        return Some(QualiaViewportKind::Q42Knowledge);
    }
    if path_lower.ends_with(".10d") {
        return Some(QualiaViewportKind::Etalon10dScene);
    }
    if path_lower.ends_with(".vibe") {
        return Some(QualiaViewportKind::VibeScriptModule);
    }

    if matches!(
        url.scheme().to_ascii_lowercase().as_str(),
        "qualia" | "webizen" | "sanctuary"
    ) {
        return Some(QualiaViewportKind::QualiaSchemeResource);
    }

    None
}

fn has_solid_discovery_signals(disc: &SolidDiscovery) -> bool {
    disc.is_ldp_container()
        || disc.is_rdf_source()
        || disc.acl.is_some()
        || disc.inbox.is_some()
        || disc.storage.is_some()
        || disc.type_index.is_some()
}

/// Classifies a target URL + optional response metadata (`Content-Type`, `Link`) into a [`RouteTarget`].
pub fn classify_target(
    url_str: &str,
    content_type: Option<&str>,
    link_header: Option<&str>,
    compat_overrides: &CompatAllowlist,
    solid_active: bool,
    host_plugged_vault: Option<&dyn SolidVaultPort>,
) -> Result<RouteTarget, RouterError> {
    let parsed =
        Url::parse(url_str).map_err(|e| RouterError::InvalidUrl(format!("{url_str}: {e}")))?;
    let scheme = parsed.scheme().to_ascii_lowercase();

    if matches!(scheme.as_str(), "qualia" | "webizen" | "sanctuary") {
        let kind = detect_qualia_viewport_kind(&parsed, content_type)
            .unwrap_or(QualiaViewportKind::QualiaSchemeResource);
        return Ok(RouteTarget::NativeQualiaViewport {
            url: parsed,
            kind,
            engine: ScriptEngineKind::VibeScript,
            allows_vibescript_host_namespaces: true,
        });
    }

    if scheme == "solid" {
        let discovery = link_header.map(SolidDiscovery::parse_link_header);
        let use_host_plugged = host_plugged_vault
            .is_some_and(|vault| vault.is_host_plugged() && vault.intercepts_uri(parsed.as_str()));
        return Ok(RouteTarget::SolidResource {
            url: parsed,
            discovery,
            use_host_plugged,
        });
    }

    if matches!(scheme.as_str(), "http" | "https") {
        if let Some(kind) = detect_qualia_viewport_kind(&parsed, content_type) {
            return Ok(RouteTarget::NativeQualiaViewport {
                url: parsed,
                kind,
                engine: ScriptEngineKind::VibeScript,
                allows_vibescript_host_namespaces: true,
            });
        }

        if solid_active {
            let discovery = link_header.map(SolidDiscovery::parse_link_header);
            let is_rdf = content_type.is_some_and(is_rdf_media_type);
            let is_solid_link = discovery.as_ref().is_some_and(has_solid_discovery_signals);
            if is_rdf || is_solid_link {
                let use_host_plugged = host_plugged_vault.is_some_and(|vault| {
                    vault.is_host_plugged() && vault.intercepts_uri(parsed.as_str())
                });
                return Ok(RouteTarget::SolidResource {
                    url: parsed,
                    discovery,
                    use_host_plugged,
                });
            }
        }

        if let Some(override_rule) = compat_overrides.match_url(&parsed) {
            return Ok(RouteTarget::CompatHelperTab {
                url: parsed,
                override_rule: override_rule.clone(),
            });
        }

        return Ok(RouteTarget::SandboxedV8Tab {
            url: parsed,
            engine: ScriptEngineKind::V8JavaScript,
            profile: ExecutionProfile::RequireSandbox,
            allows_vibescript_host_namespaces: false,
        });
    }

    if scheme == "file" {
        if let Some(kind) = detect_qualia_viewport_kind(&parsed, content_type) {
            return Ok(RouteTarget::NativeQualiaViewport {
                url: parsed,
                kind,
                engine: ScriptEngineKind::VibeScript,
                allows_vibescript_host_namespaces: true,
            });
        }
        if solid_active && content_type.is_some_and(is_rdf_media_type) {
            let use_host_plugged = host_plugged_vault.is_some_and(|vault| {
                vault.is_host_plugged() && vault.intercepts_uri(parsed.as_str())
            });
            return Ok(RouteTarget::SolidResource {
                url: parsed,
                discovery: link_header.map(SolidDiscovery::parse_link_header),
                use_host_plugged,
            });
        }
    }

    Err(RouterError::UnsupportedScheme(scheme))
}

/// Fail-closed validation before routing any URL to `CompatHelperTab`.
///
/// Rejects any non-HTTP(S) scheme, any Qualia/Solid scheme, and any `.qap`/`.q42`/`.10d`/`.vibe`
/// or RDF artifact with [`RouterError::ForbiddenCompatScheme`].
pub fn validate_compat_target(
    url_str: &str,
    content_type: Option<&str>,
    compat_overrides: &CompatAllowlist,
) -> Result<CompatTabOverride, RouterError> {
    let parsed =
        Url::parse(url_str).map_err(|e| RouterError::InvalidUrl(format!("{url_str}: {e}")))?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https") {
        return Err(RouterError::ForbiddenCompatScheme(scheme));
    }
    if detect_qualia_viewport_kind(&parsed, content_type).is_some() {
        return Err(RouterError::ForbiddenCompatScheme(parsed.to_string()));
    }
    if content_type.is_some_and(is_rdf_media_type) {
        return Err(RouterError::ForbiddenCompatScheme(parsed.to_string()));
    }
    compat_overrides.match_url(&parsed).cloned().ok_or_else(|| {
        RouterError::Compat(format!(
            "origin '{}' is not in host-approved CompatAllowlist",
            parsed.origin().ascii_serialization()
        ))
    })
}

/// High-level Dual-Web router coordinating classification and `DualWebViewportPort` dispatch.
#[derive(Debug)]
pub struct DualWebRouter {
    pub compat_overrides: CompatAllowlist,
    pub solid_active: bool,
}

impl Default for DualWebRouter {
    fn default() -> Self {
        Self {
            compat_overrides: CompatAllowlist::new(),
            solid_active: true,
        }
    }
}

impl DualWebRouter {
    pub fn new(solid_active: bool) -> Self {
        Self {
            compat_overrides: CompatAllowlist::new(),
            solid_active,
        }
    }

    pub fn allow_compat_origin(
        &mut self,
        origin_url: &str,
        reason: impl Into<String>,
    ) -> Result<(), RouterError> {
        self.compat_overrides.allow_origin(origin_url, reason)
    }

    pub fn classify(
        &self,
        url_str: &str,
        content_type: Option<&str>,
        link_header: Option<&str>,
        host_plugged_vault: Option<&dyn SolidVaultPort>,
    ) -> Result<RouteTarget, RouterError> {
        classify_target(
            url_str,
            content_type,
            link_header,
            &self.compat_overrides,
            self.solid_active,
            host_plugged_vault,
        )
    }

    /// Classifies `url_str` and, if it resolves to [`RouteTarget::NativeQualiaViewport`],
    /// dispatches it through `viewport_port`.
    pub fn dispatch_native_viewport(
        &self,
        viewport_port: &mut dyn DualWebViewportPort,
        url_str: &str,
        content_type: Option<&str>,
        caller: CallerContext,
        grant: Option<QualiaHostGrant>,
        payload_bytes: Option<Vec<u8>>,
    ) -> Result<NativeViewportDescriptor, RouterError> {
        let target = self.classify(url_str, content_type, None, None)?;
        match target {
            RouteTarget::NativeQualiaViewport { url, kind, .. } => {
                let req = ViewportDispatchRequest {
                    url: url.into(),
                    kind,
                    media_type: content_type.map(ToString::to_string),
                    caller,
                    grant,
                    payload_bytes,
                };
                Ok(viewport_port.dispatch_viewport(req)?)
            }
            other => Err(RouterError::Compat(format!(
                "target '{url_str}' classified as {other:?}, not NativeQualiaViewport"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{SolidAclCheckRequest, SolidReadRequest, ViewportPayloadKind};
    use host_capabilities::tls_protocols::{ProtocolResponse, SocialWebBackend, SolidWriteRequest};

    struct MockVault {
        plugged: bool,
        intercept_prefix: String,
    }

    impl SocialWebBackend for MockVault {
        fn is_host_plugged(&self) -> bool {
            self.plugged
        }
        fn webid(&self) -> Option<&str> {
            Some("https://alice.example/profile/card#me")
        }
        fn intercepts_writes(&self) -> bool {
            self.plugged
        }
        fn submit_write(
            &mut self,
            _req: SolidWriteRequest,
        ) -> Result<ProtocolResponse, CapabilityError> {
            Err(CapabilityError::NotSupported)
        }
    }

    impl SolidVaultPort for MockVault {
        fn intercepts_uri(&self, url: &str) -> bool {
            url.starts_with(&self.intercept_prefix)
        }
        fn read_resource(
            &self,
            _request: &SolidReadRequest,
        ) -> Result<ProtocolResponse, CapabilityError> {
            Err(CapabilityError::NotSupported)
        }
        fn check_wac_access(
            &self,
            _request: &SolidAclCheckRequest,
        ) -> Result<bool, CapabilityError> {
            Ok(true)
        }
    }

    struct MockViewportPort;
    impl DualWebViewportPort for MockViewportPort {
        fn dispatch_viewport(
            &mut self,
            request: ViewportDispatchRequest,
        ) -> Result<NativeViewportDescriptor, CapabilityError> {
            Ok(NativeViewportDescriptor {
                target_url: request.url.clone(),
                kind: request.kind,
                payload: ViewportPayloadKind::Etalon10dScene {
                    has_holo_0306: true,
                    container_bytes: request.payload_bytes.map_or(0, |b| b.len()),
                    scene_uri: request.url,
                },
                headers: Vec::new(),
            })
        }
    }

    #[test]
    fn classifies_http_and_https_to_sandboxed_v8_without_vibescript_namespaces() {
        let router = DualWebRouter::default();
        let target = router
            .classify("https://example.org/app", Some("text/html"), None, None)
            .unwrap();
        assert!(matches!(
            target,
            RouteTarget::SandboxedV8Tab {
                engine: ScriptEngineKind::V8JavaScript,
                profile: ExecutionProfile::RequireSandbox,
                allows_vibescript_host_namespaces: false,
                ..
            }
        ));
    }

    #[test]
    fn classifies_qualia_schemes_and_artifacts_to_native_viewport_never_downgrading() {
        let mut router = DualWebRouter::default();
        router
            .allow_compat_origin("https://legacy.example", "legacy corporate portal")
            .unwrap();

        for (url, ct, expected_kind) in [
            (
                "qualia://poet/canvas",
                None,
                QualiaViewportKind::QualiaSchemeResource,
            ),
            (
                "webizen://shell/home",
                None,
                QualiaViewportKind::QualiaSchemeResource,
            ),
            (
                "sanctuary://vault/app.qap",
                None,
                QualiaViewportKind::AetherQap,
            ),
            (
                "https://legacy.example/scene.10d",
                None,
                QualiaViewportKind::Etalon10dScene,
            ),
            (
                "https://legacy.example/knowledge.q42",
                None,
                QualiaViewportKind::Q42Knowledge,
            ),
            (
                "https://legacy.example/script.vibe",
                None,
                QualiaViewportKind::VibeScriptModule,
            ),
            (
                "https://legacy.example/blob",
                Some("application/vnd.qualia.qap; version=1"),
                QualiaViewportKind::AetherQap,
            ),
            (
                "file:///C:/models/tree.10d",
                None,
                QualiaViewportKind::Etalon10dScene,
            ),
        ] {
            let target = router.classify(url, ct, None, None).unwrap();
            assert!(
                matches!(
                    target,
                    RouteTarget::NativeQualiaViewport {
                        kind,
                        engine: ScriptEngineKind::VibeScript,
                        allows_vibescript_host_namespaces: true,
                        ..
                    } if kind == expected_kind
                ),
                "unexpected classification for {url}: {target:?}"
            );
        }

        // Plain HTML on allowlisted origin routes to CompatHelperTab
        let compat_target = router
            .classify(
                "https://legacy.example/index.html",
                Some("text/html"),
                None,
                None,
            )
            .unwrap();
        assert!(matches!(compat_target, RouteTarget::CompatHelperTab { .. }));
    }

    #[test]
    fn compat_override_and_validation_reject_non_http_and_qualia_artifacts_fail_closed() {
        let mut allowlist = CompatAllowlist::new();
        for forbidden in [
            "qualia://poet",
            "solid://pod.example/profile",
            "webizen://home",
            "sanctuary://qap/staging/collected",
            "file:///tmp/page.html",
            "about:blank",
            "https://legacy.example/app.qap",
            "https://legacy.example/scene.10d",
        ] {
            assert!(
                matches!(
                    CompatTabOverride::new(forbidden, "bad"),
                    Err(RouterError::ForbiddenCompatScheme(_))
                ),
                "expected ForbiddenCompatScheme for {forbidden}"
            );
            assert!(
                matches!(
                    validate_compat_target(forbidden, None, &allowlist),
                    Err(RouterError::ForbiddenCompatScheme(_))
                ),
                "expected validate_compat_target ForbiddenCompatScheme for {forbidden}"
            );
        }

        allowlist
            .allow_origin("https://legacy.example", "legacy portal")
            .unwrap();
        assert!(matches!(
            validate_compat_target(
                "https://legacy.example/data",
                Some("application/vnd.qualia.q42"),
                &allowlist
            ),
            Err(RouterError::ForbiddenCompatScheme(_))
        ));
        assert!(matches!(
            validate_compat_target(
                "https://legacy.example/ttl",
                Some("text/turtle"),
                &allowlist
            ),
            Err(RouterError::ForbiddenCompatScheme(_))
        ));
        assert!(
            validate_compat_target("https://legacy.example/app", Some("text/html"), &allowlist)
                .is_ok()
        );
    }

    #[test]
    fn classifies_solid_scheme_and_rdf_discovery_with_host_plugged_flag() {
        let router = DualWebRouter::default();
        let vault = MockVault {
            plugged: true,
            intercept_prefix: "solid://local-pod".to_string(),
        };

        let local_solid = router
            .classify("solid://local-pod/notes.ttl", None, None, Some(&vault))
            .unwrap();
        assert!(matches!(
            local_solid,
            RouteTarget::SolidResource {
                use_host_plugged: true,
                ..
            }
        ));

        let remote_rdf = router
            .classify(
                "https://pod.remote.example/profile/card",
                Some("text/turtle; charset=utf-8"),
                Some(r#"<.acl>; rel="acl", <http://www.w3.org/ns/ldp#RDFSource>; rel="type""#),
                Some(&vault),
            )
            .unwrap();
        assert!(matches!(
            remote_rdf,
            RouteTarget::SolidResource {
                use_host_plugged: false,
                discovery: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn dispatches_native_viewport_through_port() {
        let router = DualWebRouter::default();
        let mut port = MockViewportPort;
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: [2; 16],
            origin: "qualia://scene".to_string(),
            private_browsing: false,
        };
        let desc = router
            .dispatch_native_viewport(
                &mut port,
                "qualia://scene/world.10d",
                Some("application/vnd.qualia.10d"),
                caller,
                None,
                Some(vec![1, 2, 3, 4]),
            )
            .unwrap();
        assert_eq!(desc.kind, QualiaViewportKind::Etalon10dScene);
        assert!(matches!(
            desc.payload,
            ViewportPayloadKind::Etalon10dScene {
                has_holo_0306: true,
                container_bytes: 4,
                ..
            }
        ));
    }
}
