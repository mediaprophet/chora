// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! W3C Permissions-Policy structured header allowlist parsing and delegation checks.

use std::collections::BTreeMap;

use host_capabilities::net_storage::PermissionKind;
use serde::{Deserialize, Serialize};
use url::Url;

/// Parsed allowlist for a single Permissions-Policy feature directive.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeatureAllowlist {
    All,
    None,
    Origins {
        allow_self: bool,
        origins: Vec<String>,
    },
}

impl FeatureAllowlist {
    pub fn matches(&self, target_origin: &str, self_origin: &str) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::Origins {
                allow_self,
                origins,
            } => {
                if *allow_self && origins_equal(target_origin, self_origin) {
                    return true;
                }
                origins.iter().any(|o| origins_equal(o, target_origin))
            }
        }
    }
}

/// Parsed `Permissions-Policy` header mapping feature names to allowlists.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsPolicy {
    directives: BTreeMap<String, FeatureAllowlist>,
}

impl PermissionsPolicy {
    pub fn parse(header_value: &str) -> Self {
        let mut directives = BTreeMap::new();
        for item in split_top_level_commas(header_value) {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((raw_feature, raw_allowlist)) = trimmed.split_once('=') else {
                continue;
            };
            let feature = raw_feature.trim().to_ascii_lowercase();
            if feature.is_empty() {
                continue;
            }
            let allowlist = parse_allowlist(raw_allowlist.trim());
            directives.insert(feature, allowlist);
        }
        Self { directives }
    }

    pub fn get(&self, feature_name: &str) -> Option<&FeatureAllowlist> {
        self.directives.get(&feature_name.to_ascii_lowercase())
    }

    /// Evaluates whether `kind` may be delegated to `target_origin` from `document_origin`.
    /// Default policy when absent allows `self` (`*` in top-level / `self` in embedded iframes).
    pub fn is_permission_allowed(
        &self,
        kind: PermissionKind,
        target_origin: &str,
        document_origin: &str,
    ) -> bool {
        let feature = permission_feature_name(kind);
        match self.directives.get(feature) {
            Some(allowlist) => allowlist.matches(target_origin, document_origin),
            None => origins_equal(target_origin, document_origin),
        }
    }
}

/// Maps `PermissionKind` to its canonical `Permissions-Policy` directive token.
pub const fn permission_feature_name(kind: PermissionKind) -> &'static str {
    match kind {
        PermissionKind::Geolocation => "geolocation",
        PermissionKind::Notifications => "notifications",
        PermissionKind::Camera => "camera",
        PermissionKind::Microphone => "microphone",
        PermissionKind::ClipboardRead => "clipboard-read",
        PermissionKind::ClipboardWrite => "clipboard-write",
        PermissionKind::Midi => "midi",
        PermissionKind::WebGpu => "webgpu",
        PermissionKind::WebNn => "webnn",
        PermissionKind::HostMessaging => "host-messaging",
    }
}

fn parse_allowlist(raw: &str) -> FeatureAllowlist {
    if raw == "*" {
        return FeatureAllowlist::All;
    }
    let inner = raw
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(raw)
        .trim();
    if inner.is_empty() {
        return FeatureAllowlist::None;
    }
    let mut allow_self = false;
    let mut origins = Vec::new();
    for token in inner.split_whitespace() {
        if token == "*" {
            return FeatureAllowlist::All;
        }
        if token.eq_ignore_ascii_case("self") {
            allow_self = true;
            continue;
        }
        let unquoted = token
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(token);
        if let Ok(parsed) = Url::parse(unquoted) {
            origins.push(parsed.origin().ascii_serialization());
        }
    }
    FeatureAllowlist::Origins {
        allow_self,
        origins,
    }
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_parens = 0u32;
    let mut in_quotes = false;
    let mut start = 0;
    for (idx, ch) in input.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '(' if !in_quotes => in_parens = in_parens.saturating_add(1),
            ')' if !in_quotes => in_parens = in_parens.saturating_sub(1),
            ',' if !in_quotes && in_parens == 0 => {
                out.push(&input[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(&input[start..]);
    out
}

fn origins_equal(a: &str, b: &str) -> bool {
    let Ok(ua) = Url::parse(a) else {
        return false;
    };
    let Ok(ub) = Url::parse(b) else {
        return false;
    };
    let oa = ua.origin();
    let ob = ub.origin();
    oa.is_tuple() && oa == ob
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_permissions_policy_allowlists_and_enforces_delegation() {
        let policy = PermissionsPolicy::parse(
            r#"camera=(self "https://meet.example"), microphone=(), geolocation=*"#,
        );
        assert!(policy.is_permission_allowed(
            PermissionKind::Camera,
            "https://app.example",
            "https://app.example"
        ));
        assert!(policy.is_permission_allowed(
            PermissionKind::Camera,
            "https://meet.example/embed",
            "https://app.example"
        ));
        assert!(!policy.is_permission_allowed(
            PermissionKind::Camera,
            "https://evil.example",
            "https://app.example"
        ));
        assert!(!policy.is_permission_allowed(
            PermissionKind::Microphone,
            "https://app.example",
            "https://app.example"
        ));
        assert!(policy.is_permission_allowed(
            PermissionKind::Geolocation,
            "https://anywhere.example",
            "https://app.example"
        ));
    }
}
