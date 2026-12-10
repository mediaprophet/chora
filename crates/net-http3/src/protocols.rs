// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Custom protocol dispatch (`SyncClosureProtocolHandler`) and HTML
//! `registerProtocolHandler` substitution (`register_page_content_handler`, Spec 04 §1).

use std::collections::BTreeMap;
use std::sync::Arc;

use host_capabilities::CapabilityError;
use host_capabilities::tls_protocols::{ProtocolHandler, ProtocolResponse};
use thiserror::Error;
use url::Url;

type SyncHandlerFn = dyn Fn(&str) -> Result<(u16, String, Vec<u8>), CapabilityError> + Send + Sync;

/// Thread-safe synchronous closure adapter implementing `ProtocolHandler` (Spec 04 §1.3).
///
/// Defaults: `fetchable = true`, `secure = true`.
pub struct SyncClosureProtocolHandler {
    callback: Arc<SyncHandlerFn>,
    fetchable: bool,
    secure: bool,
}

impl SyncClosureProtocolHandler {
    pub fn new<F>(callback: F) -> Self
    where
        F: Fn(&str) -> Result<(u16, String, Vec<u8>), CapabilityError> + Send + Sync + 'static,
    {
        Self {
            callback: Arc::new(callback),
            fetchable: true,
            secure: true,
        }
    }

    pub fn with_fetchable(mut self, fetchable: bool) -> Self {
        self.fetchable = fetchable;
        self
    }

    pub fn with_secure(mut self, secure: bool) -> Self {
        self.secure = secure;
        self
    }
}

impl ProtocolHandler for SyncClosureProtocolHandler {
    fn load(&self, url: &str) -> Result<ProtocolResponse, CapabilityError> {
        let (status, content_type, body) = (self.callback)(url)?;
        Ok(ProtocolResponse {
            status,
            content_type,
            headers: Vec::new(),
            body,
        })
    }

    fn is_fetchable(&self) -> bool {
        self.fetchable
    }

    fn is_secure(&self) -> bool {
        self.secure
    }
}

/// Errors emitted during `registerProtocolHandler` template substitution (Spec 04 §1.4).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ProtocolSubstitutionError {
    #[error("no page content handler registered for scheme '{0}'")]
    UnregisteredScheme(String),
    #[error("protocol handler template must be http/https and contain '%s': {0}")]
    InvalidTemplate(String),
    #[error("protocol handler substitution failed: {0}")]
    ProtocolHandlerSubstitutionError(String),
}

/// Registry of web-page `registerProtocolHandler` templates keyed by normalized scheme.
#[derive(Clone, Debug, Default)]
pub struct PageContentHandlerRegistry {
    templates: BTreeMap<String, String>,
}

impl PageContentHandlerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a `scheme` -> `template_url` mapping (e.g., `"web+solid"` -> `"https://pod.example/open?target=%s"`).
    pub fn register_page_content_handler(
        &mut self,
        scheme: &str,
        template_url: &str,
    ) -> Result<(), ProtocolSubstitutionError> {
        let normalized = scheme.trim().to_ascii_lowercase();
        if normalized.is_empty() || !template_url.contains("%s") {
            return Err(ProtocolSubstitutionError::InvalidTemplate(
                template_url.to_string(),
            ));
        }
        let probe = template_url.replacen("%s", "probe", 1);
        let parsed = Url::parse(&probe)
            .map_err(|e| ProtocolSubstitutionError::InvalidTemplate(e.to_string()))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(ProtocolSubstitutionError::InvalidTemplate(
                template_url.to_string(),
            ));
        }
        self.templates.insert(normalized, template_url.to_string());
        Ok(())
    }

    /// Substitutes `input_url` into a registered page content handler template (Spec 04 §1.4):
    /// 1. Verify input URL scheme matches registered handler.
    /// 2. Strip `username` and `password` from input URL.
    /// 3. Extract URL string after `scheme:`, substitute first `%s`.
    /// 4. Parse resulting URL; fail with `ProtocolHandlerSubstitutionError` if invalid.
    /// 5. Assert substituted scheme is `http` or `https`.
    pub fn resolve(&self, input_url: &str) -> Result<String, ProtocolSubstitutionError> {
        let mut parsed = Url::parse(input_url).map_err(|e| {
            ProtocolSubstitutionError::ProtocolHandlerSubstitutionError(e.to_string())
        })?;
        let scheme = parsed.scheme().to_ascii_lowercase();
        let template = self
            .templates
            .get(&scheme)
            .ok_or_else(|| ProtocolSubstitutionError::UnregisteredScheme(scheme.clone()))?;

        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        let serialized = parsed.as_str();
        let after_colon = serialized
            .split_once(':')
            .map(|(_, rest)| rest)
            .ok_or_else(|| {
                ProtocolSubstitutionError::ProtocolHandlerSubstitutionError(
                    "missing scheme separator".to_string(),
                )
            })?;

        let substituted = template.replacen("%s", after_colon, 1);
        let target = Url::parse(&substituted).map_err(|e| {
            ProtocolSubstitutionError::ProtocolHandlerSubstitutionError(e.to_string())
        })?;
        if !matches!(target.scheme(), "http" | "https") {
            return Err(ProtocolSubstitutionError::ProtocolHandlerSubstitutionError(
                format!(
                    "substituted scheme '{}' must be http or https",
                    target.scheme()
                ),
            ));
        }
        Ok(target.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use host_capabilities::tls_protocols::ProtocolRegistry;
    use web_security_policy::is_url_potentially_trustworthy;

    #[test]
    fn custom_protocol_qualia_exposes_fetchable_and_secure_exemptions() {
        let mut reg = ProtocolRegistry::with_internal_protocols();
        let handler = Arc::new(SyncClosureProtocolHandler::new(|url| {
            Ok((200, "text/turtle".to_string(), url.as_bytes().to_vec()))
        }));
        reg.register("qualia", handler).unwrap();

        let h = reg.get("qualia").unwrap();
        assert!(h.is_fetchable());
        assert!(h.is_secure());
        assert!(is_url_potentially_trustworthy("qualia://vault/item", &reg));
        let resp = h.load("qualia://vault/item").unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.content_type, "text/turtle");
        assert_eq!(resp.body, b"qualia://vault/item");
    }

    #[test]
    fn page_content_handler_strips_credentials_and_substitutes_http_or_https() {
        let mut handlers = PageContentHandlerRegistry::new();
        handlers
            .register_page_content_handler("web+solid", "https://viewer.example/open?iri=%s")
            .unwrap();

        let resolved = handlers
            .resolve("web+solid://alice:s3cr3t@pod.example/profile/card#me")
            .unwrap();
        assert_eq!(
            resolved,
            "https://viewer.example/open?iri=//pod.example/profile/card#me"
        );
        assert!(!resolved.contains("alice"));
        assert!(!resolved.contains("s3cr3t"));

        assert!(matches!(
            handlers.resolve("unknown://foo"),
            Err(ProtocolSubstitutionError::UnregisteredScheme(_))
        ));
    }
}
