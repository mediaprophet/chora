// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! W3C Mixed Content Level 2 & Secure Contexts (`is_url_potentially_trustworthy`).

use std::net::IpAddr;

use host_capabilities::net_storage::{FetchDestination, SecurityPolicyVerdict};
use host_capabilities::tls_protocols::ProtocolRegistry;
use url::{Host, Url};

/// W3C Secure Contexts §3.1: determines whether `raw_url` is potentially trustworthy,
/// honoring custom schemes registered in `ProtocolRegistry` where `is_secure()` is `true` (Spec 04 §1.2).
pub fn is_url_potentially_trustworthy(raw_url: &str, protocols: &ProtocolRegistry) -> bool {
    let trimmed = raw_url.trim();
    if trimmed.eq_ignore_ascii_case("about:blank") || trimmed.eq_ignore_ascii_case("about:srcdoc") {
        return true;
    }
    let Ok(url) = Url::parse(trimmed) else {
        return false;
    };
    let scheme = url.scheme();
    if matches!(scheme, "https" | "wss" | "file") {
        return true;
    }
    if matches!(scheme, "blob" | "filesystem") {
        if let Some(inner_start) = trimmed.find(':') {
            return is_url_potentially_trustworthy(&trimmed[inner_start + 1..], protocols);
        }
        return false;
    }
    if let Some(handler) = protocols.get(scheme)
        && handler.is_secure()
    {
        return true;
    }
    if scheme == "http" || scheme == "ws" {
        return is_loopback_host(&url);
    }
    false
}

/// Evaluates W3C Mixed Content Level 2 for a request initiated from a potentially trustworthy context.
pub fn evaluate_mixed_content(
    request_url: &str,
    destination: FetchDestination,
    embedder_is_trustworthy: bool,
    protocols: &ProtocolRegistry,
) -> SecurityPolicyVerdict {
    if !embedder_is_trustworthy {
        return SecurityPolicyVerdict::Allow;
    }
    // Top-level document navigation is not mixed content.
    if destination == FetchDestination::Document {
        return SecurityPolicyVerdict::Allow;
    }
    if is_url_potentially_trustworthy(request_url, protocols) {
        return SecurityPolicyVerdict::Allow;
    }
    let Ok(url) = Url::parse(request_url) else {
        return SecurityPolicyVerdict::Block("invalid URL in mixed content check".to_string());
    };
    if url.scheme() == "data" {
        return SecurityPolicyVerdict::Allow;
    }
    match destination {
        // Optionally-blockable media/image resources upgrade to HTTPS per Mixed Content L2.
        FetchDestination::Image => SecurityPolicyVerdict::UpgradeToHttps,
        FetchDestination::Script
        | FetchDestination::Style
        | FetchDestination::Font
        | FetchDestination::Fetch
        | FetchDestination::Frame
        | FetchDestination::IFrame
        | FetchDestination::Empty => SecurityPolicyVerdict::Block(format!(
            "Mixed Content: blocked insecure '{}' request to '{}'",
            destination_label(destination),
            request_url
        )),
        FetchDestination::Document => SecurityPolicyVerdict::Allow,
    }
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(domain)) => {
            let lower = domain.trim_end_matches('.').to_ascii_lowercase();
            lower == "localhost" || lower.ends_with(".localhost")
        }
        Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
        Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
        None => false,
    }
}

const fn destination_label(destination: FetchDestination) -> &'static str {
    match destination {
        FetchDestination::Document => "document",
        FetchDestination::Frame => "frame",
        FetchDestination::IFrame => "iframe",
        FetchDestination::Script => "script",
        FetchDestination::Style => "style",
        FetchDestination::Image => "image",
        FetchDestination::Font => "font",
        FetchDestination::Fetch => "fetch",
        FetchDestination::Empty => "subresource",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use host_capabilities::CapabilityError;
    use host_capabilities::tls_protocols::{ProtocolHandler, ProtocolResponse};
    use std::sync::Arc;

    struct SecureCustomHandler;
    impl ProtocolHandler for SecureCustomHandler {
        fn load(&self, _url: &str) -> Result<ProtocolResponse, CapabilityError> {
            Err(CapabilityError::NotSupported)
        }
        fn is_fetchable(&self) -> bool {
            true
        }
        fn is_secure(&self) -> bool {
            true
        }
    }

    struct InsecureCustomHandler;
    impl ProtocolHandler for InsecureCustomHandler {
        fn load(&self, _url: &str) -> Result<ProtocolResponse, CapabilityError> {
            Err(CapabilityError::NotSupported)
        }
    }

    #[test]
    fn trustworthy_urls_and_custom_protocol_exemptions() {
        let mut reg = ProtocolRegistry::with_internal_protocols();
        reg.register("qualia", Arc::new(SecureCustomHandler))
            .unwrap();
        reg.register("legacy", Arc::new(InsecureCustomHandler))
            .unwrap();

        assert!(is_url_potentially_trustworthy("https://example.com", &reg));
        assert!(is_url_potentially_trustworthy("wss://example.com/ws", &reg));
        assert!(is_url_potentially_trustworthy(
            "http://localhost:8080/a",
            &reg
        ));
        assert!(is_url_potentially_trustworthy("http://127.0.0.1/a", &reg));
        assert!(is_url_potentially_trustworthy("http://[::1]/a", &reg));
        assert!(is_url_potentially_trustworthy("about:blank", &reg));
        assert!(is_url_potentially_trustworthy("qualia://vault/item", &reg));
        assert!(is_url_potentially_trustworthy(
            "blob:https://example.com/uuid",
            &reg
        ));

        assert!(!is_url_potentially_trustworthy(
            "http://example.com/a",
            &reg
        ));
        assert!(!is_url_potentially_trustworthy("ws://example.com/ws", &reg));
        assert!(!is_url_potentially_trustworthy("legacy://x", &reg));
        assert!(!is_url_potentially_trustworthy(
            "blob:http://example.com/uuid",
            &reg
        ));
    }

    #[test]
    fn mixed_content_blocks_active_upgrades_images_and_exempts_secure_schemes() {
        let mut reg = ProtocolRegistry::with_internal_protocols();
        reg.register("qualia", Arc::new(SecureCustomHandler))
            .unwrap();

        assert!(matches!(
            evaluate_mixed_content(
                "http://cdn.example/app.js",
                FetchDestination::Script,
                true,
                &reg
            ),
            SecurityPolicyVerdict::Block(_)
        ));
        assert_eq!(
            evaluate_mixed_content(
                "http://cdn.example/pic.png",
                FetchDestination::Image,
                true,
                &reg
            ),
            SecurityPolicyVerdict::UpgradeToHttps
        );
        assert_eq!(
            evaluate_mixed_content(
                "qualia://assets/model.10d",
                FetchDestination::Fetch,
                true,
                &reg
            ),
            SecurityPolicyVerdict::Allow
        );
        assert_eq!(
            evaluate_mixed_content(
                "http://example.com/page",
                FetchDestination::Document,
                true,
                &reg
            ),
            SecurityPolicyVerdict::Allow
        );
    }
}
