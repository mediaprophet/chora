// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room Web Security Policy engine (`WP-7`).
//!
//! Covers CSP Level 3, W3C Trusted Types, COOP/COEP/CORP, WHATWG CORS,
//! Mixed Content / potentially trustworthy URLs, Permissions-Policy, and CHIPS cookies.

#![forbid(unsafe_code)]

pub mod cookies;
pub mod cors;
pub mod csp;
pub mod isolation;
pub mod mixed_content;
pub mod permissions_policy;
pub mod trusted_types;

pub use cookies::{
    CookiePolicyError, CookieProfile, PartitionedCookieManager, ProfileCookieJar, are_same_site,
    registrable_domain, site_key,
};
pub use cors::{
    CorsError, CredentialsMode, FetchMode, check_orb_corb, evaluate_cors_response, has_nosniff,
    is_cors_safelisted_method, is_cors_safelisted_request_header, requires_cors_preflight,
    validate_cors_preflight,
};
pub use csp::{
    CspCheckOutcome, CspDisposition, CspError, CspPolicySet, CspPolicySource, CspReportTarget,
    CspViolationSummary, InlineBehavior, ResourceDestination, SandboxingFlagSet,
    ScriptParserMetadata, map_fetch_destination,
};
use host_capabilities::net_storage::{FetchRequest, SecurityPolicyVerdict};
use host_capabilities::tls_protocols::ProtocolRegistry;
pub use isolation::{
    BrowsingContextGroupAction, CrossOriginEmbedderPolicy, CrossOriginOpenerPolicy,
    CrossOriginResourcePolicy, OriginIsolationPolicy, check_corp_and_coep,
};
pub use mixed_content::{evaluate_mixed_content, is_url_potentially_trustworthy};
pub use permissions_policy::{FeatureAllowlist, PermissionsPolicy, permission_feature_name};
pub use trusted_types::{
    SinkInput, TrustedSink, TrustedTypeKind, TrustedTypesEnforcer, TrustedTypesError,
    TrustedTypesViolation, TrustedValue,
};

/// Document-scoped security context used by `net-http3` to evaluate outgoing fetches.
#[derive(Clone, Debug, Default)]
pub struct DocumentSecurityContext {
    pub origin: String,
    pub csp: CspPolicySet,
    pub isolation: OriginIsolationPolicy,
    pub permissions: PermissionsPolicy,
    pub fetch_mode: Option<FetchMode>,
}

/// Evaluates Mixed Content and CSP3 policy for an outgoing `FetchRequest`.
pub fn evaluate_fetch_security_policy(
    context: &DocumentSecurityContext,
    request: &FetchRequest,
    protocols: &ProtocolRegistry,
) -> SecurityPolicyVerdict {
    let embedder_trustworthy = is_url_potentially_trustworthy(&context.origin, protocols);
    let mixed = evaluate_mixed_content(
        &request.url,
        request.destination,
        embedder_trustworthy,
        protocols,
    );
    if !matches!(mixed, SecurityPolicyVerdict::Allow) {
        return mixed;
    }

    if !context.csp.is_empty() {
        let effective_url = if let Ok(parsed) = url::Url::parse(&request.url) {
            if let Some(handler) = protocols.get(parsed.scheme())
                && handler.is_fetchable()
            {
                // Fetchable custom protocols still pass CSP unless explicitly restricted,
                // while CSP checks still evaluate normally.
                request.url.as_str()
            } else {
                request.url.as_str()
            }
        } else {
            return SecurityPolicyVerdict::Block(format!("invalid URL '{}'", request.url));
        };

        match context.csp.check_request(
            effective_url,
            &context.origin,
            ResourceDestination::Fetch(request.destination),
            None,
            None,
            ScriptParserMetadata::None,
            0,
        ) {
            Ok(outcome) if outcome.is_allowed() => {}
            Ok(outcome) => {
                let directive = outcome
                    .violations
                    .first()
                    .map(|v| v.effective_directive.as_str())
                    .unwrap_or("default-src");
                return SecurityPolicyVerdict::Block(format!(
                    "blocked by Content-Security-Policy directive '{directive}'"
                ));
            }
            Err(err) => return SecurityPolicyVerdict::Block(err.to_string()),
        }
    }

    SecurityPolicyVerdict::Allow
}
