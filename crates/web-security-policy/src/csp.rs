// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Content Security Policy Level 3 adapter wrapping `content-security-policy 0.9.0`.

use std::borrow::Cow;

pub use content_security_policy::sandboxing_directive::SandboxingFlagSet;
use content_security_policy::{
    CheckResult, CspList, Destination, Element, Initiator, NavigationCheckType, Origin,
    ParserMetadata, PolicyDisposition, PolicySource, Request as CspRequest,
    Response as CspResponse, Url, Violation, ViolationResource,
};
use host_capabilities::net_storage::FetchDestination;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised when evaluating CSP inputs.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CspError {
    #[error("invalid URL '{0}': {1}")]
    InvalidUrl(String, String),
    #[error("invalid origin '{0}'")]
    InvalidOrigin(String),
}

/// Source of a CSP policy (HTTP header vs HTML `<meta>` tag).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CspPolicySource {
    Header,
    Meta,
}

impl From<CspPolicySource> for PolicySource {
    fn from(value: CspPolicySource) -> Self {
        match value {
            CspPolicySource::Header => PolicySource::Header,
            CspPolicySource::Meta => PolicySource::Meta,
        }
    }
}

/// Disposition of a CSP policy (`enforce` vs `report-only`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CspDisposition {
    Enforce,
    ReportOnly,
}

impl From<CspDisposition> for PolicyDisposition {
    fn from(value: CspDisposition) -> Self {
        match value {
            CspDisposition::Enforce => PolicyDisposition::Enforce,
            CspDisposition::ReportOnly => PolicyDisposition::Report,
        }
    }
}

/// Inline check kind for CSP evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InlineBehavior {
    Script,
    ScriptAttribute,
    Style,
    StyleAttribute,
    Navigation,
}

impl From<InlineBehavior> for content_security_policy::InlineCheckType {
    fn from(value: InlineBehavior) -> Self {
        match value {
            InlineBehavior::Script => Self::Script,
            InlineBehavior::ScriptAttribute => Self::ScriptAttribute,
            InlineBehavior::Style => Self::Style,
            InlineBehavior::StyleAttribute => Self::StyleAttribute,
            InlineBehavior::Navigation => Self::Navigation,
        }
    }
}

/// Parser insertion metadata for `'strict-dynamic'` evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScriptParserMetadata {
    ParserInserted,
    NotParserInserted,
    #[default]
    None,
}

impl From<ScriptParserMetadata> for ParserMetadata {
    fn from(value: ScriptParserMetadata) -> Self {
        match value {
            ScriptParserMetadata::ParserInserted => ParserMetadata::ParserInserted,
            ScriptParserMetadata::NotParserInserted => ParserMetadata::NotParserInserted,
            ScriptParserMetadata::None => ParserMetadata::None,
        }
    }
}

/// Reporting endpoint parsed from `report-uri` or `report-to`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CspReportTarget {
    ReportUri(String),
    ReportTo(String),
}

/// Summarized CSP violation event suitable for IPC / reporting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CspViolationSummary {
    pub effective_directive: String,
    pub disposition: CspDisposition,
    pub blocked_resource: String,
    pub report_targets: Vec<CspReportTarget>,
}

/// Result of a CSP policy evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CspCheckOutcome {
    pub allowed: bool,
    pub violations: Vec<CspViolationSummary>,
}

impl CspCheckOutcome {
    pub fn is_allowed(&self) -> bool {
        self.allowed
    }
}

/// Maps `FetchDestination` to `content_security_policy::Destination`.
pub fn map_fetch_destination(destination: FetchDestination) -> Destination {
    match destination {
        FetchDestination::Document => Destination::Document,
        FetchDestination::Frame => Destination::Frame,
        FetchDestination::IFrame => Destination::IFrame,
        FetchDestination::Script => Destination::Script,
        FetchDestination::Style => Destination::Style,
        FetchDestination::Image => Destination::Image,
        FetchDestination::Font => Destination::Font,
        FetchDestination::Fetch | FetchDestination::Empty => Destination::None,
    }
}

/// Extended resource destination including `object`, `media`, `manifest`, and `worker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResourceDestination {
    Fetch(FetchDestination),
    Object,
    Media,
    Audio,
    Video,
    Worker,
    SharedWorker,
    Manifest,
}

impl From<ResourceDestination> for Destination {
    fn from(value: ResourceDestination) -> Self {
        match value {
            ResourceDestination::Fetch(d) => map_fetch_destination(d),
            ResourceDestination::Object => Destination::Object,
            ResourceDestination::Media | ResourceDestination::Video => Destination::Video,
            ResourceDestination::Audio => Destination::Audio,
            ResourceDestination::Worker => Destination::Worker,
            ResourceDestination::SharedWorker => Destination::SharedWorker,
            ResourceDestination::Manifest => Destination::Manifest,
        }
    }
}

/// Compiled CSP Level 3 policy list for a document or worker environment.
#[derive(Clone, Debug)]
pub struct CspPolicySet {
    inner: CspList,
}

impl Default for CspPolicySet {
    fn default() -> Self {
        Self {
            inner: CspList(Vec::new()),
        }
    }
}

impl CspPolicySet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse(header_value: &str, source: CspPolicySource, disposition: CspDisposition) -> Self {
        Self {
            inner: CspList::parse(header_value, source.into(), disposition.into()),
        }
    }

    pub fn append_header(
        &mut self,
        header_value: &str,
        source: CspPolicySource,
        disposition: CspDisposition,
    ) {
        self.inner.append(CspList::parse(
            header_value,
            source.into(),
            disposition.into(),
        ));
    }

    pub fn is_empty(&self) -> bool {
        self.inner.0.is_empty()
    }

    pub fn inner(&self) -> &CspList {
        &self.inner
    }

    /// Evaluates whether a fetch request violates any policy in the list.
    #[allow(clippy::too_many_arguments)]
    pub fn check_request(
        &self,
        url: &str,
        origin_url: &str,
        destination: ResourceDestination,
        nonce: Option<&str>,
        integrity_metadata: Option<&str>,
        parser_metadata: ScriptParserMetadata,
        redirect_count: u32,
    ) -> Result<CspCheckOutcome, CspError> {
        let req = build_csp_request(
            url,
            origin_url,
            destination.into(),
            nonce,
            integrity_metadata,
            parser_metadata,
            redirect_count,
        )?;
        let (result, mut violations) = self.inner.should_request_be_blocked(&req);
        violations.extend(self.inner.report_violations_for_request(&req));
        Ok(outcome_from_csp(result, violations))
    }

    /// Evaluates navigation pre-checks (`form-action` / `navigate-to`).
    pub fn check_form_action(
        &self,
        action_url: &str,
        origin_url: &str,
    ) -> Result<CspCheckOutcome, CspError> {
        let mut req = build_csp_request(
            action_url,
            origin_url,
            Destination::Document,
            None,
            None,
            ScriptParserMetadata::None,
            0,
        )?;
        let (result, violations) = self.inner.should_navigation_request_be_blocked(
            &mut req,
            NavigationCheckType::FormSubmission,
            |s| Some(s.to_owned()),
        );
        Ok(outcome_from_csp(result, violations))
    }

    /// Evaluates `frame-ancestors` against parent browsing context URLs/origins.
    pub fn check_frame_ancestors(
        &self,
        response_url: &str,
        self_origin_url: &str,
        ancestor_urls: &[&str],
    ) -> Result<CspCheckOutcome, CspError> {
        let parsed_url = parse_url(response_url)?;
        let self_origin = parse_origin(self_origin_url)?;
        let mut parents = Vec::with_capacity(ancestor_urls.len());
        for ancestor in ancestor_urls {
            parents.push(parse_url(ancestor)?);
        }
        let response = CspResponse {
            url: parsed_url,
            redirect_count: 0,
        };
        let (result, violations) = self
            .inner
            .should_navigation_response_to_navigation_request_be_blocked(
                &response,
                &self_origin,
                &parents,
            );
        Ok(outcome_from_csp(result, violations))
    }

    /// Evaluates `base-uri` for a `<base href="...">` candidate.
    pub fn check_base_uri(
        &self,
        base_url: &str,
        origin_url: &str,
    ) -> Result<CspCheckOutcome, CspError> {
        let base = parse_url(base_url)?;
        let origin = parse_origin(origin_url)?;
        let (result, violations) = self.inner.is_base_allowed_for_document(&base, &origin);
        Ok(outcome_from_csp(result, violations))
    }

    /// Evaluates inline scripts, styles, or event handlers (including nonces and hashes).
    pub fn check_inline(
        &self,
        behavior: InlineBehavior,
        source_code: &str,
        nonce: Option<&str>,
    ) -> CspCheckOutcome {
        let element = Element {
            nonce: nonce.map(Cow::Borrowed),
        };
        let (result, violations) = self.inner.should_elements_inline_type_behavior_be_blocked(
            &element,
            behavior.into(),
            source_code,
        );
        outcome_from_csp(result, violations)
    }

    /// Evaluates `eval()` / `new Function()` against `'unsafe-eval'` and `'unsafe-hashes'`.
    pub fn check_eval(&self, source_code: &str) -> CspCheckOutcome {
        let (result, violations) = self.inner.is_js_evaluation_allowed(source_code);
        outcome_from_csp(result, violations)
    }

    /// Evaluates WebAssembly compilation against `'wasm-unsafe-eval'` / `'unsafe-eval'`.
    pub fn check_wasm_eval(&self) -> CspCheckOutcome {
        let (result, violations) = self.inner.is_wasm_evaluation_allowed();
        outcome_from_csp(result, violations)
    }

    /// Extracts CSP-derived document sandboxing flags from `sandbox` directives.
    pub fn sandbox_flags(&self) -> Option<SandboxingFlagSet> {
        self.inner.get_sandboxing_flag_set_for_document()
    }

    /// Returns all `report-uri` and `report-to` targets configured across policies.
    pub fn report_targets(&self) -> Vec<CspReportTarget> {
        let mut out = Vec::new();
        for policy in &self.inner.0 {
            out.extend(extract_report_targets(policy));
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn build_csp_request(
    url: &str,
    origin_url: &str,
    destination: Destination,
    nonce: Option<&str>,
    integrity_metadata: Option<&str>,
    parser_metadata: ScriptParserMetadata,
    redirect_count: u32,
) -> Result<CspRequest, CspError> {
    let parsed_url = parse_url(url)?;
    let origin = parse_origin(origin_url)?;
    Ok(CspRequest {
        url: parsed_url.clone(),
        current_url: parsed_url,
        origin,
        redirect_count,
        destination,
        initiator: Initiator::None,
        nonce: nonce.unwrap_or_default().to_string(),
        integrity_metadata: integrity_metadata.unwrap_or_default().to_string(),
        parser_metadata: parser_metadata.into(),
    })
}

fn parse_url(raw: &str) -> Result<Url, CspError> {
    Url::parse(raw).map_err(|err| CspError::InvalidUrl(raw.to_string(), err.to_string()))
}

fn parse_origin(raw: &str) -> Result<Origin, CspError> {
    if raw == "null" {
        return Ok(Origin::new_opaque());
    }
    let url = Url::parse(raw).map_err(|_| CspError::InvalidOrigin(raw.to_string()))?;
    Ok(url.origin())
}

fn extract_report_targets(policy: &content_security_policy::Policy) -> Vec<CspReportTarget> {
    let mut targets = Vec::new();
    for directive in &policy.directive_set {
        if directive.name.eq_ignore_ascii_case("report-uri") {
            for val in &directive.value {
                targets.push(CspReportTarget::ReportUri(val.clone()));
            }
        } else if directive.name.eq_ignore_ascii_case("report-to") {
            for val in &directive.value {
                targets.push(CspReportTarget::ReportTo(val.clone()));
            }
        }
    }
    targets
}

fn outcome_from_csp(result: CheckResult, violations: Vec<Violation>) -> CspCheckOutcome {
    let summaries = violations
        .into_iter()
        .map(|v| CspViolationSummary {
            effective_directive: v.directive.name,
            disposition: match v.policy.disposition {
                PolicyDisposition::Enforce => CspDisposition::Enforce,
                PolicyDisposition::Report => CspDisposition::ReportOnly,
            },
            blocked_resource: match v.resource {
                ViolationResource::Url(u) => u.into(),
                ViolationResource::Inline { sample } => {
                    sample.unwrap_or_else(|| "inline".to_string())
                }
                ViolationResource::Eval { sample } => sample.unwrap_or_else(|| "eval".to_string()),
                ViolationResource::WasmEval => "wasm-eval".to_string(),
                ViolationResource::TrustedTypePolicy { sample } => sample,
                ViolationResource::TrustedTypeSink { sample } => sample,
            },
            report_targets: extract_report_targets(&v.policy),
        })
        .collect();
    CspCheckOutcome {
        allowed: result == CheckResult::Allowed,
        violations: summaries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "https://app.example/index.html";
    const ORIGIN: &str = "https://app.example";

    #[test]
    fn blob_urls_do_not_match_self_and_require_explicit_blob_source() {
        let self_only = CspPolicySet::parse(
            "default-src 'self'",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        let res = self_only
            .check_request(
                "blob:https://app.example/1234-5678",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Script),
                None,
                None,
                ScriptParserMetadata::None,
                0,
            )
            .unwrap();
        assert!(!res.is_allowed());

        let with_blob = CspPolicySet::parse(
            "default-src 'self'; script-src 'self' blob:",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        let res_allowed = with_blob
            .check_request(
                "blob:https://app.example/1234-5678",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Script),
                None,
                None,
                ScriptParserMetadata::None,
                0,
            )
            .unwrap();
        assert!(res_allowed.is_allowed());
    }

    #[test]
    fn data_urls_do_not_match_self_or_star() {
        let policy = CspPolicySet::parse(
            "img-src *; style-src 'self'",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        let img = policy
            .check_request(
                "data:image/png;base64,AAAA",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Image),
                None,
                None,
                ScriptParserMetadata::None,
                0,
            )
            .unwrap();
        assert!(!img.is_allowed());

        let style = policy
            .check_request(
                "data:text/css,body{}",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Style),
                None,
                None,
                ScriptParserMetadata::None,
                0,
            )
            .unwrap();
        assert!(!style.is_allowed());
    }

    #[test]
    fn nonce_hash_and_strict_dynamic_directives() {
        let policy = CspPolicySet::parse(
            "script-src 'nonce-secret123' 'strict-dynamic' https://ignored.example",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        assert!(
            policy
                .check_inline(InlineBehavior::Script, "console.log(1)", Some("secret123"))
                .is_allowed()
        );
        assert!(
            !policy
                .check_inline(InlineBehavior::Script, "console.log(1)", Some("wrong"))
                .is_allowed()
        );
        // Under 'strict-dynamic', allowlisted host is ignored for parser-inserted scripts without nonce
        let host_script = policy
            .check_request(
                "https://ignored.example/a.js",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Script),
                None,
                None,
                ScriptParserMetadata::ParserInserted,
                0,
            )
            .unwrap();
        assert!(!host_script.is_allowed());
        // Non-parser-inserted dynamic script is allowed under 'strict-dynamic'
        let dynamic_script = policy
            .check_request(
                "https://cdn.example/dynamic.js",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Script),
                None,
                None,
                ScriptParserMetadata::NotParserInserted,
                0,
            )
            .unwrap();
        assert!(dynamic_script.is_allowed());

        // SHA-256 hash matching for inline script (`console.log(1)`)
        let hash_policy = CspPolicySet::parse(
            "script-src 'sha256-q1M2vT3xW8n0h5mP6+z6/qL0R1o3+cW0C4T7c3b2J3E='",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        assert!(
            !hash_policy
                .check_inline(InlineBehavior::Script, "alert(1)", None)
                .is_allowed()
        );
        let inline_code = "alert(1)";
        let hash_algo = content_security_policy::HashAlgorithm::Sha256;
        let digest = hash_algo.apply(inline_code);
        let exact_hash_policy = CspPolicySet::parse(
            &format!("script-src 'sha256-{digest}'"),
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        assert!(
            exact_hash_policy
                .check_inline(InlineBehavior::Script, inline_code, None)
                .is_allowed()
        );
    }

    #[test]
    fn frame_ancestors_base_uri_form_action_sandbox_and_reports() {
        let policy = CspPolicySet::parse(
            "frame-ancestors 'self' https://parent.example; base-uri 'self'; form-action 'self'; object-src 'none'; media-src https://media.example; font-src https://fonts.example; sandbox allow-scripts; report-uri /csp-report; report-to csp-endpoint",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );

        assert!(
            policy
                .check_frame_ancestors(DOC, ORIGIN, &["https://parent.example/host.html"])
                .unwrap()
                .is_allowed()
        );
        assert!(
            !policy
                .check_frame_ancestors(DOC, ORIGIN, &["https://evil.example/frame.html"])
                .unwrap()
                .is_allowed()
        );

        assert!(
            policy
                .check_base_uri("https://app.example/sub/", ORIGIN)
                .unwrap()
                .is_allowed()
        );
        assert!(
            !policy
                .check_base_uri("https://evil.example/", ORIGIN)
                .unwrap()
                .is_allowed()
        );

        assert!(
            policy
                .check_form_action("https://app.example/submit", ORIGIN)
                .unwrap()
                .is_allowed()
        );
        assert!(
            !policy
                .check_form_action("https://evil.example/steal", ORIGIN)
                .unwrap()
                .is_allowed()
        );

        assert!(
            !policy
                .check_request(
                    "https://app.example/plugin.swf",
                    ORIGIN,
                    ResourceDestination::Object,
                    None,
                    None,
                    ScriptParserMetadata::None,
                    0,
                )
                .unwrap()
                .is_allowed()
        );
        assert!(
            policy
                .check_request(
                    "https://media.example/video.webm",
                    ORIGIN,
                    ResourceDestination::Video,
                    None,
                    None,
                    ScriptParserMetadata::None,
                    0,
                )
                .unwrap()
                .is_allowed()
        );
        assert!(
            policy
                .check_request(
                    "https://fonts.example/inter.woff2",
                    ORIGIN,
                    ResourceDestination::Fetch(FetchDestination::Font),
                    None,
                    None,
                    ScriptParserMetadata::None,
                    0,
                )
                .unwrap()
                .is_allowed()
        );

        assert!(policy.sandbox_flags().is_some());
        assert_eq!(
            policy.report_targets(),
            vec![
                CspReportTarget::ReportUri("/csp-report".to_string()),
                CspReportTarget::ReportTo("csp-endpoint".to_string()),
            ]
        );
    }

    #[test]
    fn report_only_emits_violations_without_blocking() {
        let policy = CspPolicySet::parse(
            "script-src 'self'; report-uri /report",
            CspPolicySource::Header,
            CspDisposition::ReportOnly,
        );
        let res = policy
            .check_request(
                "https://cdn.example/app.js",
                ORIGIN,
                ResourceDestination::Fetch(FetchDestination::Script),
                None,
                None,
                ScriptParserMetadata::None,
                0,
            )
            .unwrap();
        assert!(res.is_allowed());
        assert_eq!(res.violations.len(), 1);
        assert_eq!(res.violations[0].disposition, CspDisposition::ReportOnly);
        assert_eq!(res.violations[0].effective_directive, "script-src-elem");
    }
}
