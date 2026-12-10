// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! W3C Trusted Types policy creation and sink enforcement over `content-security-policy 0.9.0`.

use std::collections::BTreeSet;

use content_security_policy::CheckResult;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::csp::{CspDisposition, CspPolicySet};

/// Trusted Types typed-value brand corresponding to DOM injection sinks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrustedTypeKind {
    Html,
    Script,
    ScriptUrl,
}

/// Branded Trusted Types value produced by an authorized policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedValue {
    kind: TrustedTypeKind,
    policy_name: String,
    value: String,
}

impl TrustedValue {
    pub fn kind(&self) -> TrustedTypeKind {
        self.kind
    }

    pub fn policy_name(&self) -> &str {
        &self.policy_name
    }

    pub fn as_str(&self) -> &str {
        &self.value
    }
}

/// Input passed to an injection sink (`Element.innerHTML`, `HTMLScriptElement.src`, `eval`, etc.).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SinkInput<'a> {
    RawString(&'a str),
    Trusted(&'a TrustedValue),
}

/// Canonical Trusted Types sink descriptor (`sink`, `sink_group`, required brand).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrustedSink {
    ElementInnerHtml,
    ElementOuterHtml,
    DocumentWrite,
    ScriptText,
    ScriptSrc,
    Eval,
    Function,
    LocationHref,
}

impl TrustedSink {
    pub const fn sink_name(self) -> &'static str {
        match self {
            Self::ElementInnerHtml => "Element innerHTML",
            Self::ElementOuterHtml => "Element outerHTML",
            Self::DocumentWrite => "Document write",
            Self::ScriptText => "HTMLScriptElement text",
            Self::ScriptSrc => "HTMLScriptElement src",
            Self::Eval => "eval",
            Self::Function => "Function",
            Self::LocationHref => "Location href",
        }
    }

    pub const fn sink_group(self) -> &'static str {
        "'script'"
    }

    pub const fn expected_type(self) -> TrustedTypeKind {
        match self {
            Self::ElementInnerHtml | Self::ElementOuterHtml | Self::DocumentWrite => {
                TrustedTypeKind::Html
            }
            Self::ScriptText | Self::Eval | Self::Function => TrustedTypeKind::Script,
            Self::ScriptSrc | Self::LocationHref => TrustedTypeKind::ScriptUrl,
        }
    }
}

/// Errors returned by Trusted Types enforcement.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TrustedTypesError {
    #[error("creation of TrustedTypePolicy '{0}' blocked by Content-Security-Policy")]
    PolicyCreationBlocked(String),
    #[error("sink '{sink}' requires {expected:?} under Content-Security-Policy")]
    SinkMismatchBlocked {
        sink: String,
        expected: TrustedTypeKind,
    },
    #[error("default policy rejected or failed to transform input for sink '{0}'")]
    DefaultPolicyFailed(String),
}

/// Violation summary emitted by Trusted Types policy or sink checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedTypesViolation {
    pub directive: String,
    pub disposition: CspDisposition,
    pub sample: String,
}

/// Per-realm Trusted Types enforcement state bound to a `CspPolicySet`.
#[derive(Clone, Debug, Default)]
pub struct TrustedTypesEnforcer {
    created_policies: BTreeSet<String>,
    has_default_policy: bool,
}

impl TrustedTypesEnforcer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks whether creating `policy_name` is allowed by `trusted-types` directives.
    pub fn create_policy(
        &mut self,
        csp: &CspPolicySet,
        policy_name: &str,
    ) -> Result<Vec<TrustedTypesViolation>, TrustedTypesError> {
        let existing: Vec<&str> = self.created_policies.iter().map(String::as_str).collect();
        let (result, violations) = csp
            .inner()
            .is_trusted_type_policy_creation_allowed(policy_name, &existing);
        let mapped = map_violations(violations);
        if result == CheckResult::Blocked {
            return Err(TrustedTypesError::PolicyCreationBlocked(
                policy_name.to_string(),
            ));
        }
        self.created_policies.insert(policy_name.to_string());
        if policy_name == "default" {
            self.has_default_policy = true;
        }
        Ok(mapped)
    }

    /// Produces a branded `TrustedValue` from an already-created policy.
    pub fn mint_value(
        &self,
        policy_name: &str,
        kind: TrustedTypeKind,
        value: impl Into<String>,
    ) -> Result<TrustedValue, TrustedTypesError> {
        if !self.created_policies.contains(policy_name) {
            return Err(TrustedTypesError::PolicyCreationBlocked(
                policy_name.to_string(),
            ));
        }
        Ok(TrustedValue {
            kind,
            policy_name: policy_name.to_string(),
            value: value.into(),
        })
    }

    /// Evaluates whether `sink` accepts `input` under `require-trusted-types-for 'script'`,
    /// invoking `default_transform` if a `"default"` policy is registered and raw string was passed.
    pub fn check_sink<F>(
        &self,
        csp: &CspPolicySet,
        sink: TrustedSink,
        input: SinkInput<'_>,
        default_transform: Option<F>,
    ) -> Result<(String, Vec<TrustedTypesViolation>), TrustedTypesError>
    where
        F: FnOnce(TrustedTypeKind, &str) -> Option<String>,
    {
        let expected = sink.expected_type();
        if let SinkInput::Trusted(val) = input
            && val.kind() == expected
        {
            return Ok((val.as_str().to_string(), Vec::new()));
        }

        let raw = match input {
            SinkInput::RawString(s) => s,
            SinkInput::Trusted(val) => val.as_str(),
        };

        let requires_enforce = csp
            .inner()
            .does_sink_type_require_trusted_types(sink.sink_group(), false);
        let requires_any = csp
            .inner()
            .does_sink_type_require_trusted_types(sink.sink_group(), true);

        if !requires_any {
            return Ok((raw.to_string(), Vec::new()));
        }

        if self.has_default_policy
            && let Some(transform) = default_transform
        {
            if let Some(transformed) = transform(expected, raw) {
                return Ok((transformed, Vec::new()));
            }
            if requires_enforce {
                return Err(TrustedTypesError::DefaultPolicyFailed(
                    sink.sink_name().to_string(),
                ));
            }
        }

        let (result, violations) = csp
            .inner()
            .should_sink_type_mismatch_violation_be_blocked_by_csp(
                sink.sink_name(),
                sink.sink_group(),
                raw,
            );
        let mapped = map_violations(violations);
        if result == CheckResult::Blocked {
            return Err(TrustedTypesError::SinkMismatchBlocked {
                sink: sink.sink_name().to_string(),
                expected,
            });
        }
        Ok((raw.to_string(), mapped))
    }
}

fn map_violations(
    violations: Vec<content_security_policy::Violation>,
) -> Vec<TrustedTypesViolation> {
    violations
        .into_iter()
        .map(|v| TrustedTypesViolation {
            directive: v.directive.name,
            disposition: match v.policy.disposition {
                content_security_policy::PolicyDisposition::Enforce => CspDisposition::Enforce,
                content_security_policy::PolicyDisposition::Report => CspDisposition::ReportOnly,
            },
            sample: match v.resource {
                content_security_policy::ViolationResource::TrustedTypePolicy { sample }
                | content_security_policy::ViolationResource::TrustedTypeSink { sample } => sample,
                _ => String::new(),
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csp::CspPolicySource;

    #[test]
    fn requires_trusted_types_rejects_raw_strings_and_accepts_minted_values() {
        let csp = CspPolicySet::parse(
            "require-trusted-types-for 'script'; trusted-types appPolicy",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        let mut enforcer = TrustedTypesEnforcer::new();

        // Raw string blocked on innerHTML and script.src
        let blocked = enforcer.check_sink::<fn(TrustedTypeKind, &str) -> Option<String>>(
            &csp,
            TrustedSink::ElementInnerHtml,
            SinkInput::RawString("<img src=x onerror=alert(1)>"),
            None,
        );
        assert!(matches!(
            blocked,
            Err(TrustedTypesError::SinkMismatchBlocked {
                expected: TrustedTypeKind::Html,
                ..
            })
        ));

        // Disallowed policy name rejected
        assert!(matches!(
            enforcer.create_policy(&csp, "evilPolicy"),
            Err(TrustedTypesError::PolicyCreationBlocked(_))
        ));

        // Allowed policy succeeds, duplicate fails without 'allow-duplicates'
        assert!(enforcer.create_policy(&csp, "appPolicy").is_ok());
        assert!(matches!(
            enforcer.create_policy(&csp, "appPolicy"),
            Err(TrustedTypesError::PolicyCreationBlocked(_))
        ));

        // Minted TrustedHTML passes innerHTML, fails ScriptSrc
        let html = enforcer
            .mint_value("appPolicy", TrustedTypeKind::Html, "<p>safe</p>")
            .unwrap();
        let ok = enforcer
            .check_sink::<fn(TrustedTypeKind, &str) -> Option<String>>(
                &csp,
                TrustedSink::ElementInnerHtml,
                SinkInput::Trusted(&html),
                None,
            )
            .unwrap();
        assert_eq!(ok.0, "<p>safe</p>");

        let wrong_kind = enforcer.check_sink::<fn(TrustedTypeKind, &str) -> Option<String>>(
            &csp,
            TrustedSink::ScriptSrc,
            SinkInput::Trusted(&html),
            None,
        );
        assert!(matches!(
            wrong_kind,
            Err(TrustedTypesError::SinkMismatchBlocked {
                expected: TrustedTypeKind::ScriptUrl,
                ..
            })
        ));
    }

    #[test]
    fn allow_duplicates_and_default_policy_transform_work() {
        let csp = CspPolicySet::parse(
            "require-trusted-types-for 'script'; trusted-types default dupPolicy 'allow-duplicates'",
            CspPolicySource::Header,
            CspDisposition::Enforce,
        );
        let mut enforcer = TrustedTypesEnforcer::new();
        assert!(enforcer.create_policy(&csp, "dupPolicy").is_ok());
        assert!(enforcer.create_policy(&csp, "dupPolicy").is_ok());
        assert!(enforcer.create_policy(&csp, "default").is_ok());

        let (sanitized, violations) = enforcer
            .check_sink(
                &csp,
                TrustedSink::ElementInnerHtml,
                SinkInput::RawString("<b>ok</b>"),
                Some(|kind, raw: &str| {
                    assert_eq!(kind, TrustedTypeKind::Html);
                    Some(format!("sanitized:{raw}"))
                }),
            )
            .unwrap();
        assert_eq!(sanitized, "sanitized:<b>ok</b>");
        assert!(violations.is_empty());
    }
}
