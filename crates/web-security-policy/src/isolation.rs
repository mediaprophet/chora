// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Cross-Origin Opener Policy (COOP), Cross-Origin Embedder Policy (COEP),
//! and Cross-Origin Resource Policy (CORP) enforcement.

use serde::{Deserialize, Serialize};
use url::Url;

/// HTML `Cross-Origin-Opener-Policy` values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrossOriginOpenerPolicy {
    #[default]
    UnsafeNone,
    SameOriginAllowPopups,
    SameOrigin,
    NoopenerAllowPopups,
}

impl CrossOriginOpenerPolicy {
    /// Parses the `Cross-Origin-Opener-Policy` header token (ignoring report-to parameters).
    pub fn parse(header_value: &str) -> Self {
        let token = header_value
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match token.as_str() {
            "same-origin" => Self::SameOrigin,
            "same-origin-allow-popups" => Self::SameOriginAllowPopups,
            "noopener-allow-popups" => Self::NoopenerAllowPopups,
            _ => Self::UnsafeNone,
        }
    }
}

/// HTML `Cross-Origin-Embedder-Policy` values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrossOriginEmbedderPolicy {
    #[default]
    UnsafeNone,
    RequireCorp,
    Credentialless,
}

impl CrossOriginEmbedderPolicy {
    /// Parses the `Cross-Origin-Embedder-Policy` header token.
    pub fn parse(header_value: &str) -> Self {
        let token = header_value
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match token.as_str() {
            "require-corp" => Self::RequireCorp,
            "credentialless" => Self::Credentialless,
            _ => Self::UnsafeNone,
        }
    }
}

/// Fetch `Cross-Origin-Resource-Policy` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrossOriginResourcePolicy {
    SameOrigin,
    SameSite,
    CrossOrigin,
}

impl CrossOriginResourcePolicy {
    pub fn parse(header_value: &str) -> Option<Self> {
        let token = header_value.trim().to_ascii_lowercase();
        match token.as_str() {
            "same-origin" => Some(Self::SameOrigin),
            "same-site" => Some(Self::SameSite),
            "cross-origin" => Some(Self::CrossOrigin),
            _ => None,
        }
    }
}

/// Action required on a top-level navigation under COOP comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BrowsingContextGroupAction {
    Reuse,
    SwapBrowsingContextGroup,
}

/// Combined COOP + COEP policy state for a browsing context / document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OriginIsolationPolicy {
    pub coop: CrossOriginOpenerPolicy,
    pub coep: CrossOriginEmbedderPolicy,
}

impl OriginIsolationPolicy {
    /// Returns `true` iff `window.crossOriginIsolated` holds for a trustworthy origin.
    pub const fn is_cross_origin_isolated(self) -> bool {
        matches!(self.coop, CrossOriginOpenerPolicy::SameOrigin)
            && matches!(
                self.coep,
                CrossOriginEmbedderPolicy::RequireCorp | CrossOriginEmbedderPolicy::Credentialless
            )
    }

    /// Evaluates whether navigating from `current_origin` (with `self`) to `target_origin`
    /// (with `target`) requires swapping the browsing context group (severing `window.opener`).
    pub fn evaluate_coop_navigation(
        self,
        current_origin: &str,
        target: Self,
        target_origin: &str,
    ) -> BrowsingContextGroupAction {
        if matches!(target.coop, CrossOriginOpenerPolicy::NoopenerAllowPopups) {
            return BrowsingContextGroupAction::SwapBrowsingContextGroup;
        }
        let same_origin = origins_match(current_origin, target_origin);
        match (self.coop, target.coop) {
            (CrossOriginOpenerPolicy::UnsafeNone, CrossOriginOpenerPolicy::UnsafeNone) => {
                BrowsingContextGroupAction::Reuse
            }
            (
                CrossOriginOpenerPolicy::SameOriginAllowPopups,
                CrossOriginOpenerPolicy::SameOriginAllowPopups,
            ) if same_origin && self.coep == target.coep => BrowsingContextGroupAction::Reuse,
            (CrossOriginOpenerPolicy::SameOrigin, CrossOriginOpenerPolicy::SameOrigin)
                if same_origin && self.coep == target.coep =>
            {
                BrowsingContextGroupAction::Reuse
            }
            _ => BrowsingContextGroupAction::SwapBrowsingContextGroup,
        }
    }
}

/// Evaluates WHATWG Fetch Cross-Origin-Resource-Policy + COEP embedder enforcement.
pub fn check_corp_and_coep(
    embedder_origin: &str,
    resource_origin: &str,
    embedder_coep: CrossOriginEmbedderPolicy,
    resource_corp: Option<CrossOriginResourcePolicy>,
    is_cors_mode: bool,
    response_passed_cors: bool,
) -> Result<(), &'static str> {
    let same_origin = origins_match(embedder_origin, resource_origin);
    let same_site = crate::cookies::are_same_site(embedder_origin, resource_origin);

    // Explicit CORP enforcement applies regardless of COEP.
    if let Some(corp) = resource_corp {
        match corp {
            CrossOriginResourcePolicy::SameOrigin if !same_origin => {
                return Err("blocked by Cross-Origin-Resource-Policy: same-origin");
            }
            CrossOriginResourcePolicy::SameSite if !same_site => {
                return Err("blocked by Cross-Origin-Resource-Policy: same-site");
            }
            CrossOriginResourcePolicy::SameOrigin
            | CrossOriginResourcePolicy::SameSite
            | CrossOriginResourcePolicy::CrossOrigin => {}
        }
    }

    // COEP `require-corp` / `credentialless` gate cross-origin no-cors subresources without CORP.
    if !same_origin && !(is_cors_mode && response_passed_cors) {
        match embedder_coep {
            CrossOriginEmbedderPolicy::UnsafeNone => {}
            CrossOriginEmbedderPolicy::RequireCorp => {
                if !matches!(
                    resource_corp,
                    Some(
                        CrossOriginResourcePolicy::CrossOrigin
                            | CrossOriginResourcePolicy::SameSite
                    )
                ) {
                    return Err(
                        "blocked by COEP require-corp: missing Cross-Origin-Resource-Policy",
                    );
                }
                if matches!(resource_corp, Some(CrossOriginResourcePolicy::SameSite)) && !same_site
                {
                    return Err("blocked by COEP require-corp: resource CORP is same-site");
                }
            }
            CrossOriginEmbedderPolicy::Credentialless => {
                // Credentialless omits credentials on no-cors cross-origin requests; explicit
                // `same-origin` / `same-site` CORP above still blocks when violated.
            }
        }
    }

    Ok(())
}

fn origins_match(a: &str, b: &str) -> bool {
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
    fn coop_and_coep_compute_cross_origin_isolated_and_swaps() {
        let isolated = OriginIsolationPolicy {
            coop: CrossOriginOpenerPolicy::parse("same-origin; report-to=\"default\""),
            coep: CrossOriginEmbedderPolicy::parse("require-corp"),
        };
        assert!(isolated.is_cross_origin_isolated());

        let credentialless = OriginIsolationPolicy {
            coop: CrossOriginOpenerPolicy::SameOrigin,
            coep: CrossOriginEmbedderPolicy::Credentialless,
        };
        assert!(credentialless.is_cross_origin_isolated());

        let non_isolated = OriginIsolationPolicy {
            coop: CrossOriginOpenerPolicy::SameOriginAllowPopups,
            coep: CrossOriginEmbedderPolicy::RequireCorp,
        };
        assert!(!non_isolated.is_cross_origin_isolated());

        assert_eq!(
            isolated.evaluate_coop_navigation(
                "https://app.example",
                isolated,
                "https://app.example/next"
            ),
            BrowsingContextGroupAction::Reuse
        );
        assert_eq!(
            isolated.evaluate_coop_navigation(
                "https://app.example",
                isolated,
                "https://other.example"
            ),
            BrowsingContextGroupAction::SwapBrowsingContextGroup
        );
        assert_eq!(
            isolated.evaluate_coop_navigation(
                "https://app.example",
                OriginIsolationPolicy {
                    coop: CrossOriginOpenerPolicy::SameOrigin,
                    coep: CrossOriginEmbedderPolicy::UnsafeNone,
                },
                "https://app.example"
            ),
            BrowsingContextGroupAction::SwapBrowsingContextGroup
        );
    }

    #[test]
    fn corp_and_coep_block_cross_origin_without_corp_and_enforce_same_origin() {
        assert!(
            check_corp_and_coep(
                "https://app.example",
                "https://cdn.example",
                CrossOriginEmbedderPolicy::RequireCorp,
                None,
                false,
                false,
            )
            .is_err()
        );
        assert!(
            check_corp_and_coep(
                "https://app.example",
                "https://cdn.example",
                CrossOriginEmbedderPolicy::RequireCorp,
                Some(CrossOriginResourcePolicy::CrossOrigin),
                false,
                false,
            )
            .is_ok()
        );
        assert!(
            check_corp_and_coep(
                "https://app.example",
                "https://cdn.example",
                CrossOriginEmbedderPolicy::RequireCorp,
                None,
                true,
                true,
            )
            .is_ok()
        );
        assert!(
            check_corp_and_coep(
                "https://app.example",
                "https://sub.app.example",
                CrossOriginEmbedderPolicy::UnsafeNone,
                Some(CrossOriginResourcePolicy::SameSite),
                false,
                false,
            )
            .is_ok()
        );
        assert!(
            check_corp_and_coep(
                "https://app.example",
                "https://sub.app.example",
                CrossOriginEmbedderPolicy::UnsafeNone,
                Some(CrossOriginResourcePolicy::SameOrigin),
                false,
                false,
            )
            .is_err()
        );
    }
}
