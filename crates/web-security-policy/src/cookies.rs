// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! CHIPS partitioned cookie jar (`cookie 0.18`, `cookie_store 0.22.1`, `psl 2.1.276`, `publicsuffix 2.3.0`)
//! with strict `public` vs `private_browsing` profile isolation.

use std::collections::BTreeMap;

use cookie::Cookie as RawCookie;
use cookie_store::CookieStore;
use psl::Psl;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::{Host, Url};

/// Cookie errors raised by CHIPS / RFC 6265 enforcement.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CookiePolicyError {
    #[error("invalid URL '{0}': {1}")]
    InvalidUrl(String, String),
    #[error("Partitioned cookie requires the Secure attribute and HTTPS origin")]
    PartitionedRequiresSecure,
    #[error("invalid Set-Cookie header: {0}")]
    InvalidSetCookie(String),
}

/// Computes the eTLD+1 registrable domain via `psl 2.1.276`, or returns `None` for IP literals / public suffixes.
pub fn registrable_domain(host: &str) -> Option<String> {
    let trimmed = host.trim_end_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    let domain = psl::List.domain(trimmed.as_bytes())?;
    std::str::from_utf8(domain.as_bytes())
        .ok()
        .map(str::to_ascii_lowercase)
}

/// Computes the WHATWG/CHIPS site serialization `(scheme, registrable_domain_or_host)` for a URL.
pub fn site_key(url_or_origin: &str) -> Option<String> {
    let parsed = Url::parse(url_or_origin).ok()?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    match parsed.host()? {
        Host::Domain(dom) => {
            let site_host = registrable_domain(dom).unwrap_or_else(|| dom.to_ascii_lowercase());
            Some(format!("{scheme}://{site_host}"))
        }
        Host::Ipv4(ip) => Some(format!("{scheme}://{ip}")),
        Host::Ipv6(ip) => Some(format!("{scheme}://[{ip}]")),
    }
}

/// Returns `true` iff `url_a` and `url_b` are same-site (`scheme` + eTLD+1 via `psl`).
pub fn are_same_site(url_a: &str, url_b: &str) -> bool {
    match (site_key(url_a), site_key(url_b)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Single-profile cookie jar supporting unpartitioned RFC 6265 cookies and CHIPS `Partitioned` cookies.
#[derive(Debug, Default)]
pub struct ProfileCookieJar {
    unpartitioned: CookieStore,
    partitioned: BTreeMap<String, CookieStore>,
}

impl ProfileCookieJar {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores a `Set-Cookie` header for `request_url` within `top_level_site`.
    pub fn store_set_cookie(
        &mut self,
        request_url: &str,
        top_level_site_url: &str,
        set_cookie_header: &str,
    ) -> Result<(), CookiePolicyError> {
        let req_url = Url::parse(request_url)
            .map_err(|e| CookiePolicyError::InvalidUrl(request_url.to_string(), e.to_string()))?;
        let raw = RawCookie::parse(set_cookie_header.to_string())
            .map_err(|e| CookiePolicyError::InvalidSetCookie(e.to_string()))?;

        if raw.partitioned() == Some(true) {
            if raw.secure() != Some(true) || req_url.scheme() != "https" {
                return Err(CookiePolicyError::PartitionedRequiresSecure);
            }
            let partition_key = site_key(top_level_site_url).ok_or_else(|| {
                CookiePolicyError::InvalidUrl(top_level_site_url.to_string(), "missing site".into())
            })?;
            let jar = self.partitioned.entry(partition_key).or_default();
            jar.insert_raw(&raw, &req_url)
                .map_err(|e| CookiePolicyError::InvalidSetCookie(e.to_string()))?;
        } else {
            self.unpartitioned
                .insert_raw(&raw, &req_url)
                .map_err(|e| CookiePolicyError::InvalidSetCookie(e.to_string()))?;
        }
        Ok(())
    }

    /// Returns `(name, value)` cookie pairs visible to `request_url` under `top_level_site_url`.
    pub fn cookies_for_request(
        &self,
        request_url: &str,
        top_level_site_url: &str,
    ) -> Result<Vec<(String, String)>, CookiePolicyError> {
        let req_url = Url::parse(request_url)
            .map_err(|e| CookiePolicyError::InvalidUrl(request_url.to_string(), e.to_string()))?;
        let mut out: Vec<(String, String)> = self
            .unpartitioned
            .get_request_values(&req_url)
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        if req_url.scheme() == "https"
            && let Some(partition_key) = site_key(top_level_site_url)
            && let Some(jar) = self.partitioned.get(&partition_key)
        {
            out.extend(
                jar.get_request_values(&req_url)
                    .map(|(k, v)| (k.to_string(), v.to_string())),
            );
        }
        Ok(out)
    }

    /// Formats a `Cookie:` request header value, if any cookies match.
    pub fn cookie_header_for_request(
        &self,
        request_url: &str,
        top_level_site_url: &str,
    ) -> Result<Option<String>, CookiePolicyError> {
        let pairs = self.cookies_for_request(request_url, top_level_site_url)?;
        if pairs.is_empty() {
            return Ok(None);
        }
        let joined = pairs
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("; ");
        Ok(Some(joined))
    }

    pub fn clear(&mut self) {
        self.unpartitioned.clear();
        self.partitioned.clear();
    }
}

/// Browser-wide CHIPS cookie store strictly isolating `public` and `private_browsing` profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CookieProfile {
    Public,
    Private,
}

#[derive(Debug, Default)]
pub struct PartitionedCookieManager {
    public: ProfileCookieJar,
    private: ProfileCookieJar,
}

impl PartitionedCookieManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn jar(&self, private_browsing: bool) -> &ProfileCookieJar {
        if private_browsing {
            &self.private
        } else {
            &self.public
        }
    }

    pub fn jar_mut(&mut self, private_browsing: bool) -> &mut ProfileCookieJar {
        if private_browsing {
            &mut self.private
        } else {
            &mut self.public
        }
    }

    pub fn clear_private(&mut self) {
        self.private.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_suffix_and_same_site_distinguish_multi_label_suffixes() {
        assert_eq!(
            registrable_domain("cdn.app.example.co.uk").as_deref(),
            Some("example.co.uk")
        );
        assert_eq!(
            registrable_domain("alice.github.io").as_deref(),
            Some("alice.github.io")
        );
        assert!(are_same_site(
            "https://a.example.co.uk/1",
            "https://b.example.co.uk/2"
        ));
        assert!(!are_same_site(
            "https://alice.github.io/1",
            "https://bob.github.io/2"
        ));
        assert!(!are_same_site(
            "http://app.example/1",
            "https://app.example/2"
        ));
    }

    #[test]
    fn chips_partitions_by_top_level_site_and_isolates_private_profile() {
        let mut mgr = PartitionedCookieManager::new();

        // Partitioned cookie without Secure fails closed
        assert!(matches!(
            mgr.jar_mut(false).store_set_cookie(
                "https://embed.example/frame",
                "https://top-a.example",
                "sid=1; Path=/; Partitioned",
            ),
            Err(CookiePolicyError::PartitionedRequiresSecure)
        ));

        // Store partitioned cookie under top-a.example in Public profile
        mgr.jar_mut(false)
            .store_set_cookie(
                "https://embed.example/frame",
                "https://sub.top-a.example/page",
                "sid=alpha; Path=/; Secure; SameSite=None; Partitioned",
            )
            .unwrap();

        // Visible under another subdomain of top-a.example (same top-level site)
        let hdr_a = mgr
            .jar(false)
            .cookie_header_for_request("https://embed.example/api", "https://other.top-a.example")
            .unwrap();
        assert_eq!(hdr_a.as_deref(), Some("sid=alpha"));

        // Invisible under top-b.example (different CHIPS partition)
        let hdr_b = mgr
            .jar(false)
            .cookie_header_for_request("https://embed.example/api", "https://top-b.example")
            .unwrap();
        assert_eq!(hdr_b, None);

        // Invisible in Private profile even under top-a.example
        let hdr_priv = mgr
            .jar(true)
            .cookie_header_for_request("https://embed.example/api", "https://top-a.example")
            .unwrap();
        assert_eq!(hdr_priv, None);

        // Private profile cookie never leaks to Public profile
        mgr.jar_mut(true)
            .store_set_cookie(
                "https://embed.example/frame",
                "https://top-a.example",
                "priv=secret; Path=/; Secure; Partitioned",
            )
            .unwrap();
        assert_eq!(
            mgr.jar(false)
                .cookie_header_for_request("https://embed.example/api", "https://top-a.example")
                .unwrap()
                .as_deref(),
            Some("sid=alpha")
        );
        assert_eq!(
            mgr.jar(true)
                .cookie_header_for_request("https://embed.example/api", "https://top-a.example")
                .unwrap()
                .as_deref(),
            Some("priv=secret")
        );
    }
}
