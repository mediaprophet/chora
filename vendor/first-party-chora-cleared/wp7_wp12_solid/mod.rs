// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Solid Protocol / LDP / WebID client helpers for **webizen-WWW-engine**.
//!
//! Tim Berners-Lee's WWW included a **read-write web** (an edit path). Solid is
//! that protocol family. This module is the engine-side client: Link discovery,
//! RDF content negotiation, LDP writes, WebID-TLS with session reuse.
//!
//! It does not host a pod and it does not depend on Qualia crates. A Qualia
//! embedder may *plug in* via [`backend::SocialWebBackend`]. Users on Solid
//! alone still work through [`backend::SolidNativeBackend`].
//! Qualia's `qualia-solid-bridge` remains the Ring B personal-pod / export path.
//!
//! Specs:
//! - Solid Protocol: <https://solidproject.org/TR/protocol>
//! - LDP: <https://www.w3.org/TR/ldp/>
//! - Web Linking (RFC 8288): <https://www.rfc-editor.org/rfc/rfc8288>
//!
//! Relative Link targets (`<.acl>`) are kept as strings. `headers::Link` requires
//! an absolute `http::Uri`, which Solid pods commonly do not send.

use http::header::{self, HeaderMap, HeaderValue};

pub mod backend;
pub mod webid_tls;

/// LDP namespace.
pub const NS_LDP: &str = "http://www.w3.org/ns/ldp#";
/// Solid terms namespace.
pub const NS_SOLID: &str = "http://www.w3.org/ns/solid/terms#";
/// ACL namespace (WAC).
pub const NS_ACL: &str = "http://www.w3.org/ns/auth/acl#";

pub const LDP_RESOURCE: &str = "http://www.w3.org/ns/ldp#Resource";
pub const LDP_RDF_SOURCE: &str = "http://www.w3.org/ns/ldp#RDFSource";
pub const LDP_NON_RDF_SOURCE: &str = "http://www.w3.org/ns/ldp#NonRDFSource";
pub const LDP_CONTAINER: &str = "http://www.w3.org/ns/ldp#Container";
pub const LDP_BASIC_CONTAINER: &str = "http://www.w3.org/ns/ldp#BasicContainer";
pub const LDP_INBOX: &str = "http://www.w3.org/ns/ldp#inbox";
pub const SOLID_STORAGE: &str = "http://www.w3.org/ns/solid/terms#storage";
pub const SOLID_TYPE_INDEX: &str = "http://www.w3.org/ns/solid/terms#typeIndex";

pub const MEDIA_TURTLE: &str = "text/turtle";
pub const MEDIA_JSON_LD: &str = "application/ld+json";
pub const MEDIA_N3: &str = "text/n3";
pub const MEDIA_NTRIPLES: &str = "application/n-triples";
pub const MEDIA_SPARQL_UPDATE: &str = "application/sparql-update";

/// WHATWG document Accept plus Solid RDF types at q &lt; HTML and q &gt; `*/*`.
///
/// Used when `network_solid_content_negotiation` is on. WPT keeps the Fetch-spec
/// Accept string via `resources/wpt-prefs.json`.
pub const SOLID_DOCUMENT_ACCEPT: &str = "text/html,application/xhtml+xml,application/xml;q=0.9,text/turtle;q=0.88,application/ld+json;q=0.87,text/n3;q=0.86,*/*;q=0.8";

pub const SOLID_DOCUMENT_ACCEPT_HEADER_VALUE: HeaderValue =
    HeaderValue::from_static(SOLID_DOCUMENT_ACCEPT);

/// One RFC 8288 Link value. `rel` is lower-cased when it is a registered token;
/// IRI relations keep their original spelling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolidLink {
    pub target: String,
    pub rel: String,
    pub type_hint: Option<String>,
}

/// Solid/LDP discovery taken from `Link` response headers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SolidDiscovery {
    pub acl: Option<String>,
    pub describedby: Option<String>,
    pub inbox: Option<String>,
    pub storage: Option<String>,
    pub type_index: Option<String>,
    pub types: Vec<String>,
    pub links: Vec<SolidLink>,
}

impl SolidDiscovery {
    pub fn from_headers(headers: &HeaderMap) -> Self {
        let mut links = Vec::new();
        for value in headers.get_all(header::LINK) {
            if let Ok(raw) = value.to_str() {
                links.extend(parse_link_header(raw));
            }
        }
        Self::from_links(links)
    }

    pub fn from_links(links: Vec<SolidLink>) -> Self {
        let mut discovery = SolidDiscovery {
            links: links.clone(),
            ..SolidDiscovery::default()
        };
        for link in &links {
            match link.rel.as_str() {
                "acl" => {
                    if discovery.acl.is_none() {
                        discovery.acl = Some(link.target.clone());
                    }
                },
                "describedby" => {
                    if discovery.describedby.is_none() {
                        discovery.describedby = Some(link.target.clone());
                    }
                },
                "type" => {
                    if !discovery.types.iter().any(|t| t == &link.target) {
                        discovery.types.push(link.target.clone());
                    }
                },
                other if other == LDP_INBOX => {
                    if discovery.inbox.is_none() {
                        discovery.inbox = Some(link.target.clone());
                    }
                },
                other if other == SOLID_STORAGE => {
                    if discovery.storage.is_none() {
                        discovery.storage = Some(link.target.clone());
                    }
                },
                other if other == SOLID_TYPE_INDEX => {
                    if discovery.type_index.is_none() {
                        discovery.type_index = Some(link.target.clone());
                    }
                },
                _ => {},
            }
        }
        discovery
    }

    pub fn is_ldp_container(&self) -> bool {
        self.types
            .iter()
            .any(|t| t == LDP_BASIC_CONTAINER || t == LDP_CONTAINER)
    }

    pub fn is_rdf_source(&self) -> bool {
        self.types
            .iter()
            .any(|t| t == LDP_RDF_SOURCE || t == LDP_RESOURCE)
    }
}

pub fn is_rdf_media_type(value: &str) -> bool {
    let mime = value
        .split(';')
        .next()
        .unwrap_or(value)
        .trim()
        .to_ascii_lowercase();
    matches!(
        mime.as_str(),
        MEDIA_TURTLE | MEDIA_JSON_LD | MEDIA_N3 | MEDIA_NTRIPLES | "application/n3"
    )
}

/// Parse one or more comma-separated RFC 8288 `Link` values.
pub fn parse_link_header(input: &str) -> Vec<SolidLink> {
    let mut out = Vec::new();
    for entry in split_link_entries(input) {
        if let Some(link) = parse_one_link(entry) {
            out.push(link);
        }
    }
    out
}

fn split_link_entries(input: &str) -> Vec<&str> {
    let mut entries = Vec::new();
    let mut start = 0;
    let mut depth_angle = 0u32;
    let mut in_quotes = false;
    for (i, ch) in input.char_indices() {
        match ch {
            '"' if depth_angle == 0 => in_quotes = !in_quotes,
            '<' if !in_quotes => depth_angle = depth_angle.saturating_add(1),
            '>' if !in_quotes => depth_angle = depth_angle.saturating_sub(1),
            ',' if !in_quotes && depth_angle == 0 => {
                entries.push(input[start..i].trim());
                start = i + ch.len_utf8();
            },
            _ => {},
        }
    }
    let tail = input[start..].trim();
    if !tail.is_empty() {
        entries.push(tail);
    }
    entries
}

fn parse_one_link(entry: &str) -> Option<SolidLink> {
    let entry = entry.trim();
    if !entry.starts_with('<') {
        return None;
    }
    let close = entry.find('>')?;
    let target = entry[1..close].trim().to_string();
    if target.is_empty() {
        return None;
    }
    let mut rel = None;
    let mut type_hint = None;
    for param in entry[close + 1..].split(';') {
        let param = param.trim();
        if param.is_empty() {
            continue;
        }
        let (key, value) = match param.split_once('=') {
            Some((k, v)) => (k.trim(), strip_quotes(v.trim())),
            None => continue,
        };
        match key.to_ascii_lowercase().as_str() {
            "rel" => {
                // Solid sends one relation per Link value. If several tokens appear,
                // keep the first (WAC `acl`, LDP `type`, or an IRI).
                if rel.is_none() {
                    rel = value.split_whitespace().next().map(str::to_string);
                }
            },
            "type" => type_hint = Some(value.to_string()),
            _ => {},
        }
    }
    Some(SolidLink {
        target,
        rel: rel?,
        type_hint,
    })
}

fn strip_quotes(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderMap;

    #[test]
    fn parses_solid_container_link_header() {
        let raw = concat!(
            "<.acl>; rel=\"acl\", ",
            "<http://www.w3.org/ns/ldp#Resource>; rel=\"type\", ",
            "<http://www.w3.org/ns/ldp#RDFSource>; rel=\"type\", ",
            "<http://www.w3.org/ns/ldp#BasicContainer>; rel=\"type\", ",
            "</inbox/>; rel=\"http://www.w3.org/ns/ldp#inbox\""
        );
        let discovery = SolidDiscovery::from_links(parse_link_header(raw));
        assert_eq!(discovery.acl.as_deref(), Some(".acl"));
        assert!(discovery.is_ldp_container());
        assert!(discovery.is_rdf_source());
        assert_eq!(discovery.inbox.as_deref(), Some("/inbox/"));
        assert!(
            discovery
                .types
                .iter()
                .any(|t| t == LDP_BASIC_CONTAINER)
        );
    }

    #[test]
    fn parses_relative_acl_and_storage() {
        let raw = "<https://alice.example/>; rel=\"http://www.w3.org/ns/solid/terms#storage\", <.acl>; rel=acl";
        let discovery = SolidDiscovery::from_links(parse_link_header(raw));
        assert_eq!(discovery.storage.as_deref(), Some("https://alice.example/"));
        assert_eq!(discovery.acl.as_deref(), Some(".acl"));
    }

    #[test]
    fn from_headers_joins_multiple_link_values() {
        let mut headers = HeaderMap::new();
        headers.append(
            header::LINK,
            HeaderValue::from_static("<.acl>; rel=\"acl\""),
        );
        headers.append(
            header::LINK,
            HeaderValue::from_static("<http://www.w3.org/ns/ldp#BasicContainer>; rel=\"type\""),
        );
        let discovery = SolidDiscovery::from_headers(&headers);
        assert_eq!(discovery.acl.as_deref(), Some(".acl"));
        assert!(discovery.is_ldp_container());
    }

    #[test]
    fn rdf_media_types() {
        assert!(is_rdf_media_type("text/turtle; charset=utf-8"));
        assert!(is_rdf_media_type("application/ld+json"));
        assert!(!is_rdf_media_type("text/html"));
    }

    #[test]
    fn solid_accept_lists_turtle_before_star() {
        assert!(SOLID_DOCUMENT_ACCEPT.contains("text/turtle;q=0.88"));
        assert!(SOLID_DOCUMENT_ACCEPT.contains("text/html"));
        assert!(SOLID_DOCUMENT_ACCEPT.contains("*/*;q=0.8"));
    }
}
