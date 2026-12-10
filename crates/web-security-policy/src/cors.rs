// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! WHATWG Fetch CORS checks, preflight validation, `ResponseTainting`, `nosniff`, and ORB/CORB.

use host_capabilities::net_storage::ResponseTainting;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::Url;

/// WHATWG Fetch request mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FetchMode {
    SameOrigin,
    Cors,
    NoCors,
    Navigate,
}

/// WHATWG Fetch credentials mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CredentialsMode {
    Omit,
    SameOrigin,
    Include,
}

/// Errors emitted by WHATWG Fetch CORS or ORB/CORB enforcement.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CorsError {
    #[error("cross-origin request forbidden in same-origin mode")]
    SameOriginViolation,
    #[error("missing or mismatched Access-Control-Allow-Origin header")]
    MissingAllowOrigin,
    #[error("Access-Control-Allow-Origin wildcard not allowed with credentials")]
    WildcardWithCredentials,
    #[error("Access-Control-Allow-Credentials must be 'true'")]
    MissingAllowCredentials,
    #[error("method '{0}' not allowed by Access-Control-Allow-Methods")]
    MethodNotAllowed(String),
    #[error("header '{0}' not allowed by Access-Control-Allow-Headers")]
    HeaderNotAllowed(String),
    #[error("invalid CORS origin '{0}'")]
    InvalidOrigin(String),
    #[error("opaque response blocked by ORB/CORB")]
    BlockedByOrb,
}

/// Returns `true` if `method` is a CORS-safelisted method (`GET`, `HEAD`, `POST`).
pub fn is_cors_safelisted_method(method: &str) -> bool {
    matches!(
        method.trim().to_ascii_uppercase().as_str(),
        "GET" | "HEAD" | "POST"
    )
}

/// Returns `true` if `(name, value)` is a CORS-safelisted request header.
pub fn is_cors_safelisted_request_header(name: &str, value: &str) -> bool {
    if value.len() > 128 {
        return false;
    }
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "accept" | "accept-language" | "content-language" => !value.bytes().any(|b| {
            b < 0x20 && b != b'\t'
                || matches!(
                    b,
                    b'"' | b'('
                        | b')'
                        | b':'
                        | b'<'
                        | b'>'
                        | b'?'
                        | b'@'
                        | b'['
                        | b'\\'
                        | b']'
                        | b'{'
                        | b'}'
                        | 0x7f
                )
        }),
        "content-type" => {
            let base = value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            matches!(
                base.as_str(),
                "application/x-www-form-urlencoded" | "multipart/form-data" | "text/plain"
            )
        }
        "range" => {
            value.starts_with("bytes=")
                && value[6..].bytes().all(|b| b.is_ascii_digit() || b == b'-')
        }
        _ => false,
    }
}

/// Returns `true` when a cross-origin CORS fetch requires an `OPTIONS` preflight.
pub fn requires_cors_preflight(method: &str, headers: &[(String, String)]) -> bool {
    if !is_cors_safelisted_method(method) {
        return true;
    }
    headers
        .iter()
        .any(|(name, value)| !is_cors_safelisted_request_header(name, value))
}

/// Validates a CORS preflight `OPTIONS` response.
pub fn validate_cors_preflight(
    request_origin: &str,
    request_method: &str,
    unsafe_request_headers: &[String],
    credentials: CredentialsMode,
    preflight_status: u16,
    response_headers: &[(String, String)],
) -> Result<(), CorsError> {
    if !(200..300).contains(&preflight_status) {
        return Err(CorsError::MissingAllowOrigin);
    }
    check_cors_headers(request_origin, credentials, response_headers)?;

    let req_method_upper = request_method.trim().to_ascii_uppercase();
    if !is_cors_safelisted_method(&req_method_upper) {
        let allowed_methods = header_values_csv(response_headers, "access-control-allow-methods");
        let wildcard_allowed =
            credentials != CredentialsMode::Include && allowed_methods.iter().any(|m| m == "*");
        if !wildcard_allowed
            && !allowed_methods
                .iter()
                .any(|m| m.eq_ignore_ascii_case(&req_method_upper))
        {
            return Err(CorsError::MethodNotAllowed(req_method_upper));
        }
    }

    if !unsafe_request_headers.is_empty() {
        let allowed_headers = header_values_csv(response_headers, "access-control-allow-headers");
        let wildcard_headers =
            credentials != CredentialsMode::Include && allowed_headers.iter().any(|h| h == "*");
        for hdr in unsafe_request_headers {
            let lower = hdr.trim().to_ascii_lowercase();
            let auth_explicit = lower == "authorization";
            let ok = if auth_explicit {
                allowed_headers
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case("authorization"))
            } else {
                wildcard_headers
                    || allowed_headers
                        .iter()
                        .any(|h| h.eq_ignore_ascii_case(&lower))
            };
            if !ok {
                return Err(CorsError::HeaderNotAllowed(lower));
            }
        }
    }

    Ok(())
}

/// Evaluates WHATWG Fetch CORS and assigns `ResponseTainting`.
pub fn evaluate_cors_response(
    request_origin: &str,
    target_url: &str,
    mode: FetchMode,
    credentials: CredentialsMode,
    response_headers: &[(String, String)],
) -> Result<ResponseTainting, CorsError> {
    let same_origin = is_same_origin(request_origin, target_url)?;
    if same_origin {
        return Ok(ResponseTainting::Basic);
    }
    match mode {
        FetchMode::SameOrigin => Err(CorsError::SameOriginViolation),
        FetchMode::NoCors => Ok(ResponseTainting::Opaque),
        FetchMode::Navigate => Ok(ResponseTainting::Basic),
        FetchMode::Cors => {
            check_cors_headers(request_origin, credentials, response_headers)?;
            Ok(ResponseTainting::Cors)
        }
    }
}

/// Returns `true` if `X-Content-Type-Options: nosniff` is present.
pub fn has_nosniff(response_headers: &[(String, String)]) -> bool {
    response_headers.iter().any(|(name, val)| {
        name.eq_ignore_ascii_case("x-content-type-options")
            && val.trim().eq_ignore_ascii_case("nosniff")
    })
}

/// Cross-Origin Read Blocking / Opaque Response Blocking (`ORB`/`CORB`) for `Opaque` responses.
pub fn check_orb_corb(
    tainting: ResponseTainting,
    response_headers: &[(String, String)],
    body_prefix: &[u8],
) -> Result<(), CorsError> {
    if tainting != ResponseTainting::Opaque {
        return Ok(());
    }
    let nosniff = has_nosniff(response_headers);
    let content_type = response_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| {
            v.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        });

    let Some(mime) = content_type else {
        return Ok(());
    };
    let is_protected = mime == "text/html"
        || mime == "application/json"
        || mime == "text/json"
        || mime.ends_with("+json")
        || mime == "text/xml"
        || mime == "application/xml"
        || (mime.ends_with("+xml") && mime != "image/svg+xml");

    if is_protected && (nosniff || looks_like_html_xml_json(body_prefix)) {
        return Err(CorsError::BlockedByOrb);
    }
    Ok(())
}

fn check_cors_headers(
    request_origin: &str,
    credentials: CredentialsMode,
    response_headers: &[(String, String)],
) -> Result<(), CorsError> {
    let acao = response_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("access-control-allow-origin"))
        .map(|(_, v)| v.trim());

    let Some(acao_val) = acao else {
        return Err(CorsError::MissingAllowOrigin);
    };

    if acao_val == "*" {
        if credentials == CredentialsMode::Include {
            return Err(CorsError::WildcardWithCredentials);
        }
    } else if acao_val != request_origin {
        return Err(CorsError::MissingAllowOrigin);
    }

    if credentials == CredentialsMode::Include {
        let acac = response_headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("access-control-allow-credentials"))
            .map(|(_, v)| v.trim());
        if acac != Some("true") {
            return Err(CorsError::MissingAllowCredentials);
        }
    }
    Ok(())
}

fn header_values_csv(headers: &[(String, String)], target: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (k, v) in headers {
        if k.eq_ignore_ascii_case(target) {
            for item in v.split(',') {
                let trimmed = item.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
        }
    }
    out
}

fn is_same_origin(origin_a: &str, url_b: &str) -> Result<bool, CorsError> {
    let ua = Url::parse(origin_a).map_err(|_| CorsError::InvalidOrigin(origin_a.to_string()))?;
    let ub = Url::parse(url_b).map_err(|_| CorsError::InvalidOrigin(url_b.to_string()))?;
    let oa = ua.origin();
    let ob = ub.origin();
    Ok(oa.is_tuple() && oa == ob)
}

fn looks_like_html_xml_json(prefix: &[u8]) -> bool {
    let trimmed = prefix
        .iter()
        .copied()
        .skip_while(|b| b.is_ascii_whitespace())
        .take(32)
        .collect::<Vec<u8>>();
    let lower = String::from_utf8_lossy(&trimmed).to_ascii_lowercase();
    lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.starts_with("<?xml")
        || lower.starts_with('{')
        || lower.starts_with('[')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cors_response_tainting_and_credentials_checks() {
        assert_eq!(
            evaluate_cors_response(
                "https://app.example",
                "https://app.example/api",
                FetchMode::Cors,
                CredentialsMode::Include,
                &[]
            )
            .unwrap(),
            ResponseTainting::Basic
        );

        assert_eq!(
            evaluate_cors_response(
                "https://app.example",
                "https://api.example/data",
                FetchMode::NoCors,
                CredentialsMode::SameOrigin,
                &[]
            )
            .unwrap(),
            ResponseTainting::Opaque
        );

        assert_eq!(
            evaluate_cors_response(
                "https://app.example",
                "https://api.example/data",
                FetchMode::Cors,
                CredentialsMode::Omit,
                &[("Access-Control-Allow-Origin".into(), "*".into())]
            )
            .unwrap(),
            ResponseTainting::Cors
        );

        assert_eq!(
            evaluate_cors_response(
                "https://app.example",
                "https://api.example/data",
                FetchMode::Cors,
                CredentialsMode::Include,
                &[("Access-Control-Allow-Origin".into(), "*".into())]
            ),
            Err(CorsError::WildcardWithCredentials)
        );

        assert_eq!(
            evaluate_cors_response(
                "https://app.example",
                "https://api.example/data",
                FetchMode::Cors,
                CredentialsMode::Include,
                &[
                    (
                        "Access-Control-Allow-Origin".into(),
                        "https://app.example".into()
                    ),
                    ("Access-Control-Allow-Credentials".into(), "true".into()),
                ]
            )
            .unwrap(),
            ResponseTainting::Cors
        );
    }

    #[test]
    fn cors_preflight_and_orb_nosniff() {
        assert!(!requires_cors_preflight(
            "GET",
            &[("Accept".into(), "application/json".into())]
        ));
        assert!(requires_cors_preflight("DELETE", &[]));
        assert!(requires_cors_preflight(
            "POST",
            &[("Content-Type".into(), "application/json".into())]
        ));

        let preflight_headers = vec![
            (
                "Access-Control-Allow-Origin".into(),
                "https://app.example".into(),
            ),
            ("Access-Control-Allow-Methods".into(), "GET, DELETE".into()),
            (
                "Access-Control-Allow-Headers".into(),
                "Content-Type, X-Custom".into(),
            ),
        ];
        assert!(
            validate_cors_preflight(
                "https://app.example",
                "DELETE",
                &["X-Custom".into()],
                CredentialsMode::SameOrigin,
                204,
                &preflight_headers
            )
            .is_ok()
        );
        assert!(matches!(
            validate_cors_preflight(
                "https://app.example",
                "PUT",
                &[],
                CredentialsMode::SameOrigin,
                204,
                &preflight_headers
            ),
            Err(CorsError::MethodNotAllowed(_))
        ));

        let orb_headers = vec![
            ("Content-Type".into(), "application/json".into()),
            ("X-Content-Type-Options".into(), "nosniff".into()),
        ];
        assert!(has_nosniff(&orb_headers));
        assert_eq!(
            check_orb_corb(ResponseTainting::Opaque, &orb_headers, b"{\"secret\":1}"),
            Err(CorsError::BlockedByOrb)
        );
        assert!(
            check_orb_corb(
                ResponseTainting::Opaque,
                &[("Content-Type".into(), "image/png".into())],
                b"\x89PNG"
            )
            .is_ok()
        );
    }
}
