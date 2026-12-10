// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! HTTP/1.1 & HTTP/2 client over `hyper 1.13`, `hyper-util 0.1.22`, `tokio-rustls`,
//! `mime 0.3.18`, and `encoding_rs 0.8.44`.

use std::sync::Arc;

use bytes::Bytes;
use encoding_rs::Encoding;
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Uri};
use http_body_util::{BodyExt, Full};
use hyper_util::rt::{TokioExecutor, TokioIo};
use mime::Mime;
use rustls::pki_types::ServerName;
use thiserror::Error;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

use crate::controller::HttpConnectionState;

/// Standard Fetch-spec document `Accept` header when Solid RDF negotiation is disabled (`wpt-prefs.json`).
pub const DEFAULT_WPT_DOCUMENT_ACCEPT: &str =
    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8";

/// Transport errors for HTTP/1.1, HTTP/2, HTTP/3, and WebSockets.
#[derive(Debug, Error)]
pub enum NetTransportError {
    #[error("invalid URL '{0}': {1}")]
    InvalidUrl(String, String),
    #[error("unsupported URL scheme '{0}'")]
    UnsupportedScheme(String),
    #[error("missing host in URL '{0}'")]
    MissingHost(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("TLS error: {0}")]
    Tls(String),
    #[error("HTTP/3 error: {0}")]
    H3(String),
    #[error("WebSocket error: {0}")]
    WebSocket(String),
}

/// Raw HTTP response returned by transport layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawHttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub negotiated_alpn: Option<String>,
}

/// Decodes response bytes using `mime` charset parameter and `encoding_rs` (default UTF-8).
pub fn decode_response_text(content_type: Option<&str>, body: &[u8]) -> (String, String) {
    let charset_name = content_type
        .and_then(|ct| ct.parse::<Mime>().ok())
        .and_then(|m| m.get_param(mime::CHARSET).map(|c| c.as_str().to_string()))
        .unwrap_or_else(|| "utf-8".to_string());

    let encoding = Encoding::for_label(charset_name.as_bytes()).unwrap_or(encoding_rs::UTF_8);
    let (cow, actual_encoding, _) = encoding.decode(body);
    (cow.into_owned(), actual_encoding.name().to_string())
}

/// Sends an HTTP/1.1 or HTTP/2 request using `snapshot.tls_client_config` for `https://`.
pub async fn send_http_request(
    snapshot: &HttpConnectionState,
    url_str: &str,
    method: &str,
    headers: &[(String, String)],
    body: Option<Vec<u8>>,
) -> Result<RawHttpResponse, NetTransportError> {
    let parsed = url::Url::parse(url_str)
        .map_err(|e| NetTransportError::InvalidUrl(url_str.to_string(), e.to_string()))?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(NetTransportError::UnsupportedScheme(scheme.to_string()));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| NetTransportError::MissingHost(url_str.to_string()))?
        .to_string();
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| NetTransportError::MissingHost(url_str.to_string()))?;
    let connect_host = host.trim_start_matches('[').trim_end_matches(']');
    let addr = format!("{connect_host}:{port}");

    let path_and_query = match parsed.query() {
        Some(q) => format!("{}?{q}", parsed.path()),
        None => parsed.path().to_string(),
    };
    let uri: Uri = path_and_query.parse().map_err(|e: http::uri::InvalidUri| {
        NetTransportError::InvalidUrl(url_str.to_string(), e.to_string())
    })?;
    let http_method = Method::from_bytes(method.as_bytes())
        .map_err(|e| NetTransportError::Http(e.to_string()))?;

    let mut req_builder = Request::builder().method(http_method).uri(uri);
    let authority_header = if parsed.port().is_some() {
        format!("{host}:{port}")
    } else {
        host.clone()
    };
    let mut header_map = HeaderMap::new();
    header_map.insert(
        http::header::HOST,
        HeaderValue::from_str(&authority_header)
            .map_err(|e| NetTransportError::Http(e.to_string()))?,
    );
    for (k, v) in headers {
        let name = HeaderName::from_bytes(k.as_bytes())
            .map_err(|e| NetTransportError::Http(e.to_string()))?;
        let val = HeaderValue::from_str(v).map_err(|e| NetTransportError::Http(e.to_string()))?;
        header_map.append(name, val);
    }
    *req_builder.headers_mut().expect("fresh request builder") = header_map;

    let req_body = Full::new(Bytes::from(body.unwrap_or_default()));
    let request = req_builder
        .body(req_body)
        .map_err(|e| NetTransportError::Http(e.to_string()))?;

    let tcp = TcpStream::connect(&addr).await?;

    if scheme == "https" {
        let server_name = ServerName::try_from(connect_host.to_string())
            .map_err(|e| NetTransportError::Tls(e.to_string()))?;
        let connector = TlsConnector::from(Arc::clone(&snapshot.tls_client_config));
        let tls_stream = connector.connect(server_name, tcp).await?;
        let negotiated_alpn = tls_stream
            .get_ref()
            .1
            .alpn_protocol()
            .map(|p| String::from_utf8_lossy(p).into_owned());
        let io = TokioIo::new(tls_stream);
        if negotiated_alpn.as_deref() == Some("h2") {
            drive_h2(io, request, negotiated_alpn).await
        } else {
            drive_h1(io, request, negotiated_alpn).await
        }
    } else {
        let io = TokioIo::new(tcp);
        drive_h1(io, request, None).await
    }
}

async fn drive_h1<IO>(
    io: IO,
    request: Request<Full<Bytes>>,
    alpn: Option<String>,
) -> Result<RawHttpResponse, NetTransportError>
where
    IO: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
{
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender
        .send_request(request)
        .await
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    collect_hyper_response(resp, alpn).await
}

async fn drive_h2<IO>(
    io: IO,
    request: Request<Full<Bytes>>,
    alpn: Option<String>,
) -> Result<RawHttpResponse, NetTransportError>
where
    IO: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
{
    let (mut sender, conn) = hyper::client::conn::http2::handshake(TokioExecutor::new(), io)
        .await
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender
        .send_request(request)
        .await
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    collect_hyper_response(resp, alpn).await
}

async fn collect_hyper_response(
    resp: http::Response<hyper::body::Incoming>,
    negotiated_alpn: Option<String>,
) -> Result<RawHttpResponse, NetTransportError> {
    let status = resp.status().as_u16();
    let headers = resp
        .headers()
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_string(),
                String::from_utf8_lossy(v.as_bytes()).into_owned(),
            )
        })
        .collect();
    let collected = resp
        .into_body()
        .collect()
        .await
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    Ok(RawHttpResponse {
        status,
        headers,
        body: collected.to_bytes().to_vec(),
        negotiated_alpn,
    })
}
