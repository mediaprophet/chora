// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! HTTP/3 client over `quinn 0.11.12` (`rustls-aws-lc-rs`) + `h3 0.0.8` + `h3-quinn 0.0.10`.

use std::net::SocketAddr;

use bytes::{Buf, Bytes};
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request};

use crate::client::{NetTransportError, RawHttpResponse};
use crate::controller::HttpConnectionState;

/// Executes an HTTP/3 request against `addr` using `snapshot`'s generation-bound `quinn::Endpoint`.
pub async fn send_h3_request(
    snapshot: &HttpConnectionState,
    addr: SocketAddr,
    url_str: &str,
    method: &str,
    headers: &[(String, String)],
    body: Option<Vec<u8>>,
) -> Result<RawHttpResponse, NetTransportError> {
    let parsed = url::Url::parse(url_str)
        .map_err(|e| NetTransportError::InvalidUrl(url_str.to_string(), e.to_string()))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| NetTransportError::MissingHost(url_str.to_string()))?;
    let server_name = host.trim_start_matches('[').trim_end_matches(']');

    let endpoint = snapshot.get_or_init_h3_endpoint()?;
    let connecting = endpoint
        .connect(addr, server_name)
        .map_err(|e| NetTransportError::H3(e.to_string()))?;
    let conn = connecting
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?;

    let h3_conn = h3_quinn::Connection::new(conn);
    let (mut driver, mut send_request) = h3::client::new(h3_conn)
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?;

    let driver_task = tokio::spawn(async move {
        let _ = std::future::poll_fn(|cx| driver.poll_close(cx)).await;
    });

    let http_method = Method::from_bytes(method.as_bytes())
        .map_err(|e| NetTransportError::Http(e.to_string()))?;
    let uri: http::Uri = url_str.parse().map_err(|e: http::uri::InvalidUri| {
        NetTransportError::InvalidUrl(url_str.to_string(), e.to_string())
    })?;

    let mut req_builder = Request::builder().method(http_method).uri(uri);
    let mut header_map = HeaderMap::new();
    for (k, v) in headers {
        let name = HeaderName::from_bytes(k.as_bytes())
            .map_err(|e| NetTransportError::Http(e.to_string()))?;
        let val = HeaderValue::from_str(v).map_err(|e| NetTransportError::Http(e.to_string()))?;
        header_map.append(name, val);
    }
    *req_builder.headers_mut().expect("fresh request builder") = header_map;

    let req = req_builder
        .body(())
        .map_err(|e| NetTransportError::Http(e.to_string()))?;

    let mut stream = send_request
        .send_request(req)
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?;

    if let Some(payload) = body
        && !payload.is_empty()
    {
        stream
            .send_data(Bytes::from(payload))
            .await
            .map_err(|e| NetTransportError::H3(e.to_string()))?;
    }
    stream
        .finish()
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?;

    let resp = stream
        .recv_response()
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?;

    let status = resp.status().as_u16();
    let resp_headers = resp
        .headers()
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_string(),
                String::from_utf8_lossy(v.as_bytes()).into_owned(),
            )
        })
        .collect();

    let mut body_out = Vec::new();
    while let Some(mut chunk) = stream
        .recv_data()
        .await
        .map_err(|e| NetTransportError::H3(e.to_string()))?
    {
        let remaining = chunk.remaining();
        let bytes = chunk.copy_to_bytes(remaining);
        body_out.extend_from_slice(&bytes);
    }

    driver_task.abort();
    Ok(RawHttpResponse {
        status,
        headers: resp_headers,
        body: body_out,
        negotiated_alpn: Some("h3".to_string()),
    })
}
