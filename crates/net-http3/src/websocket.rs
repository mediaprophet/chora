// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! WebSocket client over `tokio-tungstenite 0.30` (`__rustls-tls`) using captured `HttpConnectionState` snapshots.

use std::sync::Arc;

use tokio::net::TcpStream;
use tokio_tungstenite::{
    Connector, MaybeTlsStream, WebSocketStream, connect_async_tls_with_config,
};

use crate::client::NetTransportError;
use crate::controller::HttpConnectionState;

/// Connects a `ws://` or `wss://` WebSocket using the `ClientConfig` snapshot from `HttpConnectionState`.
///
/// Existing open WebSockets continue using their captured TLS snapshot across `TlsController` reloads.
pub async fn connect_websocket(
    snapshot: &HttpConnectionState,
    url: &str,
) -> Result<
    (
        WebSocketStream<MaybeTlsStream<TcpStream>>,
        http::Response<Option<Vec<u8>>>,
    ),
    NetTransportError,
> {
    let parsed = url::Url::parse(url)
        .map_err(|e| NetTransportError::InvalidUrl(url.to_string(), e.to_string()))?;
    let connector = match parsed.scheme() {
        "wss" => Some(Connector::Rustls(Arc::clone(&snapshot.tls_client_config))),
        "ws" => Some(Connector::Plain),
        other => return Err(NetTransportError::UnsupportedScheme(other.to_string())),
    };
    connect_async_tls_with_config(url, None, false, connector)
        .await
        .map_err(|e| NetTransportError::WebSocket(e.to_string()))
}
