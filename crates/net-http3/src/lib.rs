// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room PQ TLS 1.3, HTTP/1.1/2/3, WebSockets, Custom Protocols, and Solid/LDP/WebID-TLS (`WP-7`).

#![forbid(unsafe_code)]

pub mod client;
pub mod controller;
pub mod h3_client;
pub mod network;
pub mod protocols;
pub mod solid;
pub mod tls;
pub mod websocket;
