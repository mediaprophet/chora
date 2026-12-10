// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Clean-room Dual-Web router, protocol registry, Solid/LDP client, HostMessaging gate,
//! and WebExtensions compatibility (`WP-12`).

#![forbid(unsafe_code)]

pub mod compat_client;
pub mod host_messaging;
pub mod ports;
pub mod router;
pub mod solid_client;
pub mod webext;
