// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Host-only control of live TLS root snapshots. This capability is never
//! serialized into resource messages or exposed to page/script processes.

use std::io;
use std::sync::{Arc, Weak};

use crate::connector::{
    CACertificates, PreparedTlsConfiguration, RootTrustPolicy, create_http_client,
    parse_root_certificates,
};
use crate::http_loader::{HttpConnectionState, HttpState};

/// The boundary at which a host root replacement takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsReloadScope {
    /// Future acquisitions use fresh pools and TLS session caches. Operations
    /// that already acquired a snapshot, including open WebSockets, can finish.
    /// HTTP cache entries, host certificate exceptions, verification settings
    /// (including ignored certificate errors), custom verifiers and client
    /// identities are retained; replacing roots does not revoke them.
    FutureConnections,
    /// Require cancellation of all existing operations and trust exceptions.
    /// This mode is unsupported and fails without changing either profile.
    ImmediateRevocation,
}

/// Unshared host capability for both public and private connection profiles.
/// It deliberately implements neither Clone nor serialization. Possessing a
/// content ResourceThreads sender does not grant access to this controller.
pub struct TlsController {
    public: Weak<HttpState>,
    private: Weak<HttpState>,
}

impl TlsController {
    pub(crate) fn new(public: Arc<HttpState>, private: Arc<HttpState>) -> Self {
        Self {
            public: Arc::downgrade(&public),
            private: Arc::downgrade(&private),
        }
    }

    /// Add roots while retaining the current trust policy in each profile.
    pub fn add_root_certificates(&mut self, pem_or_der: &[u8]) -> io::Result<()> {
        let additions = parse_root_certificates(pem_or_der).map_err(invalid_configuration)?;
        self.update(|configuration| {
            let mut certificates = configuration.ca_certificates.clone();
            match &mut certificates {
                CACertificates::Default => {
                    certificates = CACertificates::CombineWithDefault(additions.clone());
                },
                CACertificates::Override(roots)
                | CACertificates::EmbedderRootsOnly(roots)
                | CACertificates::CombineWithDefault(roots)
                | CACertificates::CombineWithWebPki(roots)
                | CACertificates::CombineWithPlatform(roots) => roots.extend(additions.clone()),
            }
            configuration
                .with_root_certificates(certificates)
                .map_err(invalid_configuration)
        })
    }

    /// Replace all root inputs, including any startup certificate-file roots.
    /// The caller must explicitly choose the effect on existing operations.
    pub fn replace_root_certificates(
        &mut self,
        bundles: &[Vec<u8>],
        policy: RootTrustPolicy,
        scope: TlsReloadScope,
    ) -> io::Result<()> {
        if scope == TlsReloadScope::ImmediateRevocation {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Immediate TLS revocation requires cancellation of all HTTP and WebSocket operations",
            ));
        }
        let mut roots = Vec::new();
        for bundle in bundles {
            roots.extend(parse_root_certificates(bundle).map_err(invalid_configuration)?);
        }
        let certificates = CACertificates::from_policy(policy, roots);
        self.update(|configuration| {
            configuration
                .with_root_certificates(certificates.clone())
                .map_err(invalid_configuration)
        })
    }

    fn update(
        &mut self,
        mut prepare: impl FnMut(&PreparedTlsConfiguration) -> io::Result<PreparedTlsConfiguration>,
    ) -> io::Result<()> {
        // Fallible preparation, host/provider callbacks and client creation
        // happen outside the locks. Cloning the current configuration under a
        // read lock may allocate. Failure in either profile changes neither.
        let disconnected = || {
            io::Error::new(
                io::ErrorKind::NotConnected,
                "TLS networking profiles have stopped",
            )
        };
        let public_state = self.public.upgrade().ok_or_else(disconnected)?;
        let private_state = self.private.upgrade().ok_or_else(disconnected)?;
        let prepare_profile = |state: &HttpState,
                               prepare: &mut dyn FnMut(
            &PreparedTlsConfiguration,
        )
            -> io::Result<PreparedTlsConfiguration>|
         -> io::Result<HttpConnectionState> {
            let (configuration, generation) = {
                let current = state.connections.read();
                (current.tls_configuration.clone(), current.generation)
            };
            let configuration = configuration.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "TLS reload needs a prepared startup configuration",
                )
            })?;
            let configuration = prepare(&configuration)?;
            let generation = generation
                .checked_add(1)
                .ok_or_else(|| io::Error::other("TLS configuration generation exhausted"))?;
            let client =
                create_http_client(configuration.create_config(state.override_manager.clone()));
            Ok(HttpConnectionState {
                tls_configuration: Some(configuration),
                client,
                generation,
            })
        };
        let public = prepare_profile(&public_state, &mut prepare)?;
        let private = prepare_profile(&private_state, &mut prepare)?;

        // All dual-profile writers take public then private. No callbacks,
        // awaits or destruction of old pools occurs while either lock is held.
        let old = {
            let mut public_current = public_state.connections.write();
            let mut private_current = private_state.connections.write();
            (
                std::mem::replace(&mut *public_current, public),
                std::mem::replace(&mut *private_current, private),
            )
        };
        drop(old);
        Ok(())
    }
}

fn invalid_configuration(error: crate::connector::TlsConfigurationError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error)
}

#[cfg(test)]
mod tests;
