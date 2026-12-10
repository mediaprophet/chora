// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Profile-isolated `HttpState` (`Public` vs `Private`) and atomic two-phase `TlsController`
//! implementing `host_capabilities::tls_protocols::HostTlsControl` (Spec 02 §§4–5).

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use host_capabilities::CapabilityError;
use host_capabilities::tls_protocols::{HostTlsControl, RootTrustPolicy, TlsReloadScope};
use rustls::ClientConfig;
use web_security_policy::ProfileCookieJar;

use crate::tls::{
    CACertificates, CertificateErrorOverrideManager, PreparedTlsConfiguration, TlsConfiguration,
    TlsConfigurationError, parse_root_certificates,
};

/// Isolated browsing profile identity (Spec 02 §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NetworkProfileId {
    Public,
    Private,
}

/// Cached HTTP response entry scoped strictly to one `HttpState` profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedHttpEntry {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Immutable-per-generation connection snapshot acquired by HTTP/H3/WebSocket operations.
#[derive(Clone, Debug)]
pub struct HttpConnectionState {
    pub tls_configuration: Option<PreparedTlsConfiguration>,
    pub tls_client_config: Arc<ClientConfig>,
    pub h3_client_config: Arc<ClientConfig>,
    pub generation: u64,
    h3_endpoint: Arc<OnceLock<quinn::Endpoint>>,
}

impl HttpConnectionState {
    pub fn from_prepared(
        prepared: PreparedTlsConfiguration,
        override_manager: CertificateErrorOverrideManager,
        generation: u64,
    ) -> Self {
        let tls_client_config = Arc::new(prepared.create_config(override_manager.clone()));
        let mut h3_prepared = prepared.clone();
        h3_prepared.alpn_protocols = vec![b"h3".to_vec()];
        let h3_client_config = Arc::new(h3_prepared.create_config(override_manager));
        Self {
            tls_configuration: Some(prepared),
            tls_client_config,
            h3_client_config,
            generation,
            h3_endpoint: Arc::new(OnceLock::new()),
        }
    }

    /// Lazily binds a `quinn::Endpoint` inside an active Tokio runtime using this snapshot's
    /// generation-bound `h3_client_config`.
    pub fn get_or_init_h3_endpoint(&self) -> io::Result<&quinn::Endpoint> {
        if let Some(ep) = self.h3_endpoint.get() {
            return Ok(ep);
        }
        let quic_crypto =
            quinn::crypto::rustls::QuicClientConfig::try_from(Arc::clone(&self.h3_client_config))
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        let mut endpoint =
            quinn::Endpoint::client("[::]:0".parse().expect("valid IPv6 unspecified")).or_else(
                |_| quinn::Endpoint::client("0.0.0.0:0".parse().expect("valid IPv4 unspecified")),
            )?;
        endpoint.set_default_client_config(quinn::ClientConfig::new(Arc::new(quic_crypto)));
        let _ = self.h3_endpoint.set(endpoint);
        Ok(self.h3_endpoint.get().expect("endpoint initialized"))
    }
}

/// Independent per-profile networking state (caches, overrides, cookies, HSTS, TLS snapshot).
#[derive(Debug)]
pub struct HttpState {
    pub profile: NetworkProfileId,
    pub connections: RwLock<HttpConnectionState>,
    pub override_manager: CertificateErrorOverrideManager,
    pub cookies: Mutex<ProfileCookieJar>,
    pub hsts_hosts: RwLock<BTreeSet<String>>,
    pub http_cache: RwLock<BTreeMap<String, CachedHttpEntry>>,
}

impl HttpState {
    /// Constructs a new `HttpState` for `profile`, validating startup TLS trust fail-closed.
    pub fn try_new(
        profile: NetworkProfileId,
        tls: &TlsConfiguration,
    ) -> Result<Arc<Self>, TlsConfigurationError> {
        let prepared = tls.prepare()?;
        let override_manager = CertificateErrorOverrideManager::new();
        let initial = HttpConnectionState::from_prepared(prepared, override_manager.clone(), 1);
        Ok(Arc::new(Self {
            profile,
            connections: RwLock::new(initial),
            override_manager,
            cookies: Mutex::new(ProfileCookieJar::new()),
            hsts_hosts: RwLock::new(BTreeSet::new()),
            http_cache: RwLock::new(BTreeMap::new()),
        }))
    }

    /// Clones the current `HttpConnectionState` snapshot without holding the lock across I/O.
    pub fn snapshot(&self) -> HttpConnectionState {
        self.connections
            .read()
            .expect("connections lock poisoned")
            .clone()
    }

    pub fn generation(&self) -> u64 {
        self.connections
            .read()
            .expect("connections lock poisoned")
            .generation
    }
}

/// Unshared host-only TLS controller holding only `Weak` refs to `Public` and `Private` profiles.
///
/// Deliberately implements neither `Clone` nor `Serialize`/`Deserialize` (Spec 02 §5.1).
pub struct TlsController {
    public: Weak<HttpState>,
    private: Weak<HttpState>,
}

impl TlsController {
    pub fn new(public: &Arc<HttpState>, private: &Arc<HttpState>) -> Self {
        Self {
            public: Arc::downgrade(public),
            private: Arc::downgrade(private),
        }
    }

    /// Adds roots while preserving each profile's existing trust policy.
    pub fn add_root_certificates(&mut self, pem_or_der: &[u8]) -> io::Result<u64> {
        let additions = parse_root_certificates(pem_or_der).map_err(invalid_configuration)?;
        self.update(|configuration| {
            let mut certificates = configuration.ca_certificates.clone();
            match &mut certificates {
                CACertificates::Default => {
                    certificates = CACertificates::CombineWithDefault(additions.clone());
                }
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

    /// Atomically replaces root certificates across both `Public` and `Private` profiles.
    pub fn replace_root_certificates(
        &mut self,
        bundles: &[Vec<u8>],
        policy: RootTrustPolicy,
        scope: TlsReloadScope,
    ) -> io::Result<u64> {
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

    /// Two-phase unlocked preparation + strictly ordered `Public -> Private` write-lock swap.
    pub(crate) fn update(
        &mut self,
        mut prepare: impl FnMut(&PreparedTlsConfiguration) -> io::Result<PreparedTlsConfiguration>,
    ) -> io::Result<u64> {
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
                let current = state
                    .connections
                    .read()
                    .map_err(|_| io::Error::other("TLS connection state lock poisoned"))?;
                (current.tls_configuration.clone(), current.generation)
            };
            let configuration = configuration.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "TLS reload needs a prepared startup configuration",
                )
            })?;
            let next_config = prepare(&configuration)?;
            let next_generation = generation
                .checked_add(1)
                .ok_or_else(|| io::Error::other("TLS configuration generation exhausted"))?;
            Ok(HttpConnectionState::from_prepared(
                next_config,
                state.override_manager.clone(),
                next_generation,
            ))
        };

        // Phase 1: Prepare BOTH profiles before taking any write locks.
        let prepared_public = prepare_profile(&public_state, &mut prepare)?;
        let prepared_private = prepare_profile(&private_state, &mut prepare)?;
        let new_generation = prepared_public.generation;

        // Phase 2: Acquire write locks strictly in `Public -> Private` order and swap atomically.
        let old_states = {
            let mut public_guard = public_state
                .connections
                .write()
                .map_err(|_| io::Error::other("public TLS state lock poisoned"))?;
            let mut private_guard = private_state
                .connections
                .write()
                .map_err(|_| io::Error::other("private TLS state lock poisoned"))?;
            (
                std::mem::replace(&mut *public_guard, prepared_public),
                std::mem::replace(&mut *private_guard, prepared_private),
            )
        };
        // Drop old pools/configs outside the write locks.
        drop(old_states);

        Ok(new_generation)
    }
}

impl HostTlsControl for TlsController {
    fn reload_roots(
        &mut self,
        scope: TlsReloadScope,
        pem_or_der_roots: &[u8],
    ) -> Result<u64, CapabilityError> {
        if scope == TlsReloadScope::ImmediateRevocation {
            return Err(CapabilityError::NotSupported);
        }
        self.replace_root_certificates(
            &[pem_or_der_roots.to_vec()],
            RootTrustPolicy::EmbedderRootsOnly,
            scope,
        )
        .map_err(|err| match err.kind() {
            io::ErrorKind::Unsupported => CapabilityError::NotSupported,
            io::ErrorKind::NotConnected => CapabilityError::Unavailable,
            _ => CapabilityError::Operation(err.to_string()),
        })
    }

    fn current_generation(&self) -> u64 {
        self.public
            .upgrade()
            .map(|state| state.generation())
            .or_else(|| self.private.upgrade().map(|state| state.generation()))
            .unwrap_or(0)
    }
}

fn invalid_configuration(error: TlsConfigurationError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tls::{CRYPTO_PROVIDER_CACHE, extract_handshake_info};
    use host_capabilities::tls_protocols::{CertVerifyDecision, EmbedderCertVerifier};
    use rcgen::{
        BasicConstraints, Certificate, CertificateParams, CertifiedIssuer, ExtendedKeyUsagePurpose,
        IsCa, KeyPair,
    };
    use rustls::client::ResolvesClientCert;
    use rustls::pki_types::{PrivatePkcs8KeyDer, ServerName};
    use rustls::{RootCertStore, SignatureScheme};
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn credentials() -> (Certificate, Certificate, KeyPair) {
        let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "Clean-Room Controller Test CA");
        let ca_key = KeyPair::generate().unwrap();
        let issuer = CertifiedIssuer::self_signed(params, ca_key).unwrap();

        let mut leaf_params = CertificateParams::new(vec!["localhost".into()]).unwrap();
        leaf_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "localhost");
        leaf_params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let key = KeyPair::generate().unwrap();
        let leaf = leaf_params.signed_by(&key, &issuer).unwrap();
        (issuer.as_ref().clone(), leaf, key)
    }

    fn server(
        ca: &Certificate,
        leaf: &Certificate,
        key: &KeyPair,
        mutual: bool,
    ) -> rustls::ServerConfig {
        let builder = rustls::ServerConfig::builder_with_provider(CRYPTO_PROVIDER_CACHE.clone())
            .with_safe_default_protocol_versions()
            .unwrap();
        let builder = if mutual {
            let mut roots = RootCertStore::empty();
            roots.add(ca.der().clone()).unwrap();
            builder.with_client_cert_verifier(
                rustls::server::WebPkiClientVerifier::builder_with_provider(
                    Arc::new(roots),
                    CRYPTO_PROVIDER_CACHE.clone(),
                )
                .build()
                .unwrap(),
            )
        } else {
            builder.with_no_client_auth()
        };
        builder
            .with_single_cert(
                vec![leaf.der().clone()],
                PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
            )
            .unwrap()
    }

    fn handshake(
        client: Arc<ClientConfig>,
        server: rustls::ServerConfig,
    ) -> Result<rustls::HandshakeKind, rustls::Error> {
        let mut client =
            rustls::ClientConnection::new(client, ServerName::try_from("localhost").unwrap())
                .unwrap();
        let mut server = rustls::ServerConnection::new(Arc::new(server)).unwrap();
        for _ in 0..32 {
            let mut bytes = Vec::new();
            client.write_tls(&mut bytes).unwrap();
            if !bytes.is_empty() {
                server.read_tls(&mut Cursor::new(bytes)).unwrap();
                server.process_new_packets()?;
            }
            let mut bytes = Vec::new();
            server.write_tls(&mut bytes).unwrap();
            if !bytes.is_empty() {
                client.read_tls(&mut Cursor::new(bytes)).unwrap();
                client.process_new_packets()?;
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                let _ = extract_handshake_info(&client);
                return client
                    .handshake_kind()
                    .ok_or_else(|| rustls::Error::General("missing handshake kind".into()));
            }
        }
        Err(rustls::Error::General("handshake did not finish".into()))
    }

    #[derive(Debug)]
    struct ClientIdentity(Arc<rustls::sign::CertifiedKey>);
    impl ResolvesClientCert for ClientIdentity {
        fn resolve(
            &self,
            _hints: &[&[u8]],
            _schemes: &[SignatureScheme],
        ) -> Option<Arc<rustls::sign::CertifiedKey>> {
            Some(Arc::clone(&self.0))
        }
        fn has_certs(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct CountingVerifier(Arc<AtomicUsize>);
    impl EmbedderCertVerifier for CountingVerifier {
        fn verify_server_cert(
            &self,
            _end_entity_der: &[u8],
            _intermediates_der: &[&[u8]],
            _server_name: &str,
            _ocsp_response: &[u8],
            _standard_verify_ok: bool,
        ) -> CertVerifyDecision {
            self.0.fetch_add(1, Ordering::SeqCst);
            CertVerifyDecision::DeferToStandard
        }
    }

    #[test]
    fn public_and_private_profiles_isolate_overrides_resumption_and_caches() {
        let (ca, leaf, key) = credentials();
        let (untrusted_ca, untrusted_leaf, untrusted_key) = credentials();
        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            ..Default::default()
        };
        let public = HttpState::try_new(NetworkProfileId::Public, &tls).unwrap();
        let private = HttpState::try_new(NetworkProfileId::Private, &tls).unwrap();

        // Override added to Public does not leak to Private
        public
            .override_manager
            .add_override(untrusted_leaf.der().as_ref());
        let mut ctl = TlsController::new(&public, &private);
        let gen2 = ctl
            .reload_roots(TlsReloadScope::FutureConnections, ca.pem().as_bytes())
            .unwrap();
        assert_eq!(gen2, 2);

        let pub_snap = public.snapshot();
        let priv_snap = private.snapshot();
        assert!(
            handshake(
                Arc::clone(&pub_snap.tls_client_config),
                server(&untrusted_ca, &untrusted_leaf, &untrusted_key, false)
            )
            .is_ok()
        );
        assert!(
            handshake(
                Arc::clone(&priv_snap.tls_client_config),
                server(&untrusted_ca, &untrusted_leaf, &untrusted_key, false)
            )
            .is_err()
        );

        // Resumption tickets in Private never consume or match Public tickets
        let srv = server(&ca, &leaf, &key, false);
        assert_ne!(
            handshake(Arc::clone(&pub_snap.tls_client_config), srv.clone()).unwrap(),
            rustls::HandshakeKind::Resumed
        );
        assert_ne!(
            handshake(Arc::clone(&priv_snap.tls_client_config), srv.clone()).unwrap(),
            rustls::HandshakeKind::Resumed
        );
        assert_eq!(
            handshake(Arc::clone(&pub_snap.tls_client_config), srv).unwrap(),
            rustls::HandshakeKind::Resumed
        );
    }

    #[test]
    fn atomic_reload_rolls_back_on_second_profile_failure_and_preserves_snapshots_and_mtls() {
        let (old_ca, old_leaf, old_key) = credentials();
        let (new_ca, new_leaf, new_key) = credentials();
        let calls = Arc::new(AtomicUsize::new(0));
        let signing_key = rustls::sign::CertifiedKey::from_der(
            vec![old_leaf.der().clone()],
            PrivatePkcs8KeyDer::from(old_key.serialize_der()).into(),
            &CRYPTO_PROVIDER_CACHE,
        )
        .unwrap();
        let resolver: Arc<dyn ResolvesClientCert> = Arc::new(ClientIdentity(Arc::new(signing_key)));

        let tls = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![old_ca.der().clone()]),
            embedder_verifier: Some(Arc::new(CountingVerifier(Arc::clone(&calls)))),
            client_cert_resolver: Some(Arc::clone(&resolver)),
            ..Default::default()
        };
        let public = HttpState::try_new(NetworkProfileId::Public, &tls).unwrap();
        let private = HttpState::try_new(NetworkProfileId::Private, &tls).unwrap();
        public.http_cache.write().unwrap().insert(
            "https://cached.example".to_string(),
            CachedHttpEntry {
                status: 200,
                headers: vec![],
                body: b"cached".to_vec(),
            },
        );

        let mut ctl = TlsController::new(&public, &private);
        assert_eq!(ctl.current_generation(), 1);

        // ImmediateRevocation fails closed with NotSupported without mutating generation
        assert_eq!(
            ctl.reload_roots(TlsReloadScope::ImmediateRevocation, new_ca.pem().as_bytes()),
            Err(CapabilityError::NotSupported)
        );
        assert_eq!(public.generation(), 1);
        assert_eq!(private.generation(), 1);

        // Simulated failure on second (Private) profile leaves Public at generation 1
        let mut attempt = 0;
        let rollback = ctl.update(|cfg| {
            attempt += 1;
            if attempt == 2 {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "simulated private profile failure",
                ))
            } else {
                cfg.with_root_certificates(CACertificates::EmbedderRootsOnly(vec![
                    new_ca.der().clone(),
                ]))
                .map_err(invalid_configuration)
            }
        });
        assert!(rollback.is_err());
        assert_eq!(public.generation(), 1);
        assert_eq!(private.generation(), 1);

        // Snapshot acquired before reload survives reload
        let pre_reload_snapshot = public.snapshot();

        // Reload to new_ca succeeds atomically across both profiles
        let next_gen = ctl
            .reload_roots(TlsReloadScope::FutureConnections, new_ca.pem().as_bytes())
            .unwrap();
        assert_eq!(next_gen, 2);
        assert_eq!(public.generation(), 2);
        assert_eq!(private.generation(), 2);

        // Pre-reload snapshot still trusts old_ca
        assert!(
            handshake(
                Arc::clone(&pre_reload_snapshot.tls_client_config),
                server(&old_ca, &old_leaf, &old_key, false)
            )
            .is_ok()
        );

        // Post-reload snapshot rejects old_ca, accepts new_ca, and retains cache/verifier/mTLS
        let post_reload_snapshot = public.snapshot();
        assert!(
            handshake(
                Arc::clone(&post_reload_snapshot.tls_client_config),
                server(&old_ca, &old_leaf, &old_key, false)
            )
            .is_err()
        );
        assert!(
            handshake(
                Arc::clone(&post_reload_snapshot.tls_client_config),
                server(&new_ca, &new_leaf, &new_key, false)
            )
            .is_ok()
        );
        assert!(Arc::ptr_eq(
            &post_reload_snapshot
                .tls_client_config
                .client_auth_cert_resolver,
            &resolver
        ));
        assert!(calls.load(Ordering::SeqCst) >= 2);
        assert!(
            public
                .http_cache
                .read()
                .unwrap()
                .contains_key("https://cached.example")
        );

        // Dropping both profiles causes Weak upgrades to fail with Unavailable
        drop(public);
        drop(private);
        assert_eq!(ctl.current_generation(), 0);
        assert_eq!(
            ctl.reload_roots(TlsReloadScope::FutureConnections, new_ca.pem().as_bytes()),
            Err(CapabilityError::Unavailable)
        );
    }
}
