// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Post-quantum TLS 1.3 (`rustls` + `aws-lc-rs`, `X25519MLKEM768` priority),
//! fail-closed root trust configuration, embedder cert verification override hook, and mTLS.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, LazyLock, Once, RwLock};

use host_capabilities::tls_protocols::{
    CertVerifyDecision, EmbedderCertVerifier, RootTrustPolicy, TlsHandshakeInfo,
};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{ResolvesClientCert, Resumption};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};
use thiserror::Error;

/// Shared `aws-lc-rs` crypto provider prioritizing post-quantum hybrid KEX (`X25519MLKEM768`).
pub static CRYPTO_PROVIDER_CACHE: LazyLock<Arc<CryptoProvider>> = LazyLock::new(|| {
    let mut provider = rustls::crypto::aws_lc_rs::default_provider();
    provider.kx_groups = vec![
        rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768,
        rustls::crypto::aws_lc_rs::kx_group::SECP256R1MLKEM768,
        rustls::crypto::aws_lc_rs::kx_group::X25519,
        rustls::crypto::aws_lc_rs::kx_group::SECP256R1,
        rustls::crypto::aws_lc_rs::kx_group::SECP384R1,
    ];
    Arc::new(provider)
});

static PREWARM_ONCE: Once = Once::new();

/// Spawns `Net-TLS-prewarm` once at startup to initialize crypto provider & CSPRNG state.
pub fn prewarm_tls() {
    PREWARM_ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("Net-TLS-prewarm".to_string())
            .spawn(|| {
                let provider = Arc::clone(&CRYPTO_PROVIDER_CACHE);
                let mut entropy = [0u8; 32];
                let _ = provider.secure_random.fill(&mut entropy);
            });
    });
}

/// Errors emitted while parsing or preparing TLS trust configurations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TlsConfigurationError {
    #[error("root certificate bundle is empty")]
    EmptyRootBundle,
    #[error("invalid PEM certificate block: {0}")]
    InvalidPem(String),
    #[error("invalid DER root certificate: {0}")]
    InvalidDerCertificate(String),
    #[error("EmbedderRootsOnly requires at least one valid root certificate")]
    MissingEmbedderRoots,
    #[error("platform certificate verifier is unavailable: {0}")]
    PlatformVerifierUnavailable(String),
    #[error("failed to construct standard WebPKI verifier: {0}")]
    VerifierBuild(String),
}

/// Internal representation of host-selected CA root certificates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CACertificates {
    #[default]
    Default,
    Override(Vec<CertificateDer<'static>>),
    EmbedderRootsOnly(Vec<CertificateDer<'static>>),
    CombineWithDefault(Vec<CertificateDer<'static>>),
    CombineWithWebPki(Vec<CertificateDer<'static>>),
    CombineWithPlatform(Vec<CertificateDer<'static>>),
}

impl CACertificates {
    pub fn from_policy(policy: RootTrustPolicy, roots: Vec<CertificateDer<'static>>) -> Self {
        match policy {
            RootTrustPolicy::EmbedderRootsOnly => Self::EmbedderRootsOnly(roots),
            RootTrustPolicy::EmbedderAndWebPki => Self::CombineWithWebPki(roots),
            RootTrustPolicy::EmbedderAndPlatform => Self::CombineWithPlatform(roots),
            RootTrustPolicy::Default => {
                if roots.is_empty() {
                    Self::Default
                } else {
                    Self::CombineWithDefault(roots)
                }
            }
        }
    }
}

/// Parses PEM (if `-----BEGIN ` marker is present) or single DER certificate bytes fail-closed.
///
/// Rejects empty slices, malformed PEM blocks (even after a valid block), and invalid DER certs.
pub fn parse_root_certificates(
    bytes: &[u8],
) -> Result<Vec<CertificateDer<'static>>, TlsConfigurationError> {
    if bytes.is_empty() {
        return Err(TlsConfigurationError::EmptyRootBundle);
    }

    let certs = if bytes.windows(11).any(|w| w == b"-----BEGIN ") {
        let mut parsed = Vec::new();
        for item in CertificateDer::pem_slice_iter(bytes) {
            match item {
                Ok(cert) => parsed.push(cert.into_owned()),
                Err(err) => return Err(TlsConfigurationError::InvalidPem(err.to_string())),
            }
        }
        if parsed.is_empty() {
            return Err(TlsConfigurationError::EmptyRootBundle);
        }
        parsed
    } else {
        vec![CertificateDer::from(bytes.to_vec())]
    };

    // Validate every parsed certificate with `RootCertStore::add` fail-closed.
    let mut probe_store = RootCertStore::empty();
    for cert in &certs {
        probe_store
            .add(cert.clone())
            .map_err(|err| TlsConfigurationError::InvalidDerCertificate(err.to_string()))?;
    }

    Ok(certs)
}

type FailedCertList = Vec<(String, Vec<u8>)>;

/// Profile-scoped certificate override and failure inspection store.
#[derive(Clone, Debug, Default)]
pub struct CertificateErrorOverrideManager {
    overrides: Arc<RwLock<HashSet<Vec<u8>>>>,
    failures: Arc<RwLock<FailedCertList>>,
}

impl CertificateErrorOverrideManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_override(&self, end_entity_der: &[u8]) {
        if let Ok(mut guard) = self.overrides.write() {
            guard.insert(end_entity_der.to_vec());
        }
    }

    pub fn has_override(&self, end_entity_der: &[u8]) -> bool {
        self.overrides
            .read()
            .map(|guard| guard.contains(end_entity_der))
            .unwrap_or(false)
    }

    pub fn clear_overrides(&self) {
        if let Ok(mut guard) = self.overrides.write() {
            guard.clear();
        }
    }

    pub fn certificates_failing_to_verify(&self) -> Vec<(String, Vec<u8>)> {
        self.failures
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    fn record_failure(&self, server_name: String, end_entity_der: Vec<u8>) {
        if let Ok(mut guard) = self.failures.write() {
            guard.push((server_name, end_entity_der));
        }
    }
}

/// Host TLS trust & mTLS configuration prior to root store preparation.
#[derive(Clone)]
pub struct TlsConfiguration {
    pub ca_certificates: CACertificates,
    pub ignore_certificate_errors: bool,
    pub use_webpki_roots: bool,
    pub embedder_verifier: Option<Arc<dyn EmbedderCertVerifier + Send + Sync>>,
    pub client_cert_resolver: Option<Arc<dyn ResolvesClientCert>>,
    pub alpn_protocols: Vec<Vec<u8>>,
}

impl Default for TlsConfiguration {
    fn default() -> Self {
        Self {
            ca_certificates: CACertificates::Default,
            ignore_certificate_errors: false,
            use_webpki_roots: true,
            embedder_verifier: None,
            client_cert_resolver: None,
            alpn_protocols: vec![b"h2".to_vec(), b"http/1.1".to_vec()],
        }
    }
}

impl fmt::Debug for TlsConfiguration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsConfiguration")
            .field("ca_certificates", &self.ca_certificates)
            .field("ignore_certificate_errors", &self.ignore_certificate_errors)
            .field("use_webpki_roots", &self.use_webpki_roots)
            .field("has_embedder_verifier", &self.embedder_verifier.is_some())
            .field(
                "has_client_cert_resolver",
                &self.client_cert_resolver.is_some(),
            )
            .field("alpn_protocols", &self.alpn_protocols)
            .finish()
    }
}

impl TlsConfiguration {
    pub fn prepare(&self) -> Result<PreparedTlsConfiguration, TlsConfigurationError> {
        let provider = Arc::clone(&CRYPTO_PROVIDER_CACHE);
        let main_verifier = build_main_verifier(
            &self.ca_certificates,
            self.use_webpki_roots,
            Arc::clone(&provider),
        )?;
        Ok(PreparedTlsConfiguration {
            ca_certificates: self.ca_certificates.clone(),
            ignore_certificate_errors: self.ignore_certificate_errors,
            use_webpki_roots: self.use_webpki_roots,
            embedder_verifier: self.embedder_verifier.clone(),
            client_cert_resolver: self.client_cert_resolver.clone(),
            alpn_protocols: self.alpn_protocols.clone(),
            main_verifier,
            provider,
        })
    }

    pub fn create_config(
        &self,
        override_manager: CertificateErrorOverrideManager,
    ) -> Result<ClientConfig, TlsConfigurationError> {
        Ok(self.prepare()?.create_config(override_manager))
    }
}

/// Validated, pre-built TLS trust state ready for zero-lock profile `ClientConfig` creation.
#[derive(Clone)]
pub struct PreparedTlsConfiguration {
    pub ca_certificates: CACertificates,
    pub ignore_certificate_errors: bool,
    pub use_webpki_roots: bool,
    pub embedder_verifier: Option<Arc<dyn EmbedderCertVerifier + Send + Sync>>,
    pub client_cert_resolver: Option<Arc<dyn ResolvesClientCert>>,
    pub alpn_protocols: Vec<Vec<u8>>,
    main_verifier: Arc<dyn ServerCertVerifier>,
    provider: Arc<CryptoProvider>,
}

impl fmt::Debug for PreparedTlsConfiguration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedTlsConfiguration")
            .field("ca_certificates", &self.ca_certificates)
            .field("ignore_certificate_errors", &self.ignore_certificate_errors)
            .field("use_webpki_roots", &self.use_webpki_roots)
            .field("has_embedder_verifier", &self.embedder_verifier.is_some())
            .field(
                "has_client_cert_resolver",
                &self.client_cert_resolver.is_some(),
            )
            .finish()
    }
}

impl PreparedTlsConfiguration {
    /// Builds a replacement `PreparedTlsConfiguration` with new roots while preserving
    /// `embedder_verifier`, `client_cert_resolver`, `ignore_certificate_errors`, and ALPNs.
    pub fn with_root_certificates(
        &self,
        ca_certificates: CACertificates,
    ) -> Result<Self, TlsConfigurationError> {
        TlsConfiguration {
            ca_certificates,
            ignore_certificate_errors: self.ignore_certificate_errors,
            use_webpki_roots: self.use_webpki_roots,
            embedder_verifier: self.embedder_verifier.clone(),
            client_cert_resolver: self.client_cert_resolver.clone(),
            alpn_protocols: self.alpn_protocols.clone(),
        }
        .prepare()
    }

    /// Creates a `rustls::ClientConfig` with an isolated session resumption store and
    /// profile-scoped `CertificateErrorOverrideManager`.
    pub fn create_config(&self, override_manager: CertificateErrorOverrideManager) -> ClientConfig {
        let verifier = Arc::new(CertificateVerificationOverrideVerifier::new(
            Arc::clone(&self.main_verifier),
            self.ignore_certificate_errors,
            override_manager,
            self.embedder_verifier.clone(),
        ));

        let builder = ClientConfig::builder_with_provider(Arc::clone(&self.provider))
            .with_safe_default_protocol_versions()
            .expect("aws-lc-rs supports safe default TLS versions")
            .dangerous()
            .with_custom_certificate_verifier(verifier);

        let mut config = match &self.client_cert_resolver {
            Some(resolver) => builder.with_client_cert_resolver(Arc::clone(resolver)),
            None => builder.with_no_client_auth(),
        };
        // Fresh per-config session resumption store so Public and Private profiles never share tickets.
        config.resumption = Resumption::default();
        config.alpn_protocols = self.alpn_protocols.clone();
        config
    }
}

/// Custom `ServerCertVerifier` enforcing `main_verifier` -> `EmbedderCertVerifier` -> overrides.
pub struct CertificateVerificationOverrideVerifier {
    main_verifier: Arc<dyn ServerCertVerifier>,
    ignore_certificate_errors: bool,
    override_manager: CertificateErrorOverrideManager,
    embedder_verifier: Option<Arc<dyn EmbedderCertVerifier + Send + Sync>>,
}

impl fmt::Debug for CertificateVerificationOverrideVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CertificateVerificationOverrideVerifier")
            .field("ignore_certificate_errors", &self.ignore_certificate_errors)
            .field("has_embedder_verifier", &self.embedder_verifier.is_some())
            .finish()
    }
}

impl CertificateVerificationOverrideVerifier {
    pub fn new(
        main_verifier: Arc<dyn ServerCertVerifier>,
        ignore_certificate_errors: bool,
        override_manager: CertificateErrorOverrideManager,
        embedder_verifier: Option<Arc<dyn EmbedderCertVerifier + Send + Sync>>,
    ) -> Self {
        Self {
            main_verifier,
            ignore_certificate_errors,
            override_manager,
            embedder_verifier,
        }
    }

    /// Convenience constructor building `main_verifier` directly from `CACertificates`.
    pub fn try_new(
        ca_certificates: CACertificates,
        ignore_certificate_errors: bool,
        override_manager: CertificateErrorOverrideManager,
    ) -> Result<Self, TlsConfigurationError> {
        let main_verifier =
            build_main_verifier(&ca_certificates, true, Arc::clone(&CRYPTO_PROVIDER_CACHE))?;
        Ok(Self::new(
            main_verifier,
            ignore_certificate_errors,
            override_manager,
            None,
        ))
    }
}

impl ServerCertVerifier for CertificateVerificationOverrideVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let std_result = self.main_verifier.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        );

        if let Some(embedder) = &self.embedder_verifier {
            let inter_slices: Vec<&[u8]> =
                intermediates.iter().map(CertificateDer::as_ref).collect();
            let host_str = server_name.to_str();
            match embedder.verify_server_cert(
                end_entity.as_ref(),
                &inter_slices,
                host_str.as_ref(),
                ocsp_response,
                std_result.is_ok(),
            ) {
                CertVerifyDecision::Allow => return Ok(ServerCertVerified::assertion()),
                CertVerifyDecision::Deny(reason) => return Err(rustls::Error::General(reason)),
                CertVerifyDecision::DeferToStandard => {}
            }
        }

        match std_result {
            Ok(verified) => Ok(verified),
            Err(err) => {
                if self.ignore_certificate_errors {
                    log::warn!(
                        "ignoring TLS certificate error for '{}': {err}",
                        server_name.to_str()
                    );
                    return Ok(ServerCertVerified::assertion());
                }
                if self.override_manager.has_override(end_entity.as_ref()) {
                    return Ok(ServerCertVerified::assertion());
                }
                self.override_manager.record_failure(
                    server_name.to_str().into_owned(),
                    end_entity.as_ref().to_vec(),
                );
                Err(err)
            }
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.main_verifier
            .verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.main_verifier
            .verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.main_verifier.supported_verify_schemes()
    }
}

/// Extracts `TlsHandshakeInfo` telemetry from a completed `rustls::ClientConnection`.
pub fn extract_handshake_info(conn: &rustls::ClientConnection) -> Option<TlsHandshakeInfo> {
    let protocol_version = conn.protocol_version().map(|v| format!("{v:?}"))?;
    let cipher_suite = conn
        .negotiated_cipher_suite()
        .map(|cs| format!("{:?}", cs.suite()))?;
    let kea_group_name = conn
        .negotiated_key_exchange_group()
        .map(|g| format!("{:?}", g.name()))
        .unwrap_or_default();
    let alpn_protocol = conn
        .alpn_protocol()
        .map(|p| String::from_utf8_lossy(p).into_owned());
    let certificate_chain_der = conn
        .peer_certificates()
        .map(|certs| certs.iter().map(|c| c.as_ref().to_vec()).collect())
        .unwrap_or_default();

    Some(TlsHandshakeInfo {
        protocol_version,
        cipher_suite,
        kea_group_name,
        signature_scheme_name: String::new(),
        alpn_protocol,
        certificate_chain_der,
        used_ech: false,
    })
}

fn build_main_verifier(
    ca_certificates: &CACertificates,
    use_webpki_roots: bool,
    provider: Arc<CryptoProvider>,
) -> Result<Arc<dyn ServerCertVerifier>, TlsConfigurationError> {
    let add_roots = |store: &mut RootCertStore,
                     roots: &[CertificateDer<'static>]|
     -> Result<(), TlsConfigurationError> {
        for cert in roots {
            store
                .add(cert.clone())
                .map_err(|err| TlsConfigurationError::InvalidDerCertificate(err.to_string()))?;
        }
        Ok(())
    };

    match ca_certificates {
        CACertificates::EmbedderRootsOnly(roots) | CACertificates::Override(roots) => {
            if roots.is_empty() {
                return Err(TlsConfigurationError::MissingEmbedderRoots);
            }
            let mut store = RootCertStore::empty();
            add_roots(&mut store, roots)?;
            let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
                Arc::new(store),
                provider,
            )
            .build()
            .map_err(|err| TlsConfigurationError::VerifierBuild(err.to_string()))?;
            Ok(verifier)
        }
        CACertificates::CombineWithWebPki(roots) => {
            let mut store = RootCertStore::empty();
            store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            add_roots(&mut store, roots)?;
            let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
                Arc::new(store),
                provider,
            )
            .build()
            .map_err(|err| TlsConfigurationError::VerifierBuild(err.to_string()))?;
            Ok(verifier)
        }
        CACertificates::CombineWithPlatform(roots) => {
            let mut probe = RootCertStore::empty();
            add_roots(&mut probe, roots)?;
            if cfg!(target_os = "android") {
                return Err(TlsConfigurationError::PlatformVerifierUnavailable(
                    "platform verifier requires JNI context on Android".to_string(),
                ));
            }
            let verifier = if roots.is_empty() {
                rustls_platform_verifier::Verifier::new(provider)
            } else {
                rustls_platform_verifier::Verifier::new_with_extra_roots(roots.clone(), provider)
            }
            .map_err(|err| TlsConfigurationError::PlatformVerifierUnavailable(err.to_string()))?;
            Ok(Arc::new(verifier))
        }
        CACertificates::Default => {
            if use_webpki_roots || cfg!(target_os = "android") {
                build_main_verifier(
                    &CACertificates::CombineWithWebPki(Vec::new()),
                    true,
                    provider,
                )
            } else {
                build_main_verifier(
                    &CACertificates::CombineWithPlatform(Vec::new()),
                    false,
                    provider,
                )
            }
        }
        CACertificates::CombineWithDefault(roots) => {
            if use_webpki_roots || cfg!(target_os = "android") {
                build_main_verifier(
                    &CACertificates::CombineWithWebPki(roots.clone()),
                    true,
                    provider,
                )
            } else {
                build_main_verifier(
                    &CACertificates::CombineWithPlatform(roots.clone()),
                    false,
                    provider,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgen::{
        BasicConstraints, Certificate, CertificateParams, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    };
    use rustls::pki_types::PrivatePkcs8KeyDer;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn credentials(expired: bool) -> (Certificate, Certificate, KeyPair) {
        let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "Clean-Room TLS Test Root");
        let ca_key = KeyPair::generate().unwrap();
        let issuer = rcgen::CertifiedIssuer::self_signed(params, ca_key).unwrap();

        let mut leaf_params = CertificateParams::new(vec!["localhost".into()]).unwrap();
        leaf_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "localhost");
        leaf_params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        if expired {
            leaf_params.not_before = rcgen::date_time_ymd(2000, 1, 1);
            leaf_params.not_after = rcgen::date_time_ymd(2001, 1, 1);
        }
        let key = KeyPair::generate().unwrap();
        let leaf = leaf_params.signed_by(&key, &issuer).unwrap();
        let ca: Certificate = issuer.as_ref().clone();
        (ca, leaf, key)
    }

    fn configuration(ca: &Certificate) -> TlsConfiguration {
        TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            ..Default::default()
        }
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

    fn handshake_info(
        client: ClientConfig,
        server: rustls::ServerConfig,
    ) -> Result<(rustls::HandshakeKind, TlsHandshakeInfo), rustls::Error> {
        let mut client = rustls::ClientConnection::new(
            Arc::new(client),
            ServerName::try_from("localhost").unwrap(),
        )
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
                let kind = client
                    .handshake_kind()
                    .ok_or_else(|| rustls::Error::General("missing handshake kind".into()))?;
                let info = extract_handshake_info(&client)
                    .ok_or_else(|| rustls::Error::General("missing handshake info".into()))?;
                return Ok((kind, info));
            }
        }
        Err(rustls::Error::General("handshake did not finish".into()))
    }

    #[derive(Debug)]
    struct ClientCertificate(Arc<rustls::sign::CertifiedKey>);

    impl ResolvesClientCert for ClientCertificate {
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
    struct HostVerifier {
        calls: Arc<AtomicUsize>,
        decision: CertVerifyDecision,
    }

    impl EmbedderCertVerifier for HostVerifier {
        fn verify_server_cert(
            &self,
            _end_entity_der: &[u8],
            _intermediates_der: &[&[u8]],
            server_name: &str,
            _ocsp_response: &[u8],
            _standard_verify_ok: bool,
        ) -> CertVerifyDecision {
            assert_eq!(server_name, "localhost");
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.decision.clone()
        }
    }

    #[test]
    fn pq_tls_prioritizes_x25519_mlkem768_and_reports_is_post_quantum_kea() {
        prewarm_tls();
        let (ca, leaf, key) = credentials(false);
        let config = configuration(&ca)
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        let (_, info) = handshake_info(config, server(&ca, &leaf, &key, false)).unwrap();
        assert_eq!(info.kea_group_name, "X25519MLKEM768");
        assert!(info.is_post_quantum_kea());
    }

    #[test]
    fn rejects_invalid_and_partial_malformed_root_bundles_fail_closed() {
        for bytes in [
            b"".as_slice(),
            b"not a certificate",
            b"-----BEGIN CERTIFICATE-----\nnot-base64\n-----END CERTIFICATE-----",
        ] {
            assert!(parse_root_certificates(bytes).is_err());
        }

        let (ca, _, _) = credentials(false);
        assert_eq!(
            parse_root_certificates(ca.pem().as_bytes()).unwrap(),
            vec![ca.der().clone()]
        );
        assert_eq!(
            parse_root_certificates(ca.der().as_ref()).unwrap(),
            vec![ca.der().clone()]
        );

        let mut broken = ca.pem().into_bytes();
        broken
            .extend_from_slice(b"\n-----BEGIN CERTIFICATE-----\n@@@\n-----END CERTIFICATE-----\n");
        assert!(parse_root_certificates(&broken).is_err());

        let invalid = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![CertificateDer::from(vec![
                0, 1, 2,
            ])]),
            ..Default::default()
        };
        assert!(
            invalid
                .create_config(CertificateErrorOverrideManager::new())
                .is_err()
        );

        let empty = TlsConfiguration {
            ca_certificates: CACertificates::EmbedderRootsOnly(vec![]),
            ..Default::default()
        };
        assert!(
            empty
                .create_config(CertificateErrorOverrideManager::new())
                .is_err()
        );
    }

    #[test]
    fn verifier_enforces_hostname_validity_embedder_deny_and_records_failures() {
        let (ca, leaf, key) = credentials(false);
        let override_mgr = CertificateErrorOverrideManager::new();
        let verifier = CertificateVerificationOverrideVerifier::try_new(
            CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
            false,
            override_mgr.clone(),
        )
        .unwrap();
        let now = UnixTime::since_unix_epoch(std::time::Duration::from_secs(1_790_000_000));
        assert!(
            verifier
                .verify_server_cert(
                    leaf.der(),
                    &[],
                    &ServerName::try_from("localhost").unwrap(),
                    &[],
                    now
                )
                .is_ok()
        );
        assert!(
            verifier
                .verify_server_cert(
                    leaf.der(),
                    &[],
                    &ServerName::try_from("wrong.example").unwrap(),
                    &[],
                    now
                )
                .is_err()
        );
        assert_eq!(override_mgr.certificates_failing_to_verify().len(), 1);

        let (expired_ca, expired, _) = credentials(true);
        let expired_verifier = CertificateVerificationOverrideVerifier::try_new(
            CACertificates::EmbedderRootsOnly(vec![expired_ca.der().clone()]),
            false,
            CertificateErrorOverrideManager::new(),
        )
        .unwrap();
        assert!(
            expired_verifier
                .verify_server_cert(
                    expired.der(),
                    &[],
                    &ServerName::try_from("localhost").unwrap(),
                    &[],
                    now
                )
                .is_err()
        );

        // EmbedderCertVerifier::Deny overrides ignore_certificate_errors = true!
        let calls = Arc::new(AtomicUsize::new(0));
        let mut cfg = configuration(&ca);
        cfg.ignore_certificate_errors = true;
        cfg.embedder_verifier = Some(Arc::new(HostVerifier {
            calls: Arc::clone(&calls),
            decision: CertVerifyDecision::Deny("host denied".into()),
        }));
        let client_cfg = cfg
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        assert!(handshake_info(client_cfg, server(&ca, &leaf, &key, false)).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // EmbedderCertVerifier::Allow accepts untrusted cert even without overrides
        let (other_ca, other_leaf, other_key) = credentials(false);
        let mut allow_cfg = configuration(&ca);
        allow_cfg.embedder_verifier = Some(Arc::new(HostVerifier {
            calls: Arc::clone(&calls),
            decision: CertVerifyDecision::Allow,
        }));
        let allow_client = allow_cfg
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        assert!(
            handshake_info(
                allow_client,
                server(&other_ca, &other_leaf, &other_key, false)
            )
            .is_ok()
        );
    }

    #[test]
    fn explicit_root_modes_and_mtls_client_resolver_work() {
        let (ca, leaf, key) = credentials(false);
        for policy in [
            RootTrustPolicy::EmbedderRootsOnly,
            RootTrustPolicy::EmbedderAndWebPki,
            RootTrustPolicy::EmbedderAndPlatform,
        ] {
            let cfg = TlsConfiguration {
                ca_certificates: CACertificates::from_policy(policy, vec![ca.der().clone()]),
                ..Default::default()
            };
            let client = cfg
                .create_config(CertificateErrorOverrideManager::new())
                .unwrap();
            assert!(handshake_info(client, server(&ca, &leaf, &key, false)).is_ok());
        }

        // mTLS client resolver
        let signing_key = rustls::sign::CertifiedKey::from_der(
            vec![leaf.der().clone()],
            PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
            &CRYPTO_PROVIDER_CACHE,
        )
        .unwrap();
        let resolver: Arc<dyn ResolvesClientCert> =
            Arc::new(ClientCertificate(Arc::new(signing_key)));
        let mut mtls_cfg = configuration(&ca);
        mtls_cfg.client_cert_resolver = Some(Arc::clone(&resolver));
        let client = mtls_cfg
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        assert!(Arc::ptr_eq(&client.client_auth_cert_resolver, &resolver));
        assert!(handshake_info(client, server(&ca, &leaf, &key, true)).is_ok());

        // Absent client identity fails closed against mutual TLS server
        mtls_cfg.client_cert_resolver = None;
        let no_auth_client = mtls_cfg
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        assert!(handshake_info(no_auth_client, server(&ca, &leaf, &key, true)).is_err());
    }
}
