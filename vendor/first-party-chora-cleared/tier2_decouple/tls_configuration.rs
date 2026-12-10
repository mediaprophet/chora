// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

use net::connector::{
    CACertificates, CertificateErrorOverrideManager, CertificateVerificationOverrideVerifier,
    EmbedderCertDecision, EmbedderCertVerifier, RootTrustPolicy, TlsConfiguration,
    parse_root_certificates,
};
use rcgen::{
    BasicConstraints, Certificate, CertificateParams, ExtendedKeyUsagePurpose, IsCa, KeyPair,
};
use rustls::client::danger::ServerCertVerifier;
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use std::io::Cursor;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn credentials(expired: bool) -> (Certificate, Certificate, KeyPair) {
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params
        .distinguished_name
        .push(rcgen::DnType::CommonName, "Chora TLS test root");
    let ca_key = KeyPair::generate().unwrap();
    let ca = params.self_signed(&ca_key).unwrap();
    let mut params = CertificateParams::new(vec!["localhost".into()]).unwrap();
    params
        .distinguished_name
        .push(rcgen::DnType::CommonName, "localhost");
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    if expired {
        params.not_before = rcgen::date_time_ymd(2000, 1, 1);
        params.not_after = rcgen::date_time_ymd(2001, 1, 1);
    }
    let key = KeyPair::generate().unwrap();
    let leaf = params.signed_by(&key, &ca, &ca_key).unwrap();
    (ca, leaf, key)
}

fn configuration(ca: &Certificate) -> TlsConfiguration {
    TlsConfiguration {
        ca_certificates: CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
        ..Default::default()
    }
}

fn verifier(ca: &Certificate) -> CertificateVerificationOverrideVerifier {
    CertificateVerificationOverrideVerifier::try_new(
        CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]),
        false,
        CertificateErrorOverrideManager::new(),
    )
    .unwrap()
}

#[test]
fn preserves_explicit_trust_modes() {
    assert!(matches!(
        CACertificates::from_policy(RootTrustPolicy::EmbedderAndWebPki, vec![]),
        CACertificates::CombineWithWebPki(_)
    ));
    assert!(matches!(
        CACertificates::from_policy(RootTrustPolicy::EmbedderAndPlatform, vec![]),
        CACertificates::CombineWithPlatform(_)
    ));
    assert!(matches!(
        CACertificates::from_policy(RootTrustPolicy::EmbedderRootsOnly, vec![]),
        CACertificates::EmbedderRootsOnly(_)
    ));
}

#[test]
fn rejects_invalid_roots_instead_of_silently_discarding_them() {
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
    broken.extend_from_slice(b"\n-----BEGIN CERTIFICATE-----\n@@@\n-----END CERTIFICATE-----\n");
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
fn custom_ca_still_enforces_hostname_validity_and_chain() {
    let (ca, leaf, _) = credentials(false);
    let verifier = verifier(&ca);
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
    let (_, unrelated, _) = credentials(false);
    assert!(
        verifier
            .verify_server_cert(
                unrelated.der(),
                &[],
                &ServerName::try_from("localhost").unwrap(),
                &[],
                now
            )
            .is_err()
    );
    let (expired_ca, expired, _) = credentials(true);
    assert!(
        self::verifier(&expired_ca)
            .verify_server_cert(
                expired.der(),
                &[],
                &ServerName::try_from("localhost").unwrap(),
                &[],
                now
            )
            .is_err()
    );
}

#[derive(Debug)]
struct ClientCertificate(Arc<rustls::sign::CertifiedKey>);
impl rustls::client::ResolvesClientCert for ClientCertificate {
    fn resolve(
        &self,
        _hints: &[&[u8]],
        _schemes: &[rustls::SignatureScheme],
    ) -> Option<Arc<rustls::sign::CertifiedKey>> {
        Some(self.0.clone())
    }
    fn has_certs(&self) -> bool {
        true
    }
}

fn server(
    ca: &Certificate,
    leaf: &Certificate,
    key: &KeyPair,
    mutual: bool,
) -> rustls::ServerConfig {
    let builder =
        rustls::ServerConfig::builder_with_provider(net::connector::CRYPTO_PROVIDER_CACHE.clone())
            .with_safe_default_protocol_versions()
            .unwrap();
    let builder = if mutual {
        let mut roots = rustls::RootCertStore::empty();
        roots.add(ca.der().clone()).unwrap();
        builder.with_client_cert_verifier(
            rustls::server::WebPkiClientVerifier::builder_with_provider(
                roots.into(),
                net::connector::CRYPTO_PROVIDER_CACHE.clone(),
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

fn handshake_kind(
    client: rustls::ClientConfig,
    server: rustls::ServerConfig,
) -> Result<rustls::HandshakeKind, rustls::Error> {
    let mut client =
        rustls::ClientConnection::new(Arc::new(client), ServerName::try_from("localhost").unwrap())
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
            return client
                .handshake_kind()
                .ok_or_else(|| rustls::Error::General("Missing handshake kind".into()));
        }
    }
    Err(rustls::Error::General("Handshake did not finish".into()))
}

fn handshake(
    client: rustls::ClientConfig,
    server: rustls::ServerConfig,
) -> Result<(), rustls::Error> {
    handshake_kind(client, server).map(|_| ())
}

#[test]
fn completes_tls_handshake_with_custom_ca_and_rejects_untrusted_chain() {
    let (ca, leaf, key) = credentials(false);
    let config = configuration(&ca)
        .create_config(CertificateErrorOverrideManager::new())
        .unwrap();
    assert!(handshake(config, server(&ca, &leaf, &key, false)).is_ok());
    let (unrelated_ca, _, _) = credentials(false);
    let config = configuration(&unrelated_ca)
        .create_config(CertificateErrorOverrideManager::new())
        .unwrap();
    assert!(handshake(config, server(&ca, &leaf, &key, false)).is_err());
}

#[test]
fn explicit_root_modes_accept_configured_ca_without_using_default_preference() {
    let (ca, leaf, key) = credentials(false);
    let policies = [
        RootTrustPolicy::EmbedderRootsOnly,
        RootTrustPolicy::EmbedderAndWebPki,
        RootTrustPolicy::EmbedderAndPlatform,
    ];
    for policy in policies {
        let configuration = TlsConfiguration {
            ca_certificates: CACertificates::from_policy(policy.clone(), vec![ca.der().clone()]),
            ..Default::default()
        };
        let result = configuration.create_config(CertificateErrorOverrideManager::new());
        if cfg!(target_os = "android") && policy == RootTrustPolicy::EmbedderAndPlatform {
            assert!(result.is_err());
        } else {
            let handshake_result = handshake(result.unwrap(), server(&ca, &leaf, &key, false));
            assert!(handshake_result.is_ok(), "{policy:?}: {handshake_result:?}");
        }
    }
}

#[test]
fn client_resolver_reaches_mtls_handshake_and_absent_identity_is_denied() {
    let (ca, leaf, key) = credentials(false);
    let mut configuration = configuration(&ca);
    let signing_key = rustls::sign::CertifiedKey::from_der(
        vec![leaf.der().clone()],
        PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
        &net::connector::CRYPTO_PROVIDER_CACHE,
    )
    .unwrap();
    let resolver: Arc<dyn rustls::client::ResolvesClientCert> =
        Arc::new(ClientCertificate(Arc::new(signing_key)));
    configuration.client_cert_resolver = Some(resolver.clone());
    let config = configuration
        .create_config(CertificateErrorOverrideManager::new())
        .unwrap();
    assert!(Arc::ptr_eq(&config.client_auth_cert_resolver, &resolver));
    assert!(handshake(config, server(&ca, &leaf, &key, true)).is_ok());
    configuration.client_cert_resolver = None;
    let config = configuration
        .create_config(CertificateErrorOverrideManager::new())
        .unwrap();
    assert!(handshake(config, server(&ca, &leaf, &key, true)).is_err());
}

#[derive(Debug)]
struct HostVerifier {
    calls: Arc<AtomicUsize>,
    deny: bool,
}
impl EmbedderCertVerifier for HostVerifier {
    fn verify_server_cert(
        &self,
        _leaf: &[u8],
        _intermediates: &[&[u8]],
        name: &str,
        _ocsp: &[u8],
        standard: Result<(), String>,
    ) -> EmbedderCertDecision {
        assert_eq!(name, "localhost");
        assert!(standard.is_ok());
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.deny {
            EmbedderCertDecision::Deny("test host denial".into())
        } else {
            EmbedderCertDecision::DeferToStandard
        }
    }
}

#[test]
fn configured_host_verifier_is_called_and_denial_fails_handshake() {
    let (ca, leaf, key) = credentials(false);
    let calls = Arc::new(AtomicUsize::new(0));
    for deny in [false, true] {
        let mut configuration = configuration(&ca);
        configuration.embedder_verifier = Some(Arc::new(HostVerifier {
            calls: calls.clone(),
            deny,
        }));
        let config = configuration
            .create_config(CertificateErrorOverrideManager::new())
            .unwrap();
        assert_eq!(
            handshake(config, server(&ca, &leaf, &key, false)).is_err(),
            deny
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn prepared_tls_configs_keep_profile_certificate_overrides_separate() {
    let (ca, _, _) = credentials(false);
    let prepared = configuration(&ca).prepare().unwrap();
    let (untrusted_ca, untrusted_leaf, key) = credentials(false);
    let public_overrides = CertificateErrorOverrideManager::new();
    public_overrides.add_override(untrusted_leaf.der());
    let public = prepared.create_config(public_overrides);
    let private = prepared.create_config(CertificateErrorOverrideManager::new());
    assert!(handshake(public, server(&untrusted_ca, &untrusted_leaf, &key, false)).is_ok());
    assert!(handshake(private, server(&untrusted_ca, &untrusted_leaf, &key, false)).is_err());
}

#[test]
fn prepared_profiles_have_independent_tls_resumption_stores() {
    let (ca, leaf, key) = credentials(false);
    let prepared = configuration(&ca).prepare().unwrap();
    let public = prepared.create_config(CertificateErrorOverrideManager::new());
    let private = prepared.create_config(CertificateErrorOverrideManager::new());
    let server = server(&ca, &leaf, &key, false);
    assert_ne!(
        handshake_kind(public.clone(), server.clone()).unwrap(),
        rustls::HandshakeKind::Resumed
    );
    // A private handshake must not consume or replace the public profile's tickets.
    assert_ne!(
        handshake_kind(private, server.clone()).unwrap(),
        rustls::HandshakeKind::Resumed
    );
    assert_eq!(
        handshake_kind(public, server).unwrap(),
        rustls::HandshakeKind::Resumed
    );
}

#[test]
fn replaced_roots_change_new_handshakes_but_preserve_acquired_snapshots() {
    let (old_ca, old_leaf, old_key) = credentials(false);
    let (new_ca, new_leaf, new_key) = credentials(false);
    let old = configuration(&old_ca).prepare().unwrap();
    let acquired = old.create_config(CertificateErrorOverrideManager::new());
    let replacement = old
        .with_root_certificates(CACertificates::EmbedderRootsOnly(vec![
            new_ca.der().clone(),
        ]))
        .unwrap();
    assert!(handshake(acquired, server(&old_ca, &old_leaf, &old_key, false)).is_ok());
    assert!(
        handshake(
            replacement.create_config(CertificateErrorOverrideManager::new()),
            server(&old_ca, &old_leaf, &old_key, false),
        )
        .is_err()
    );
    assert!(
        handshake(
            replacement.create_config(CertificateErrorOverrideManager::new()),
            server(&new_ca, &new_leaf, &new_key, false),
        )
        .is_ok()
    );
}

#[test]
fn root_reload_retains_host_verifier_and_client_identity() {
    let (ca, leaf, key) = credentials(false);
    let calls = Arc::new(AtomicUsize::new(0));
    let identity = rustls::sign::CertifiedKey::from_der(
        vec![leaf.der().clone()],
        PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
        &net::connector::CRYPTO_PROVIDER_CACHE,
    )
    .unwrap();
    let resolver: Arc<dyn rustls::client::ResolvesClientCert> =
        Arc::new(ClientCertificate(Arc::new(identity)));
    let mut configuration = configuration(&ca);
    configuration.client_cert_resolver = Some(resolver.clone());
    configuration.embedder_verifier = Some(Arc::new(HostVerifier {
        calls: calls.clone(),
        deny: false,
    }));
    let prepared = configuration
        .prepare()
        .unwrap()
        .with_root_certificates(CACertificates::EmbedderRootsOnly(vec![ca.der().clone()]))
        .unwrap();
    let config = prepared.create_config(CertificateErrorOverrideManager::new());
    assert!(Arc::ptr_eq(&config.client_auth_cert_resolver, &resolver));
    assert!(handshake(config, server(&ca, &leaf, &key, true)).is_ok());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
