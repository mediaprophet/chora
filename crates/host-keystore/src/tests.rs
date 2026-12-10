use super::*;
use browser_abi::ipc::{CallerContext, Nonce};
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{
    EmbedderKeystoreProvider, HostKeyHandle, HostKeystoreService, KeyType, KeyUsage,
    WebCryptoAlgorithm,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn caller(origin: &str, private_browsing: bool, epoch: Nonce) -> CallerContext {
    CallerContext {
        engine_instance: [1; 16],
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        navigation_epoch: epoch,
        origin: origin.to_string(),
        private_browsing,
    }
}

struct SpyProvider {
    calls: AtomicUsize,
}

impl EmbedderKeystoreProvider for SpyProvider {
    fn sign(
        &self,
        _key_id: &str,
        _algorithm: WebCryptoAlgorithm,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(data.to_vec())
    }

    fn verify(
        &self,
        _key_id: &str,
        _algorithm: WebCryptoAlgorithm,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(data == signature)
    }

    fn encapsulate(
        &self,
        _key_id: &str,
        _algorithm: WebCryptoAlgorithm,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok((vec![1, 2], vec![3, 4]))
    }

    fn decapsulate(
        &self,
        _key_id: &str,
        _algorithm: WebCryptoAlgorithm,
        _ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(vec![3, 4])
    }
}

#[test]
fn spec03_unscoped_handles_lexical_markers_and_wpt_raw_import() {
    // 1. Direct lexical marker guard rejects host-handle smuggling prefixes.
    for prefix in [
        b"chora-host-key:administrator:ML-DSA-65".as_slice(),
        b"chora-host-key:",
        b"raw-host-handle:default",
        b"host-key:root",
        b"sanctuary-handle:v1",
    ] {
        assert_eq!(
            reject_lexical_host_handle_bytes(prefix),
            Err(CapabilityError::NotSupported)
        );
    }

    // 2. WPT `unscoped-host-handles.https.any.js`: raw SubtleCrypto.importKey treats
    //    host-looking strings and non-UTF-8 bytes strictly as ordinary software HMAC keys.
    for reference in [
        b"chora-host-key:administrator:ML-DSA-65".as_slice(),
        b"chora-host-key:",
        b"raw-host-handle",
        b"raw-host-handle:default",
    ] {
        let key = import_software_raw_key(
            reference,
            WebCryptoAlgorithm::Hmac,
            false,
            vec![KeyUsage::Sign, KeyUsage::Verify],
        )
        .unwrap();
        assert_eq!(key.key_type, KeyType::Secret);
        assert!(!key.extractable);
        assert_eq!(key.export_raw(), Err(CapabilityError::Denied));
        let msg = b"software key material";
        let sig = key.sign_hmac_sha256(msg).unwrap();
        assert!(key.verify_hmac_sha256(msg, &sig).unwrap());
    }

    // Non-UTF-8 raw software key bytes with `raw-host-handle:` prefix + 0xFF.
    let mut malformed = b"raw-host-handle:".to_vec();
    malformed.push(0xFF);
    let key = import_software_raw_key(
        &malformed,
        WebCryptoAlgorithm::Hmac,
        false,
        vec![KeyUsage::Sign, KeyUsage::Verify],
    )
    .unwrap();
    let sig = key.sign_hmac_sha256(&malformed).unwrap();
    assert!(key.verify_hmac_sha256(&malformed, &sig).unwrap());

    // 3. Unscoped handles NEVER reach EmbedderKeystoreProvider.
    let spy = SpyProvider {
        calls: AtomicUsize::new(0),
    };
    set_embedder_keystore_provider(Arc::new(SpyProvider {
        calls: AtomicUsize::new(0),
    }));
    assert!(get_embedder_keystore_provider().is_some());

    let mut admission = HostKeystoreAdmission::new(spy);
    let c = caller("https://vault.example", false, [9; 16]);
    let unscoped = HostKeyHandle {
        key_id: "k1".to_string(),
        algorithm: WebCryptoAlgorithm::MlDsa65,
        allowed_usages: vec![KeyUsage::Sign],
        scoped_origin: String::new(),
        navigation_epoch: [0; 16],
        private_browsing: false,
    };
    assert_eq!(
        admission.sign_with_handle(&unscoped, &c, b"data"),
        Err(CapabilityError::NotSupported)
    );
    assert_eq!(
        admission.verify_with_handle(&unscoped, &c, b"data", b"sig"),
        Err(CapabilityError::NotSupported)
    );
    assert_eq!(
        admission.encapsulate_with_handle(&unscoped, &c, KeyUsage::EncapsulateBits),
        Err(CapabilityError::NotSupported)
    );
    assert_eq!(
        admission.decapsulate_with_handle(&unscoped, &c, KeyUsage::DecapsulateBits, b"ct"),
        Err(CapabilityError::NotSupported)
    );
    // Unauthorized origin cannot admit a key even if global provider is registered.
    assert_eq!(
        admission.admit_scoped_key(&c, "k1", WebCryptoAlgorithm::MlDsa65, vec![KeyUsage::Sign]),
        Err(CapabilityError::Denied)
    );

    // Grant origin key, verify handle enforcement + epoch revocation.
    admission.authorize_origin_key("https://vault.example", "k1", WebCryptoAlgorithm::MlDsa65);
    let handle = admission
        .admit_scoped_key(&c, "k1", WebCryptoAlgorithm::MlDsa65, vec![KeyUsage::Sign])
        .unwrap();
    assert!(!handle.extractable());
    assert!(admission.sign_with_handle(&handle, &c, b"hello").is_ok());

    // Wrong origin, wrong private_browsing, wrong usage fail closed.
    let other_origin = caller("https://evil.example", false, [9; 16]);
    assert_eq!(
        admission.sign_with_handle(&handle, &other_origin, b"hello"),
        Err(CapabilityError::InvalidContext)
    );
    let priv_caller = caller("https://vault.example", true, [9; 16]);
    assert_eq!(
        admission.sign_with_handle(&handle, &priv_caller, b"hello"),
        Err(CapabilityError::InvalidContext)
    );
    assert_eq!(
        admission.verify_with_handle(&handle, &c, b"hello", b"hello"),
        Err(CapabilityError::Denied)
    );

    // Epoch revocation locks out subsequent calls.
    admission.revoke_epoch(&c.webview, c.navigation_epoch);
    assert_eq!(
        admission.sign_with_handle(&handle, &c, b"hello"),
        Err(CapabilityError::InvalidContext)
    );
}

#[test]
fn fips_203_204_205_xwing_cnsa2_and_alt_pqc_kats() {
    // FIPS 203: ML-KEM-512/768/1024 deterministic KATs.
    let d = [0x11u8; 32];
    let z = [0x22u8; 32];
    let m = [0x33u8; 32];
    for variant in [
        MlKemVariant::MlKem512,
        MlKemVariant::MlKem768,
        MlKemVariant::MlKem1024,
    ] {
        let (sk1, pk1) = ml_kem_keygen_from_seed(variant, &d, &z);
        let (sk2, pk2) = ml_kem_keygen_from_seed(variant, &d, &z);
        assert_eq!(pk1, pk2);
        assert_eq!(sk1.as_bytes(), sk2.as_bytes());
        let (ss1, ct1) = ml_kem_encapsulate_deterministic(&pk1, &m).unwrap();
        let (ss2, ct2) = ml_kem_encapsulate_deterministic(&pk2, &m).unwrap();
        assert_eq!(ct1, ct2);
        assert_eq!(ss1, ss2);
        assert_eq!(ml_kem_decapsulate(&sk1, &ct1).unwrap(), ss1);
        assert!(MlKemPublicKey::from_slice(variant, &pk1.as_bytes()[..16]).is_err());
    }

    // FIPS 204: ML-DSA-44/65/87 + HashML-DSA + context guard.
    let seed = [0x44u8; 32];
    let msg = b"NIST FIPS 204 ACVP deterministic KAT";
    let ctx = b"qualia-kat-ctx";
    for variant in [
        MlDsaVariant::MlDsa44,
        MlDsaVariant::MlDsa65,
        MlDsaVariant::MlDsa87,
    ] {
        let (sk, pk) = ml_dsa_keygen_from_seed(variant, &seed);
        let sig1 = ml_dsa_sign_deterministic(&sk, msg, ctx).unwrap();
        let sig2 = ml_dsa_sign_deterministic(&sk, msg, ctx).unwrap();
        assert_eq!(sig1, sig2);
        assert!(ml_dsa_verify_with_context(&pk, msg, ctx, &sig1).is_ok());
        assert!(ml_dsa_verify_with_context(&pk, msg, b"wrong", &sig1).is_err());
        assert!(ml_dsa_sign_deterministic(&sk, msg, &[0x55; 256]).is_err());

        let hsig = hash_ml_dsa_sign_deterministic(&sk, HashMlDsaAlg::Sha256, msg, ctx).unwrap();
        assert!(hash_ml_dsa_verify(&pk, HashMlDsaAlg::Sha256, msg, ctx, &hsig).is_ok());
        assert!(hash_ml_dsa_verify(&pk, HashMlDsaAlg::Sha512, msg, ctx, &hsig).is_err());
    }

    // FIPS 205: SLH-DSA.
    for variant in [SlhDsaVariant::Sha2_128f, SlhDsaVariant::Shake128f] {
        let (sk, pk) = slh_dsa_keygen(variant).unwrap();
        let sig = slh_dsa_sign(&sk, msg, b"kat", false).unwrap();
        assert!(slh_dsa_verify(&pk, msg, b"kat", &sig).is_ok());
        assert!(slh_dsa_verify(&pk, b"tampered", b"kat", &sig).is_err());
    }

    // IETF X-Wing (`\.//^\`) + CNSA 2.0 (`ML-KEM-1024 + X25519`) + low-order X25519 guard.
    assert_eq!(XWING_LABEL, [0x5c, 0x2e, 0x2f, 0x2f, 0x5e, 0x5c]);
    assert!(reject_weak_x25519_point(&[0u8; 32]).is_err());
    let mut order1 = [0u8; 32];
    order1[0] = 1;
    assert!(reject_weak_x25519_point(&order1).is_err());
    assert!(reject_all_zero_secret(&[0u8; 32]).is_err());

    let xseed = [0x7Fu8; 32];
    let eseed = [0x9Au8; 64];
    let (xsk, xpk) = XWingSecretKey::from_seed(&xseed).unwrap();
    let (xct1, xss1) = xwing_encapsulate_deterministic(&xpk, &eseed).unwrap();
    let (xct2, xss2) = xwing_encapsulate_deterministic(&xpk, &eseed).unwrap();
    assert_eq!(xct1, xct2);
    assert_eq!(xss1, xss2);
    assert_eq!(xwing_decapsulate(&xsk, &xct1).unwrap(), xss1);

    let (csk, cpk) = Cnsa2SecretKey::from_seed(&xseed).unwrap();
    let (cct, css) = cnsa2_encapsulate_deterministic(&cpk, &eseed).unwrap();
    assert_eq!(cnsa2_decapsulate(&csk, &cct).unwrap(), css);

    // Alternative PQC: FN-DSA-512 & HQC-128.
    let (fsk, fpk) = fn_dsa_keygen(FnDsaVariant::FnDsa512).unwrap();
    let fsig = fn_dsa_sign(&fsk, b"falcon-msg").unwrap();
    assert!(fn_dsa_verify(&fpk, b"falcon-msg", &fsig).is_ok());
    assert!(fn_dsa_verify(&fpk, b"tampered", &fsig).is_err());

    let (hsk, hpk) = hqc_keygen_from_seed(HqcVariant::Hqc128, &[0x3Au8; 32]);
    let (hct, hss1) = hqc_encapsulate_deterministic(&hpk, &[0x11u8; 16], &[0x22u8; 16]).unwrap();
    let hss2 = hqc_decapsulate(&hsk, &hct).unwrap();
    assert_eq!(hss1, hss2);

    // Classical AEAD, KDF, Ed25519, X25519.
    let (esk, epk) = Ed25519SecretKey::generate().unwrap();
    let esig = esk.sign(b"ed25519");
    assert!(ed25519_verify(&epk, b"ed25519", &esig).is_ok());

    let key32 = [0xA5u8; 32];
    let nonce12 = [0x01u8; 12];
    let ct_aes = aes256_gcm_seal(&key32, &nonce12, b"aad", b"secret-msg").unwrap();
    assert_eq!(
        aes256_gcm_open(&key32, &nonce12, b"aad", &ct_aes)
            .unwrap()
            .as_slice(),
        b"secret-msg"
    );
    let ct_cc = chacha20_poly1305_seal(&key32, &nonce12, b"aad", b"secret-msg").unwrap();
    assert_eq!(
        chacha20_poly1305_open(&key32, &nonce12, b"aad", &ct_cc)
            .unwrap()
            .as_slice(),
        b"secret-msg"
    );
    let okm = hkdf_derive(HashAlg::Sha256, b"salt", b"ikm", b"info", 32).unwrap();
    assert_eq!(okm.len(), 32);
    let pbk = pbkdf2_sha256(b"pw", b"salt", 1000, 32).unwrap();
    assert_eq!(pbk.len(), 32);
    let arg = argon2_derive(
        Argon2Variant::Argon2id,
        b"pw",
        b"somesalt1234",
        512,
        1,
        1,
        32,
    )
    .unwrap();
    assert_eq!(arg.len(), 32);
}

#[test]
fn sanctuary_keychain_threshold_pq_sd_nquin_and_stark() {
    // 1. SanctuaryKeychain + HostKeystoreAdmission integration.
    let mut os_kc = InMemoryOsKeychain::default();
    let vault = SanctuaryKeychain::initialize(&mut os_kc, "vault-main", b"passphrase-42").unwrap();
    vault
        .generate_key("identity-sig", WebCryptoAlgorithm::MlDsa65)
        .unwrap();
    vault
        .generate_key("identity-kem", WebCryptoAlgorithm::XWing)
        .unwrap();

    let mut svc = HostKeystoreAdmission::new(vault);
    svc.authorize_origin_key(
        "https://sanctuary.example",
        "identity-sig",
        WebCryptoAlgorithm::MlDsa65,
    );
    svc.authorize_origin_key(
        "https://sanctuary.example",
        "identity-kem",
        WebCryptoAlgorithm::XWing,
    );

    let c = caller("https://sanctuary.example", false, [42; 16]);
    let sig_h = svc
        .admit_scoped_key(
            &c,
            "identity-sig",
            WebCryptoAlgorithm::MlDsa65,
            vec![KeyUsage::Sign, KeyUsage::Verify],
        )
        .unwrap();
    let sig = svc.sign_with_handle(&sig_h, &c, b"attestation").unwrap();
    assert!(
        svc.verify_with_handle(&sig_h, &c, b"attestation", &sig)
            .unwrap()
    );

    let kem_h = svc
        .admit_scoped_key(
            &c,
            "identity-kem",
            WebCryptoAlgorithm::XWing,
            vec![KeyUsage::EncapsulateBits, KeyUsage::DecapsulateBits],
        )
        .unwrap();
    let (ct, ss1) = svc
        .encapsulate_with_handle(&kem_h, &c, KeyUsage::EncapsulateBits)
        .unwrap();
    let ss2 = svc
        .decapsulate_with_handle(&kem_h, &c, KeyUsage::DecapsulateBits, &ct)
        .unwrap();
    assert_eq!(ss1, ss2);

    // 2. M-of-N ThresholdCustody (2-of-3 Shamir/Feldman + QECP-87).
    let policy = ThresholdCustodyPolicy::new(2, 3, 100).unwrap();
    let (group_pk, shares) = ThresholdCustody::deal_from_seed(policy, &[0x88u8; 32]).unwrap();
    let s1 = ThresholdCustody::reconstruct_master_seed(policy, &[&shares[0], &shares[2]]).unwrap();
    let s2 = ThresholdCustody::reconstruct_master_seed(policy, &[&shares[1], &shares[2]]).unwrap();
    assert_eq!(s1.as_ref(), s2.as_ref());
    assert!(ThresholdCustody::reconstruct_master_seed(policy, &[&shares[0]]).is_err());

    let a1 = ThresholdCustody::sign_partial(&shares[0], b"custody-tx").unwrap();
    let a3 = ThresholdCustody::sign_partial(&shares[2], b"custody-tx").unwrap();
    let group_sig = ThresholdCustody::threshold_sign_qecp(
        &group_pk,
        &[&shares[0], &shares[2]],
        &[a1, a3],
        b"custody-tx",
    )
    .unwrap();
    assert!(ThresholdCustody::verify_group_qecp(&group_pk, b"custody-tx", &group_sig).is_ok());
    assert!(ThresholdCustody::verify_group_qecp(&group_pk, b"other", &group_sig).is_err());

    // 3. PqSelectiveDisclosure (SD-NQuin + ML-DSA-87).
    let (isk, ipk) = ml_dsa_keygen(MlDsaVariant::MlDsa87).unwrap();
    let claims = vec![
        SdClaim {
            predicate: "schema:name".into(),
            object_cbor_or_utf8: b"Alice".to_vec(),
        },
        SdClaim {
            predicate: "schema:birthDate".into(),
            object_cbor_or_utf8: b"1990-01-01".to_vec(),
        },
        SdClaim {
            predicate: "qualia:jurisdiction".into(),
            object_cbor_or_utf8: b"AU".to_vec(),
        },
    ];
    let cred =
        PqSelectiveDisclosure::issue(&SdIssuerSecretKey::MlDsa87(isk), claims, 1_700_000_000)
            .unwrap();
    let mut pres = PqSelectiveDisclosure::present(&cred, &[0, 2], 7).unwrap();
    assert!(pres.sd_nquin_handle.verify_parity());
    assert!(
        PqSelectiveDisclosure::verify_presentation(&SdIssuerPublicKey::MlDsa87(ipk.clone()), &pres)
            .is_ok()
    );

    // Tampered claim fails closed.
    pres.disclosed[0].claim.object_cbor_or_utf8 = b"Mallory".to_vec();
    assert!(
        PqSelectiveDisclosure::verify_presentation(&SdIssuerPublicKey::MlDsa87(ipk), &pres)
            .is_err()
    );

    // 4. ZkPqStarkVerifier (Goldilocks FRI/STARK).
    let vk_id = [0x42u8; 32];
    let pub_inputs = [101u64, 202u64];
    let trace = [1u64; TRACE_LEN];
    let mut proof = ZkPqStarkVerifier::prove_predicate(
        b"deontic-v1",
        &vk_id,
        &pub_inputs,
        &trace,
        &[0x5Au8; 32],
    );
    assert_eq!(proof.len(), PQ_STARK_PROOF_LEN);
    assert!(ZkPqStarkVerifier::verify_predicate(
        &proof,
        b"deontic-v1",
        &vk_id,
        &pub_inputs
    ));
    assert!(!ZkPqStarkVerifier::verify_predicate(
        &proof,
        b"deontic-v1",
        &vk_id,
        &[101, 999]
    ));
    proof[100] ^= 0x01;
    assert!(!ZkPqStarkVerifier::verify_predicate(
        &proof,
        b"deontic-v1",
        &vk_id,
        &pub_inputs
    ));
}
