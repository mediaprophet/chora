// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Hybrid Post-Quantum Cryptographic Signature Engine (`QECP` v1: `Ed25519 + ML-DSA-87` / `ML-DSA-65`).
//!
//! Built directly on `ed25519-dalek 3.0.0` (`verify_strict` + `is_weak` rejection) and
//! `fips204 0.4.6` (`ML-DSA-87` / `ML-DSA-65` with context `b"QECP-V1"`), eliminating
//! `ed25519-dalek 2.2` (`RUSTSEC-2026-0620`).

use crate::error::BridgeError;
use core::fmt;
use ed25519_dalek::{Signature as EdSignature, Signer as EdSigner, SigningKey, VerifyingKey};
use fips204::traits::{KeyGen, SerDes, Signer as MlDsaSigner, Verifier as MlDsaVerifier};
use fips204::{ml_dsa_65, ml_dsa_87};
use host_keystore::fill_os_random;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

pub const QECP_ENVELOPE_VERSION: u16 = 1;
pub const QECP_CONTEXT: &[u8] = b"QECP-V1";
pub const QECP_WIRE_MAGIC: [u8; 4] = *b"QECP";
pub const QECP_PUBKEY_MAGIC: [u8; 4] = *b"QPK1";
pub const CBOR_LD_TAG: [u8; 3] = [0xD9, 0x05, 0x01];

pub const ED25519_PK_LEN: usize = 32;
pub const ED25519_SIG_LEN: usize = 64;
pub const ML_DSA_87_PK_LEN: usize = fips204::ml_dsa_87::PK_LEN;
pub const ML_DSA_87_SK_LEN: usize = fips204::ml_dsa_87::SK_LEN;
pub const ML_DSA_87_SIG_LEN: usize = fips204::ml_dsa_87::SIG_LEN;
pub const ML_DSA_65_PK_LEN: usize = fips204::ml_dsa_65::PK_LEN;
pub const ML_DSA_65_SK_LEN: usize = fips204::ml_dsa_65::SK_LEN;
pub const ML_DSA_65_SIG_LEN: usize = fips204::ml_dsa_65::SIG_LEN;

const _: () = assert!(ML_DSA_87_PK_LEN == 2592);
const _: () = assert!(ML_DSA_87_SIG_LEN == 4627);
const _: () = assert!(ML_DSA_65_PK_LEN == 1952);
const _: () = assert!(ML_DSA_65_SIG_LEN == 3309);

/// Cryptographic agility suite selector for QECP hybrid signatures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum QecpAlgorithm {
    /// Default CNSA 2.0 Level-5 hybrid suite (`Ed25519 + ML-DSA-87`).
    #[default]
    Ed25519MlDsa87,
    /// NIST Level-3 crypto-agility hybrid suite (`Ed25519 + ML-DSA-65`).
    Ed25519MlDsa65,
}

impl QecpAlgorithm {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ed25519MlDsa87 => "Ed25519+ML-DSA-87",
            Self::Ed25519MlDsa65 => "Ed25519+ML-DSA-65",
        }
    }

    pub const fn wire_tag(self) -> u8 {
        match self {
            Self::Ed25519MlDsa87 => 0x01,
            Self::Ed25519MlDsa65 => 0x02,
        }
    }

    pub fn from_wire_tag(tag: u8) -> Result<Self, BridgeError> {
        match tag {
            0x01 => Ok(Self::Ed25519MlDsa87),
            0x02 => Ok(Self::Ed25519MlDsa65),
            other => Err(BridgeError::QecpVerificationFailed(format!(
                "unsupported QECP algorithm wire tag {other:#04x}"
            ))),
        }
    }

    pub const fn mldsa_pk_len(self) -> usize {
        match self {
            Self::Ed25519MlDsa87 => ML_DSA_87_PK_LEN,
            Self::Ed25519MlDsa65 => ML_DSA_65_PK_LEN,
        }
    }

    pub const fn mldsa_sig_len(self) -> usize {
        match self {
            Self::Ed25519MlDsa87 => ML_DSA_87_SIG_LEN,
            Self::Ed25519MlDsa65 => ML_DSA_65_SIG_LEN,
        }
    }
}

/// Hybrid QECP public key combining a 32-byte non-weak Ed25519 verifying key with an ML-DSA key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QecpPublicKey {
    pub algorithm: QecpAlgorithm,
    pub ed25519_public_key: Vec<u8>,
    pub mldsa_public_key: Vec<u8>,
}

impl QecpPublicKey {
    pub fn validate(&self) -> Result<(), BridgeError> {
        if self.ed25519_public_key.len() != ED25519_PK_LEN {
            return Err(BridgeError::QecpKeyRejected(format!(
                "invalid Ed25519 public key length: expected {}, got {}",
                ED25519_PK_LEN,
                self.ed25519_public_key.len()
            )));
        }
        if self.mldsa_public_key.len() != self.algorithm.mldsa_pk_len() {
            return Err(BridgeError::QecpKeyRejected(format!(
                "invalid {} public key length: expected {}, got {}",
                self.algorithm.as_str(),
                self.algorithm.mldsa_pk_len(),
                self.mldsa_public_key.len()
            )));
        }
        let ed_arr: [u8; ED25519_PK_LEN] =
            self.ed25519_public_key.as_slice().try_into().map_err(|_| {
                BridgeError::QecpKeyRejected("Ed25519 public key slice length error".into())
            })?;
        let vk = VerifyingKey::from_bytes(&ed_arr)
            .map_err(|e| BridgeError::QecpKeyRejected(format!("malformed Ed25519 key: {e}")))?;
        if vk.is_weak() {
            return Err(BridgeError::QecpKeyRejected(
                "rejected weak small-order Ed25519 public key".into(),
            ));
        }
        match self.algorithm {
            QecpAlgorithm::Ed25519MlDsa87 => {
                let arr: [u8; ML_DSA_87_PK_LEN] =
                    self.mldsa_public_key.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-87 public key length mismatch".into())
                    })?;
                ml_dsa_87::PublicKey::try_from_bytes(arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("malformed ML-DSA-87 public key: {e}"))
                })?;
            }
            QecpAlgorithm::Ed25519MlDsa65 => {
                let arr: [u8; ML_DSA_65_PK_LEN] =
                    self.mldsa_public_key.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-65 public key length mismatch".into())
                    })?;
                ml_dsa_65::PublicKey::try_from_bytes(arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("malformed ML-DSA-65 public key: {e}"))
                })?;
            }
        }
        Ok(())
    }

    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"QECP-PK-FP-V1");
        h.update([self.algorithm.wire_tag()]);
        h.update(&self.ed25519_public_key);
        h.update(&self.mldsa_public_key);
        h.finalize().into()
    }

    pub fn fingerprint_hex(&self) -> String {
        hex_encode(&self.fingerprint_sha256())
    }

    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(5 + self.ed25519_public_key.len() + self.mldsa_public_key.len());
        out.extend_from_slice(&QECP_PUBKEY_MAGIC);
        out.push(self.algorithm.wire_tag());
        out.extend_from_slice(&self.ed25519_public_key);
        out.extend_from_slice(&self.mldsa_public_key);
        out
    }

    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, BridgeError> {
        if bytes.len() < 5 || bytes[0..4] != QECP_PUBKEY_MAGIC {
            return Err(BridgeError::QecpKeyRejected(
                "invalid QECP public key header magic (expected QPK1)".into(),
            ));
        }
        let algorithm = QecpAlgorithm::from_wire_tag(bytes[4])?;
        let expected_len = 5 + ED25519_PK_LEN + algorithm.mldsa_pk_len();
        if bytes.len() != expected_len {
            return Err(BridgeError::QecpKeyRejected(format!(
                "invalid QECP public key wire length: expected {expected_len}, got {}",
                bytes.len()
            )));
        }
        let pk = Self {
            algorithm,
            ed25519_public_key: bytes[5..5 + ED25519_PK_LEN].to_vec(),
            mldsa_public_key: bytes[5 + ED25519_PK_LEN..].to_vec(),
        };
        pk.validate()?;
        Ok(pk)
    }

    pub fn to_hex(&self) -> String {
        hex_encode(&self.to_wire_bytes())
    }

    pub fn from_hex(hex_str: &str) -> Result<Self, BridgeError> {
        let raw = hex_decode(hex_str)?;
        Self::from_wire_bytes(&raw)
    }
}

/// Hybrid Post-Quantum QECP signing keypair (`Ed25519` + `ML-DSA-87` / `ML-DSA-65`).
///
/// All secret seeds and private key bytes are held inside [`Zeroizing`] containers.
pub struct QecpKeypair {
    algorithm: QecpAlgorithm,
    ed25519_seed: Zeroizing<[u8; 32]>,
    mldsa_sk_bytes: Zeroizing<Vec<u8>>,
    public_key: QecpPublicKey,
}

impl fmt::Debug for QecpKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QecpKeypair")
            .field("algorithm", &self.algorithm)
            .field("fingerprint", &self.fingerprint_hex())
            .field("secrets", &"[REDACTED]")
            .finish()
    }
}

impl QecpKeypair {
    pub fn generate() -> Result<Self, BridgeError> {
        Self::generate_for_algorithm(QecpAlgorithm::Ed25519MlDsa87)
    }

    pub fn generate_for_algorithm(alg: QecpAlgorithm) -> Result<Self, BridgeError> {
        let mut ed_seed = Zeroizing::new([0u8; 32]);
        let mut ml_seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut ed_seed[..])
            .map_err(|e| BridgeError::QecpKeyRejected(format!("OS CSPRNG failure: {e}")))?;
        fill_os_random(&mut ml_seed[..])
            .map_err(|e| BridgeError::QecpKeyRejected(format!("OS CSPRNG failure: {e}")))?;
        Self::from_seed_pair_for_algorithm(alg, &ed_seed, &ml_seed)
    }

    pub fn from_seed_pair(
        ed25519_seed: [u8; 32],
        mldsa_seed: [u8; 32],
    ) -> Result<Self, BridgeError> {
        Self::from_seed_pair_for_algorithm(
            QecpAlgorithm::Ed25519MlDsa87,
            &ed25519_seed,
            &mldsa_seed,
        )
    }

    pub fn from_seed_pair_for_algorithm(
        alg: QecpAlgorithm,
        ed25519_seed: &[u8; 32],
        mldsa_seed: &[u8; 32],
    ) -> Result<Self, BridgeError> {
        let ed25519_sk = SigningKey::from_bytes(ed25519_seed);
        let ed_vk = ed25519_sk.verifying_key();
        if ed_vk.is_weak() {
            return Err(BridgeError::QecpKeyRejected(
                "derived Ed25519 verifying key is weak/small-order".into(),
            ));
        }
        let (mldsa_pk_bytes, mldsa_sk_bytes) = match alg {
            QecpAlgorithm::Ed25519MlDsa87 => {
                let (pk, sk) = ml_dsa_87::KG::keygen_from_seed(mldsa_seed);
                let sk_bytes = Zeroizing::new(sk.into_bytes().to_vec());
                (pk.into_bytes().to_vec(), sk_bytes)
            }
            QecpAlgorithm::Ed25519MlDsa65 => {
                let (pk, sk) = ml_dsa_65::KG::keygen_from_seed(mldsa_seed);
                let sk_bytes = Zeroizing::new(sk.into_bytes().to_vec());
                (pk.into_bytes().to_vec(), sk_bytes)
            }
        };
        let public_key = QecpPublicKey {
            algorithm: alg,
            ed25519_public_key: ed_vk.to_bytes().to_vec(),
            mldsa_public_key: mldsa_pk_bytes,
        };
        public_key.validate()?;
        Ok(Self {
            algorithm: alg,
            ed25519_seed: Zeroizing::new(*ed25519_seed),
            mldsa_sk_bytes,
            public_key,
        })
    }

    pub fn derive_for_identity(
        domain_context: &str,
        signer_did: &str,
        secret_material: &[u8],
    ) -> Result<Self, BridgeError> {
        let mut h_ed = Sha256::new();
        h_ed.update(b"QECP-KDF-ED25519-V1|");
        h_ed.update(domain_context.as_bytes());
        h_ed.update(b"|");
        h_ed.update(signer_did.as_bytes());
        h_ed.update(b"|");
        h_ed.update(secret_material);
        let ed_seed = Zeroizing::new(h_ed.finalize().into());

        let mut h_ml = Sha256::new();
        h_ml.update(b"QECP-KDF-MLDSA87-V1|");
        h_ml.update(domain_context.as_bytes());
        h_ml.update(b"|");
        h_ml.update(signer_did.as_bytes());
        h_ml.update(b"|");
        h_ml.update(secret_material);
        let ml_seed = Zeroizing::new(h_ml.finalize().into());

        Self::from_seed_pair_for_algorithm(QecpAlgorithm::Ed25519MlDsa87, &ed_seed, &ml_seed)
    }

    pub fn algorithm(&self) -> QecpAlgorithm {
        self.algorithm
    }

    pub fn public_key(&self) -> &QecpPublicKey {
        &self.public_key
    }

    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        self.public_key.fingerprint_sha256()
    }

    pub fn fingerprint_hex(&self) -> String {
        self.public_key.fingerprint_hex()
    }

    pub fn sign(
        &self,
        domain_label: &str,
        signer_did: &str,
        payload: &[u8],
    ) -> Result<QecpSignatureEnvelope, BridgeError> {
        self.sign_internal(domain_label, signer_did, payload, None)
    }

    pub fn sign_deterministic(
        &self,
        domain_label: &str,
        signer_did: &str,
        payload: &[u8],
    ) -> Result<QecpSignatureEnvelope, BridgeError> {
        self.sign_internal(domain_label, signer_did, payload, Some(&[0u8; 32]))
    }

    fn sign_internal(
        &self,
        domain_label: &str,
        signer_did: &str,
        payload: &[u8],
        deterministic_seed: Option<&[u8; 32]>,
    ) -> Result<QecpSignatureEnvelope, BridgeError> {
        if domain_label.trim().is_empty() || signer_did.trim().is_empty() {
            return Err(BridgeError::QecpVerificationFailed(
                "QECP signing requires non-empty domain_label and signer_did".into(),
            ));
        }
        let signed_digest_sha256 = sha256_bytes(payload);
        let transcript = build_qecp_transcript(
            self.algorithm,
            domain_label,
            signer_did,
            &signed_digest_sha256,
        );
        let ed_sk = SigningKey::from_bytes(&self.ed25519_seed);
        let ed_sig = ed_sk.sign(&transcript);

        let mldsa_signature = match self.algorithm {
            QecpAlgorithm::Ed25519MlDsa87 => {
                let sk_arr: [u8; ML_DSA_87_SK_LEN] =
                    self.mldsa_sk_bytes.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-87 SK length error".into())
                    })?;
                let sk = ml_dsa_87::PrivateKey::try_from_bytes(sk_arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("ML-DSA-87 SK error: {e}"))
                })?;
                match deterministic_seed {
                    Some(seed) => sk
                        .try_sign_with_seed(seed, &transcript, QECP_CONTEXT)
                        .map_err(|e| {
                            BridgeError::QecpVerificationFailed(format!(
                                "ML-DSA-87 sign error: {e}"
                            ))
                        })?
                        .to_vec(),
                    None => sk
                        .try_sign(&transcript, QECP_CONTEXT)
                        .map_err(|e| {
                            BridgeError::QecpVerificationFailed(format!(
                                "ML-DSA-87 sign error: {e}"
                            ))
                        })?
                        .to_vec(),
                }
            }
            QecpAlgorithm::Ed25519MlDsa65 => {
                let sk_arr: [u8; ML_DSA_65_SK_LEN] =
                    self.mldsa_sk_bytes.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-65 SK length error".into())
                    })?;
                let sk = ml_dsa_65::PrivateKey::try_from_bytes(sk_arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("ML-DSA-65 SK error: {e}"))
                })?;
                match deterministic_seed {
                    Some(seed) => sk
                        .try_sign_with_seed(seed, &transcript, QECP_CONTEXT)
                        .map_err(|e| {
                            BridgeError::QecpVerificationFailed(format!(
                                "ML-DSA-65 sign error: {e}"
                            ))
                        })?
                        .to_vec(),
                    None => sk
                        .try_sign(&transcript, QECP_CONTEXT)
                        .map_err(|e| {
                            BridgeError::QecpVerificationFailed(format!(
                                "ML-DSA-65 sign error: {e}"
                            ))
                        })?
                        .to_vec(),
                }
            }
        };

        Ok(QecpSignatureEnvelope {
            version: QECP_ENVELOPE_VERSION,
            algorithm: self.algorithm,
            signer_did: signer_did.to_string(),
            ed25519_public_key: self.public_key.ed25519_public_key.clone(),
            mldsa_public_key: self.public_key.mldsa_public_key.clone(),
            ed25519_signature: ed_sig.to_bytes().to_vec(),
            mldsa_signature,
            signed_digest_sha256,
        })
    }
}

/// Detached hybrid QECP signature envelope (`Ed25519 + ML-DSA-87` or `Ed25519 + ML-DSA-65`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QecpSignatureEnvelope {
    pub version: u16,
    pub algorithm: QecpAlgorithm,
    pub signer_did: String,
    pub ed25519_public_key: Vec<u8>,
    pub mldsa_public_key: Vec<u8>,
    pub ed25519_signature: Vec<u8>,
    pub mldsa_signature: Vec<u8>,
    pub signed_digest_sha256: [u8; 32],
}

impl QecpSignatureEnvelope {
    pub fn public_key(&self) -> QecpPublicKey {
        QecpPublicKey {
            algorithm: self.algorithm,
            ed25519_public_key: self.ed25519_public_key.clone(),
            mldsa_public_key: self.mldsa_public_key.clone(),
        }
    }

    /// Fail-closed dual verification: BOTH Ed25519 (`verify_strict`, non-weak key) AND
    /// FIPS 204 ML-DSA (`QECP-V1` context) must pass.
    pub fn verify(&self, domain_label: &str, payload: &[u8]) -> Result<(), BridgeError> {
        if self.version != QECP_ENVELOPE_VERSION {
            return Err(BridgeError::QecpVerificationFailed(format!(
                "unsupported QECP envelope version {}",
                self.version
            )));
        }
        if domain_label.trim().is_empty() || self.signer_did.trim().is_empty() {
            return Err(BridgeError::QecpVerificationFailed(
                "QECP verification requires non-empty domain_label and signer_did".into(),
            ));
        }
        let actual_digest = sha256_bytes(payload);
        if !bool::from(actual_digest.ct_eq(&self.signed_digest_sha256)) {
            return Err(BridgeError::QecpVerificationFailed(
                "QECP SHA-256 payload digest mismatch".into(),
            ));
        }
        if self.ed25519_public_key.len() != ED25519_PK_LEN {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid Ed25519 public key length in QECP envelope".into(),
            ));
        }
        if self.ed25519_signature.len() != ED25519_SIG_LEN {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid Ed25519 signature length in QECP envelope".into(),
            ));
        }
        if self.mldsa_public_key.len() != self.algorithm.mldsa_pk_len() {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid ML-DSA public key length in QECP envelope".into(),
            ));
        }
        if self.mldsa_signature.len() != self.algorithm.mldsa_sig_len() {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid ML-DSA signature length in QECP envelope".into(),
            ));
        }

        let transcript = build_qecp_transcript(
            self.algorithm,
            domain_label,
            &self.signer_did,
            &self.signed_digest_sha256,
        );

        let ed_pk_arr: [u8; ED25519_PK_LEN] = self
            .ed25519_public_key
            .as_slice()
            .try_into()
            .map_err(|_| BridgeError::QecpKeyRejected("Ed25519 PK array error".into()))?;
        let ed_vk = VerifyingKey::from_bytes(&ed_pk_arr).map_err(|e| {
            BridgeError::QecpKeyRejected(format!("invalid Ed25519 public key: {e}"))
        })?;
        if ed_vk.is_weak() {
            return Err(BridgeError::QecpKeyRejected(
                "rejected weak small-order Ed25519 public key".into(),
            ));
        }
        let ed_sig_arr: [u8; ED25519_SIG_LEN] =
            self.ed25519_signature.as_slice().try_into().map_err(|_| {
                BridgeError::QecpVerificationFailed("Ed25519 signature array error".into())
            })?;
        let ed_sig = EdSignature::from_bytes(&ed_sig_arr);
        ed_vk.verify_strict(&transcript, &ed_sig).map_err(|e| {
            BridgeError::QecpVerificationFailed(format!(
                "Ed25519 strict signature verification failed: {e}"
            ))
        })?;

        let mldsa_ok = match self.algorithm {
            QecpAlgorithm::Ed25519MlDsa87 => {
                let pk_arr: [u8; ML_DSA_87_PK_LEN] =
                    self.mldsa_public_key.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-87 PK array error".into())
                    })?;
                let sig_arr: [u8; ML_DSA_87_SIG_LEN] =
                    self.mldsa_signature.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpVerificationFailed("ML-DSA-87 sig array error".into())
                    })?;
                let pk = ml_dsa_87::PublicKey::try_from_bytes(pk_arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("invalid ML-DSA-87 public key: {e}"))
                })?;
                pk.verify(&transcript, &sig_arr, QECP_CONTEXT)
            }
            QecpAlgorithm::Ed25519MlDsa65 => {
                let pk_arr: [u8; ML_DSA_65_PK_LEN] =
                    self.mldsa_public_key.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpKeyRejected("ML-DSA-65 PK array error".into())
                    })?;
                let sig_arr: [u8; ML_DSA_65_SIG_LEN] =
                    self.mldsa_signature.as_slice().try_into().map_err(|_| {
                        BridgeError::QecpVerificationFailed("ML-DSA-65 sig array error".into())
                    })?;
                let pk = ml_dsa_65::PublicKey::try_from_bytes(pk_arr).map_err(|e| {
                    BridgeError::QecpKeyRejected(format!("invalid ML-DSA-65 public key: {e}"))
                })?;
                pk.verify(&transcript, &sig_arr, QECP_CONTEXT)
            }
        };
        if !mldsa_ok {
            return Err(BridgeError::QecpVerificationFailed(format!(
                "{} lattice signature verification failed",
                self.algorithm.as_str()
            )));
        }
        Ok(())
    }

    /// Fail-closed verification pinning both Ed25519 and ML-DSA keys against `trusted_pk`.
    pub fn verify_with_trusted_key(
        &self,
        domain_label: &str,
        payload: &[u8],
        trusted_pk: &QecpPublicKey,
    ) -> Result<(), BridgeError> {
        trusted_pk.validate()?;
        let ed_match = bool::from(
            self.ed25519_public_key
                .as_slice()
                .ct_eq(trusted_pk.ed25519_public_key.as_slice()),
        );
        let ml_match = bool::from(
            self.mldsa_public_key
                .as_slice()
                .ct_eq(trusted_pk.mldsa_public_key.as_slice()),
        );
        if self.algorithm != trusted_pk.algorithm || !ed_match || !ml_match {
            return Err(BridgeError::QecpKeyRejected(
                "QECP envelope public key does not match pinned trusted key".into(),
            ));
        }
        self.verify(domain_label, payload)
    }

    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let did_bytes = self.signer_did.as_bytes();
        let cap = 4
            + 2
            + 1
            + 2
            + did_bytes.len()
            + 32
            + self.ed25519_public_key.len()
            + self.mldsa_public_key.len()
            + self.ed25519_signature.len()
            + self.mldsa_signature.len();
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&QECP_WIRE_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.push(self.algorithm.wire_tag());
        out.extend_from_slice(&(did_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(did_bytes);
        out.extend_from_slice(&self.signed_digest_sha256);
        out.extend_from_slice(&self.ed25519_public_key);
        out.extend_from_slice(&self.mldsa_public_key);
        out.extend_from_slice(&self.ed25519_signature);
        out.extend_from_slice(&self.mldsa_signature);
        out
    }

    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, BridgeError> {
        if bytes.len() < 9 || bytes[0..4] != QECP_WIRE_MAGIC {
            return Err(BridgeError::QecpVerificationFailed(
                "invalid QECP wire magic".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != QECP_ENVELOPE_VERSION {
            return Err(BridgeError::QecpVerificationFailed(format!(
                "unsupported QECP wire version {version}"
            )));
        }
        let algorithm = QecpAlgorithm::from_wire_tag(bytes[6])?;
        let did_len = u16::from_le_bytes([bytes[7], bytes[8]]) as usize;
        let expected_len = 9usize
            .checked_add(did_len)
            .and_then(|v| v.checked_add(32 + ED25519_PK_LEN + algorithm.mldsa_pk_len()))
            .and_then(|v| v.checked_add(ED25519_SIG_LEN + algorithm.mldsa_sig_len()))
            .ok_or_else(|| {
                BridgeError::QecpVerificationFailed("QECP wire length overflow".into())
            })?;
        if bytes.len() != expected_len {
            return Err(BridgeError::QecpVerificationFailed(format!(
                "invalid QECP wire envelope length: expected {expected_len}, got {}",
                bytes.len()
            )));
        }
        let mut cur = 9;
        let signer_did = std::str::from_utf8(&bytes[cur..cur + did_len])
            .map_err(|e| {
                BridgeError::QecpVerificationFailed(format!(
                    "invalid UTF-8 signer_did in QECP envelope: {e}"
                ))
            })?
            .to_string();
        cur += did_len;
        let signed_digest_sha256: [u8; 32] = bytes[cur..cur + 32].try_into().unwrap();
        cur += 32;
        let ed25519_public_key = bytes[cur..cur + ED25519_PK_LEN].to_vec();
        cur += ED25519_PK_LEN;
        let ml_pk_len = algorithm.mldsa_pk_len();
        let mldsa_public_key = bytes[cur..cur + ml_pk_len].to_vec();
        cur += ml_pk_len;
        let ed25519_signature = bytes[cur..cur + ED25519_SIG_LEN].to_vec();
        cur += ED25519_SIG_LEN;
        let mldsa_signature = bytes[cur..].to_vec();
        Ok(Self {
            version,
            algorithm,
            signer_did,
            ed25519_public_key,
            mldsa_public_key,
            ed25519_signature,
            mldsa_signature,
            signed_digest_sha256,
        })
    }

    pub fn to_cbor_ld_bytes(&self) -> Vec<u8> {
        let wire = self.to_wire_bytes();
        let mut out = Vec::with_capacity(3 + wire.len());
        out.extend_from_slice(&CBOR_LD_TAG);
        out.extend_from_slice(&wire);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BridgeError> {
        if bytes.len() > 7 && bytes[0..3] == CBOR_LD_TAG {
            if bytes[3..7] == QECP_WIRE_MAGIC {
                return Self::from_wire_bytes(&bytes[3..]);
            }
            return serde_json::from_slice(&bytes[3..]).map_err(|e| {
                BridgeError::QecpVerificationFailed(format!(
                    "invalid CBOR-LD QECP JSON envelope: {e}"
                ))
            });
        }
        if bytes.len() >= 4 && bytes[0..4] == QECP_WIRE_MAGIC {
            return Self::from_wire_bytes(bytes);
        }
        serde_json::from_slice(bytes)
            .map_err(|e| BridgeError::QecpVerificationFailed(format!("invalid QECP bytes: {e}")))
    }

    pub fn to_hex(&self) -> String {
        hex_encode(&self.to_wire_bytes())
    }

    pub fn from_hex(hex_str: &str) -> Result<Self, BridgeError> {
        let raw = hex_decode(hex_str)?;
        Self::from_wire_bytes(&raw)
    }
}

pub(crate) fn build_qecp_transcript(
    alg: QecpAlgorithm,
    domain_label: &str,
    signer_did: &str,
    signed_digest_sha256: &[u8; 32],
) -> Vec<u8> {
    let mut t = Vec::with_capacity(64 + domain_label.len() + signer_did.len());
    t.extend_from_slice(b"QECP-TRANSCRIPT-V1\0");
    t.push(alg.wire_tag());
    t.extend_from_slice(&(domain_label.len() as u32).to_le_bytes());
    t.extend_from_slice(domain_label.as_bytes());
    t.extend_from_slice(&(signer_did.len() as u32).to_le_bytes());
    t.extend_from_slice(signer_did.as_bytes());
    t.extend_from_slice(signed_digest_sha256);
    t
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub(crate) fn hex_decode(hex_str: &str) -> Result<Vec<u8>, BridgeError> {
    let trimmed = hex_str.trim();
    if !trimmed.len().is_multiple_of(2) {
        return Err(BridgeError::QecpKeyRejected(format!(
            "hex string has odd length ({})",
            trimmed.len()
        )));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    let (chunks, remainder) = bytes.as_chunks::<2>();
    debug_assert!(remainder.is_empty());
    for pair in chunks {
        let hi = decode_hex_nibble(pair[0])?;
        let lo = decode_hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn decode_hex_nibble(b: u8) -> Result<u8, BridgeError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(BridgeError::QecpKeyRejected(format!(
            "invalid hex char {:?}",
            b as char
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qecp_dual_sign_verify_and_fail_closed_for_tamper_forged_weak_or_wrong_key() {
        let kp = QecpKeypair::from_seed_pair([0x11; 32], [0x22; 32]).unwrap();
        let kp_65 = QecpKeypair::from_seed_pair_for_algorithm(
            QecpAlgorithm::Ed25519MlDsa65,
            &[0x33; 32],
            &[0x44; 32],
        )
        .unwrap();

        let payload = b"QAP-SIGNING-PAYLOAD-V1\0test-payload";
        let env = kp
            .sign("QAP-CONTAINER-V1", "did:q42:person:alice", payload)
            .unwrap();
        env.verify("QAP-CONTAINER-V1", payload).unwrap();
        env.verify_with_trusted_key("QAP-CONTAINER-V1", payload, kp.public_key())
            .unwrap();

        // Round-trip CBOR-LD + QPK1 wire encoding
        let wire_env = QecpSignatureEnvelope::from_bytes(&env.to_cbor_ld_bytes()).unwrap();
        let wire_pk = QecpPublicKey::from_wire_bytes(&kp.public_key().to_wire_bytes()).unwrap();
        wire_env
            .verify_with_trusted_key("QAP-CONTAINER-V1", payload, &wire_pk)
            .unwrap();

        // ML-DSA-65 suite also works
        let env65 = kp_65
            .sign_deterministic("QAP-CONTAINER-V1", "did:q42:person:bob", payload)
            .unwrap();
        env65
            .verify_with_trusted_key("QAP-CONTAINER-V1", payload, kp_65.public_key())
            .unwrap();

        // 1. Tampered payload fails closed
        let mut tampered_payload = payload.to_vec();
        tampered_payload[0] ^= 0xFF;
        assert!(matches!(
            env.verify("QAP-CONTAINER-V1", &tampered_payload),
            Err(BridgeError::QecpVerificationFailed(_))
        ));

        // 2. Forged Ed25519-only (flip bit in ML-DSA signature) fails closed
        let mut bad_ml = env.clone();
        bad_ml.mldsa_signature[10] ^= 0x01;
        assert!(matches!(
            bad_ml.verify("QAP-CONTAINER-V1", payload),
            Err(BridgeError::QecpVerificationFailed(_))
        ));

        // 3. Forged ML-DSA-only (flip bit in Ed25519 signature) fails closed
        let mut bad_ed = env.clone();
        bad_ed.ed25519_signature[0] ^= 0x01;
        assert!(matches!(
            bad_ed.verify("QAP-CONTAINER-V1", payload),
            Err(BridgeError::QecpVerificationFailed(_))
        ));

        // 4. Weak small-order Ed25519 key (identity point [1, 0, ...]) rejected
        let mut weak_pk = kp.public_key().clone();
        weak_pk.ed25519_public_key = vec![0u8; 32];
        weak_pk.ed25519_public_key[0] = 1;
        assert!(matches!(
            weak_pk.validate(),
            Err(BridgeError::QecpKeyRejected(_))
        ));

        // 5. Wrong trusted key fails closed
        let other_kp = QecpKeypair::from_seed_pair([0x55; 32], [0x66; 32]).unwrap();
        assert!(matches!(
            env.verify_with_trusted_key("QAP-CONTAINER-V1", payload, other_kp.public_key()),
            Err(BridgeError::QecpKeyRejected(_))
        ));
    }
}
