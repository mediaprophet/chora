use crate::classical::{
    Argon2Variant, Ed25519SecretKey, HashAlg, argon2_derive, chacha20_poly1305_open,
    chacha20_poly1305_seal, ed25519_verify, fill_os_random, hkdf_derive,
};
use crate::error::KeystoreCryptoError;
use crate::hybrid_kem::{
    XWingCiphertext, XWingPublicKey, XWingSecretKey, xwing_decapsulate, xwing_encapsulate,
};
use crate::pqc::{
    ML_KEM_512_CT_LEN, ML_KEM_768_CT_LEN, ML_KEM_1024_CT_LEN, MlDsaPublicKey, MlDsaSecretKey,
    MlDsaSignature, MlDsaVariant, MlKemCiphertext, MlKemPublicKey, MlKemSecretKey, MlKemVariant,
    ml_dsa_keygen, ml_dsa_sign_with_context, ml_dsa_verify_with_context, ml_kem_decapsulate,
    ml_kem_encapsulate, ml_kem_keygen,
};
use core::fmt;
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{EmbedderKeystoreProvider, WebCryptoAlgorithm};
use std::collections::BTreeMap;
use std::sync::RwLock;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Injectable OS keychain persistence trait (avoids `keyring`/`num` dependencies).
pub trait OsKeychainBackend: Send + Sync {
    fn store_secret(&mut self, label: &str, secret: &[u8]) -> Result<(), KeystoreCryptoError>;
    fn load_secret(&self, label: &str) -> Result<Option<Zeroizing<Vec<u8>>>, KeystoreCryptoError>;
    fn delete_secret(&mut self, label: &str) -> Result<(), KeystoreCryptoError>;
}

/// In-memory OS keychain backend for hermetic tests and ephemeral sessions.
#[derive(Default)]
pub struct InMemoryOsKeychain {
    entries: BTreeMap<String, Vec<u8>>,
}

impl Drop for InMemoryOsKeychain {
    fn drop(&mut self) {
        for v in self.entries.values_mut() {
            v.zeroize();
        }
    }
}

impl OsKeychainBackend for InMemoryOsKeychain {
    fn store_secret(&mut self, label: &str, secret: &[u8]) -> Result<(), KeystoreCryptoError> {
        self.entries.insert(label.to_string(), secret.to_vec());
        Ok(())
    }

    fn load_secret(&self, label: &str) -> Result<Option<Zeroizing<Vec<u8>>>, KeystoreCryptoError> {
        Ok(self.entries.get(label).map(|v| Zeroizing::new(v.clone())))
    }

    fn delete_secret(&mut self, label: &str) -> Result<(), KeystoreCryptoError> {
        if let Some(mut old) = self.entries.remove(label) {
            old.zeroize();
        }
        Ok(())
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
struct SealedMasterKey([u8; 32]);

impl fmt::Debug for SealedMasterKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SealedMasterKey")
            .field(&"[REDACTED]")
            .finish()
    }
}

struct VaultRecord {
    algorithm: WebCryptoAlgorithm,
    nonce: [u8; 12],
    sealed_sk: Vec<u8>,
    pk_bytes: Vec<u8>,
}

/// Host Sanctuary keychain & sealed AEAD key vault implementing `EmbedderKeystoreProvider`.
///
/// Private key material is sealed at rest under `Argon2id + HKDF-SHA256 + ChaCha20-Poly1305`
/// using an OS-keychain-protected pepper, and decrypted only transiently inside `Zeroizing`
/// buffers during authorized operations — never exposed to renderer memory.
pub struct SanctuaryKeychain {
    master_key: SealedMasterKey,
    records: RwLock<BTreeMap<String, VaultRecord>>,
}

impl SanctuaryKeychain {
    pub fn initialize<B: OsKeychainBackend>(
        backend: &mut B,
        vault_id: &str,
        passphrase: &[u8],
    ) -> Result<Self, KeystoreCryptoError> {
        let pepper = if let Some(existing) = backend.load_secret(vault_id)? {
            existing
        } else {
            let mut fresh = Zeroizing::new(vec![0u8; 32]);
            fill_os_random(&mut fresh[..])?;
            backend.store_secret(vault_id, &fresh)?;
            fresh
        };

        let stretched =
            argon2_derive(Argon2Variant::Argon2id, passphrase, &pepper, 1024, 1, 1, 32)?;
        let derived = hkdf_derive(
            HashAlg::Sha256,
            &pepper,
            &stretched,
            format!("qualia:sanctuary:vault:{vault_id}").as_bytes(),
            32,
        )?;
        let mut mk = [0u8; 32];
        mk.copy_from_slice(&derived);
        Ok(Self {
            master_key: SealedMasterKey(mk),
            records: RwLock::new(BTreeMap::new()),
        })
    }

    pub fn generate_key(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
    ) -> Result<Vec<u8>, KeystoreCryptoError> {
        let (sk_bytes, pk_bytes): (Zeroizing<Vec<u8>>, Vec<u8>) = match algorithm {
            WebCryptoAlgorithm::Ed25519 => {
                let (sk, pk) = Ed25519SecretKey::generate()?;
                (Zeroizing::new(sk.as_bytes().to_vec()), pk.to_vec())
            }
            WebCryptoAlgorithm::MlDsa44 => {
                let (sk, pk) = ml_dsa_keygen(MlDsaVariant::MlDsa44)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::MlDsa65 => {
                let (sk, pk) = ml_dsa_keygen(MlDsaVariant::MlDsa65)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::MlDsa87 => {
                let (sk, pk) = ml_dsa_keygen(MlDsaVariant::MlDsa87)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::MlKem512 => {
                let (sk, pk) = ml_kem_keygen(MlKemVariant::MlKem512)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::MlKem768 => {
                let (sk, pk) = ml_kem_keygen(MlKemVariant::MlKem768)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::MlKem1024 => {
                let (sk, pk) = ml_kem_keygen(MlKemVariant::MlKem1024)?;
                (
                    Zeroizing::new(sk.as_bytes().to_vec()),
                    pk.as_bytes().to_vec(),
                )
            }
            WebCryptoAlgorithm::XWing | WebCryptoAlgorithm::MlKem768X25519 => {
                let mut seed_bytes = Zeroizing::new([0u8; 32]);
                fill_os_random(&mut seed_bytes[..])?;
                let (_sk, pk) = XWingSecretKey::from_seed(&seed_bytes)?;
                (Zeroizing::new(seed_bytes.to_vec()), pk.as_bytes().to_vec())
            }
            _ => return Err(KeystoreCryptoError::Unsupported),
        };

        let mut nonce = [0u8; 12];
        fill_os_random(&mut nonce)?;
        let aad = aad_for(key_id, algorithm);
        let sealed_sk = chacha20_poly1305_seal(&self.master_key.0, &nonce, &aad, &sk_bytes)?;

        let mut guard = self
            .records
            .write()
            .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
        guard.insert(
            key_id.to_string(),
            VaultRecord {
                algorithm,
                nonce,
                sealed_sk,
                pk_bytes: pk_bytes.clone(),
            },
        );
        Ok(pk_bytes)
    }

    pub fn public_key(&self, key_id: &str) -> Result<Vec<u8>, KeystoreCryptoError> {
        let guard = self
            .records
            .read()
            .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
        let rec = guard
            .get(key_id)
            .ok_or(KeystoreCryptoError::InvalidContext)?;
        Ok(rec.pk_bytes.clone())
    }

    fn unseal_sk(
        &self,
        key_id: &str,
        expected_alg: WebCryptoAlgorithm,
    ) -> Result<(Zeroizing<Vec<u8>>, Vec<u8>), KeystoreCryptoError> {
        let guard = self
            .records
            .read()
            .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
        let rec = guard
            .get(key_id)
            .ok_or(KeystoreCryptoError::InvalidContext)?;
        if rec.algorithm != expected_alg {
            return Err(KeystoreCryptoError::Denied);
        }
        let aad = aad_for(key_id, expected_alg);
        let sk = chacha20_poly1305_open(&self.master_key.0, &rec.nonce, &aad, &rec.sealed_sk)?;
        Ok((sk, rec.pk_bytes.clone()))
    }
}

impl EmbedderKeystoreProvider for SanctuaryKeychain {
    fn sign(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        let (sk_bytes, _) = self.unseal_sk(key_id, algorithm)?;
        match algorithm {
            WebCryptoAlgorithm::Ed25519 => {
                let sk = Ed25519SecretKey::from_bytes(&sk_bytes)?;
                Ok(sk.sign(data).to_vec())
            }
            WebCryptoAlgorithm::MlDsa44 => {
                let sk = MlDsaSecretKey::from_bytes(MlDsaVariant::MlDsa44, &sk_bytes)?;
                Ok(ml_dsa_sign_with_context(&sk, data, b"")?
                    .as_bytes()
                    .to_vec())
            }
            WebCryptoAlgorithm::MlDsa65 => {
                let sk = MlDsaSecretKey::from_bytes(MlDsaVariant::MlDsa65, &sk_bytes)?;
                Ok(ml_dsa_sign_with_context(&sk, data, b"")?
                    .as_bytes()
                    .to_vec())
            }
            WebCryptoAlgorithm::MlDsa87 => {
                let sk = MlDsaSecretKey::from_bytes(MlDsaVariant::MlDsa87, &sk_bytes)?;
                Ok(ml_dsa_sign_with_context(&sk, data, b"")?
                    .as_bytes()
                    .to_vec())
            }
            _ => Err(CapabilityError::NotSupported),
        }
    }

    fn verify(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        let guard = self
            .records
            .read()
            .map_err(|_| CapabilityError::Unavailable)?;
        let rec = guard.get(key_id).ok_or(CapabilityError::InvalidContext)?;
        if rec.algorithm != algorithm {
            return Err(CapabilityError::Denied);
        }
        let pk_bytes = rec.pk_bytes.clone();
        drop(guard);

        let res = match algorithm {
            WebCryptoAlgorithm::Ed25519 => ed25519_verify(&pk_bytes, data, signature),
            WebCryptoAlgorithm::MlDsa44 => {
                let pk = MlDsaPublicKey::try_from_slice(MlDsaVariant::MlDsa44, &pk_bytes)?;
                let sig = MlDsaSignature::try_from_slice(MlDsaVariant::MlDsa44, signature)?;
                ml_dsa_verify_with_context(&pk, data, b"", &sig)
            }
            WebCryptoAlgorithm::MlDsa65 => {
                let pk = MlDsaPublicKey::try_from_slice(MlDsaVariant::MlDsa65, &pk_bytes)?;
                let sig = MlDsaSignature::try_from_slice(MlDsaVariant::MlDsa65, signature)?;
                ml_dsa_verify_with_context(&pk, data, b"", &sig)
            }
            WebCryptoAlgorithm::MlDsa87 => {
                let pk = MlDsaPublicKey::try_from_slice(MlDsaVariant::MlDsa87, &pk_bytes)?;
                let sig = MlDsaSignature::try_from_slice(MlDsaVariant::MlDsa87, signature)?;
                ml_dsa_verify_with_context(&pk, data, b"", &sig)
            }
            _ => return Err(CapabilityError::NotSupported),
        };
        Ok(res.is_ok())
    }

    fn encapsulate(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        let guard = self
            .records
            .read()
            .map_err(|_| CapabilityError::Unavailable)?;
        let rec = guard.get(key_id).ok_or(CapabilityError::InvalidContext)?;
        if rec.algorithm != algorithm {
            return Err(CapabilityError::Denied);
        }
        let pk_bytes = rec.pk_bytes.clone();
        drop(guard);

        match algorithm {
            WebCryptoAlgorithm::MlKem512 => {
                let pk = MlKemPublicKey::from_slice(MlKemVariant::MlKem512, &pk_bytes)?;
                let (ss, ct) = ml_kem_encapsulate(&pk)?;
                Ok((ct.as_bytes().to_vec(), ss.0.to_vec()))
            }
            WebCryptoAlgorithm::MlKem768 => {
                let pk = MlKemPublicKey::from_slice(MlKemVariant::MlKem768, &pk_bytes)?;
                let (ss, ct) = ml_kem_encapsulate(&pk)?;
                Ok((ct.as_bytes().to_vec(), ss.0.to_vec()))
            }
            WebCryptoAlgorithm::MlKem1024 => {
                let pk = MlKemPublicKey::from_slice(MlKemVariant::MlKem1024, &pk_bytes)?;
                let (ss, ct) = ml_kem_encapsulate(&pk)?;
                Ok((ct.as_bytes().to_vec(), ss.0.to_vec()))
            }
            WebCryptoAlgorithm::XWing | WebCryptoAlgorithm::MlKem768X25519 => {
                let pk = XWingPublicKey::from_bytes(&pk_bytes)?;
                let (ct, ss) = xwing_encapsulate(&pk)?;
                Ok((ct.as_bytes().to_vec(), ss.0.to_vec()))
            }
            _ => Err(CapabilityError::NotSupported),
        }
    }

    fn decapsulate(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        let (sk_bytes, _) = self.unseal_sk(key_id, algorithm)?;
        match algorithm {
            WebCryptoAlgorithm::MlKem512 => {
                if ciphertext.len() != ML_KEM_512_CT_LEN {
                    return Err(CapabilityError::Operation("malformed ML-KEM-512 ct".into()));
                }
                let sk = MlKemSecretKey::from_bytes(MlKemVariant::MlKem512, &sk_bytes)?;
                let ct = MlKemCiphertext::from_slice(MlKemVariant::MlKem512, ciphertext)?;
                let ss = ml_kem_decapsulate(&sk, &ct)?;
                Ok(ss.0.to_vec())
            }
            WebCryptoAlgorithm::MlKem768 => {
                if ciphertext.len() != ML_KEM_768_CT_LEN {
                    return Err(CapabilityError::Operation("malformed ML-KEM-768 ct".into()));
                }
                let sk = MlKemSecretKey::from_bytes(MlKemVariant::MlKem768, &sk_bytes)?;
                let ct = MlKemCiphertext::from_slice(MlKemVariant::MlKem768, ciphertext)?;
                let ss = ml_kem_decapsulate(&sk, &ct)?;
                Ok(ss.0.to_vec())
            }
            WebCryptoAlgorithm::MlKem1024 => {
                if ciphertext.len() != ML_KEM_1024_CT_LEN {
                    return Err(CapabilityError::Operation(
                        "malformed ML-KEM-1024 ct".into(),
                    ));
                }
                let sk = MlKemSecretKey::from_bytes(MlKemVariant::MlKem1024, &sk_bytes)?;
                let ct = MlKemCiphertext::from_slice(MlKemVariant::MlKem1024, ciphertext)?;
                let ss = ml_kem_decapsulate(&sk, &ct)?;
                Ok(ss.0.to_vec())
            }
            WebCryptoAlgorithm::XWing | WebCryptoAlgorithm::MlKem768X25519 => {
                let seed: [u8; 32] = sk_bytes
                    .as_slice()
                    .try_into()
                    .map_err(|_| CapabilityError::Operation("invalid X-Wing seed".into()))?;
                let (sk, _) = XWingSecretKey::from_seed(&seed)?;
                let ct = XWingCiphertext::from_bytes(ciphertext)?;
                let ss = xwing_decapsulate(&sk, &ct)?;
                Ok(ss.0.to_vec())
            }
            _ => Err(CapabilityError::NotSupported),
        }
    }
}

fn aad_for(key_id: &str, alg: WebCryptoAlgorithm) -> Vec<u8> {
    format!("sanctuary:vault:{key_id}:{alg:?}").into_bytes()
}
