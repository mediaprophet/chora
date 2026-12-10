//! Host keystore delegation contracts and non-ambient WebCrypto key admission (Spec 03).

use crate::CapabilityError;
use browser_abi::ipc::{CallerContext, Nonce};
use serde::{Deserialize, Serialize};

/// Supported classical and post-quantum WebCrypto / Sanctuary algorithms (Spec 03 §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WebCryptoAlgorithm {
    RsassaPkcs1v15,
    RsaPss,
    RsaOaep,
    Ecdsa,
    Ecdh,
    Ed25519,
    X25519,
    Ed448,
    X448,
    AesCtr,
    AesCbc,
    AesGcm,
    AesKw,
    AesOcb,
    ChaCha20Poly1305,
    Hmac,
    Kmac128,
    Kmac256,
    Hkdf,
    Pbkdf2,
    Argon2d,
    Argon2i,
    Argon2id,
    MlDsa44,
    MlDsa65,
    MlDsa87,
    MlKem512,
    MlKem768,
    MlKem1024,
    MlKem768X25519,
    XWing,
}

/// W3C WebCrypto `KeyType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyType {
    Public,
    Private,
    Secret,
}

/// Recognized W3C WebCrypto + KEM `KeyUsage` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KeyUsage {
    Sign,
    Verify,
    Encrypt,
    Decrypt,
    WrapKey,
    UnwrapKey,
    DeriveBits,
    DeriveKey,
    EncapsulateBits,
    EncapsulateKey,
    DecapsulateBits,
    DecapsulateKey,
}

/// Non-extractable, non-serializable host-delegated key handle scoped to an origin & navigation epoch.
///
/// Deliberately does NOT implement `Serialize` or `Deserialize` (Spec 03 §1.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostKeyHandle {
    pub key_id: String,
    pub algorithm: WebCryptoAlgorithm,
    pub allowed_usages: Vec<KeyUsage>,
    pub scoped_origin: String,
    pub navigation_epoch: Nonce,
    pub private_browsing: bool,
}

impl HostKeyHandle {
    /// Host-delegated keys are strictly non-extractable (`extractable === false`).
    pub const fn extractable(&self) -> bool {
        false
    }
}

/// Low-level cryptographic operations implemented by the host Sanctuary keystore (`WP-8`).
pub trait EmbedderKeystoreProvider {
    fn sign(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError>;

    fn verify(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError>;

    fn encapsulate(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError>;

    fn decapsulate(
        &self,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError>;
}

/// Caller-scoped keystore admission and revocation service.
pub trait HostKeystoreService {
    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError>;

    fn revoke_epoch(&mut self, webview: &str, navigation_epoch: Nonce);
    fn provider(&self) -> &dyn EmbedderKeystoreProvider;
}

const FORBIDDEN_HOST_HANDLE_PREFIXES: [&[u8]; 4] = [
    b"chora-host-key:",
    b"raw-host-handle:",
    b"host-key:",
    b"sanctuary-handle:",
];

/// Ensures raw `SubtleCrypto.importKey()` byte payloads containing lexical markers
/// such as `"chora-host-key:..."` or `"raw-host-handle:..."` are NEVER treated as
/// host keystore authority (Spec 03 §1.1).
pub fn validate_import_key_bytes_not_host_handle(raw: &[u8]) -> Result<(), CapabilityError> {
    if FORBIDDEN_HOST_HANDLE_PREFIXES
        .iter()
        .any(|prefix| raw.starts_with(prefix))
    {
        return Err(CapabilityError::NotSupported);
    }
    Ok(())
}

/// Verifies that a `HostKeyHandle` carries explicit, valid caller-scoped authority.
///
/// Unscoped handles fail closed with `CapabilityError::NotSupported` before ever
/// reaching `EmbedderKeystoreProvider` (Spec 03 §1.3).
pub fn ensure_scoped_handle_valid(
    handle: &HostKeyHandle,
    caller: &CallerContext,
    required_usage: KeyUsage,
) -> Result<(), CapabilityError> {
    if handle.key_id.is_empty()
        || handle.scoped_origin.is_empty()
        || handle.navigation_epoch == [0u8; 16]
    {
        return Err(CapabilityError::NotSupported);
    }
    if handle.scoped_origin != caller.origin
        || handle.navigation_epoch != caller.navigation_epoch
        || handle.private_browsing != caller.private_browsing
    {
        return Err(CapabilityError::InvalidContext);
    }
    if !handle.allowed_usages.contains(&required_usage) {
        return Err(CapabilityError::Denied);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockProvider;

    impl EmbedderKeystoreProvider for MockProvider {
        fn sign(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            data: &[u8],
        ) -> Result<Vec<u8>, CapabilityError> {
            Ok(data.to_vec())
        }

        fn verify(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            data: &[u8],
            signature: &[u8],
        ) -> Result<bool, CapabilityError> {
            Ok(data == signature)
        }

        fn encapsulate(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
        ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
            Ok((vec![1, 2], vec![3, 4]))
        }

        fn decapsulate(
            &self,
            _key_id: &str,
            _algorithm: WebCryptoAlgorithm,
            _ciphertext: &[u8],
        ) -> Result<Vec<u8>, CapabilityError> {
            Ok(vec![3, 4])
        }
    }

    struct MockKeystore {
        provider: MockProvider,
        revoked: Vec<(String, Nonce)>,
    }

    impl HostKeystoreService for MockKeystore {
        fn admit_scoped_key(
            &mut self,
            caller: &CallerContext,
            key_id: &str,
            algorithm: WebCryptoAlgorithm,
            allowed_usages: Vec<KeyUsage>,
        ) -> Result<HostKeyHandle, CapabilityError> {
            if caller.origin.is_empty() || key_id.is_empty() {
                return Err(CapabilityError::InvalidContext);
            }
            Ok(HostKeyHandle {
                key_id: key_id.to_string(),
                algorithm,
                allowed_usages,
                scoped_origin: caller.origin.clone(),
                navigation_epoch: caller.navigation_epoch,
                private_browsing: caller.private_browsing,
            })
        }

        fn revoke_epoch(&mut self, webview: &str, navigation_epoch: Nonce) {
            self.revoked.push((webview.to_string(), navigation_epoch));
        }

        fn provider(&self) -> &dyn EmbedderKeystoreProvider {
            &self.provider
        }
    }

    fn caller() -> CallerContext {
        CallerContext {
            engine_instance: [1; 16],
            webview: "wv-1".to_string(),
            pipeline: "pipe-1".to_string(),
            navigation_epoch: [9; 16],
            origin: "https://vault.example".to_string(),
            private_browsing: false,
        }
    }

    #[test]
    fn lexical_markers_and_unscoped_handles_fail_closed() {
        assert_eq!(
            validate_import_key_bytes_not_host_handle(b"chora-host-key:root"),
            Err(CapabilityError::NotSupported)
        );
        assert_eq!(
            validate_import_key_bytes_not_host_handle(b"raw-host-handle:abc"),
            Err(CapabilityError::NotSupported)
        );
        assert!(validate_import_key_bytes_not_host_handle(&[0x01, 0x02, 0x03]).is_ok());

        let c = caller();
        let unscoped = HostKeyHandle {
            key_id: "k1".to_string(),
            algorithm: WebCryptoAlgorithm::MlDsa65,
            allowed_usages: vec![KeyUsage::Sign],
            scoped_origin: String::new(),
            navigation_epoch: [0; 16],
            private_browsing: false,
        };
        assert_eq!(
            ensure_scoped_handle_valid(&unscoped, &c, KeyUsage::Sign),
            Err(CapabilityError::NotSupported)
        );
    }

    #[test]
    fn admitted_handle_enforces_origin_epoch_private_mode_and_usage() {
        let mut ks = MockKeystore {
            provider: MockProvider,
            revoked: Vec::new(),
        };
        let c = caller();
        let handle = ks
            .admit_scoped_key(
                &c,
                "key-42",
                WebCryptoAlgorithm::MlKem768X25519,
                vec![KeyUsage::EncapsulateBits, KeyUsage::DecapsulateBits],
            )
            .unwrap();
        assert!(!handle.extractable());
        assert!(ensure_scoped_handle_valid(&handle, &c, KeyUsage::EncapsulateBits).is_ok());
        assert_eq!(
            ensure_scoped_handle_valid(&handle, &c, KeyUsage::Sign),
            Err(CapabilityError::Denied)
        );

        let mut other_origin = c.clone();
        other_origin.origin = "https://other.example".to_string();
        assert_eq!(
            ensure_scoped_handle_valid(&handle, &other_origin, KeyUsage::EncapsulateBits),
            Err(CapabilityError::InvalidContext)
        );
        ks.revoke_epoch(&c.webview, c.navigation_epoch);
        assert_eq!(ks.revoked.len(), 1);
    }
}
