use crate::classical::{HashAlg, hmac_sign, hmac_verify};
use browser_abi::ipc::{CallerContext, Nonce};
use core::fmt;
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{
    EmbedderKeystoreProvider, HostKeyHandle, HostKeystoreService, KeyType, KeyUsage,
    WebCryptoAlgorithm, ensure_scoped_handle_valid, validate_import_key_bytes_not_host_handle,
};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock, RwLock};
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Global embedder provider slot adapted from `wp8_keystore.rs` (Spec 03 §1.2).
///
/// NOTE: Global registration NEVER grants ambient caller authority; every operation
/// MUST still pass `HostKeystoreAdmission` and `ensure_scoped_handle_valid`.
static GLOBAL_KEYSTORE_PROVIDER: OnceLock<
    RwLock<Option<Arc<dyn EmbedderKeystoreProvider + Send + Sync>>>,
> = OnceLock::new();

pub fn set_embedder_keystore_provider(provider: Arc<dyn EmbedderKeystoreProvider + Send + Sync>) {
    let lock = GLOBAL_KEYSTORE_PROVIDER.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = lock.write() {
        *guard = Some(provider);
    }
}

pub fn get_embedder_keystore_provider() -> Option<Arc<dyn EmbedderKeystoreProvider + Send + Sync>> {
    let lock = GLOBAL_KEYSTORE_PROVIDER.get()?;
    lock.read().ok()?.clone()
}

/// Software-resident WebCrypto key material wrapped with `Zeroize + ZeroizeOnDrop` (Spec 03 §3.3).
///
/// Raw bytes imported via `import_software_raw_key` (including strings like
/// `"chora-host-key:..."` or `"raw-host-handle:..."`, or arbitrary non-UTF-8 bytes)
/// stay strictly software-local and NEVER touch `EmbedderKeystoreProvider`.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct SoftwareCryptoKey {
    #[zeroize(skip)]
    pub algorithm: WebCryptoAlgorithm,
    #[zeroize(skip)]
    pub key_type: KeyType,
    #[zeroize(skip)]
    pub extractable: bool,
    #[zeroize(skip)]
    pub usages: Vec<KeyUsage>,
    material: Vec<u8>,
}

impl fmt::Debug for SoftwareCryptoKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SoftwareCryptoKey")
            .field("algorithm", &self.algorithm)
            .field("key_type", &self.key_type)
            .field("extractable", &self.extractable)
            .field("usages", &self.usages)
            .field("material", &"[REDACTED]")
            .finish()
    }
}

impl SoftwareCryptoKey {
    pub fn export_raw(&self) -> Result<&[u8], CapabilityError> {
        if !self.extractable {
            return Err(CapabilityError::Denied);
        }
        Ok(&self.material)
    }

    pub fn sign_hmac_sha256(&self, message: &[u8]) -> Result<Vec<u8>, CapabilityError> {
        if self.algorithm != WebCryptoAlgorithm::Hmac {
            return Err(CapabilityError::NotSupported);
        }
        if !self.usages.contains(&KeyUsage::Sign) {
            return Err(CapabilityError::Denied);
        }
        hmac_sign(HashAlg::Sha256, &self.material, message).map_err(Into::into)
    }

    pub fn verify_hmac_sha256(&self, message: &[u8], sig: &[u8]) -> Result<bool, CapabilityError> {
        if self.algorithm != WebCryptoAlgorithm::Hmac {
            return Err(CapabilityError::NotSupported);
        }
        if !self.usages.contains(&KeyUsage::Verify) {
            return Err(CapabilityError::Denied);
        }
        hmac_verify(HashAlg::Sha256, &self.material, message, sig).map_err(Into::into)
    }
}

/// Imports raw key bytes strictly as ordinary software WebCrypto material (Spec 03 §1.1,
/// `unscoped-host-handles.https.any.js`). Never interprets lexical markers as host handles,
/// and never requires UTF-8 encoding.
pub fn import_software_raw_key(
    raw: &[u8],
    algorithm: WebCryptoAlgorithm,
    extractable: bool,
    usages: Vec<KeyUsage>,
) -> Result<SoftwareCryptoKey, CapabilityError> {
    if raw.is_empty() {
        return Err(CapabilityError::Operation(
            "DataError: empty raw key".to_string(),
        ));
    }
    let normalized = normalize_and_validate_usages(algorithm, KeyType::Secret, &usages)?;
    Ok(SoftwareCryptoKey {
        algorithm,
        key_type: KeyType::Secret,
        extractable,
        usages: normalized,
        material: raw.to_vec(),
    })
}

/// Explicitly rejects lexical host-handle smuggling bytes before any host-handle admission.
pub fn reject_lexical_host_handle_bytes(raw: &[u8]) -> Result<(), CapabilityError> {
    validate_import_key_bytes_not_host_handle(raw)
}

/// Normalizes and validates usages per Spec 03 §3.3 (`SyntaxError` / `InvalidAccessError` -> `CapabilityError`).
pub fn normalize_and_validate_usages(
    algorithm: WebCryptoAlgorithm,
    key_type: KeyType,
    usages: &[KeyUsage],
) -> Result<Vec<KeyUsage>, CapabilityError> {
    if usages.is_empty() {
        return Err(CapabilityError::Operation(
            "SyntaxError: key usages must not be empty".to_string(),
        ));
    }
    let allowed_for_alg: &[KeyUsage] = match algorithm {
        WebCryptoAlgorithm::Hmac | WebCryptoAlgorithm::Kmac128 | WebCryptoAlgorithm::Kmac256 => {
            &[KeyUsage::Sign, KeyUsage::Verify]
        }
        WebCryptoAlgorithm::Ed25519
        | WebCryptoAlgorithm::Ed448
        | WebCryptoAlgorithm::Ecdsa
        | WebCryptoAlgorithm::RsassaPkcs1v15
        | WebCryptoAlgorithm::RsaPss
        | WebCryptoAlgorithm::MlDsa44
        | WebCryptoAlgorithm::MlDsa65
        | WebCryptoAlgorithm::MlDsa87 => match key_type {
            KeyType::Private => &[KeyUsage::Sign],
            KeyType::Public => &[KeyUsage::Verify],
            KeyType::Secret => {
                return Err(CapabilityError::Denied);
            }
        },
        WebCryptoAlgorithm::MlKem512
        | WebCryptoAlgorithm::MlKem768
        | WebCryptoAlgorithm::MlKem1024
        | WebCryptoAlgorithm::MlKem768X25519
        | WebCryptoAlgorithm::XWing => match key_type {
            KeyType::Private => &[KeyUsage::DecapsulateBits, KeyUsage::DecapsulateKey],
            KeyType::Public => &[KeyUsage::EncapsulateBits, KeyUsage::EncapsulateKey],
            KeyType::Secret => {
                return Err(CapabilityError::Denied);
            }
        },
        WebCryptoAlgorithm::AesGcm
        | WebCryptoAlgorithm::AesCbc
        | WebCryptoAlgorithm::AesCtr
        | WebCryptoAlgorithm::AesOcb
        | WebCryptoAlgorithm::ChaCha20Poly1305 => &[
            KeyUsage::Encrypt,
            KeyUsage::Decrypt,
            KeyUsage::WrapKey,
            KeyUsage::UnwrapKey,
        ],
        WebCryptoAlgorithm::AesKw => &[KeyUsage::WrapKey, KeyUsage::UnwrapKey],
        WebCryptoAlgorithm::Hkdf
        | WebCryptoAlgorithm::Pbkdf2
        | WebCryptoAlgorithm::Argon2d
        | WebCryptoAlgorithm::Argon2i
        | WebCryptoAlgorithm::Argon2id => &[KeyUsage::DeriveBits, KeyUsage::DeriveKey],
        WebCryptoAlgorithm::X25519 | WebCryptoAlgorithm::X448 | WebCryptoAlgorithm::Ecdh => {
            match key_type {
                KeyType::Private => &[KeyUsage::DeriveBits, KeyUsage::DeriveKey],
                KeyType::Public => &[],
                KeyType::Secret => return Err(CapabilityError::Denied),
            }
        }
        WebCryptoAlgorithm::RsaOaep => match key_type {
            KeyType::Private => &[KeyUsage::Decrypt, KeyUsage::UnwrapKey],
            KeyType::Public => &[KeyUsage::Encrypt, KeyUsage::WrapKey],
            KeyType::Secret => return Err(CapabilityError::Denied),
        },
    };

    let mut set = BTreeSet::new();
    for u in usages {
        if !allowed_for_alg.contains(u) {
            return Err(CapabilityError::Operation(format!(
                "SyntaxError: usage `{u:?}` is invalid for `{algorithm:?}` ({key_type:?})"
            )));
        }
        set.insert(*u);
    }
    Ok(set.into_iter().collect())
}

/// Fail-closed caller-scoped host keystore admission engine (Spec 03 §§1–2).
pub struct HostKeystoreAdmission<P: EmbedderKeystoreProvider> {
    provider: P,
    /// Explicit origin authorization map: `(origin, key_id) -> allowed algorithms`.
    authorized_keys: HashMap<(String, String), WebCryptoAlgorithm>,
    /// Revoked `(webview, navigation_epoch)` pairs.
    revoked_epochs: BTreeSet<(String, Nonce)>,
}

impl<P: EmbedderKeystoreProvider> HostKeystoreAdmission<P> {
    pub fn new(provider: P) -> Self {
        Self {
            provider,
            authorized_keys: HashMap::new(),
            revoked_epochs: BTreeSet::new(),
        }
    }

    /// Grants an origin explicit permission to request a scoped handle for `key_id`.
    pub fn authorize_origin_key(
        &mut self,
        origin: impl Into<String>,
        key_id: impl Into<String>,
        algorithm: WebCryptoAlgorithm,
    ) {
        self.authorized_keys
            .insert((origin.into(), key_id.into()), algorithm);
    }

    pub fn is_epoch_revoked(&self, webview: &str, navigation_epoch: Nonce) -> bool {
        self.revoked_epochs
            .contains(&(webview.to_string(), navigation_epoch))
    }

    fn verify_active_handle(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        required_usage: KeyUsage,
    ) -> Result<(), CapabilityError> {
        ensure_scoped_handle_valid(handle, caller, required_usage)?;
        if self.is_epoch_revoked(&caller.webview, caller.navigation_epoch) {
            return Err(CapabilityError::InvalidContext);
        }
        Ok(())
    }

    pub fn sign_with_handle(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        self.verify_active_handle(handle, caller, KeyUsage::Sign)?;
        self.provider.sign(&handle.key_id, handle.algorithm, data)
    }

    pub fn verify_with_handle(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        self.verify_active_handle(handle, caller, KeyUsage::Verify)?;
        self.provider
            .verify(&handle.key_id, handle.algorithm, data, signature)
    }

    pub fn encapsulate_with_handle(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        usage: KeyUsage,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        if !matches!(usage, KeyUsage::EncapsulateBits | KeyUsage::EncapsulateKey) {
            return Err(CapabilityError::Denied);
        }
        self.verify_active_handle(handle, caller, usage)?;
        self.provider.encapsulate(&handle.key_id, handle.algorithm)
    }

    pub fn decapsulate_with_handle(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        usage: KeyUsage,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        if !matches!(usage, KeyUsage::DecapsulateBits | KeyUsage::DecapsulateKey) {
            return Err(CapabilityError::Denied);
        }
        self.verify_active_handle(handle, caller, usage)?;
        self.provider
            .decapsulate(&handle.key_id, handle.algorithm, ciphertext)
    }
}

impl<P: EmbedderKeystoreProvider> HostKeystoreService for HostKeystoreAdmission<P> {
    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError> {
        if caller.origin.is_empty()
            || caller.navigation_epoch == [0u8; 16]
            || key_id.is_empty()
            || allowed_usages.is_empty()
        {
            return Err(CapabilityError::InvalidContext);
        }
        reject_lexical_host_handle_bytes(key_id.as_bytes())?;
        if self.is_epoch_revoked(&caller.webview, caller.navigation_epoch) {
            return Err(CapabilityError::InvalidContext);
        }
        let Some(&expected_alg) = self
            .authorized_keys
            .get(&(caller.origin.clone(), key_id.to_string()))
        else {
            return Err(CapabilityError::Denied);
        };
        if expected_alg != algorithm {
            return Err(CapabilityError::Denied);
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
        self.revoked_epochs
            .insert((webview.to_string(), navigation_epoch));
    }

    fn provider(&self) -> &dyn EmbedderKeystoreProvider {
        &self.provider
    }
}
