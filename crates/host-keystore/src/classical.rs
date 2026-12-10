use crate::error::KeystoreCryptoError;
use aes_gcm::{
    Aes128Gcm, Aes256Gcm, Nonce as AesNonce,
    aead::{Aead, KeyInit, Payload},
};
use argon2::{Algorithm as Argon2Alg, Argon2, Params as Argon2Params, Version as Argon2Version};
use chacha20poly1305::{ChaCha20Poly1305, Nonce as ChaChaNonce};
use core::fmt;
use ed25519_dalek::{
    Signature as Ed25519Sig, Signer as _, SigningKey, Verifier as _, VerifyingKey,
};
use fn_dsa::SHAKE256;
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use pbkdf2::pbkdf2_hmac;
use sha2::{Sha256, Sha384, Sha512};
use subtle::{Choice, ConstantTimeEq};
use x25519_dalek::{PublicKey as X25519PublicKeyRaw, StaticSecret};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Canonical RFC 7748 §6.1 Curve25519 low-order u-coordinates (bit 255 cleared).
const LOW_ORDER_X25519_POINTS: [[u8; 32]; 7] = [
    [0x00; 32],
    [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00,
    ],
    [
        0xe0, 0xeb, 0x7a, 0x7c, 0x3b, 0x41, 0xb8, 0xae, 0x16, 0x56, 0xe3, 0xfa, 0xf1, 0x9f, 0xc4,
        0x6a, 0xda, 0x09, 0x8d, 0xeb, 0x9c, 0x32, 0xb1, 0xfd, 0x86, 0x62, 0x05, 0x16, 0x5f, 0x49,
        0xb8, 0x00,
    ],
    [
        0x5f, 0x9c, 0x95, 0xbc, 0xa3, 0x50, 0x8c, 0x24, 0xb1, 0xd0, 0xb1, 0x55, 0x9c, 0x83, 0xef,
        0x5b, 0x04, 0x44, 0x5c, 0xc4, 0x58, 0x1c, 0x8e, 0x86, 0xd8, 0x22, 0x4e, 0xdd, 0xd0, 0x9f,
        0x11, 0x57,
    ],
    [
        0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x7f,
    ],
    [
        0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x7f,
    ],
    [
        0xee, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x7f,
    ],
];

/// Zeroizing secret byte container with redacted `Debug` and constant-time equality.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct SecretBytes {
    bytes: Vec<u8>,
}

impl SecretBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretBytes")
            .field("len", &self.bytes.len())
            .field("bytes", &"[REDACTED]")
            .finish()
    }
}

impl ConstantTimeEq for SecretBytes {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.bytes.as_slice().ct_eq(other.bytes.as_slice())
    }
}

impl PartialEq for SecretBytes {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.ct_eq(other))
    }
}

impl Eq for SecretBytes {}

/// Fills a slice with OS cryptographic randomness.
pub fn fill_os_random(dest: &mut [u8]) -> Result<(), KeystoreCryptoError> {
    getrandom::fill(dest).map_err(|_| KeystoreCryptoError::CryptoFailure)
}

/// Expands domain-separated inputs using `SHAKE256` XOF.
pub fn shake256_xof(parts: &[&[u8]], out: &mut [u8]) {
    let mut xof = SHAKE256::new();
    for part in parts {
        xof.inject(part);
    }
    xof.flip();
    xof.extract(out);
}

/// Constant-time check returning `true` iff all 32 bytes are zero.
#[inline]
pub fn is_all_zero_32(buf: &[u8; 32]) -> bool {
    bool::from(buf.ct_eq(&[0u8; 32]))
}

/// Fail-closed rejection of an all-zero 32-byte Diffie-Hellman shared secret.
#[inline]
pub fn reject_all_zero_secret(secret: &[u8; 32]) -> Result<(), KeystoreCryptoError> {
    if is_all_zero_32(secret) {
        return Err(KeystoreCryptoError::CryptoFailure);
    }
    Ok(())
}

/// Fail-closed constant-time rejection of RFC 7748 §6.1 low-order Curve25519 points.
pub fn reject_weak_x25519_point(point: &[u8; 32]) -> Result<(), KeystoreCryptoError> {
    let mut masked = *point;
    masked[31] &= 0x7f;
    let mut weak = 0u8;
    for bad in &LOW_ORDER_X25519_POINTS {
        weak |= masked.ct_eq(bad).unwrap_u8();
    }
    if weak != 0 {
        return Err(KeystoreCryptoError::CryptoFailure);
    }
    Ok(())
}

// ── Ed25519 ──────────────────────────────────────────────────────────────────

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct Ed25519SecretKey {
    bytes: [u8; 32],
}

impl fmt::Debug for Ed25519SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519SecretKey")
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl Ed25519SecretKey {
    pub fn generate() -> Result<(Self, [u8; 32]), KeystoreCryptoError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut seed[..])?;
        Ok(Self::from_seed(&seed))
    }

    pub fn from_seed(seed: &[u8; 32]) -> (Self, [u8; 32]) {
        let sk = SigningKey::from_bytes(seed);
        let pk = sk.verifying_key().to_bytes();
        (Self { bytes: *seed }, pk)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if bytes.len() != 32 {
            return Err(KeystoreCryptoError::Malformed);
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(bytes);
        Ok(Self { bytes: arr })
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }

    pub fn public_key_bytes(&self) -> [u8; 32] {
        SigningKey::from_bytes(&self.bytes)
            .verifying_key()
            .to_bytes()
    }

    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        let sk = SigningKey::from_bytes(&self.bytes);
        sk.sign(msg).to_bytes()
    }
}

pub fn ed25519_verify(
    pk_bytes: &[u8],
    msg: &[u8],
    sig_bytes: &[u8],
) -> Result<(), KeystoreCryptoError> {
    if pk_bytes.len() != 32 || sig_bytes.len() != 64 {
        return Err(KeystoreCryptoError::Malformed);
    }
    let pk_arr: [u8; 32] = pk_bytes.try_into().unwrap();
    let sig_arr: [u8; 64] = sig_bytes.try_into().unwrap();
    let vk = VerifyingKey::from_bytes(&pk_arr).map_err(|_| KeystoreCryptoError::Malformed)?;
    let sig = Ed25519Sig::from_bytes(&sig_arr);
    vk.verify(msg, &sig)
        .map_err(|_| KeystoreCryptoError::CryptoFailure)
}

// ── X25519 ───────────────────────────────────────────────────────────────────

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct X25519SecretKey {
    bytes: [u8; 32],
}

impl fmt::Debug for X25519SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("X25519SecretKey")
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl X25519SecretKey {
    pub fn generate() -> Result<(Self, [u8; 32]), KeystoreCryptoError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut seed[..])?;
        Ok(Self::from_seed(&seed))
    }

    pub fn from_seed(seed: &[u8; 32]) -> (Self, [u8; 32]) {
        let secret = StaticSecret::from(*seed);
        let pk = X25519PublicKeyRaw::from(&secret).to_bytes();
        (Self { bytes: *seed }, pk)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if bytes.len() != 32 {
            return Err(KeystoreCryptoError::Malformed);
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(bytes);
        Ok(Self { bytes: arr })
    }

    pub fn public_key_bytes(&self) -> [u8; 32] {
        let secret = StaticSecret::from(self.bytes);
        X25519PublicKeyRaw::from(&secret).to_bytes()
    }

    pub fn diffie_hellman(&self, peer_pk: &[u8; 32]) -> Result<[u8; 32], KeystoreCryptoError> {
        reject_weak_x25519_point(peer_pk)?;
        let secret = StaticSecret::from(self.bytes);
        let peer = X25519PublicKeyRaw::from(*peer_pk);
        let shared = secret.diffie_hellman(&peer).to_bytes();
        reject_all_zero_secret(&shared)?;
        Ok(shared)
    }
}

// ── Symmetric AEAD (AES-GCM & ChaCha20-Poly1305) ────────────────────────────

pub fn aes256_gcm_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, KeystoreCryptoError> {
    let cipher = Aes256Gcm::new(key.into());
    cipher
        .encrypt(
            &AesNonce::from(*nonce),
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)
}

pub fn aes256_gcm_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    let cipher = Aes256Gcm::new(key.into());
    let pt = cipher
        .decrypt(
            &AesNonce::from(*nonce),
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
    Ok(Zeroizing::new(pt))
}

pub fn aes128_gcm_seal(
    key: &[u8; 16],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, KeystoreCryptoError> {
    let cipher = Aes128Gcm::new(key.into());
    cipher
        .encrypt(
            &AesNonce::from(*nonce),
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)
}

pub fn aes128_gcm_open(
    key: &[u8; 16],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    let cipher = Aes128Gcm::new(key.into());
    let pt = cipher
        .decrypt(
            &AesNonce::from(*nonce),
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
    Ok(Zeroizing::new(pt))
}

pub fn chacha20_poly1305_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, KeystoreCryptoError> {
    let cipher = ChaCha20Poly1305::new(key.into());
    cipher
        .encrypt(
            &ChaChaNonce::from(*nonce),
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)
}

pub fn chacha20_poly1305_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    let cipher = ChaCha20Poly1305::new(key.into());
    let pt = cipher
        .decrypt(
            &ChaChaNonce::from(*nonce),
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
    Ok(Zeroizing::new(pt))
}

// ── MAC & KDF (HMAC, HKDF, PBKDF2, Argon2d/i/id) ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashAlg {
    Sha256,
    Sha384,
    Sha512,
}

pub fn hmac_sign(alg: HashAlg, key: &[u8], msg: &[u8]) -> Result<Vec<u8>, KeystoreCryptoError> {
    match alg {
        HashAlg::Sha256 => {
            let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(key)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            Mac::update(&mut mac, msg);
            Ok(mac.finalize().into_bytes().to_vec())
        }
        HashAlg::Sha384 => {
            let mut mac = <Hmac<Sha384> as KeyInit>::new_from_slice(key)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            Mac::update(&mut mac, msg);
            Ok(mac.finalize().into_bytes().to_vec())
        }
        HashAlg::Sha512 => {
            let mut mac = <Hmac<Sha512> as KeyInit>::new_from_slice(key)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            Mac::update(&mut mac, msg);
            Ok(mac.finalize().into_bytes().to_vec())
        }
    }
}

pub fn hmac_verify(
    alg: HashAlg,
    key: &[u8],
    msg: &[u8],
    tag: &[u8],
) -> Result<bool, KeystoreCryptoError> {
    let expected = hmac_sign(alg, key, msg)?;
    if expected.len() != tag.len() {
        return Ok(false);
    }
    Ok(bool::from(expected.as_slice().ct_eq(tag)))
}

pub fn hkdf_derive(
    alg: HashAlg,
    salt: &[u8],
    ikm: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    let mut okm = Zeroizing::new(vec![0u8; out_len]);
    match alg {
        HashAlg::Sha256 => {
            let hk = Hkdf::<Sha256>::new(Some(salt), ikm);
            hk.expand(info, &mut okm)
                .map_err(|_| KeystoreCryptoError::Range)?;
        }
        HashAlg::Sha384 => {
            let hk = Hkdf::<Sha384>::new(Some(salt), ikm);
            hk.expand(info, &mut okm)
                .map_err(|_| KeystoreCryptoError::Range)?;
        }
        HashAlg::Sha512 => {
            let hk = Hkdf::<Sha512>::new(Some(salt), ikm);
            hk.expand(info, &mut okm)
                .map_err(|_| KeystoreCryptoError::Range)?;
        }
    }
    Ok(okm)
}

pub fn pbkdf2_sha256(
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    out_len: usize,
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    if iterations == 0 || out_len == 0 {
        return Err(KeystoreCryptoError::Range);
    }
    let mut out = Zeroizing::new(vec![0u8; out_len]);
    pbkdf2_hmac::<Sha256>(password, salt, iterations, &mut out);
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Argon2Variant {
    Argon2d,
    Argon2i,
    Argon2id,
}

pub fn argon2_derive(
    variant: Argon2Variant,
    password: &[u8],
    salt: &[u8],
    m_cost_kib: u32,
    t_cost: u32,
    p_cost: u32,
    out_len: usize,
) -> Result<Zeroizing<Vec<u8>>, KeystoreCryptoError> {
    let alg = match variant {
        Argon2Variant::Argon2d => Argon2Alg::Argon2d,
        Argon2Variant::Argon2i => Argon2Alg::Argon2i,
        Argon2Variant::Argon2id => Argon2Alg::Argon2id,
    };
    let params = Argon2Params::new(m_cost_kib, t_cost, p_cost, Some(out_len))
        .map_err(|_| KeystoreCryptoError::Range)?;
    let ctx = Argon2::new(alg, Argon2Version::V0x13, params);
    let mut out = Zeroizing::new(vec![0u8; out_len]);
    ctx.hash_password_into(password, salt, &mut out)
        .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
    Ok(out)
}
