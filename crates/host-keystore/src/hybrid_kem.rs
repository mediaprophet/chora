use crate::classical::{
    X25519SecretKey, fill_os_random, reject_all_zero_secret, reject_weak_x25519_point, shake256_xof,
};
use crate::error::KeystoreCryptoError;
use crate::pqc::{
    ML_KEM_768_CT_LEN, ML_KEM_768_PK_LEN, ML_KEM_1024_CT_LEN, ML_KEM_1024_PK_LEN, MlKemCiphertext,
    MlKemPublicKey, MlKemSecretKey, MlKemVariant, ml_kem_decapsulate,
    ml_kem_encapsulate_deterministic, ml_kem_keygen_from_seed,
};
use core::fmt;
use sha3::{Digest, Sha3_256};
use subtle::{Choice, ConstantTimeEq};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// IETF X-Wing combiner label: `\.//^\` (`0x5c 0x2e 0x2f 0x2f 0x5e 0x5c`).
pub const XWING_LABEL: [u8; 6] = [0x5c, 0x2e, 0x2f, 0x2f, 0x5e, 0x5c];
pub const XWING_PK_LEN: usize = ML_KEM_768_PK_LEN + 32;
pub const XWING_CT_LEN: usize = ML_KEM_768_CT_LEN + 32;

/// CNSA 2.0 hybrid KEM domain label (`ML-KEM-1024 + X25519`).
pub const CNSA2_HYBRID_LABEL: &[u8] = b"QUALIA-CNSA2-MLKEM1024-X25519-V1";
pub const CNSA2_PK_LEN: usize = ML_KEM_1024_PK_LEN + 32;
pub const CNSA2_CT_LEN: usize = ML_KEM_1024_CT_LEN + 32;

// ── IETF X-Wing (ML-KEM-768 + X25519) ────────────────────────────────────────

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XWingPublicKey {
    bytes: [u8; XWING_PK_LEN],
}

impl XWingPublicKey {
    pub fn from_bytes(src: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if src.len() < XWING_PK_LEN {
            return Err(KeystoreCryptoError::Truncated);
        }
        if src.len() != XWING_PK_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        let _ = MlKemPublicKey::from_slice(MlKemVariant::MlKem768, &src[..ML_KEM_768_PK_LEN])?;
        let pk_x: [u8; 32] = src[ML_KEM_768_PK_LEN..].try_into().unwrap();
        reject_weak_x25519_point(&pk_x)?;
        let mut bytes = [0u8; XWING_PK_LEN];
        bytes.copy_from_slice(src);
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; XWING_PK_LEN] {
        &self.bytes
    }

    pub fn ml_kem_pk(&self) -> &[u8] {
        &self.bytes[..ML_KEM_768_PK_LEN]
    }

    pub fn x25519_pk(&self) -> [u8; 32] {
        self.bytes[ML_KEM_768_PK_LEN..].try_into().unwrap()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XWingCiphertext {
    bytes: [u8; XWING_CT_LEN],
}

impl XWingCiphertext {
    pub fn from_bytes(src: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if src.len() < XWING_CT_LEN {
            return Err(KeystoreCryptoError::Truncated);
        }
        if src.len() != XWING_CT_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        let ct_x: [u8; 32] = src[ML_KEM_768_CT_LEN..].try_into().unwrap();
        reject_weak_x25519_point(&ct_x)?;
        let mut bytes = [0u8; XWING_CT_LEN];
        bytes.copy_from_slice(src);
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; XWING_CT_LEN] {
        &self.bytes
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct XWingSecretKey {
    seed: [u8; 32],
    #[zeroize(skip)]
    pk_bytes: [u8; XWING_PK_LEN],
}

impl fmt::Debug for XWingSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XWingSecretKey")
            .field("seed", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct XWingSharedSecret(pub [u8; 32]);

impl fmt::Debug for XWingSharedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("XWingSharedSecret")
            .field(&"[REDACTED]")
            .finish()
    }
}

impl ConstantTimeEq for XWingSharedSecret {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.0.ct_eq(&other.0)
    }
}

impl PartialEq for XWingSharedSecret {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.ct_eq(other))
    }
}

impl Eq for XWingSharedSecret {}

impl XWingSecretKey {
    pub fn generate() -> Result<(Self, XWingPublicKey), KeystoreCryptoError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut seed[..])?;
        Self::from_seed(&seed)
    }

    pub fn from_seed(seed: &[u8; 32]) -> Result<(Self, XWingPublicKey), KeystoreCryptoError> {
        let (_sk_m, pk_m, _sk_x, pk_x) = expand_xwing_seed(seed);
        let mut pk_bytes = [0u8; XWING_PK_LEN];
        pk_bytes[..ML_KEM_768_PK_LEN].copy_from_slice(pk_m.as_bytes());
        pk_bytes[ML_KEM_768_PK_LEN..].copy_from_slice(&pk_x);
        let pk = XWingPublicKey::from_bytes(&pk_bytes)?;
        Ok((
            Self {
                seed: *seed,
                pk_bytes,
            },
            pk,
        ))
    }

    pub fn public_key(&self) -> XWingPublicKey {
        XWingPublicKey {
            bytes: self.pk_bytes,
        }
    }
}

fn expand_xwing_seed(
    seed: &[u8; 32],
) -> (MlKemSecretKey, MlKemPublicKey, X25519SecretKey, [u8; 32]) {
    let mut expanded = Zeroizing::new([0u8; 96]);
    shake256_xof(&[seed], &mut expanded[..]);
    let d: [u8; 32] = expanded[0..32].try_into().unwrap();
    let z: [u8; 32] = expanded[32..64].try_into().unwrap();
    let sk_x_seed: [u8; 32] = expanded[64..96].try_into().unwrap();
    let (sk_m, pk_m) = ml_kem_keygen_from_seed(MlKemVariant::MlKem768, &d, &z);
    let (sk_x, pk_x) = X25519SecretKey::from_seed(&sk_x_seed);
    (sk_m, pk_m, sk_x, pk_x)
}

fn xwing_combiner(ss_m: &[u8; 32], ss_x: &[u8; 32], ct_x: &[u8; 32], pk_x: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(ss_m);
    h.update(ss_x);
    h.update(ct_x);
    h.update(pk_x);
    h.update(XWING_LABEL);
    h.finalize().into()
}

pub fn xwing_encapsulate(
    pk: &XWingPublicKey,
) -> Result<(XWingCiphertext, XWingSharedSecret), KeystoreCryptoError> {
    let mut eseed = Zeroizing::new([0u8; 64]);
    fill_os_random(&mut eseed[..])?;
    xwing_encapsulate_deterministic(pk, &eseed)
}

pub fn xwing_encapsulate_deterministic(
    pk: &XWingPublicKey,
    eseed: &[u8; 64],
) -> Result<(XWingCiphertext, XWingSharedSecret), KeystoreCryptoError> {
    let m: [u8; 32] = eseed[0..32].try_into().unwrap();
    let ek_x_seed: [u8; 32] = eseed[32..64].try_into().unwrap();

    let mlkem_pk = MlKemPublicKey::from_slice(MlKemVariant::MlKem768, pk.ml_kem_pk())?;
    let (ss_m, ct_m) = ml_kem_encapsulate_deterministic(&mlkem_pk, &m)?;

    let (sk_x, ct_x) = X25519SecretKey::from_seed(&ek_x_seed);
    let pk_x = pk.x25519_pk();
    let ss_x = sk_x.diffie_hellman(&pk_x)?;

    let ss = xwing_combiner(&ss_m.0, &ss_x, &ct_x, &pk_x);
    reject_all_zero_secret(&ss)?;

    let mut ct_bytes = [0u8; XWING_CT_LEN];
    ct_bytes[..ML_KEM_768_CT_LEN].copy_from_slice(ct_m.as_bytes());
    ct_bytes[ML_KEM_768_CT_LEN..].copy_from_slice(&ct_x);
    Ok((XWingCiphertext { bytes: ct_bytes }, XWingSharedSecret(ss)))
}

pub fn xwing_decapsulate(
    sk: &XWingSecretKey,
    ct: &XWingCiphertext,
) -> Result<XWingSharedSecret, KeystoreCryptoError> {
    let (sk_m, _pk_m, sk_x, pk_x) = expand_xwing_seed(&sk.seed);
    let ct_m = MlKemCiphertext::from_slice(MlKemVariant::MlKem768, &ct.bytes[..ML_KEM_768_CT_LEN])?;
    let ss_m = ml_kem_decapsulate(&sk_m, &ct_m)?;
    let ct_x: [u8; 32] = ct.bytes[ML_KEM_768_CT_LEN..].try_into().unwrap();
    let ss_x = sk_x.diffie_hellman(&ct_x)?;
    let ss = xwing_combiner(&ss_m.0, &ss_x, &ct_x, &pk_x);
    reject_all_zero_secret(&ss)?;
    Ok(XWingSharedSecret(ss))
}

// ── CNSA 2.0 Hybrid KEM (ML-KEM-1024 + X25519) ───────────────────────────────

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cnsa2PublicKey {
    bytes: [u8; CNSA2_PK_LEN],
}

impl Cnsa2PublicKey {
    pub fn from_bytes(src: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if src.len() < CNSA2_PK_LEN {
            return Err(KeystoreCryptoError::Truncated);
        }
        if src.len() != CNSA2_PK_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        let _ = MlKemPublicKey::from_slice(MlKemVariant::MlKem1024, &src[..ML_KEM_1024_PK_LEN])?;
        let pk_x: [u8; 32] = src[ML_KEM_1024_PK_LEN..].try_into().unwrap();
        reject_weak_x25519_point(&pk_x)?;
        let mut bytes = [0u8; CNSA2_PK_LEN];
        bytes.copy_from_slice(src);
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; CNSA2_PK_LEN] {
        &self.bytes
    }

    pub fn ml_kem_pk(&self) -> &[u8] {
        &self.bytes[..ML_KEM_1024_PK_LEN]
    }

    pub fn x25519_pk(&self) -> [u8; 32] {
        self.bytes[ML_KEM_1024_PK_LEN..].try_into().unwrap()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cnsa2Ciphertext {
    bytes: [u8; CNSA2_CT_LEN],
}

impl Cnsa2Ciphertext {
    pub fn from_bytes(src: &[u8]) -> Result<Self, KeystoreCryptoError> {
        if src.len() < CNSA2_CT_LEN {
            return Err(KeystoreCryptoError::Truncated);
        }
        if src.len() != CNSA2_CT_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        let ct_x: [u8; 32] = src[ML_KEM_1024_CT_LEN..].try_into().unwrap();
        reject_weak_x25519_point(&ct_x)?;
        let mut bytes = [0u8; CNSA2_CT_LEN];
        bytes.copy_from_slice(src);
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; CNSA2_CT_LEN] {
        &self.bytes
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct Cnsa2SecretKey {
    seed: [u8; 32],
    #[zeroize(skip)]
    pk_bytes: [u8; CNSA2_PK_LEN],
}

impl fmt::Debug for Cnsa2SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cnsa2SecretKey")
            .field("seed", &"[REDACTED]")
            .finish()
    }
}

impl Cnsa2SecretKey {
    pub fn generate() -> Result<(Self, Cnsa2PublicKey), KeystoreCryptoError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut seed[..])?;
        Self::from_seed(&seed)
    }

    pub fn from_seed(seed: &[u8; 32]) -> Result<(Self, Cnsa2PublicKey), KeystoreCryptoError> {
        let (_sk_m, pk_m, _sk_x, pk_x) = expand_cnsa2_seed(seed);
        let mut pk_bytes = [0u8; CNSA2_PK_LEN];
        pk_bytes[..ML_KEM_1024_PK_LEN].copy_from_slice(pk_m.as_bytes());
        pk_bytes[ML_KEM_1024_PK_LEN..].copy_from_slice(&pk_x);
        let pk = Cnsa2PublicKey::from_bytes(&pk_bytes)?;
        Ok((
            Self {
                seed: *seed,
                pk_bytes,
            },
            pk,
        ))
    }

    pub fn public_key(&self) -> Cnsa2PublicKey {
        Cnsa2PublicKey {
            bytes: self.pk_bytes,
        }
    }
}

fn expand_cnsa2_seed(
    seed: &[u8; 32],
) -> (MlKemSecretKey, MlKemPublicKey, X25519SecretKey, [u8; 32]) {
    let mut expanded = Zeroizing::new([0u8; 96]);
    shake256_xof(
        &[b"qualia:cnsa2-hybrid-kem-v1:keygen", seed],
        &mut expanded[..],
    );
    let d: [u8; 32] = expanded[0..32].try_into().unwrap();
    let z: [u8; 32] = expanded[32..64].try_into().unwrap();
    let sk_x_seed: [u8; 32] = expanded[64..96].try_into().unwrap();
    let (sk_m, pk_m) = ml_kem_keygen_from_seed(MlKemVariant::MlKem1024, &d, &z);
    let (sk_x, pk_x) = X25519SecretKey::from_seed(&sk_x_seed);
    (sk_m, pk_m, sk_x, pk_x)
}

fn cnsa2_combiner(ss_m: &[u8; 32], ss_x: &[u8; 32], ct_x: &[u8; 32], pk_x: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(ss_m);
    h.update(ss_x);
    h.update(ct_x);
    h.update(pk_x);
    h.update(CNSA2_HYBRID_LABEL);
    h.finalize().into()
}

pub fn cnsa2_encapsulate(
    pk: &Cnsa2PublicKey,
) -> Result<(Cnsa2Ciphertext, XWingSharedSecret), KeystoreCryptoError> {
    let mut eseed = Zeroizing::new([0u8; 64]);
    fill_os_random(&mut eseed[..])?;
    cnsa2_encapsulate_deterministic(pk, &eseed)
}

pub fn cnsa2_encapsulate_deterministic(
    pk: &Cnsa2PublicKey,
    eseed: &[u8; 64],
) -> Result<(Cnsa2Ciphertext, XWingSharedSecret), KeystoreCryptoError> {
    let m: [u8; 32] = eseed[0..32].try_into().unwrap();
    let ek_x_seed: [u8; 32] = eseed[32..64].try_into().unwrap();
    let mlkem_pk = MlKemPublicKey::from_slice(MlKemVariant::MlKem1024, pk.ml_kem_pk())?;
    let (ss_m, ct_m) = ml_kem_encapsulate_deterministic(&mlkem_pk, &m)?;

    let (sk_x, ct_x) = X25519SecretKey::from_seed(&ek_x_seed);
    let pk_x = pk.x25519_pk();
    let ss_x = sk_x.diffie_hellman(&pk_x)?;

    let ss = cnsa2_combiner(&ss_m.0, &ss_x, &ct_x, &pk_x);
    reject_all_zero_secret(&ss)?;

    let mut ct_bytes = [0u8; CNSA2_CT_LEN];
    ct_bytes[..ML_KEM_1024_CT_LEN].copy_from_slice(ct_m.as_bytes());
    ct_bytes[ML_KEM_1024_CT_LEN..].copy_from_slice(&ct_x);
    Ok((Cnsa2Ciphertext { bytes: ct_bytes }, XWingSharedSecret(ss)))
}

pub fn cnsa2_decapsulate(
    sk: &Cnsa2SecretKey,
    ct: &Cnsa2Ciphertext,
) -> Result<XWingSharedSecret, KeystoreCryptoError> {
    let (sk_m, _pk_m, sk_x, pk_x) = expand_cnsa2_seed(&sk.seed);
    let ct_m =
        MlKemCiphertext::from_slice(MlKemVariant::MlKem1024, &ct.bytes[..ML_KEM_1024_CT_LEN])?;
    let ss_m = ml_kem_decapsulate(&sk_m, &ct_m)?;
    let ct_x: [u8; 32] = ct.bytes[ML_KEM_1024_CT_LEN..].try_into().unwrap();
    let ss_x = sk_x.diffie_hellman(&ct_x)?;
    let ss = cnsa2_combiner(&ss_m.0, &ss_x, &ct_x, &pk_x);
    reject_all_zero_secret(&ss)?;
    Ok(XWingSharedSecret(ss))
}
