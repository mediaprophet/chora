use crate::classical::fill_os_random;
use crate::error::KeystoreCryptoError;
use core::fmt;
use fips203::traits::{Decaps, Encaps, KeyGen as KemKeyGen, SerDes as KemSerDes};
use fips204::traits::{
    KeyGen as DsaKeyGen, SerDes as DsaSerDes, Signer as DsaSigner, Verifier as DsaVerifier,
};
use fips205::traits::{
    KeyGen as SlhKeyGen, SerDes as SlhSerDes, Signer as SlhSigner, Verifier as SlhVerifier,
};
use fn_dsa::{
    DOMAIN_NONE, FN_DSA_LOGN_512, FN_DSA_LOGN_1024, HASH_ID_RAW, KeyPairGenerator,
    KeyPairGeneratorStandard, SigningKey as FnSigningKey, SigningKeyStandard,
    VerifyingKey as FnVerifyingKey, VerifyingKeyStandard, sign_key_size, signature_size,
    vrfy_key_size,
};
use hqc_kem::{hqc128, hqc192, hqc256};
use subtle::{Choice, ConstantTimeEq};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

pub const ML_KEM_SS_LEN: usize = 32;
pub const ML_KEM_512_PK_LEN: usize = fips203::ml_kem_512::EK_LEN;
pub const ML_KEM_512_SK_LEN: usize = fips203::ml_kem_512::DK_LEN;
pub const ML_KEM_512_CT_LEN: usize = fips203::ml_kem_512::CT_LEN;
pub const ML_KEM_768_PK_LEN: usize = fips203::ml_kem_768::EK_LEN;
pub const ML_KEM_768_SK_LEN: usize = fips203::ml_kem_768::DK_LEN;
pub const ML_KEM_768_CT_LEN: usize = fips203::ml_kem_768::CT_LEN;
pub const ML_KEM_1024_PK_LEN: usize = fips203::ml_kem_1024::EK_LEN;
pub const ML_KEM_1024_SK_LEN: usize = fips203::ml_kem_1024::DK_LEN;
pub const ML_KEM_1024_CT_LEN: usize = fips203::ml_kem_1024::CT_LEN;

pub const MAX_ML_DSA_CTX_LEN: usize = 255;
pub const ML_DSA_44_PK_LEN: usize = fips204::ml_dsa_44::PK_LEN;
pub const ML_DSA_44_SK_LEN: usize = fips204::ml_dsa_44::SK_LEN;
pub const ML_DSA_44_SIG_LEN: usize = fips204::ml_dsa_44::SIG_LEN;
pub const ML_DSA_65_PK_LEN: usize = fips204::ml_dsa_65::PK_LEN;
pub const ML_DSA_65_SK_LEN: usize = fips204::ml_dsa_65::SK_LEN;
pub const ML_DSA_65_SIG_LEN: usize = fips204::ml_dsa_65::SIG_LEN;
pub const ML_DSA_87_PK_LEN: usize = fips204::ml_dsa_87::PK_LEN;
pub const ML_DSA_87_SK_LEN: usize = fips204::ml_dsa_87::SK_LEN;
pub const ML_DSA_87_SIG_LEN: usize = fips204::ml_dsa_87::SIG_LEN;

// ═════════════════════════════════════════════════════════════════════════════
// FIPS 203: ML-KEM-512 / 768 / 1024
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlKemVariant {
    MlKem512,
    MlKem768,
    MlKem1024,
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MlKemSecretKey {
    #[zeroize(skip)]
    variant: MlKemVariant,
    bytes: Vec<u8>,
}

impl fmt::Debug for MlKemSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlKemSecretKey")
            .field("variant", &self.variant)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl MlKemSecretKey {
    pub fn variant(&self) -> MlKemVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn from_bytes(variant: MlKemVariant, bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlKemVariant::MlKem512 => ML_KEM_512_SK_LEN,
            MlKemVariant::MlKem768 => ML_KEM_768_SK_LEN,
            MlKemVariant::MlKem1024 => ML_KEM_1024_SK_LEN,
        };
        if bytes.len() < expected {
            return Err(KeystoreCryptoError::Truncated);
        }
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        match variant {
            MlKemVariant::MlKem512 => {
                let arr: [u8; ML_KEM_512_SK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_512::DecapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlKemVariant::MlKem768 => {
                let arr: [u8; ML_KEM_768_SK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_768::DecapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlKemVariant::MlKem1024 => {
                let arr: [u8; ML_KEM_1024_SK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_1024::DecapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MlKemPublicKey {
    variant: MlKemVariant,
    bytes: Vec<u8>,
}

impl MlKemPublicKey {
    pub fn variant(&self) -> MlKemVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn from_slice(variant: MlKemVariant, bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlKemVariant::MlKem512 => ML_KEM_512_PK_LEN,
            MlKemVariant::MlKem768 => ML_KEM_768_PK_LEN,
            MlKemVariant::MlKem1024 => ML_KEM_1024_PK_LEN,
        };
        if bytes.len() < expected {
            return Err(KeystoreCryptoError::Truncated);
        }
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        match variant {
            MlKemVariant::MlKem512 => {
                let arr: [u8; ML_KEM_512_PK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_512::EncapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlKemVariant::MlKem768 => {
                let arr: [u8; ML_KEM_768_PK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_768::EncapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlKemVariant::MlKem1024 => {
                let arr: [u8; ML_KEM_1024_PK_LEN] = bytes.try_into().unwrap();
                fips203::ml_kem_1024::EncapsKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MlKemCiphertext {
    variant: MlKemVariant,
    bytes: Vec<u8>,
}

impl MlKemCiphertext {
    pub fn variant(&self) -> MlKemVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn from_slice(variant: MlKemVariant, bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlKemVariant::MlKem512 => ML_KEM_512_CT_LEN,
            MlKemVariant::MlKem768 => ML_KEM_768_CT_LEN,
            MlKemVariant::MlKem1024 => ML_KEM_1024_CT_LEN,
        };
        if bytes.len() < expected {
            return Err(KeystoreCryptoError::Truncated);
        }
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MlKemSharedSecret(pub [u8; ML_KEM_SS_LEN]);

impl fmt::Debug for MlKemSharedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MlKemSharedSecret")
            .field(&"[REDACTED]")
            .finish()
    }
}

impl ConstantTimeEq for MlKemSharedSecret {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.0.ct_eq(&other.0)
    }
}

impl PartialEq for MlKemSharedSecret {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.ct_eq(other))
    }
}

impl Eq for MlKemSharedSecret {}

pub fn ml_kem_keygen(
    variant: MlKemVariant,
) -> Result<(MlKemSecretKey, MlKemPublicKey), KeystoreCryptoError> {
    let mut d = Zeroizing::new([0u8; 32]);
    let mut z = Zeroizing::new([0u8; 32]);
    fill_os_random(&mut d[..])?;
    fill_os_random(&mut z[..])?;
    Ok(ml_kem_keygen_from_seed(variant, &d, &z))
}

pub fn ml_kem_keygen_from_seed(
    variant: MlKemVariant,
    d: &[u8; 32],
    z: &[u8; 32],
) -> (MlKemSecretKey, MlKemPublicKey) {
    match variant {
        MlKemVariant::MlKem512 => {
            let (ek, dk) = fips203::ml_kem_512::KG::keygen_from_seed(*d, *z);
            (
                MlKemSecretKey {
                    variant,
                    bytes: dk.into_bytes().to_vec(),
                },
                MlKemPublicKey {
                    variant,
                    bytes: ek.into_bytes().to_vec(),
                },
            )
        }
        MlKemVariant::MlKem768 => {
            let (ek, dk) = fips203::ml_kem_768::KG::keygen_from_seed(*d, *z);
            (
                MlKemSecretKey {
                    variant,
                    bytes: dk.into_bytes().to_vec(),
                },
                MlKemPublicKey {
                    variant,
                    bytes: ek.into_bytes().to_vec(),
                },
            )
        }
        MlKemVariant::MlKem1024 => {
            let (ek, dk) = fips203::ml_kem_1024::KG::keygen_from_seed(*d, *z);
            (
                MlKemSecretKey {
                    variant,
                    bytes: dk.into_bytes().to_vec(),
                },
                MlKemPublicKey {
                    variant,
                    bytes: ek.into_bytes().to_vec(),
                },
            )
        }
    }
}

pub fn ml_kem_encapsulate(
    pk: &MlKemPublicKey,
) -> Result<(MlKemSharedSecret, MlKemCiphertext), KeystoreCryptoError> {
    let mut m = Zeroizing::new([0u8; 32]);
    fill_os_random(&mut m[..])?;
    ml_kem_encapsulate_deterministic(pk, &m)
}

pub fn ml_kem_encapsulate_deterministic(
    pk: &MlKemPublicKey,
    m: &[u8; 32],
) -> Result<(MlKemSharedSecret, MlKemCiphertext), KeystoreCryptoError> {
    match pk.variant {
        MlKemVariant::MlKem512 => {
            let arr: [u8; ML_KEM_512_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ek = fips203::ml_kem_512::EncapsKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let (ss, ct) = ek.encaps_from_seed(m);
            Ok((
                MlKemSharedSecret(ss.into_bytes()),
                MlKemCiphertext {
                    variant: pk.variant,
                    bytes: ct.into_bytes().to_vec(),
                },
            ))
        }
        MlKemVariant::MlKem768 => {
            let arr: [u8; ML_KEM_768_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ek = fips203::ml_kem_768::EncapsKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let (ss, ct) = ek.encaps_from_seed(m);
            Ok((
                MlKemSharedSecret(ss.into_bytes()),
                MlKemCiphertext {
                    variant: pk.variant,
                    bytes: ct.into_bytes().to_vec(),
                },
            ))
        }
        MlKemVariant::MlKem1024 => {
            let arr: [u8; ML_KEM_1024_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ek = fips203::ml_kem_1024::EncapsKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let (ss, ct) = ek.encaps_from_seed(m);
            Ok((
                MlKemSharedSecret(ss.into_bytes()),
                MlKemCiphertext {
                    variant: pk.variant,
                    bytes: ct.into_bytes().to_vec(),
                },
            ))
        }
    }
}

pub fn ml_kem_decapsulate(
    sk: &MlKemSecretKey,
    ct: &MlKemCiphertext,
) -> Result<MlKemSharedSecret, KeystoreCryptoError> {
    if sk.variant != ct.variant {
        return Err(KeystoreCryptoError::Malformed);
    }
    match sk.variant {
        MlKemVariant::MlKem512 => {
            let dk_arr: [u8; ML_KEM_512_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_arr: [u8; ML_KEM_512_CT_LEN] = ct
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let dk = fips203::ml_kem_512::DecapsKey::try_from_bytes(dk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val = fips203::ml_kem_512::CipherText::try_from_bytes(ct_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk
                .try_decaps(&ct_val)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlKemSharedSecret(ss.into_bytes()))
        }
        MlKemVariant::MlKem768 => {
            let dk_arr: [u8; ML_KEM_768_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_arr: [u8; ML_KEM_768_CT_LEN] = ct
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let dk = fips203::ml_kem_768::DecapsKey::try_from_bytes(dk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val = fips203::ml_kem_768::CipherText::try_from_bytes(ct_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk
                .try_decaps(&ct_val)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlKemSharedSecret(ss.into_bytes()))
        }
        MlKemVariant::MlKem1024 => {
            let dk_arr: [u8; ML_KEM_1024_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_arr: [u8; ML_KEM_1024_CT_LEN] = ct
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let dk = fips203::ml_kem_1024::DecapsKey::try_from_bytes(dk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val = fips203::ml_kem_1024::CipherText::try_from_bytes(ct_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk
                .try_decaps(&ct_val)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlKemSharedSecret(ss.into_bytes()))
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// FIPS 204: ML-DSA-44 / 65 / 87 + HashML-DSA
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlDsaVariant {
    MlDsa44,
    MlDsa65,
    MlDsa87,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HashMlDsaAlg {
    Sha256,
    Sha512,
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MlDsaSecretKey {
    #[zeroize(skip)]
    variant: MlDsaVariant,
    bytes: Vec<u8>,
}

impl fmt::Debug for MlDsaSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlDsaSecretKey")
            .field("variant", &self.variant)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl MlDsaSecretKey {
    pub fn variant(&self) -> MlDsaVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn from_bytes(variant: MlDsaVariant, bytes: &[u8]) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlDsaVariant::MlDsa44 => ML_DSA_44_SK_LEN,
            MlDsaVariant::MlDsa65 => ML_DSA_65_SK_LEN,
            MlDsaVariant::MlDsa87 => ML_DSA_87_SK_LEN,
        };
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MlDsaPublicKey {
    variant: MlDsaVariant,
    bytes: Vec<u8>,
}

impl MlDsaPublicKey {
    pub fn variant(&self) -> MlDsaVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn try_from_slice(
        variant: MlDsaVariant,
        bytes: &[u8],
    ) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlDsaVariant::MlDsa44 => ML_DSA_44_PK_LEN,
            MlDsaVariant::MlDsa65 => ML_DSA_65_PK_LEN,
            MlDsaVariant::MlDsa87 => ML_DSA_87_PK_LEN,
        };
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        match variant {
            MlDsaVariant::MlDsa44 => {
                let arr: [u8; ML_DSA_44_PK_LEN] = bytes.try_into().unwrap();
                fips204::ml_dsa_44::PublicKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlDsaVariant::MlDsa65 => {
                let arr: [u8; ML_DSA_65_PK_LEN] = bytes.try_into().unwrap();
                fips204::ml_dsa_65::PublicKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
            MlDsaVariant::MlDsa87 => {
                let arr: [u8; ML_DSA_87_PK_LEN] = bytes.try_into().unwrap();
                fips204::ml_dsa_87::PublicKey::try_from_bytes(arr)
                    .map_err(|_| KeystoreCryptoError::Malformed)?;
            }
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MlDsaSignature {
    variant: MlDsaVariant,
    bytes: Vec<u8>,
}

impl MlDsaSignature {
    pub fn variant(&self) -> MlDsaVariant {
        self.variant
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn try_from_slice(
        variant: MlDsaVariant,
        bytes: &[u8],
    ) -> Result<Self, KeystoreCryptoError> {
        let expected = match variant {
            MlDsaVariant::MlDsa44 => ML_DSA_44_SIG_LEN,
            MlDsaVariant::MlDsa65 => ML_DSA_65_SIG_LEN,
            MlDsaVariant::MlDsa87 => ML_DSA_87_SIG_LEN,
        };
        if bytes.len() != expected {
            return Err(KeystoreCryptoError::Malformed);
        }
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }
}

pub fn ml_dsa_keygen(
    variant: MlDsaVariant,
) -> Result<(MlDsaSecretKey, MlDsaPublicKey), KeystoreCryptoError> {
    let mut xi = Zeroizing::new([0u8; 32]);
    fill_os_random(&mut xi[..])?;
    Ok(ml_dsa_keygen_from_seed(variant, &xi))
}

#[inline(never)]
pub fn ml_dsa_keygen_from_seed(
    variant: MlDsaVariant,
    xi: &[u8; 32],
) -> (MlDsaSecretKey, MlDsaPublicKey) {
    match variant {
        MlDsaVariant::MlDsa44 => {
            let (pk, sk) = fips204::ml_dsa_44::KG::keygen_from_seed(xi);
            (
                MlDsaSecretKey {
                    variant,
                    bytes: Zeroizing::new(sk.into_bytes()).to_vec(),
                },
                MlDsaPublicKey {
                    variant,
                    bytes: pk.into_bytes().to_vec(),
                },
            )
        }
        MlDsaVariant::MlDsa65 => {
            let (pk, sk) = fips204::ml_dsa_65::KG::keygen_from_seed(xi);
            (
                MlDsaSecretKey {
                    variant,
                    bytes: Zeroizing::new(sk.into_bytes()).to_vec(),
                },
                MlDsaPublicKey {
                    variant,
                    bytes: pk.into_bytes().to_vec(),
                },
            )
        }
        MlDsaVariant::MlDsa87 => {
            let (pk, sk) = fips204::ml_dsa_87::KG::keygen_from_seed(xi);
            (
                MlDsaSecretKey {
                    variant,
                    bytes: Zeroizing::new(sk.into_bytes()).to_vec(),
                },
                MlDsaPublicKey {
                    variant,
                    bytes: pk.into_bytes().to_vec(),
                },
            )
        }
    }
}

#[inline(never)]
pub fn ml_dsa_sign_with_context(
    sk: &MlDsaSecretKey,
    message: &[u8],
    ctx: &[u8],
) -> Result<MlDsaSignature, KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN {
        return Err(KeystoreCryptoError::Range);
    }
    match sk.variant {
        MlDsaVariant::MlDsa44 => {
            let arr: [u8; ML_DSA_44_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_44::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign(message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa65 => {
            let arr: [u8; ML_DSA_65_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_65::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign(message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa87 => {
            let arr: [u8; ML_DSA_87_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_87::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign(message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
    }
}

#[inline(never)]
pub fn ml_dsa_sign_deterministic(
    sk: &MlDsaSecretKey,
    message: &[u8],
    ctx: &[u8],
) -> Result<MlDsaSignature, KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN {
        return Err(KeystoreCryptoError::Range);
    }
    let rnd = [0u8; 32];
    match sk.variant {
        MlDsaVariant::MlDsa44 => {
            let arr: [u8; ML_DSA_44_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_44::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign_with_seed(&rnd, message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa65 => {
            let arr: [u8; ML_DSA_65_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_65::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign_with_seed(&rnd, message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa87 => {
            let arr: [u8; ML_DSA_87_SK_LEN] = sk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let priv_k = fips204::ml_dsa_87::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_sign_with_seed(&rnd, message, ctx)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
    }
}

#[inline(never)]
pub fn ml_dsa_verify_with_context(
    pk: &MlDsaPublicKey,
    message: &[u8],
    ctx: &[u8],
    sig: &MlDsaSignature,
) -> Result<(), KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN || pk.variant != sig.variant {
        return Err(KeystoreCryptoError::Malformed);
    }
    let ok = match pk.variant {
        MlDsaVariant::MlDsa44 => {
            let pk_arr: [u8; ML_DSA_44_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig_arr: [u8; ML_DSA_44_SIG_LEN] = sig
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let pub_k = fips204::ml_dsa_44::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.verify(message, &sig_arr, ctx)
        }
        MlDsaVariant::MlDsa65 => {
            let pk_arr: [u8; ML_DSA_65_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig_arr: [u8; ML_DSA_65_SIG_LEN] = sig
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let pub_k = fips204::ml_dsa_65::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.verify(message, &sig_arr, ctx)
        }
        MlDsaVariant::MlDsa87 => {
            let pk_arr: [u8; ML_DSA_87_PK_LEN] = pk
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig_arr: [u8; ML_DSA_87_SIG_LEN] = sig
                .bytes
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let pub_k = fips204::ml_dsa_87::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.verify(message, &sig_arr, ctx)
        }
    };
    if ok {
        Ok(())
    } else {
        Err(KeystoreCryptoError::CryptoFailure)
    }
}

#[inline(never)]
pub fn hash_ml_dsa_sign_deterministic(
    sk: &MlDsaSecretKey,
    alg: HashMlDsaAlg,
    message: &[u8],
    ctx: &[u8],
) -> Result<MlDsaSignature, KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN {
        return Err(KeystoreCryptoError::Range);
    }
    let ph = match alg {
        HashMlDsaAlg::Sha256 => fips204::Ph::SHA256,
        HashMlDsaAlg::Sha512 => fips204::Ph::SHA512,
    };
    let rnd = [0u8; 32];
    match sk.variant {
        MlDsaVariant::MlDsa44 => {
            let arr: [u8; ML_DSA_44_SK_LEN] = sk.bytes.as_slice().try_into().unwrap();
            let priv_k = fips204::ml_dsa_44::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_hash_sign_with_seed(&rnd, message, ctx, &ph)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa65 => {
            let arr: [u8; ML_DSA_65_SK_LEN] = sk.bytes.as_slice().try_into().unwrap();
            let priv_k = fips204::ml_dsa_65::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_hash_sign_with_seed(&rnd, message, ctx, &ph)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
        MlDsaVariant::MlDsa87 => {
            let arr: [u8; ML_DSA_87_SK_LEN] = sk.bytes.as_slice().try_into().unwrap();
            let priv_k = fips204::ml_dsa_87::PrivateKey::try_from_bytes(arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let sig = priv_k
                .try_hash_sign_with_seed(&rnd, message, ctx, &ph)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            Ok(MlDsaSignature {
                variant: sk.variant,
                bytes: sig.to_vec(),
            })
        }
    }
}

#[inline(never)]
pub fn hash_ml_dsa_verify(
    pk: &MlDsaPublicKey,
    alg: HashMlDsaAlg,
    message: &[u8],
    ctx: &[u8],
    sig: &MlDsaSignature,
) -> Result<(), KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN || pk.variant != sig.variant {
        return Err(KeystoreCryptoError::Malformed);
    }
    let ph = match alg {
        HashMlDsaAlg::Sha256 => fips204::Ph::SHA256,
        HashMlDsaAlg::Sha512 => fips204::Ph::SHA512,
    };
    let ok = match pk.variant {
        MlDsaVariant::MlDsa44 => {
            let pk_arr: [u8; ML_DSA_44_PK_LEN] = pk.bytes.as_slice().try_into().unwrap();
            let sig_arr: [u8; ML_DSA_44_SIG_LEN] = sig.bytes.as_slice().try_into().unwrap();
            let pub_k = fips204::ml_dsa_44::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.hash_verify(message, &sig_arr, ctx, &ph)
        }
        MlDsaVariant::MlDsa65 => {
            let pk_arr: [u8; ML_DSA_65_PK_LEN] = pk.bytes.as_slice().try_into().unwrap();
            let sig_arr: [u8; ML_DSA_65_SIG_LEN] = sig.bytes.as_slice().try_into().unwrap();
            let pub_k = fips204::ml_dsa_65::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.hash_verify(message, &sig_arr, ctx, &ph)
        }
        MlDsaVariant::MlDsa87 => {
            let pk_arr: [u8; ML_DSA_87_PK_LEN] = pk.bytes.as_slice().try_into().unwrap();
            let sig_arr: [u8; ML_DSA_87_SIG_LEN] = sig.bytes.as_slice().try_into().unwrap();
            let pub_k = fips204::ml_dsa_87::PublicKey::try_from_bytes(pk_arr)
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            pub_k.hash_verify(message, &sig_arr, ctx, &ph)
        }
    };
    if ok {
        Ok(())
    } else {
        Err(KeystoreCryptoError::CryptoFailure)
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// FIPS 205: SLH-DSA (SHA2 & SHAKE parameter sets)
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlhDsaVariant {
    Sha2_128s,
    Sha2_128f,
    Sha2_192s,
    Sha2_192f,
    Sha2_256s,
    Sha2_256f,
    Shake128s,
    Shake128f,
    Shake192s,
    Shake192f,
    Shake256s,
    Shake256f,
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct SlhDsaSecretKey {
    #[zeroize(skip)]
    variant: SlhDsaVariant,
    bytes: Vec<u8>,
}

impl fmt::Debug for SlhDsaSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlhDsaSecretKey")
            .field("variant", &self.variant)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SlhDsaPublicKey {
    variant: SlhDsaVariant,
    bytes: Vec<u8>,
}

impl SlhDsaPublicKey {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SlhDsaSignature {
    variant: SlhDsaVariant,
    bytes: Vec<u8>,
}

impl SlhDsaSignature {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

macro_rules! slh_dispatch_keygen {
    ($mod:ident, $variant:expr) => {{
        let (pk, sk) =
            fips205::$mod::KG::try_keygen().map_err(|_| KeystoreCryptoError::CryptoFailure)?;
        Ok((
            SlhDsaSecretKey {
                variant: $variant,
                bytes: Zeroizing::new(sk.into_bytes()).to_vec(),
            },
            SlhDsaPublicKey {
                variant: $variant,
                bytes: pk.into_bytes().to_vec(),
            },
        ))
    }};
}

macro_rules! slh_dispatch_sign {
    ($mod:ident, $sk:expr, $msg:expr, $ctx:expr, $hedged:expr) => {{
        const SK_LEN: usize = fips205::$mod::SK_LEN;
        let mut sk_arr = Zeroizing::new([0u8; SK_LEN]);
        if $sk.bytes.len() != SK_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        sk_arr.copy_from_slice(&$sk.bytes);
        let priv_k = fips205::$mod::PrivateKey::try_from_bytes(&*sk_arr)
            .map_err(|_| KeystoreCryptoError::Malformed)?;
        let sig = priv_k
            .try_sign($msg, $ctx, $hedged)
            .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
        Ok(SlhDsaSignature {
            variant: $sk.variant,
            bytes: sig.to_vec(),
        })
    }};
}

macro_rules! slh_dispatch_verify {
    ($mod:ident, $pk:expr, $msg:expr, $ctx:expr, $sig:expr) => {{
        const PK_LEN: usize = fips205::$mod::PK_LEN;
        const SIG_LEN: usize = fips205::$mod::SIG_LEN;
        if $pk.bytes.len() != PK_LEN || $sig.bytes.len() != SIG_LEN {
            return Err(KeystoreCryptoError::Malformed);
        }
        let mut pk_arr = [0u8; PK_LEN];
        pk_arr.copy_from_slice(&$pk.bytes);
        let mut sig_arr = [0u8; SIG_LEN];
        sig_arr.copy_from_slice(&$sig.bytes);
        let pub_k = fips205::$mod::PublicKey::try_from_bytes(&pk_arr)
            .map_err(|_| KeystoreCryptoError::Malformed)?;
        if pub_k.verify($msg, &sig_arr, $ctx) {
            Ok(())
        } else {
            Err(KeystoreCryptoError::CryptoFailure)
        }
    }};
}

#[inline(never)]
pub fn slh_dsa_keygen(
    variant: SlhDsaVariant,
) -> Result<(SlhDsaSecretKey, SlhDsaPublicKey), KeystoreCryptoError> {
    match variant {
        SlhDsaVariant::Sha2_128s => slh_dispatch_keygen!(slh_dsa_sha2_128s, variant),
        SlhDsaVariant::Sha2_128f => slh_dispatch_keygen!(slh_dsa_sha2_128f, variant),
        SlhDsaVariant::Sha2_192s => slh_dispatch_keygen!(slh_dsa_sha2_192s, variant),
        SlhDsaVariant::Sha2_192f => slh_dispatch_keygen!(slh_dsa_sha2_192f, variant),
        SlhDsaVariant::Sha2_256s => slh_dispatch_keygen!(slh_dsa_sha2_256s, variant),
        SlhDsaVariant::Sha2_256f => slh_dispatch_keygen!(slh_dsa_sha2_256f, variant),
        SlhDsaVariant::Shake128s => slh_dispatch_keygen!(slh_dsa_shake_128s, variant),
        SlhDsaVariant::Shake128f => slh_dispatch_keygen!(slh_dsa_shake_128f, variant),
        SlhDsaVariant::Shake192s => slh_dispatch_keygen!(slh_dsa_shake_192s, variant),
        SlhDsaVariant::Shake192f => slh_dispatch_keygen!(slh_dsa_shake_192f, variant),
        SlhDsaVariant::Shake256s => slh_dispatch_keygen!(slh_dsa_shake_256s, variant),
        SlhDsaVariant::Shake256f => slh_dispatch_keygen!(slh_dsa_shake_256f, variant),
    }
}

#[inline(never)]
pub fn slh_dsa_sign(
    sk: &SlhDsaSecretKey,
    message: &[u8],
    ctx: &[u8],
    hedged: bool,
) -> Result<SlhDsaSignature, KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN {
        return Err(KeystoreCryptoError::Range);
    }
    match sk.variant {
        SlhDsaVariant::Sha2_128s => slh_dispatch_sign!(slh_dsa_sha2_128s, sk, message, ctx, hedged),
        SlhDsaVariant::Sha2_128f => slh_dispatch_sign!(slh_dsa_sha2_128f, sk, message, ctx, hedged),
        SlhDsaVariant::Sha2_192s => slh_dispatch_sign!(slh_dsa_sha2_192s, sk, message, ctx, hedged),
        SlhDsaVariant::Sha2_192f => slh_dispatch_sign!(slh_dsa_sha2_192f, sk, message, ctx, hedged),
        SlhDsaVariant::Sha2_256s => slh_dispatch_sign!(slh_dsa_sha2_256s, sk, message, ctx, hedged),
        SlhDsaVariant::Sha2_256f => slh_dispatch_sign!(slh_dsa_sha2_256f, sk, message, ctx, hedged),
        SlhDsaVariant::Shake128s => {
            slh_dispatch_sign!(slh_dsa_shake_128s, sk, message, ctx, hedged)
        }
        SlhDsaVariant::Shake128f => {
            slh_dispatch_sign!(slh_dsa_shake_128f, sk, message, ctx, hedged)
        }
        SlhDsaVariant::Shake192s => {
            slh_dispatch_sign!(slh_dsa_shake_192s, sk, message, ctx, hedged)
        }
        SlhDsaVariant::Shake192f => {
            slh_dispatch_sign!(slh_dsa_shake_192f, sk, message, ctx, hedged)
        }
        SlhDsaVariant::Shake256s => {
            slh_dispatch_sign!(slh_dsa_shake_256s, sk, message, ctx, hedged)
        }
        SlhDsaVariant::Shake256f => {
            slh_dispatch_sign!(slh_dsa_shake_256f, sk, message, ctx, hedged)
        }
    }
}

#[inline(never)]
pub fn slh_dsa_verify(
    pk: &SlhDsaPublicKey,
    message: &[u8],
    ctx: &[u8],
    sig: &SlhDsaSignature,
) -> Result<(), KeystoreCryptoError> {
    if ctx.len() > MAX_ML_DSA_CTX_LEN || pk.variant != sig.variant {
        return Err(KeystoreCryptoError::Malformed);
    }
    match pk.variant {
        SlhDsaVariant::Sha2_128s => slh_dispatch_verify!(slh_dsa_sha2_128s, pk, message, ctx, sig),
        SlhDsaVariant::Sha2_128f => slh_dispatch_verify!(slh_dsa_sha2_128f, pk, message, ctx, sig),
        SlhDsaVariant::Sha2_192s => slh_dispatch_verify!(slh_dsa_sha2_192s, pk, message, ctx, sig),
        SlhDsaVariant::Sha2_192f => slh_dispatch_verify!(slh_dsa_sha2_192f, pk, message, ctx, sig),
        SlhDsaVariant::Sha2_256s => slh_dispatch_verify!(slh_dsa_sha2_256s, pk, message, ctx, sig),
        SlhDsaVariant::Sha2_256f => slh_dispatch_verify!(slh_dsa_sha2_256f, pk, message, ctx, sig),
        SlhDsaVariant::Shake128s => slh_dispatch_verify!(slh_dsa_shake_128s, pk, message, ctx, sig),
        SlhDsaVariant::Shake128f => slh_dispatch_verify!(slh_dsa_shake_128f, pk, message, ctx, sig),
        SlhDsaVariant::Shake192s => slh_dispatch_verify!(slh_dsa_shake_192s, pk, message, ctx, sig),
        SlhDsaVariant::Shake192f => slh_dispatch_verify!(slh_dsa_shake_192f, pk, message, ctx, sig),
        SlhDsaVariant::Shake256s => slh_dispatch_verify!(slh_dsa_shake_256s, pk, message, ctx, sig),
        SlhDsaVariant::Shake256f => slh_dispatch_verify!(slh_dsa_shake_256f, pk, message, ctx, sig),
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// FN-DSA (Falcon-512 / 1024)
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FnDsaVariant {
    FnDsa512,
    FnDsa1024,
}

impl FnDsaVariant {
    pub const fn logn(self) -> u32 {
        match self {
            Self::FnDsa512 => FN_DSA_LOGN_512,
            Self::FnDsa1024 => FN_DSA_LOGN_1024,
        }
    }
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct FnDsaSecretKey {
    #[zeroize(skip)]
    variant: FnDsaVariant,
    bytes: Vec<u8>,
}

impl fmt::Debug for FnDsaSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnDsaSecretKey")
            .field("variant", &self.variant)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FnDsaPublicKey {
    variant: FnDsaVariant,
    bytes: Vec<u8>,
}

struct FnDsaOsRng;
impl fn_dsa::CryptoRng for FnDsaOsRng {}
impl fn_dsa::RngCore for FnDsaOsRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }
    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let _ = fill_os_random(dest);
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), fn_dsa::RngError> {
        fill_os_random(dest)
            .map_err(|_| fn_dsa::RngError::from(core::num::NonZeroU32::new(1).unwrap()))
    }
}

pub fn fn_dsa_keygen(
    variant: FnDsaVariant,
) -> Result<(FnDsaSecretKey, FnDsaPublicKey), KeystoreCryptoError> {
    let logn = variant.logn();
    let mut sk = Zeroizing::new(vec![0u8; sign_key_size(logn)]);
    let mut pk = vec![0u8; vrfy_key_size(logn)];
    let mut kg = KeyPairGeneratorStandard::default();
    let mut rng = FnDsaOsRng;
    kg.keygen(logn, &mut rng, &mut sk, &mut pk);
    Ok((
        FnDsaSecretKey {
            variant,
            bytes: sk.to_vec(),
        },
        FnDsaPublicKey { variant, bytes: pk },
    ))
}

pub fn fn_dsa_sign(sk: &FnDsaSecretKey, message: &[u8]) -> Result<Vec<u8>, KeystoreCryptoError> {
    let mut sign_key =
        SigningKeyStandard::decode(&sk.bytes).ok_or(KeystoreCryptoError::Malformed)?;
    let mut sig = vec![0u8; signature_size(sign_key.get_logn())];
    let mut rng = FnDsaOsRng;
    sign_key.sign(&mut rng, &DOMAIN_NONE, &HASH_ID_RAW, message, &mut sig);
    Ok(sig)
}

pub fn fn_dsa_verify(
    pk: &FnDsaPublicKey,
    message: &[u8],
    sig: &[u8],
) -> Result<(), KeystoreCryptoError> {
    let vk = VerifyingKeyStandard::decode(&pk.bytes).ok_or(KeystoreCryptoError::Malformed)?;
    if vk.verify(sig, &DOMAIN_NONE, &HASH_ID_RAW, message) {
        Ok(())
    } else {
        Err(KeystoreCryptoError::CryptoFailure)
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// HQC-KEM (HQC-128 / 192 / 256)
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HqcVariant {
    Hqc128,
    Hqc192,
    Hqc256,
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct HqcSecretKey {
    #[zeroize(skip)]
    variant: HqcVariant,
    bytes: Vec<u8>,
}

impl fmt::Debug for HqcSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HqcSecretKey")
            .field("variant", &self.variant)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HqcPublicKey {
    variant: HqcVariant,
    bytes: Vec<u8>,
}

#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct HqcSharedSecret(pub [u8; 32]);

impl fmt::Debug for HqcSharedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("HqcSharedSecret")
            .field(&"[REDACTED]")
            .finish()
    }
}

impl PartialEq for HqcSharedSecret {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.0.ct_eq(&other.0))
    }
}

impl Eq for HqcSharedSecret {}

pub fn hqc_keygen(
    variant: HqcVariant,
) -> Result<(HqcSecretKey, HqcPublicKey), KeystoreCryptoError> {
    let mut seed = Zeroizing::new([0u8; 32]);
    fill_os_random(&mut seed[..])?;
    Ok(hqc_keygen_from_seed(variant, &seed))
}

pub fn hqc_keygen_from_seed(variant: HqcVariant, seed: &[u8; 32]) -> (HqcSecretKey, HqcPublicKey) {
    let (ek, dk) = match variant {
        HqcVariant::Hqc128 => {
            let (ek, dk) = hqc128::generate_key_deterministic(seed);
            (ek.as_ref().to_vec(), dk.as_ref().to_vec())
        }
        HqcVariant::Hqc192 => {
            let (ek, dk) = hqc192::generate_key_deterministic(seed);
            (ek.as_ref().to_vec(), dk.as_ref().to_vec())
        }
        HqcVariant::Hqc256 => {
            let (ek, dk) = hqc256::generate_key_deterministic(seed);
            (ek.as_ref().to_vec(), dk.as_ref().to_vec())
        }
    };
    (
        HqcSecretKey { variant, bytes: dk },
        HqcPublicKey { variant, bytes: ek },
    )
}

pub fn hqc_encapsulate_deterministic(
    pk: &HqcPublicKey,
    m: &[u8],
    salt: &[u8; 16],
) -> Result<(Vec<u8>, HqcSharedSecret), KeystoreCryptoError> {
    match pk.variant {
        HqcVariant::Hqc128 => {
            if m.len() != hqc128::MESSAGE_SIZE {
                return Err(KeystoreCryptoError::Range);
            }
            let ek = hqc128::EncapsulationKey::try_from(pk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let m_arr: &[u8; hqc128::MESSAGE_SIZE] = m.try_into().unwrap();
            let (ct, ss) = ek
                .encapsulate_deterministic(m_arr, salt)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok((ct.as_ref().to_vec(), HqcSharedSecret(ss_arr)))
        }
        HqcVariant::Hqc192 => {
            if m.len() != hqc192::MESSAGE_SIZE {
                return Err(KeystoreCryptoError::Range);
            }
            let ek = hqc192::EncapsulationKey::try_from(pk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let m_arr: &[u8; hqc192::MESSAGE_SIZE] = m.try_into().unwrap();
            let (ct, ss) = ek
                .encapsulate_deterministic(m_arr, salt)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok((ct.as_ref().to_vec(), HqcSharedSecret(ss_arr)))
        }
        HqcVariant::Hqc256 => {
            if m.len() != hqc256::MESSAGE_SIZE {
                return Err(KeystoreCryptoError::Range);
            }
            let ek = hqc256::EncapsulationKey::try_from(pk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let m_arr: &[u8; hqc256::MESSAGE_SIZE] = m.try_into().unwrap();
            let (ct, ss) = ek
                .encapsulate_deterministic(m_arr, salt)
                .map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok((ct.as_ref().to_vec(), HqcSharedSecret(ss_arr)))
        }
    }
}

pub fn hqc_decapsulate(
    sk: &HqcSecretKey,
    ct: &[u8],
) -> Result<HqcSharedSecret, KeystoreCryptoError> {
    match sk.variant {
        HqcVariant::Hqc128 => {
            let dk = hqc128::DecapsulationKey::try_from(sk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val =
                hqc128::Ciphertext::try_from(ct).map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk.decapsulate(&ct_val);
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok(HqcSharedSecret(ss_arr))
        }
        HqcVariant::Hqc192 => {
            let dk = hqc192::DecapsulationKey::try_from(sk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val =
                hqc192::Ciphertext::try_from(ct).map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk.decapsulate(&ct_val);
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok(HqcSharedSecret(ss_arr))
        }
        HqcVariant::Hqc256 => {
            let dk = hqc256::DecapsulationKey::try_from(sk.bytes.as_slice())
                .map_err(|_| KeystoreCryptoError::Malformed)?;
            let ct_val =
                hqc256::Ciphertext::try_from(ct).map_err(|_| KeystoreCryptoError::Malformed)?;
            let ss = dk.decapsulate(&ct_val);
            let mut ss_arr = [0u8; 32];
            ss_arr.copy_from_slice(ss.as_ref());
            Ok(HqcSharedSecret(ss_arr))
        }
    }
}
