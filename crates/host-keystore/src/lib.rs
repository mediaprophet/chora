#![forbid(unsafe_code)]

//! Clean-room Sanctuary & WebCrypto host keystore admission, FIPS 203/204/205 PQC,
//! IETF X-Wing, CNSA 2.0 hybrid KEM, classical AEAD/KDF/HMAC, `fn-dsa`/`hqc-kem`,
//! M-of-N threshold custody, `SD-NQuin` selective disclosure, and Goldilocks FRI/STARK verification.

pub mod admission;
pub mod classical;
pub mod error;
pub mod hybrid_kem;
pub mod pq_sd;
pub mod pqc;
pub mod sanctuary_vault;
pub mod threshold_pq;
pub mod zk_pq;

pub use admission::{
    HostKeystoreAdmission, SoftwareCryptoKey, get_embedder_keystore_provider,
    import_software_raw_key, normalize_and_validate_usages, reject_lexical_host_handle_bytes,
    set_embedder_keystore_provider,
};
pub use classical::{
    Argon2Variant, Ed25519SecretKey, HashAlg, SecretBytes, X25519SecretKey, aes128_gcm_open,
    aes128_gcm_seal, aes256_gcm_open, aes256_gcm_seal, argon2_derive, chacha20_poly1305_open,
    chacha20_poly1305_seal, ed25519_verify, fill_os_random, hkdf_derive, hmac_sign, hmac_verify,
    is_all_zero_32, pbkdf2_sha256, reject_all_zero_secret, reject_weak_x25519_point, shake256_xof,
};
pub use error::KeystoreCryptoError;
pub use hybrid_kem::{
    CNSA2_CT_LEN, CNSA2_HYBRID_LABEL, CNSA2_PK_LEN, Cnsa2Ciphertext, Cnsa2PublicKey,
    Cnsa2SecretKey, XWING_CT_LEN, XWING_LABEL, XWING_PK_LEN, XWingCiphertext, XWingPublicKey,
    XWingSecretKey, XWingSharedSecret, cnsa2_decapsulate, cnsa2_encapsulate,
    cnsa2_encapsulate_deterministic, xwing_decapsulate, xwing_encapsulate,
    xwing_encapsulate_deterministic,
};
pub use pq_sd::{
    DisclosedClaimProof, PqSdCredential, PqSdPresentation, PqSelectiveDisclosure, SaltedSdClaim,
    SdClaim, SdIssuerPublicKey, SdIssuerSecretKey, SdNQuinHandle, SdRootSignature,
};
pub use pqc::{
    FnDsaPublicKey, FnDsaSecretKey, FnDsaVariant, HashMlDsaAlg, HqcPublicKey, HqcSecretKey,
    HqcSharedSecret, HqcVariant, MAX_ML_DSA_CTX_LEN, MlDsaPublicKey, MlDsaSecretKey,
    MlDsaSignature, MlDsaVariant, MlKemCiphertext, MlKemPublicKey, MlKemSecretKey,
    MlKemSharedSecret, MlKemVariant, SlhDsaPublicKey, SlhDsaSecretKey, SlhDsaSignature,
    SlhDsaVariant, fn_dsa_keygen, fn_dsa_sign, fn_dsa_verify, hash_ml_dsa_sign_deterministic,
    hash_ml_dsa_verify, hqc_decapsulate, hqc_encapsulate_deterministic, hqc_keygen,
    hqc_keygen_from_seed, ml_dsa_keygen, ml_dsa_keygen_from_seed, ml_dsa_sign_deterministic,
    ml_dsa_sign_with_context, ml_dsa_verify_with_context, ml_kem_decapsulate, ml_kem_encapsulate,
    ml_kem_encapsulate_deterministic, ml_kem_keygen, ml_kem_keygen_from_seed, slh_dsa_keygen,
    slh_dsa_sign, slh_dsa_verify,
};
pub use sanctuary_vault::{InMemoryOsKeychain, OsKeychainBackend, SanctuaryKeychain};
pub use threshold_pq::{
    QecpPublicKey87, QecpSignature87, ThresholdCommitment, ThresholdCustody,
    ThresholdCustodyPolicy, ThresholdGroupPublicKey, ThresholdPartialApproval,
    ThresholdShareSecret,
};
pub use zk_pq::{GOLDILOCKS_P, PQ_STARK_PROOF_LEN, TRACE_LEN, ZkPqStarkVerifier};

#[cfg(test)]
mod tests;
