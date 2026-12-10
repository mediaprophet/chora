use crate::classical::fill_os_random;
use crate::error::KeystoreCryptoError;
use crate::pqc::{
    MlDsaPublicKey, MlDsaSecretKey, MlDsaSignature, MlDsaVariant, SlhDsaPublicKey, SlhDsaSecretKey,
    SlhDsaSignature, ml_dsa_sign_with_context, ml_dsa_verify_with_context, slh_dsa_sign,
    slh_dsa_verify,
};
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use subtle::ConstantTimeEq;

const SD_CONTEXT: &[u8] = b"qualia:pq-sd:v1";

/// 48-byte zero-heap selective-disclosure `NQuin` sidecar handle (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdNQuinHandle {
    pub root_lo: u64,
    pub root_hi: u64,
    pub sidecar_slot_ptr: u64,
    pub disclosure_mask: u64,
    pub suite_timestamp: u64,
    pub parity: u64,
}

const _: () = assert!(std::mem::size_of::<SdNQuinHandle>() == 48);

impl SdNQuinHandle {
    pub fn new(
        sidecar_slot: u64,
        root_digest: [u8; 32],
        disclosure_mask: u64,
        issued_at_unix: u32,
    ) -> Self {
        let root_lo = u64::from_le_bytes(root_digest[0..8].try_into().unwrap());
        let root_hi = u64::from_le_bytes(root_digest[8..16].try_into().unwrap());
        let sidecar_slot_ptr = (sidecar_slot & 0x7FFF_FFFF_FFFF_FFFF) | (1u64 << 63);
        let suite_timestamp = (0x5Du64 << 56) | (issued_at_unix as u64);
        let parity = root_lo ^ root_hi ^ sidecar_slot_ptr ^ disclosure_mask ^ suite_timestamp;
        Self {
            root_lo,
            root_hi,
            sidecar_slot_ptr,
            disclosure_mask,
            suite_timestamp,
            parity,
        }
    }

    pub fn verify_parity(&self) -> bool {
        let expected = self.root_lo
            ^ self.root_hi
            ^ self.sidecar_slot_ptr
            ^ self.disclosure_mask
            ^ self.suite_timestamp;
        self.parity == expected
    }
}

/// Canonical `SD-NQuin` / `SD-CBOR-LD` claim entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdClaim {
    pub predicate: String,
    pub object_cbor_or_utf8: Vec<u8>,
}

/// Salted claim held by the credential holder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaltedSdClaim {
    pub index: usize,
    pub claim: SdClaim,
    pub salt: [u8; 32],
}

/// PQ signature wrapping a Merkle root over salted claims.
#[derive(Clone, Debug)]
pub enum SdRootSignature {
    MlDsa87(MlDsaSignature),
    SlhDsa(SlhDsaSignature),
}

/// Issuer public key for PQ selective disclosure verification.
#[derive(Clone, Debug)]
pub enum SdIssuerPublicKey {
    MlDsa87(MlDsaPublicKey),
    SlhDsa(SlhDsaPublicKey),
}

/// Issuer secret key for PQ selective disclosure issuance.
pub enum SdIssuerSecretKey {
    MlDsa87(MlDsaSecretKey),
    SlhDsa(SlhDsaSecretKey),
}

/// Issued Merkle-salted credential.
#[derive(Clone, Debug)]
pub struct PqSdCredential {
    pub merkle_root: [u8; 32],
    pub total_claims: usize,
    pub claims: Vec<SaltedSdClaim>,
    pub signature: SdRootSignature,
    pub issued_at_unix: u32,
}

/// Disclosed claim + Merkle opening path (`(sibling_hash, is_right_sibling)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisclosedClaimProof {
    pub index: usize,
    pub claim: SdClaim,
    pub salt: [u8; 32],
    pub merkle_branch: Vec<([u8; 32], bool)>,
}

/// Selective-disclosure presentation revealing only chosen claims.
#[derive(Clone, Debug)]
pub struct PqSdPresentation {
    pub merkle_root: [u8; 32],
    pub total_claims: usize,
    pub disclosed: Vec<DisclosedClaimProof>,
    pub signature: SdRootSignature,
    pub sd_nquin_handle: SdNQuinHandle,
}

pub struct PqSelectiveDisclosure;

impl PqSelectiveDisclosure {
    pub fn issue(
        issuer_sk: &SdIssuerSecretKey,
        claims: Vec<SdClaim>,
        issued_at_unix: u32,
    ) -> Result<PqSdCredential, KeystoreCryptoError> {
        if claims.is_empty() || claims.len() > 64 {
            return Err(KeystoreCryptoError::Range);
        }
        let mut salted = Vec::with_capacity(claims.len());
        let mut leaves = Vec::with_capacity(claims.len());
        for (idx, claim) in claims.into_iter().enumerate() {
            let mut salt = [0u8; 32];
            fill_os_random(&mut salt)?;
            let leaf = hash_leaf(idx, &claim, &salt)?;
            leaves.push(leaf);
            salted.push(SaltedSdClaim {
                index: idx,
                claim,
                salt,
            });
        }
        let levels = build_merkle_levels(&leaves);
        let merkle_root = *levels.last().unwrap().first().unwrap();
        let total_claims = salted.len();
        let root_msg = root_signing_payload(&merkle_root, total_claims, issued_at_unix);

        let signature = match issuer_sk {
            SdIssuerSecretKey::MlDsa87(sk) => {
                if sk.variant() != MlDsaVariant::MlDsa87 {
                    return Err(KeystoreCryptoError::Malformed);
                }
                SdRootSignature::MlDsa87(ml_dsa_sign_with_context(sk, &root_msg, SD_CONTEXT)?)
            }
            SdIssuerSecretKey::SlhDsa(sk) => {
                SdRootSignature::SlhDsa(slh_dsa_sign(sk, &root_msg, SD_CONTEXT, true)?)
            }
        };

        Ok(PqSdCredential {
            merkle_root,
            total_claims,
            claims: salted,
            signature,
            issued_at_unix,
        })
    }

    pub fn present(
        cred: &PqSdCredential,
        reveal_indices: &[usize],
        sidecar_slot: u64,
    ) -> Result<PqSdPresentation, KeystoreCryptoError> {
        if reveal_indices.is_empty() {
            return Err(KeystoreCryptoError::Range);
        }
        let mut leaves = Vec::with_capacity(cred.claims.len());
        for c in &cred.claims {
            leaves.push(hash_leaf(c.index, &c.claim, &c.salt)?);
        }
        let levels = build_merkle_levels(&leaves);

        let mut disclosed = Vec::with_capacity(reveal_indices.len());
        let mut mask = 0u64;
        for &idx in reveal_indices {
            let item = cred.claims.get(idx).ok_or(KeystoreCryptoError::Range)?;
            mask |= 1u64 << (idx as u32);
            let branch = merkle_branch(&levels, idx);
            disclosed.push(DisclosedClaimProof {
                index: item.index,
                claim: item.claim.clone(),
                salt: item.salt,
                merkle_branch: branch,
            });
        }

        let handle = SdNQuinHandle::new(sidecar_slot, cred.merkle_root, mask, cred.issued_at_unix);
        Ok(PqSdPresentation {
            merkle_root: cred.merkle_root,
            total_claims: cred.total_claims,
            disclosed,
            signature: cred.signature.clone(),
            sd_nquin_handle: handle,
        })
    }

    pub fn verify_presentation(
        issuer_pk: &SdIssuerPublicKey,
        pres: &PqSdPresentation,
    ) -> Result<(), KeystoreCryptoError> {
        if !pres.sd_nquin_handle.verify_parity() || pres.disclosed.is_empty() {
            return Err(KeystoreCryptoError::CryptoFailure);
        }
        let issued_at = (pres.sd_nquin_handle.suite_timestamp & 0xFFFF_FFFF) as u32;
        let root_msg = root_signing_payload(&pres.merkle_root, pres.total_claims, issued_at);

        match (issuer_pk, &pres.signature) {
            (SdIssuerPublicKey::MlDsa87(pk), SdRootSignature::MlDsa87(sig)) => {
                ml_dsa_verify_with_context(pk, &root_msg, SD_CONTEXT, sig)?;
            }
            (SdIssuerPublicKey::SlhDsa(pk), SdRootSignature::SlhDsa(sig)) => {
                slh_dsa_verify(pk, &root_msg, SD_CONTEXT, sig)?;
            }
            _ => return Err(KeystoreCryptoError::Malformed),
        }

        for d in &pres.disclosed {
            let leaf = hash_leaf(d.index, &d.claim, &d.salt)?;
            if !verify_merkle_branch(leaf, &d.merkle_branch, &pres.merkle_root) {
                return Err(KeystoreCryptoError::CryptoFailure);
            }
        }
        Ok(())
    }
}

fn hash_leaf(
    index: usize,
    claim: &SdClaim,
    salt: &[u8; 32],
) -> Result<[u8; 32], KeystoreCryptoError> {
    let mut cbor_claim = Vec::new();
    ciborium::into_writer(claim, &mut cbor_claim).map_err(|_| KeystoreCryptoError::Malformed)?;
    let mut h = Sha3_256::new();
    h.update(b"qualia:pq-sd:leaf:v1");
    h.update((index as u64).to_le_bytes());
    h.update(salt);
    h.update(&cbor_claim);
    Ok(h.finalize().into())
}

fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(b"qualia:pq-sd:node:v1");
    h.update(left);
    h.update(right);
    h.finalize().into()
}

fn build_merkle_levels(leaves: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    let mut padded = leaves.to_vec();
    let target = padded.len().next_power_of_two();
    while padded.len() < target {
        padded.push([0u8; 32]);
    }
    let mut levels = vec![padded];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let mut next = Vec::with_capacity(cur.len() / 2);
        for pair in cur.as_chunks::<2>().0 {
            next.push(hash_node(&pair[0], &pair[1]));
        }
        levels.push(next);
    }
    levels
}

fn merkle_branch(levels: &[Vec<[u8; 32]>], mut index: usize) -> Vec<([u8; 32], bool)> {
    let mut branch = Vec::with_capacity(levels.len().saturating_sub(1));
    for level in &levels[..levels.len() - 1] {
        let sibling_is_right = (index & 1) == 0;
        let sibling_idx = index ^ 1;
        branch.push((level[sibling_idx], sibling_is_right));
        index >>= 1;
    }
    branch
}

fn verify_merkle_branch(
    mut cur: [u8; 32],
    branch: &[([u8; 32], bool)],
    expected_root: &[u8; 32],
) -> bool {
    for &(sib, sib_is_right) in branch {
        cur = if sib_is_right {
            hash_node(&cur, &sib)
        } else {
            hash_node(&sib, &cur)
        };
    }
    bool::from(cur.ct_eq(expected_root))
}

fn root_signing_payload(root: &[u8; 32], total_claims: usize, issued_at: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(b"SD-CBOR-LD-V1");
    out.extend_from_slice(root);
    out.extend_from_slice(&(total_claims as u32).to_le_bytes());
    out.extend_from_slice(&issued_at.to_le_bytes());
    out
}
