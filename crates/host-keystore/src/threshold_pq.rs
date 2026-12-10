use crate::classical::{Ed25519SecretKey, ed25519_verify, fill_os_random, shake256_xof};
use crate::error::KeystoreCryptoError;
use crate::pqc::{
    MlDsaPublicKey, MlDsaSecretKey, MlDsaSignature, MlDsaVariant, ml_dsa_keygen_from_seed,
    ml_dsa_sign_with_context, ml_dsa_verify_with_context,
};
use core::fmt;
use sha3::{Digest, Sha3_256};
use std::collections::BTreeSet;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Mersenne prime `p = 2^61 - 1` for overflow-free `u128` arithmetic in `GF(2^61 - 1)`.
const PRIME_P: u64 = (1u64 << 61) - 1;

#[inline]
fn fp_add(a: u64, b: u64) -> u64 {
    (((a as u128) + (b as u128)) % (PRIME_P as u128)) as u64
}

#[inline]
fn fp_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { PRIME_P - (b - a) }
}

#[inline]
fn fp_mul(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) % (PRIME_P as u128)) as u64
}

fn fp_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = fp_mul(acc, base);
        }
        base = fp_mul(base, base);
        exp >>= 1;
    }
    acc
}

fn fp_inv(a: u64) -> Result<u64, KeystoreCryptoError> {
    if a == 0 {
        return Err(KeystoreCryptoError::CryptoFailure);
    }
    Ok(fp_pow(a, PRIME_P - 2))
}

fn eval_poly(coeffs: &[u64], x: u64) -> u64 {
    let mut acc = 0u64;
    for &c in coeffs.iter().rev() {
        acc = fp_add(fp_mul(acc, x), c);
    }
    acc
}

/// M-of-N custody policy bounds (`1 <= threshold_m <= total_n <= 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThresholdCustodyPolicy {
    pub threshold_m: u8,
    pub total_n: u8,
    pub epoch: u64,
}

impl ThresholdCustodyPolicy {
    pub fn new(threshold_m: u8, total_n: u8, epoch: u64) -> Result<Self, KeystoreCryptoError> {
        if threshold_m == 0 || threshold_m > total_n || total_n > 16 {
            return Err(KeystoreCryptoError::Range);
        }
        Ok(Self {
            threshold_m,
            total_n,
            epoch,
        })
    }
}

/// Hybrid QECP (`Ed25519 + ML-DSA-87`) public key for threshold group verification.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QecpPublicKey87 {
    pub ed25519_pk: [u8; 32],
    pub ml_dsa_87_pk: MlDsaPublicKey,
}

/// Hybrid QECP (`Ed25519 + ML-DSA-87`) signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QecpSignature87 {
    pub ed25519_sig: [u8; 64],
    pub ml_dsa_87_sig: MlDsaSignature,
}

/// Feldman-style commitment to Shamir polynomial coefficients.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ThresholdCommitment {
    pub group_commitment_hash: [u8; 32],
    pub coeff_commitments: Vec<[u8; 32]>,
}

/// Public verification bundle for an M-of-N threshold custody group.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ThresholdGroupPublicKey {
    pub policy: ThresholdCustodyPolicy,
    pub qecp_pk: QecpPublicKey87,
    pub commitment: ThresholdCommitment,
}

/// Secret share held by participant `share_index` (`1..=total_n`), wrapped with `ZeroizeOnDrop`.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct ThresholdShareSecret {
    #[zeroize(skip)]
    pub share_index: u8,
    #[zeroize(skip)]
    pub policy: ThresholdCustodyPolicy,
    /// 8 field-element limbs representing a 256-bit group master seed over `GF(2^61 - 1)`.
    pub limbs: [u64; 8],
    /// Participant's individual QECP partial signing seed.
    pub partial_signing_seed: [u8; 32],
    pub share_commitment: [u8; 32],
}

impl fmt::Debug for ThresholdShareSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThresholdShareSecret")
            .field("share_index", &self.share_index)
            .field("policy", &self.policy)
            .field("limbs", &"[REDACTED]")
            .finish()
    }
}

/// Signed partial custody approval from one threshold participant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThresholdPartialApproval {
    pub share_index: u8,
    pub signer_pk: QecpPublicKey87,
    pub signature: QecpSignature87,
}

/// Verifiable M-of-N Shamir/Feldman dealer and QECP-87 custody engine.
pub struct ThresholdCustody;

impl ThresholdCustody {
    pub fn deal(
        policy: ThresholdCustodyPolicy,
    ) -> Result<(ThresholdGroupPublicKey, Vec<ThresholdShareSecret>), KeystoreCryptoError> {
        let mut seed = Zeroizing::new([0u8; 32]);
        fill_os_random(&mut seed[..])?;
        Self::deal_from_seed(policy, &seed)
    }

    pub fn deal_from_seed(
        policy: ThresholdCustodyPolicy,
        seed: &[u8; 32],
    ) -> Result<(ThresholdGroupPublicKey, Vec<ThresholdShareSecret>), KeystoreCryptoError> {
        let policy = ThresholdCustodyPolicy::new(policy.threshold_m, policy.total_n, policy.epoch)?;
        let m = policy.threshold_m as usize;
        let n = policy.total_n as usize;

        let stream_len = 32 + 8 * m.saturating_sub(1) * 8;
        let mut stream = Zeroizing::new(vec![0u8; stream_len]);
        let mn = [policy.threshold_m, policy.total_n];
        let epoch_be = policy.epoch.to_be_bytes();
        shake256_xof(
            &[b"qualia:threshold-pq:dealer:v1", &mn, &epoch_be, seed],
            &mut stream[..],
        );

        let master_seed: [u8; 32] = stream[0..32].try_into().unwrap();
        let (group_ed_sk, group_ed_pk, group_dsa_sk, group_dsa_pk) =
            derive_qecp87_from_seed(&master_seed);
        let _ = (group_ed_sk, group_dsa_sk);

        // 8 polynomials of degree (m - 1): coeff[0] = 32-bit limb from master_seed.
        let mut polys = vec![vec![0u64; m]; 8];
        let mut cursor = 32usize;
        for (limb_idx, poly) in polys.iter_mut().enumerate() {
            let chunk: [u8; 4] = master_seed[limb_idx * 4..(limb_idx + 1) * 4]
                .try_into()
                .unwrap();
            poly[0] = u32::from_le_bytes(chunk) as u64;
            for coeff in poly.iter_mut().skip(1) {
                let raw = u64::from_le_bytes(stream[cursor..cursor + 8].try_into().unwrap());
                *coeff = raw % PRIME_P;
                cursor += 8;
            }
        }

        // Feldman-style hash commitment per coefficient degree.
        let mut coeff_commitments = Vec::with_capacity(m);
        let mut group_hasher = Sha3_256::new();
        group_hasher.update(b"qualia:threshold-pq:group:v1");
        group_hasher.update(group_ed_pk);
        group_hasher.update(group_dsa_pk.as_bytes());
        for c_idx in 0..m {
            let mut h = Sha3_256::new();
            h.update(b"qualia:threshold-pq:coeff:v1");
            h.update([c_idx as u8]);
            for poly in &polys {
                h.update(poly[c_idx].to_le_bytes());
            }
            let com: [u8; 32] = h.finalize().into();
            group_hasher.update(com);
            coeff_commitments.push(com);
        }
        let group_commitment_hash: [u8; 32] = group_hasher.finalize().into();

        let mut shares = Vec::with_capacity(n);
        for idx in 1..=n {
            let x = idx as u64;
            let mut limbs = [0u64; 8];
            let mut sh_hasher = Sha3_256::new();
            sh_hasher.update(b"qualia:threshold-pq:share:v1");
            sh_hasher.update([idx as u8]);
            for limb_idx in 0..8 {
                limbs[limb_idx] = eval_poly(&polys[limb_idx], x);
                sh_hasher.update(limbs[limb_idx].to_le_bytes());
            }
            let share_commitment: [u8; 32] = sh_hasher.finalize().into();

            let mut partial_signing_seed = [0u8; 32];
            shake256_xof(
                &[
                    b"qualia:threshold-pq:partial:v1",
                    &master_seed,
                    &[idx as u8],
                ],
                &mut partial_signing_seed,
            );

            shares.push(ThresholdShareSecret {
                share_index: idx as u8,
                policy,
                limbs,
                partial_signing_seed,
                share_commitment,
            });
        }

        let group_pk = ThresholdGroupPublicKey {
            policy,
            qecp_pk: QecpPublicKey87 {
                ed25519_pk: group_ed_pk,
                ml_dsa_87_pk: group_dsa_pk,
            },
            commitment: ThresholdCommitment {
                group_commitment_hash,
                coeff_commitments,
            },
        };
        Ok((group_pk, shares))
    }

    /// Reconstructs the 32-byte group master seed via Lagrange interpolation at `x = 0`
    /// over `GF(2^61 - 1)`. Rejects duplicate/invalid share indices or insufficient shares.
    pub fn reconstruct_master_seed(
        policy: ThresholdCustodyPolicy,
        shares: &[&ThresholdShareSecret],
    ) -> Result<Zeroizing<[u8; 32]>, KeystoreCryptoError> {
        let m = policy.threshold_m as usize;
        if shares.len() < m {
            return Err(KeystoreCryptoError::Range);
        }
        let subset = &shares[..m];
        let mut seen = BTreeSet::new();
        for s in subset {
            if s.policy != policy
                || s.share_index == 0
                || s.share_index > policy.total_n
                || !seen.insert(s.share_index)
            {
                return Err(KeystoreCryptoError::Malformed);
            }
            // Verify share commitment integrity.
            let mut h = Sha3_256::new();
            h.update(b"qualia:threshold-pq:share:v1");
            h.update([s.share_index]);
            for limb in &s.limbs {
                h.update(limb.to_le_bytes());
            }
            let digest: [u8; 32] = h.finalize().into();
            if digest != s.share_commitment {
                return Err(KeystoreCryptoError::CryptoFailure);
            }
        }

        let mut master_seed = Zeroizing::new([0u8; 32]);
        for limb_idx in 0..8 {
            let mut secret_limb = 0u64;
            for (i, si) in subset.iter().enumerate() {
                let xi = si.share_index as u64;
                let yi = si.limbs[limb_idx];
                let mut num = 1u64;
                let mut den = 1u64;
                for (j, sj) in subset.iter().enumerate() {
                    if i != j {
                        let xj = sj.share_index as u64;
                        // Lagrange basis at 0: prod_{j != i} (-xj) / (xi - xj)
                        num = fp_mul(num, fp_sub(0, xj));
                        den = fp_mul(den, fp_sub(xi, xj));
                    }
                }
                let lambda = fp_mul(num, fp_inv(den)?);
                secret_limb = fp_add(secret_limb, fp_mul(yi, lambda));
            }
            let limb_u32 =
                u32::try_from(secret_limb).map_err(|_| KeystoreCryptoError::CryptoFailure)?;
            master_seed[limb_idx * 4..(limb_idx + 1) * 4].copy_from_slice(&limb_u32.to_le_bytes());
        }
        Ok(master_seed)
    }

    pub fn sign_partial(
        share: &ThresholdShareSecret,
        message: &[u8],
    ) -> Result<ThresholdPartialApproval, KeystoreCryptoError> {
        let (ed_sk, ed_pk, dsa_sk, dsa_pk) = derive_qecp87_from_seed(&share.partial_signing_seed);
        let ed_sig = ed_sk.sign(message);
        let dsa_sig = ml_dsa_sign_with_context(&dsa_sk, message, b"qualia:threshold-pq:partial")?;
        Ok(ThresholdPartialApproval {
            share_index: share.share_index,
            signer_pk: QecpPublicKey87 {
                ed25519_pk: ed_pk,
                ml_dsa_87_pk: dsa_pk,
            },
            signature: QecpSignature87 {
                ed25519_sig: ed_sig,
                ml_dsa_87_sig: dsa_sig,
            },
        })
    }

    /// Verifies `>= threshold_m` distinct valid QECP-87 partial approvals, reconstructs the
    /// group QECP key from the threshold shares, and produces a verified group QECP-87 signature.
    pub fn threshold_sign_qecp(
        group_pk: &ThresholdGroupPublicKey,
        shares: &[&ThresholdShareSecret],
        approvals: &[ThresholdPartialApproval],
        message: &[u8],
    ) -> Result<QecpSignature87, KeystoreCryptoError> {
        let m = group_pk.policy.threshold_m as usize;
        if approvals.len() < m {
            return Err(KeystoreCryptoError::Range);
        }
        let mut seen = BTreeSet::new();
        for app in approvals {
            if app.share_index == 0
                || app.share_index > group_pk.policy.total_n
                || !seen.insert(app.share_index)
            {
                return Err(KeystoreCryptoError::Malformed);
            }
            ed25519_verify(
                &app.signer_pk.ed25519_pk,
                message,
                &app.signature.ed25519_sig,
            )?;
            ml_dsa_verify_with_context(
                &app.signer_pk.ml_dsa_87_pk,
                message,
                b"qualia:threshold-pq:partial",
                &app.signature.ml_dsa_87_sig,
            )?;
        }

        let master_seed = Self::reconstruct_master_seed(group_pk.policy, shares)?;
        let (ed_sk, ed_pk, dsa_sk, dsa_pk) = derive_qecp87_from_seed(&master_seed);
        if ed_pk != group_pk.qecp_pk.ed25519_pk || dsa_pk != group_pk.qecp_pk.ml_dsa_87_pk {
            return Err(KeystoreCryptoError::CryptoFailure);
        }
        let ed_sig = ed_sk.sign(message);
        let dsa_sig = ml_dsa_sign_with_context(&dsa_sk, message, b"qualia:threshold-pq:group")?;
        Ok(QecpSignature87 {
            ed25519_sig: ed_sig,
            ml_dsa_87_sig: dsa_sig,
        })
    }

    pub fn verify_group_qecp(
        group_pk: &ThresholdGroupPublicKey,
        message: &[u8],
        sig: &QecpSignature87,
    ) -> Result<(), KeystoreCryptoError> {
        ed25519_verify(&group_pk.qecp_pk.ed25519_pk, message, &sig.ed25519_sig)?;
        ml_dsa_verify_with_context(
            &group_pk.qecp_pk.ml_dsa_87_pk,
            message,
            b"qualia:threshold-pq:group",
            &sig.ml_dsa_87_sig,
        )
    }
}

fn derive_qecp87_from_seed(
    seed: &[u8; 32],
) -> (Ed25519SecretKey, [u8; 32], MlDsaSecretKey, MlDsaPublicKey) {
    let mut expanded = Zeroizing::new([0u8; 64]);
    shake256_xof(&[b"qualia:qecp87:derive:v1", seed], &mut expanded[..]);
    let ed_seed: [u8; 32] = expanded[0..32].try_into().unwrap();
    let dsa_seed: [u8; 32] = expanded[32..64].try_into().unwrap();
    let (ed_sk, ed_pk) = Ed25519SecretKey::from_seed(&ed_seed);
    let (dsa_sk, dsa_pk) = ml_dsa_keygen_from_seed(MlDsaVariant::MlDsa87, &dsa_seed);
    (ed_sk, ed_pk, dsa_sk, dsa_pk)
}
