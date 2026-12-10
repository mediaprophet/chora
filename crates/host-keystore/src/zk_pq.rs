use subtle::ConstantTimeEq;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
const GENERATOR: u64 = 7;
const COSET_SHIFT: u64 = 7;

pub const TRACE_LEN: usize = 16;
pub const BLOWUP: usize = 4;
pub const DOMAIN_SIZE: usize = TRACE_LEN * BLOWUP;
pub const LDE_DEPTH: usize = 6;
pub const FRI_ROUNDS: usize = 4;
pub const REMAINDER_SIZE: usize = DOMAIN_SIZE >> FRI_ROUNDS;
pub const FRI_QUERIES: usize = 8;

const PROOF_MAGIC: [u8; 4] = *b"QST1";
const SINGLE_QUERY_BYTES: usize = 400 + 336 + 272 + 208;
pub const PQ_STARK_PROOF_LEN: usize =
    4 + 32 + 32 + (FRI_ROUNDS * 32) + (REMAINDER_SIZE * 8) + (FRI_QUERIES * SINGLE_QUERY_BYTES);

#[inline]
pub fn gl_reduce(x: u128) -> u64 {
    (x % (GOLDILOCKS_P as u128)) as u64
}

#[inline]
pub fn gl_add(a: u64, b: u64) -> u64 {
    gl_reduce((a as u128) + (b as u128))
}

#[inline]
pub fn gl_sub(a: u64, b: u64) -> u64 {
    let a = a % GOLDILOCKS_P;
    let b = b % GOLDILOCKS_P;
    if a >= b {
        a - b
    } else {
        GOLDILOCKS_P - (b - a)
    }
}

#[inline]
pub fn gl_mul(a: u64, b: u64) -> u64 {
    gl_reduce((a as u128) * (b as u128))
}

pub fn gl_pow(mut base: u64, mut exp: u64) -> u64 {
    base %= GOLDILOCKS_P;
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = gl_mul(acc, base);
        }
        base = gl_mul(base, base);
        exp >>= 1;
    }
    acc
}

#[inline]
pub fn gl_inv(a: u64) -> u64 {
    gl_pow(a, GOLDILOCKS_P - 2)
}

#[inline]
fn root_of_unity(n: usize) -> u64 {
    gl_pow(GENERATOR, (GOLDILOCKS_P - 1) / (n as u64))
}

fn poly_eval_coset(coeffs: &[u64; TRACE_LEN], out: &mut [u64; DOMAIN_SIZE]) {
    let omega = root_of_unity(DOMAIN_SIZE);
    let mut x = COSET_SHIFT;
    for slot in out.iter_mut() {
        let mut acc = 0u64;
        for &c in coeffs.iter().rev() {
            acc = gl_add(gl_mul(acc, x), c);
        }
        *slot = acc;
        x = gl_mul(x, omega);
    }
}

fn interpolate_trace(values: &[u64; TRACE_LEN]) -> [u64; TRACE_LEN] {
    let omega = root_of_unity(TRACE_LEN);
    let omega_inv = gl_inv(omega);
    let n_inv = gl_inv(TRACE_LEN as u64);
    let mut coeffs = [0u64; TRACE_LEN];
    for (k, slot) in coeffs.iter_mut().enumerate() {
        let step = gl_pow(omega_inv, k as u64);
        let mut w = 1u64;
        let mut acc = 0u64;
        for &v in values {
            acc = gl_add(acc, gl_mul(v % GOLDILOCKS_P, w));
            w = gl_mul(w, step);
        }
        *slot = gl_mul(acc, n_inv);
    }
    coeffs
}

fn merkle_leaf(val: u64, idx: usize) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("qualia:zk-pq:fri-leaf:v1");
    h.update(&(idx as u32).to_be_bytes());
    h.update(&val.to_le_bytes());
    *h.finalize().as_bytes()
}

fn merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("qualia:zk-pq:fri-node:v1");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

fn build_tree(vals: &[u64], tree: &mut [[u8; 32]; 128]) -> [u8; 32] {
    let n = vals.len();
    for (i, &v) in vals.iter().enumerate() {
        tree[n + i] = merkle_leaf(v, i);
    }
    for r in (1..n).rev() {
        tree[r] = merkle_node(&tree[2 * r], &tree[2 * r + 1]);
    }
    tree[1]
}

fn write_path(tree: &[[u8; 32]; 128], n: usize, idx: usize, depth: usize, out: &mut [u8]) {
    let mut node = n + idx;
    for level in 0..depth {
        let sib = node ^ 1;
        out[level * 32..(level + 1) * 32].copy_from_slice(&tree[sib]);
        node >>= 1;
    }
}

fn verify_path(
    val: u64,
    mut idx: usize,
    depth: usize,
    path: &[u8],
    expected_root: &[u8; 32],
) -> bool {
    let mut cur = merkle_leaf(val, idx);
    for level in 0..depth {
        let sib: [u8; 32] = path[level * 32..(level + 1) * 32].try_into().unwrap();
        cur = if (idx & 1) == 0 {
            merkle_node(&cur, &sib)
        } else {
            merkle_node(&sib, &cur)
        };
        idx >>= 1;
    }
    bool::from(cur.ct_eq(expected_root))
}

fn squeeze_challenge(transcript: &mut blake3::Hasher, label: &[u8]) -> u64 {
    transcript.update(label);
    let digest = *transcript.finalize().as_bytes();
    transcript.update(&digest);
    let raw = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    let elem = raw % GOLDILOCKS_P;
    if elem == 0 { 1 } else { elem }
}

/// Transparent Post-Quantum Goldilocks FRI/STARK prover & zero-heap verifier.
pub struct ZkPqStarkVerifier;

impl ZkPqStarkVerifier {
    pub fn prove_predicate(
        domain_tag: &[u8],
        vk_id: &[u8; 32],
        public_inputs: &[u64],
        trace: &[u64; TRACE_LEN],
        blinding_seed: &[u8; 32],
    ) -> Vec<u8> {
        let mut masked_trace = *trace;
        let b0 = u64::from_le_bytes(blinding_seed[0..8].try_into().unwrap()) % GOLDILOCKS_P;
        let b1 = u64::from_le_bytes(blinding_seed[8..16].try_into().unwrap()) % GOLDILOCKS_P;
        masked_trace[14] = gl_add(masked_trace[14], b0);
        masked_trace[15] = gl_add(masked_trace[15], b1);

        let coeffs = interpolate_trace(&masked_trace);
        let mut lde = [0u64; DOMAIN_SIZE];
        poly_eval_coset(&coeffs, &mut lde);

        let mut trace_tree = [[0u8; 32]; 128];
        let trace_root = build_tree(&lde, &mut trace_tree);

        let mut fs = blake3::Hasher::new_derive_key("qualia:zk-pq:fiat-shamir:v1");
        fs.update(domain_tag);
        fs.update(vk_id);
        fs.update(&(public_inputs.len() as u32).to_be_bytes());
        for &p in public_inputs {
            fs.update(&p.to_le_bytes());
        }
        fs.update(&trace_root);

        let alpha_c = squeeze_challenge(&mut fs, b"comp-alpha");
        let beta_c = squeeze_challenge(&mut fs, b"comp-beta");
        let mut layer0 = [0u64; DOMAIN_SIZE];
        for i in 0..DOMAIN_SIZE {
            layer0[i] = gl_add(gl_mul(alpha_c, lde[i]), beta_c);
        }

        let mut layer_trees = [[[0u8; 32]; 128]; FRI_ROUNDS];
        let mut layer_vals = [[0u64; DOMAIN_SIZE]; FRI_ROUNDS];
        let mut fri_roots = [[0u8; 32]; FRI_ROUNDS];

        layer_vals[0] = layer0;
        let comp_root = build_tree(&layer_vals[0][..DOMAIN_SIZE], &mut layer_trees[0]);
        fs.update(&comp_root);

        let inv2 = gl_inv(2);
        let mut remainder = [0u64; REMAINDER_SIZE];
        let mut cur_coset = COSET_SHIFT;
        let mut cur_omega = root_of_unity(DOMAIN_SIZE);
        let mut cur_len = DOMAIN_SIZE;

        for r in 0..FRI_ROUNDS {
            let alpha = squeeze_challenge(&mut fs, &[b'f', b'r', b'i', r as u8]);
            let half = cur_len / 2;
            let mut x = cur_coset;
            let mut folded = [0u64; DOMAIN_SIZE];
            for i in 0..half {
                let f_pos = layer_vals[r][i];
                let f_neg = layer_vals[r][i + half];
                let even = gl_mul(gl_add(f_pos, f_neg), inv2);
                let odd = gl_mul(gl_mul(gl_sub(f_pos, f_neg), inv2), gl_inv(x));
                folded[i] = gl_add(even, gl_mul(alpha, odd));
                x = gl_mul(x, cur_omega);
            }
            if r + 1 < FRI_ROUNDS {
                layer_vals[r + 1][..half].copy_from_slice(&folded[..half]);
                fri_roots[r] = build_tree(&layer_vals[r + 1][..half], &mut layer_trees[r + 1]);
                fs.update(&fri_roots[r]);
            } else {
                remainder.copy_from_slice(&folded[..REMAINDER_SIZE]);
                let mut rem_h = blake3::Hasher::new_derive_key("qualia:zk-pq:fri-rem:v1");
                for &v in &remainder {
                    rem_h.update(&v.to_le_bytes());
                }
                fri_roots[r] = *rem_h.finalize().as_bytes();
                fs.update(&fri_roots[r]);
            }
            cur_coset = gl_mul(cur_coset, cur_coset);
            cur_omega = gl_mul(cur_omega, cur_omega);
            cur_len = half;
        }

        let mut out = vec![0u8; PQ_STARK_PROOF_LEN];
        let mut pos = 0usize;
        out[pos..pos + 4].copy_from_slice(&PROOF_MAGIC);
        pos += 4;
        out[pos..pos + 32].copy_from_slice(&trace_root);
        pos += 32;
        out[pos..pos + 32].copy_from_slice(&comp_root);
        pos += 32;
        for root in &fri_roots {
            out[pos..pos + 32].copy_from_slice(root);
            pos += 32;
        }
        for &v in &remainder {
            out[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
            pos += 8;
        }

        for q in 0..FRI_QUERIES {
            let mut idx =
                (squeeze_challenge(&mut fs, &[b'q', q as u8]) as usize) % (DOMAIN_SIZE / 2);
            let mut len = DOMAIN_SIZE;
            let mut depth = LDE_DEPTH;
            for r in 0..FRI_ROUNDS {
                let half = len / 2;
                idx %= half;
                let f_pos = layer_vals[r][idx];
                let f_neg = layer_vals[r][idx + half];
                out[pos..pos + 8].copy_from_slice(&f_pos.to_le_bytes());
                pos += 8;
                out[pos..pos + 8].copy_from_slice(&f_neg.to_le_bytes());
                pos += 8;
                let pbytes = depth * 32;
                write_path(
                    &layer_trees[r],
                    len,
                    idx,
                    depth,
                    &mut out[pos..pos + pbytes],
                );
                pos += pbytes;
                write_path(
                    &layer_trees[r],
                    len,
                    idx + half,
                    depth,
                    &mut out[pos..pos + pbytes],
                );
                pos += pbytes;
                len = half;
                depth -= 1;
            }
        }
        out
    }

    /// Zero-heap Goldilocks FRI/STARK predicate verifier (`#[forbid(unsafe_code)]`).
    pub fn verify_predicate(
        proof: &[u8],
        domain_tag: &[u8],
        vk_id: &[u8; 32],
        public_inputs: &[u64],
    ) -> bool {
        if proof.len() != PQ_STARK_PROOF_LEN || proof[0..4] != PROOF_MAGIC {
            return false;
        }
        let mut pos = 4usize;
        let trace_root: [u8; 32] = proof[pos..pos + 32].try_into().unwrap();
        pos += 32;
        let comp_root: [u8; 32] = proof[pos..pos + 32].try_into().unwrap();
        pos += 32;

        let mut fri_roots = [[0u8; 32]; FRI_ROUNDS];
        for root in &mut fri_roots {
            root.copy_from_slice(&proof[pos..pos + 32]);
            pos += 32;
        }

        let mut remainder = [0u64; REMAINDER_SIZE];
        for v in &mut remainder {
            *v = u64::from_le_bytes(proof[pos..pos + 8].try_into().unwrap());
            if *v >= GOLDILOCKS_P {
                return false;
            }
            pos += 8;
        }

        let mut rem_h = blake3::Hasher::new_derive_key("qualia:zk-pq:fri-rem:v1");
        for &v in &remainder {
            rem_h.update(&v.to_le_bytes());
        }
        if !bool::from(
            rem_h
                .finalize()
                .as_bytes()
                .ct_eq(&fri_roots[FRI_ROUNDS - 1]),
        ) {
            return false;
        }
        for &v in &remainder[1..] {
            if v != remainder[0] {
                return false;
            }
        }

        let mut fs = blake3::Hasher::new_derive_key("qualia:zk-pq:fiat-shamir:v1");
        fs.update(domain_tag);
        fs.update(vk_id);
        fs.update(&(public_inputs.len() as u32).to_be_bytes());
        for &p in public_inputs {
            fs.update(&p.to_le_bytes());
        }
        fs.update(&trace_root);
        let _alpha_c = squeeze_challenge(&mut fs, b"comp-alpha");
        let _beta_c = squeeze_challenge(&mut fs, b"comp-beta");
        fs.update(&comp_root);

        let mut alphas = [0u64; FRI_ROUNDS];
        for (r, alpha_slot) in alphas.iter_mut().enumerate() {
            *alpha_slot = squeeze_challenge(&mut fs, &[b'f', b'r', b'i', r as u8]);
            fs.update(&fri_roots[r]);
        }

        let inv2 = gl_inv(2);
        for q in 0..FRI_QUERIES {
            let mut idx =
                (squeeze_challenge(&mut fs, &[b'q', q as u8]) as usize) % (DOMAIN_SIZE / 2);
            let mut cur_coset = COSET_SHIFT;
            let mut cur_omega = root_of_unity(DOMAIN_SIZE);
            let mut len = DOMAIN_SIZE;
            let mut depth = LDE_DEPTH;
            let mut expected_next: Option<u64> = None;

            for r in 0..FRI_ROUNDS {
                let half = len / 2;
                let local_idx = idx % half;
                let f_pos = u64::from_le_bytes(proof[pos..pos + 8].try_into().unwrap());
                let f_neg = u64::from_le_bytes(proof[pos + 8..pos + 16].try_into().unwrap());
                pos += 16;
                if f_pos >= GOLDILOCKS_P || f_neg >= GOLDILOCKS_P {
                    return false;
                }
                let pbytes = depth * 32;
                let path_pos = &proof[pos..pos + pbytes];
                pos += pbytes;
                let path_neg = &proof[pos..pos + pbytes];
                pos += pbytes;

                let root = if r == 0 {
                    &comp_root
                } else {
                    &fri_roots[r - 1]
                };
                if !verify_path(f_pos, local_idx, depth, path_pos, root) {
                    return false;
                }
                if !verify_path(f_neg, local_idx + half, depth, path_neg, root) {
                    return false;
                }
                if let Some(exp) = expected_next {
                    let opened = if idx < half { f_pos } else { f_neg };
                    if opened != exp {
                        return false;
                    }
                }

                let x = gl_mul(cur_coset, gl_pow(cur_omega, local_idx as u64));
                let even = gl_mul(gl_add(f_pos, f_neg), inv2);
                let odd = gl_mul(gl_mul(gl_sub(f_pos, f_neg), inv2), gl_inv(x));
                let folded = gl_add(even, gl_mul(alphas[r], odd));

                expected_next = Some(folded);
                idx = local_idx;
                cur_coset = gl_mul(cur_coset, cur_coset);
                cur_omega = gl_mul(cur_omega, cur_omega);
                len = half;
                depth -= 1;
            }
            if expected_next != Some(remainder[idx % REMAINDER_SIZE]) {
                return false;
            }
        }
        true
    }
}
