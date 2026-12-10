//! Clean-room pure-safe-Rust cryptographic primitives for WebCrypto (`ATP-9C-5`).
//!
//! Zero `unsafe` code; supports CSPRNG, SHA-1, SHA-256/384/512, SHA3-256/512,
//! HMAC, HKDF, PBKDF2, AES-CTR/CBC/GCM/KW, ChaCha20-Poly1305, and Curve25519 (X25519).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

static RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Fills `dest` using OS entropy pulled via `RandomState` per-block seeds mixed with ChaCha20.
pub fn fill_csprng(dest: &mut [u8]) {
    let mut off = 0;
    while off < dest.len() {
        let mut seed = [0u8; 32];
        for chunk in seed.as_chunks_mut::<8>().0 {
            let s = RandomState::new();
            let c = RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
            let h = s.hash_one(c);
            chunk.copy_from_slice(&h.to_le_bytes());
        }
        let nonce = [0u8; 12];
        let block = chacha20_block(&seed, 1, &nonce);
        let take = (dest.len() - off).min(64);
        dest[off..off + take].copy_from_slice(&block[..take]);
        off += take;
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn wipe_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = 0;
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

// ============================================================================
// SHA-1 (FIPS 180-4)
// ============================================================================

pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

// ============================================================================
// SHA-256 (FIPS 180-4)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

// ============================================================================
// SHA-384 / SHA-512 (FIPS 180-4)
// ============================================================================

const SHA512_K: [u64; 80] = [
    0x428a_2f98_d728_ae22,
    0x7137_4491_23ef_65cd,
    0xb5c0_fbcf_ec4d_3b2f,
    0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538,
    0x59f1_11f1_b605_d019,
    0x923f_82a4_af19_4f9b,
    0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242,
    0x1283_5b01_4570_6fbe,
    0x2431_85be_4ee4_b28c,
    0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f,
    0x80de_b1fe_3b16_96b1,
    0x9bdc_06a7_25c7_1235,
    0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2,
    0xefbe_4786_384f_25e3,
    0x0fc1_9dc6_8b8c_d5b5,
    0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275,
    0x4a74_84aa_6ea6_e483,
    0x5cb0_a9dc_bd41_fbd4,
    0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab,
    0xa831_c66d_2db4_3210,
    0xb003_27c8_98fb_213f,
    0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2,
    0xd5a7_9147_930a_a725,
    0x06ca_6351_e003_826f,
    0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc,
    0x2e1b_2138_5c26_c926,
    0x4d2c_6dfc_5ac4_2aed,
    0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de,
    0x766a_0abb_3c77_b2a8,
    0x81c2_c92e_47ed_aee6,
    0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364,
    0xa81a_664b_bc42_3001,
    0xc24b_8b70_d0f8_9791,
    0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218,
    0xd699_0624_5565_a910,
    0xf40e_3585_5771_202a,
    0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8,
    0x1e37_6c08_5141_ab53,
    0x2748_774c_df8e_eb99,
    0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63,
    0x4ed8_aa4a_e341_8acb,
    0x5b9c_ca4f_7763_e373,
    0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc,
    0x78a5_636f_4317_2f60,
    0x84c8_7814_a1f0_ab72,
    0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28,
    0xa450_6ceb_de82_bde9,
    0xbef9_a3f7_b2c6_7915,
    0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c,
    0xd186_b8c7_21c0_c207,
    0xeada_7dd6_cde0_eb1e,
    0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba,
    0x0a63_7dc5_a2c8_98a6,
    0x113f_9804_bef9_0dae,
    0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84,
    0x32ca_ab7b_40c7_2493,
    0x3c9e_be0a_15c9_bebc,
    0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6,
    0x597f_299c_fc65_7e2a,
    0x5fcb_6fab_3ad6_faec,
    0x6c44_198c_4a47_5817,
];

fn sha512_core(data: &[u8], init: [u64; 8]) -> [u64; 8] {
    let mut h = init;
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u128) * 8;
    msg.push(0x80);
    while msg.len() % 128 != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h
}

pub fn sha384(data: &[u8]) -> [u8; 48] {
    let h = sha512_core(
        data,
        [
            0xcbbb_9d5d_c105_9ed8,
            0x629a_292a_367c_d507,
            0x9159_015a_3070_dd17,
            0x152f_ecd8_f70e_5939,
            0x6733_2667_ffc0_0b31,
            0x8eb4_4a87_6858_1511,
            0xdb0c_2e0d_64f9_8fa7,
            0x47b5_481d_befa_4fa4,
        ],
    );
    let mut out = [0u8; 48];
    for (i, v) in h[..6].iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&v.to_be_bytes());
    }
    out
}

pub fn sha512(data: &[u8]) -> [u8; 64] {
    let h = sha512_core(
        data,
        [
            0x6a09_e667_f3bc_c908,
            0xbb67_ae85_84ca_a73b,
            0x3c6e_f372_fe94_f82b,
            0xa54f_f53a_5f1d_36f1,
            0x510e_527f_ade6_82d1,
            0x9b05_688c_2b3e_6c1f,
            0x1f83_d9ab_fb41_bd6b,
            0x5be0_cd19_137e_2179,
        ],
    );
    let mut out = [0u8; 64];
    for (i, v) in h.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&v.to_be_bytes());
    }
    out
}

// ============================================================================
// SHA-3 / Keccak (FIPS 202)
// ============================================================================

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAK_RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + y * 5] ^= d;
            }
        }
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                let idx = x + y * 5;
                let new_x = y;
                let new_y = (2 * x + 3 * y) % 5;
                b[new_x + new_y * 5] = state[idx].rotate_left(KECCAK_RHO[idx]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                state[x + y * 5] =
                    b[x + y * 5] ^ ((!b[(x + 1) % 5 + y * 5]) & b[(x + 2) % 5 + y * 5]);
            }
        }
        state[0] ^= rc;
    }
}

pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let rate = 136;
    let mut state = [0u64; 25];
    let mut padded = data.to_vec();
    padded.push(0x06);
    while !padded.len().is_multiple_of(rate) {
        padded.push(0);
    }
    let last = padded.len() - 1;
    padded[last] |= 0x80;
    for chunk in padded.chunks_exact(rate) {
        for (i, lane) in chunk.as_chunks::<8>().0.iter().enumerate() {
            state[i] ^= u64::from_le_bytes(*lane);
        }
        keccak_f1600(&mut state);
    }
    let mut out = [0u8; 32];
    for (i, lane) in state[..4].iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    let rate = 72;
    let mut state = [0u64; 25];
    let mut padded = data.to_vec();
    padded.push(0x06);
    while !padded.len().is_multiple_of(rate) {
        padded.push(0);
    }
    let last = padded.len() - 1;
    padded[last] |= 0x80;
    for chunk in padded.chunks_exact(rate) {
        for (i, lane) in chunk.as_chunks::<8>().0.iter().enumerate() {
            state[i] ^= u64::from_le_bytes(*lane);
        }
        keccak_f1600(&mut state);
    }
    let mut out = [0u8; 64];
    for (i, lane) in state[..8].iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashAlg {
    Sha1,
    Sha256,
    Sha384,
    Sha512,
    Sha3_256,
    Sha3_512,
}

impl HashAlg {
    pub fn block_len(&self) -> usize {
        match self {
            Self::Sha1 | Self::Sha256 => 64,
            Self::Sha384 | Self::Sha512 => 128,
            Self::Sha3_256 => 136,
            Self::Sha3_512 => 72,
        }
    }

    pub fn digest_len(&self) -> usize {
        match self {
            Self::Sha1 => 20,
            Self::Sha256 | Self::Sha3_256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 | Self::Sha3_512 => 64,
        }
    }

    pub fn digest(&self, data: &[u8]) -> Vec<u8> {
        match self {
            Self::Sha1 => sha1(data).to_vec(),
            Self::Sha256 => sha256(data).to_vec(),
            Self::Sha384 => sha384(data).to_vec(),
            Self::Sha512 => sha512(data).to_vec(),
            Self::Sha3_256 => sha3_256(data).to_vec(),
            Self::Sha3_512 => sha3_512(data).to_vec(),
        }
    }
}

// ============================================================================
// HMAC, HKDF, PBKDF2
// ============================================================================

pub fn hmac(alg: HashAlg, key: &[u8], data: &[u8]) -> Vec<u8> {
    let b = alg.block_len();
    let mut k0 = vec![0u8; b];
    if key.len() > b {
        let hashed = alg.digest(key);
        k0[..hashed.len()].copy_from_slice(&hashed);
    } else {
        k0[..key.len()].copy_from_slice(key);
    }
    let mut ipad = Vec::with_capacity(b + data.len());
    let mut opad = Vec::with_capacity(b + alg.digest_len());
    for &byte in &k0 {
        ipad.push(byte ^ 0x36);
        opad.push(byte ^ 0x5c);
    }
    ipad.extend_from_slice(data);
    let inner = alg.digest(&ipad);
    opad.extend_from_slice(&inner);
    let out = alg.digest(&opad);
    wipe_bytes(&mut k0);
    wipe_bytes(&mut ipad);
    out
}

pub fn hkdf(alg: HashAlg, ikm: &[u8], salt: &[u8], info: &[u8], out_len: usize) -> Vec<u8> {
    let actual_salt = if salt.is_empty() {
        vec![0u8; alg.digest_len()]
    } else {
        salt.to_vec()
    };
    let prk = hmac(alg, &actual_salt, ikm);
    let mut okm = Vec::with_capacity(out_len);
    let mut t = Vec::new();
    let mut counter: u8 = 1;
    while okm.len() < out_len {
        let mut msg = Vec::with_capacity(t.len() + info.len() + 1);
        msg.extend_from_slice(&t);
        msg.extend_from_slice(info);
        msg.push(counter);
        t = hmac(alg, &prk, &msg);
        let take = (out_len - okm.len()).min(t.len());
        okm.extend_from_slice(&t[..take]);
        counter = counter.wrapping_add(1);
    }
    okm
}

pub fn pbkdf2(
    alg: HashAlg,
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    out_len: usize,
) -> Vec<u8> {
    let hlen = alg.digest_len();
    let blocks = out_len.div_ceil(hlen).max(1);
    let mut out = Vec::with_capacity(blocks * hlen);
    for block_idx in 1..=(blocks as u32) {
        let mut msg = Vec::with_capacity(salt.len() + 4);
        msg.extend_from_slice(salt);
        msg.extend_from_slice(&block_idx.to_be_bytes());
        let mut u = hmac(alg, password, &msg);
        let mut t = u.clone();
        for _ in 1..iterations {
            u = hmac(alg, password, &u);
            for (ti, ui) in t.iter_mut().zip(u.iter()) {
                *ti ^= *ui;
            }
        }
        out.extend_from_slice(&t);
    }
    out.truncate(out_len);
    out
}

// ============================================================================
// AES-128 / 192 / 256 (FIPS 197) + CTR / CBC / GCM / KW
// ============================================================================

#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
];

#[rustfmt::skip]
const AES_INV_SBOX: [u8; 256] = [
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
];

const RCON: [u8; 11] = [
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36,
];

fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1) * 0x1b)
}

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

pub struct AesKey {
    round_keys: Vec<[u8; 16]>,
    rounds: usize,
}

impl Drop for AesKey {
    fn drop(&mut self) {
        for rk in &mut self.round_keys {
            wipe_bytes(rk);
        }
    }
}

impl AesKey {
    pub fn new(key: &[u8]) -> Result<Self, &'static str> {
        let (nk, rounds) = match key.len() {
            16 => (4, 10),
            24 => (6, 12),
            32 => (8, 14),
            _ => return Err("AES key length must be 16, 24, or 32 bytes"),
        };
        let total_words = 4 * (rounds + 1);
        let mut w = vec![[0u8; 4]; total_words];
        for i in 0..nk {
            w[i].copy_from_slice(&key[i * 4..i * 4 + 4]);
        }
        for i in nk..total_words {
            let mut temp = w[i - 1];
            if i % nk == 0 {
                temp = [
                    AES_SBOX[temp[1] as usize] ^ RCON[i / nk],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                    AES_SBOX[temp[0] as usize],
                ];
            } else if nk > 6 && i % nk == 4 {
                temp = [
                    AES_SBOX[temp[0] as usize],
                    AES_SBOX[temp[1] as usize],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                ];
            }
            for c in 0..4 {
                w[i][c] = w[i - nk][c] ^ temp[c];
            }
        }
        let mut round_keys = Vec::with_capacity(rounds + 1);
        for r in 0..=rounds {
            let mut rk = [0u8; 16];
            for c in 0..4 {
                rk[c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
            }
            round_keys.push(rk);
        }
        Ok(Self { round_keys, rounds })
    }

    pub fn encrypt_block(&self, block: &[u8; 16]) -> [u8; 16] {
        let mut s = *block;
        for (sb, &rk) in s.iter_mut().zip(self.round_keys[0].iter()) {
            *sb ^= rk;
        }
        for r in 1..=self.rounds {
            for b in &mut s {
                *b = AES_SBOX[*b as usize];
            }
            // ShiftRows (column-major)
            let t = s;
            s[1] = t[5];
            s[5] = t[9];
            s[9] = t[13];
            s[13] = t[1];
            s[2] = t[10];
            s[6] = t[14];
            s[10] = t[2];
            s[14] = t[6];
            s[3] = t[15];
            s[7] = t[3];
            s[11] = t[7];
            s[15] = t[11];

            if r < self.rounds {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    s[i] = gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3;
                    s[i + 1] = a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3;
                    s[i + 2] = a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3);
                    s[i + 3] = gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2);
                }
            }
            for (sb, &rk) in s.iter_mut().zip(self.round_keys[r].iter()) {
                *sb ^= rk;
            }
        }
        s
    }

    pub fn decrypt_block(&self, block: &[u8; 16]) -> [u8; 16] {
        let mut s = *block;
        for (sb, &rk) in s.iter_mut().zip(self.round_keys[self.rounds].iter()) {
            *sb ^= rk;
        }
        for r in (0..self.rounds).rev() {
            let t = s;
            s[1] = t[13];
            s[5] = t[1];
            s[9] = t[5];
            s[13] = t[9];
            s[2] = t[10];
            s[6] = t[14];
            s[10] = t[2];
            s[14] = t[6];
            s[3] = t[7];
            s[7] = t[11];
            s[11] = t[15];
            s[15] = t[3];
            for b in &mut s {
                *b = AES_INV_SBOX[*b as usize];
            }
            for (sb, &rk) in s.iter_mut().zip(self.round_keys[r].iter()) {
                *sb ^= rk;
            }
            if r > 0 {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    s[i] = gf_mul(a0, 14) ^ gf_mul(a1, 11) ^ gf_mul(a2, 13) ^ gf_mul(a3, 9);
                    s[i + 1] = gf_mul(a0, 9) ^ gf_mul(a1, 14) ^ gf_mul(a2, 11) ^ gf_mul(a3, 13);
                    s[i + 2] = gf_mul(a0, 13) ^ gf_mul(a1, 9) ^ gf_mul(a2, 14) ^ gf_mul(a3, 11);
                    s[i + 3] = gf_mul(a0, 11) ^ gf_mul(a1, 13) ^ gf_mul(a2, 9) ^ gf_mul(a3, 14);
                }
            }
        }
        s
    }
}

pub fn aes_cbc_encrypt(key: &[u8], iv: &[u8], pt: &[u8]) -> Result<Vec<u8>, &'static str> {
    if iv.len() != 16 {
        return Err("AES-CBC IV must be 16 bytes");
    }
    let aes = AesKey::new(key)?;
    let pad = 16 - (pt.len() % 16);
    let mut padded = pt.to_vec();
    padded.resize(pt.len() + pad, pad as u8);
    let mut out = Vec::with_capacity(padded.len());
    let mut prev: [u8; 16] = iv.try_into().unwrap();
    for &blk_ref in padded.as_chunks::<16>().0 {
        let mut blk = blk_ref;
        for i in 0..16 {
            blk[i] ^= prev[i];
        }
        let ct = aes.encrypt_block(&blk);
        out.extend_from_slice(&ct);
        prev = ct;
    }
    Ok(out)
}

pub fn aes_cbc_decrypt(key: &[u8], iv: &[u8], ct: &[u8]) -> Result<Vec<u8>, &'static str> {
    if iv.len() != 16 || ct.is_empty() || !ct.len().is_multiple_of(16) {
        return Err("Invalid AES-CBC parameters");
    }
    let aes = AesKey::new(key)?;
    let mut out = Vec::with_capacity(ct.len());
    let mut prev: [u8; 16] = iv.try_into().unwrap();
    for &blk in ct.as_chunks::<16>().0 {
        let mut pt = aes.decrypt_block(&blk);
        for i in 0..16 {
            pt[i] ^= prev[i];
        }
        out.extend_from_slice(&pt);
        prev = blk;
    }
    let pad = *out.last().unwrap_or(&0) as usize;
    if pad == 0 || pad > 16 || pad > out.len() {
        return Err("Invalid PKCS#7 padding");
    }
    for &b in &out[out.len() - pad..] {
        if b as usize != pad {
            return Err("Invalid PKCS#7 padding");
        }
    }
    out.truncate(out.len() - pad);
    Ok(out)
}

pub fn aes_ctr_crypt(
    key: &[u8],
    counter: &[u8],
    length_bits: u32,
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if counter.len() != 16 || length_bits == 0 || length_bits > 128 {
        return Err("Invalid AES-CTR parameters");
    }
    let aes = AesKey::new(key)?;
    let mut ctr: [u8; 16] = counter.try_into().unwrap();
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(16) {
        let ks = aes.encrypt_block(&ctr);
        for (b, k) in chunk.iter().zip(ks.iter()) {
            out.push(b ^ k);
        }
        // Increment low `length_bits` of ctr big-endian
        let inc_bytes = (length_bits as usize).div_ceil(8).min(16);
        let mut carry = 1u16;
        for i in (16 - inc_bytes..16).rev() {
            let sum = u16::from(ctr[i]) + carry;
            ctr[i] = sum as u8;
            carry = sum >> 8;
            if carry == 0 {
                break;
            }
        }
    }
    Ok(out)
}

fn ghash_mul(x: u128, h: u128) -> u128 {
    let mut z = 0u128;
    let mut v = h;
    for i in (0..128).rev() {
        if (x >> i) & 1 != 0 {
            z ^= v;
        }
        let lsb = v & 1;
        v >>= 1;
        if lsb != 0 {
            v ^= 0xE100_0000_0000_0000_0000_0000_0000_0000;
        }
    }
    z
}

fn ghash(h: u128, aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut y = 0u128;
    for chunk in aad.chunks(16) {
        let mut blk = [0u8; 16];
        blk[..chunk.len()].copy_from_slice(chunk);
        y = ghash_mul(y ^ u128::from_be_bytes(blk), h);
    }
    for chunk in ct.chunks(16) {
        let mut blk = [0u8; 16];
        blk[..chunk.len()].copy_from_slice(chunk);
        y = ghash_mul(y ^ u128::from_be_bytes(blk), h);
    }
    let mut len_blk = [0u8; 16];
    len_blk[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    len_blk[8..].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
    y = ghash_mul(y ^ u128::from_be_bytes(len_blk), h);
    y.to_be_bytes()
}

fn gcm_j0(h: u128, iv: &[u8]) -> [u8; 16] {
    if iv.len() == 12 {
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(iv);
        j0[15] = 1;
        j0
    } else {
        ghash(h, &[], iv)
    }
}

fn inc32(blk: &mut [u8; 16]) {
    let n = u32::from_be_bytes([blk[12], blk[13], blk[14], blk[15]]).wrapping_add(1);
    blk[12..16].copy_from_slice(&n.to_be_bytes());
}

pub fn aes_gcm_encrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    pt: &[u8],
    tag_bits: usize,
) -> Result<Vec<u8>, &'static str> {
    if iv.is_empty() || !matches!(tag_bits, 32 | 64 | 96 | 104 | 112 | 120 | 128) {
        return Err("Invalid AES-GCM parameters");
    }
    let aes = AesKey::new(key)?;
    let h = u128::from_be_bytes(aes.encrypt_block(&[0u8; 16]));
    let j0 = gcm_j0(h, iv);
    let mut ctr = j0;
    let mut ct = Vec::with_capacity(pt.len() + tag_bits / 8);
    for chunk in pt.chunks(16) {
        inc32(&mut ctr);
        let ks = aes.encrypt_block(&ctr);
        for (p, k) in chunk.iter().zip(ks.iter()) {
            ct.push(p ^ k);
        }
    }
    let s = ghash(h, aad, &ct);
    let ej0 = aes.encrypt_block(&j0);
    let tag_len = tag_bits / 8;
    for i in 0..tag_len {
        ct.push(s[i] ^ ej0[i]);
    }
    Ok(ct)
}

pub fn aes_gcm_decrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    ct_and_tag: &[u8],
    tag_bits: usize,
) -> Result<Vec<u8>, &'static str> {
    let tag_len = tag_bits / 8;
    if iv.is_empty()
        || ct_and_tag.len() < tag_len
        || !matches!(tag_bits, 32 | 64 | 96 | 104 | 112 | 120 | 128)
    {
        return Err("Invalid AES-GCM parameters");
    }
    let aes = AesKey::new(key)?;
    let h = u128::from_be_bytes(aes.encrypt_block(&[0u8; 16]));
    let j0 = gcm_j0(h, iv);
    let split = ct_and_tag.len() - tag_len;
    let (ct, tag) = (&ct_and_tag[..split], &ct_and_tag[split..]);
    let s = ghash(h, aad, ct);
    let ej0 = aes.encrypt_block(&j0);
    let mut expected_tag = [0u8; 16];
    for i in 0..tag_len {
        expected_tag[i] = s[i] ^ ej0[i];
    }
    if !constant_time_eq(tag, &expected_tag[..tag_len]) {
        return Err("AES-GCM authentication failed");
    }
    let mut ctr = j0;
    let mut pt = Vec::with_capacity(ct.len());
    for chunk in ct.chunks(16) {
        inc32(&mut ctr);
        let ks = aes.encrypt_block(&ctr);
        for (c, k) in chunk.iter().zip(ks.iter()) {
            pt.push(c ^ k);
        }
    }
    Ok(pt)
}

pub fn aes_kw_wrap(kek: &[u8], data: &[u8]) -> Result<Vec<u8>, &'static str> {
    if data.len() < 16 || !data.len().is_multiple_of(8) {
        return Err("AES-KW plaintext must be multiple of 8 bytes >= 16");
    }
    let aes = AesKey::new(kek)?;
    let n = data.len() / 8;
    let mut a = [0xA6u8; 8];
    let mut r: Vec<[u8; 8]> = data.as_chunks::<8>().0.to_vec();
    for j in 0..6u64 {
        for (i, ri) in r.iter_mut().enumerate() {
            let mut blk = [0u8; 16];
            blk[..8].copy_from_slice(&a);
            blk[8..].copy_from_slice(ri);
            let b = aes.encrypt_block(&blk);
            let t = (n as u64 * j + (i as u64 + 1)).to_be_bytes();
            for k in 0..8 {
                a[k] = b[k] ^ t[k];
            }
            ri.copy_from_slice(&b[8..]);
        }
    }
    let mut out = Vec::with_capacity(8 + data.len());
    out.extend_from_slice(&a);
    for blk in r {
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

pub fn aes_kw_unwrap(kek: &[u8], wrapped: &[u8]) -> Result<Vec<u8>, &'static str> {
    if wrapped.len() < 24 || !wrapped.len().is_multiple_of(8) {
        return Err("AES-KW wrapped length invalid");
    }
    let aes = AesKey::new(kek)?;
    let n = (wrapped.len() / 8) - 1;
    let mut a: [u8; 8] = wrapped[..8].try_into().unwrap();
    let mut r: Vec<[u8; 8]> = wrapped[8..].as_chunks::<8>().0.to_vec();
    for j in (0..6u64).rev() {
        for i in (0..n).rev() {
            let t = (n as u64 * j + (i as u64 + 1)).to_be_bytes();
            let mut blk = [0u8; 16];
            for k in 0..8 {
                blk[k] = a[k] ^ t[k];
            }
            blk[8..].copy_from_slice(&r[i]);
            let b = aes.decrypt_block(&blk);
            a.copy_from_slice(&b[..8]);
            r[i].copy_from_slice(&b[8..]);
        }
    }
    if !constant_time_eq(&a, &[0xA6u8; 8]) {
        return Err("AES-KW integrity check failed");
    }
    let mut out = Vec::with_capacity(n * 8);
    for blk in r {
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

// ============================================================================
// ChaCha20-Poly1305 (RFC 8439)
// ============================================================================

fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x6170_7865;
    state[1] = 0x3320_646e;
    state[2] = 0x7962_2d32;
    state[3] = 0x6b20_6574;
    for i in 0..8 {
        state[4 + i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes(nonce[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let mut x = state;
    for _ in 0..10 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 1, 5, 9, 13);
        quarter_round(&mut x, 2, 6, 10, 14);
        quarter_round(&mut x, 3, 7, 11, 15);
        quarter_round(&mut x, 0, 5, 10, 15);
        quarter_round(&mut x, 1, 6, 11, 12);
        quarter_round(&mut x, 2, 7, 8, 13);
        quarter_round(&mut x, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = x[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn poly1305_mac(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    // 130-bit arithmetic over limbs or u128/u64? Use 5x 26-bit limbs in u64/u128 (clean & overflow-free).
    let mut r_bytes = [0u8; 16];
    r_bytes.copy_from_slice(&key[..16]);
    r_bytes[3] &= 15;
    r_bytes[7] &= 15;
    r_bytes[11] &= 15;
    r_bytes[15] &= 15;
    r_bytes[4] &= 252;
    r_bytes[8] &= 252;
    r_bytes[12] &= 252;

    let t0 = u32::from_le_bytes(r_bytes[0..4].try_into().unwrap()) as u64;
    let t1 = u32::from_le_bytes(r_bytes[3..7].try_into().unwrap()) as u64;
    let t2 = u32::from_le_bytes(r_bytes[6..10].try_into().unwrap()) as u64;
    let t3 = u32::from_le_bytes(r_bytes[9..13].try_into().unwrap()) as u64;
    let t4 = u32::from_le_bytes(r_bytes[12..16].try_into().unwrap()) as u64;

    let r0 = t0 & 0x3ff_ffff;
    let r1 = (t1 >> 2) & 0x3ff_ffff;
    let r2 = (t2 >> 4) & 0x3ff_ffff;
    let r3 = (t3 >> 6) & 0x3ff_ffff;
    let r4 = (t4 >> 8) & 0x3ff_ffff;

    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let m0 = u32::from_le_bytes(blk[0..4].try_into().unwrap()) as u64;
        let m1 = u32::from_le_bytes(blk[3..7].try_into().unwrap()) as u64;
        let m2 = u32::from_le_bytes(blk[6..10].try_into().unwrap()) as u64;
        let m3 = u32::from_le_bytes(blk[9..13].try_into().unwrap()) as u64;
        let m4 = u32::from_le_bytes(blk[12..16].try_into().unwrap()) as u64;

        h0 += m0 & 0x3ff_ffff;
        h1 += (m1 >> 2) & 0x3ff_ffff;
        h2 += (m2 >> 4) & 0x3ff_ffff;
        h3 += (m3 >> 6) & 0x3ff_ffff;
        h4 += (m4 >> 8) | (u64::from(blk[16]) << 24);

        let d0 = u128::from(h0) * u128::from(r0)
            + u128::from(h1) * u128::from(s4)
            + u128::from(h2) * u128::from(s3)
            + u128::from(h3) * u128::from(s2)
            + u128::from(h4) * u128::from(s1);
        let d1 = u128::from(h0) * u128::from(r1)
            + u128::from(h1) * u128::from(r0)
            + u128::from(h2) * u128::from(s4)
            + u128::from(h3) * u128::from(s3)
            + u128::from(h4) * u128::from(s2);
        let d2 = u128::from(h0) * u128::from(r2)
            + u128::from(h1) * u128::from(r1)
            + u128::from(h2) * u128::from(r0)
            + u128::from(h3) * u128::from(s4)
            + u128::from(h4) * u128::from(s3);
        let d3 = u128::from(h0) * u128::from(r3)
            + u128::from(h1) * u128::from(r2)
            + u128::from(h2) * u128::from(r1)
            + u128::from(h3) * u128::from(r0)
            + u128::from(h4) * u128::from(s4);
        let d4 = u128::from(h0) * u128::from(r4)
            + u128::from(h1) * u128::from(r3)
            + u128::from(h2) * u128::from(r2)
            + u128::from(h3) * u128::from(r1)
            + u128::from(h4) * u128::from(r0);

        let mut c = (d0 >> 26) as u64;
        h0 = (d0 as u64) & 0x3ff_ffff;
        let d1 = d1 + u128::from(c);
        c = (d1 >> 26) as u64;
        h1 = (d1 as u64) & 0x3ff_ffff;
        let d2 = d2 + u128::from(c);
        c = (d2 >> 26) as u64;
        h2 = (d2 as u64) & 0x3ff_ffff;
        let d3 = d3 + u128::from(c);
        c = (d3 >> 26) as u64;
        h3 = (d3 as u64) & 0x3ff_ffff;
        let d4 = d4 + u128::from(c);
        c = (d4 >> 26) as u64;
        h4 = (d4 as u64) & 0x3ff_ffff;
        h0 += c * 5;
        let c0 = h0 >> 26;
        h0 &= 0x3ff_ffff;
        h1 += c0;
    }

    let c1 = h1 >> 26;
    h1 &= 0x3ff_ffff;
    h2 += c1;
    let c2 = h2 >> 26;
    h2 &= 0x3ff_ffff;
    h3 += c2;
    let c3 = h3 >> 26;
    h3 &= 0x3ff_ffff;
    h4 += c3;
    let c4 = h4 >> 26;
    h4 &= 0x3ff_ffff;
    h0 += c4 * 5;
    let c0 = h0 >> 26;
    h0 &= 0x3ff_ffff;
    h1 += c0;

    let mut g0 = h0.wrapping_add(5);
    let mut g1 = h1.wrapping_add(g0 >> 26);
    g0 &= 0x3ff_ffff;
    let mut g2 = h2.wrapping_add(g1 >> 26);
    g1 &= 0x3ff_ffff;
    let mut g3 = h3.wrapping_add(g2 >> 26);
    g2 &= 0x3ff_ffff;
    let g4 = h4.wrapping_add(g3 >> 26).wrapping_sub(1 << 26);
    g3 &= 0x3ff_ffff;

    let mask = (g4 >> 63).wrapping_sub(1);
    h0 = (h0 & !mask) | (g0 & mask);
    h1 = (h1 & !mask) | (g1 & mask);
    h2 = (h2 & !mask) | (g2 & mask);
    h3 = (h3 & !mask) | (g3 & mask);
    h4 = (h4 & !mask) | (g4 & mask);

    let f0 = ((h0) | (h1 << 26)) & 0xffff_ffff;
    let f1 = ((h1 >> 6) | (h2 << 20)) & 0xffff_ffff;
    let f2 = ((h2 >> 12) | (h3 << 14)) & 0xffff_ffff;
    let f3 = ((h3 >> 18) | (h4 << 8)) & 0xffff_ffff;

    let s0 = u64::from(u32::from_le_bytes(key[16..20].try_into().unwrap()));
    let s1 = u64::from(u32::from_le_bytes(key[20..24].try_into().unwrap()));
    let s2 = u64::from(u32::from_le_bytes(key[24..28].try_into().unwrap()));
    let s3 = u64::from(u32::from_le_bytes(key[28..32].try_into().unwrap()));

    let w0 = f0 + s0;
    let w1 = f1 + s1 + (w0 >> 32);
    let w2 = f2 + s2 + (w1 >> 32);
    let w3 = f3 + s3 + (w2 >> 32);

    let mut tag = [0u8; 16];
    tag[0..4].copy_from_slice(&(w0 as u32).to_le_bytes());
    tag[4..8].copy_from_slice(&(w1 as u32).to_le_bytes());
    tag[8..12].copy_from_slice(&(w2 as u32).to_le_bytes());
    tag[12..16].copy_from_slice(&(w3 as u32).to_le_bytes());
    tag
}

fn poly1305_aead_mac(otk: &[u8; 32], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut mac_input = Vec::with_capacity(aad.len() + ct.len() + 48);
    mac_input.extend_from_slice(aad);
    while mac_input.len() % 16 != 0 {
        mac_input.push(0);
    }
    mac_input.extend_from_slice(ct);
    while mac_input.len() % 16 != 0 {
        mac_input.push(0);
    }
    mac_input.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_input.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    poly1305_mac(otk, &mac_input)
}

pub fn chacha20_poly1305_seal(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    pt: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if key.len() != 32 || iv.len() != 12 {
        return Err("ChaCha20-Poly1305 requires 32-byte key and 12-byte IV");
    }
    let k: &[u8; 32] = key.try_into().unwrap();
    let n: &[u8; 12] = iv.try_into().unwrap();
    let otk_blk = chacha20_block(k, 0, n);
    let otk: &[u8; 32] = otk_blk[..32].try_into().unwrap();
    let mut ct = Vec::with_capacity(pt.len() + 16);
    for (idx, chunk) in pt.chunks(64).enumerate() {
        let ks = chacha20_block(k, (idx as u32) + 1, n);
        for (p, b) in chunk.iter().zip(ks.iter()) {
            ct.push(p ^ b);
        }
    }
    let tag = poly1305_aead_mac(otk, aad, &ct);
    ct.extend_from_slice(&tag);
    Ok(ct)
}

pub fn chacha20_poly1305_open(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    ct_and_tag: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if key.len() != 32 || iv.len() != 12 || ct_and_tag.len() < 16 {
        return Err("Invalid ChaCha20-Poly1305 input");
    }
    let k: &[u8; 32] = key.try_into().unwrap();
    let n: &[u8; 12] = iv.try_into().unwrap();
    let otk_blk = chacha20_block(k, 0, n);
    let otk: &[u8; 32] = otk_blk[..32].try_into().unwrap();
    let split = ct_and_tag.len() - 16;
    let (ct, tag) = (&ct_and_tag[..split], &ct_and_tag[split..]);
    let expected = poly1305_aead_mac(otk, aad, ct);
    if !constant_time_eq(tag, &expected) {
        return Err("ChaCha20-Poly1305 authentication failed");
    }
    let mut pt = Vec::with_capacity(ct.len());
    for (idx, chunk) in ct.chunks(64).enumerate() {
        let ks = chacha20_block(k, (idx as u32) + 1, n);
        for (c, b) in chunk.iter().zip(ks.iter()) {
            pt.push(c ^ b);
        }
    }
    Ok(pt)
}

// ============================================================================
// X25519 (RFC 7748) — 10-limb 25.5-bit field GF(2^255 - 19)
// ============================================================================

#[derive(Clone, Copy)]
struct Fe([i64; 16]);

impl Fe {
    const ZERO: Self = Self([0; 16]);
    const ONE: Self = Self([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

    fn from_bytes(b: &[u8; 32]) -> Self {
        let mut o = [0i64; 16];
        for i in 0..16 {
            o[i] = i64::from(b[2 * i]) + (i64::from(b[2 * i + 1]) << 8);
        }
        o[15] &= 0x7fff;
        Self(o)
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut t = self.0;
        Self::carry(&mut t);
        Self::carry(&mut t);
        let mut m = [0i64; 16];
        for _ in 0..2 {
            m[0] = t[0] - 0xffed;
            for i in 1..15 {
                m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
                m[i - 1] &= 0xffff;
            }
            m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
            let b = (m[15] >> 16) & 1;
            m[14] &= 0xffff;
            let swap = 1 - b;
            for i in 0..16 {
                let d = (t[i] ^ m[i]) & -swap;
                t[i] ^= d;
            }
        }
        let mut out = [0u8; 32];
        for i in 0..16 {
            out[2 * i] = (t[i] & 0xff) as u8;
            out[2 * i + 1] = (t[i] >> 8) as u8;
        }
        out
    }

    fn carry(o: &mut [i64; 16]) {
        for i in 0..16 {
            o[i] += 1 << 16;
            let c = o[i] >> 16;
            let next = (i + 1) % 16;
            o[next] += (c - 1) * if i == 15 { 38 } else { 1 };
            o[i] -= c << 16;
        }
    }

    fn add(self, rhs: Self) -> Self {
        let mut o = [0i64; 16];
        for (dst, (a, b)) in o.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            *dst = a + b;
        }
        Self(o)
    }

    fn sub(self, rhs: Self) -> Self {
        let mut o = [0i64; 16];
        for (dst, (a, b)) in o.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            *dst = a - b;
        }
        Self(o)
    }

    fn mul(self, rhs: Self) -> Self {
        let mut t = [0i64; 31];
        for i in 0..16 {
            for j in 0..16 {
                t[i + j] += self.0[i] * rhs.0[j];
            }
        }
        for i in 0..15 {
            t[i] += 38 * t[i + 16];
        }
        let mut o: [i64; 16] = t[..16].try_into().unwrap();
        Self::carry(&mut o);
        Self::carry(&mut o);
        Self(o)
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn inv(self) -> Self {
        let mut c = self;
        for a in (0..=253).rev() {
            c = c.sq();
            if a != 2 && a != 4 {
                c = c.mul(self);
            }
        }
        c
    }

    fn cswap(p: &mut Self, q: &mut Self, b: i64) {
        let c = -b;
        for i in 0..16 {
            let t = c & (p.0[i] ^ q.0[i]);
            p.0[i] ^= t;
            q.0[i] ^= t;
        }
    }
}

pub fn x25519(scalar: &[u8; 32], point: &[u8; 32]) -> [u8; 32] {
    let mut z = *scalar;
    z[0] &= 248;
    z[31] = (z[31] & 127) | 64;
    let x = Fe::from_bytes(point);
    let mut a = Fe::ONE;
    let mut b = x;
    let mut c = Fe::ZERO;
    let mut d = Fe::ONE;
    let a24 = Fe([0xdb41, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    for i in (0..=254).rev() {
        let r = i64::from((z[i >> 3] >> (i & 7)) & 1);
        Fe::cswap(&mut a, &mut b, r);
        Fe::cswap(&mut c, &mut d, r);
        let mut e = a.add(c);
        a = a.sub(c);
        c = b.add(d);
        b = b.sub(d);
        d = e.sq();
        let f = a.sq();
        a = c.mul(a);
        c = b.mul(e);
        e = a.add(c);
        a = a.sub(c);
        b = a.sq();
        c = d.sub(f);
        a = c.mul(a24);
        a = a.add(d);
        c = c.mul(a);
        a = d.mul(f);
        d = b.mul(x);
        b = e.sq();
        Fe::cswap(&mut a, &mut b, r);
        Fe::cswap(&mut c, &mut d, r);
    }
    a.mul(c.inv()).to_bytes()
}

pub fn x25519_public_key(secret: &[u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519(secret, &base)
}
