//! Versioned 64-bit key derivation, lattice cell hashes and unit floats.

use crate::mix::{fmix64, pcg4d, splitmix64};

/// Domain tag of [`derive_key`]. A change to what `derive_key` returns for
/// the same inputs bumps the version suffix, so content derived under an
/// older version stays reproducible by keeping its tag.
pub const KEY_DERIVATION_TAG: &[u8] = b"rust-kernels.derive_key.v1";

const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over length-prefixed fields, finished with [`fmix64`].
struct FieldHash(u64);

impl FieldHash {
    const fn new() -> Self {
        Self(FNV64_OFFSET)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(FNV64_PRIME);
        }
    }

    fn field(&mut self, bytes: &[u8]) {
        // `usize` never exceeds 64 bits on any supported target.
        self.bytes(&(bytes.len() as u64).to_le_bytes());
        self.bytes(bytes);
    }

    const fn finish(&self) -> u64 {
        fmix64(self.0)
    }
}

/// The key of `label` in `domain` below `parent`: a versioned,
/// domain-separated hash of these inputs only, so it is independent of build,
/// enumeration order and of every other derivation. No RNG state is involved.
///
/// The hashed byte string is
/// `field(KEY_DERIVATION_TAG) ‖ parent.to_le_bytes() ‖ field(domain) ‖ field(label)`,
/// where `field(b)` is `(b.len() as u64).to_le_bytes() ‖ b`; it is hashed by
/// 64-bit FNV-1a and finished with [`fmix64`]. Length prefixes keep
/// `("ab", "c")` and `("a", "bc")` apart.
///
/// This is worldgen's `derive_seed` design widened to a 64-bit parent, 64-bit
/// length prefixes and a 64-bit result: at 32 bits, keys collide with even odds
/// after about 77,000 keys; at 64 bits, after about 5 * 10^9.
#[must_use]
pub fn derive_key(parent: u64, domain: &[u8], label: &[u8]) -> u64 {
    let mut hash = FieldHash::new();
    hash.field(KEY_DERIVATION_TAG);
    hash.bytes(&parent.to_le_bytes());
    hash.field(domain);
    hash.field(label);
    hash.finish()
}

/// An independent 64-bit key per numbered stream of `key`:
/// `fmix64(key ^ splitmix64(stream))`.
///
/// Streams are mixed before any lattice hashing, so two streams of one key
/// never share a lattice family (unlike salting cell coordinates by XOR before
/// the only mixing step). GPU twins receive the result as two `u32` uniforms
/// (low word first) and evaluate only the `pcg4d` part of the cell hashes.
#[must_use]
pub const fn stream_key(key: u64, stream: u32) -> u64 {
    fmix64(key ^ splitmix64(stream as u64))
}

const fn split(key: u64) -> (u32, u32) {
    (key as u32, (key >> 32) as u32)
}

/// 128 hash bits for integer cell `(ix, iy)` in `stream` of `key`:
/// `pcg4d([ix, iy, k.lo, k.hi])` with `k = stream_key(key, stream)`.
///
/// For one stream key this is a bijection of the cell onto 128 bits: no two
/// cells collide, and there is no period below 2^32 cells per axis. The four
/// lanes are independent values for one cell (jitter x, jitter y, priority,
/// variant, …).
#[must_use]
pub const fn cell_hash2(key: u64, ix: i32, iy: i32, stream: u32) -> [u32; 4] {
    let (lo, hi) = split(stream_key(key, stream));
    pcg4d([ix as u32, iy as u32, lo, hi])
}

/// 128 hash bits for integer cell `(ix, iy, iz)` in `stream` of `key`:
/// `h = pcg4d([ix, iy, iz, k.lo])`, then `pcg4d([h0, h1, h2, h3 ^ k.hi])`,
/// with `k = stream_key(key, stream)`.
///
/// Both rounds are bijections, so for one stream key no two cells collide.
#[must_use]
pub const fn cell_hash3(key: u64, ix: i32, iy: i32, iz: i32, stream: u32) -> [u32; 4] {
    let (lo, hi) = split(stream_key(key, stream));
    let h = pcg4d([ix as u32, iy as u32, iz as u32, lo]);
    pcg4d([h[0], h[1], h[2], h[3] ^ hi])
}

const fn join(h: [u32; 4]) -> u64 {
    h[0] as u64 | ((h[1] as u64) << 32)
}

/// A 64-bit key for cell `(ix, iy)`: lanes 0 (low word) and 1 of
/// [`cell_hash2`]. Use it as a stable id or as the parent of further
/// [`derive_key`] / [`stream_key`] calls.
#[must_use]
pub const fn cell_key2(key: u64, ix: i32, iy: i32, stream: u32) -> u64 {
    join(cell_hash2(key, ix, iy, stream))
}

/// A 64-bit key for cell `(ix, iy, iz)`: lanes 0 (low word) and 1 of
/// [`cell_hash3`].
#[must_use]
pub const fn cell_key3(key: u64, ix: i32, iy: i32, iz: i32, stream: u32) -> u64 {
    join(cell_hash3(key, ix, iy, iz, stream))
}

/// A uniform `f32` in `[0, 1)` from the top 24 bits of `bits`:
/// `(bits >> 8) * 2^-24`. Exact (every result is representable), never 1.0,
/// and the same expression in WGSL: `f32(bits >> 8u) * (1.0 / 16777216.0)`.
#[must_use]
pub const fn unit_f32(bits: u32) -> f32 {
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// A uniform `f64` in `[0, 1)` from the top 53 bits of `bits`:
/// `(bits >> 11) * 2^-53`. Exact and never 1.0.
#[must_use]
pub const fn unit_f64(bits: u64) -> f64 {
    (bits >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}
