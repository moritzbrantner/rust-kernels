//! Published integer finalisers and lattice hashes, exactly as listed.

/// SplitMix64's increment, `floor(2^64 / phi)` rounded to odd.
pub const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

const PCG_MULTIPLIER: u32 = 1_664_525;
const PCG_INCREMENT: u32 = 1_013_904_223;

/// `pcg3d` from Jarzynski & Olano, "Hash Functions for GPU Rendering",
/// JCGT 9(3), 2020: three 32-bit lanes in, three well-mixed lanes out.
///
/// A bijection on 96 bits, so distinct inputs never collide. Measured
/// bit-identical between this CPU form and NVIDIA/Vulkan and lavapipe
/// (shader-lab#42).
#[must_use]
pub const fn pcg3d(v: [u32; 3]) -> [u32; 3] {
    let mut x = v[0]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    let mut y = v[1]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    let mut z = v[2]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    [x, y, z]
}

/// `pcg4d` from Jarzynski & Olano (JCGT 2020): four 32-bit lanes in and out.
///
/// A bijection on 128 bits.
#[must_use]
pub const fn pcg4d(v: [u32; 4]) -> [u32; 4] {
    let mut x = v[0]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    let mut y = v[1]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    let mut z = v[2]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    let mut w = v[3]
        .wrapping_mul(PCG_MULTIPLIER)
        .wrapping_add(PCG_INCREMENT);
    x = x.wrapping_add(y.wrapping_mul(w));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    w = w.wrapping_add(y.wrapping_mul(z));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    w ^= w >> 16;
    x = x.wrapping_add(y.wrapping_mul(w));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    w = w.wrapping_add(y.wrapping_mul(z));
    [x, y, z, w]
}

/// Chris Wellons' `lowbias32` (hash-prospector): a 32-bit bijective
/// finaliser, `x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b;
/// x ^= x >> 16`.
#[must_use]
pub const fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// SplitMix64 as a stateless function: the generator's output for state `x`,
/// i.e. `mix(x + GOLDEN_GAMMA)` with Vigna's mixing constants.
///
/// The `n`-th output (from 1) of a SplitMix64 generator seeded with `s` is
/// `splitmix64(s + (n - 1) * GOLDEN_GAMMA)`.
#[must_use]
pub const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(GOLDEN_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// MurmurHash3's 64-bit finaliser `fmix64` (Appleby): a bijection with
/// `fmix64(0) == 0`.
#[must_use]
pub const fn fmix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}
