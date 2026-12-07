//! Statistical smoke tests: avalanche and bit uniformity on neighbouring
//! inputs. Thresholds are loose bounds around measured values; they catch a
//! broken transcription (a wrong shift or constant), not subtle bias.

use hash_kernels::{
    cell_hash2, cell_hash3, derive_key, fmix64, lowbias32, pcg3d, pcg4d, splitmix64,
};

/// A deterministic input sequence that is not itself a hash under test.
fn inputs(count: u32) -> impl Iterator<Item = u64> {
    (0..u64::from(count)).map(|i| i.wrapping_mul(0xd1b5_4a32_d192_ed03) ^ (i << 17))
}

/// Flip probability of every (input bit, output bit) pair: returns the mean
/// absolute deviation from 0.5 and the worst pair's deviation.
fn avalanche(in_bits: u32, out_bits: u32, samples: u32, f: impl Fn(u64) -> u128) -> (f64, f64) {
    let mut flips = vec![0_u32; (in_bits * out_bits) as usize];
    for x in inputs(samples) {
        let x = if in_bits == 64 {
            x
        } else {
            x & ((1 << in_bits) - 1)
        };
        let base = f(x);
        for i in 0..in_bits {
            let diff = base ^ f(x ^ (1 << i));
            for o in 0..out_bits {
                flips[(i * out_bits + o) as usize] += ((diff >> o) & 1) as u32;
            }
        }
    }
    let deviations: Vec<f64> = flips
        .iter()
        .map(|&count| (f64::from(count) / f64::from(samples) - 0.5).abs())
        .collect();
    let mean = deviations.iter().sum::<f64>() / deviations.len() as f64;
    let worst = deviations.iter().copied().fold(0.0, f64::max);
    (mean, worst)
}

#[test]
fn finalisers_avalanche() {
    let samples = 4096;
    for (name, (mean, worst)) in [
        (
            "fmix64",
            avalanche(64, 64, samples, |x| u128::from(fmix64(x))),
        ),
        (
            "splitmix64",
            avalanche(64, 64, samples, |x| u128::from(splitmix64(x))),
        ),
        (
            "lowbias32",
            avalanche(32, 32, samples, |x| u128::from(lowbias32(x as u32))),
        ),
    ] {
        assert!(mean < 0.02, "{name}: mean avalanche bias {mean}");
        assert!(worst < 0.06, "{name}: worst avalanche bias {worst}");
    }
}

/// Avalanche of a pcg hash over chosen input bits of lanes 0 and 1 into the
/// output bits at and above `from_bit` of every lane.
fn pcg_avalanche<const N: usize>(
    f: fn([u32; N]) -> [u32; N],
    input_bits: u32,
    from_bit: u32,
) -> (f64, f64) {
    let samples = 2048_u32;
    let out_bits = 32 - from_bit;
    let mut flips = vec![0_u32; (2 * input_bits * N as u32 * out_bits) as usize];
    let mut seeds = inputs(samples * 2);
    for _ in 0..samples {
        let (a, b) = (seeds.next().unwrap_or(0), seeds.next().unwrap_or(0));
        let mut x = [0_u32; N];
        for (lane, value) in x.iter_mut().enumerate() {
            let word = if lane % 2 == 0 { a } else { b };
            *value = (word >> (lane / 2 * 32)) as u32;
        }
        let base = f(x);
        let mut slot = 0;
        for lane in 0..2 {
            for bit in 0..input_bits {
                let mut y = x;
                y[lane] ^= 1 << bit;
                let h = f(y);
                for (out, base) in h.iter().zip(&base) {
                    for o in from_bit..32 {
                        flips[slot] += ((out ^ base) >> o) & 1;
                        slot += 1;
                    }
                }
            }
        }
    }
    let deviations: Vec<f64> = flips
        .iter()
        .map(|&count| (f64::from(count) / f64::from(samples) - 0.5).abs())
        .collect();
    let mean = deviations.iter().sum::<f64>() / deviations.len() as f64;
    (mean, deviations.iter().copied().fold(0.0, f64::max))
}

#[test]
fn pcg_hashes_avalanche_over_neighbouring_inputs() {
    // Neighbouring cells differ in the low bits of their coordinates; there,
    // every output bit flips about half the time.
    for (name, (mean, worst)) in [
        ("pcg3d", pcg_avalanche(pcg3d, 16, 0)),
        ("pcg4d", pcg_avalanche(pcg4d, 16, 0)),
    ] {
        assert!(mean < 0.02, "{name}: mean avalanche bias {mean}");
        assert!(worst < 0.15, "{name}: worst avalanche bias {worst}");
    }
}

#[test]
fn pcg_hashes_avalanche_into_their_top_bits() {
    // A flip of an input's high bits reaches only higher output bits (the
    // published listing's known limit; see the crate docs), so values are
    // taken from the top bits. The top byte responds to every input bit.
    for (name, (mean, worst)) in [
        ("pcg3d", pcg_avalanche(pcg3d, 32, 24)),
        ("pcg4d", pcg_avalanche(pcg4d, 32, 24)),
    ] {
        assert!(mean < 0.03, "{name}: mean top-byte avalanche bias {mean}");
        assert!(
            worst < 0.35,
            "{name}: worst top-byte avalanche bias {worst}"
        );
    }
}

#[test]
fn derive_key_avalanches_on_its_parent() {
    let (mean, worst) = avalanche(64, 64, 2048, |parent| {
        u128::from(derive_key(parent, b"domain", b"label"))
    });
    assert!(mean < 0.02, "derive_key: mean avalanche bias {mean}");
    assert!(worst < 0.06, "derive_key: worst avalanche bias {worst}");
}

/// Share of ones of every output bit over a block of neighbouring cells.
fn bit_balance(lanes: impl Iterator<Item = [u32; 4]>) -> f64 {
    let mut ones = [0_u32; 128];
    let mut count = 0_u32;
    for h in lanes {
        count += 1;
        for (lane, value) in h.iter().enumerate() {
            for bit in 0..32 {
                ones[lane * 32 + bit] += (value >> bit) & 1;
            }
        }
    }
    ones.iter()
        .map(|&n| (f64::from(n) / f64::from(count) - 0.5).abs())
        .fold(0.0, f64::max)
}

#[test]
fn neighbouring_cells_have_uniform_bits() {
    // 128 x 128 neighbouring cells around the origin and far from it: every
    // output bit is set close to half the time (4 sigma is about 0.016).
    for (key, origin) in [(0_u64, 0_i32), (0x0123_4567_89ab_cdef, -64), (7, 1 << 30)] {
        let worst =
            bit_balance((0..128).flat_map(move |y| {
                (0..128).map(move |x| cell_hash2(key, origin + x, origin + y, 3))
            }));
        assert!(worst < 0.02, "cell_hash2 bit bias {worst} at {origin}");
        let worst = bit_balance((0..32).flat_map(move |z| {
            (0..32).flat_map(move |y| {
                (0..16).map(move |x| cell_hash3(key, origin + x, origin - y, z, 1))
            })
        }));
        assert!(worst < 0.02, "cell_hash3 bit bias {worst} at {origin}");
    }
}

#[test]
fn neighbouring_cells_and_streams_are_uncorrelated() {
    // Adjacent cells, and the same cell in adjacent streams, agree on about
    // half their bits: no shared lattice family between streams.
    let mut cell_agree = 0_u32;
    let mut stream_agree = 0_u32;
    let mut bits = 0_u32;
    for y in -40..40 {
        for x in -40..40 {
            let h = cell_hash2(99, x, y, 0);
            let right = cell_hash2(99, x + 1, y, 0);
            let other_stream = cell_hash2(99, x, y, 1);
            for lane in 0..4 {
                cell_agree += (!(h[lane] ^ right[lane])).count_ones();
                stream_agree += (!(h[lane] ^ other_stream[lane])).count_ones();
                bits += 32;
            }
        }
    }
    for (name, agree) in [("cell", cell_agree), ("stream", stream_agree)] {
        let share = f64::from(agree) / f64::from(bits);
        assert!((share - 0.5).abs() < 0.005, "{name} agreement {share}");
    }
}

#[test]
fn cells_do_not_repeat_at_power_of_two_periods() {
    for period in [256, 4096, 65_536] {
        let mut equal = 0;
        for i in 0..1024 {
            if cell_hash2(5, i, -i, 0) == cell_hash2(5, i + period, -i, 0) {
                equal += 1;
            }
        }
        assert_eq!(equal, 0, "period {period}");
    }
}
