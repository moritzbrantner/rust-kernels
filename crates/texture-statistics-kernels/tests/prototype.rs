//! Reproduces shader-lab#42's `pcg_lab.py` metrics within 1e-3.
//!
//! The fixtures are built from integer hashes with exact arithmetic, so
//! NumPy and Rust see bit-identical inputs: `noise(x, y, s)` is the top 24
//! bits of `pcg3d([x, y, s]).x` over 2^24; a blurred tile averages its 3 x 3
//! wrapped neighbourhood. `tiled` repeats a 32 px blurred tile over 256 px,
//! `stochastic` blurs 256 px of noise without a repeat, and `macro`
//! multiplies `tiled` by `0.75 + 0.5 x / 255`. The expected values are the
//! prototype's functions evaluated on the same images (as f32).

#![allow(clippy::unwrap_used, reason = "test fixtures and assertions")]

use hash_kernels::pcg3d;
use texture_statistics_kernels::{
    Image, LatticeExclusion, NccOptions, acf_peak, contrast_ratio, correlation_length,
    hf_energy_ratio, histogram_w1, patch_max_ncc, psd_log_distance, seam_ratio,
    spectral_spike_share, welch_radial_psd,
};

const N: usize = 256;

fn noise(x: usize, y: usize, seed: u32) -> f64 {
    f64::from(pcg3d([x as u32, y as u32, seed])[0] >> 8) * (1.0 / 16_777_216.0)
}

fn blurred_tile(period: usize, seed: u32) -> Vec<f64> {
    let base: Vec<f64> = (0..period * period)
        .map(|i| noise(i % period, i / period, seed))
        .collect();
    (0..period * period)
        .map(|i| {
            let (x, y) = (i % period, i / period);
            let mut sum = 0.0;
            for dy in [period - 1, 0, 1] {
                for dx in [period - 1, 0, 1] {
                    sum += base[((y + dy) % period) * period + (x + dx) % period];
                }
            }
            sum / 9.0
        })
        .collect()
}

struct Fixtures {
    tiled: Vec<f32>,
    stochastic: Vec<f32>,
    macro_tint: Vec<f32>,
}

fn fixtures() -> Fixtures {
    let tile = blurred_tile(32, 1);
    let tiled: Vec<f64> = (0..N * N)
        .map(|i| tile[((i / N) % 32) * 32 + (i % N) % 32])
        .collect();
    let stochastic = blurred_tile(N, 2);
    let macro_tint: Vec<f64> = tiled
        .iter()
        .enumerate()
        .map(|(i, v)| v * (0.75 + 0.5 * (i % N) as f64 / 255.0))
        .collect();
    let f32s = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    Fixtures {
        tiled: f32s(&tiled),
        stochastic: f32s(&stochastic),
        macro_tint: f32s(&macro_tint),
    }
}

fn image(data: &[f32]) -> Image<'_> {
    Image::new(data, N, N).unwrap()
}

fn close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-3,
        "{what}: {actual} vs prototype {expected}"
    );
}

#[test]
fn repetition_scores_match_the_prototype() {
    let f = fixtures();
    let (tiled, stochastic, macro_tint) =
        (image(&f.tiled), image(&f.stochastic), image(&f.macro_tint));

    // Exactly periodic images peak at 1 on a lattice vector (which of the
    // tied lattice lags wins is rounding, so only its lattice is checked).
    let peak = acf_peak(&tiled, None).unwrap();
    close(peak.value, 1.0, "tiled acf");
    let cells = peak.lag * peak.lag / 1024.0;
    assert!(
        (cells - cells.round()).abs() < 1e-6,
        "tiled lag {}",
        peak.lag
    );
    let peak = acf_peak(&macro_tint, None).unwrap();
    close(peak.value, 1.0, "macro acf");
    assert!((peak.lag / 32.0 - (peak.lag / 32.0).round()).abs() < 1e-9);
    let peak = acf_peak(&stochastic, None).unwrap();
    close(peak.value, 0.034_661_064_543_599_39, "stochastic acf");
    close(peak.lag, 98.812_954_616_285, "stochastic lag");

    assert_eq!(correlation_length(&tiled).unwrap(), 2);
    assert_eq!(correlation_length(&stochastic).unwrap(), 2);
    assert_eq!(correlation_length(&macro_tint).unwrap(), 3);

    close(
        spectral_spike_share(&tiled, 25.0).unwrap(),
        0.999_999_576_604_393_4,
        "tiled spikes",
    );
    close(
        spectral_spike_share(&stochastic, 25.0).unwrap(),
        0.020_789_483_171_425_344,
        "stochastic spikes",
    );
    close(
        spectral_spike_share(&macro_tint, 25.0).unwrap(),
        0.999_999_570_925_175_1,
        "macro spikes",
    );

    close(
        seam_ratio(&tiled, 32).unwrap(),
        0.704_032_921_226_264,
        "tiled seams",
    );
    close(
        seam_ratio(&stochastic, 32).unwrap(),
        1.000_864_836_559_988_4,
        "stochastic seams",
    );
    close(
        seam_ratio(&macro_tint, 32).unwrap(),
        0.707_108_915_360_987,
        "macro seams",
    );
}

/// `numpy.random.default_rng(1234)` probe corners `[y, x]` the prototype drew.
const PROBES: [[usize; 2]; 8] = [
    [235, 234],
    [237, 91],
    [41, 221],
    [25, 62],
    [33, 76],
    [128, 28],
    [191, 58],
    [188, 76],
];

#[test]
fn duplicate_search_matches_the_prototype() {
    let f = fixtures();
    let expected_stochastic = [
        0.517_374_602_425_273_1,
        0.505_129_578_419_688_1,
        0.487_556_609_748_973_3,
        0.460_069_730_276_688_24,
        0.460_140_067_857_192_64,
        0.517_006_044_030_656_2,
        0.504_416_414_594_318_4,
        0.469_762_653_421_105_35,
    ];
    let ncc = patch_max_ncc(&image(&f.stochastic), &PROBES, &NccOptions::new(16)).unwrap();
    for (a, e) in ncc.iter().zip(expected_stochastic) {
        close(*a, e, "stochastic ncc");
    }

    let expected_lattice = [
        0.365_696_777_615_640_3,
        0.411_109_619_617_814_2,
        0.380_974_838_908_250_9,
        0.336_981_206_841_898_8,
        0.408_167_241_625_502_83,
        0.373_665_185_890_939_44,
        0.355_834_634_127_641_44,
        0.357_733_535_741_155,
    ];
    let options = NccOptions {
        lattice: Some(LatticeExclusion {
            period: 32.0,
            tolerance: 3.0,
        }),
        ..NccOptions::new(16)
    };
    let ncc = patch_max_ncc(&image(&f.tiled), &PROBES, &options).unwrap();
    for (a, e) in ncc.iter().zip(expected_lattice) {
        close(*a, e, "lattice-excluded ncc");
    }

    // A macro tint does not hide the repeat: every probe recurs.
    let ncc = patch_max_ncc(&image(&f.macro_tint), &PROBES, &NccOptions::new(16)).unwrap();
    assert!(ncc.iter().all(|v| (v - 1.0).abs() < 1e-3), "{ncc:?}");
}

#[test]
fn identity_metrics_match_the_prototype() {
    let f = fixtures();
    let (tiled, stochastic, macro_tint) =
        (image(&f.tiled), image(&f.stochastic), image(&f.macro_tint));
    close(
        psd_log_distance(&macro_tint, &tiled, 32).unwrap(),
        0.026_071_369_759_040_588,
        "psd macro",
    );
    close(
        psd_log_distance(&stochastic, &tiled, 32).unwrap(),
        0.150_594_487_306_418_1,
        "psd stochastic",
    );
    close(
        hf_energy_ratio(&stochastic, &tiled, 32, 0.25).unwrap(),
        1.060_596_112_630_845_9,
        "hf stochastic",
    );
    close(
        hf_energy_ratio(&macro_tint, &tiled, 32, 0.25).unwrap(),
        0.992_276_958_445_988,
        "hf macro",
    );
    close(
        histogram_w1(&macro_tint, &tiled).unwrap(),
        0.229_092_773_304_232_7,
        "w1 macro",
    );
    close(
        histogram_w1(&stochastic, &tiled).unwrap(),
        0.078_875_255_793_001_86,
        "w1 stochastic",
    );
    close(
        contrast_ratio(&macro_tint, &tiled).unwrap(),
        1.274_721_164_561_551_7,
        "contrast macro",
    );
    close(
        contrast_ratio(&stochastic, &tiled).unwrap(),
        1.034_527_451_969_197,
        "contrast stochastic",
    );

    let expected = [
        f64::NAN,
        f64::NAN,
        9.261_324_680_135_413,
        f64::NAN,
        9.964_543_245_924_094,
        f64::NAN,
        f64::NAN,
        8.902_297_683_503_063,
        8.881_796_463_893_44,
        f64::NAN,
        8.130_320_420_169_408,
        7.459_486_423_200_538,
        7.855_537_431_160_696_5,
        7.708_767_844_233_973,
        6.113_505_869_901_28,
        5.261_060_342_976_299,
        3.921_493_667_605_238,
        2.610_592_978_045_614_3,
        1.535_166_871_104_044_7,
        0.778_397_055_431_869_7,
        0.230_908_803_518_421_2,
        0.096_480_981_319_342_25,
        0.249_742_786_780_404_82,
        0.386_007_293_321_483_4,
    ];
    let psd = welch_radial_psd(&stochastic, 32, 24).unwrap();
    for (bin, (a, e)) in psd.power.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "bin {bin}: {a}");
        } else {
            close(*a, e, "welch bin");
        }
    }
}
