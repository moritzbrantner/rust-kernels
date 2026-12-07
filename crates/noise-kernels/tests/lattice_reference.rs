//! Hash-keyed lattice: no 256-cell period, exact explicit periods, per-octave
//! decorrelation, f32 twins and an exact Worley search.

use hash_kernels::{cell_hash2, cell_hash3, splitmix64, unit_f64};
use noise_kernels::{
    CombinatorError, Fractal, Lattice, NOISE_STREAM, PerOctave, Permutation, gradient2,
    gradient2_f32, gradient3, gradient3_f32, perlin2, perlin3, simplex2, simplex3, simplex4,
    value2, value2_f32, value3, value3_f32, worley2, worley2_feature, worley3, worley3_feature,
};

const KEY: u64 = 0x0bad_5eed_0000_0250;

type Field<'a> = Box<dyn Fn(f64, f64) -> f64 + 'a>;

/// Deterministic sample positions in `[-span, span)^2`, never on the lattice.
fn positions(count: u64, span: f64) -> impl Iterator<Item = (f64, f64)> {
    (0..count).map(move |i| {
        let a = unit_f64(splitmix64(2 * i)) * 2.0 - 1.0;
        let b = unit_f64(splitmix64(2 * i + 1)) * 2.0 - 1.0;
        (a * span + 0.123, b * span + 0.456)
    })
}

fn correlation(pairs: &[(f64, f64)]) -> f64 {
    let n = pairs.len() as f64;
    let (ma, mb) = pairs
        .iter()
        .fold((0.0, 0.0), |(a, b), p| (a + p.0 / n, b + p.1 / n));
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (a, b) in pairs {
        cov += (a - ma) * (b - mb);
        va += (a - ma) * (a - ma);
        vb += (b - mb) * (b - mb);
    }
    cov / (va * vb).sqrt()
}

fn lag_correlation(field: impl Fn(f64, f64) -> f64, lag: f64) -> f64 {
    let pairs: Vec<(f64, f64)> = positions(4096, 100.0)
        .map(|(x, y)| (field(x, y), field(x + lag, y)))
        .collect();
    correlation(&pairs)
}

#[test]
fn lattice_hashes_are_the_hash_module_cell_hashes() {
    let lattice = Lattice::new(KEY);
    for (ix, iy, iz) in [
        (0, 0, 0),
        (-1, 5, -7),
        (i32::MAX, i32::MIN, 3),
        (123, -456, 789),
    ] {
        assert_eq!(
            lattice.hash2(i64::from(ix), i64::from(iy)),
            cell_hash2(KEY, ix, iy, NOISE_STREAM)
        );
        assert_eq!(
            lattice.hash3(i64::from(ix), i64::from(iy), i64::from(iz)),
            cell_hash3(KEY, ix, iy, iz, NOISE_STREAM)
        );
    }
    assert_eq!(lattice.key(), KEY);
    assert_eq!(lattice.period(), None);
    assert_ne!(lattice.hash4(1, 2, 3, 4), lattice.hash4(1, 2, 3, 5));
}

#[test]
fn hashed_fields_do_not_repeat_at_256_cells() {
    let lattice = Lattice::new(KEY);
    let fields: [(&str, Field); 7] = [
        ("value2", Box::new(|x, y| value2(&lattice, x, y))),
        ("gradient2", Box::new(|x, y| gradient2(&lattice, x, y))),
        ("value3", Box::new(|x, y| value3(&lattice, x, y, 0.5))),
        ("gradient3", Box::new(|x, y| gradient3(&lattice, x, y, 0.5))),
        ("perlin2", Box::new(|x, y| perlin2(&lattice, x, y))),
        ("simplex2", Box::new(|x, y| simplex2(&lattice, x, y))),
        ("worley2", Box::new(|x, y| worley2(&lattice, x, y).f1)),
    ];
    for (name, field) in &fields {
        let r = lag_correlation(field, 256.0);
        assert!(r.abs() < 0.06, "{name}: correlation {r} at a 256-cell lag");
    }
    // The legacy permutation repeats exactly.
    let permutation = Permutation::from_seed(1);
    let r = lag_correlation(|x, y| perlin2(&permutation, x, y), 256.0);
    assert!((r - 1.0).abs() < 1e-12);
}

#[test]
fn an_explicit_period_reproduces_exactly() {
    for period in [5_u32, 64] {
        let lattice = Lattice::periodic(KEY, period).unwrap();
        let p = f64::from(period);
        for i in 0..400 {
            // Dyadic coordinates: shifting by an integer period is exact.
            let x = f64::from(i) * 0.390_625 - 70.0;
            let y = f64::from(i) * -0.171_875 + 33.0;
            for (dx, dy) in [(p, 0.0), (0.0, p), (-p, 2.0 * p)] {
                assert_eq!(value2(&lattice, x, y), value2(&lattice, x + dx, y + dy));
                assert_eq!(
                    gradient2(&lattice, x, y),
                    gradient2(&lattice, x + dx, y + dy)
                );
                assert_eq!(perlin2(&lattice, x, y), perlin2(&lattice, x + dx, y + dy));
                assert_eq!(
                    value3(&lattice, x, y, 1.25),
                    value3(&lattice, x + dx, y, 1.25 + dy)
                );
                assert_eq!(
                    gradient3(&lattice, x, y, 1.25),
                    gradient3(&lattice, x, y + dx, 1.25 + dy)
                );
                assert_eq!(
                    perlin3(&lattice, x, y, 1.25),
                    perlin3(&lattice, x + dy, y + dx, 1.25)
                );
                let (a, b) = (worley2(&lattice, x, y), worley2(&lattice, x + dx, y + dy));
                assert_eq!((a.f1, a.f2, a.feature_id), (b.f1, b.f2, b.feature_id));
                let (a, b) = (
                    worley3(&lattice, x, y, 0.5),
                    worley3(&lattice, x + dx, y, 0.5 + dy),
                );
                assert_eq!((a.f1, a.feature_id), (b.f1, b.feature_id));
            }
        }
    }
    assert_eq!(
        Lattice::periodic(KEY, 0),
        Err(CombinatorError::InvalidPeriod)
    );
    let lattice = Lattice::new(KEY).with_period(Some(8)).unwrap();
    assert_eq!(lattice.period(), Some(8));
    assert_eq!(lattice.octave(3).period(), Some(8));
    assert_eq!(lattice.with_period(None).unwrap(), Lattice::new(KEY));
}

#[test]
fn octaves_are_decorrelated() {
    let lattice = Lattice::new(KEY);
    let (first, second) = (lattice.octave(0), lattice.octave(1));
    assert_ne!(first.key(), second.key());
    let pairs: Vec<(f64, f64)> = positions(4096, 50.0)
        .map(|(x, y)| (gradient2(&first, x, y), gradient2(&second, x, y)))
        .collect();
    let r = correlation(&pairs);
    assert!(r.abs() < 0.05, "octave correlation {r}");

    // A plain sampler reuses one field; PerOctave hands each octave its key.
    let fractal = Fractal::new(2, 1.0, 1.0).unwrap();
    let same = |x: f64, y: f64| gradient2(&lattice, x, y);
    let keyed = PerOctave(|o, x, y| gradient2(&lattice.octave(o), x, y));
    let (x, y) = (3.3, -1.7);
    assert_eq!(fractal.fbm2(&same, x, y), gradient2(&lattice, x, y));
    let expected = (gradient2(&first, x, y) + gradient2(&second, x, y)) / 2.0;
    assert!((fractal.fbm2(&keyed, x, y) - expected).abs() < 1e-15);
    let keyed3 = PerOctave(|o, x, y, z| value3(&lattice.octave(o), x, y, z));
    let expected = (value3(&first, x, y, 0.5) + value3(&second, x, y, 0.5)) / 2.0;
    assert!((fractal.fbm3(&keyed3, x, y, 0.5) - expected).abs() < 1e-15);
}

#[test]
fn fractal_rotation_rotates_each_octave() {
    let quarter = core::f64::consts::FRAC_PI_2;
    let fractal = Fractal::new(2, 1.0, 1.0)
        .unwrap()
        .with_rotation(quarter)
        .unwrap();
    let [cos, sin] = fractal.rotation().unwrap();
    assert!((cos.abs() < 1e-15) && (sin - 1.0).abs() < 1e-15);
    // Octave 1 samples (x, y) rotated by 90 degrees: (-y, x).
    let probe = PerOctave(|o, x, _y| if o == 1 { x } else { 0.0 });
    let value = fractal.fbm2(&probe, 2.0, 5.0);
    assert!((value - (-5.0 / 2.0)).abs() < 1e-12, "{value}");
    let probe3 = PerOctave(|o, _x, y, z| if o == 1 { y + z } else { 0.0 });
    let value = fractal.fbm3(&probe3, 2.0, 5.0, 7.0);
    assert!((value - (2.0 + 7.0) / 2.0).abs() < 1e-12, "{value}");
    assert!(Fractal::new(2, 2.0, 0.5).unwrap().rotation().is_none());
    assert_eq!(
        Fractal::new(2, 2.0, 0.5).unwrap().with_rotation(f64::NAN),
        Err(CombinatorError::InvalidRotation)
    );
    assert!(!CombinatorError::InvalidRotation.to_string().is_empty());
    assert!(!CombinatorError::InvalidPeriod.to_string().is_empty());
}

#[test]
fn f32_variants_track_f64_within_tolerance() {
    let lattice = Lattice::new(KEY);
    let mut worst = [0.0_f64; 4];
    for (x, y) in positions(20_000, 1000.0) {
        let (xf, yf, zf) = (x as f32, y as f32, (x * 0.37) as f32);
        let (x, y, z) = (f64::from(xf), f64::from(yf), f64::from(zf));
        for (slot, error) in [
            f64::from(value2_f32(&lattice, xf, yf)) - value2(&lattice, x, y),
            f64::from(gradient2_f32(&lattice, xf, yf)) - gradient2(&lattice, x, y),
            f64::from(value3_f32(&lattice, xf, yf, zf)) - value3(&lattice, x, y, z),
            f64::from(gradient3_f32(&lattice, xf, yf, zf)) - gradient3(&lattice, x, y, z),
        ]
        .into_iter()
        .enumerate()
        {
            worst[slot] = worst[slot].max(error.abs());
        }
    }
    assert!(worst.iter().all(|w| *w < 2e-6), "{worst:?}");
}

#[test]
fn value_and_gradient_fields_are_bounded_and_vanish_on_the_lattice() {
    let lattice = Lattice::new(KEY);
    for (x, y) in positions(20_000, 300.0) {
        let v = value2(&lattice, x, y);
        assert!((-1.0..1.0).contains(&v));
        assert!(gradient2(&lattice, x, y).abs() <= 1.0 + 1e-12);
        assert!((-1.0..1.0).contains(&value3(&lattice, x, y, x - y)));
        assert!(gradient3(&lattice, x, y, x - y).abs() <= 1.2);
    }
    for i in -5..5 {
        let c = f64::from(i);
        assert_eq!(gradient2(&lattice, c, -c), 0.0);
        assert_eq!(gradient3(&lattice, c, 2.0 * c, -c), 0.0);
        assert_eq!(perlin2(&lattice, c, c), 0.0);
    }
    assert!(simplex3(&lattice, 0.3, 0.6, 0.9).abs() <= 1.0);
    assert!(simplex4(&lattice, 0.3, 0.6, 0.9, -4.2).abs() <= 1.0);
    let (feature, id) = worley3_feature(&lattice, -2, 7, 1);
    assert!((-2.0..-1.0).contains(&feature[0]) && (7.0..8.0).contains(&feature[1]));
    assert_eq!(
        worley3(&lattice, feature[0], feature[1], feature[2]).feature_id,
        id
    );
}

#[test]
fn hashed_worley_matches_a_brute_force_oracle() {
    let lattice = Lattice::new(KEY);
    for (x, y) in positions(2000, 1e4) {
        let sample = worley2(&lattice, x, y);
        let (cx, cy) = (x.floor() as i64, y.floor() as i64);
        let mut best = (f64::INFINITY, u64::MAX, f64::INFINITY);
        for dy in -3..=3 {
            for dx in -3..=3 {
                let (feature, id) = worley2_feature(&lattice, cx + dx, cy + dy);
                let d = (feature[0] - x).hypot(feature[1] - y);
                if d < best.0 || (d == best.0 && id < best.1) {
                    best = (d, id, best.0);
                } else if d < best.2 {
                    best.2 = d;
                }
            }
        }
        assert!((sample.f1 - best.0).abs() < 1e-9, "{x} {y}");
        assert!((sample.f2 - best.2).abs() < 1e-9, "{x} {y}");
        assert_eq!(sample.feature_id, best.1);
        let length = sample.nearest[0].hypot(sample.nearest[1]);
        assert!((length - sample.f1).abs() < 1e-9);
    }
}
