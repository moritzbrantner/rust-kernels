//! Hash-keyed lattice fields against the permutation-table Perlin baseline,
//! over 4096 scattered 2D points.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "benchmarks are not production code; a panic is the intended failure report"
)]

use divan::{Bencher, black_box, counter::ItemsCount};
use noise_kernels::{
    Fractal, Lattice, PerOctave, Permutation, gradient2, gradient2_f32, perlin2, simplex2, value2,
    value2_f32, worley2,
};

fn main() {
    divan::main();
}

const COUNT: usize = 4096;

fn points() -> Vec<[f64; 2]> {
    (0..COUNT as u64)
        .map(|value| {
            [
                ((value.wrapping_mul(73_856_093) & 0xffff) as f64 - 32_768.0) / 64.0,
                ((value.wrapping_mul(19_349_663) & 0xffff) as f64 - 32_768.0) / 64.0,
            ]
        })
        .collect()
}

fn run(bencher: Bencher, field: impl Fn(f64, f64) -> f64 + Sync) {
    let points = points();
    bencher.counter(ItemsCount::new(COUNT)).bench(|| {
        points
            .iter()
            .map(|p| field(black_box(p[0]), black_box(p[1])))
            .sum::<f64>()
    });
}

#[divan::bench]
fn perlin2_permutation(bencher: Bencher) {
    let permutation = Permutation::from_seed(7);
    run(bencher, |x, y| perlin2(&permutation, x, y));
}

#[divan::bench]
fn perlin2_lattice(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| perlin2(&lattice, x, y));
}

#[divan::bench]
fn simplex2_lattice(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| simplex2(&lattice, x, y));
}

#[divan::bench]
fn worley2_lattice(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| worley2(&lattice, x, y).f1);
}

#[divan::bench]
fn value2_f64(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| value2(&lattice, x, y));
}

#[divan::bench]
fn value2_f32_twin(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| {
        f64::from(value2_f32(&lattice, x as f32, y as f32))
    });
}

#[divan::bench]
fn gradient2_f64(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| gradient2(&lattice, x, y));
}

#[divan::bench]
fn gradient2_f32_twin(bencher: Bencher) {
    let lattice = Lattice::new(7);
    run(bencher, |x, y| {
        f64::from(gradient2_f32(&lattice, x as f32, y as f32))
    });
}

#[divan::bench]
fn fbm6_per_octave_keys(bencher: Bencher) {
    let lattice = Lattice::new(7);
    let octaves: Vec<Lattice> = (0..6).map(|o| lattice.octave(o)).collect();
    let fractal = Fractal::new(6, 2.0, 0.5)
        .unwrap()
        .with_rotation(0.6)
        .unwrap();
    let field = PerOctave(|o: u32, x: f64, y: f64| gradient2(&octaves[o as usize], x, y));
    run(bencher, |x, y| fractal.fbm2(&field, x, y));
}

#[divan::bench]
fn fbm6_shared_field(bencher: Bencher) {
    let lattice = Lattice::new(7);
    let fractal = Fractal::new(6, 2.0, 0.5).unwrap();
    run(bencher, |x, y| {
        fractal.fbm2(&|x, y| gradient2(&lattice, x, y), x, y)
    });
}
