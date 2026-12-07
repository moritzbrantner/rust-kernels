//! Placement and point-pattern statistics on shader-lab#42's scene: a
//! square of the given side at 1 m spacing.

use divan::{Bencher, black_box};
use point_process_kernels::{
    ClusterProcess, DartThrowing, Window, jittered_grid, lattice_peak, matern_ii,
    nearest_neighbour_summary, pair_correlation, priority_dart_throwing, thomas,
};

fn main() {
    divan::main();
}

const SIDES: [f64; 2] = [16.0, 64.0];

fn window(side: f64) -> Window {
    Window::new([0.0, 0.0], [side, side])
}

#[divan::bench(args = SIDES)]
fn jittered(side: f64) -> usize {
    jittered_grid(black_box(11), window(side), 1.25, 0.45, |_| 1.0).map_or(0, |p| p.len())
}

#[divan::bench(args = SIDES)]
fn matern(side: f64) -> usize {
    matern_ii(black_box(11), window(side), 1.0, 1, |_| 1.0).map_or(0, |p| p.len())
}

#[divan::bench(args = SIDES)]
fn dart_throwing(side: f64) -> usize {
    priority_dart_throwing(black_box(11), window(side), &DartThrowing::new(1.0), |_| {
        1.0
    })
    .map_or(0, |o| o.points.len())
}

#[divan::bench(args = SIDES)]
fn thomas_clusters(side: f64) -> usize {
    let params = ClusterProcess {
        parent_spacing: 8.0,
        parent_probability: 0.6,
        max_children: 15,
        mean_children: 9.0,
        spread: 1.6,
        min_spacing: Some(0.6),
    };
    thomas(black_box(11), window(side), &params, |_| 1.0).map_or(0, |p| p.len())
}

fn scene() -> Vec<[f64; 2]> {
    priority_dart_throwing(11, window(64.0), &DartThrowing::new(1.0), |_| 1.0)
        .map(|o| o.points.iter().map(|p| p.position).collect())
        .unwrap_or_default()
}

#[divan::bench]
fn nearest_neighbours(bencher: Bencher) {
    let points = scene();
    bencher.bench(|| nearest_neighbour_summary(black_box(&points)));
}

#[divan::bench]
fn pair_correlation_4m(bencher: Bencher) {
    let points = scene();
    bencher.bench(|| pair_correlation(black_box(&points), &window(64.0), 4.0, 40));
}

#[divan::bench(args = [64, 256])]
fn periodogram_peak(bencher: Bencher, resolution: usize) {
    let points = scene();
    bencher.bench(|| lattice_peak(black_box(&points), &window(64.0), resolution));
}
