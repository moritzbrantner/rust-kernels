//! Point-pattern statistics on analytic configurations.

use hash_kernels::{cell_hash2, unit_f64};
use point_process_kernels::{
    Window, close_pairs, lattice_peak, nearest_neighbour_distances, nearest_neighbour_summary,
    pair_correlation, ripley_l,
};

fn square_lattice(n: usize, spacing: f64) -> Vec<[f64; 2]> {
    (0..n * n)
        .map(|i| {
            [
                ((i % n) as f64 + 0.5) * spacing,
                ((i / n) as f64 + 0.5) * spacing,
            ]
        })
        .collect()
}

fn poisson(count: i32, side: f64) -> Vec<[f64; 2]> {
    (0..count)
        .map(|i| {
            let h = cell_hash2(77, i, 0, 0);
            let x = unit_f64(u64::from(h[0]) << 32 | u64::from(h[1]));
            let y = unit_f64(u64::from(h[2]) << 32 | u64::from(h[3]));
            [x * side, y * side]
        })
        .collect()
}

#[test]
fn nearest_neighbours_of_a_lattice() {
    let lattice = square_lattice(20, 1.5);
    let d = nearest_neighbour_distances(&lattice);
    assert_eq!(d.len(), 400);
    assert!(d.iter().all(|v| (v - 1.5).abs() < 1e-12));
    let s = nearest_neighbour_summary(&lattice).unwrap();
    assert_eq!(s.count, 400);
    assert!((s.mean - 1.5).abs() < 1e-12 && s.cv.abs() < 1e-9);
    assert_eq!(close_pairs(&lattice, 1.5), 0);
    assert_eq!(close_pairs(&lattice, 1.5001), 2 * 20 * 19);
    assert_eq!(close_pairs(&lattice, 0.0), 0);

    assert!(nearest_neighbour_distances(&[[1.0, 1.0]]).is_empty());
    assert!(nearest_neighbour_summary(&[]).is_none());
    // Coincident points and a far outlier.
    let d = nearest_neighbour_distances(&[[0.0, 0.0], [0.0, 0.0], [100.0, 0.0]]);
    assert_eq!(d, vec![0.0, 0.0, 100.0]);
}

#[test]
fn poisson_patterns_measure_g_one_and_l_r() {
    let side = 50.0;
    let window = Window::new([0.0, 0.0], [side, side]);
    let p = poisson(4000, side);
    let g = pair_correlation(&p, &window, 5.0, 10).unwrap();
    for [r, value] in &g[1..] {
        assert!((value - 1.0).abs() < 0.1, "g({r}) = {value}");
    }
    let radii = [1.0, 2.0, 4.0, 8.0];
    let l = ripley_l(&p, &window, &radii).unwrap();
    for (r, value) in radii.iter().zip(&l) {
        assert!((value / r - 1.0).abs() < 0.05, "L({r}) = {value}");
    }
    // Noise-level periodogram maximum.
    let peak = lattice_peak(&p, &window, 64).unwrap();
    assert!(peak < 15.0, "{peak}");
}

#[test]
fn lattices_spike_in_the_periodogram() {
    let window = Window::new([0.0, 0.0], [32.0, 32.0]);
    let lattice = square_lattice(16, 2.0);
    let peak = lattice_peak(&lattice, &window, 64).unwrap();
    // Every point adds in phase at the lattice frequency: |DFT|²/n = n.
    assert!((peak - 256.0).abs() < 1e-6, "{peak}");
    let l = ripley_l(&lattice, &window, &[1.0]).unwrap();
    assert_eq!(l, vec![0.0]);
}

#[test]
fn invalid_statistics_inputs_are_rejected() {
    let window = Window::new([0.0, 0.0], [10.0, 10.0]);
    let p = poisson(50, 10.0);
    assert!(pair_correlation(&p, &window, 10.0, 4).is_err());
    assert!(pair_correlation(&p, &window, 2.0, 0).is_err());
    assert!(pair_correlation(&p[..1], &window, 2.0, 4).is_err());
    assert!(ripley_l(&p, &window, &[]).is_err());
    assert!(ripley_l(&p, &window, &[-1.0]).is_err());
    assert!(lattice_peak(&p, &window, 2).is_err());
    assert!(lattice_peak(&[], &window, 16).is_err());
    assert!(lattice_peak(&p, &Window::new([0.0, 0.0], [0.0, 0.0]), 16).is_err());
}
