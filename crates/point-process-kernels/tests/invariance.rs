//! Chunk-order and chunk-size invariance, seams, nested LOD and density.

#![allow(clippy::unwrap_used, reason = "test fixtures and assertions")]

use hash_kernels::splitmix64;
use point_process_kernels::{
    ClusterProcess, DartThrowing, Point, PointProcessError, Window, close_pairs, jittered_grid,
    lod_subset, matern_cluster, matern_ii, priority_dart_throwing, thomas,
};

type Process = fn(Window) -> Vec<Point>;

/// A smooth, position-only density with an exclusion mask, as consumers use.
fn density(p: [f64; 2]) -> f64 {
    if (p[0] - 5.0).abs() < 2.0 && p[1] > 10.0 {
        0.0
    } else {
        0.55 + 0.45 * (p[0] * 0.05).fract()
    }
}

const KEY: u64 = 0x5eed_0000_0000_0251;

fn clusters(min_spacing: Option<f64>) -> ClusterProcess {
    ClusterProcess {
        parent_spacing: 6.0,
        parent_probability: 0.7,
        max_children: 12,
        mean_children: 6.0,
        spread: 1.2,
        min_spacing,
    }
}

fn processes() -> Vec<(&'static str, Process, f64)> {
    vec![
        (
            "jittered grid",
            |w| jittered_grid(KEY, w, 1.25, 0.45, density).unwrap(),
            0.0,
        ),
        (
            "matern ii",
            |w| matern_ii(KEY, w, 1.0, 2, density).unwrap(),
            1.0,
        ),
        (
            "dart throwing",
            |w| {
                priority_dart_throwing(KEY, w, &DartThrowing::new(1.0), density)
                    .unwrap()
                    .points
            },
            1.0,
        ),
        (
            "thomas",
            |w| thomas(KEY, w, &clusters(Some(0.5)), density).unwrap(),
            0.5,
        ),
        (
            "matern cluster",
            |w| matern_cluster(KEY, w, &clusters(None), density).unwrap(),
            0.0,
        ),
    ]
}

/// Chunks of `size` tiling `[origin, origin + 48)²` in a shuffled order.
fn chunked(process: Process, origin: [f64; 2], size: f64, order_seed: u64) -> Vec<Point> {
    let n = (48.0 / size) as u64;
    let mut order: Vec<u64> = (0..n * n).collect();
    for i in (1..order.len()).rev() {
        let j = (splitmix64(order_seed + i as u64) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut points = Vec::new();
    for o in order {
        let (cx, cy) = ((o % n) as f64, (o / n) as f64);
        let min = [origin[0] + cx * size, origin[1] + cy * size];
        points.extend(process(Window::new(min, [min[0] + size, min[1] + size])));
    }
    points.sort_by_key(|p| p.id);
    points
}

#[test]
fn chunks_in_any_order_and_size_are_bit_identical_to_the_whole() {
    for origin in [[0.0, 0.0], [-20.25, 13.5]] {
        let whole_window = Window::new(origin, [origin[0] + 48.0, origin[1] + 48.0]);
        for (name, process, _) in processes() {
            let whole = process(whole_window);
            assert!(whole.len() > 50, "{name}: {} points", whole.len());
            for (size, seed) in [(8.0, 1), (12.0, 2), (16.0, 3), (24.0, 4)] {
                let pieced = chunked(process, origin, size, seed);
                assert!(
                    pieced == whole,
                    "{name}: {size} m chunks differ ({} vs {})",
                    pieced.len(),
                    whole.len()
                );
            }
        }
    }
}

#[test]
fn hard_core_processes_have_no_violations_across_seams() {
    for (name, process, radius) in processes() {
        if radius == 0.0 {
            continue;
        }
        let pieced = chunked(process, [0.0, 0.0], 8.0, 9);
        let positions: Vec<[f64; 2]> = pieced.iter().map(|p| p.position).collect();
        assert_eq!(close_pairs(&positions, radius), 0, "{name}");
    }
}

#[test]
fn lod_subsets_are_nested_and_window_independent() {
    let window = Window::new([0.0, 0.0], [48.0, 48.0]);
    let all = priority_dart_throwing(KEY, window, &DartThrowing::new(1.0), density)
        .unwrap()
        .points;
    let mut previous = all.clone();
    for fraction in [1.0, 0.5, 0.25, 0.1, 0.0] {
        let subset = lod_subset(&all, fraction);
        assert!(subset.iter().all(|p| previous.contains(p)), "{fraction}");
        let expected = fraction * all.len() as f64;
        assert!(
            (subset.len() as f64 - expected).abs() <= 4.0 * expected.sqrt() + 1.0,
            "{fraction}: {} of {}",
            subset.len(),
            all.len()
        );
        let pieced = lod_subset(
            &chunked(
                |w| {
                    priority_dart_throwing(KEY, w, &DartThrowing::new(1.0), density)
                        .unwrap()
                        .points
                },
                [0.0, 0.0],
                16.0,
                5,
            ),
            fraction,
        );
        assert_eq!(pieced, subset);
        previous = subset;
    }
}

#[test]
fn density_thins_and_masks() {
    let window = Window::new([0.0, 0.0], [40.0, 40.0]);
    let full = jittered_grid(KEY, window, 1.0, 0.5, |_| 1.0).unwrap();
    assert_eq!(full.len(), 1600);
    let half = jittered_grid(KEY, window, 1.0, 0.5, |_| 0.5).unwrap();
    assert!((half.len() as f64 - 800.0).abs() < 80.0, "{}", half.len());
    assert!(half.iter().all(|p| full.contains(p)));
    let none = jittered_grid(KEY, window, 1.0, 0.5, |_| f64::NAN).unwrap();
    assert!(none.is_empty());

    let masked = priority_dart_throwing(KEY, window, &DartThrowing::new(1.0), density).unwrap();
    assert!(masked.points.iter().all(|p| density(p.position) > 0.0));
    let matern = matern_cluster(KEY, window, &clusters(None), |p| f64::from(p[0] < 20.0)).unwrap();
    assert!(!matern.is_empty() && matern.iter().all(|p| p.position[0] < 20.0));
}

#[test]
fn ids_are_stable_and_unique() {
    let a = priority_dart_throwing(
        KEY,
        Window::new([0.0, 0.0], [32.0, 32.0]),
        &DartThrowing::new(1.0),
        |_| 1.0,
    )
    .unwrap()
    .points;
    let b = priority_dart_throwing(
        KEY,
        Window::new([8.0, 8.0], [24.0, 24.0]),
        &DartThrowing::new(1.0),
        |_| 1.0,
    )
    .unwrap()
    .points;
    assert!(b.iter().all(|p| a.contains(p)));
    let mut ids: Vec<_> = a.iter().map(|p| p.id).collect();
    ids.dedup();
    assert_eq!(ids.len(), a.len());
    let other = priority_dart_throwing(
        KEY + 1,
        Window::new([0.0, 0.0], [32.0, 32.0]),
        &DartThrowing::new(1.0),
        |_| 1.0,
    )
    .unwrap()
    .points;
    assert_ne!(a, other);
}

#[test]
fn invalid_inputs_are_rejected() {
    let window = Window::new([0.0, 0.0], [10.0, 10.0]);
    let all = |_: [f64; 2]| 1.0;
    assert_eq!(
        jittered_grid(KEY, Window::new([0.0, 0.0], [0.0, 1.0]), 1.0, 0.4, all),
        Err(PointProcessError::InvalidWindow)
    );
    assert_eq!(
        jittered_grid(KEY, Window::new([f64::NAN, 0.0], [1.0, 1.0]), 1.0, 0.4, all),
        Err(PointProcessError::InvalidWindow)
    );
    assert_eq!(
        jittered_grid(KEY, window, 1.0, 0.6, all),
        Err(PointProcessError::InvalidParameter("jitter"))
    );
    assert_eq!(
        jittered_grid(KEY, window, 0.0, 0.4, all),
        Err(PointProcessError::InvalidParameter("spacing"))
    );
    assert_eq!(
        matern_ii(KEY, window, 1.0, 0, all),
        Err(PointProcessError::InvalidParameter("candidates_per_cell"))
    );
    assert_eq!(
        matern_ii(KEY, window, -1.0, 1, all),
        Err(PointProcessError::InvalidParameter("radius"))
    );
    let mut params = DartThrowing::new(1.0);
    params.rounds = 0;
    assert_eq!(
        priority_dart_throwing(KEY, window, &params, all),
        Err(PointProcessError::InvalidParameter("rounds"))
    );
    assert_eq!(
        priority_dart_throwing(
            KEY,
            Window::new([0.0, 0.0], [1e6, 1e6]),
            &DartThrowing::new(1.0),
            all
        ),
        Err(PointProcessError::TooLarge)
    );
    assert_eq!(
        jittered_grid(KEY, Window::new([0.0, 0.0], [1e12, 1.0]), 1e-3, 0.4, all),
        Err(PointProcessError::TooLarge)
    );
    for (bad, name) in [
        (
            ClusterProcess {
                parent_spacing: 0.0,
                ..clusters(None)
            },
            "parent_spacing",
        ),
        (
            ClusterProcess {
                parent_probability: 1.5,
                ..clusters(None)
            },
            "parent_probability",
        ),
        (
            ClusterProcess {
                max_children: 0,
                ..clusters(None)
            },
            "max_children",
        ),
        (
            ClusterProcess {
                mean_children: 13.0,
                ..clusters(None)
            },
            "mean_children",
        ),
        (
            ClusterProcess {
                spread: -1.0,
                ..clusters(None)
            },
            "spread",
        ),
        (
            ClusterProcess {
                min_spacing: Some(0.0),
                ..clusters(None)
            },
            "min_spacing",
        ),
    ] {
        assert_eq!(
            thomas(KEY, window, &bad, all),
            Err(PointProcessError::InvalidParameter(name))
        );
    }
    assert!(!PointProcessError::TooLarge.to_string().is_empty());
    assert!(!PointProcessError::InvalidWindow.to_string().is_empty());
    assert!(
        PointProcessError::InvalidParameter("x")
            .to_string()
            .contains('x')
    );
}
