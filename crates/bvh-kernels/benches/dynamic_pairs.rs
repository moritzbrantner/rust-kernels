#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "benchmarks are not production code; a panic is the intended failure report"
)]

use bvh_kernels::{DynamicAabbTree, StaticBvhBroadPhase};
use divan::{Bencher, black_box};
use spatial_kernels::{
    Aabb, Axis3, Body, BroadPhase, NaiveBroadPhase, SweepAndPruneBroadPhase, UniformGridBroadPhase,
};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    if std::env::args().any(|arg| arg == "--audit-probe") {
        probe();
    } else {
        divan::main();
    }
}

fn clustered_scene(n: usize) -> Vec<Body> {
    (0..n)
        .map(|id| {
            let cluster = id % 8;
            let local = id / 8;
            let base = [
                if cluster & 1 == 0 { -40.0 } else { 40.0 },
                if cluster & 2 == 0 { -40.0 } else { 40.0 },
                if cluster & 4 == 0 { -40.0 } else { 40.0 },
            ];
            let center = [
                base[0] + (local % 8) as f32 * 0.8,
                base[1] + ((local / 8) % 8) as f32 * 0.8,
                base[2] + (local / 64) as f32 * 0.8,
            ];
            Body::new(id as u32, Aabb::from_center_half_extents(center, [0.5; 3]))
        })
        .collect()
}

fn retained_tree(bodies: &[Body]) -> DynamicAabbTree {
    let mut tree = DynamicAabbTree::new(1.25);
    for body in bodies {
        tree.insert(*body);
    }
    tree
}

#[divan::bench(args = [256, 1024, 3000])]
fn retained_pair_query(bencher: Bencher, n: usize) {
    let bodies = clustered_scene(n);
    let expected = NaiveBroadPhase.detect(&bodies).pairs;
    let tree = retained_tree(&bodies);
    assert_eq!(tree.overlapping_pairs_result().pairs, expected);
    bencher.bench_local(|| black_box(tree.overlapping_pairs_result()));
}

/// Every body leaves its fat bounds, so each update removes and reinserts its leaf.
#[divan::bench(args = [256, 2048])]
fn reinserting_updates(bencher: Bencher, n: usize) {
    let bodies = clustered_scene(n);
    let moved: Vec<_> = clustered_scene(n)
        .into_iter()
        .rev()
        .zip(&bodies)
        .map(|(far, body)| Body::new(body.id, far.aabb))
        .collect();
    let mut tree = DynamicAabbTree::new(0.1);
    for body in &bodies {
        tree.insert(*body);
    }
    bencher.bench_local(|| {
        for body in moved.iter().chain(&bodies) {
            tree.update(black_box(*body));
        }
    });
}

#[divan::bench(args = [256, 2048])]
fn rebuild(bencher: Bencher, n: usize) {
    let mut tree = retained_tree(&clustered_scene(n));
    bencher.bench_local(|| tree.rebuild());
}

fn snapshot(bencher: Bencher, n: usize, phase: impl BroadPhase) {
    let bodies = clustered_scene(n);
    assert_eq!(
        phase.detect(&bodies).pairs,
        NaiveBroadPhase.detect(&bodies).pairs
    );
    bencher.bench_local(|| black_box(phase.detect(black_box(&bodies))));
}

#[divan::bench(args = [256, 1024, 3000])]
fn static_bvh(bencher: Bencher, n: usize) {
    snapshot(bencher, n, StaticBvhBroadPhase);
}

#[divan::bench(args = [256, 1024, 3000])]
fn uniform_grid(bencher: Bencher, n: usize) {
    snapshot(bencher, n, UniformGridBroadPhase::new(1.0));
}

#[divan::bench(args = [256, 1024, 3000])]
fn sweep_and_prune(bencher: Bencher, n: usize) {
    snapshot(bencher, n, SweepAndPruneBroadPhase::new(Axis3::X));
}

fn probe() {
    for n in [256, 1024, 3000] {
        let bodies = clustered_scene(n);
        let naive = NaiveBroadPhase.detect(&bodies);
        let tree = retained_tree(&bodies);
        let result = tree.overlapping_pairs_result();
        assert_eq!(result.pairs, naive.pairs);
        println!(
            "AUDIT\tdynamic_clustered_{n}\tpairs\t{}",
            result.pairs.len()
        );
        println!(
            "AUDIT\tdynamic_clustered_{n}\taabb_tests\t{}",
            result.stats.aabb_tests
        );
        println!("AUDIT\tdynamic_clustered_{n}\tnodes\t{}", tree.node_count());
        println!("AUDIT\tdynamic_clustered_{n}\theight\t{}", tree.height());
    }
}
