//! Simple-tiled WFC at representative grid sizes. Wall-clock results are
//! informational; correctness and work bounds are asserted by the tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "benchmarks are not production code; a panic is the intended failure report"
)]

use divan::black_box;
use wfc_kernels::{Adjacency, Direction, FixedDomain, Limits, Tile, TiledProblem, solve};

fn main() {
    divan::main();
}

/// Square sides; 6 approximates the 6x5 consumer layout.
const SIDES: [u32; 4] = [6, 16, 32, 64];

const LIMITS: Limits = Limits {
    max_attempts: 64,
    max_propagation_steps: u64::MAX,
};

fn symmetric(pairs: &[(u32, u32)]) -> Vec<Adjacency> {
    let mut rules = Vec::new();
    for &(a, b) in pairs {
        for direction in Direction::ALL {
            rules.push(Adjacency {
                from: a,
                direction,
                to: b,
            });
            rules.push(Adjacency {
                from: b,
                direction,
                to: a,
            });
        }
    }
    rules
}

/// Three-colouring with one pinned corner: no restarts in practice.
fn colouring(side: u32) -> TiledProblem {
    TiledProblem {
        width: side,
        height: side,
        tiles: (1..=3).map(|id| Tile { id, weight: id }).collect(),
        adjacency: symmetric(&[(1, 2), (2, 3), (1, 3)]),
        fixed: vec![FixedDomain {
            x: 0,
            y: 0,
            tiles: vec![1],
        }],
    }
}

/// Eight levels whose neighbours differ by at most one level, pinned low and
/// high at opposite corners: longer propagation chains, more tiles per cell.
fn levels(side: u32) -> TiledProblem {
    let mut pairs: Vec<(u32, u32)> = (0..8).map(|i| (i, i)).collect();
    pairs.extend((0..7).map(|i| (i, i + 1)));
    TiledProblem {
        width: side,
        height: side,
        tiles: (0..8)
            .map(|id| Tile {
                id,
                weight: 1 + id % 3,
            })
            .collect(),
        adjacency: symmetric(&pairs),
        fixed: vec![
            FixedDomain {
                x: 0,
                y: 0,
                tiles: vec![0],
            },
            FixedDomain {
                x: side - 1,
                y: side - 1,
                tiles: vec![7],
            },
        ],
    }
}

#[divan::bench(args = SIDES)]
fn colouring_solve(bencher: divan::Bencher, side: u32) {
    let problem = colouring(side);
    assert!(matches!(
        solve(&problem, 1, LIMITS).unwrap().outcome,
        wfc_kernels::WfcOutcome::Solved(_)
    ));
    bencher.bench_local(|| solve(black_box(&problem), black_box(1), LIMITS));
}

#[divan::bench(args = SIDES)]
fn levels_solve(bencher: divan::Bencher, side: u32) {
    let problem = levels(side);
    assert!(matches!(
        solve(&problem, 1, LIMITS).unwrap().outcome,
        wfc_kernels::WfcOutcome::Solved(_)
    ));
    bencher.bench_local(|| solve(black_box(&problem), black_box(1), LIMITS));
}
