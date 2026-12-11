//! Seed sweeps: replay identity, variety, input-order independence and work
//! bounds on nontrivial fixtures.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests are not production code; a panic is the intended failure report"
)]

mod support;

use std::collections::BTreeSet;

use support::{check_assignment, symmetric};
use wfc_kernels::{
    Adjacency, Direction, ExhaustedBy, FixedDomain, Limits, Tile, TiledProblem, WfcOutcome,
    WfcReport, solve,
};

const LIMITS: Limits = Limits {
    max_attempts: 16,
    max_propagation_steps: 1_000_000,
};
const SEEDS: std::ops::Range<u64> = 0..16;

/// Four ordered levels; neighbours differ by at most one level. Level 3 may
/// only sit below (larger `y`) or beside level 2, never above it: an
/// asymmetric vertical rule.
fn terraces(width: u32, height: u32) -> TiledProblem {
    let mut adjacency = symmetric(&[(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2)]);
    for direction in [Direction::XPos, Direction::XNeg] {
        adjacency.push(Adjacency {
            from: 2,
            direction,
            to: 3,
        });
        adjacency.push(Adjacency {
            from: 3,
            direction,
            to: 2,
        });
    }
    adjacency.push(Adjacency {
        from: 2,
        direction: Direction::YPos,
        to: 3,
    });
    TiledProblem {
        width,
        height,
        tiles: vec![
            Tile { id: 0, weight: 4 },
            Tile { id: 1, weight: 2 },
            Tile { id: 2, weight: 3 },
            Tile { id: 3, weight: 1 },
        ],
        adjacency,
        fixed: vec![
            FixedDomain {
                x: 0,
                y: 0,
                tiles: vec![0],
            },
            FixedDomain {
                x: width - 1,
                y: height - 1,
                tiles: vec![3],
            },
        ],
    }
}

fn colouring(width: u32, height: u32) -> TiledProblem {
    TiledProblem {
        width,
        height,
        tiles: vec![
            Tile { id: 1, weight: 1 },
            Tile { id: 2, weight: 2 },
            Tile { id: 3, weight: 3 },
        ],
        adjacency: symmetric(&[(1, 2), (2, 3), (1, 3)]),
        fixed: vec![FixedDomain {
            x: 0,
            y: 0,
            tiles: vec![1],
        }],
    }
}

fn sweep(name: &str, problem: &TiledProblem) -> Vec<WfcReport> {
    let mut reports = Vec::new();
    let mut grids = BTreeSet::new();
    for seed in SEEDS {
        let report = solve(problem, seed, LIMITS).unwrap();
        assert_eq!(solve(problem, seed, LIMITS).unwrap(), report, "replay");
        let WfcOutcome::Solved(grid) = &report.outcome else {
            panic!("{name} seed {seed}: {:?}", report.outcome);
        };
        check_assignment(problem, grid).unwrap();
        grids.insert(grid.tiles.clone());
        let s = report.stats;
        assert!(s.attempts >= 1 && s.attempts <= LIMITS.max_attempts);
        assert_eq!(s.failed_attempts, s.attempts - 1);
        assert!(s.propagation_steps <= LIMITS.max_propagation_steps);
        let cells = u64::from(problem.width * problem.height);
        assert!(s.observations <= cells * u64::from(s.attempts));
        println!(
            "{name} seed {seed:2}: attempts {} failed {} observations {} \
             propagation_steps {} removals {}",
            s.attempts, s.failed_attempts, s.observations, s.propagation_steps, s.removals
        );
        reports.push(report);
    }
    println!("{name}: {} distinct grids over 16 seeds", grids.len());
    assert!(grids.len() >= 2, "{name}: seeds must reach different grids");
    reports
}

#[test]
fn terraces_sweep_is_replayable_and_varied() {
    sweep("terraces 12x10", &terraces(12, 10));
    sweep("terraces 6x5", &terraces(6, 5));
}

#[test]
fn colouring_sweep_is_replayable_and_varied() {
    sweep("colouring 6x5", &colouring(6, 5));
    sweep("colouring 16x16", &colouring(16, 16));
}

/// Sparse asymmetric rules on which greedy observation often dead-ends, so
/// solving needs restarts (found by a search over generated rule sets).
fn restart_prone() -> TiledProblem {
    use Direction::{XNeg, XPos, YNeg, YPos};
    let rules = [
        (0, XPos, 2),
        (0, XNeg, 2),
        (0, YPos, 2),
        (0, YNeg, 2),
        (1, XPos, 0),
        (1, YNeg, 0),
        (1, YNeg, 1),
        (1, YNeg, 2),
        (2, XPos, 0),
        (2, XPos, 1),
        (2, XNeg, 2),
        (2, YPos, 0),
    ];
    TiledProblem {
        width: 8,
        height: 8,
        tiles: (0..3).map(|id| Tile { id, weight: 1 }).collect(),
        adjacency: rules
            .iter()
            .map(|&(from, direction, to)| Adjacency {
                from,
                direction,
                to,
            })
            .collect(),
        fixed: vec![],
    }
}

#[test]
fn restarts_recover_from_failed_branches_deterministically() {
    let reports = sweep("restart-prone 8x8", &restart_prone());
    let restarted = reports
        .iter()
        .filter(|r| r.stats.failed_attempts > 0)
        .count();
    println!("restart-prone 8x8: {restarted} of 16 seeds needed a restart");
    assert!(restarted >= 4, "{restarted}");
    // A single attempt is not enough for those seeds, and says so.
    let single = Limits {
        max_attempts: 1,
        ..LIMITS
    };
    for (seed, report) in SEEDS.zip(&reports) {
        let first = solve(&restart_prone(), seed, single).unwrap();
        if report.stats.failed_attempts > 0 {
            assert_eq!(first.outcome, WfcOutcome::Exhausted(ExhaustedBy::Attempts));
        } else {
            assert_eq!(first, *report);
        }
    }
}

#[test]
fn seed_zero_output_is_pinned() {
    // Guards the documented seed semantics (stream_key per attempt,
    // SplitMix64 draws, multiply-shift weighted choice, MRV lowest index).
    let report = solve(&colouring(6, 5), 0, LIMITS).unwrap();
    let WfcOutcome::Solved(grid) = report.outcome else {
        panic!("{:?}", report.outcome);
    };
    let rows: Vec<String> = grid
        .tiles
        .chunks(6)
        .map(|row| row.iter().map(u32::to_string).collect())
        .collect();
    assert_eq!(rows, GOLDEN_SEED_ZERO, "{rows:?}");
}

const GOLDEN_SEED_ZERO: [&str; 5] = ["123131", "312323", "231232", "323123", "231312"];

fn permuted(problem: &TiledProblem) -> TiledProblem {
    let mut shuffled = problem.clone();
    shuffled.tiles.reverse();
    shuffled.adjacency.reverse();
    shuffled.adjacency.rotate_left(3);
    // Repeating a rule and re-spelling another in the opposite direction
    // describe the same relation.
    let first = shuffled.adjacency[0];
    shuffled.adjacency.push(first);
    shuffled.adjacency.push(Adjacency {
        from: first.to,
        direction: first.direction.opposite(),
        to: first.from,
    });
    shuffled.fixed.reverse();
    for fixed in &mut shuffled.fixed {
        fixed.tiles.reverse();
        let first = fixed.tiles[0];
        fixed.tiles.push(first);
    }
    shuffled
}

#[test]
fn input_order_does_not_change_the_result() {
    for problem in [terraces(12, 10), colouring(6, 5)] {
        let shuffled = permuted(&problem);
        assert_ne!(shuffled, problem);
        for seed in SEEDS {
            assert_eq!(
                solve(&problem, seed, LIMITS).unwrap(),
                solve(&shuffled, seed, LIMITS).unwrap()
            );
        }
    }
}

#[test]
fn failures_replay_identically() {
    // Only "2 above 3" is listed, so pinning 3 directly above 2 is a proved
    // contradiction.
    let mut contradiction = terraces(4, 4);
    contradiction.fixed = vec![
        FixedDomain {
            x: 1,
            y: 1,
            tiles: vec![3],
        },
        FixedDomain {
            x: 1,
            y: 2,
            tiles: vec![2],
        },
    ];
    let mut outcomes = BTreeSet::new();
    for seed in SEEDS {
        let report = solve(&contradiction, seed, LIMITS).unwrap();
        assert!(matches!(report.outcome, WfcOutcome::Contradiction { .. }));
        assert_eq!(solve(&contradiction, seed, LIMITS).unwrap(), report);
        outcomes.insert(format!("{report:?}"));
    }
    assert_eq!(outcomes.len(), 1, "a proof does not depend on the seed");

    let tight = Limits {
        max_attempts: 16,
        max_propagation_steps: 40,
    };
    for seed in SEEDS {
        let report = solve(&terraces(12, 10), seed, tight).unwrap();
        assert_eq!(
            report.outcome,
            WfcOutcome::Exhausted(ExhaustedBy::PropagationSteps)
        );
        assert_eq!(report.stats.propagation_steps, 40);
        assert_eq!(solve(&terraces(12, 10), seed, tight).unwrap(), report);
    }
}
