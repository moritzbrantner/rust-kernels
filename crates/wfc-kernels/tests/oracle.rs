//! Differential check against exhaustive enumeration on small fixtures.
//!
//! `support::check_assignment` reads the caller's rule list directly and
//! `support::enumerate_solutions` tries every assignment; neither touches
//! the solver's propagation tables.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests are not production code; a panic is the intended failure report"
)]

mod support;

use std::collections::BTreeSet;

use hash_kernels::splitmix64;
use support::{check_assignment, enumerate_solutions, symmetric};
use wfc_kernels::{
    Adjacency, Direction, ExhaustedBy, FixedDomain, Limits, Tile, TileGrid, TiledProblem,
    WfcOutcome, solve,
};

const LIMITS: Limits = Limits {
    max_attempts: 64,
    max_propagation_steps: 1_000_000,
};

fn tiles(ids: &[u32]) -> Vec<Tile> {
    ids.iter().map(|&id| Tile { id, weight: 1 }).collect()
}

#[test]
fn checker_counts_known_solution_sets() {
    let colouring = |width, height, colours: &[u32]| {
        let pairs: Vec<(u32, u32)> = colours
            .iter()
            .flat_map(|&a| {
                colours
                    .iter()
                    .filter(move |&&b| a < b)
                    .map(move |&b| (a, b))
            })
            .collect();
        TiledProblem {
            width,
            height,
            tiles: tiles(colours),
            adjacency: symmetric(&pairs),
            fixed: vec![],
        }
    };
    // Proper k-colourings of the 4-cycle: (k-1)^4 + (k-1).
    assert_eq!(enumerate_solutions(&colouring(2, 2, &[1, 2])).len(), 2);
    assert_eq!(enumerate_solutions(&colouring(2, 2, &[1, 2, 3])).len(), 18);
    // Of a path on n vertices: k (k-1)^(n-1).
    assert_eq!(enumerate_solutions(&colouring(4, 1, &[1, 2, 3])).len(), 24);
    // A 2x3 grid is bipartite: exactly two 2-colourings.
    assert_eq!(enumerate_solutions(&colouring(3, 2, &[1, 2])).len(), 2);
}

#[test]
fn negative_control_rejects_a_mutated_valid_assignment() {
    const A: u32 = 10;
    const B: u32 = 20;
    let problem = TiledProblem {
        width: 2,
        height: 2,
        tiles: tiles(&[A, B]),
        adjacency: symmetric(&[(A, B)]),
        fixed: vec![FixedDomain {
            x: 0,
            y: 0,
            tiles: vec![A],
        }],
    };
    let report = solve(&problem, 0, LIMITS).unwrap();
    let WfcOutcome::Solved(grid) = report.outcome else {
        panic!("expected a solution");
    };
    check_assignment(&problem, &grid).unwrap();

    // Flip one non-pinned cell to the tile that clashes with its neighbours.
    let mut edge_violation = grid.clone();
    edge_violation.tiles[1] = A;
    let error = check_assignment(&problem, &edge_violation).unwrap_err();
    assert!(error.starts_with("edge (0,0)-(1,0)"), "{error}");

    // Flip the pinned cell: both its edges and its pin are now violated.
    let mut pin_violation = grid.clone();
    pin_violation.tiles = vec![B, A, A, B];
    let error = check_assignment(&problem, &pin_violation).unwrap_err();
    assert!(error.starts_with("pin (0,0)"), "{error}");

    let mut unknown = grid.clone();
    unknown.tiles[3] = 99;
    assert!(check_assignment(&problem, &unknown).is_err());

    let short = TileGrid {
        tiles: vec![A, B, B],
        ..grid
    };
    assert!(check_assignment(&problem, &short).is_err());
}

/// A random rule set, tile set and fixed domains for `index`.
fn generated(index: u64) -> TiledProblem {
    let mut state = splitmix64(index);
    let mut next = |bound: u64| {
        state = splitmix64(state);
        state % bound
    };
    let shapes = [(2, 2), (3, 2), (2, 3), (3, 3), (4, 2), (1, 4)];
    let (width, height) = shapes[next(shapes.len() as u64) as usize];
    let count = 2 + next(2) as u32;
    // Non-contiguous ids exercise the id-to-index mapping.
    let ids: Vec<u32> = (0..count).map(|i| 7 + 5 * i).collect();
    let density = 35 + next(50);
    let mut adjacency = Vec::new();
    for &from in &ids {
        for direction in Direction::ALL {
            for &to in &ids {
                if next(100) < density / 2 {
                    adjacency.push(Adjacency {
                        from,
                        direction,
                        to,
                    });
                }
            }
        }
    }
    let mut fixed = Vec::new();
    let mut used = BTreeSet::new();
    for _ in 0..next(3) {
        let (x, y) = (
            next(u64::from(width)) as u32,
            next(u64::from(height)) as u32,
        );
        if !used.insert((x, y)) {
            continue;
        }
        let mut domain: Vec<u32> = ids.iter().copied().filter(|_| next(2) == 0).collect();
        if domain.is_empty() {
            domain.push(ids[0]);
        }
        fixed.push(FixedDomain {
            x,
            y,
            tiles: domain,
        });
    }
    TiledProblem {
        width,
        height,
        tiles: ids
            .iter()
            .map(|&id| Tile {
                id,
                weight: 1 + next(4) as u32,
            })
            .collect(),
        adjacency,
        fixed,
    }
}

#[test]
fn solver_agrees_with_exhaustive_enumeration() {
    let mut satisfiable = 0;
    let mut unsatisfiable = 0;
    let mut proved = 0;
    let mut solved_runs = 0;
    let mut exhausted_unsat_runs = 0;
    for index in 0..400 {
        let problem = generated(index);
        let solutions: BTreeSet<Vec<u32>> = enumerate_solutions(&problem).into_iter().collect();
        if solutions.is_empty() {
            unsatisfiable += 1;
        } else {
            satisfiable += 1;
        }
        let mut proved_here = false;
        for seed in 0..4 {
            let report = solve(&problem, seed, LIMITS).unwrap();
            match &report.outcome {
                WfcOutcome::Solved(grid) => {
                    check_assignment(&problem, grid)
                        .unwrap_or_else(|e| panic!("fixture {index} seed {seed}: {e}"));
                    assert!(solutions.contains(&grid.tiles), "fixture {index}");
                    solved_runs += 1;
                }
                WfcOutcome::Contradiction { .. } => {
                    assert!(
                        solutions.is_empty(),
                        "fixture {index}: contradiction claimed for a satisfiable problem"
                    );
                    assert_eq!(report.stats.attempts, 0);
                    proved_here = true;
                }
                WfcOutcome::Exhausted(by) => {
                    assert_eq!(*by, ExhaustedBy::Attempts, "fixture {index}");
                    // On these tiny satisfiable grids 64 restarts always suffice;
                    // exhaustion is only expected where no solution exists.
                    assert!(
                        solutions.is_empty(),
                        "fixture {index} seed {seed}: satisfiable but exhausted"
                    );
                    exhausted_unsat_runs += 1;
                }
            }
            assert_eq!(solve(&problem, seed, LIMITS).unwrap(), report, "replay");
        }
        if proved_here {
            proved += 1;
        }
    }
    println!(
        "fixtures: {satisfiable} satisfiable, {unsatisfiable} unsatisfiable \
         ({proved} proved by propagation); solved runs {solved_runs}, \
         exhausted runs on unsatisfiable fixtures {exhausted_unsat_runs}"
    );
    assert!(satisfiable >= 100 && unsatisfiable >= 50);
    assert_eq!(solved_runs, 4 * satisfiable);
    assert!(
        proved > 0 && proved < unsatisfiable,
        "both failure kinds occur"
    );
}

#[test]
fn every_solution_of_an_ambiguous_fixture_is_reachable() {
    // 3-colouring of a 3x2 grid with one pinned corner.
    let problem = TiledProblem {
        width: 3,
        height: 2,
        tiles: tiles(&[1, 2, 3]),
        adjacency: symmetric(&[(1, 2), (2, 3), (1, 3)]),
        fixed: vec![FixedDomain {
            x: 0,
            y: 0,
            tiles: vec![1],
        }],
    };
    let solutions: BTreeSet<Vec<u32>> = enumerate_solutions(&problem).into_iter().collect();
    let found: BTreeSet<Vec<u32>> = (0..512)
        .map(
            |seed| match solve(&problem, seed, LIMITS).unwrap().outcome {
                WfcOutcome::Solved(grid) => grid.tiles,
                other => panic!("{other:?}"),
            },
        )
        .collect();
    assert_eq!(solutions.len(), 18);
    assert_eq!(found, solutions);
}

/// Property sweep over a second, disjoint range of generated fixtures and a
/// ladder of budgets, including tiny ones: a satisfiable problem is solved
/// with a valid grid or reported exhausted (never a contradiction); an
/// unsatisfiable one is never solved. Exhaustion by attempts on a
/// satisfiable fixture only happens with a tiny attempt budget.
#[test]
fn property_outcomes_respect_satisfiability_under_any_budget() {
    let budgets = [
        Limits {
            max_attempts: 1,
            max_propagation_steps: 0,
        },
        Limits {
            max_attempts: 1,
            max_propagation_steps: 3,
        },
        Limits {
            max_attempts: 1,
            max_propagation_steps: 40,
        },
        Limits {
            max_attempts: 2,
            max_propagation_steps: 1_000_000,
        },
        LIMITS,
    ];
    let mut fixtures = 0;
    let mut runs = 0;
    let mut tiny_exhausted = 0;
    for index in 10_000..10_600 {
        let problem = generated(index);
        let solutions: BTreeSet<Vec<u32>> = enumerate_solutions(&problem).into_iter().collect();
        fixtures += 1;
        for limits in budgets {
            for seed in [0, 1, 0xdead_beef] {
                runs += 1;
                let report = solve(&problem, seed, limits).unwrap();
                let s = report.stats;
                assert!(s.propagation_steps <= limits.max_propagation_steps);
                assert!(s.attempts <= limits.max_attempts);
                match &report.outcome {
                    WfcOutcome::Solved(grid) => {
                        assert!(!solutions.is_empty(), "fixture {index}: UNSAT solved");
                        check_assignment(&problem, grid).unwrap();
                        assert!(solutions.contains(&grid.tiles));
                    }
                    WfcOutcome::Contradiction { .. } => {
                        assert!(solutions.is_empty(), "fixture {index}: SAT contradiction");
                    }
                    WfcOutcome::Exhausted(by) => {
                        if !solutions.is_empty() {
                            tiny_exhausted += 1;
                            let tiny =
                                limits.max_propagation_steps <= 40 || limits.max_attempts <= 2;
                            assert!(tiny, "fixture {index} {limits:?}: SAT exhausted ({by:?})");
                        }
                    }
                }
            }
        }
    }
    println!(
        "property sweep: {fixtures} fixtures, {runs} runs, \
         {tiny_exhausted} satisfiable runs exhausted under tiny budgets"
    );
    assert!(tiny_exhausted > 0, "tiny budgets must actually bite");
}
