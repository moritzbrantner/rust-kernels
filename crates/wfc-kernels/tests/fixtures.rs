//! Hand-checked fixtures: implied grids, pins, asymmetric rules, boundaries,
//! malformed input and work bounds.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests are not production code; a panic is the intended failure report"
)]

mod support;

use support::{check_assignment, symmetric};
use wfc_kernels::{
    Adjacency, Direction, ExhaustedBy, FixedDomain, Limits, Tile, TileGrid, TiledProblem,
    WfcInputError, WfcOutcome, solve,
};

const A: u32 = 10;
const B: u32 = 20;
const GENEROUS: Limits = Limits {
    max_attempts: 32,
    max_propagation_steps: 1_000_000,
};

fn tiles(ids: &[u32]) -> Vec<Tile> {
    ids.iter().map(|&id| Tile { id, weight: 1 }).collect()
}

fn pin(x: u32, y: u32, tiles: &[u32]) -> FixedDomain {
    FixedDomain {
        x,
        y,
        tiles: tiles.to_vec(),
    }
}

fn rule(from: u32, direction: Direction, to: u32) -> Adjacency {
    Adjacency {
        from,
        direction,
        to,
    }
}

fn checkerboard(fixed: Vec<FixedDomain>) -> TiledProblem {
    TiledProblem {
        width: 2,
        height: 2,
        tiles: tiles(&[A, B]),
        adjacency: symmetric(&[(A, B)]),
        fixed,
    }
}

fn solved(outcome: &WfcOutcome) -> &TileGrid {
    match outcome {
        WfcOutcome::Solved(grid) => grid,
        other => panic!("expected a solved grid, got {other:?}"),
    }
}

#[test]
fn pinned_corner_implies_the_unique_checkerboard() {
    for (x, y, expected) in [
        (0, 0, [A, B, B, A]),
        (1, 0, [B, A, A, B]),
        (0, 1, [B, A, A, B]),
        (1, 1, [A, B, B, A]),
    ] {
        let problem = checkerboard(vec![pin(x, y, &[A])]);
        for seed in 0..8 {
            let report = solve(&problem, seed, GENEROUS).unwrap();
            let grid = solved(&report.outcome);
            assert_eq!(grid.tiles, expected, "pin ({x},{y}) seed {seed}");
            check_assignment(&problem, grid).unwrap();
            // Propagation alone resolves the grid: no random choice is made.
            assert_eq!(report.stats.observations, 0);
            assert_eq!(report.stats.attempts, 1);
            assert_eq!(report.stats.removals, 3);
        }
    }
}

#[test]
fn adjacent_pinned_a_tiles_are_a_proved_contradiction() {
    for (second, expected_cells) in [((1, 0), [(0, 0), (1, 0)]), ((0, 1), [(0, 0), (0, 1)])] {
        let problem = checkerboard(vec![pin(0, 0, &[A]), pin(second.0, second.1, &[A])]);
        let report = solve(&problem, 7, GENEROUS).unwrap();
        match report.outcome {
            WfcOutcome::Contradiction { x, y } => assert!(expected_cells.contains(&(x, y))),
            other => panic!("pins must not be overridden: {other:?}"),
        }
        assert_eq!(report.stats.attempts, 0, "proof precedes any random choice");
        assert_eq!(report.stats.observations, 0);
        assert_eq!(solve(&problem, 7, GENEROUS).unwrap(), report);
        assert_eq!(
            solve(&problem, 8, GENEROUS).unwrap().outcome,
            report.outcome
        );
    }
}

#[test]
fn asymmetric_directional_rules_are_not_mirrored() {
    const L: u32 = 1;
    const R: u32 = 2;
    // L may sit left of R; R may never sit left of L, nor either beside itself.
    let row = |width: u32, adjacency: Vec<Adjacency>, fixed| TiledProblem {
        width,
        height: 1,
        tiles: tiles(&[L, R]),
        adjacency,
        fixed,
    };
    let forward = vec![rule(L, Direction::XPos, R)];
    let backward = vec![rule(R, Direction::XNeg, L)];

    for adjacency in [forward.clone(), backward.clone()] {
        let report = solve(&row(2, adjacency.clone(), vec![]), 3, GENEROUS).unwrap();
        assert_eq!(solved(&report.outcome).tiles, [L, R]);

        let reversed = solve(
            &row(2, adjacency.clone(), vec![pin(0, 0, &[R])]),
            3,
            GENEROUS,
        );
        assert!(matches!(
            reversed.unwrap().outcome,
            WfcOutcome::Contradiction { .. }
        ));

        // The middle of three cells would need to be both R and L.
        let three = solve(&row(3, adjacency, vec![]), 3, GENEROUS).unwrap();
        assert!(matches!(three.outcome, WfcOutcome::Contradiction { .. }));
        assert_eq!(three.stats.attempts, 0);
    }
    // Both spellings of the same edge rule describe the same problem.
    for seed in 0..4 {
        assert_eq!(
            solve(&row(2, forward.clone(), vec![]), seed, GENEROUS),
            solve(&row(2, backward.clone(), vec![]), seed, GENEROUS)
        );
    }

    // A vertical-only asymmetric rule: U above D, nothing side by side.
    let column = TiledProblem {
        width: 1,
        height: 2,
        tiles: tiles(&[L, R]),
        adjacency: vec![rule(L, Direction::YPos, R)],
        fixed: vec![],
    };
    let report = solve(&column, 0, GENEROUS).unwrap();
    assert_eq!(solved(&report.outcome).tiles, [L, R]);
    let flat = TiledProblem {
        width: 2,
        height: 1,
        ..column
    };
    assert!(matches!(
        solve(&flat, 0, GENEROUS).unwrap().outcome,
        WfcOutcome::Contradiction { .. }
    ));
}

#[test]
fn boundary_restricted_cell_propagates_inward() {
    // A staircase: tile i may only have tile i + 1 to its right. The grid
    // boundary imposes nothing, so tile 3 may end a row and tile 0 start one.
    let staircase: Vec<Adjacency> = (0..3).map(|i| rule(i, Direction::XPos, i + 1)).collect();
    let mut problem = TiledProblem {
        width: 4,
        height: 1,
        tiles: tiles(&[0, 1, 2, 3]),
        adjacency: staircase,
        fixed: vec![],
    };
    // Unpinned, the only length-4 staircase is already implied.
    let free = solve(&problem, 0, GENEROUS).unwrap();
    assert_eq!(solved(&free.outcome).tiles, [0, 1, 2, 3]);
    assert_eq!(free.stats.observations, 0);

    problem.width = 3;
    // Restrict the right boundary cell; the rest follows by propagation.
    problem.fixed = vec![pin(2, 0, &[2])];
    let report = solve(&problem, 0, GENEROUS).unwrap();
    let grid = solved(&report.outcome);
    assert_eq!(grid.tiles, [0, 1, 2]);
    check_assignment(&problem, grid).unwrap();
    assert_eq!(report.stats.observations, 0);

    // Without the pin both [0,1,2] and [1,2,3] are valid and seeds pick both.
    problem.fixed.clear();
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..16 {
        let report = solve(&problem, seed, GENEROUS).unwrap();
        let grid = solved(&report.outcome);
        check_assignment(&problem, grid).unwrap();
        seen.insert(grid.tiles.clone());
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        [vec![0, 1, 2], vec![1, 2, 3]]
    );

    // A boundary domain with a tile that cannot start a row is pruned.
    problem.fixed = vec![pin(0, 0, &[3, 1])];
    let report = solve(&problem, 5, GENEROUS).unwrap();
    assert_eq!(solved(&report.outcome).tiles, [1, 2, 3]);
}

#[test]
fn colouring_with_restricted_boundary_cells_respects_every_pin() {
    let problem = TiledProblem {
        width: 5,
        height: 4,
        tiles: tiles(&[1, 2, 3]),
        adjacency: symmetric(&[(1, 2), (2, 3), (1, 3)]),
        fixed: vec![pin(4, 0, &[3]), pin(0, 3, &[1, 2]), pin(2, 3, &[2])],
    };
    for seed in 0..16 {
        let report = solve(&problem, seed, GENEROUS).unwrap();
        let grid = solved(&report.outcome);
        check_assignment(&problem, grid).unwrap();
        assert_eq!(grid.get(4, 0), Some(3));
        assert_eq!(grid.get(2, 3), Some(2));
        assert_ne!(grid.get(0, 3), Some(3));
        assert_eq!(grid.get(5, 0), None);
    }
}

#[test]
fn malformed_input_is_rejected_with_a_diagnostic() {
    let valid = checkerboard(vec![pin(0, 0, &[A])]);
    let cases: Vec<(TiledProblem, Limits, WfcInputError)> = vec![
        (
            TiledProblem {
                width: 0,
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::EmptyGrid {
                width: 0,
                height: 2,
            },
        ),
        (
            TiledProblem {
                height: 0,
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::EmptyGrid {
                width: 2,
                height: 0,
            },
        ),
        (
            TiledProblem {
                width: u32::MAX,
                height: u32::MAX,
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::GridTooLarge {
                width: u32::MAX,
                height: u32::MAX,
            },
        ),
        (
            TiledProblem {
                width: 1025,
                height: 1024,
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::GridTooLarge {
                width: 1025,
                height: 1024,
            },
        ),
        (
            // Within MAX_CELLS, but cells x tiles exceeds MAX_DOMAIN_BITS.
            TiledProblem {
                width: 1024,
                height: 1024,
                tiles: (0..257).map(|id| Tile { id, weight: 1 }).collect(),
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::GridTooLarge {
                width: 1024,
                height: 1024,
            },
        ),
        (
            TiledProblem {
                tiles: vec![],
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::NoTiles,
        ),
        (
            TiledProblem {
                tiles: (0..4097).map(|id| Tile { id, weight: 1 }).collect(),
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::TooManyTiles { count: 4097 },
        ),
        (
            // The first repeat in input order is reported, not the smallest id.
            TiledProblem {
                tiles: tiles(&[B, A, 30, A, B]),
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::DuplicateTile { index: 3, id: A },
        ),
        (
            TiledProblem {
                tiles: vec![Tile { id: A, weight: 1 }, Tile { id: B, weight: 0 }],
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::ZeroWeight { index: 1, id: B },
        ),
        (
            TiledProblem {
                tiles: tiles(&[A, B, A]),
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::DuplicateTile { index: 2, id: A },
        ),
        (
            TiledProblem {
                adjacency: vec![rule(A, Direction::XPos, B), rule(A, Direction::YPos, 99)],
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::UnknownTileInRule { index: 1, id: 99 },
        ),
        (
            TiledProblem {
                adjacency: vec![rule(98, Direction::XPos, B)],
                ..valid.clone()
            },
            GENEROUS,
            WfcInputError::UnknownTileInRule { index: 0, id: 98 },
        ),
        (
            checkerboard(vec![pin(0, 0, &[A]), pin(2, 0, &[A])]),
            GENEROUS,
            WfcInputError::FixedCellOutOfBounds {
                index: 1,
                x: 2,
                y: 0,
            },
        ),
        (
            checkerboard(vec![pin(0, 2, &[A])]),
            GENEROUS,
            WfcInputError::FixedCellOutOfBounds {
                index: 0,
                x: 0,
                y: 2,
            },
        ),
        (
            checkerboard(vec![pin(1, 1, &[A]), pin(1, 1, &[B])]),
            GENEROUS,
            WfcInputError::DuplicateFixedCell {
                index: 1,
                x: 1,
                y: 1,
            },
        ),
        (
            checkerboard(vec![pin(1, 0, &[])]),
            GENEROUS,
            WfcInputError::EmptyFixedDomain {
                index: 0,
                x: 1,
                y: 0,
            },
        ),
        (
            checkerboard(vec![pin(1, 0, &[A, 7])]),
            GENEROUS,
            WfcInputError::UnknownTileInFixedDomain { index: 0, id: 7 },
        ),
        (
            valid.clone(),
            Limits {
                max_attempts: 0,
                max_propagation_steps: 10,
            },
            WfcInputError::ZeroAttempts,
        ),
    ];
    for (problem, limits, expected) in cases {
        let error = solve(&problem, 0, limits).unwrap_err();
        assert!(!error.to_string().is_empty());
        assert_eq!(error, expected, "{error}");
    }
    assert!(solve(&valid, 0, GENEROUS).is_ok());

    // Exactly MAX_CELLS cells are accepted (no rules: a quick proof).
    let largest = TiledProblem {
        width: 1024,
        height: 1024,
        tiles: tiles(&[A, B]),
        adjacency: vec![],
        fixed: vec![],
    };
    assert!(matches!(
        solve(&largest, 0, GENEROUS).unwrap().outcome,
        WfcOutcome::Contradiction { .. }
    ));
}

#[test]
fn error_messages_name_the_offending_item() {
    let messages = [
        (
            WfcInputError::UnknownTileInRule { index: 3, id: 42 },
            "adjacency[3] names unknown tile id 42",
        ),
        (WfcInputError::NoTiles, "no tiles were given"),
        (
            WfcInputError::GridTooLarge {
                width: 9,
                height: 9,
            },
            "grid 9x9 exceeds 1048576 cells or 268435456 cell-tile domain bits",
        ),
        (
            WfcInputError::TooManyTiles { count: 5000 },
            "5000 tiles exceed the maximum of 4096",
        ),
        (
            WfcInputError::EmptyGrid {
                width: 0,
                height: 1,
            },
            "grid 0x1 has no cells",
        ),
        (
            WfcInputError::ZeroWeight { index: 1, id: 5 },
            "tiles[1] (id 5) has weight 0",
        ),
        (
            WfcInputError::DuplicateTile { index: 2, id: 5 },
            "tiles[2] repeats tile id 5",
        ),
        (
            WfcInputError::FixedCellOutOfBounds {
                index: 0,
                x: 4,
                y: 1,
            },
            "fixed[0] cell (4, 1) is outside the grid",
        ),
        (
            WfcInputError::DuplicateFixedCell {
                index: 1,
                x: 0,
                y: 0,
            },
            "fixed[1] restricts cell (0, 0) a second time",
        ),
        (
            WfcInputError::EmptyFixedDomain {
                index: 0,
                x: 1,
                y: 2,
            },
            "fixed[0] gives cell (1, 2) an empty domain",
        ),
        (
            WfcInputError::UnknownTileInFixedDomain { index: 0, id: 7 },
            "fixed[0] names unknown tile id 7",
        ),
        (
            WfcInputError::ZeroAttempts,
            "limits.max_attempts must be at least 1",
        ),
    ];
    for (error, message) in messages {
        assert_eq!(error.to_string(), message);
    }
}

/// Horizontal neighbours follow the permutation (0 1), vertical ones (1 2).
/// They do not commute on any tile, so no 2x2 grid exists, yet the full
/// domains are arc consistent: only search can find that out.
fn non_commuting_square() -> TiledProblem {
    let horizontal = [(0, 1), (1, 0), (2, 2)];
    let vertical = [(0, 0), (1, 2), (2, 1)];
    let mut adjacency = Vec::new();
    for (a, b) in horizontal {
        adjacency.push(rule(a, Direction::XPos, b));
    }
    for (a, b) in vertical {
        adjacency.push(rule(a, Direction::YPos, b));
    }
    TiledProblem {
        width: 2,
        height: 2,
        tiles: tiles(&[0, 1, 2]),
        adjacency,
        fixed: vec![],
    }
}

#[test]
fn failed_attempts_exhaust_the_budget_without_claiming_a_proof() {
    let problem = non_commuting_square();
    assert!(support::enumerate_solutions(&problem).is_empty());
    for max_attempts in [1, 4, 9] {
        let limits = Limits {
            max_attempts,
            max_propagation_steps: 1_000_000,
        };
        for seed in 0..4 {
            let report = solve(&problem, seed, limits).unwrap();
            assert_eq!(report.outcome, WfcOutcome::Exhausted(ExhaustedBy::Attempts));
            assert_eq!(report.stats.attempts, max_attempts);
            assert_eq!(report.stats.failed_attempts, max_attempts);
            assert_eq!(report.stats.observations, u64::from(max_attempts));
            assert_eq!(solve(&problem, seed, limits).unwrap(), report);
        }
    }
}

#[test]
fn tiny_work_budget_is_exhausted_never_solved() {
    let problem = TiledProblem {
        width: 6,
        height: 5,
        tiles: tiles(&[1, 2, 3]),
        adjacency: symmetric(&[(1, 2), (2, 3), (1, 3)]),
        fixed: vec![pin(0, 0, &[1])],
    };
    let full = solve(&problem, 0, GENEROUS).unwrap();
    let needed = full.stats.propagation_steps;
    assert!(matches!(full.outcome, WfcOutcome::Solved(_)));
    for budget in [0, 1, 7, needed / 2, needed - 1] {
        let limits = Limits {
            max_attempts: 32,
            max_propagation_steps: budget,
        };
        let report = solve(&problem, 0, limits).unwrap();
        assert_eq!(
            report.outcome,
            WfcOutcome::Exhausted(ExhaustedBy::PropagationSteps),
            "budget {budget}"
        );
        assert_eq!(report.stats.propagation_steps, budget);
    }
    let exact = Limits {
        max_attempts: 32,
        max_propagation_steps: needed,
    };
    assert_eq!(solve(&problem, 0, exact).unwrap(), full);
}

#[test]
fn single_cell_grids_need_no_propagation() {
    let problem = TiledProblem {
        width: 1,
        height: 1,
        tiles: vec![Tile { id: 5, weight: 1 }, Tile { id: 6, weight: 3 }],
        adjacency: vec![],
        fixed: vec![],
    };
    let limits = Limits {
        max_attempts: 1,
        max_propagation_steps: 0,
    };
    let report = solve(&problem, 0, limits).unwrap();
    assert!(matches!(report.outcome, WfcOutcome::Solved(_)));
    assert_eq!(report.stats.propagation_steps, 0);
    assert_eq!(report.stats.observations, 1);
    // With no rules, any multi-cell grid is a proved contradiction.
    let wider = TiledProblem {
        width: 2,
        ..problem
    };
    assert_eq!(
        solve(&wider, 0, GENEROUS).unwrap().outcome,
        WfcOutcome::Contradiction { x: 0, y: 0 }
    );
}

#[test]
fn integer_weights_bias_the_draw() {
    let problem = TiledProblem {
        width: 1,
        height: 1,
        tiles: vec![Tile { id: 5, weight: 1 }, Tile { id: 6, weight: 15 }],
        adjacency: vec![],
        fixed: vec![],
    };
    let heavy = (0..256)
        .filter(|&seed| {
            let report = solve(&problem, seed, GENEROUS).unwrap();
            solved(&report.outcome).tiles == [6]
        })
        .count();
    // Expected 240 of 256; allow a wide statistical margin.
    assert!((216..=252).contains(&heavy), "{heavy}");
}

#[test]
fn degenerate_edge_grids_1x1_1xn_and_nx1() {
    // 1x1: any rules (even none) are irrelevant; pins still apply.
    let single = TiledProblem {
        width: 1,
        height: 1,
        tiles: tiles(&[A, B]),
        adjacency: vec![],
        fixed: vec![pin(0, 0, &[B])],
    };
    let report = solve(&single, 3, GENEROUS).unwrap();
    assert_eq!(solved(&report.outcome).tiles, [B]);
    assert_eq!(report.stats.observations, 0);

    // A horizontal-only alternation solves Nx1 rows but proves 1xN columns
    // impossible, and vice versa: directions are not interchangeable.
    let horizontal = vec![rule(A, Direction::XPos, B), rule(B, Direction::XPos, A)];
    let vertical = vec![rule(A, Direction::YPos, B), rule(B, Direction::YPos, A)];
    for n in [2_u32, 3, 7, 64] {
        for (adjacency, solvable_w, solvable_h) in
            [(horizontal.clone(), n, 1), (vertical.clone(), 1, n)]
        {
            let ok = TiledProblem {
                width: solvable_w,
                height: solvable_h,
                tiles: tiles(&[A, B]),
                adjacency: adjacency.clone(),
                fixed: vec![pin(0, 0, &[A])],
            };
            let report = solve(&ok, 1, GENEROUS).unwrap();
            let grid = solved(&report.outcome);
            check_assignment(&ok, grid).unwrap();
            let expected: Vec<u32> = (0..n).map(|i| if i % 2 == 0 { A } else { B }).collect();
            assert_eq!(grid.tiles, expected);
            assert_eq!(report.stats.observations, 0, "pin implies the whole line");

            let transposed = TiledProblem {
                width: solvable_h,
                height: solvable_w,
                ..ok
            };
            assert!(matches!(
                solve(&transposed, 1, GENEROUS).unwrap().outcome,
                WfcOutcome::Contradiction { .. }
            ));
        }
    }

    // Unpinned 1xN / Nx1 lines with free choice still reach both phases.
    for (w, h) in [(9, 1), (1, 9)] {
        let free = TiledProblem {
            width: w,
            height: h,
            tiles: tiles(&[A, B]),
            adjacency: symmetric(&[(A, B)]),
            fixed: vec![],
        };
        let firsts: std::collections::BTreeSet<u32> = (0..16)
            .map(|seed| {
                let report = solve(&free, seed, GENEROUS).unwrap();
                let grid = solved(&report.outcome);
                check_assignment(&free, grid).unwrap();
                assert_eq!(report.stats.observations, 1);
                grid.tiles[0]
            })
            .collect();
        assert_eq!(firsts.len(), 2, "{w}x{h}");
    }
}

#[test]
fn overwhelming_weight_dominates_unconstrained_cells() {
    // Every pair is allowed in every direction, so each cell is an
    // independent weighted draw: tile 9 has weight 97 of a total 100.
    let ids = [1, 2, 3, 9];
    let pairs: Vec<(u32, u32)> = ids
        .iter()
        .flat_map(|&a| ids.iter().map(move |&b| (a, b)))
        .collect();
    let problem = TiledProblem {
        width: 8,
        height: 8,
        tiles: vec![
            Tile { id: 1, weight: 1 },
            Tile { id: 2, weight: 1 },
            Tile { id: 3, weight: 1 },
            Tile { id: 9, weight: 97 },
        ],
        adjacency: symmetric(&pairs),
        fixed: vec![],
    };
    let mut counts = std::collections::BTreeMap::new();
    for seed in 0..16 {
        let report = solve(&problem, seed, GENEROUS).unwrap();
        let grid = solved(&report.outcome);
        check_assignment(&problem, grid).unwrap();
        assert_eq!(report.stats.removals, 0, "nothing is ever pruned");
        assert_eq!(report.stats.observations, 64);
        for &tile in &grid.tiles {
            *counts.entry(tile).or_insert(0_u32) += 1;
        }
    }
    let heavy = counts[&9];
    // 1024 draws, expected 993.3 heavy; binomial sd ~5.5.
    assert!((965..=1015).contains(&heavy), "{counts:?}");
    assert!(counts.len() > 1, "light tiles still occur: {counts:?}");
}
