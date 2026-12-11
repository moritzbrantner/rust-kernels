//! Independent assignment checker and brute-force enumerator.
//!
//! Nothing here uses the solver's propagation tables: an edge is accepted
//! by scanning the caller's rule list directly for either spelling of the
//! pair, and satisfiability is decided by enumerating every assignment.

#![allow(dead_code, reason = "each test target uses a subset of the helpers")]

use wfc_kernels::{Adjacency, Direction, TileGrid, TiledProblem};

/// Whether `left` may sit immediately left of `right` (or `top` above
/// `bottom` when `vertical`), read straight from the rule list.
fn pair_allowed(rules: &[Adjacency], first: u32, second: u32, vertical: bool) -> bool {
    let (forward, backward) = if vertical {
        (Direction::YPos, Direction::YNeg)
    } else {
        (Direction::XPos, Direction::XNeg)
    };
    rules.iter().any(|rule| {
        (rule.from == first && rule.direction == forward && rule.to == second)
            || (rule.from == second && rule.direction == backward && rule.to == first)
    })
}

/// Checks every cell, every edge and every fixed domain of `grid`.
pub fn check_assignment(problem: &TiledProblem, grid: &TileGrid) -> Result<(), String> {
    let (w, h) = (problem.width as usize, problem.height as usize);
    if grid.width != problem.width || grid.height != problem.height {
        return Err(format!("grid is {}x{}", grid.width, grid.height));
    }
    if grid.tiles.len() != w * h {
        return Err(format!(
            "grid has {} cells, expected {}",
            grid.tiles.len(),
            w * h
        ));
    }
    for (cell, tile) in grid.tiles.iter().enumerate() {
        if !problem.tiles.iter().any(|t| t.id == *tile) {
            return Err(format!("cell {cell} holds unknown tile {tile}"));
        }
    }
    for y in 0..h {
        for x in 0..w {
            let here = grid.tiles[y * w + x];
            if x + 1 < w {
                let right = grid.tiles[y * w + x + 1];
                if !pair_allowed(&problem.adjacency, here, right, false) {
                    return Err(format!("edge ({x},{y})-({},{y}): {here} | {right}", x + 1));
                }
            }
            if y + 1 < h {
                let below = grid.tiles[(y + 1) * w + x];
                if !pair_allowed(&problem.adjacency, here, below, true) {
                    return Err(format!("edge ({x},{y})-({x},{}): {here} / {below}", y + 1));
                }
            }
        }
    }
    for fixed in &problem.fixed {
        let tile = grid.tiles[fixed.y as usize * w + fixed.x as usize];
        if !fixed.tiles.contains(&tile) {
            return Err(format!(
                "pin ({},{}) allows {:?}, grid has {tile}",
                fixed.x, fixed.y, fixed.tiles
            ));
        }
    }
    Ok(())
}

/// Every complete assignment accepted by [`check_assignment`], in
/// lexicographic order of the row-major tile list.
pub fn enumerate_solutions(problem: &TiledProblem) -> Vec<Vec<u32>> {
    let cells = (problem.width * problem.height) as usize;
    let ids: Vec<u32> = problem.tiles.iter().map(|t| t.id).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    let total = sorted.len().pow(cells as u32);
    let mut solutions = Vec::new();
    for mut code in 0..total {
        let mut tiles = vec![0; cells];
        for slot in tiles.iter_mut().rev() {
            *slot = sorted[code % sorted.len()];
            code /= sorted.len();
        }
        let grid = TileGrid {
            width: problem.width,
            height: problem.height,
            tiles,
        };
        if check_assignment(problem, &grid).is_ok() {
            solutions.push(grid.tiles);
        }
    }
    solutions
}

/// Rules that allow `a` next to `b` in every direction for each listed pair.
pub fn symmetric(pairs: &[(u32, u32)]) -> Vec<Adjacency> {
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
