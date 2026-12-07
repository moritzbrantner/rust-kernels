//! Jittered grids, Matérn II thinning and bounded-rounds priority dart
//! throwing.

use core::f64::consts::FRAC_1_SQRT_2;

use hash_kernels::cell_hash2;

use crate::index::GridIndex;
use crate::window::{
    CellRange, Point, PointId, PointProcessError, Window, keep_probability, require, unit32,
};

/// Hash streams are `tag << 24 | index`; tags keep processes and purposes
/// apart for one key.
pub(crate) const TAG_JITTER: u32 = 1;
pub(crate) const TAG_MATERN: u32 = 2;
pub(crate) const TAG_DART: u32 = 3;
pub(crate) const TAG_RANK: u32 = 8;

pub(crate) const fn stream(tag: u32, index: u32) -> u32 {
    (tag << 24) | index
}

/// The hashed LOD rank of a point id.
pub(crate) fn rank(key: u64, id: PointId) -> u32 {
    cell_hash2(key, id.cell[0], id.cell[1], stream(TAG_RANK, id.k))[0]
}

pub(crate) fn point(key: u64, id: PointId, position: [f64; 2]) -> Point {
    Point {
        id,
        position,
        rank: rank(key, id),
    }
}

/// A hashed candidate with its priority. Priorities compare as
/// `(priority, id)`, so ties are broken by the global id, never by order.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub id: PointId,
    pub position: [f64; 2],
    pub priority: u32,
}

impl Candidate {
    pub(crate) fn beats(&self, other: &Self) -> bool {
        (self.priority, self.id) > (other.priority, other.id)
    }
}

/// Candidates of every cell of side `cell` covering `window` expanded by
/// `margin`: `per_cell` uniform positions per cell with hashed priorities,
/// thinned by `density`.
fn candidates(
    key: u64,
    window: &Window,
    margin: f64,
    cell: f64,
    per_cell: u32,
    tag: u32,
    density: &impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Candidate>, PointProcessError> {
    let range = CellRange::covering(window, margin, cell, u64::from(per_cell))?;
    let mut out = Vec::with_capacity(range.width * range.height * per_cell as usize);
    for (cx, cy) in range.cells() {
        for k in 0..per_cell {
            let h = cell_hash2(key, cx, cy, stream(tag, k));
            let position = [
                (f64::from(cx) + unit32(h[0])) * cell,
                (f64::from(cy) + unit32(h[1])) * cell,
            ];
            if unit32(h[3]) < keep_probability(density(position)) {
                out.push(Candidate {
                    id: PointId { cell: [cx, cy], k },
                    position,
                    priority: h[2],
                });
            }
        }
    }
    Ok(out)
}

/// Conflict graph (pairs closer than `radius`) in compressed sparse rows.
pub(crate) struct Conflicts {
    offsets: Vec<usize>,
    neighbours: Vec<usize>,
}

impl Conflicts {
    pub(crate) fn new(positions: &[[f64; 2]], radius: f64) -> Self {
        let index = GridIndex::new(positions, radius);
        let mut offsets = Vec::with_capacity(positions.len() + 1);
        let mut neighbours = Vec::new();
        offsets.push(0);
        for (i, p) in positions.iter().enumerate() {
            index.for_each_within(*p, radius, |j, _| {
                if j != i {
                    neighbours.push(j);
                }
            });
            offsets.push(neighbours.len());
        }
        Self {
            offsets,
            neighbours,
        }
    }

    pub(crate) fn of(&self, i: usize) -> &[usize] {
        &self.neighbours[self.offsets[i]..self.offsets[i + 1]]
    }
}

fn finish(key: u64, window: &Window, mut points: Vec<(PointId, [f64; 2])>) -> Vec<Point> {
    points.retain(|(_, p)| window.contains(*p));
    points.sort_unstable_by_key(|(id, _)| *id);
    points
        .into_iter()
        .map(|(id, position)| point(key, id, position))
        .collect()
}

/// One point per global cell of side `spacing`, displaced from the cell
/// centre by up to `jitter * spacing` per axis (`jitter` in `[0, 0.5]`),
/// kept with probability `density(position)`.
///
/// Fast and order-independent but not hard-core: neighbouring points can be
/// arbitrarily close, and the cell lattice shows as a periodogram spike.
///
/// # Errors
/// [`PointProcessError`] for an invalid window or parameter, or a window too
/// large for one call.
pub fn jittered_grid(
    key: u64,
    window: Window,
    spacing: f64,
    jitter: f64,
    density: impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Point>, PointProcessError> {
    window.validate()?;
    require(spacing.is_finite() && spacing > 0.0, "spacing")?;
    require((0.0..=0.5).contains(&jitter), "jitter")?;
    let range = CellRange::covering(&window, 0.0, spacing, 1)?;
    let mut points = Vec::new();
    for (cx, cy) in range.cells() {
        let h = cell_hash2(key, cx, cy, stream(TAG_JITTER, 0));
        let offset = |bits: u32| 0.5 + jitter * (2.0 * unit32(bits) - 1.0);
        let position = [
            (f64::from(cx) + offset(h[0])) * spacing,
            (f64::from(cy) + offset(h[1])) * spacing,
        ];
        if unit32(h[3]) < keep_probability(density(position)) {
            points.push((
                PointId {
                    cell: [cx, cy],
                    k: 0,
                },
                position,
            ));
        }
    }
    Ok(finish(key, &window, points))
}

/// Matérn type-II hard-core thinning: `candidates_per_cell` hashed
/// candidates in every global cell of side `radius`, kept with probability
/// `density`, then a candidate survives when no surviving candidate closer
/// than `radius` has a higher priority.
///
/// No spacing violations and exactly order-independent (a halo of `radius`
/// decides every point), but thin: about 57 % of Bridson's density with one
/// candidate per cell (shader-lab#42).
///
/// # Errors
/// [`PointProcessError`] for an invalid window or parameter (`radius` must be
/// positive and finite, `candidates_per_cell` in `1..=64`), or a window too
/// large for one call.
pub fn matern_ii(
    key: u64,
    window: Window,
    radius: f64,
    candidates_per_cell: u32,
    density: impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Point>, PointProcessError> {
    window.validate()?;
    require(radius.is_finite() && radius > 0.0, "radius")?;
    require(
        (1..=64).contains(&candidates_per_cell),
        "candidates_per_cell",
    )?;
    let cands = candidates(
        key,
        &window,
        radius,
        radius,
        candidates_per_cell,
        TAG_MATERN,
        &density,
    )?;
    let positions: Vec<[f64; 2]> = cands.iter().map(|c| c.position).collect();
    let conflicts = Conflicts::new(&positions, radius);
    let points = cands
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            window.contains(c.position) && conflicts.of(*i).iter().all(|&j| !cands[j].beats(c))
        })
        .map(|(_, c)| (c.id, c.position))
        .collect();
    Ok(finish(key, &window, points))
}

/// Parameters of [`priority_dart_throwing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DartThrowing {
    /// Minimum distance between accepted points.
    pub radius: f64,
    /// Hashed candidates per global cell of side `radius / sqrt(2)`, `1..=64`.
    pub candidates_per_cell: u32,
    /// Maximum rounds, `1..=64`. A point's fate depends on candidates within
    /// `2 * rounds * radius`, the halo every call evaluates.
    pub rounds: u32,
}

impl DartThrowing {
    /// The measured configuration of shader-lab#42: 4 candidates per cell
    /// and 8 rounds.
    #[must_use]
    pub const fn new(radius: f64) -> Self {
        Self {
            radius,
            candidates_per_cell: 4,
            rounds: 8,
        }
    }
}

/// Result of [`priority_dart_throwing`].
#[derive(Debug, Clone, PartialEq)]
pub struct DartThrowingOutput {
    /// Accepted points inside the window, sorted by id.
    pub points: Vec<Point>,
    /// Candidates inside the window still undecided after the last round
    /// (dropped; 0 in the measured configuration).
    pub undecided: usize,
}

const UNDECIDED: u8 = 0;
const ACCEPTED: u8 = 1;
const REJECTED: u8 = 2;

/// Bounded-rounds priority dart throwing: a greedy maximal independent set
/// by hashed priority (Blelloch, Fineman & Shun 2012) over hashed candidates.
///
/// Every global cell of side `radius / sqrt(2)` gets `candidates_per_cell`
/// candidates with hashed priorities, kept with probability `density`. In
/// each of at most `rounds` rounds, an undecided candidate is accepted when
/// no undecided conflicting candidate (closer than `radius`) has a higher
/// priority, and the undecided neighbours of accepted candidates are
/// rejected. A round moves information at most `2 * radius`, so a
/// candidate's fate after `rounds` rounds depends only on candidates within
/// `2 * rounds * radius`. Every call evaluates that halo, so each window is
/// exactly the corresponding part of the global set.
///
/// With 4 candidates and 8 rounds it reaches about 93 % of sequential
/// Bridson density, with no spacing violations (shader-lab#42).
///
/// # Errors
/// [`PointProcessError`] for an invalid window or parameter, or a window too
/// large for one call (the halo counts).
pub fn priority_dart_throwing(
    key: u64,
    window: Window,
    params: &DartThrowing,
    density: impl Fn([f64; 2]) -> f64,
) -> Result<DartThrowingOutput, PointProcessError> {
    window.validate()?;
    let DartThrowing {
        radius,
        candidates_per_cell,
        rounds,
    } = *params;
    require(radius.is_finite() && radius > 0.0, "radius")?;
    require(
        (1..=64).contains(&candidates_per_cell),
        "candidates_per_cell",
    )?;
    require((1..=64).contains(&rounds), "rounds")?;
    let halo = 2.0 * f64::from(rounds) * radius;
    let cands = candidates(
        key,
        &window,
        halo,
        radius * FRAC_1_SQRT_2,
        candidates_per_cell,
        TAG_DART,
        &density,
    )?;
    let positions: Vec<[f64; 2]> = cands.iter().map(|c| c.position).collect();
    let conflicts = Conflicts::new(&positions, radius);

    let mut state = vec![UNDECIDED; cands.len()];
    let mut accepted_now = Vec::new();
    for _ in 0..rounds {
        accepted_now.clear();
        accepted_now.extend((0..cands.len()).filter(|&i| {
            state[i] == UNDECIDED
                && conflicts
                    .of(i)
                    .iter()
                    .all(|&j| state[j] != UNDECIDED || !cands[j].beats(&cands[i]))
        }));
        if accepted_now.is_empty() {
            break;
        }
        for &i in &accepted_now {
            state[i] = ACCEPTED;
        }
        for &i in &accepted_now {
            for &j in conflicts.of(i) {
                if state[j] == UNDECIDED {
                    state[j] = REJECTED;
                }
            }
        }
    }

    let mut undecided = 0;
    let mut points = Vec::new();
    for (c, s) in cands.iter().zip(&state) {
        if !window.contains(c.position) {
            continue;
        }
        match *s {
            ACCEPTED => points.push((c.id, c.position)),
            UNDECIDED => undecided += 1,
            _ => {}
        }
    }
    Ok(DartThrowingOutput {
        points: finish(key, &window, points),
        undecided,
    })
}

/// The points whose hashed rank falls below `fraction` of the rank range.
///
/// Ranks are fixed per point id, so subsets are nested: the subset for a
/// smaller fraction is contained in the subset for a larger one, in every
/// window. Coarse levels are a uniform random thinning of the full set.
#[must_use]
pub fn lod_subset(points: &[Point], fraction: f64) -> Vec<Point> {
    let threshold = keep_probability(fraction) * 4_294_967_296.0;
    points
        .iter()
        .filter(|p| f64::from(p.rank) < threshold)
        .copied()
        .collect()
}
