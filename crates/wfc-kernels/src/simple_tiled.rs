//! 2D simple-tiled Wave Function Collapse with deterministic, bounded search.
//!
//! # Model
//!
//! A [`TiledProblem`] is a `width x height` grid of cells addressed by
//! `(x, y)` with `0 <= x < width`, `0 <= y < height`; cell `(x, y)` has the
//! row-major index `y * width + x`. Every cell starts with the domain of all
//! [`Tile`]s. A [`FixedDomain`] replaces one cell's starting domain with a
//! caller-chosen subset (a pin when the subset has one tile); fixed domains are
//! applied before any propagation or observation and are never overridden: if
//! they cannot be satisfied together the result is a contradiction.
//!
//! An [`Adjacency`] `(from, direction, to)` allows tile `to` in the neighbour
//! at `direction` of a cell that holds `from`. The rules are directional and
//! need not be symmetric: `(a, XPos, b)` lets `b` sit right of `a` but does not
//! let `a` sit right of `b`. `(from, d, to)` and `(to, d.opposite(), from)`
//! describe the same allowed pair across one edge, so either spelling (or both)
//! may be used. Every pair not listed is forbidden. The grid is not periodic:
//! the outer boundary imposes no constraint, so a tile whose rules allow no
//! right-hand neighbour may still occupy the rightmost column.
//!
//! # Algorithm
//!
//! 1. Validate the input ([`WfcInputError`] names the first offending item in
//!    input order).
//! 2. Apply fixed domains and propagate to arc consistency (AC-3). Propagation
//!    removes a tile from a cell when no tile left in a neighbouring cell
//!    supports it across their shared edge, and repeats until nothing changes.
//!    Removal is sound: a removed tile appears in no complete compatible grid.
//!    An empty domain at this stage is therefore a proof that the problem is
//!    unsatisfiable ([`WfcOutcome::Contradiction`]); no random choice has
//!    been made.
//! 3. Attempt `a = 0, 1, ...` starts from that propagated state. Until every
//!    domain holds one tile, it *observes* the unresolved cell with the fewest
//!    remaining tiles (minimum remaining values; ties go to the lowest
//!    row-major index), collapses it to one tile drawn by integer-weighted
//!    sampling, and propagates. An empty domain fails the attempt; the next
//!    attempt restarts from the step-2 state with a fresh random stream. There
//!    is no backtracking.
//! 4. The search stops with [`WfcOutcome::Solved`] once every cell holds one
//!    tile, or with [`WfcOutcome::Exhausted`] when [`Limits::max_attempts`]
//!    attempts have failed or [`Limits::max_propagation_steps`] would be
//!    exceeded. Exhaustion is not a proof of unsatisfiability.
//!
//! A solved grid is arc consistent with singleton domains, so every edge
//! between two cells holds an allowed pair and every cell satisfies its fixed
//! domain.
//!
//! # Determinism and seed semantics
//!
//! The result is a pure function of the problem, the seed and the limits.
//! Tiles are ordered internally by ascending tile id, so permuting
//! [`TiledProblem::tiles`], [`TiledProblem::adjacency`] or
//! [`TiledProblem::fixed`] (or repeating a rule) changes nothing except which
//! error is reported first for invalid input. No wall-clock time, hash-map
//! order or global RNG is involved.
//!
//! Attempt `a` uses the key `k_a = hash_kernels::stream_key(seed, a)`. Its
//! `n`-th draw (from 0) is `splitmix64(k_a + n * GOLDEN_GAMMA)`, i.e. the
//! `(n + 1)`-th output of a SplitMix64 generator seeded with `k_a`. A draw `r`
//! picks a tile from a domain with total weight `W` by walking the domain in
//! ascending tile-id order until the cumulative weight exceeds
//! `floor(r * W / 2^64)` (multiply-shift reduction; its bias is below
//! `W / 2^64`).
//!
//! # Work accounting
//!
//! [`WfcStats::propagation_steps`] counts arc revisions: one revision
//! recomputes which tiles of one neighbour are still supported by one cell.
//! The step budget spans the initial propagation and every attempt; a search
//! that would need another revision past the budget stops as
//! [`ExhaustedBy::PropagationSteps`]. Each attempt makes at most
//! `width * height` observations, so the total work is bounded by the two
//! limits.

use std::fmt;

use collection_kernels::BitSet;
use hash_kernels::{GOLDEN_GAMMA, splitmix64, stream_key};

/// The largest accepted `width * height` (2^20, e.g. 1024 x 1024).
pub const MAX_CELLS: usize = 1 << 20;

/// The largest accepted tile count. Bounds the `4 * tiles^2`-bit adjacency
/// table (8 MiB at the maximum).
pub const MAX_TILES: usize = 4096;

/// The largest accepted `width * height * tiles`: one set of cell domains
/// stays within 32 MiB of bits. Together with [`MAX_CELLS`] and
/// [`MAX_TILES`] this bounds the memory of one [`solve`] call.
pub const MAX_DOMAIN_BITS: usize = 1 << 28;

/// One of the four grid directions. `YPos` points to larger `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Direction {
    /// Towards `x + 1`.
    XPos,
    /// Towards `x - 1`.
    XNeg,
    /// Towards `y + 1`.
    YPos,
    /// Towards `y - 1`.
    YNeg,
}

impl Direction {
    /// All directions in their fixed propagation order.
    pub const ALL: [Self; 4] = [Self::XPos, Self::XNeg, Self::YPos, Self::YNeg];

    /// The reverse direction.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::XPos => Self::XNeg,
            Self::XNeg => Self::XPos,
            Self::YPos => Self::YNeg,
            Self::YNeg => Self::YPos,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::XPos => 0,
            Self::XNeg => 1,
            Self::YPos => 2,
            Self::YNeg => 3,
        }
    }
}

/// A tile with a caller-stable id and a positive sampling weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    pub id: u32,
    pub weight: u32,
}

/// Tile `to` may occupy the neighbour at `direction` of a cell holding `from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Adjacency {
    pub from: u32,
    pub direction: Direction,
    pub to: u32,
}

/// Restricts cell `(x, y)` to `tiles` before observation. Repeated ids are
/// allowed; an empty list is invalid input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FixedDomain {
    pub x: u32,
    pub y: u32,
    pub tiles: Vec<u32>,
}

/// A simple-tiled WFC problem. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TiledProblem {
    pub width: u32,
    pub height: u32,
    pub tiles: Vec<Tile>,
    pub adjacency: Vec<Adjacency>,
    pub fixed: Vec<FixedDomain>,
}

/// Explicit finite search bounds; there is no unbounded default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    /// Randomized attempts after the initial propagation; at least 1.
    pub max_attempts: u32,
    /// Arc revisions across the initial propagation and all attempts.
    pub max_propagation_steps: u64,
}

/// A complete assignment: `tiles[y * width + x]` is the tile id at `(x, y)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TileGrid {
    pub width: u32,
    pub height: u32,
    pub tiles: Vec<u32>,
}

impl TileGrid {
    /// The tile id at `(x, y)`, or `None` outside the grid.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> Option<u32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.tiles
            .get(y as usize * self.width as usize + x as usize)
            .copied()
    }
}

/// Which budget stopped the search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExhaustedBy {
    /// Every one of [`Limits::max_attempts`] attempts hit a contradiction.
    Attempts,
    /// Another arc revision would exceed [`Limits::max_propagation_steps`].
    PropagationSteps,
}

/// The semantic result of a valid problem.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WfcOutcome {
    /// Every cell holds one tile and every edge and fixed domain is satisfied.
    Solved(TileGrid),
    /// Propagating the fixed domains and rules alone, before any random
    /// choice, emptied the domain of cell `(x, y)`: no compatible grid exists.
    Contradiction { x: u32, y: u32 },
    /// The search budget ran out. This is not a proof of unsatisfiability.
    Exhausted(ExhaustedBy),
}

/// Work counters for one [`solve`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WfcStats {
    /// Randomized attempts started.
    pub attempts: u32,
    /// Attempts that ended in a contradiction and were restarted or abandoned.
    pub failed_attempts: u32,
    /// Cells collapsed by weighted sampling, over all attempts.
    pub observations: u64,
    /// Arc revisions, over the initial propagation and all attempts.
    pub propagation_steps: u64,
    /// Tiles removed from domains by propagation, over all attempts.
    pub removals: u64,
}

/// The outcome of [`solve`] and the work it took.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WfcReport {
    pub outcome: WfcOutcome,
    pub stats: WfcStats,
}

/// Why a [`TiledProblem`] or [`Limits`] was rejected before any search.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WfcInputError {
    /// Width or height is zero.
    EmptyGrid { width: u32, height: u32 },
    /// The grid has more than [`MAX_CELLS`] cells, or more than
    /// [`MAX_DOMAIN_BITS`] cells times tiles.
    GridTooLarge { width: u32, height: u32 },
    /// No tiles were given.
    NoTiles,
    /// More than [`MAX_TILES`] tiles were given.
    TooManyTiles { count: usize },
    /// `tiles[index]` has weight zero.
    ZeroWeight { index: usize, id: u32 },
    /// `tiles[index]` repeats an earlier id.
    DuplicateTile { index: usize, id: u32 },
    /// `adjacency[index]` names a tile id that is not in `tiles`.
    UnknownTileInRule { index: usize, id: u32 },
    /// `fixed[index]` lies outside the grid.
    FixedCellOutOfBounds { index: usize, x: u32, y: u32 },
    /// `fixed[index]` restricts a cell that an earlier entry already restricts.
    DuplicateFixedCell { index: usize, x: u32, y: u32 },
    /// `fixed[index]` lists no tiles.
    EmptyFixedDomain { index: usize, x: u32, y: u32 },
    /// `fixed[index]` names a tile id that is not in `tiles`.
    UnknownTileInFixedDomain { index: usize, id: u32 },
    /// [`Limits::max_attempts`] is zero.
    ZeroAttempts,
}

impl fmt::Display for WfcInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGrid { width, height } => {
                write!(f, "grid {width}x{height} has no cells")
            }
            Self::GridTooLarge { width, height } => {
                write!(
                    f,
                    "grid {width}x{height} exceeds {MAX_CELLS} cells or \
                     {MAX_DOMAIN_BITS} cell-tile domain bits"
                )
            }
            Self::NoTiles => write!(f, "no tiles were given"),
            Self::TooManyTiles { count } => {
                write!(f, "{count} tiles exceed the maximum of {MAX_TILES}")
            }
            Self::ZeroWeight { index, id } => {
                write!(f, "tiles[{index}] (id {id}) has weight 0")
            }
            Self::DuplicateTile { index, id } => {
                write!(f, "tiles[{index}] repeats tile id {id}")
            }
            Self::UnknownTileInRule { index, id } => {
                write!(f, "adjacency[{index}] names unknown tile id {id}")
            }
            Self::FixedCellOutOfBounds { index, x, y } => {
                write!(f, "fixed[{index}] cell ({x}, {y}) is outside the grid")
            }
            Self::DuplicateFixedCell { index, x, y } => {
                write!(f, "fixed[{index}] restricts cell ({x}, {y}) a second time")
            }
            Self::EmptyFixedDomain { index, x, y } => {
                write!(f, "fixed[{index}] gives cell ({x}, {y}) an empty domain")
            }
            Self::UnknownTileInFixedDomain { index, id } => {
                write!(f, "fixed[{index}] names unknown tile id {id}")
            }
            Self::ZeroAttempts => write!(f, "limits.max_attempts must be at least 1"),
        }
    }
}

impl std::error::Error for WfcInputError {}

/// Solves `problem` for `seed` within `limits`.
///
/// Returns `Err` only for invalid input; every valid problem yields a
/// [`WfcReport`] whose outcome is a complete grid, a proved contradiction or
/// an exhausted budget. See the [module documentation](self) for the
/// observation, sampling, tie-breaking and restart policy.
///
/// # Errors
///
/// Returns the first [`WfcInputError`] found, checking in this order: grid
/// size, tile count, zero weights, duplicate ids, adjacency rules, fixed
/// domains, limits. Within each check the lowest input index is reported.
pub fn solve(
    problem: &TiledProblem,
    seed: u64,
    limits: Limits,
) -> Result<WfcReport, WfcInputError> {
    let model = Model::compile(problem, limits)?;
    Ok(model.run(seed, limits))
}

struct Model {
    width: usize,
    height: usize,
    /// Tile ids in ascending order; internal tile index = position.
    ids: Vec<u32>,
    weights: Vec<u64>,
    /// `allowed[d][s]`: tiles allowed in the neighbour at direction `d` of `s`.
    allowed: [Vec<BitSet>; 4],
    initial: Vec<BitSet>,
}

enum Stop {
    Contradiction(usize),
    Budget,
}

impl Model {
    fn compile(problem: &TiledProblem, limits: Limits) -> Result<Self, WfcInputError> {
        let (width, height) = (problem.width, problem.height);
        if width == 0 || height == 0 {
            return Err(WfcInputError::EmptyGrid { width, height });
        }
        let cells = u64::from(width) * u64::from(height);
        if cells > MAX_CELLS as u64 {
            return Err(WfcInputError::GridTooLarge { width, height });
        }
        let cells = cells as usize;

        if problem.tiles.is_empty() {
            return Err(WfcInputError::NoTiles);
        }
        if problem.tiles.len() > MAX_TILES {
            return Err(WfcInputError::TooManyTiles {
                count: problem.tiles.len(),
            });
        }
        if cells * problem.tiles.len() > MAX_DOMAIN_BITS {
            return Err(WfcInputError::GridTooLarge { width, height });
        }
        if let Some((index, tile)) = problem
            .tiles
            .iter()
            .enumerate()
            .find(|(_, tile)| tile.weight == 0)
        {
            return Err(WfcInputError::ZeroWeight { index, id: tile.id });
        }
        let mut order: Vec<(u32, usize)> = problem
            .tiles
            .iter()
            .enumerate()
            .map(|(index, tile)| (tile.id, index))
            .collect();
        order.sort_unstable();
        // The first repeat in input order is the smallest index that follows
        // an equal id in the sorted order.
        if let Some(&(id, index)) = order
            .windows(2)
            .filter(|pair| pair[0].0 == pair[1].0)
            .map(|pair| &pair[1])
            .min_by_key(|&&(_, index)| index)
        {
            return Err(WfcInputError::DuplicateTile { index, id });
        }
        let ids: Vec<u32> = order.iter().map(|&(id, _)| id).collect();
        let weights: Vec<u64> = order
            .iter()
            .map(|&(_, index)| u64::from(problem.tiles[index].weight))
            .collect();
        let count = ids.len();
        let lookup = |id: u32| ids.binary_search(&id).ok();

        let mut allowed: [Vec<BitSet>; 4] =
            std::array::from_fn(|_| vec![BitSet::new(count); count]);
        for (index, rule) in problem.adjacency.iter().enumerate() {
            let from = lookup(rule.from).ok_or(WfcInputError::UnknownTileInRule {
                index,
                id: rule.from,
            })?;
            let to =
                lookup(rule.to).ok_or(WfcInputError::UnknownTileInRule { index, id: rule.to })?;
            allowed[rule.direction.index()][from].insert(to);
            allowed[rule.direction.opposite().index()][to].insert(from);
        }

        let mut full = BitSet::new(count);
        for tile in 0..count {
            full.insert(tile);
        }
        let mut initial = vec![full; cells];
        let mut fixed_cells = BitSet::new(cells);
        for (index, fixed) in problem.fixed.iter().enumerate() {
            let (x, y) = (fixed.x, fixed.y);
            if x >= width || y >= height {
                return Err(WfcInputError::FixedCellOutOfBounds { index, x, y });
            }
            let cell = y as usize * width as usize + x as usize;
            if !fixed_cells.insert(cell) {
                return Err(WfcInputError::DuplicateFixedCell { index, x, y });
            }
            if fixed.tiles.is_empty() {
                return Err(WfcInputError::EmptyFixedDomain { index, x, y });
            }
            let mut domain = BitSet::new(count);
            for &id in &fixed.tiles {
                let tile =
                    lookup(id).ok_or(WfcInputError::UnknownTileInFixedDomain { index, id })?;
                domain.insert(tile);
            }
            initial[cell] = domain;
        }

        if limits.max_attempts == 0 {
            return Err(WfcInputError::ZeroAttempts);
        }

        Ok(Self {
            width: width as usize,
            height: height as usize,
            ids,
            weights,
            allowed,
            initial,
        })
    }

    fn neighbor(&self, cell: usize, direction: Direction) -> Option<usize> {
        let (x, y) = (cell % self.width, cell / self.width);
        match direction {
            Direction::XPos => (x + 1 < self.width).then_some(cell + 1),
            Direction::XNeg => (x > 0).then(|| cell - 1),
            Direction::YPos => (y + 1 < self.height).then_some(cell + self.width),
            Direction::YNeg => (y > 0).then(|| cell - self.width),
        }
    }

    fn coordinates(&self, cell: usize) -> (u32, u32) {
        // Both coordinates are below the u32 width/height they came from.
        ((cell % self.width) as u32, (cell / self.width) as u32)
    }

    fn run(&self, seed: u64, limits: Limits) -> WfcReport {
        let mut stats = WfcStats::default();
        let mut search = Search::new(self);
        let mut base = self.initial.clone();
        for cell in 0..base.len() {
            search.enqueue(cell);
        }
        match search.propagate(&mut base, &mut stats, limits) {
            Ok(()) => {}
            Err(Stop::Contradiction(cell)) => {
                let (x, y) = self.coordinates(cell);
                return WfcReport {
                    outcome: WfcOutcome::Contradiction { x, y },
                    stats,
                };
            }
            Err(Stop::Budget) => return exhausted(ExhaustedBy::PropagationSteps, stats),
        }

        for attempt in 0..limits.max_attempts {
            stats.attempts += 1;
            let key = stream_key(seed, attempt);
            let mut draws: u64 = 0;
            let mut domains = base.clone();
            search.reset();
            loop {
                let Some(cell) = select_mrv(&domains) else {
                    return WfcReport {
                        outcome: WfcOutcome::Solved(self.grid(&domains)),
                        stats,
                    };
                };
                let draw = splitmix64(key.wrapping_add(draws.wrapping_mul(GOLDEN_GAMMA)));
                draws += 1;
                let tile = self.sample(&domains[cell], draw);
                stats.observations += 1;
                domains[cell].clear();
                domains[cell].insert(tile);
                search.enqueue(cell);
                match search.propagate(&mut domains, &mut stats, limits) {
                    Ok(()) => {}
                    Err(Stop::Contradiction(_)) => {
                        stats.failed_attempts += 1;
                        break;
                    }
                    Err(Stop::Budget) => {
                        return exhausted(ExhaustedBy::PropagationSteps, stats);
                    }
                }
            }
        }
        exhausted(ExhaustedBy::Attempts, stats)
    }

    /// Weighted choice in ascending tile-id order; `draw` is reduced to
    /// `[0, total)` by multiply-shift.
    fn sample(&self, domain: &BitSet, draw: u64) -> usize {
        let total: u64 = domain.iter_ones().map(|tile| self.weights[tile]).sum();
        // The product is below 2^64 * total, so the shifted value is < total.
        let mut remaining = ((u128::from(draw) * u128::from(total)) >> 64) as u64;
        let mut chosen = 0;
        for tile in domain.iter_ones() {
            chosen = tile;
            if remaining < self.weights[tile] {
                break;
            }
            remaining -= self.weights[tile];
        }
        chosen
    }

    fn grid(&self, domains: &[BitSet]) -> TileGrid {
        let tiles: Vec<u32> = domains
            .iter()
            .flat_map(|domain| domain.iter_ones().take(1))
            .map(|tile| self.ids[tile])
            .collect();
        debug_assert_eq!(tiles.len(), domains.len());
        TileGrid {
            width: self.width as u32,
            height: self.height as u32,
            tiles,
        }
    }
}

fn exhausted(by: ExhaustedBy, stats: WfcStats) -> WfcReport {
    WfcReport {
        outcome: WfcOutcome::Exhausted(by),
        stats,
    }
}

/// The unresolved cell with the fewest remaining tiles, lowest index first.
fn select_mrv(domains: &[BitSet]) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (cell, domain) in domains.iter().enumerate() {
        let remaining = domain.count_ones();
        if remaining > 1 && best.is_none_or(|(fewest, _)| remaining < fewest) {
            best = Some((remaining, cell));
            if remaining == 2 {
                break;
            }
        }
    }
    best.map(|(_, cell)| cell)
}

/// Reusable propagation scratch: a worklist of cells whose domain shrank.
struct Search<'a> {
    model: &'a Model,
    stack: Vec<usize>,
    queued: BitSet,
    supported: BitSet,
    removed: Vec<usize>,
}

impl<'a> Search<'a> {
    fn new(model: &'a Model) -> Self {
        Self {
            model,
            stack: Vec::new(),
            queued: BitSet::new(model.initial.len()),
            supported: BitSet::new(model.ids.len()),
            removed: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.stack.clear();
        self.queued.clear();
    }

    fn enqueue(&mut self, cell: usize) {
        if self.queued.insert(cell) {
            self.stack.push(cell);
        }
    }

    /// AC-3 to a fixpoint over the queued cells.
    fn propagate(
        &mut self,
        domains: &mut [BitSet],
        stats: &mut WfcStats,
        limits: Limits,
    ) -> Result<(), Stop> {
        while let Some(cell) = self.stack.pop() {
            self.queued.remove(cell);
            for direction in Direction::ALL {
                let Some(next) = self.model.neighbor(cell, direction) else {
                    continue;
                };
                if stats.propagation_steps >= limits.max_propagation_steps {
                    return Err(Stop::Budget);
                }
                stats.propagation_steps += 1;

                self.supported.clear();
                let rules = &self.model.allowed[direction.index()];
                for tile in domains[cell].iter_ones() {
                    for neighbour in rules[tile].iter_ones() {
                        self.supported.insert(neighbour);
                    }
                }
                self.removed.clear();
                self.removed.extend(
                    domains[next]
                        .iter_ones()
                        .filter(|&tile| !self.supported.contains(tile)),
                );
                if self.removed.is_empty() {
                    continue;
                }
                for &tile in &self.removed {
                    domains[next].remove(tile);
                }
                stats.removals += self.removed.len() as u64;
                if domains[next].is_empty() {
                    return Err(Stop::Contradiction(next));
                }
                self.enqueue(next);
            }
        }
        Ok(())
    }
}
