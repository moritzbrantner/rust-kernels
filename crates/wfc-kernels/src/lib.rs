//! Deterministic Wave Function Collapse kernels.
//!
//! [`simple_tiled`] solves the 2D simple-tiled model (Gumin's
//! `SimpleTiledModel`): a finite rectangular grid, stable tile ids with
//! positive integer weights, four-direction allowed-adjacency relations and
//! optional fixed cell domains. Observation uses the minimum-remaining-values
//! heuristic, candidates are drawn by integer-weighted sampling from
//! `hash-kernels` counter-based keys, and propagation runs arc consistency to a
//! fixpoint. The result is a complete, locally compatible grid or an explicit
//! failure that distinguishes a proved contradiction from an exhausted budget;
//! a partial grid is never returned.
//!
//! The kernel is domain-neutral: tile meaning, traversability, connectivity
//! and rendering belong to callers.

pub mod simple_tiled;

pub use simple_tiled::{
    Adjacency, Direction, ExhaustedBy, FixedDomain, Limits, MAX_CELLS, MAX_DOMAIN_BITS, MAX_TILES,
    Tile, TileGrid, TiledProblem, WfcInputError, WfcOutcome, WfcReport, WfcStats, solve,
};
