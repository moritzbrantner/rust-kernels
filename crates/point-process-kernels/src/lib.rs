//! Order-independent 2D point processes and point-pattern statistics.
//!
//! Every process is a pure function of `(key, window, parameters)`: each
//! random decision is a [`hash_kernels`] cell hash of a global integer cell,
//! a candidate index and a fixed stream, never a stream consumed in
//! enumeration order. Windows are half-open (`min <= p < max`), so windows
//! that tile a region return disjoint sets whose union is, bit for bit, the
//! set of the whole region, in any order and for any chunk size.
//!
//! Processes ([`process`], [`cluster`]):
//! - [`jittered_grid`]: one jittered point per global cell;
//! - [`matern_ii`]: Matérn type-II hard-core thinning of hashed candidates;
//! - [`priority_dart_throwing`]: bounded-rounds greedy maximal independent set
//!   by hashed priority (Blelloch et al. 2012) over several candidates per
//!   cell, about 93 % of sequential Bridson density with no seam violations;
//! - [`thomas`] and [`matern_cluster`]: Neyman–Scott cluster processes with
//!   optional hard-core thinning.
//!
//! Each returned [`Point`] carries a stable [`PointId`] (`cell`, `k`) and a
//! hashed LOD `rank`; [`lod_subset`] keeps nested subsets. A density callback
//! (probability in `[0, 1]` at a position: slope, masks, ecology) thins
//! candidates before any conflict resolution; it must be a pure function of
//! the position so chunks agree.
//!
//! Discrete decisions (candidate existence, child counts, conflicts and
//! priorities) use integer hashes and correctly rounded IEEE arithmetic only
//! (no `exp`, `ln`, `sin` or `cos`), so point sets are bitwise identical on
//! every platform. The density callback is the consumer's responsibility.
//!
//! Statistics ([`stats`]): nearest-neighbour summaries, close pairs, pair
//! correlation g(r) and Ripley's L with translation edge correction, and the
//! lattice peak of the point periodogram.

mod index;

pub mod cluster;
pub mod process;
pub mod stats;
pub mod window;

pub use cluster::{ClusterProcess, matern_cluster, thomas};
pub use process::{
    DartThrowing, DartThrowingOutput, jittered_grid, lod_subset, matern_ii, priority_dart_throwing,
};
pub use stats::{
    NearestNeighbourSummary, close_pairs, lattice_peak, nearest_neighbour_distances,
    nearest_neighbour_summary, pair_correlation, ripley_l,
};
pub use window::{Point, PointId, PointProcessError, Window};
