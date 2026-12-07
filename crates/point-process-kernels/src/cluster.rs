//! Neyman–Scott cluster processes: Thomas and Matérn clusters.

use hash_kernels::cell_hash2;

use crate::process::{Candidate, Conflicts, point, stream};
use crate::window::{
    CellRange, Point, PointId, PointProcessError, Window, keep_probability, require, unit32,
};

const TAG_PARENT: u32 = 4;
const TAG_CHILD: u32 = 5;
const TAG_OFFSET: u32 = 6;

/// `sqrt(3)`, so a sum of four uniforms has unit variance after scaling.
const SQRT_3: f64 = 1.732_050_807_568_877_2;
/// Rejection tries for a uniform point in the unit disc (all fail with
/// probability `(1 - pi/4)^16`, about `2e-11`; the child is then dropped).
const DISC_TRIES: u32 = 16;

/// Parameters shared by [`thomas`] and [`matern_cluster`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterProcess {
    /// Side of the global parent cells.
    pub parent_spacing: f64,
    /// Probability in `[0, 1]` that a parent cell holds a parent (uniform in
    /// the cell).
    pub parent_probability: f64,
    /// Upper bound on children per parent, `1..=4096`.
    pub max_children: u32,
    /// Mean children per parent in `(0, max_children]`; counts are
    /// `Binomial(max_children, mean_children / max_children)`, which tends
    /// to Poisson as `max_children` grows.
    pub mean_children: f64,
    /// Thomas: the standard deviation of a child's offset per axis. Matérn:
    /// the radius of the disc children are uniform in.
    pub spread: f64,
    /// Optional hard-core distance: Matérn II thinning of the children by
    /// hashed priority, so no two kept children are closer.
    pub min_spacing: Option<f64>,
}

impl ClusterProcess {
    fn validate(&self) -> Result<(), PointProcessError> {
        require(
            self.parent_spacing.is_finite() && self.parent_spacing > 0.0,
            "parent_spacing",
        )?;
        require(
            (0.0..=1.0).contains(&self.parent_probability),
            "parent_probability",
        )?;
        require((1..=4096).contains(&self.max_children), "max_children")?;
        require(
            self.mean_children > 0.0 && self.mean_children <= f64::from(self.max_children),
            "mean_children",
        )?;
        require(self.spread.is_finite() && self.spread >= 0.0, "spread")?;
        if let Some(spacing) = self.min_spacing {
            require(spacing.is_finite() && spacing > 0.0, "min_spacing")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Offspring {
    /// Irwin–Hall(4) offsets per axis: mean 0, variance `spread^2`, bounded
    /// by `2 * sqrt(3) * spread`.
    Thomas,
    /// Uniform in a disc of radius `spread`.
    Disc,
}

/// Thomas cluster process: hashed parents per global cell, children offset
/// by an approximately Gaussian displacement of standard deviation `spread`
/// per axis, thinned by `density` and optionally by `min_spacing`.
///
/// Offsets are Irwin–Hall sums of four uniforms (exact variance, bounded at
/// `2 * sqrt(3) * spread`) rather than Box–Muller, so no transcendental
/// function enters and point sets are bitwise identical on every platform.
///
/// # Errors
/// [`PointProcessError`] for an invalid window or parameter, or a window too
/// large for one call.
pub fn thomas(
    key: u64,
    window: Window,
    params: &ClusterProcess,
    density: impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Point>, PointProcessError> {
    clusters(key, window, params, Offspring::Thomas, &density)
}

/// Matérn cluster process: hashed parents per global cell, children uniform
/// in a disc of radius `spread`, thinned by `density` and optionally by
/// `min_spacing`.
///
/// # Errors
/// [`PointProcessError`] for an invalid window or parameter, or a window too
/// large for one call.
pub fn matern_cluster(
    key: u64,
    window: Window,
    params: &ClusterProcess,
    density: impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Point>, PointProcessError> {
    clusters(key, window, params, Offspring::Disc, &density)
}

fn offset(key: u64, cell: [i32; 2], child: u32, kind: Offspring, spread: f64) -> Option<[f64; 2]> {
    match kind {
        Offspring::Thomas => {
            let axis = |half: u32| {
                let h = cell_hash2(key, cell[0], cell[1], stream(TAG_OFFSET, 2 * child + half));
                let sum = unit32(h[0]) + unit32(h[1]) + unit32(h[2]) + unit32(h[3]);
                (sum - 2.0) * SQRT_3 * spread
            };
            Some([axis(0), axis(1)])
        }
        Offspring::Disc => (0..DISC_TRIES / 2).find_map(|pair| {
            let h = cell_hash2(
                key,
                cell[0],
                cell[1],
                stream(TAG_OFFSET, child * (DISC_TRIES / 2) + pair),
            );
            [(h[0], h[1]), (h[2], h[3])].into_iter().find_map(|(a, b)| {
                let (x, y) = (2.0 * unit32(a) - 1.0, 2.0 * unit32(b) - 1.0);
                (x * x + y * y < 1.0).then_some([x * spread, y * spread])
            })
        }),
    }
}

fn clusters(
    key: u64,
    window: Window,
    params: &ClusterProcess,
    kind: Offspring,
    density: &impl Fn([f64; 2]) -> f64,
) -> Result<Vec<Point>, PointProcessError> {
    window.validate()?;
    params.validate()?;
    let reach = match kind {
        Offspring::Thomas => 2.0 * SQRT_3 * params.spread,
        Offspring::Disc => params.spread,
    };
    let margin = reach + params.min_spacing.unwrap_or(0.0);
    let range = CellRange::covering(
        &window,
        margin,
        params.parent_spacing,
        u64::from(params.max_children),
    )?;
    let child_threshold = params.mean_children / f64::from(params.max_children) * 4_294_967_296.0;

    let mut children = Vec::new();
    for (cx, cy) in range.cells() {
        let h = cell_hash2(key, cx, cy, stream(TAG_PARENT, 0));
        if unit32(h[2]) >= params.parent_probability {
            continue;
        }
        let parent = [
            (f64::from(cx) + unit32(h[0])) * params.parent_spacing,
            (f64::from(cy) + unit32(h[1])) * params.parent_spacing,
        ];
        for child in 0..params.max_children {
            let t = cell_hash2(key, cx, cy, stream(TAG_CHILD, child));
            if f64::from(t[0]) >= child_threshold {
                continue;
            }
            let Some(d) = offset(key, [cx, cy], child, kind, params.spread) else {
                continue;
            };
            let position = [parent[0] + d[0], parent[1] + d[1]];
            if unit32(t[1]) < keep_probability(density(position)) {
                children.push(Candidate {
                    id: PointId {
                        cell: [cx, cy],
                        k: child,
                    },
                    position,
                    priority: t[2],
                });
            }
        }
    }

    let keep: Vec<bool> = match params.min_spacing {
        None => vec![true; children.len()],
        Some(spacing) => {
            let positions: Vec<[f64; 2]> = children.iter().map(|c| c.position).collect();
            let conflicts = Conflicts::new(&positions, spacing);
            children
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    !window.contains(c.position)
                        || conflicts.of(i).iter().all(|&j| !children[j].beats(c))
                })
                .collect()
        }
    };
    let mut points: Vec<Point> = children
        .iter()
        .zip(keep)
        .filter(|(c, keep)| *keep && window.contains(c.position))
        .map(|(c, _)| point(key, c.id, c.position))
        .collect();
    points.sort_unstable_by_key(|p| p.id);
    Ok(points)
}
