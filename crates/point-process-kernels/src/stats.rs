//! Point-pattern statistics over positions in a rectangular window.
//!
//! The estimators follow shader-lab#42's prototype (`exp_scatter.py`), except
//! that g(r) and Ripley's K use the translation edge correction
//! `1 / ((W - |dx|) (H - |dy|))`, so a Poisson pattern measures `g ≈ 1` and
//! `L(r) ≈ r` up to the window size instead of falling off near the edges.

use core::f64::consts::PI;

use crate::index::GridIndex;
use crate::window::{PointProcessError, Window, require};

/// Summary of nearest-neighbour distances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestNeighbourSummary {
    pub count: usize,
    pub min: f64,
    pub mean: f64,
    /// Coefficient of variation: population standard deviation over mean.
    pub cv: f64,
}

fn bounds(points: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    points.iter().fold(
        ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
        |(lo, hi), p| {
            (
                [lo[0].min(p[0]), lo[1].min(p[1])],
                [hi[0].max(p[0]), hi[1].max(p[1])],
            )
        },
    )
}

/// The distance from every point to its nearest other point, in input order;
/// empty with fewer than two points. No edge correction.
#[must_use]
pub fn nearest_neighbour_distances(points: &[[f64; 2]]) -> Vec<f64> {
    if points.len() < 2 {
        return Vec::new();
    }
    let (lo, hi) = bounds(points);
    let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let n = points.len() as f64;
    // About one point per cell for spread-out patterns; never more than
    // sqrt(n) cells along the extent, so collinear points stay cheap.
    let area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
    let mut cell = (area / n).sqrt().max(extent / n.sqrt());
    if !(cell.is_finite() && cell > 0.0) {
        cell = 1.0;
    }
    let index = GridIndex::new(points, cell);
    let max_ring = (extent / cell).ceil() as i64 + 1;
    (0..points.len())
        .map(|i| index.nearest_other(i, max_ring).map_or(0.0, f64::sqrt))
        .collect()
}

/// Count, minimum, mean and coefficient of variation of the
/// nearest-neighbour distances; `None` with fewer than two points.
#[must_use]
pub fn nearest_neighbour_summary(points: &[[f64; 2]]) -> Option<NearestNeighbourSummary> {
    let d = nearest_neighbour_distances(points);
    if d.is_empty() {
        return None;
    }
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let variance = d.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    Some(NearestNeighbourSummary {
        count: d.len(),
        min: d.iter().copied().fold(f64::INFINITY, f64::min),
        mean,
        cv: variance.sqrt() / mean,
    })
}

/// Unordered pairs closer than `radius`: spacing violations of a hard-core
/// pattern.
#[must_use]
pub fn close_pairs(points: &[[f64; 2]], radius: f64) -> usize {
    if !(radius.is_finite() && radius > 0.0) {
        return 0;
    }
    let index = GridIndex::new(points, radius);
    let mut count = 0;
    for (i, p) in points.iter().enumerate() {
        index.for_each_within(*p, radius, |j, _| {
            if j > i {
                count += 1;
            }
        });
    }
    count
}

/// Calls `f(d, weight)` for every ordered pair closer than `r_max`, with the
/// translation edge-correction weight `1 / ((W - |dx|) (H - |dy|))`.
fn weighted_pairs(points: &[[f64; 2]], window: &Window, r_max: f64, mut f: impl FnMut(f64, f64)) {
    let [w, h] = window.size();
    let index = GridIndex::new(points, r_max);
    for (i, p) in points.iter().enumerate() {
        index.for_each_within(*p, r_max, |j, d2| {
            if j != i {
                let q = points[j];
                let overlap = (w - (q[0] - p[0]).abs()) * (h - (q[1] - p[1]).abs());
                f(d2.sqrt(), 1.0 / overlap);
            }
        });
    }
}

fn check_pairs(points: &[[f64; 2]], window: &Window, r_max: f64) -> Result<(), PointProcessError> {
    window.validate()?;
    let [w, h] = window.size();
    require(
        r_max.is_finite() && r_max > 0.0 && r_max < w.min(h),
        "r_max",
    )?;
    require(points.len() >= 2, "points")
}

/// Pair correlation g(r) in `bins` equal bins over `[0, r_max)`, as
/// `[bin centre, g]`, with translation edge correction. `r_max` must be
/// below the window's shorter side; points are assumed inside the window.
///
/// # Errors
/// [`PointProcessError::InvalidParameter`] for an invalid `r_max`, zero
/// bins or fewer than two points; [`PointProcessError::InvalidWindow`].
pub fn pair_correlation(
    points: &[[f64; 2]],
    window: &Window,
    r_max: f64,
    bins: usize,
) -> Result<Vec<[f64; 2]>, PointProcessError> {
    check_pairs(points, window, r_max)?;
    require(bins > 0, "bins")?;
    let mut sums = vec![0.0; bins];
    let width = r_max / bins as f64;
    weighted_pairs(points, window, r_max, |d, weight| {
        let bin = ((d / width) as usize).min(bins - 1);
        sums[bin] += weight;
    });
    let n = points.len() as f64;
    let scale = window.area() * window.area() / (n * (n - 1.0));
    Ok(sums
        .iter()
        .enumerate()
        .map(|(b, sum)| {
            let (r0, r1) = (b as f64 * width, (b + 1) as f64 * width);
            [(r0 + r1) / 2.0, scale * sum / (PI * (r1 * r1 - r0 * r0))]
        })
        .collect())
}

/// Ripley's L(r) = sqrt(K(r) / pi) at each radius, with translation edge
/// correction; `L(r) ≈ r` for a Poisson pattern, below it for regular and
/// above it for clustered patterns.
///
/// # Errors
/// As [`pair_correlation`], for the largest radius; radii must be positive.
pub fn ripley_l(
    points: &[[f64; 2]],
    window: &Window,
    radii: &[f64],
) -> Result<Vec<f64>, PointProcessError> {
    require(!radii.is_empty() && radii.iter().all(|r| *r > 0.0), "radii")?;
    let r_max = radii.iter().copied().fold(0.0, f64::max);
    check_pairs(points, window, r_max)?;
    let mut sums = vec![0.0; radii.len()];
    weighted_pairs(points, window, r_max, |d, weight| {
        for (sum, r) in sums.iter_mut().zip(radii) {
            if d < *r {
                *sum += weight;
            }
        }
    });
    let n = points.len() as f64;
    let scale = window.area() * window.area() / (n * (n - 1.0));
    Ok(sums.iter().map(|s| (scale * s / PI).sqrt()).collect())
}

/// Maximum of the point periodogram, excluding the 3 x 3 frequencies around
/// DC: points are binned onto a `resolution`² grid over the window and
/// `|DFT|² / n` is taken. Poisson patterns sit near `ln(resolution²)`-ish
/// noise maxima (about 9 at 256 for 2,600 points); lattices show spikes.
///
/// Uses a separable direct DFT: `O(resolution³)` work.
///
/// # Errors
/// [`PointProcessError::InvalidParameter`] for a resolution outside
/// `4..=1024` or no points; [`PointProcessError::InvalidWindow`].
pub fn lattice_peak(
    points: &[[f64; 2]],
    window: &Window,
    resolution: usize,
) -> Result<f64, PointProcessError> {
    window.validate()?;
    require((4..=1024).contains(&resolution), "resolution")?;
    require(!points.is_empty(), "points")?;
    let n = resolution;
    let [w, h] = window.size();
    let mut image = vec![0.0_f64; n * n];
    for p in points {
        let bin = |v: f64, lo: f64, size: f64| {
            let b = ((v - lo) / size * n as f64).floor();
            if b < 0.0 { 0 } else { (b as usize).min(n - 1) }
        };
        let (x, y) = (bin(p[0], window.min[0], w), bin(p[1], window.min[1], h));
        image[y * n + x] += 1.0;
    }
    let twiddle: Vec<(f64, f64)> = (0..n)
        .map(|m| {
            let angle = -2.0 * PI * m as f64 / n as f64;
            (angle.cos(), angle.sin())
        })
        .collect();
    // Rows: A[y][kx] = sum_x image[y][x] e^{-2 pi i kx x / n}.
    let mut rows = vec![(0.0, 0.0); n * n];
    for y in 0..n {
        let row = &image[y * n..(y + 1) * n];
        for kx in 0..n {
            let (mut re, mut im) = (0.0, 0.0);
            for (x, v) in row.iter().enumerate() {
                if *v != 0.0 {
                    let (c, s) = twiddle[(kx * x) % n];
                    re += v * c;
                    im += v * s;
                }
            }
            rows[y * n + kx] = (re, im);
        }
    }
    let near_dc = |k: usize| k == 0 || k == 1 || k == n - 1;
    let mut peak = 0.0_f64;
    for kx in 0..n {
        for ky in 0..n {
            if near_dc(kx) && near_dc(ky) {
                continue;
            }
            let (mut re, mut im) = (0.0, 0.0);
            for y in 0..n {
                let (ar, ai) = rows[y * n + kx];
                let (c, s) = twiddle[(ky * y) % n];
                re += ar * c - ai * s;
                im += ar * s + ai * c;
            }
            peak = peak.max(re * re + im * im);
        }
    }
    Ok(peak / points.len() as f64)
}
