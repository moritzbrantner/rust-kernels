//! Closest points of a segment and a disjoint triangle without solving every edge.
//!
//! The full solve compares five candidate pairs: each segment endpoint against the triangle and
//! the segment against each edge, keeping the first pair of least *computed* squared distance.
//! For a capsule over terrain an endpoint pair nearly always wins and most edge solves (a dozen
//! divisions each) are wasted. [`closest_separated`] takes the nearer endpoint's computed pair
//! and proves from it which edge solves cannot compute a smaller distance.
//!
//! # Argument
//!
//! `u = 2^-53`, and `S` (`scale`) bounds every input coordinate's magnitude. Let `e` be the
//! nearer endpoint, `d` the exact vector to the other one, `f` the *computed* closest triangle
//! point of `e` (nothing below assumes it is accurate), `v = fl(e - f)`, `V = |v|`, and
//! `eta = 2^-44 S = 512 u S`. Checked, with `4 eta < V <= 4 S`:
//!
//! 1. `v . (f - k) >= -eta V` for each corner `k`: the triangle lies behind the plane through
//!    `f` across `v`. Rounding perturbs a computed product by at most `4.1 u V |f - k|`, and
//!    `|f - k| <= V + |e - k| <= 7.5 S`, so exactly it is at least `-1.07 eta V`, and by
//!    convexity so is `v . (f - r)` for every triangle point `r`.
//! 2. `v . d >= V |d| / 16`: the segment leaves that plane (rounding under `100 u` of it, so
//!    exactly `>= V |d| / 16.1`). A single-point segment has `d = 0`.
//! 3. Per skipped edge: the distance `m` from `f` to the edge's line has
//!    `m^2 > 16 eta (V + 256 eta)`. The cross product behind it is off by less than `60 u S` in
//!    `m`, under 0.2% of the least `m` that passes, `64 eta`.
//!
//! *An edge solve computes no smaller squared distance.* Its two points are
//! `fl(e' + fl(e'' - e') s)` with a clamped, finite `s` in `[0, 1]`, however inaccurate, so each
//! is within `5 u S` per coordinate of an exact point `l` of the segment and `r` of the edge, and
//! their computed squared distance is at least `(|l - r| - 18 u S)^2 (1 - 6 u)`. The endpoint's
//! is at most `V^2 (1 + 4 u)`. So it suffices that `|l - r| >= V + kappa` with
//! `kappa = 43 u S < 0.09 eta`, which includes the `u V` between `v` and the exact `e - f`.
//! Write `l = e + s d` and `y = f - r`, `|y| >= m`. Then
//!
//! `|v + s d + y|^2 - V^2 = 2 s v.d + 2 v.y + |s d + y|^2`
//!
//! where `2 v.y >= -2.14 eta V`, and `(V + kappa)^2 - V^2 < 0.2 eta V` as `V > 4 eta`. The other
//! two terms must exceed the sum, `2.4 eta V`:
//!
//! - when `s |d| <= m / 2`, `|s d + y|^2 >= m^2 / 4 > 3.9 eta V`;
//! - otherwise `2 s v.d >= m (v.d) / |d| >= m V / 16.1 > 3.9 eta V`, from `m > 63.8 eta`.
//!
//! *The segment misses the triangle.* For any `l`, `r`: `v . (l - r) >= V^2 (1 - u) - 1.07 eta V
//! > 0` as `V > 4 eta`, so they are at least `2.9 eta` apart.
//!
//! *Underflow and overflow.* `S` in `[2^-101, 2^101]`, `V > 4 eta >= 2^-143`, `d` zero or longer
//! than `2^-300`, and skipped edges longer than `2^-300` keep every product compared above far
//! inside the normal range (the least, a squared cross product, is over `2^-900`), and what
//! smaller terms lose (`2^-1074` each) far below `u` times the margins.

use crate::{
    math3::{Vec3, cross, dot, is_finite, sub},
    primitive3::{closest_point_triangle, closest_segment_points},
};

/// The scales for which [`closest_separated`] can certify anything: `2^-101..=2^101`.
const LEAST_SCALE: f64 = f64::from_bits((1023 - 101) << 52);
const GREATEST_SCALE: f64 = f64::from_bits((1023 + 101) << 52);
/// Squared lengths below this (`2^-600`) are left to the full solve.
const LEAST_SQUARE: f64 = f64::from_bits((1023 - 600) << 52);
/// `eta / S`, `2^-44`.
const RELATIVE_MARGIN: f64 = f64::from_bits((1023 - 44) << 52);

/// Closest points on the segment `p`–`q` and on `triangle`, and their squared distance: bit for
/// bit what [`crate::triangle_mesh::closest_segment_triangle`] returns, and only when the
/// segment certainly does not cross the triangle. `None` when that is not proven cheaply; the
/// caller then runs the crossing test and the full solve. `scale` must bound the magnitude of
/// every coordinate; an infinite scale certifies nothing.
#[inline]
pub(crate) fn closest_separated(
    p: Vec3,
    q: Vec3,
    triangle: [Vec3; 3],
    scale: f64,
) -> Option<(Vec3, Vec3, f64)> {
    // Every condition is written so that a NaN certifies nothing.
    if !(LEAST_SCALE..=GREATEST_SCALE).contains(&scale) {
        return None;
    }
    let [a, b, c] = triangle;
    let on_p = closest_point_triangle(p, a, b, c);
    // A sphere's two endpoints are one.
    let on_q = if p == q {
        on_p
    } else {
        closest_point_triangle(q, a, b, c)
    };
    if !is_finite(on_p) || !is_finite(on_q) {
        return None;
    }
    let (from_p, from_q) = (sub(p, on_p), sub(q, on_q));
    let (square_p, square_q) = (dot(from_p, from_p), dot(from_q, from_q));
    // Ties keep `p`, which the full solve considers first.
    let (end, on, v, square, d) = if square_q < square_p {
        (q, on_q, from_q, square_q, sub(p, q))
    } else {
        (p, on_p, from_p, square_p, sub(q, p))
    };
    let distance = square.sqrt();
    let eta = RELATIVE_MARGIN * scale;
    let (climb, length_squared) = (dot(v, d), dot(d, d));
    let leaves = d == [0.0; 3]
        || (length_squared >= LEAST_SQUARE
            && climb >= 0.0
            && climb * climb >= square * length_squared * (1.0 / 256.0));
    if !(leaves && distance > 4.0 * eta && distance <= 4.0 * scale) {
        return None;
    }
    let to = [sub(on, a), sub(on, b), sub(on, c)];
    let behind = -eta * distance;
    if !(dot(v, to[0]) >= behind && dot(v, to[1]) >= behind && dot(v, to[2]) >= behind) {
        return None;
    }
    let clear = 16.0 * eta * (distance + 256.0 * eta);
    let mut best = (end, on, square);
    for (from_e0, e0, e1) in [(to[0], a, b), (to[1], b, c), (to[2], c, a)] {
        let edge = sub(e1, e0);
        let area = cross(from_e0, edge);
        let edge_squared = dot(edge, edge);
        if edge_squared >= LEAST_SQUARE && dot(area, area) > clear * edge_squared {
            continue;
        }
        let (left, right) = closest_segment_points(p, q, e0, e1)?;
        let delta = sub(left, right);
        let edge_square = dot(delta, delta);
        if edge_square < best.2 {
            best = (left, right, edge_square);
        }
    }
    Some(best)
}

#[cfg(test)]
#[path = "segment_separation_tests.rs"]
mod tests;
