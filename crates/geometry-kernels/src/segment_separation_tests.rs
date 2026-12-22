//! Differential fuzz of [`closest_separated`] against the crossing test and the full solve, with
//! inputs placed at the thresholds of its error argument.

use super::*;
use crate::{
    math3::{add, length, scale},
    ray_triangle::segment_triangle_f64,
    triangle_mesh::closest_segment_triangle,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn below(&mut self, n: u64) -> usize {
        ((self.next() >> 20) % n) as usize
    }
    /// Uniform in `low..high`.
    fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() as f64 / (1_u64 << 53) as f64)
    }
    /// `10^low..10^high`, uniform in the exponent.
    fn magnitude(&mut self, low: f64, high: f64) -> f64 {
        10.0_f64.powf(self.range(low, high))
    }
    fn vector(&mut self, size: f64) -> Vec3 {
        [(); 3].map(|()| self.range(-size, size))
    }
}

/// Heightfield cells (tiny to huge heights), general triangles and slivers.
fn triangle(rng: &mut Rng) -> [Vec3; 3] {
    let far = [0.0, 1.0, 1e3, -3e4, 1e7][rng.below(5)];
    let origin = rng.vector(1.0).map(|x| x + far);
    match rng.below(4) {
        0 | 1 => {
            let (dx, dz) = if rng.below(2) == 0 {
                (1.0, 1.0)
            } else {
                (rng.magnitude(-3.0, 2.0), rng.magnitude(-3.0, 2.0))
            };
            let steep = [0.0, 0.3, 2.0, 50.0, 1e5][rng.below(5)];
            let [x, y, z] = origin;
            let mut height = || y + rng.range(-steep, steep);
            let (a, b) = ([x, height(), z], [x + dx, height(), z]);
            let (c, d) = ([x, height(), z + dz], [x + dx, height(), z + dz]);
            [[a, c, d], [a, d, b], [a, c, b], [b, c, d]][rng.below(4)]
        }
        2 => {
            let size = rng.magnitude(-3.0, 3.0);
            [(); 3].map(|()| add(origin, rng.vector(size)))
        }
        _ => {
            let (along, thin) = (rng.vector(1.0), rng.magnitude(-9.0, -1.0));
            let c = add(scale(along, rng.range(-1.0, 2.0)), rng.vector(thin));
            [origin, add(origin, along), add(origin, c)]
        }
    }
}

type Pair = (Vec3, Vec3, f64);

/// What the kernels did before: `None` when the segment crosses the triangle.
fn full(p: Vec3, q: Vec3, triangle: [Vec3; 3]) -> Option<Pair> {
    if segment_triangle_f64(p, q, triangle).is_some() {
        return None;
    }
    let (left, right) = closest_segment_triangle(p, q, triangle)?;
    let delta = sub(left, right);
    Some((left, right, dot(delta, delta)))
}

fn bits((left, right, square): Pair) -> ([u64; 3], [u64; 3], u64) {
    (
        left.map(f64::to_bits),
        right.map(f64::to_bits),
        square.to_bits(),
    )
}

#[test]
fn certified_closest_points_are_the_full_solves_bit_for_bit() {
    let mut rng = Rng(0x5eed_0275);
    let cases = 400_000;
    let (mut certified, mut close_calls) = (0, 0);
    for case in 0..cases {
        let t = triangle(&mut rng);
        let [a, b, c] = t;
        let across = cross(sub(b, a), sub(c, a));
        let area = length(across);
        if area == 0.0 {
            continue;
        }
        let normal = scale(across, if rng.below(4) == 0 { -1.0 } else { 1.0 } / area);
        let bound = t.into_iter().flatten().map(f64::abs).fold(1e-30, f64::max);
        let eta = RELATIVE_MARGIN * bound;
        // How far the capsule's centre line is from the surface: a character's radius, or
        // around the least distance that certifies.
        let gap = match rng.below(4) {
            0 => eta * rng.range(0.0, 16.0),
            1 => rng.magnitude(-9.0, 1.0),
            _ => rng.range(0.2, 0.6),
        };
        // A point inside, on an edge or on a corner, moved across the edge by around the least
        // distance at which that edge's solve is skipped.
        let least = (16.0 * eta * (gap + 256.0 * eta)).sqrt();
        let (e0, e1, e2) = [(a, b, c), (b, c, a), (c, a, b)][rng.below(3)];
        let edge = sub(e1, e0);
        let inward = cross(normal, edge);
        let inward = scale(inward, dot(inward, sub(e2, e0)).signum() / length(inward));
        let along = [0.0, 1.0, 0.5, rng.range(0.0, 1.0), rng.range(-0.1, 1.1)][rng.below(5)];
        let aside = match rng.below(5) {
            0 => 0.0,
            1 => least * rng.range(-3.0, 3.0),
            2 => eta * rng.range(-100.0, 100.0),
            3 => 8.0 * f64::EPSILON * bound * rng.range(-1.0, 1.0),
            _ => rng.range(-0.5, 0.5),
        };
        let on = add(e0, add(scale(edge, along), scale(inward, aside)));
        let away = if rng.below(3) == 0 {
            // Off the edge rather than the face.
            let v = add(normal, scale(inward, rng.range(-20.0, 0.0)));
            scale(v, 1.0 / length(v))
        } else {
            normal
        };
        let p = add(on, scale(away, gap));
        // Upright, a sphere, nearly along the plane (around the least climb), or anywhere.
        let half = if rng.below(4) == 0 {
            rng.magnitude(-12.0, 2.0)
        } else {
            1.1
        };
        let direction = match rng.below(5) {
            0 | 1 => [0.0, 1.0, 0.0],
            2 => [0.0; 3],
            3 => {
                let v = rng.vector(1.0);
                let level = sub(v, scale(away, dot(v, away)));
                let climb = [0.0625, 0.0, 1e-9][rng.below(3)] * rng.range(0.9, 1.1);
                add(scale(level, 1.0 / length(level)), scale(away, climb))
            }
            _ => rng.vector(1.0),
        };
        let q = add(p, scale(direction, half));
        let (p, q) = if rng.below(4) == 0 { (q, p) } else { (p, q) };
        // The whole problem near either end of the range of scales.
        let power = [0, 0, 0, 0, -90, -60, 60, 75][rng.below(8)];
        let resize = |v: Vec3| scale(v, 2.0_f64.powi(power));
        let (p, q, t) = (resize(p), resize(q), t.map(resize));
        let greatest = t.into_iter().chain([p, q]).flatten().map(f64::abs);
        let greatest = greatest.fold(0.0, f64::max);
        let Some(actual) = closest_separated(p, q, t, greatest) else {
            continue;
        };
        certified += 1;
        close_calls += u32::from(aside.abs() < 4.0 * least);
        let expected = full(p, q, t).expect("a certified segment misses the triangle");
        assert_eq!(
            bits(actual),
            bits(expected),
            "case {case}: {p:?} {q:?} {t:?}"
        );
    }
    println!("{certified} of {cases} certified, {close_calls} beside an edge");
    assert!(certified > cases / 3, "{certified} certified");
    assert!(close_calls > cases / 10, "{close_calls} beside an edge");
}

#[test]
fn unusable_scales_and_coordinates_certify_nothing() {
    let t = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let (p, q) = ([0.25, 0.5, 0.25], [0.25, 1.5, 0.25]);
    assert_eq!(
        closest_separated(p, q, t, 2.0),
        Some((p, [0.25, 0.0, 0.25], 0.25))
    );
    for scale in [0.0, 1e-40, 1e40, f64::INFINITY, f64::NAN] {
        assert_eq!(closest_separated(p, q, t, scale), None, "{scale}");
    }
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(closest_separated([0.25, bad, 0.25], q, t, 2.0), None);
        assert_eq!(closest_separated(p, [bad, 1.5, 0.25], t, 2.0), None);
    }
    // Crossing, and touching with an endpoint.
    assert_eq!(closest_separated([0.25, -0.5, 0.25], q, t, 2.0), None);
    assert_eq!(closest_separated([0.25, 0.0, 0.25], q, t, 2.0), None);
}
