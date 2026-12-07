//! Value and gradient noise on a hash-keyed [`Lattice`], in `f64` and in
//! `f32` with the operation order of their WGSL twins.
//!
//! Both read the top bits of lane 0 of [`Lattice::hash2`] /
//! [`Lattice::hash3`] and interpolate with the quintic fade
//! `t³ (t (6t − 15) + 10)` and `lerp(a, b, t) = a + (b − a) t`, evaluated left
//! to right with no fused multiply-add. Neither uses a transcendental
//! function, so `f32` results stay within about 1e-6 of a GPU's (measured
//! 1.5e-6 on NVIDIA in shader-lab#42). The `f64` variants quantise corner
//! values exactly like the `f32` ones, so the two differ only by
//! interpolation rounding.
//!
//! WGSL twin of [`gradient2_f32`], given `k = stream_key(key, NOISE_STREAM)`
//! as two `u32` uniforms:
//!
//! ```text
//! let fl = floor(p); let i = vec2<i32>(fl); let f = p - fl;
//! corner c: h = pcg4d(vec4<u32>(bitcast<u32>(c.x), bitcast<u32>(c.y), k_lo, k_hi)).x;
//!           g = G8[h >> 29u]; n = g.x * d.x + g.y * d.y;
//! u = fade(f); a = n00 + (n10 - n00) * u.x; b = n01 + (n11 - n01) * u.x;
//! return (a + (b - a) * u.y) * 1.4142135;
//! ```

use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use crate::Lattice;

const DIAGONAL_F32: f32 = core::f32::consts::FRAC_1_SQRT_2;
const SQRT_2_F32: f32 = core::f32::consts::SQRT_2;

/// The 8 gradients of the 2D gradient noise, indexed by the top 3 hash bits:
/// the axes, then the diagonals.
const GRADIENTS_2D: [[f64; 2]; 8] = [
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [-FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
    [-FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
];

const GRADIENTS_2D_F32: [[f32; 2]; 8] = [
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [DIAGONAL_F32, DIAGONAL_F32],
    [-DIAGONAL_F32, DIAGONAL_F32],
    [DIAGONAL_F32, -DIAGONAL_F32],
    [-DIAGONAL_F32, -DIAGONAL_F32],
];

/// The 16 gradients of the 3D gradient noise (Perlin 2002's 12 cube edges
/// plus 4 repeats), indexed by the top 4 hash bits.
const GRADIENTS_3D: [[i8; 3]; 16] = [
    [1, 1, 0],
    [-1, 1, 0],
    [1, -1, 0],
    [-1, -1, 0],
    [1, 0, 1],
    [-1, 0, 1],
    [1, 0, -1],
    [-1, 0, -1],
    [0, 1, 1],
    [0, -1, 1],
    [0, 1, -1],
    [0, -1, -1],
    [1, 1, 0],
    [-1, 1, 0],
    [0, -1, 1],
    [0, -1, -1],
];

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn fade_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Corner value in `[-1, 1)` from the top 24 bits.
#[inline]
fn corner_value(h: u32) -> f64 {
    f64::from(h >> 8) * (1.0 / 16_777_216.0) * 2.0 - 1.0
}

#[inline]
fn corner_value_f32(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0) * 2.0 - 1.0
}

#[inline]
fn split(value: f64) -> (i64, f64) {
    let floor = value.floor();
    (floor as i64, value - floor)
}

#[inline]
fn split_f32(value: f32) -> (i64, f32) {
    let floor = value.floor();
    (i64::from(floor as i32), value - floor)
}

fn assert_finite(values: &[f64]) {
    assert!(
        values.iter().all(|v| v.is_finite()),
        "noise coordinates must be finite"
    );
}

fn assert_finite_f32(values: &[f32]) {
    assert!(
        values.iter().all(|v| v.is_finite()),
        "noise coordinates must be finite"
    );
}

/// 2D value noise in `[-1, 1)`: hashed corner values, quintic interpolation.
///
/// Coordinates must be finite.
#[must_use]
pub fn value2(lattice: &Lattice, x: f64, y: f64) -> f64 {
    assert_finite(&[x, y]);
    let ((ix, fx), (iy, fy)) = (split(x), split(y));
    let v = |dx: i64, dy: i64| corner_value(lattice.hash2(ix + dx, iy + dy)[0]);
    let (u, w) = (fade(fx), fade(fy));
    let a = lerp(v(0, 0), v(1, 0), u);
    let b = lerp(v(0, 1), v(1, 1), u);
    lerp(a, b, w)
}

/// [`value2`] in `f32`, with the same operation order.
#[must_use]
pub fn value2_f32(lattice: &Lattice, x: f32, y: f32) -> f32 {
    assert_finite_f32(&[x, y]);
    let ((ix, fx), (iy, fy)) = (split_f32(x), split_f32(y));
    let v = |dx: i64, dy: i64| corner_value_f32(lattice.hash2(ix + dx, iy + dy)[0]);
    let (u, w) = (fade_f32(fx), fade_f32(fy));
    let a = lerp_f32(v(0, 0), v(1, 0), u);
    let b = lerp_f32(v(0, 1), v(1, 1), u);
    lerp_f32(a, b, w)
}

/// 3D value noise in `[-1, 1)`.
///
/// Coordinates must be finite.
#[must_use]
pub fn value3(lattice: &Lattice, x: f64, y: f64, z: f64) -> f64 {
    assert_finite(&[x, y, z]);
    let ((ix, fx), (iy, fy), (iz, fz)) = (split(x), split(y), split(z));
    let v = |dx, dy, dz| corner_value(lattice.hash3(ix + dx, iy + dy, iz + dz)[0]);
    let (u, w, t) = (fade(fx), fade(fy), fade(fz));
    let a0 = lerp(v(0, 0, 0), v(1, 0, 0), u);
    let b0 = lerp(v(0, 1, 0), v(1, 1, 0), u);
    let a1 = lerp(v(0, 0, 1), v(1, 0, 1), u);
    let b1 = lerp(v(0, 1, 1), v(1, 1, 1), u);
    lerp(lerp(a0, b0, w), lerp(a1, b1, w), t)
}

/// [`value3`] in `f32`, with the same operation order.
#[must_use]
pub fn value3_f32(lattice: &Lattice, x: f32, y: f32, z: f32) -> f32 {
    assert_finite_f32(&[x, y, z]);
    let ((ix, fx), (iy, fy), (iz, fz)) = (split_f32(x), split_f32(y), split_f32(z));
    let v = |dx, dy, dz| corner_value_f32(lattice.hash3(ix + dx, iy + dy, iz + dz)[0]);
    let (u, w, t) = (fade_f32(fx), fade_f32(fy), fade_f32(fz));
    let a0 = lerp_f32(v(0, 0, 0), v(1, 0, 0), u);
    let b0 = lerp_f32(v(0, 1, 0), v(1, 1, 0), u);
    let a1 = lerp_f32(v(0, 0, 1), v(1, 0, 1), u);
    let b1 = lerp_f32(v(0, 1, 1), v(1, 1, 1), u);
    lerp_f32(lerp_f32(a0, b0, w), lerp_f32(a1, b1, w), t)
}

/// 2D gradient noise in `[-1, 1]`: one of 8 fixed unit gradients per corner
/// (no transcendental functions), quintic interpolation, scaled by `sqrt(2)`.
///
/// Coordinates must be finite.
#[must_use]
pub fn gradient2(lattice: &Lattice, x: f64, y: f64) -> f64 {
    assert_finite(&[x, y]);
    let ((ix, fx), (iy, fy)) = (split(x), split(y));
    let n = |dx: i64, dy: i64| {
        let g = GRADIENTS_2D[(lattice.hash2(ix + dx, iy + dy)[0] >> 29) as usize];
        g[0] * (fx - dx as f64) + g[1] * (fy - dy as f64)
    };
    let (u, w) = (fade(fx), fade(fy));
    let a = lerp(n(0, 0), n(1, 0), u);
    let b = lerp(n(0, 1), n(1, 1), u);
    lerp(a, b, w) * SQRT_2
}

/// [`gradient2`] in `f32`, with the same operation order.
#[must_use]
pub fn gradient2_f32(lattice: &Lattice, x: f32, y: f32) -> f32 {
    assert_finite_f32(&[x, y]);
    let ((ix, fx), (iy, fy)) = (split_f32(x), split_f32(y));
    let n = |dx: i64, dy: i64| {
        let g = GRADIENTS_2D_F32[(lattice.hash2(ix + dx, iy + dy)[0] >> 29) as usize];
        g[0] * (fx - dx as f32) + g[1] * (fy - dy as f32)
    };
    let (u, w) = (fade_f32(fx), fade_f32(fy));
    let a = lerp_f32(n(0, 0), n(1, 0), u);
    let b = lerp_f32(n(0, 1), n(1, 1), u);
    lerp_f32(a, b, w) * SQRT_2_F32
}

/// 3D gradient noise, about `[-1, 1]`: one of Perlin's 16 edge gradients per
/// corner (no transcendental functions), quintic interpolation.
///
/// Coordinates must be finite.
#[must_use]
pub fn gradient3(lattice: &Lattice, x: f64, y: f64, z: f64) -> f64 {
    assert_finite(&[x, y, z]);
    let ((ix, fx), (iy, fy), (iz, fz)) = (split(x), split(y), split(z));
    let n = |dx: i64, dy: i64, dz: i64| {
        let g = GRADIENTS_3D[(lattice.hash3(ix + dx, iy + dy, iz + dz)[0] >> 28) as usize];
        f64::from(g[0]) * (fx - dx as f64)
            + f64::from(g[1]) * (fy - dy as f64)
            + f64::from(g[2]) * (fz - dz as f64)
    };
    let (u, w, t) = (fade(fx), fade(fy), fade(fz));
    let a0 = lerp(n(0, 0, 0), n(1, 0, 0), u);
    let b0 = lerp(n(0, 1, 0), n(1, 1, 0), u);
    let a1 = lerp(n(0, 0, 1), n(1, 0, 1), u);
    let b1 = lerp(n(0, 1, 1), n(1, 1, 1), u);
    lerp(lerp(a0, b0, w), lerp(a1, b1, w), t)
}

/// [`gradient3`] in `f32`, with the same operation order.
#[must_use]
pub fn gradient3_f32(lattice: &Lattice, x: f32, y: f32, z: f32) -> f32 {
    assert_finite_f32(&[x, y, z]);
    let ((ix, fx), (iy, fy), (iz, fz)) = (split_f32(x), split_f32(y), split_f32(z));
    let n = |dx: i64, dy: i64, dz: i64| {
        let g = GRADIENTS_3D[(lattice.hash3(ix + dx, iy + dy, iz + dz)[0] >> 28) as usize];
        f32::from(g[0]) * (fx - dx as f32)
            + f32::from(g[1]) * (fy - dy as f32)
            + f32::from(g[2]) * (fz - dz as f32)
    };
    let (u, w, t) = (fade_f32(fx), fade_f32(fy), fade_f32(fz));
    let a0 = lerp_f32(n(0, 0, 0), n(1, 0, 0), u);
    let b0 = lerp_f32(n(0, 1, 0), n(1, 1, 0), u);
    let a1 = lerp_f32(n(0, 0, 1), n(1, 0, 1), u);
    let b1 = lerp_f32(n(0, 1, 1), n(1, 1, 1), u);
    lerp_f32(lerp_f32(a0, b0, w), lerp_f32(a1, b1, w), t)
}
