//! Normalised cross-correlation duplicate search.

use crate::fft::{C64, fft2};
use crate::image::{Image, TextureStatsError};

/// Offsets congruent to a lattice period (within a tolerance) that
/// [`patch_max_ncc`] ignores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatticeExclusion {
    /// The exemplar's repeat in pixels.
    pub period: f64,
    /// Per-axis tolerance in pixels (the prototype uses 3).
    pub tolerance: f64,
}

/// Options of [`patch_max_ncc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NccOptions {
    /// Side of the square probe patch in pixels.
    pub patch: usize,
    /// Minimum distance between a probe and a counted match; `None` is
    /// `1.5 * patch`.
    pub min_separation: Option<f64>,
    /// Lattice offsets to ignore, if any.
    pub lattice: Option<LatticeExclusion>,
}

impl NccOptions {
    /// Probes of side `patch`, default separation, no lattice exclusion.
    #[must_use]
    pub const fn new(patch: usize) -> Self {
        Self {
            patch,
            min_separation: None,
            lattice: None,
        }
    }
}

/// Sums of `values` over every `patch x patch` window (valid positions),
/// from a summed-area table.
fn box_sums(values: &[f64], width: usize, height: usize, patch: usize) -> Vec<f64> {
    let mut table = vec![0.0; (width + 1) * (height + 1)];
    for y in 0..height {
        let mut row = 0.0;
        for x in 0..width {
            row += values[y * width + x];
            table[(y + 1) * (width + 1) + x + 1] = table[y * (width + 1) + x + 1] + row;
        }
    }
    let (vw, vh) = (width - patch + 1, height - patch + 1);
    let at = |x: usize, y: usize| table[y * (width + 1) + x];
    (0..vw * vh)
        .map(|i| {
            let (x, y) = (i % vw, i / vw);
            at(x + patch, y + patch) - at(x, y + patch) - at(x + patch, y) + at(x, y)
        })
        .collect()
}

/// For each probe `[y, x]` (top-left corner of a `patch x patch` patch),
/// the highest normalised cross-correlation between that patch and every
/// other patch position at least `min_separation` away (and not on an
/// excluded lattice offset). Near 1 means the patch recurs elsewhere.
///
/// Probe positions are the caller's (for example from a seeded generator)
/// so results do not depend on any RNG here.
///
/// # Errors
/// [`TextureStatsError::InvalidParameter`] for a patch of 0 or larger than
/// the image, a probe outside the valid range, a negative separation or a
/// non-positive lattice period, or a probe with no counted position.
pub fn patch_max_ncc(
    image: &Image<'_>,
    probes: &[[usize; 2]],
    options: &NccOptions,
) -> Result<Vec<f64>, TextureStatsError> {
    let (w, h, patch) = (image.width(), image.height(), options.patch);
    if patch == 0 || patch > w || patch > h {
        return Err(TextureStatsError::InvalidParameter("patch"));
    }
    let (vw, vh) = (w - patch + 1, h - patch + 1);
    if probes.iter().any(|[y, x]| *y >= vh || *x >= vw) {
        return Err(TextureStatsError::InvalidParameter("probes"));
    }
    let min_separation = options.min_separation.unwrap_or(patch as f64 * 1.5);
    if min_separation.is_nan() || min_separation < 0.0 {
        return Err(TextureStatsError::InvalidParameter("min_separation"));
    }
    if let Some(lattice) = options.lattice
        && !(lattice.period > 0.0 && lattice.tolerance >= 0.0)
    {
        return Err(TextureStatsError::InvalidParameter("lattice"));
    }

    let values = image.to_f64();
    let squares: Vec<f64> = values.iter().map(|v| v * v).collect();
    let n_px = (patch * patch) as f64;
    let sums = box_sums(&values, w, h, patch);
    let sums2 = box_sums(&squares, w, h, patch);
    let norms: Vec<f64> = sums
        .iter()
        .zip(&sums2)
        .map(|(s, s2)| (s2 - s * s / n_px).max(1e-12).sqrt())
        .collect();
    let mut spectrum: Vec<C64> = values.iter().map(|v| C64::new(*v, 0.0)).collect();
    fft2(&mut spectrum, w, h, false);
    let scale = 1.0 / (w * h) as f64;

    let mut out = Vec::with_capacity(probes.len());
    for &[y0, x0] in probes {
        let mut p = vec![0.0; patch * patch];
        for (i, v) in p.iter_mut().enumerate() {
            *v = image.at(x0 + i % patch, y0 + i / patch);
        }
        let m = p.iter().sum::<f64>() / n_px;
        p.iter_mut().for_each(|v| *v -= m);
        let pn = p.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-12;

        // Circular cross-correlation; valid positions never wrap.
        let mut kernel = vec![C64::default(); w * h];
        for (i, v) in p.iter().enumerate() {
            kernel[(i / patch) * w + i % patch] = C64::new(*v, 0.0);
        }
        fft2(&mut kernel, w, h, false);
        for (k, s) in kernel.iter_mut().zip(&spectrum) {
            *k = s * k.conj();
        }
        fft2(&mut kernel, w, h, true);

        let mut best = f64::NEG_INFINITY;
        for y in 0..vh {
            for x in 0..vw {
                let (dy, dx) = (y as f64 - y0 as f64, x as f64 - x0 as f64);
                if dy.hypot(dx) < min_separation {
                    continue;
                }
                if let Some(LatticeExclusion { period, tolerance }) = options.lattice {
                    let near =
                        |d: f64| ((d + period / 2.0).rem_euclid(period) - period / 2.0).abs();
                    if near(dy) <= tolerance && near(dx) <= tolerance {
                        continue;
                    }
                }
                let cc = kernel[y * w + x].re * scale;
                best = best.max(cc / (pn * norms[y * vw + x]));
            }
        }
        if best == f64::NEG_INFINITY {
            return Err(TextureStatsError::InvalidParameter("min_separation"));
        }
        out.push(best);
    }
    Ok(out)
}
