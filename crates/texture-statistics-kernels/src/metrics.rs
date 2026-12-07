//! Histogram, contrast and seam statistics.

use crate::image::{Image, TextureStatsError, mean, std_dev};

/// Linear-interpolation quantile of sorted values (NumPy's default method).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let index = q * (sorted.len() - 1) as f64;
    let lo = index.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let t = index - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * t
}

fn sorted(image: &Image<'_>) -> Vec<f64> {
    let mut values = image.to_f64();
    values.sort_by(f64::total_cmp);
    values
}

/// Wasserstein-1 distance between the value histograms of `a` and `b`,
/// approximated by the mean absolute difference of 199 quantiles from 0.5 %
/// to 99.5 %, in units of `b`'s standard deviation.
///
/// # Errors
/// None for valid images; the `Result` keeps the crate's calling convention.
pub fn histogram_w1(a: &Image<'_>, b: &Image<'_>) -> Result<f64, TextureStatsError> {
    let (sa, sb) = (sorted(a), sorted(b));
    let step = (0.995 - 0.005) / 198.0;
    let total: f64 = (0..199)
        .map(|i| {
            let q = i as f64 * step + 0.005;
            (quantile(&sa, q) - quantile(&sb, q)).abs()
        })
        .sum();
    Ok(total / 199.0 / (std_dev(&b.to_f64()) + 1e-12))
}

/// Standard deviation of `image` over that of `reference`: below 1 for
/// washed-out blends, above for exaggerated contrast.
///
/// # Errors
/// [`TextureStatsError::InvalidParameter`] when `reference` is constant.
pub fn contrast_ratio(image: &Image<'_>, reference: &Image<'_>) -> Result<f64, TextureStatsError> {
    let r = std_dev(&reference.to_f64());
    if r == 0.0 {
        return Err(TextureStatsError::InvalidParameter("reference"));
    }
    Ok(std_dev(&image.to_f64()) / r)
}

/// Mean absolute horizontal gradient on the column boundaries at multiples
/// of `period` pixels, relative to the mean over all columns: about 1 when
/// tile or chunk borders are invisible, above 1 for visible seams.
///
/// # Errors
/// [`TextureStatsError::InvalidParameter`] for a period of 0 or not below
/// the width, or a constant image.
pub fn seam_ratio(image: &Image<'_>, period: usize) -> Result<f64, TextureStatsError> {
    let w = image.width();
    if period == 0 || period >= w {
        return Err(TextureStatsError::InvalidParameter("period"));
    }
    let mut all = Vec::with_capacity((w - 1) * image.height());
    let mut seams = Vec::new();
    for y in 0..image.height() {
        for x in 0..w - 1 {
            let g = (image.at(x + 1, y) - image.at(x, y)).abs();
            all.push(g);
            if (x + 1) % period == 0 {
                seams.push(g);
            }
        }
    }
    let overall = mean(&all);
    if overall == 0.0 {
        return Err(TextureStatsError::InvalidParameter("image"));
    }
    Ok(mean(&seams) / overall)
}
