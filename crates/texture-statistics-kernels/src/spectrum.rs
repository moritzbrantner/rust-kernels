//! Autocorrelation, spectral spikes and Welch radial spectra.

use core::f64::consts::{E, PI};

use crate::fft::{C64, fft2, power, shift};
use crate::image::{Image, TextureStatsError, mean};

/// Circular autocorrelation of the mean-removed image, normalised to 1 at
/// zero lag and shifted so zero lag sits at `(n / 2, n / 2)`; row-major
/// `n x n` for a square `n x n` image.
///
/// # Errors
/// [`TextureStatsError::NotSquare`] for a non-square image.
pub fn autocorrelation(image: &Image<'_>) -> Result<Vec<f64>, TextureStatsError> {
    let n = image.square()?;
    let values = image.to_f64();
    let m = mean(&values);
    let centred: Vec<f64> = values.iter().map(|v| v - m).collect();
    let mut data: Vec<C64> = power(&centred, n, n)
        .into_iter()
        .map(|p| C64::new(p, 0.0))
        .collect();
    fft2(&mut data, n, n, true);
    let zero = data[0].re;
    let ac: Vec<f64> = data
        .iter()
        .map(|c| if zero == 0.0 { 0.0 } else { c.re / zero })
        .collect();
    Ok(shift(&ac, n))
}

/// Integer radius of every pixel from the centre `(n / 2, n / 2)`, truncated.
fn integer_radii(n: usize) -> Vec<usize> {
    let c = (n / 2) as f64;
    (0..n * n)
        .map(|i| {
            let (y, x) = ((i / n) as f64, (i % n) as f64);
            (y - c).hypot(x - c) as usize
        })
        .collect()
}

/// Radius in pixels where the radially averaged centred autocorrelation
/// first falls below `1/e` (`n / 4` if it never does).
fn length_of(ac: &[f64], n: usize) -> usize {
    let radii = integer_radii(n);
    let max = radii.iter().copied().max().unwrap_or(0);
    let mut sums = vec![0.0; max + 1];
    let mut counts = vec![0_usize; max + 1];
    for (r, v) in radii.iter().zip(ac) {
        sums[*r] += v;
        counts[*r] += 1;
    }
    (0..=max)
        .find(|&r| counts[r] > 0 && sums[r] / (counts[r] as f64) < 1.0 / E)
        .unwrap_or(n / 4)
}

/// The correlation length: the radius (pixels) where the radially averaged
/// autocorrelation first falls below `1/e`.
///
/// # Errors
/// [`TextureStatsError::NotSquare`] for a non-square image.
pub fn correlation_length(image: &Image<'_>) -> Result<usize, TextureStatsError> {
    let n = image.square()?;
    Ok(length_of(&autocorrelation(image)?, n))
}

/// Highest off-centre autocorrelation and its lag radius in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcfPeak {
    pub value: f64,
    pub lag: f64,
}

/// The highest autocorrelation at lags `exclude_px < r < 0.45 n`: the
/// repetition score. `None` excludes `max(4, 3 × correlation length)`, the
/// central lobe. A periodic image peaks at 1.0 on its period; non-periodic
/// realisations stay near 0. Ties resolve to the first lag in row-major order.
///
/// # Errors
/// [`TextureStatsError::NotSquare`]; [`TextureStatsError::InvalidParameter`]
/// when no lag lies in the band.
pub fn acf_peak(image: &Image<'_>, exclude_px: Option<f64>) -> Result<AcfPeak, TextureStatsError> {
    let n = image.square()?;
    let ac = autocorrelation(image)?;
    let exclude = exclude_px.unwrap_or_else(|| (3 * length_of(&ac, n)).max(4) as f64);
    let c = (n / 2) as f64;
    let mut best: Option<AcfPeak> = None;
    for (i, value) in ac.iter().enumerate() {
        let r = ((i / n) as f64 - c).hypot((i % n) as f64 - c);
        if r > exclude && r < n as f64 * 0.45 && best.is_none_or(|b| *value > b.value) {
            best = Some(AcfPeak {
                value: *value,
                lag: r,
            });
        }
    }
    best.ok_or(TextureStatsError::InvalidParameter("exclude_px"))
}

/// Share of non-DC spectral power in isolated spikes: bins whose power
/// exceeds `spike_ratio` times the median of their integer-radius annulus
/// (the prototype uses 25). Periodic tiling concentrates energy on the
/// reciprocal lattice (share near 1); stochastic textures stay near 0.
///
/// # Errors
/// [`TextureStatsError::NotSquare`]; [`TextureStatsError::InvalidParameter`]
/// for a non-positive or non-finite ratio.
pub fn spectral_spike_share(image: &Image<'_>, spike_ratio: f64) -> Result<f64, TextureStatsError> {
    let n = image.square()?;
    if !(spike_ratio.is_finite() && spike_ratio > 0.0) {
        return Err(TextureStatsError::InvalidParameter("spike_ratio"));
    }
    let values = image.to_f64();
    let m = mean(&values);
    let centred: Vec<f64> = values.iter().map(|v| v - m).collect();
    let p = shift(&power(&centred, n, n), n);
    let radii = integer_radii(n);
    let max = radii.iter().copied().max().unwrap_or(0);
    let mut rings: Vec<Vec<f64>> = vec![Vec::new(); max + 1];
    for (r, v) in radii.iter().zip(&p) {
        rings[*r].push(*v);
    }
    let medians: Vec<f64> = rings.iter_mut().map(|ring| median(ring)).collect();
    let centre = (n / 2) * n + n / 2;
    let mut spikes = 0.0;
    for (i, (v, r)) in p.iter().zip(&radii).enumerate() {
        if i != centre && v / medians[*r].max(1e-30) > spike_ratio {
            spikes += v;
        }
    }
    let total = p.iter().sum::<f64>() - p[centre];
    Ok(spikes / total.max(1e-30))
}

/// Median as NumPy computes it (mean of the middle two for even counts);
/// sorts `values`.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

/// A radially averaged power spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct RadialPsd {
    /// Mean power per logarithmic radius bin (`NaN` for empty bins).
    pub power: Vec<f64>,
    /// Geometric bin centres as fractions of Nyquist.
    pub frequency: Vec<f64>,
}

/// Symmetric Hann window, as `numpy.hanning`.
fn hann(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (m - 1) as f64).cos())
        .collect()
}

/// Radially averaged power spectrum, Hann-windowed and averaged over the
/// non-overlapping `window x window` tiles of the image (Welch), in `bins`
/// logarithmic radius bins from `1.5 / window` to Nyquist. With `window` one
/// texture repeat, a tiled image yields its exemplar's own spectrum, so tiled
/// and stochastic outputs compare on equal terms.
///
/// # Errors
/// [`TextureStatsError::InvalidParameter`] for a window of 0, larger than the
/// image, or zero bins.
pub fn welch_radial_psd(
    image: &Image<'_>,
    window: usize,
    bins: usize,
) -> Result<RadialPsd, TextureStatsError> {
    if window == 0 || window > image.width() || window > image.height() {
        return Err(TextureStatsError::InvalidParameter("window"));
    }
    if bins == 0 {
        return Err(TextureStatsError::InvalidParameter("bins"));
    }
    let taper = hann(window);
    let mut acc = vec![0.0; window * window];
    let mut count = 0;
    for y0 in (0..=image.height() - window).step_by(window) {
        for x0 in (0..=image.width() - window).step_by(window) {
            let tile: Vec<f64> = (0..window * window)
                .map(|i| image.at(x0 + i % window, y0 + i / window))
                .collect();
            let m = mean(&tile);
            let windowed: Vec<f64> = tile
                .iter()
                .enumerate()
                .map(|(i, v)| (v - m) * taper[i / window] * taper[i % window])
                .collect();
            for (a, p) in acc.iter_mut().zip(power(&windowed, window, window)) {
                *a += p;
            }
            count += 1;
        }
    }
    let p = shift(&acc, window);
    let c = (window / 2) as f64;
    let half = window as f64 / 2.0;
    let start = (1.5 / window as f64).log10();
    let step = -start / bins as f64;
    let edges: Vec<f64> = (0..=bins)
        .map(|i| {
            if i == bins {
                1.0
            } else {
                10_f64.powf(i as f64 * step + start)
            }
        })
        .collect();
    let mut sums = vec![0.0; bins];
    let mut counts = vec![0_usize; bins];
    for (i, v) in p.iter().enumerate() {
        let r = ((i / window) as f64 - c).hypot((i % window) as f64 - c) / half;
        if let Some(b) = (0..bins).find(|&b| r >= edges[b] && r < edges[b + 1]) {
            sums[b] += v / count as f64;
            counts[b] += 1;
        }
    }
    Ok(RadialPsd {
        power: sums
            .iter()
            .zip(&counts)
            .map(|(s, n)| if *n == 0 { f64::NAN } else { s / *n as f64 })
            .collect(),
        frequency: (0..bins)
            .map(|b| (edges[b] * edges[b + 1]).sqrt())
            .collect(),
    })
}

/// RMS difference of the log10 Welch radial spectra (24 bins) of `a` and
/// `b`: identity loss such as blur, ghosting or lost low-frequency structure.
///
/// # Errors
/// As [`welch_radial_psd`]; [`TextureStatsError::InvalidParameter`] when no
/// bin is finite and positive in both.
pub fn psd_log_distance(
    a: &Image<'_>,
    b: &Image<'_>,
    window: usize,
) -> Result<f64, TextureStatsError> {
    let (pa, pb) = (
        welch_radial_psd(a, window, 24)?,
        welch_radial_psd(b, window, 24)?,
    );
    let diffs: Vec<f64> = pa
        .power
        .iter()
        .zip(&pb.power)
        .filter(|(x, y)| x.is_finite() && y.is_finite() && **x > 0.0 && **y > 0.0)
        .map(|(x, y)| {
            let d = x.log10() - y.log10();
            d * d
        })
        .collect();
    if diffs.is_empty() {
        return Err(TextureStatsError::InvalidParameter("window"));
    }
    Ok(mean(&diffs).sqrt())
}

/// Share of spectral energy at or above `fraction` of Nyquist in `a`,
/// relative to the same share in `b`: below 1 for blur or ghosting.
///
/// # Errors
/// As [`welch_radial_psd`]; [`TextureStatsError::InvalidParameter`] for a
/// fraction outside `(0, 1]`.
pub fn hf_energy_ratio(
    a: &Image<'_>,
    b: &Image<'_>,
    window: usize,
    fraction: f64,
) -> Result<f64, TextureStatsError> {
    if !(fraction > 0.0 && fraction <= 1.0) {
        return Err(TextureStatsError::InvalidParameter("fraction"));
    }
    let (pa, pb) = (
        welch_radial_psd(a, window, 24)?,
        welch_radial_psd(b, window, 24)?,
    );
    let (mut a_hi, mut a_all, mut b_hi, mut b_all) = (0.0, 0.0, 0.0, 0.0);
    for ((x, y), f) in pa.power.iter().zip(&pb.power).zip(&pa.frequency) {
        if x.is_finite() && y.is_finite() {
            a_all += x;
            b_all += y;
            if *f >= fraction {
                a_hi += x;
                b_hi += y;
            }
        }
    }
    Ok(a_hi / a_all / (b_hi / b_all))
}
