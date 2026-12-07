//! Row-column 2D FFTs over `rustfft`.

use rustfft::{FftPlanner, num_complex::Complex};

pub(crate) type C64 = Complex<f64>;

/// In-place unnormalised 2D FFT (inverse when `inverse`), row-major
/// `width * height`.
pub(crate) fn fft2(data: &mut [C64], width: usize, height: usize, inverse: bool) {
    let mut planner = FftPlanner::<f64>::new();
    let (row, column) = if inverse {
        (
            planner.plan_fft_inverse(width),
            planner.plan_fft_inverse(height),
        )
    } else {
        (
            planner.plan_fft_forward(width),
            planner.plan_fft_forward(height),
        )
    };
    row.process(data);
    let mut scratch = vec![C64::default(); height];
    for x in 0..width {
        for y in 0..height {
            scratch[y] = data[y * width + x];
        }
        column.process(&mut scratch);
        for y in 0..height {
            data[y * width + x] = scratch[y];
        }
    }
}

/// Power spectrum `|FFT(values)|²`, unshifted.
pub(crate) fn power(values: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut data: Vec<C64> = values.iter().map(|v| C64::new(*v, 0.0)).collect();
    fft2(&mut data, width, height, false);
    data.iter().map(|c| c.norm_sqr()).collect()
}

/// `fftshift` for a square `n x n` array: index 0 moves to `n / 2`.
pub(crate) fn shift(values: &[f64], n: usize) -> Vec<f64> {
    let c = n / 2;
    let mut out = vec![0.0; values.len()];
    for y in 0..n {
        for x in 0..n {
            out[((y + c) % n) * n + (x + c) % n] = values[y * n + x];
        }
    }
    out
}
