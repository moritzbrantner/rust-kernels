//! Analytic fixtures and input validation.

use hash_kernels::{cell_hash2, unit_f32};
use texture_statistics_kernels::{
    Image, NccOptions, TextureStatsError, acf_peak, autocorrelation, contrast_ratio,
    hf_energy_ratio, histogram_w1, patch_max_ncc, psd_log_distance, seam_ratio,
    spectral_spike_share, welch_radial_psd,
};

fn white(n: usize, key: u64) -> Vec<f32> {
    (0..n * n)
        .map(|i| unit_f32(cell_hash2(key, (i % n) as i32, (i / n) as i32, 0)[0]))
        .collect()
}

fn tiled(n: usize, period: usize) -> Vec<f32> {
    let tile = white(period, 9);
    (0..n * n)
        .map(|i| tile[((i / n) % period) * period + (i % n) % period])
        .collect()
}

#[test]
fn a_periodic_image_peaks_at_one_on_its_period() {
    let data = tiled(128, 16);
    let image = Image::new(&data, 128, 128).unwrap();
    let peak = acf_peak(&image, Some(8.0)).unwrap();
    assert!((peak.value - 1.0).abs() < 1e-9, "{peak:?}");
    // Every lattice lag scores 1; any of them may win the tie.
    let cells = peak.lag * peak.lag / 256.0;
    assert!((cells - cells.round()).abs() < 1e-9, "{peak:?}");
    assert!(spectral_spike_share(&image, 25.0).unwrap() > 0.99);
    let ac = autocorrelation(&image).unwrap();
    assert!((ac[64 * 128 + 64] - 1.0).abs() < 1e-12);
}

#[test]
fn white_noise_has_no_repetition() {
    let data = white(128, 3);
    let image = Image::new(&data, 128, 128).unwrap();
    let peak = acf_peak(&image, None).unwrap();
    assert!(peak.value.abs() < 0.05, "{peak:?}");
    assert!(spectral_spike_share(&image, 25.0).unwrap() < 0.01);
    let ncc = patch_max_ncc(&image, &[[10, 10], [70, 30]], &NccOptions::new(12)).unwrap();
    assert!(ncc.iter().all(|v| *v < 0.6), "{ncc:?}");
    let seams = seam_ratio(&image, 16).unwrap();
    assert!((seams - 1.0).abs() < 0.1, "{seams}");
    // Identical images: identity metrics at their neutral values.
    assert_eq!(psd_log_distance(&image, &image, 32).unwrap(), 0.0);
    assert!((hf_energy_ratio(&image, &image, 32, 0.25).unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(histogram_w1(&image, &image).unwrap(), 0.0);
    assert_eq!(contrast_ratio(&image, &image).unwrap(), 1.0);
    let psd = welch_radial_psd(&image, 32, 24).unwrap();
    assert_eq!(psd.power.len(), 24);
    assert!(psd.frequency.windows(2).all(|f| f[0] < f[1]));
}

#[test]
fn a_shifted_copy_is_detected() {
    let n = 128;
    let mut data = white(n, 5);
    // Copy the 20 x 20 patch at (y 10, x 12) to (y 80, x 90).
    for dy in 0..20 {
        for dx in 0..20 {
            data[(80 + dy) * n + 90 + dx] = data[(10 + dy) * n + 12 + dx];
        }
    }
    let image = Image::new(&data, n, n).unwrap();
    let ncc = patch_max_ncc(&image, &[[12, 14], [40, 40]], &NccOptions::new(16)).unwrap();
    assert!((ncc[0] - 1.0).abs() < 1e-9, "{ncc:?}");
    assert!(ncc[1] < 0.6, "{ncc:?}");
}

#[test]
fn seams_and_contrast_are_measured() {
    let n = 64;
    let data: Vec<f32> = (0..n * n)
        .map(|i| if (i % n) / 8 % 2 == 0 { 0.0 } else { 1.0 } + 0.01 * (i % 3) as f32)
        .collect();
    let image = Image::new(&data, n, n).unwrap();
    assert!(seam_ratio(&image, 8).unwrap() > 5.0);
    let half: Vec<f32> = data.iter().map(|v| v * 0.5).collect();
    let halved = Image::new(&half, n, n).unwrap();
    assert!((contrast_ratio(&halved, &image).unwrap() - 0.5).abs() < 1e-6);
}

#[test]
fn invalid_inputs_are_rejected() {
    let data = white(16, 1);
    assert_eq!(Image::new(&data, 0, 16), Err(TextureStatsError::Empty));
    assert_eq!(
        Image::new(&data, 15, 16),
        Err(TextureStatsError::SizeMismatch)
    );
    let wide = Image::new(&data[..128], 16, 8).unwrap();
    assert_eq!(wide.width(), 16);
    assert_eq!(wide.height(), 8);
    assert_eq!(wide.data().len(), 128);
    assert_eq!(acf_peak(&wide, None), Err(TextureStatsError::NotSquare));
    assert_eq!(
        spectral_spike_share(&wide, 25.0),
        Err(TextureStatsError::NotSquare)
    );
    let image = Image::new(&data, 16, 16).unwrap();
    assert!(acf_peak(&image, Some(100.0)).is_err());
    assert!(spectral_spike_share(&image, 0.0).is_err());
    assert!(welch_radial_psd(&image, 0, 4).is_err());
    assert!(welch_radial_psd(&image, 32, 4).is_err());
    assert!(welch_radial_psd(&image, 8, 0).is_err());
    assert!(hf_energy_ratio(&image, &image, 8, 0.0).is_err());
    assert!(patch_max_ncc(&image, &[[0, 0]], &NccOptions::new(0)).is_err());
    assert!(patch_max_ncc(&image, &[[15, 0]], &NccOptions::new(4)).is_err());
    let far = NccOptions {
        min_separation: Some(100.0),
        ..NccOptions::new(4)
    };
    assert!(patch_max_ncc(&image, &[[0, 0]], &far).is_err());
    let negative = NccOptions {
        min_separation: Some(-1.0),
        ..NccOptions::new(4)
    };
    assert!(patch_max_ncc(&image, &[[0, 0]], &negative).is_err());
    assert!(seam_ratio(&image, 0).is_err());
    let flat = vec![0.5_f32; 256];
    let flat = Image::new(&flat, 16, 16).unwrap();
    assert!(seam_ratio(&flat, 4).is_err());
    assert!(contrast_ratio(&image, &flat).is_err());
    assert!(psd_log_distance(&flat, &flat, 8).is_err());
    assert!(!TextureStatsError::NotSquare.to_string().is_empty());
    assert!(
        TextureStatsError::InvalidParameter("x")
            .to_string()
            .contains('x')
    );
    assert!(!TextureStatsError::Empty.to_string().is_empty());
    assert!(!TextureStatsError::SizeMismatch.to_string().is_empty());
}
