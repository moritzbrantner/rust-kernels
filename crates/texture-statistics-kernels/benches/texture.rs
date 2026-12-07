//! Texture statistics on 1024 x 1024 luminance images.

use divan::{Bencher, black_box};
use hash_kernels::{cell_hash2, unit_f32};
use texture_statistics_kernels::{
    Image, NccOptions, acf_peak, histogram_w1, patch_max_ncc, psd_log_distance, seam_ratio,
    spectral_spike_share,
};

fn main() {
    divan::main();
}

const N: usize = 1024;

fn texture() -> Vec<f32> {
    (0..N * N)
        .map(|i| unit_f32(cell_hash2(7, (i % N) as i32 / 2, (i / N) as i32 / 2, 0)[0]))
        .collect()
}

#[divan::bench]
fn acf_peak_1024(bencher: Bencher) {
    let data = texture();
    bencher.bench(|| acf_peak(&Image::new(black_box(&data), N, N).ok()?, None).ok());
}

#[divan::bench]
fn spectral_spike_share_1024(bencher: Bencher) {
    let data = texture();
    bencher.bench(|| spectral_spike_share(&Image::new(black_box(&data), N, N).ok()?, 25.0).ok());
}

#[divan::bench]
fn psd_log_distance_1024_window_128(bencher: Bencher) {
    let data = texture();
    bencher.bench(|| {
        let image = Image::new(black_box(&data), N, N).ok()?;
        psd_log_distance(&image, &image, 128).ok()
    });
}

#[divan::bench]
fn patch_max_ncc_1024_8_probes(bencher: Bencher) {
    let data = texture();
    let probes: Vec<[usize; 2]> = (0..8).map(|i| [97 * i + 13, 113 * i + 7]).collect();
    bencher.bench(|| {
        patch_max_ncc(
            &Image::new(black_box(&data), N, N).ok()?,
            &probes,
            &NccOptions::new(24),
        )
        .ok()
    });
}

#[divan::bench]
fn histogram_w1_and_seams_1024(bencher: Bencher) {
    let data = texture();
    bencher.bench(|| {
        let image = Image::new(black_box(&data), N, N).ok()?;
        Some((
            histogram_w1(&image, &image).ok()?,
            seam_ratio(&image, 128).ok()?,
        ))
    });
}
