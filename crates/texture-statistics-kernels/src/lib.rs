//! Texture repetition and identity statistics on `f32` luminance images.
//!
//! Domain-neutral image statistics, computed in `f64`, that the
//! non-repetitive generation research (shader-lab#42, `pcg_lab.py`)
//! prototyped and calibrated:
//!
//! - repetition: [`acf_peak`] (autocorrelation peak outside three
//!   correlation lengths) and [`spectral_spike_share`];
//! - feature recurrence: [`patch_max_ncc`], the best normalised
//!   cross-correlation of probe patches elsewhere in the image, optionally
//!   excluding an exemplar's lattice offsets so its intentional structure sets
//!   the null;
//! - identity: [`welch_radial_psd`], [`psd_log_distance`],
//!   [`hf_energy_ratio`], [`histogram_w1`] and [`contrast_ratio`];
//! - seams: [`seam_ratio`].
//!
//! The crate sets no thresholds. Consumers calibrate two-sided bands per
//! material class against reference realisations (for example a duplicate
//! rate `mean(ncc > tau)` with `tau` the 95th percentile of the exemplar's own
//! lattice-excluded [`patch_max_ncc`]).
//!
//! Results are deterministic for a given input on a given machine; FFTs use
//! `rustfft`, whose SIMD paths may differ across CPUs in the last bits.

mod fft;
mod image;
mod metrics;
mod ncc;
mod spectrum;

pub use image::{Image, TextureStatsError};
pub use metrics::{contrast_ratio, histogram_w1, seam_ratio};
pub use ncc::{LatticeExclusion, NccOptions, patch_max_ncc};
pub use spectrum::{
    AcfPeak, RadialPsd, acf_peak, autocorrelation, correlation_length, hf_energy_ratio,
    psd_log_distance, spectral_spike_share, welch_radial_psd,
};
