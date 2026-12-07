//! Caller-supplied scalar field interfaces and combinator configuration errors.
//!
//! Combinators are generic over [`Sampler2`] / [`Sampler3`], so a base field is
//! monomorphised into the octave, warp and curl loops instead of being called
//! through dynamic dispatch. Any `Fn(f64, f64) -> f64` or
//! `Fn(f64, f64, f64) -> f64` closure is a sampler, so a base noise is supplied
//! as, for example, `|x, y| simplex2(&permutation, x, y)`.

use core::fmt;

/// A deterministic two-dimensional scalar field.
pub trait Sampler2 {
    /// Samples the field at `(x, y)`.
    fn sample2(&self, x: f64, y: f64) -> f64;
}

/// A deterministic three-dimensional scalar field.
pub trait Sampler3 {
    /// Samples the field at `(x, y, z)`.
    fn sample3(&self, x: f64, y: f64, z: f64) -> f64;
}

impl<F: Fn(f64, f64) -> f64> Sampler2 for F {
    #[inline(always)]
    fn sample2(&self, x: f64, y: f64) -> f64 {
        self(x, y)
    }
}

impl<F: Fn(f64, f64, f64) -> f64> Sampler3 for F {
    #[inline(always)]
    fn sample3(&self, x: f64, y: f64, z: f64) -> f64 {
        self(x, y, z)
    }
}

/// Rejected combinator configuration.
///
/// Configurations are validated once at construction so repeated sampling
/// never meets an undefined octave schedule, warp or derivative step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CombinatorError {
    /// A fractal needs at least one octave; an empty sum has no normalisation.
    ZeroOctaves,
    /// More octaves than [`crate::Fractal::MAX_OCTAVES`] were requested.
    TooManyOctaves {
        /// Requested octave count.
        octaves: u32,
        /// Largest accepted octave count.
        max: u32,
    },
    /// Lacunarity must be finite and strictly positive.
    InvalidLacunarity,
    /// Gain must be finite and non-negative.
    InvalidGain,
    /// An octave frequency or amplitude, or the amplitude sum, is not finite.
    NonFiniteOctaveSchedule,
    /// Domain-warp amplitude must be finite.
    InvalidWarpAmplitude,
    /// Curl finite-difference epsilon must be finite and strictly positive.
    InvalidCurlEpsilon,
    /// A lattice period must be at least one cell.
    InvalidPeriod,
    /// A fractal rotation angle must be finite.
    InvalidRotation,
}

impl fmt::Display for CombinatorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroOctaves => formatter.write_str("fractal octave count must be at least 1"),
            Self::TooManyOctaves { octaves, max } => {
                write!(formatter, "fractal octave count {octaves} exceeds {max}")
            }
            Self::InvalidLacunarity => {
                formatter.write_str("fractal lacunarity must be finite and positive")
            }
            Self::InvalidGain => {
                formatter.write_str("fractal gain must be finite and non-negative")
            }
            Self::NonFiniteOctaveSchedule => {
                formatter.write_str("fractal octave frequencies and amplitudes must stay finite")
            }
            Self::InvalidWarpAmplitude => {
                formatter.write_str("domain-warp amplitude must be finite")
            }
            Self::InvalidCurlEpsilon => {
                formatter.write_str("curl epsilon must be finite and positive")
            }
            Self::InvalidPeriod => formatter.write_str("lattice period must be at least 1"),
            Self::InvalidRotation => formatter.write_str("fractal rotation angle must be finite"),
        }
    }
}

impl std::error::Error for CombinatorError {}

/// A two-dimensional field that may differ per fractal octave.
///
/// Every [`Sampler2`] is one (it ignores the octave); [`PerOctave`] adapts a
/// `Fn(octave, x, y)` closure.
pub trait OctaveSampler2 {
    /// Samples octave `octave`'s field at `(x, y)`.
    fn sample_octave2(&self, octave: u32, x: f64, y: f64) -> f64;
}

/// A three-dimensional field that may differ per fractal octave.
pub trait OctaveSampler3 {
    /// Samples octave `octave`'s field at `(x, y, z)`.
    fn sample_octave3(&self, octave: u32, x: f64, y: f64, z: f64) -> f64;
}

impl<S: Sampler2> OctaveSampler2 for S {
    #[inline(always)]
    fn sample_octave2(&self, _octave: u32, x: f64, y: f64) -> f64 {
        self.sample2(x, y)
    }
}

impl<S: Sampler3> OctaveSampler3 for S {
    #[inline(always)]
    fn sample_octave3(&self, _octave: u32, x: f64, y: f64, z: f64) -> f64 {
        self.sample3(x, y, z)
    }
}

/// Adapts a closure taking the octave index first, so each octave can use
/// its own key: `PerOctave(|octave, x, y| ...)` or
/// `PerOctave(|octave, x, y, z| ...)`.
#[derive(Clone, Copy, Debug)]
pub struct PerOctave<F>(pub F);

impl<F: Fn(u32, f64, f64) -> f64> OctaveSampler2 for PerOctave<F> {
    #[inline(always)]
    fn sample_octave2(&self, octave: u32, x: f64, y: f64) -> f64 {
        (self.0)(octave, x, y)
    }
}

impl<F: Fn(u32, f64, f64, f64) -> f64> OctaveSampler3 for PerOctave<F> {
    #[inline(always)]
    fn sample_octave3(&self, octave: u32, x: f64, y: f64, z: f64) -> f64 {
        (self.0)(octave, x, y, z)
    }
}
