//! Deterministic, dependency-light procedural noise kernels.
//!
//! Base fields take a [`NoiseLattice`]: the hash-keyed [`Lattice`]
//! (`hash-kernels` cell hashes, no period below 2^32 cells or an explicit
//! integer period for tileable bakes, per-octave keys) or the legacy seeded
//! 256-entry [`Permutation`], whose outputs are unchanged. [`perlin2`],
//! [`simplex2`] and [`worley2`] accept either; [`value2`] and [`gradient2`]
//! (fixed gradients, no transcendental functions) and their `f32` twins take
//! a [`Lattice`]. Combinators ([`Fractal`], [`DomainWarp`], [`Curl`]) take a
//! caller-supplied [`Sampler2`] / [`Sampler3`] (or, for [`Fractal`], a
//! [`PerOctave`] field) through generics and validate their configuration
//! once, returning [`CombinatorError`] for invalid input.

mod curl;
mod fractal;
mod lattice;
mod lattice_noise;
mod perlin;
mod permutation;
mod sampler;
mod simplex;
mod warp;
mod worley;

pub use curl::Curl;
pub use fractal::Fractal;
pub use lattice::{Lattice, NOISE_STREAM, NoiseLattice};
pub use lattice_noise::{
    gradient2, gradient2_f32, gradient3, gradient3_f32, value2, value2_f32, value3, value3_f32,
};
pub use perlin::{perlin2, perlin3};
pub use permutation::Permutation;
pub use sampler::{CombinatorError, OctaveSampler2, OctaveSampler3, PerOctave, Sampler2, Sampler3};
pub use simplex::{simplex2, simplex3, simplex4};
pub use warp::DomainWarp;
pub use worley::{
    WorleySample, WorleySample2, WorleySample3, worley2, worley2_feature, worley3, worley3_feature,
};
