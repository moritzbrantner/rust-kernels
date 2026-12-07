//! Integer-only, counter-based hashing and 64-bit key derivation.
//!
//! Every random decision in procedural generation should be a pure function
//! `hash(key, integer coordinates or stable id, stream)`, never a stream
//! consumed in enumeration order. This crate supplies those functions with one
//! reference implementation and checked-in conformance vectors
//! (`conformance/hash-v1.json`) that the WGSL, TypeScript and Python twins
//! reproduce bit for bit.
//!
//! - [`mix`]: the published finalisers and lattice hashes: [`pcg3d`],
//!   [`pcg4d`] (Jarzynski & Olano 2020), [`lowbias32`] (Wellons),
//!   [`splitmix64`] (Steele, Lea & Flood; Vigna's listing) and [`fmix64`]
//!   (MurmurHash3).
//! - [`key`]: [`derive_key`] for a versioned, domain-separated seed tree,
//!   [`stream_key`], the lattice hashes [`cell_hash2`] / [`cell_hash3`] and
//!   their 64-bit forms [`cell_key2`] / [`cell_key3`], and [`unit_f32`] /
//!   [`unit_f64`], which map hash bits to `[0, 1)`.
//!
//! Conventions shared by every twin:
//! - signed cell coordinates enter as their two's-complement `u32` bits
//!   (`ix as u32`; WGSL `bitcast<u32>(ix)`; TypeScript `ix >>> 0`);
//! - all arithmetic wraps modulo 2^32 or 2^64;
//! - no floating-point operation appears on any hash path; floats are only
//!   produced from finished hash bits by [`unit_f32`] / [`unit_f64`].
//!
//! `pcg3d` and `pcg4d` avalanche fully over neighbouring inputs (the low 16
//! bits of each lane), but a flip of an input's high bits only reaches the
//! output's higher bits: that is the published listing, kept for GPU parity.
//! Take values from the top bits ([`unit_f32`], [`unit_f64`], or
//! `h >> (32 - n)` for an `n`-bit choice), never with `% n` or a low-bit mask.
//! [`derive_key`], [`stream_key`] and the 64-bit finalisers avalanche fully.
//!
//! The crate is `no_std` and has no dependencies.

#![no_std]

pub mod key;
pub mod mix;

pub use key::{
    KEY_DERIVATION_TAG, cell_hash2, cell_hash3, cell_key2, cell_key3, derive_key, stream_key,
    unit_f32, unit_f64,
};
pub use mix::{GOLDEN_GAMMA, fmix64, lowbias32, pcg3d, pcg4d, splitmix64};
