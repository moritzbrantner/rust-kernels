//! Lattice-cell hashing: the hash-keyed [`Lattice`] and the legacy
//! 256-period [`Permutation`] behind one sealed [`NoiseLattice`] trait.

use hash_kernels::{pcg4d, stream_key};

use crate::worley::{self, WorleySample2, WorleySample3};
use crate::{CombinatorError, Permutation};

/// Stream of [`Lattice::new`]'s key that every lattice hash uses
/// (`"nois"` in ASCII).
pub const NOISE_STREAM: u32 = 0x6e6f_6973;
/// Base stream of the per-octave keys of [`Lattice::octave`].
const OCTAVE_STREAM: u32 = 0x6f63_0000;

/// Hash-keyed lattice of noise cells.
///
/// The hash of integer cell `(ix, iy)` is lane 0 of
/// `hash_kernels::cell_hash2(key, ix, iy, NOISE_STREAM)`, i.e.
/// `pcg4d([ix, iy, k.lo, k.hi])` with `k = stream_key(key, NOISE_STREAM)`,
/// which is precomputed here. Cells enter as their two's-complement `u32`
/// bits, so an unbounded lattice repeats only after 2^32 cells per axis
/// instead of the [`Permutation`] table's 256.
///
/// With a period (for tileable bakes), cell coordinates are reduced modulo
/// the period before hashing, so every field built on the lattice repeats
/// exactly every `period` cells on each axis (simplex excepted: its skewed
/// lattice repeats, not its field).
///
/// Which hash bits a field reads is part of its definition: value, gradient,
/// Perlin and simplex corners use the top bits of lane 0, Worley feature
/// points lanes 1 to 3; see each function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lattice {
    key: u64,
    lo: u32,
    hi: u32,
    period: Option<u32>,
}

impl Lattice {
    /// An unbounded lattice keyed by `key` (for example a
    /// `hash_kernels::derive_key` result).
    #[must_use]
    pub const fn new(key: u64) -> Self {
        let k = stream_key(key, NOISE_STREAM);
        Self {
            key,
            lo: k as u32,
            hi: (k >> 32) as u32,
            period: None,
        }
    }

    /// A lattice whose cells repeat every `period` cells on each axis.
    ///
    /// # Errors
    /// [`CombinatorError::InvalidPeriod`] for a zero period.
    pub const fn periodic(key: u64, period: u32) -> Result<Self, CombinatorError> {
        Self::new(key).with_period(Some(period))
    }

    /// The same key with another period (`None` for unbounded).
    ///
    /// # Errors
    /// [`CombinatorError::InvalidPeriod`] for `Some(0)`.
    pub const fn with_period(mut self, period: Option<u32>) -> Result<Self, CombinatorError> {
        if let Some(0) = period {
            return Err(CombinatorError::InvalidPeriod);
        }
        self.period = period;
        Ok(self)
    }

    /// The key this lattice was built from.
    #[must_use]
    pub const fn key(&self) -> u64 {
        self.key
    }

    /// The period in cells, if any.
    #[must_use]
    pub const fn period(&self) -> Option<u32> {
        self.period
    }

    /// The lattice of fractal octave `octave`: key
    /// `stream_key(key, 0x6f63_0000 + octave)`, same period. Octaves of one
    /// key are independent fields, so their sum does not correlate along the
    /// lattice axes. A tileable fractal with lacunarity 2 sets octave `o`'s
    /// period to `period << o` with [`Self::with_period`].
    #[must_use]
    pub const fn octave(&self, octave: u32) -> Self {
        let mut lattice = Self::new(stream_key(self.key, OCTAVE_STREAM.wrapping_add(octave)));
        lattice.period = self.period;
        lattice
    }

    const fn wrap(&self, cell: i64) -> u32 {
        match self.period {
            None => cell as u32,
            Some(period) => cell.rem_euclid(period as i64) as u32,
        }
    }

    /// All four hash lanes of 2D cell `(ix, iy)`.
    #[must_use]
    pub const fn hash2(&self, ix: i64, iy: i64) -> [u32; 4] {
        pcg4d([self.wrap(ix), self.wrap(iy), self.lo, self.hi])
    }

    /// All four hash lanes of 3D cell `(ix, iy, iz)`: lane by lane equal to
    /// `hash_kernels::cell_hash3(key, ix, iy, iz, NOISE_STREAM)`.
    #[must_use]
    pub const fn hash3(&self, ix: i64, iy: i64, iz: i64) -> [u32; 4] {
        let h = pcg4d([self.wrap(ix), self.wrap(iy), self.wrap(iz), self.lo]);
        pcg4d([h[0], h[1], h[2], h[3] ^ self.hi])
    }

    /// All four hash lanes of 4D cell `(ix, iy, iz, iw)`: two `pcg4d` rounds
    /// with the stream key folded in between.
    #[must_use]
    pub const fn hash4(&self, ix: i64, iy: i64, iz: i64, iw: i64) -> [u32; 4] {
        let h = pcg4d([self.wrap(ix), self.wrap(iy), self.wrap(iz), self.wrap(iw)]);
        pcg4d([h[0] ^ self.lo, h[1] ^ self.hi, h[2], h[3]])
    }
}

/// `bits / 2^32`: exact in `f64`, in `[0, 1)`.
#[inline]
fn unit32(bits: u32) -> f64 {
    f64::from(bits) * (1.0 / 4_294_967_296.0)
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for crate::Permutation {}
    impl Sealed for super::Lattice {}
}

/// The lattice-cell hash behind Perlin, simplex and Worley noise: the legacy
/// 256-period [`Permutation`] (outputs unchanged) or the hash-keyed
/// [`Lattice`]. Sealed; the methods are internal.
pub trait NoiseLattice: sealed::Sealed {
    #[doc(hidden)]
    const SKEW_REDUCTION: bool;
    /// The lattice index of an already floored coordinate.
    #[doc(hidden)]
    fn cell(&self, floor: f64) -> i64;
    #[doc(hidden)]
    fn corner2(&self, x: i64, y: i64) -> u8;
    #[doc(hidden)]
    fn corner3(&self, x: i64, y: i64, z: i64) -> u8;
    #[doc(hidden)]
    fn corner4(&self, x: i64, y: i64, z: i64, w: i64) -> u8;
    #[doc(hidden)]
    fn worley2_sample(&self, coordinates: [f64; 2]) -> WorleySample2;
    #[doc(hidden)]
    fn worley3_sample(&self, coordinates: [f64; 3]) -> WorleySample3;
    #[doc(hidden)]
    fn feature2(&self, cell: [i64; 2]) -> ([f64; 2], u64);
    #[doc(hidden)]
    fn feature3(&self, cell: [i64; 3]) -> ([f64; 3], u64);
}

impl NoiseLattice for Permutation {
    const SKEW_REDUCTION: bool = true;

    #[inline]
    fn cell(&self, floor: f64) -> i64 {
        floor.rem_euclid(256.0) as i64
    }

    #[inline]
    fn corner2(&self, x: i64, y: i64) -> u8 {
        self.hash2(x as usize, y as usize)
    }

    #[inline]
    fn corner3(&self, x: i64, y: i64, z: i64) -> u8 {
        self.hash3(x as usize, y as usize, z as usize)
    }

    #[inline]
    fn corner4(&self, x: i64, y: i64, z: i64, w: i64) -> u8 {
        self.hash4(x as usize, y as usize, z as usize, w as usize)
    }

    fn worley2_sample(&self, coordinates: [f64; 2]) -> WorleySample2 {
        worley::table_sample2(self, coordinates)
    }

    fn worley3_sample(&self, coordinates: [f64; 3]) -> WorleySample3 {
        worley::table_sample3(self, coordinates)
    }

    fn feature2(&self, cell: [i64; 2]) -> ([f64; 2], u64) {
        worley::table_feature(self, cell)
    }

    fn feature3(&self, cell: [i64; 3]) -> ([f64; 3], u64) {
        worley::table_feature(self, cell)
    }
}

impl NoiseLattice for Lattice {
    const SKEW_REDUCTION: bool = false;

    #[inline]
    fn cell(&self, floor: f64) -> i64 {
        floor as i64
    }

    #[inline]
    fn corner2(&self, x: i64, y: i64) -> u8 {
        (self.hash2(x, y)[0] >> 24) as u8
    }

    #[inline]
    fn corner3(&self, x: i64, y: i64, z: i64) -> u8 {
        (self.hash3(x, y, z)[0] >> 24) as u8
    }

    #[inline]
    fn corner4(&self, x: i64, y: i64, z: i64, w: i64) -> u8 {
        (self.hash4(x, y, z, w)[0] >> 24) as u8
    }

    fn worley2_sample(&self, coordinates: [f64; 2]) -> WorleySample2 {
        worley::hashed_sample(coordinates, |cell| self.jitter2(cell))
    }

    fn worley3_sample(&self, coordinates: [f64; 3]) -> WorleySample3 {
        worley::hashed_sample(coordinates, |cell| self.jitter3(cell))
    }

    fn feature2(&self, cell: [i64; 2]) -> ([f64; 2], u64) {
        let (jitter, id) = self.jitter2(cell);
        worley::absolute(cell, jitter, id)
    }

    fn feature3(&self, cell: [i64; 3]) -> ([f64; 3], u64) {
        let (jitter, id) = self.jitter3(cell);
        worley::absolute(cell, jitter, id)
    }
}

impl Lattice {
    /// Worley feature jitter in the cell from lanes 1 and 2; id
    /// `lane3 << 32 | lane0`.
    #[inline]
    fn jitter2(&self, cell: [i64; 2]) -> ([f64; 2], u64) {
        let h = self.hash2(cell[0], cell[1]);
        (
            [unit32(h[1]), unit32(h[2])],
            u64::from(h[3]) << 32 | u64::from(h[0]),
        )
    }

    /// Worley feature jitter in the cell from lanes 1 to 3; id
    /// `lane3 << 32 | lane0`.
    #[inline]
    fn jitter3(&self, cell: [i64; 3]) -> ([f64; 3], u64) {
        let h = self.hash3(cell[0], cell[1], cell[2]);
        (
            [unit32(h[1]), unit32(h[2]), unit32(h[3])],
            u64::from(h[3]) << 32 | u64::from(h[0]),
        )
    }
}
