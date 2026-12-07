//! Windows, stable point identities and errors.

use core::fmt;

/// A half-open axis-aligned window: a point `p` is inside when
/// `min[a] <= p[a] < max[a]` on both axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Window {
    /// A window from its corners.
    #[must_use]
    pub const fn new(min: [f64; 2], max: [f64; 2]) -> Self {
        Self { min, max }
    }

    /// Whether `p` lies inside the half-open window.
    #[must_use]
    pub fn contains(&self, p: [f64; 2]) -> bool {
        p[0] >= self.min[0] && p[0] < self.max[0] && p[1] >= self.min[1] && p[1] < self.max[1]
    }

    /// Width and height.
    #[must_use]
    pub fn size(&self) -> [f64; 2] {
        [self.max[0] - self.min[0], self.max[1] - self.min[1]]
    }

    /// Area.
    #[must_use]
    pub fn area(&self) -> f64 {
        let [w, h] = self.size();
        w * h
    }

    pub(crate) fn validate(&self) -> Result<(), PointProcessError> {
        let finite = self.min.iter().chain(&self.max).all(|v| v.is_finite());
        if finite && self.min[0] < self.max[0] && self.min[1] < self.max[1] {
            Ok(())
        } else {
            Err(PointProcessError::InvalidWindow)
        }
    }
}

/// Stable identity of a generated point: its global generating cell and its
/// index within that cell. Independent of the window it was generated in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointId {
    /// `[cx, cy]` of the generating cell (for cluster children, the parent's cell).
    pub cell: [i32; 2],
    /// Candidate or child index within the cell.
    pub k: u32,
}

/// One generated point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub id: PointId,
    pub position: [f64; 2],
    /// Hashed level-of-detail rank, uniform over `u32` and independent of
    /// existence and priority; see [`crate::lod_subset`].
    pub rank: u32,
}

/// Why a process could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointProcessError {
    /// A window bound is not finite or a side is empty.
    InvalidWindow,
    /// A parameter is out of its documented range; the payload names it.
    InvalidParameter(&'static str),
    /// The window (with its halo) needs cells outside `i32` or more
    /// candidates than [`MAX_CANDIDATES`].
    TooLarge,
}

impl fmt::Display for PointProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWindow => f.write_str("window bounds must be finite with min < max"),
            Self::InvalidParameter(name) => write!(f, "parameter {name} is out of range"),
            Self::TooLarge => f.write_str("window needs too many cells or candidates"),
        }
    }
}

impl std::error::Error for PointProcessError {}

/// Upper bound on candidates (cells times candidates per cell, halo
/// included) a single call may generate.
pub const MAX_CANDIDATES: u64 = 1 << 26;

/// An inclusive range of global cells of side `cell` covering a window
/// expanded by `margin` on every side.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CellRange {
    pub x0: i32,
    pub y0: i32,
    pub width: usize,
    pub height: usize,
}

impl CellRange {
    pub(crate) fn covering(
        window: &Window,
        margin: f64,
        cell: f64,
        per_cell: u64,
    ) -> Result<Self, PointProcessError> {
        let lo = |v: f64| ((v - margin) / cell).floor();
        let hi = |v: f64| ((v + margin) / cell).floor();
        let bounds = [
            lo(window.min[0]),
            lo(window.min[1]),
            hi(window.max[0]),
            hi(window.max[1]),
        ];
        let limit = f64::from(i32::MAX) - 1.0;
        if bounds.iter().any(|b| !b.is_finite() || b.abs() > limit) {
            return Err(PointProcessError::TooLarge);
        }
        let [x0, y0, x1, y1] = bounds.map(|b| b as i64);
        let width = (x1 - x0 + 1) as u64;
        let height = (y1 - y0 + 1) as u64;
        if width
            .checked_mul(height)
            .and_then(|cells| cells.checked_mul(per_cell))
            .is_none_or(|count| count > MAX_CANDIDATES)
        {
            return Err(PointProcessError::TooLarge);
        }
        Ok(Self {
            x0: x0 as i32,
            y0: y0 as i32,
            width: width as usize,
            height: height as usize,
        })
    }

    pub(crate) fn cells(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        (0..self.height).flat_map(move |dy| {
            (0..self.width).map(move |dx| (self.x0 + dx as i32, self.y0 + dy as i32))
        })
    }
}

pub(crate) fn require(ok: bool, name: &'static str) -> Result<(), PointProcessError> {
    if ok {
        Ok(())
    } else {
        Err(PointProcessError::InvalidParameter(name))
    }
}

/// A density callback's value as a keep probability in `[0, 1]`
/// (non-finite values count as 0).
pub(crate) fn keep_probability(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

/// `bits / 2^32`, exact in `f64`, in `[0, 1)`.
pub(crate) fn unit32(bits: u32) -> f64 {
    f64::from(bits) * (1.0 / 4_294_967_296.0)
}
