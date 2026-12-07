//! Borrowed luminance images and errors.

use core::fmt;

/// A borrowed row-major luminance image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Image<'a> {
    data: &'a [f32],
    width: usize,
    height: usize,
}

impl<'a> Image<'a> {
    /// Wraps `data` (row-major, `width * height` values).
    ///
    /// # Errors
    /// [`TextureStatsError::Empty`] for a zero dimension,
    /// [`TextureStatsError::SizeMismatch`] when `data` has another length.
    pub fn new(data: &'a [f32], width: usize, height: usize) -> Result<Self, TextureStatsError> {
        if width == 0 || height == 0 {
            return Err(TextureStatsError::Empty);
        }
        if width.checked_mul(height) != Some(data.len()) {
            return Err(TextureStatsError::SizeMismatch);
        }
        Ok(Self {
            data,
            width,
            height,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// The pixels, row-major.
    #[must_use]
    pub const fn data(&self) -> &'a [f32] {
        self.data
    }

    pub(crate) fn at(&self, x: usize, y: usize) -> f64 {
        f64::from(self.data[y * self.width + x])
    }

    pub(crate) fn to_f64(self) -> Vec<f64> {
        self.data.iter().map(|v| f64::from(*v)).collect()
    }

    pub(crate) fn square(&self) -> Result<usize, TextureStatsError> {
        if self.width == self.height {
            Ok(self.width)
        } else {
            Err(TextureStatsError::NotSquare)
        }
    }
}

/// Why a statistic could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureStatsError {
    /// A dimension is zero.
    Empty,
    /// The data length is not `width * height`.
    SizeMismatch,
    /// The statistic is defined for square images only.
    NotSquare,
    /// A parameter is out of range for this image; the payload names it.
    InvalidParameter(&'static str),
}

impl fmt::Display for TextureStatsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("image has a zero dimension"),
            Self::SizeMismatch => f.write_str("image data length is not width * height"),
            Self::NotSquare => f.write_str("statistic needs a square image"),
            Self::InvalidParameter(name) => write!(f, "parameter {name} is out of range"),
        }
    }
}

impl std::error::Error for TextureStatsError {}

pub(crate) fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Population standard deviation.
pub(crate) fn std_dev(values: &[f64]) -> f64 {
    let m = mean(values);
    (values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / values.len() as f64).sqrt()
}
