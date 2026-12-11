use std::fmt;

/// Supported packed pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Gray8,
    Rgb8,
    Rgba8,
}

impl PixelFormat {
    /// Number of bytes per pixel.
    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            PixelFormat::Gray8 => 1,
            PixelFormat::Rgb8 => 3,
            PixelFormat::Rgba8 => 4,
        }
    }
}

/// Errors returned by image buffer and stitching operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StitchError {
    InvalidDimensions,
    BufferTooSmall { expected: usize, actual: usize },
    FormatMismatch { expected: PixelFormat, actual: PixelFormat },
    EmptyInput,
    OutOfBounds,
    LowConfidence { confidence_x1000: u16, threshold_x1000: u16 },
    Io(String),
}

impl fmt::Display for StitchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StitchError::InvalidDimensions => write!(f, "image dimensions must be non-zero"),
            StitchError::BufferTooSmall { expected, actual } => {
                write!(f, "buffer too small: expected at least {expected} bytes, got {actual}")
            }
            StitchError::FormatMismatch { expected, actual } => {
                write!(f, "pixel format mismatch: expected {expected:?}, got {actual:?}")
            }
            StitchError::EmptyInput => write!(f, "at least one frame is required"),
            StitchError::OutOfBounds => write!(f, "stitch coordinates are out of bounds"),
            StitchError::LowConfidence { confidence_x1000, threshold_x1000 } => write!(
                f,
                "alignment confidence {:.3} is below threshold {:.3}",
                *confidence_x1000 as f32 / 1000.0,
                *threshold_x1000 as f32 / 1000.0
            ),
            StitchError::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for StitchError {}

/// Zero-copy borrowed view over packed image bytes.
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
    pub data: &'a [u8],
}

impl<'a> ImageView<'a> {
    /// Creates a tightly packed image view.
    pub fn new(
        width: usize,
        height: usize,
        format: PixelFormat,
        data: &'a [u8],
    ) -> Result<Self, StitchError> {
        let stride = width
            .checked_mul(format.channels())
            .ok_or(StitchError::InvalidDimensions)?;
        Self::with_stride(width, height, stride, format, data)
    }

    /// Creates an image view with a custom row stride in bytes.
    pub fn with_stride(
        width: usize,
        height: usize,
        stride: usize,
        format: PixelFormat,
        data: &'a [u8],
    ) -> Result<Self, StitchError> {
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimensions);
        }
        let min_row_bytes = width
            .checked_mul(format.channels())
            .ok_or(StitchError::InvalidDimensions)?;
        if stride < min_row_bytes {
            return Err(StitchError::BufferTooSmall {
                expected: min_row_bytes,
                actual: stride,
            });
        }
        let expected = stride
            .checked_mul(height - 1)
            .and_then(|v| v.checked_add(min_row_bytes))
            .ok_or(StitchError::InvalidDimensions)?;
        if data.len() < expected {
            return Err(StitchError::BufferTooSmall {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            stride,
            format,
            data,
        })
    }

    /// Returns a slice for a single row (`0..height`).
    #[inline]
    pub fn row(&self, y: usize) -> &'a [u8] {
        let start = y * self.stride;
        let len = self.width * self.format.channels();
        &self.data[start..start + len]
    }
}

/// Zero-copy mutable view over packed image bytes.
#[derive(Debug)]
pub struct ImageMut<'a> {
    pub width: usize,
    #[allow(dead_code)]
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
    pub data: &'a mut [u8],
}

impl<'a> ImageMut<'a> {
    /// Creates a tightly packed mutable image view.
    #[allow(dead_code)]
    pub fn new(
        width: usize,
        height: usize,
        format: PixelFormat,
        data: &'a mut [u8],
    ) -> Result<Self, StitchError> {
        let stride = width
            .checked_mul(format.channels())
            .ok_or(StitchError::InvalidDimensions)?;
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimensions);
        }
        let expected = stride
            .checked_mul(height)
            .ok_or(StitchError::InvalidDimensions)?;
        if data.len() < expected {
            return Err(StitchError::BufferTooSmall {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            stride,
            format,
            data,
        })
    }

    /// Returns a mutable slice for a single row (`0..height`).
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let start = y * self.stride;
        let len = self.width * self.format.channels();
        &mut self.data[start..start + len]
    }
}

/// Owned, tightly packed image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageBuf {
    pub width: usize,
    pub height: usize,
    pub format: PixelFormat,
    pub data: Vec<u8>,
}

impl ImageBuf {
    /// Allocates a zero-filled image buffer.
    pub fn new(width: usize, height: usize, format: PixelFormat) -> Result<Self, StitchError> {
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimensions);
        }
        let len = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(format.channels()))
            .ok_or(StitchError::InvalidDimensions)?;
        Ok(Self {
            width,
            height,
            format,
            data: vec![0; len],
        })
    }

    /// Creates an `ImageBuf` from an existing byte vector.
    #[allow(dead_code)]
    pub fn from_vec(
        width: usize,
        height: usize,
        format: PixelFormat,
        data: Vec<u8>,
    ) -> Result<Self, StitchError> {
        // Validate dimensions and length using ImageView.
        ImageView::new(width, height, format, &data)?;
        Ok(Self {
            width,
            height,
            format,
            data,
        })
    }

    /// Borrows this buffer as an `ImageView`.
    #[inline]
    pub fn as_view(&self) -> ImageView<'_> {
        ImageView {
            width: self.width,
            height: self.height,
            stride: self.width * self.format.channels(),
            format: self.format,
            data: &self.data,
        }
    }

    /// Borrows this buffer as an `ImageMut`.
    #[inline]
    pub fn as_mut(&mut self) -> ImageMut<'_> {
        ImageMut {
            width: self.width,
            height: self.height,
            stride: self.width * self.format.channels(),
            format: self.format,
            data: &mut self.data,
        }
    }
}
