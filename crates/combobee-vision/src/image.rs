//! Dense images with a runtime-selected sample type.
//!
//! An [`Image`] is a rectangle of `width × height` pixels, each with `channels` samples, stored as
//! one packed, interleaved buffer: the sample of pixel `(x, y)` in channel `c` sits at index
//! `(y * width + x) * channels + c`. Channels are independent planes over the same pixel grid, and
//! samples keep the host's own numeric type, so a `u16` camera frame or an `f32` float image is
//! stored without being converted on the way in; [`Image::convert`] changes the type when needed.
//!
//! Construction validates that the buffer holds exactly one sample per pixel and channel; every
//! later operation relies on that and indexes without checking.

use std::error::Error;
use std::fmt;

/// The numeric type of an image's samples.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SampleType {
    /// 8-bit unsigned integer, as in most encoded images.
    U8,
    /// 16-bit unsigned integer, as in many camera and depth sensors.
    U16,
    /// 32-bit unsigned integer.
    U32,
    /// 8-bit signed integer, as in gradients and difference images.
    I8,
    /// 16-bit signed integer, as in signed depth or disparity maps.
    I16,
    /// 32-bit signed integer.
    I32,
    /// 32-bit floating point.
    F32,
    /// 64-bit floating point.
    F64,
}

impl SampleType {
    /// The size of one sample in bytes.
    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Whether samples are integers, which round and saturate when converted from `f64`.
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::I8 | Self::I16 | Self::I32
        )
    }
}

/// A typed sample buffer, interleaved as described in the [module documentation](self).
#[derive(Clone, Debug, PartialEq)]
pub enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Samples {
    /// The numeric type of the stored samples.
    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::U8(_) => SampleType::U8,
            Self::U16(_) => SampleType::U16,
            Self::U32(_) => SampleType::U32,
            Self::I8(_) => SampleType::I8,
            Self::I16(_) => SampleType::I16,
            Self::I32(_) => SampleType::I32,
            Self::F32(_) => SampleType::F32,
            Self::F64(_) => SampleType::F64,
        }
    }

    /// The number of scalar samples, counting every channel.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(values) => values.len(),
            Self::U16(values) => values.len(),
            Self::U32(values) => values.len(),
            Self::I8(values) => values.len(),
            Self::I16(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    /// Whether the buffer holds no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The buffer as `u8` samples, or `None` when it holds another type.
    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `u16` samples, or `None` when it holds another type.
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::U16(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `u32` samples, or `None` when it holds another type.
    pub fn as_u32(&self) -> Option<&[u32]> {
        match self {
            Self::U32(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `i8` samples, or `None` when it holds another type.
    pub fn as_i8(&self) -> Option<&[i8]> {
        match self {
            Self::I8(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `i16` samples, or `None` when it holds another type.
    pub fn as_i16(&self) -> Option<&[i16]> {
        match self {
            Self::I16(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `i32` samples, or `None` when it holds another type.
    pub fn as_i32(&self) -> Option<&[i32]> {
        match self {
            Self::I32(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `f32` samples, or `None` when it holds another type.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(values) => Some(values),
            _ => None,
        }
    }

    /// The buffer as `f64` samples, or `None` when it holds another type.
    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(values) => Some(values),
            _ => None,
        }
    }

    pub(crate) fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::U8(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::U16(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::U32(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::I8(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::I16(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::I32(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::F32(values) => values.iter().map(|&value| value.to_f64()).collect(),
            Self::F64(values) => values.clone(),
        }
    }

    pub(crate) fn from_f64_vec(sample_type: SampleType, values: &[f64]) -> Self {
        match sample_type {
            SampleType::U8 => Self::U8(values.iter().map(|&value| u8::from_f64(value)).collect()),
            SampleType::U16 => {
                Self::U16(values.iter().map(|&value| u16::from_f64(value)).collect())
            }
            SampleType::U32 => {
                Self::U32(values.iter().map(|&value| u32::from_f64(value)).collect())
            }
            SampleType::I8 => Self::I8(values.iter().map(|&value| i8::from_f64(value)).collect()),
            SampleType::I16 => {
                Self::I16(values.iter().map(|&value| i16::from_f64(value)).collect())
            }
            SampleType::I32 => {
                Self::I32(values.iter().map(|&value| i32::from_f64(value)).collect())
            }
            SampleType::F32 => {
                Self::F32(values.iter().map(|&value| f32::from_f64(value)).collect())
            }
            SampleType::F64 => Self::F64(values.to_vec()),
        }
    }
}

impl From<Vec<u8>> for Samples {
    fn from(values: Vec<u8>) -> Self {
        Self::U8(values)
    }
}

impl From<Vec<u16>> for Samples {
    fn from(values: Vec<u16>) -> Self {
        Self::U16(values)
    }
}

impl From<Vec<u32>> for Samples {
    fn from(values: Vec<u32>) -> Self {
        Self::U32(values)
    }
}

impl From<Vec<i8>> for Samples {
    fn from(values: Vec<i8>) -> Self {
        Self::I8(values)
    }
}

impl From<Vec<i16>> for Samples {
    fn from(values: Vec<i16>) -> Self {
        Self::I16(values)
    }
}

impl From<Vec<i32>> for Samples {
    fn from(values: Vec<i32>) -> Self {
        Self::I32(values)
    }
}

impl From<Vec<f32>> for Samples {
    fn from(values: Vec<f32>) -> Self {
        Self::F32(values)
    }
}

impl From<Vec<f64>> for Samples {
    fn from(values: Vec<f64>) -> Self {
        Self::F64(values)
    }
}

/// A dense image whose samples all share one numeric type.
///
/// See the [module documentation](self) for the memory layout and the conversion rules applied by
/// [`get`](Self::get), [`set`](Self::set), [`convert`](Self::convert), and the
/// [`filters`](crate::filters) functions.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    width: u32,
    height: u32,
    channels: u32,
    samples: Samples,
}

impl Image {
    /// Creates an image of `width × height` pixels with `channels` samples each.
    ///
    /// Fails when a dimension is zero, the dimensions overflow the address space, or `samples`
    /// does not hold exactly `width * height * channels` values.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        samples: impl Into<Samples>,
    ) -> Result<Self, ImageError> {
        let samples = samples.into();
        let expected = sample_count(width, height, channels)?;
        if samples.len() != expected {
            return Err(ImageError::SampleCount {
                expected,
                actual: samples.len(),
            });
        }
        Ok(Self {
            width,
            height,
            channels,
            samples,
        })
    }

    /// Creates an image filled with zero samples.
    ///
    /// Fails under the same conditions as [`new`](Self::new).
    pub fn zeros(
        width: u32,
        height: u32,
        channels: u32,
        sample_type: SampleType,
    ) -> Result<Self, ImageError> {
        let count = sample_count(width, height, channels)?;
        let samples = match sample_type {
            SampleType::U8 => Samples::U8(vec![0; count]),
            SampleType::U16 => Samples::U16(vec![0; count]),
            SampleType::U32 => Samples::U32(vec![0; count]),
            SampleType::I8 => Samples::I8(vec![0; count]),
            SampleType::I16 => Samples::I16(vec![0; count]),
            SampleType::I32 => Samples::I32(vec![0; count]),
            SampleType::F32 => Samples::F32(vec![0.0; count]),
            SampleType::F64 => Samples::F64(vec![0.0; count]),
        };
        Ok(Self {
            width,
            height,
            channels,
            samples,
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of samples per pixel.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// The numeric type of every sample.
    pub fn sample_type(&self) -> SampleType {
        self.samples.sample_type()
    }

    /// The number of samples in the buffer, equal to `width * height * channels`.
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// The interleaved sample buffer.
    pub fn samples(&self) -> &Samples {
        &self.samples
    }

    /// The interleaved sample buffer for in-place editing.
    ///
    /// Changing the variant or the length would break the image's invariants, so callers must
    /// keep the sample type and the number of samples.
    pub fn samples_mut(&mut self) -> &mut Samples {
        &mut self.samples
    }

    /// Consumes the image and returns its sample buffer.
    pub fn into_samples(self) -> Samples {
        self.samples
    }

    /// Reads one sample as `f64`.
    ///
    /// Panics when `x`, `y`, or `channel` is out of range.
    pub fn get(&self, x: u32, y: u32, channel: u32) -> f64 {
        let index = self.index(x, y, channel);
        match &self.samples {
            Samples::U8(values) => values[index].to_f64(),
            Samples::U16(values) => values[index].to_f64(),
            Samples::U32(values) => values[index].to_f64(),
            Samples::I8(values) => values[index].to_f64(),
            Samples::I16(values) => values[index].to_f64(),
            Samples::I32(values) => values[index].to_f64(),
            Samples::F32(values) => values[index].to_f64(),
            Samples::F64(values) => values[index],
        }
    }

    /// Writes one sample from `f64`, rounding to nearest and saturating for integer sample types.
    /// `NaN` becomes zero for integer types and is kept for floating-point types.
    ///
    /// Panics when `x`, `y`, or `channel` is out of range.
    pub fn set(&mut self, x: u32, y: u32, channel: u32, value: f64) {
        let index = self.index(x, y, channel);
        match &mut self.samples {
            Samples::U8(values) => values[index] = u8::from_f64(value),
            Samples::U16(values) => values[index] = u16::from_f64(value),
            Samples::U32(values) => values[index] = u32::from_f64(value),
            Samples::I8(values) => values[index] = i8::from_f64(value),
            Samples::I16(values) => values[index] = i16::from_f64(value),
            Samples::I32(values) => values[index] = i32::from_f64(value),
            Samples::F32(values) => values[index] = f32::from_f64(value),
            Samples::F64(values) => values[index] = value,
        }
    }

    /// Returns the same pixels in another sample type.
    ///
    /// Integer targets round to nearest and saturate, and turn `NaN` into zero; floating-point
    /// targets keep the value and any non-finite values. The result has the same dimensions and
    /// channel count as `self`.
    pub fn convert(&self, sample_type: SampleType) -> Self {
        Self::from_f64_values(
            self.width,
            self.height,
            self.channels,
            sample_type,
            &self.samples.to_f64_vec(),
        )
    }

    pub(crate) fn from_f64_values(
        width: u32,
        height: u32,
        channels: u32,
        sample_type: SampleType,
        values: &[f64],
    ) -> Self {
        debug_assert_eq!(
            values.len(),
            width as usize * height as usize * channels as usize
        );
        Self {
            width,
            height,
            channels,
            samples: Samples::from_f64_vec(sample_type, values),
        }
    }

    /// Extracts each channel as a dense `f64` plane in row-major order.
    pub fn channel_planes(&self) -> Vec<Vec<f64>> {
        let pixels = self.width as usize * self.height as usize;
        let channels = self.channels as usize;
        let mut planes = vec![vec![0.0; pixels]; channels];
        for (index, value) in self.samples.to_f64_vec().into_iter().enumerate() {
            planes[index % channels][index / channels] = value;
        }
        planes
    }

    pub(crate) fn with_channel_planes(&self, planes: Vec<Vec<f64>>) -> Self {
        let pixels = self.width as usize * self.height as usize;
        let channels = self.channels as usize;
        debug_assert_eq!(planes.len(), channels);
        let mut values = vec![0.0; pixels * channels];
        for (channel, plane) in planes.iter().enumerate() {
            debug_assert_eq!(plane.len(), pixels);
            for (pixel, &value) in plane.iter().enumerate() {
                values[pixel * channels + channel] = value;
            }
        }
        Self::from_f64_values(
            self.width,
            self.height,
            self.channels,
            self.sample_type(),
            &values,
        )
    }

    fn index(&self, x: u32, y: u32, channel: u32) -> usize {
        assert!(
            x < self.width && y < self.height && channel < self.channels,
            "sample ({x}, {y}, {channel}) is outside a {}x{} image with {} channels",
            self.width,
            self.height,
            self.channels
        );
        ((y as usize) * (self.width as usize) + (x as usize)) * (self.channels as usize)
            + channel as usize
    }
}

/// Why an image could not be created.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageError {
    /// The width, height, or channel count is zero.
    ZeroExtent,
    /// The sample buffer does not hold exactly one sample per pixel and channel.
    SampleCount { expected: usize, actual: usize },
    /// `width * height * channels` does not fit in `usize` on this platform.
    TooLarge,
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent => {
                write!(f, "image width, height, and channel count must be non-zero")
            }
            Self::SampleCount { expected, actual } => {
                write!(f, "expected {expected} samples, got {actual}")
            }
            Self::TooLarge => write!(f, "image dimensions overflow the address space"),
        }
    }
}

impl Error for ImageError {}

fn sample_count(width: u32, height: u32, channels: u32) -> Result<usize, ImageError> {
    if width == 0 || height == 0 || channels == 0 {
        return Err(ImageError::ZeroExtent);
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels as usize))
        .ok_or(ImageError::TooLarge)
}

trait Sample: Copy + 'static {
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}

macro_rules! impl_integer_sample {
    ($($type:ty),* $(,)?) => {
        $(impl Sample for $type {
            fn to_f64(self) -> f64 {
                f64::from(self)
            }

            fn from_f64(value: f64) -> Self {
                // Integer casts saturate and map NaN to zero; rounding first keeps the nearest
                // integer without turning an exact half into a neighbour.
                if value.is_nan() {
                    return 0;
                }
                value.round() as Self
            }
        })*
    };
}

impl_integer_sample!(u8, u16, u32, i8, i16, i32);

impl Sample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn from_f64(value: f64) -> Self {
        value as Self
    }
}

impl Sample for f64 {
    fn to_f64(self) -> f64 {
        self
    }

    fn from_f64(value: f64) -> Self {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_images_of_every_sample_type() {
        let image = Image::new(2, 3, 4, vec![0u8; 24]).unwrap();
        assert_eq!((image.width(), image.height(), image.channels()), (2, 3, 4));
        assert_eq!(image.sample_type(), SampleType::U8);
        assert_eq!(image.sample_count(), 24);

        for sample_type in [
            SampleType::U8,
            SampleType::U16,
            SampleType::U32,
            SampleType::I8,
            SampleType::I16,
            SampleType::I32,
            SampleType::F32,
            SampleType::F64,
        ] {
            let zeros = Image::zeros(5, 7, 3, sample_type).unwrap();
            assert_eq!(zeros.sample_type(), sample_type);
            assert_eq!(zeros.samples().sample_type(), sample_type);
            assert_eq!(zeros.sample_count(), 5 * 7 * 3);
        }

        let float = Image::new(1, 1, 2, vec![1.5f32, -2.0]).unwrap();
        assert_eq!(float.samples().as_f32(), Some(&[1.5, -2.0][..]));
    }

    #[test]
    fn rejects_zero_extents_and_mismatched_buffers() {
        assert_eq!(
            Image::new(0, 1, 1, Vec::<u8>::new()).unwrap_err(),
            ImageError::ZeroExtent
        );
        assert_eq!(
            Image::zeros(1, 1, 0, SampleType::U8).unwrap_err(),
            ImageError::ZeroExtent
        );
        assert_eq!(
            Image::new(2, 2, 3, vec![0u8; 11]).unwrap_err(),
            ImageError::SampleCount {
                expected: 12,
                actual: 11
            }
        );
    }

    #[test]
    fn reads_and_writes_samples_by_pixel_and_channel() {
        let mut image = Image::zeros(2, 2, 3, SampleType::U16).unwrap();
        image.set(1, 0, 2, 4095.0);
        image.set(0, 1, 0, 70000.0);
        image.set(1, 1, 1, -4.0);
        assert_eq!(image.get(1, 0, 2), 4095.0);
        assert_eq!(image.get(0, 1, 0), 65535.0);
        assert_eq!(image.get(1, 1, 1), 0.0);
        assert_eq!(
            image.samples().as_u16().unwrap(),
            &[0, 0, 0, 0, 0, 4095, 65535, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn integer_samples_round_and_saturate() {
        let mut image = Image::zeros(1, 3, 1, SampleType::U8).unwrap();
        image.set(0, 0, 0, 12.5);
        image.set(0, 1, 0, 255.6);
        image.set(0, 2, 0, f64::NAN);
        assert_eq!(image.samples().as_u8().unwrap(), &[13, 255, 0]);

        let mut wide = Image::zeros(1, 1, 1, SampleType::U32).unwrap();
        wide.set(0, 0, 0, 4_294_967_295.0);
        assert_eq!(wide.samples().as_u32().unwrap(), &[u32::MAX]);

        let mut signed = Image::zeros(1, 3, 1, SampleType::I8).unwrap();
        signed.set(0, 0, 0, -4.4);
        signed.set(0, 1, 0, -300.0);
        signed.set(0, 2, 0, 130.0);
        assert_eq!(signed.samples().as_i8().unwrap(), &[-4, -128, 127]);
    }

    #[test]
    fn converts_between_sample_types() {
        let image = Image::new(1, 4, 1, vec![300u16, 7, 0, 65535]).unwrap();

        let narrow = image.convert(SampleType::U8);
        assert_eq!(narrow.sample_type(), SampleType::U8);
        assert_eq!(narrow.samples().as_u8().unwrap(), &[255, 7, 0, 255]);

        let float = image.convert(SampleType::F32);
        assert_eq!(
            float.samples().as_f32().unwrap(),
            &[300.0, 7.0, 0.0, 65535.0]
        );

        let negative = Image::new(1, 2, 1, vec![-3.7f64, f64::NAN]).unwrap();
        assert_eq!(
            negative.convert(SampleType::U8).samples().as_u8().unwrap(),
            &[0, 0]
        );
        assert_eq!(
            negative.convert(SampleType::I8).samples().as_i8().unwrap(),
            &[-4, 0]
        );
        assert!(
            negative
                .convert(SampleType::F32)
                .samples()
                .as_f32()
                .unwrap()[1]
                .is_nan()
        );
    }

    #[test]
    fn samples_report_their_own_type() {
        let samples = Samples::from(vec![1u32, 2]);
        assert_eq!(samples.sample_type(), SampleType::U32);
        assert_eq!(samples.len(), 2);
        assert!(!samples.is_empty());
        assert_eq!(samples.as_u32(), Some(&[1, 2][..]));
        assert!(samples.as_u8().is_none());
        assert!(samples.as_u16().is_none());
        assert!(samples.as_i8().is_none());
        assert!(samples.as_i16().is_none());
        assert!(samples.as_i32().is_none());
        assert!(samples.as_f32().is_none());
        assert!(samples.as_f64().is_none());
        assert!(Samples::F64(Vec::new()).is_empty());
    }

    #[test]
    fn sample_types_report_their_layout() {
        assert_eq!(SampleType::U8.bytes(), 1);
        assert_eq!(SampleType::U16.bytes(), 2);
        assert_eq!(SampleType::U32.bytes(), 4);
        assert_eq!(SampleType::I8.bytes(), 1);
        assert_eq!(SampleType::I16.bytes(), 2);
        assert_eq!(SampleType::I32.bytes(), 4);
        assert_eq!(SampleType::F32.bytes(), 4);
        assert_eq!(SampleType::F64.bytes(), 8);
        assert!(SampleType::U8.is_integer());
        assert!(SampleType::U32.is_integer());
        assert!(SampleType::I8.is_integer());
        assert!(SampleType::I16.is_integer());
        assert!(SampleType::I32.is_integer());
        assert!(!SampleType::F32.is_integer());
        assert!(!SampleType::F64.is_integer());
    }
}
