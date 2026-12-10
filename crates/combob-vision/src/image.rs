//! Dense images: typed buffers, borrowed views, and an image whose sample type is chosen at
//! runtime.
//!
//! - [`ImageBuf<T>`] owns pixels whose samples have the compile-time type `T`.
//! - [`ImageView`] and [`ImageViewMut`] borrow a rectangle of pixels without copying it: a region
//!   of an `ImageBuf`, or external memory such as a camera frame with padded rows.
//! - [`Image`] holds an `ImageBuf` of any [`SampleType`]. Workflows pass it around, and
//!   [`dispatch_image!`](crate::dispatch_image) runs generic code on the buffer inside.
//!
//! Hot loops belong in code that is generic over [`Sample`] and works on slices, rows, or views,
//! which compiles to plain typed loops. [`Image::get`], [`Image::set`], and
//! [`Image::channel_planes`] convert through `f64`. They suit inspection, tests, and algorithms
//! that compute in `f64` anyway.
//!
//! # Layout
//!
//! Samples are interleaved and rows run from top to bottom. Within a row, the sample of pixel `x`
//! in channel `c` sits at index `x * channels + c`. A buffer packs its rows back to back, so all
//! its samples form one slice of `width * height * channels` values. The rows of a view start
//! `stride` samples apart and may have unused samples between them, so read a view row by row.
//!
//! # Extents
//!
//! The width, height, and channel count are at least 1, and `width * height * channels` fits in
//! `usize`. Constructors fail with [`ImageError`] otherwise, so every buffer, view, and image
//! upholds these rules.
//!
//! # Sample conversion
//!
//! Converting a value to an integer sample type rounds to the nearest integer, with ties away from
//! zero, saturates at the type's bounds, and turns `NaN` into zero. Converting to `f32` or `f64`
//! keeps the value, including infinities and `NaN`, and an `f64` beyond the range of `f32` becomes
//! infinite. Every conversion in this module follows these rules, from [`Sample::from_f64`] to
//! [`Image::convert`].

use std::any::Any;
use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::ops::Range;

use crate::dispatch_image;

/// The numeric type of an image's samples.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SampleType {
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
    F32,
    F64,
}

impl SampleType {
    pub const ALL: [Self; 8] = [
        Self::U8,
        Self::U16,
        Self::U32,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::F32,
        Self::F64,
    ];

    /// Looks a type up by its [`name`](Self::name), such as `"u16"`, and returns `None` for any
    /// other string.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|sample_type| sample_type.name() == name)
    }

    /// The Rust name of the type, such as `"u8"` or `"f32"`, which is also its [`Display`] form.
    ///
    /// [`Display`]: fmt::Display
    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    pub const fn is_integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }
}

impl fmt::Display for SampleType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A numeric type that images store: one of the eight [`SampleType`]s.
///
/// The trait is sealed, so the set of sample types stays fixed and [`Image`] can hold each of them.
pub trait Sample:
    Copy + Default + PartialEq + PartialOrd + fmt::Debug + Send + Sync + 'static + sealed::Sealed
{
    const TYPE: SampleType;

    /// Converts the sample to `f64`, which is exact for every sample type.
    fn to_f64(self) -> f64;

    /// Converts `value` following the [module rules](self#sample-conversion).
    fn from_f64(value: f64) -> Self;
}

/// An owned image whose samples have the type `T`, packed as described in the
/// [module documentation](self#layout).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageBuf<T> {
    layout: Layout,
    samples: Vec<T>,
}

impl<T: Sample> ImageBuf<T> {
    /// Takes `samples` as a `width × height` image with `channels` samples per pixel, without
    /// copying them.
    ///
    /// Fails with [`ImageError::ZeroExtent`] or [`ImageError::TooLarge`] when the extents break the
    /// [module rules](self#extents), and with [`ImageError::SampleCount`] when `samples` does not
    /// hold exactly `width * height * channels` values.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        samples: Vec<T>,
    ) -> Result<Self, ImageError> {
        let layout = Layout::packed(width, height, channels)?;
        if samples.len() != layout.span() {
            return Err(ImageError::SampleCount {
                expected: layout.span(),
                actual: samples.len(),
            });
        }
        Ok(Self { layout, samples })
    }

    /// Creates an image with every sample set to `value`.
    ///
    /// Fails like [`new`](Self::new) when the extents are invalid.
    pub fn filled(width: u32, height: u32, channels: u32, value: T) -> Result<Self, ImageError> {
        let layout = Layout::packed(width, height, channels)?;
        Ok(Self {
            layout,
            samples: vec![value; layout.span()],
        })
    }

    pub fn width(&self) -> u32 {
        self.layout.width
    }

    pub fn height(&self) -> u32 {
        self.layout.height
    }

    /// Number of samples per pixel.
    pub fn channels(&self) -> u32 {
        self.layout.channels
    }

    /// All samples, row by row.
    pub fn as_slice(&self) -> &[T] {
        &self.samples
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.samples
    }

    pub fn into_vec(self) -> Vec<T> {
        self.samples
    }

    /// The `width * channels` samples of row `y`.
    ///
    /// Panics when `y` is out of range.
    pub fn row(&self, y: u32) -> &[T] {
        &self.samples[self.layout.row(y)]
    }

    /// Panics when `y` is out of range.
    pub fn row_mut(&mut self, y: u32) -> &mut [T] {
        let range = self.layout.row(y);
        &mut self.samples[range]
    }

    /// The rows from top to bottom, each holding `width * channels` samples.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[T]> + DoubleEndedIterator {
        self.samples.chunks_exact(self.layout.row_len())
    }

    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [T]> + DoubleEndedIterator {
        self.samples.chunks_exact_mut(self.layout.row_len())
    }

    /// The `channels` samples of pixel `(x, y)`.
    ///
    /// Panics when `x` or `y` is out of range.
    pub fn pixel(&self, x: u32, y: u32) -> &[T] {
        &self.samples[self.layout.pixel(x, y)]
    }

    /// Panics when `x` or `y` is out of range.
    pub fn pixel_mut(&mut self, x: u32, y: u32) -> &mut [T] {
        let range = self.layout.pixel(x, y);
        &mut self.samples[range]
    }

    pub fn view(&self) -> ImageView<'_, T> {
        ImageView {
            layout: self.layout,
            samples: &self.samples,
        }
    }

    pub fn view_mut(&mut self) -> ImageViewMut<'_, T> {
        ImageViewMut {
            layout: self.layout,
            samples: &mut self.samples,
        }
    }

    /// Borrows the `width × height` region whose top-left pixel is `(x, y)`, without copying it.
    ///
    /// Fails like [`ImageView::roi`].
    pub fn roi(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<ImageView<'_, T>, ImageError> {
        self.view().roi(x, y, width, height)
    }

    /// Mutably borrows a region, like [`roi`](Self::roi).
    pub fn roi_mut(
        &mut self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<ImageViewMut<'_, T>, ImageError> {
        let (layout, range) = self.layout.region(x, y, width, height)?;
        Ok(ImageViewMut {
            layout,
            samples: &mut self.samples[range],
        })
    }

    /// Applies `f` to every sample, producing an image with the same extents.
    pub fn map<U: Sample>(&self, f: impl FnMut(T) -> U) -> ImageBuf<U> {
        ImageBuf {
            layout: self.layout,
            samples: self.samples.iter().copied().map(f).collect(),
        }
    }

    /// Returns the same pixels with samples of type `U`, converted as described in the
    /// [module documentation](self#sample-conversion). Copies the samples unchanged when `U` is
    /// `T`.
    pub fn convert<U: Sample>(&self) -> ImageBuf<U> {
        if let Some(same) = (self as &dyn Any).downcast_ref::<ImageBuf<U>>() {
            return same.clone();
        }
        self.map(|value| U::from_f64(value.to_f64()))
    }
}

/// A borrowed rectangle of pixels whose samples have the type `T`.
///
/// Its rows start [`stride`](Self::stride) samples apart, as described in the
/// [module documentation](self#layout). A view is as cheap to copy as a slice.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a, T> {
    layout: Layout,
    samples: &'a [T],
}

impl<'a, T: Sample> ImageView<'a, T> {
    /// Borrows `samples` as a `width × height` image with `channels` samples per pixel, whose rows
    /// start `stride` samples apart.
    ///
    /// Fails with [`ImageError::ZeroExtent`] or [`ImageError::TooLarge`] when the extents break the
    /// [module rules](self#extents), with [`ImageError::Stride`] when `stride` is less than
    /// `width * channels`, and with [`ImageError::SampleCount`] when `samples` is shorter than the
    /// `(height - 1) * stride + width * channels` values the view reaches. Samples after the last
    /// row are ignored.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        stride: usize,
        samples: &'a [T],
    ) -> Result<Self, ImageError> {
        let layout = Layout::strided(width, height, channels, stride)?;
        let span = checked_span(layout, samples.len())?;
        Ok(Self {
            layout,
            samples: &samples[..span],
        })
    }

    pub fn width(&self) -> u32 {
        self.layout.width
    }

    pub fn height(&self) -> u32 {
        self.layout.height
    }

    /// Number of samples per pixel.
    pub fn channels(&self) -> u32 {
        self.layout.channels
    }

    /// The distance in samples from the start of one row to the start of the next.
    pub fn stride(&self) -> usize {
        self.layout.stride
    }

    /// The `width * channels` samples of row `y`, without any padding.
    ///
    /// Panics when `y` is out of range.
    pub fn row(&self, y: u32) -> &'a [T] {
        &self.samples[self.layout.row(y)]
    }

    /// The rows from top to bottom, each holding `width * channels` samples without any padding.
    pub fn rows(
        &self,
    ) -> impl ExactSizeIterator<Item = &'a [T]> + DoubleEndedIterator + use<'a, T> {
        let row_len = self.layout.row_len();
        self.samples
            .chunks(self.layout.stride)
            .map(move |row| &row[..row_len])
    }

    /// The `channels` samples of pixel `(x, y)`.
    ///
    /// Panics when `x` or `y` is out of range.
    pub fn pixel(&self, x: u32, y: u32) -> &'a [T] {
        &self.samples[self.layout.pixel(x, y)]
    }

    /// Borrows the `width × height` region whose top-left pixel is `(x, y)` in this view's
    /// coordinates.
    ///
    /// Fails with [`ImageError::ZeroExtent`] when `width` or `height` is zero, and with
    /// [`ImageError::OutOfBounds`] when the region extends past the right or bottom edge.
    pub fn roi(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<ImageView<'a, T>, ImageError> {
        let (layout, range) = self.layout.region(x, y, width, height)?;
        Ok(ImageView {
            layout,
            samples: &self.samples[range],
        })
    }

    /// Copies the pixels into a packed buffer.
    pub fn to_buf(&self) -> ImageBuf<T> {
        let row_len = self.layout.row_len();
        let mut samples = Vec::with_capacity(self.layout.height as usize * row_len);
        for row in self.rows() {
            samples.extend_from_slice(row);
        }
        ImageBuf {
            layout: Layout {
                stride: row_len,
                ..self.layout
            },
            samples,
        }
    }
}

/// A mutably borrowed rectangle of pixels whose samples have the type `T`, laid out like an
/// [`ImageView`].
#[derive(Debug)]
pub struct ImageViewMut<'a, T> {
    layout: Layout,
    samples: &'a mut [T],
}

impl<'a, T: Sample> ImageViewMut<'a, T> {
    /// Mutably borrows `samples` like [`ImageView::new`], and fails under the same conditions.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        stride: usize,
        samples: &'a mut [T],
    ) -> Result<Self, ImageError> {
        let layout = Layout::strided(width, height, channels, stride)?;
        let span = checked_span(layout, samples.len())?;
        Ok(Self {
            layout,
            samples: &mut samples[..span],
        })
    }

    pub fn width(&self) -> u32 {
        self.layout.width
    }

    pub fn height(&self) -> u32 {
        self.layout.height
    }

    /// Number of samples per pixel.
    pub fn channels(&self) -> u32 {
        self.layout.channels
    }

    /// The distance in samples from the start of one row to the start of the next.
    pub fn stride(&self) -> usize {
        self.layout.stride
    }

    pub fn as_view(&self) -> ImageView<'_, T> {
        ImageView {
            layout: self.layout,
            samples: self.samples,
        }
    }

    /// The `width * channels` samples of row `y`, without any padding.
    ///
    /// Panics when `y` is out of range.
    pub fn row_mut(&mut self, y: u32) -> &mut [T] {
        let range = self.layout.row(y);
        &mut self.samples[range]
    }

    /// The rows from top to bottom, each holding `width * channels` samples without any padding.
    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [T]> + DoubleEndedIterator {
        let row_len = self.layout.row_len();
        self.samples
            .chunks_mut(self.layout.stride)
            .map(move |row| &mut row[..row_len])
    }

    /// Panics when `x` or `y` is out of range.
    pub fn pixel_mut(&mut self, x: u32, y: u32) -> &mut [T] {
        let range = self.layout.pixel(x, y);
        &mut self.samples[range]
    }

    /// Mutably borrows a region, and fails like [`ImageView::roi`].
    pub fn roi_mut(
        &mut self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<ImageViewMut<'_, T>, ImageError> {
        let (layout, range) = self.layout.region(x, y, width, height)?;
        Ok(ImageViewMut {
            layout,
            samples: &mut self.samples[range],
        })
    }

    /// Sets every sample in the view to `value`, leaving any padding between rows untouched.
    pub fn fill(&mut self, value: T) {
        for row in self.rows_mut() {
            row.fill(value);
        }
    }

    /// Copies the pixels of `source` into this view.
    ///
    /// Panics when the two differ in width, height, or channel count.
    pub fn copy_from(&mut self, source: ImageView<'_, T>) {
        let (target, from) = (self.layout, source.layout);
        assert!(
            (target.width, target.height, target.channels)
                == (from.width, from.height, from.channels),
            "cannot copy a {}x{} view with {} channels into a {}x{} view with {} channels",
            from.width,
            from.height,
            from.channels,
            target.width,
            target.height,
            target.channels
        );
        for (row, source_row) in self.rows_mut().zip(source.rows()) {
            row.copy_from_slice(source_row);
        }
    }
}

/// An image whose sample type is chosen at runtime: an [`ImageBuf`] of one of the eight
/// [`SampleType`]s.
///
/// Match on the variants, or use [`dispatch_image!`](crate::dispatch_image), to reach the typed
/// buffer.
#[derive(Clone, Debug, PartialEq)]
pub enum Image {
    U8(ImageBuf<u8>),
    U16(ImageBuf<u16>),
    U32(ImageBuf<u32>),
    I8(ImageBuf<i8>),
    I16(ImageBuf<i16>),
    I32(ImageBuf<i32>),
    F32(ImageBuf<f32>),
    F64(ImageBuf<f64>),
}

impl Image {
    /// Takes `samples` like [`ImageBuf::new`], with the sample type given by `T`, and fails under
    /// the same conditions.
    pub fn new<T: Sample>(
        width: u32,
        height: u32,
        channels: u32,
        samples: Vec<T>,
    ) -> Result<Self, ImageError> {
        ImageBuf::new(width, height, channels, samples).map(Self::from)
    }

    /// Creates an image filled with zeros.
    ///
    /// Fails like [`ImageBuf::new`] when the extents are invalid.
    pub fn zeros(
        width: u32,
        height: u32,
        channels: u32,
        sample_type: SampleType,
    ) -> Result<Self, ImageError> {
        with_sample_type!(sample_type, T => {
            ImageBuf::<T>::filled(width, height, channels, T::default()).map(Self::from)
        })
    }

    /// Builds an image from one `f64` plane per channel, each holding `width * height` values row
    /// by row, converted to `sample_type` as described in the
    /// [module documentation](self#sample-conversion).
    ///
    /// Fails with [`ImageError::ZeroExtent`] when `planes` is empty or an extent is zero, with
    /// [`ImageError::TooLarge`] when the extents overflow, and with [`ImageError::SampleCount`]
    /// when a plane does not hold `width * height` values.
    pub fn from_channel_planes(
        width: u32,
        height: u32,
        sample_type: SampleType,
        planes: &[Vec<f64>],
    ) -> Result<Self, ImageError> {
        let channels = u32::try_from(planes.len()).map_err(|_| ImageError::TooLarge)?;
        let layout = Layout::packed(width, height, channels)?;
        let pixels = width as usize * height as usize;
        if let Some(plane) = planes.iter().find(|plane| plane.len() != pixels) {
            return Err(ImageError::SampleCount {
                expected: pixels,
                actual: plane.len(),
            });
        }
        Ok(with_sample_type!(sample_type, T => {
            let mut samples = vec![T::default(); layout.span()];
            for (channel, plane) in planes.iter().enumerate() {
                let targets = samples[channel..].iter_mut().step_by(planes.len());
                for (sample, &value) in targets.zip(plane) {
                    *sample = T::from_f64(value);
                }
            }
            Self::from(ImageBuf { layout, samples })
        }))
    }

    pub fn width(&self) -> u32 {
        dispatch_image!(self, buf => buf.width())
    }

    pub fn height(&self) -> u32 {
        dispatch_image!(self, buf => buf.height())
    }

    /// Number of samples per pixel.
    pub fn channels(&self) -> u32 {
        dispatch_image!(self, buf => buf.channels())
    }

    pub fn sample_type(&self) -> SampleType {
        dispatch_image!(self, _buf: T => T::TYPE)
    }

    /// The smallest and largest finite samples in the image, or `None` when none are finite.
    pub fn finite_sample_range(&self) -> Option<(f64, f64)> {
        dispatch_image!(self, buf => {
            buf
                .as_slice()
                .iter()
                .map(|value| value.to_f64())
                .filter(|value| value.is_finite())
                .fold(None, |range: Option<(f64, f64)>, value| Some(match range {
                    Some((low, high)) => (low.min(value), high.max(value)),
                    None => (value, value),
                }))
        })
    }

    /// The typed buffer, or `None` when the image stores samples of another type.
    pub fn as_buf<T: Sample>(&self) -> Option<&ImageBuf<T>> {
        T::buf_of(self)
    }

    /// The typed buffer, or `None` when the image stores samples of another type.
    pub fn as_buf_mut<T: Sample>(&mut self) -> Option<&mut ImageBuf<T>> {
        T::buf_of_mut(self)
    }

    /// The typed buffer, or the image itself as the error when it stores samples of another type.
    pub fn into_buf<T: Sample>(self) -> Result<ImageBuf<T>, Self> {
        T::take_buf(self)
    }

    /// All samples, row by row, or `None` when the image stores samples of another type.
    pub fn as_slice<T: Sample>(&self) -> Option<&[T]> {
        self.as_buf().map(ImageBuf::as_slice)
    }

    /// The pixels as a buffer of `T`: borrowed when the image already stores `T`, and converted as
    /// described in the [module documentation](self#sample-conversion) otherwise.
    pub fn to_buf<T: Sample>(&self) -> Cow<'_, ImageBuf<T>> {
        match self.as_buf() {
            Some(buf) => Cow::Borrowed(buf),
            None => Cow::Owned(dispatch_image!(self, buf => buf.convert())),
        }
    }

    /// Returns the same pixels in another sample type, converted as described in the
    /// [module documentation](self#sample-conversion).
    pub fn convert(&self, sample_type: SampleType) -> Self {
        dispatch_image!(self, buf => {
            with_sample_type!(sample_type, U => Self::from(buf.convert::<U>()))
        })
    }

    /// Reads one sample as `f64`.
    ///
    /// Each call dispatches on the sample type, so loops over many pixels are faster on the typed
    /// buffer. Panics when `x`, `y`, or `channel` is out of range.
    pub fn get(&self, x: u32, y: u32, channel: u32) -> f64 {
        dispatch_image!(self, buf => buf.samples[buf.layout.sample(x, y, channel)].to_f64())
    }

    /// Writes one sample from `f64`, converted as described in the
    /// [module documentation](self#sample-conversion).
    ///
    /// Each call dispatches on the sample type, so loops over many pixels are faster on the typed
    /// buffer. Panics when `x`, `y`, or `channel` is out of range.
    pub fn set(&mut self, x: u32, y: u32, channel: u32, value: f64) {
        dispatch_image!(self, buf: T => {
            let index = buf.layout.sample(x, y, channel);
            buf.samples[index] = T::from_f64(value);
        })
    }

    /// Copies each channel into its own `f64` plane of `width * height` values, row by row.
    pub fn channel_planes(&self) -> Vec<Vec<f64>> {
        dispatch_image!(self, buf => {
            let channels = buf.channels() as usize;
            (0..channels)
                .map(|channel| {
                    buf.samples[channel..]
                        .iter()
                        .step_by(channels)
                        .map(|value| value.to_f64())
                        .collect()
                })
                .collect()
        })
    }

    /// Builds an image with this image's width, height, and sample type from new channel planes.
    ///
    /// Panics when a plane does not hold `width * height` values or `planes` is empty.
    pub(crate) fn with_channel_planes(&self, planes: Vec<Vec<f64>>) -> Self {
        Self::from_channel_planes(self.width(), self.height(), self.sample_type(), &planes)
            .expect("planes match the image's width and height")
    }
}

impl<T: Sample> From<ImageBuf<T>> for Image {
    fn from(buf: ImageBuf<T>) -> Self {
        T::into_image(buf)
    }
}

/// Runs generic code on the typed buffer inside an [`Image`](crate::image::Image).
///
/// `dispatch_image!(image, buf => body)` matches `image` against every variant and evaluates
/// `body` with `buf` bound to the [`ImageBuf`](crate::image::ImageBuf) inside, so `body` compiles
/// once per sample type and runs as a typed loop. Pass `&Image`, `&mut Image`, or `Image` to bind
/// a shared reference, a mutable reference, or the buffer itself. Write `buf: T` instead of `buf`
/// to also name the sample type `T` inside `body`.
///
/// ```
/// use combob_vision::dispatch_image;
/// use combob_vision::image::{Image, Sample};
///
/// let image = Image::new(2, 1, 1, vec![10u8, 200]).unwrap();
/// let inverted: Image = dispatch_image!(&image, buf: T => {
///     buf.map(|value| T::from_f64(255.0 - value.to_f64())).into()
/// });
/// assert_eq!(inverted.as_slice::<u8>(), Some(&[245, 55][..]));
/// ```
#[macro_export]
macro_rules! dispatch_image {
    ($image:expr, $buf:ident : $T:ident => $body:expr) => {
        match $image {
            $crate::image::Image::U8($buf) => {
                type $T = u8;
                $body
            }
            $crate::image::Image::U16($buf) => {
                type $T = u16;
                $body
            }
            $crate::image::Image::U32($buf) => {
                type $T = u32;
                $body
            }
            $crate::image::Image::I8($buf) => {
                type $T = i8;
                $body
            }
            $crate::image::Image::I16($buf) => {
                type $T = i16;
                $body
            }
            $crate::image::Image::I32($buf) => {
                type $T = i32;
                $body
            }
            $crate::image::Image::F32($buf) => {
                type $T = f32;
                $body
            }
            $crate::image::Image::F64($buf) => {
                type $T = f64;
                $body
            }
        }
    };
    ($image:expr, $buf:ident => $body:expr) => {
        match $image {
            $crate::image::Image::U8($buf) => $body,
            $crate::image::Image::U16($buf) => $body,
            $crate::image::Image::U32($buf) => $body,
            $crate::image::Image::I8($buf) => $body,
            $crate::image::Image::I16($buf) => $body,
            $crate::image::Image::I32($buf) => $body,
            $crate::image::Image::F32($buf) => $body,
            $crate::image::Image::F64($buf) => $body,
        }
    };
}

/// Why an image or view could not be created.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageError {
    /// The width, height, or channel count is zero.
    ZeroExtent,
    /// A buffer or channel plane does not hold exactly `expected` samples, or a view's slice is
    /// shorter than the `expected` samples it reaches.
    SampleCount { expected: usize, actual: usize },
    /// A view's rows would overlap because `stride` is less than the `row_len` samples of a row.
    Stride { stride: usize, row_len: usize },
    /// A region of interest extends past the right or bottom edge of its image.
    OutOfBounds,
    /// The samples the image needs cannot be addressed with `usize` on this platform.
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
            Self::Stride { stride, row_len } => {
                write!(
                    f,
                    "a row stride of {stride} samples is shorter than a row of {row_len} samples"
                )
            }
            Self::OutOfBounds => write!(f, "the region extends outside the image"),
            Self::TooLarge => write!(f, "image dimensions overflow the address space"),
        }
    }
}

impl Error for ImageError {}

/// Where the samples of a buffer or view sit in its slice. The slice starts with the first sample
/// of the first row and ends with the last sample of the last row, so it holds exactly
/// [`span`](Self::span) samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Layout {
    width: u32,
    height: u32,
    channels: u32,
    stride: usize,
}

impl Layout {
    fn packed(width: u32, height: u32, channels: u32) -> Result<Self, ImageError> {
        let row_len = (width as usize)
            .checked_mul(channels as usize)
            .ok_or(ImageError::TooLarge)?;
        Self::strided(width, height, channels, row_len)
    }

    fn strided(width: u32, height: u32, channels: u32, stride: usize) -> Result<Self, ImageError> {
        if width == 0 || height == 0 || channels == 0 {
            return Err(ImageError::ZeroExtent);
        }
        let row_len = (width as usize)
            .checked_mul(channels as usize)
            .ok_or(ImageError::TooLarge)?;
        if stride < row_len {
            return Err(ImageError::Stride { stride, row_len });
        }
        (height as usize - 1)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(row_len))
            .ok_or(ImageError::TooLarge)?;
        Ok(Self {
            width,
            height,
            channels,
            stride,
        })
    }

    fn row_len(&self) -> usize {
        self.width as usize * self.channels as usize
    }

    fn span(&self) -> usize {
        (self.height as usize - 1) * self.stride + self.row_len()
    }

    fn row(&self, y: u32) -> Range<usize> {
        assert!(
            y < self.height,
            "row {y} is outside an image {} rows high",
            self.height
        );
        let start = y as usize * self.stride;
        start..start + self.row_len()
    }

    fn pixel(&self, x: u32, y: u32) -> Range<usize> {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) is outside a {}x{} image",
            self.width,
            self.height
        );
        let start = y as usize * self.stride + x as usize * self.channels as usize;
        start..start + self.channels as usize
    }

    fn sample(&self, x: u32, y: u32, channel: u32) -> usize {
        assert!(
            channel < self.channels,
            "channel {channel} is outside an image with {} channels",
            self.channels
        );
        self.pixel(x, y).start + channel as usize
    }

    /// The layout of a region and the range of samples it spans within this layout's slice.
    fn region(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<(Self, Range<usize>), ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::ZeroExtent);
        }
        let past = |start: u32, extent: u32, limit: u32| {
            start.checked_add(extent).is_none_or(|end| end > limit)
        };
        if past(x, width, self.width) || past(y, height, self.height) {
            return Err(ImageError::OutOfBounds);
        }
        let layout = Self {
            width,
            height,
            channels: self.channels,
            stride: self.stride,
        };
        let start = y as usize * self.stride + x as usize * self.channels as usize;
        Ok((layout, start..start + layout.span()))
    }
}

fn checked_span(layout: Layout, available: usize) -> Result<usize, ImageError> {
    let span = layout.span();
    if available < span {
        return Err(ImageError::SampleCount {
            expected: span,
            actual: available,
        });
    }
    Ok(span)
}

/// Evaluates `body` with `T` naming the Rust type of a runtime [`SampleType`].
macro_rules! with_sample_type {
    ($sample_type:expr, $T:ident => $body:expr) => {
        match $sample_type {
            SampleType::U8 => {
                type $T = u8;
                $body
            }
            SampleType::U16 => {
                type $T = u16;
                $body
            }
            SampleType::U32 => {
                type $T = u32;
                $body
            }
            SampleType::I8 => {
                type $T = i8;
                $body
            }
            SampleType::I16 => {
                type $T = i16;
                $body
            }
            SampleType::I32 => {
                type $T = i32;
                $body
            }
            SampleType::F32 => {
                type $T = f32;
                $body
            }
            SampleType::F64 => {
                type $T = f64;
                $body
            }
        }
    };
}
use with_sample_type;

mod sealed {
    use super::{Image, ImageBuf};

    /// Links each sample type to its [`Image`] variant, out of reach of other crates.
    pub trait Sealed: Sized {
        fn into_image(buf: ImageBuf<Self>) -> Image;
        fn buf_of(image: &Image) -> Option<&ImageBuf<Self>>;
        fn buf_of_mut(image: &mut Image) -> Option<&mut ImageBuf<Self>>;
        fn take_buf(image: Image) -> Result<ImageBuf<Self>, Image>;
    }
}

/// A closure that converts an `f64` to the integer type `$type`: it rounds to the nearest integer
/// with ties away from zero, like `f64::round`, saturates at the type's bounds, and maps NaN to
/// zero.
macro_rules! round_saturating {
    ($type:ty) => {
        |value: f64| {
            // The bounds are integers, so once `value` lies between them, its rounded value does
            // too and no step below overflows. NaN stays NaN, then casts to zero and fails both
            // comparisons.
            let value = value.clamp(<$type>::MIN as f64, <$type>::MAX as f64);
            let whole = value as $type;
            // Exact, because subtracting the truncated part of a float loses no bits.
            let fraction = value - whole as f64;
            whole + <$type>::from(fraction >= 0.5) - <$type>::from(fraction <= -0.5)
        }
    };
}

macro_rules! impl_sample {
    ($($type:ident => $variant:ident, $from_f64:expr;)*) => {$(
        impl Sample for $type {
            const TYPE: SampleType = SampleType::$variant;

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline]
            fn from_f64(value: f64) -> Self {
                $from_f64(value)
            }
        }

        impl sealed::Sealed for $type {
            fn into_image(buf: ImageBuf<Self>) -> Image {
                Image::$variant(buf)
            }

            fn buf_of(image: &Image) -> Option<&ImageBuf<Self>> {
                match image {
                    Image::$variant(buf) => Some(buf),
                    _ => None,
                }
            }

            fn buf_of_mut(image: &mut Image) -> Option<&mut ImageBuf<Self>> {
                match image {
                    Image::$variant(buf) => Some(buf),
                    _ => None,
                }
            }

            fn take_buf(image: Image) -> Result<ImageBuf<Self>, Image> {
                match image {
                    Image::$variant(buf) => Ok(buf),
                    other => Err(other),
                }
            }
        }
    )*};
}

// `f64::round` compiles to a library call on x86-64 targets without SSE4.1, so integer
// conversions round with casts and comparisons instead.
impl_sample! {
    u8 => U8, round_saturating!(u8);
    u16 => U16, round_saturating!(u16);
    u32 => U32, round_saturating!(u32);
    i8 => I8, round_saturating!(i8);
    i16 => I16, round_saturating!(i16);
    i32 => I32, round_saturating!(i32);
    f32 => F32, |value: f64| value as f32;
    f64 => F64, |value: f64| value;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_images_of_every_sample_type() {
        let image = Image::new(2, 3, 4, vec![0u8; 24]).unwrap();
        assert_eq!((image.width(), image.height(), image.channels()), (2, 3, 4));
        assert_eq!(image.sample_type(), SampleType::U8);

        for sample_type in SampleType::ALL {
            let zeros = Image::zeros(5, 7, 3, sample_type).unwrap();
            assert_eq!(zeros.sample_type(), sample_type);
            assert_eq!((zeros.width(), zeros.height(), zeros.channels()), (5, 7, 3));
            assert_eq!(zeros.get(4, 6, 2), 0.0);
        }

        let float = Image::new(1, 1, 2, vec![1.5f32, -2.0]).unwrap();
        assert_eq!(float.as_slice::<f32>(), Some(&[1.5, -2.0][..]));
        assert_eq!(float.as_slice::<f64>(), None);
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
        assert_eq!(
            ImageBuf::filled(u32::MAX, u32::MAX, u32::MAX, 0u8).unwrap_err(),
            ImageError::TooLarge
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
            image.as_slice::<u16>().unwrap(),
            &[0, 0, 0, 0, 0, 4095, 65535, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn observes_finite_float_sample_ranges() {
        let image = Image::new(3, 1, 1, vec![100.0f32, 750.0, f32::NAN]).unwrap();
        assert_eq!(image.finite_sample_range(), Some((100.0, 750.0)));

        let invalid = Image::new(1, 1, 1, vec![f64::INFINITY]).unwrap();
        assert_eq!(invalid.finite_sample_range(), None);
    }

    #[test]
    #[should_panic(expected = "channel 3 is outside an image with 3 channels")]
    fn reading_a_missing_channel_panics() {
        Image::zeros(2, 2, 3, SampleType::U8).unwrap().get(0, 0, 3);
    }

    #[test]
    fn integer_samples_round_and_saturate() {
        let mut image = Image::zeros(1, 3, 1, SampleType::U8).unwrap();
        image.set(0, 0, 0, 12.5);
        image.set(0, 1, 0, 255.6);
        image.set(0, 2, 0, f64::NAN);
        assert_eq!(image.as_slice::<u8>().unwrap(), &[13, 255, 0]);

        let mut wide = Image::zeros(1, 1, 1, SampleType::U32).unwrap();
        wide.set(0, 0, 0, 4_294_967_295.0);
        assert_eq!(wide.as_slice::<u32>().unwrap(), &[u32::MAX]);

        let mut signed = Image::zeros(1, 3, 1, SampleType::I8).unwrap();
        signed.set(0, 0, 0, -4.4);
        signed.set(0, 1, 0, -300.0);
        signed.set(0, 2, 0, 130.0);
        assert_eq!(signed.as_slice::<i8>().unwrap(), &[-4, -128, 127]);
    }

    #[test]
    fn integer_conversion_matches_rounding_then_saturating() {
        fn check<T: Sample + TryFrom<i64>>(low: i64, high: i64) {
            let values = [
                0.0,
                -0.0,
                0.5,
                -0.5,
                0.49999999999999994,
                -0.49999999999999994,
                2.5,
                -2.5,
                high as f64 + 0.4,
                high as f64 + 0.5,
                low as f64 - 0.4,
                low as f64 - 0.5,
                1e300,
                -1e300,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            for value in values {
                let expected = if value.is_nan() {
                    0
                } else {
                    (value.round() as i64).clamp(low, high)
                };
                let expected = T::try_from(expected).ok().expect("expected value fits");
                assert_eq!(T::from_f64(value), expected, "{value} as {}", T::TYPE);
            }
        }
        check::<u8>(u8::MIN.into(), u8::MAX.into());
        check::<u16>(u16::MIN.into(), u16::MAX.into());
        check::<u32>(u32::MIN.into(), u32::MAX.into());
        check::<i8>(i8::MIN.into(), i8::MAX.into());
        check::<i16>(i16::MIN.into(), i16::MAX.into());
        check::<i32>(i32::MIN.into(), i32::MAX.into());
    }

    #[test]
    fn converts_between_sample_types() {
        let image = Image::new(1, 4, 1, vec![300u16, 7, 0, 65535]).unwrap();

        let narrow = image.convert(SampleType::U8);
        assert_eq!(narrow.sample_type(), SampleType::U8);
        assert_eq!(narrow.as_slice::<u8>().unwrap(), &[255, 7, 0, 255]);
        assert_eq!(
            image.convert(SampleType::F32).as_slice::<f32>().unwrap(),
            &[300.0, 7.0, 0.0, 65535.0]
        );
        assert_eq!(image.convert(SampleType::U16), image);

        let negative = Image::new(1, 2, 1, vec![-3.7f64, f64::NAN]).unwrap();
        assert_eq!(
            negative.convert(SampleType::U8).as_slice::<u8>().unwrap(),
            &[0, 0]
        );
        assert_eq!(
            negative.convert(SampleType::I8).as_slice::<i8>().unwrap(),
            &[-4, 0]
        );
        assert!(negative.convert(SampleType::F32).as_slice::<f32>().unwrap()[1].is_nan());
    }

    #[test]
    fn typed_buffers_are_borrowed_when_the_type_matches() {
        let mut image = Image::new(2, 1, 1, vec![1u8, 2]).unwrap();

        assert!(matches!(image.to_buf::<u8>(), Cow::Borrowed(_)));
        let widened = image.to_buf::<f32>();
        assert!(matches!(widened, Cow::Owned(_)));
        assert_eq!(widened.as_slice(), &[1.0, 2.0]);

        image.as_buf_mut::<u8>().unwrap().as_mut_slice()[1] = 9;
        assert!(image.as_buf_mut::<u16>().is_none());
        let image = image.into_buf::<i8>().unwrap_err();
        assert_eq!(image.into_buf::<u8>().unwrap().into_vec(), [1, 9]);
    }

    #[test]
    fn rows_and_pixels_follow_the_interleaved_layout() {
        let samples: Vec<u8> = (0..12).collect();
        let mut buf = ImageBuf::new(2, 3, 2, samples).unwrap();

        assert_eq!(buf.row(1), &[4, 5, 6, 7]);
        assert_eq!(buf.pixel(1, 2), &[10, 11]);
        assert_eq!(buf.rows().len(), 3);
        assert_eq!(buf.rows().next_back(), Some(&[8, 9, 10, 11][..]));

        buf.pixel_mut(0, 0)[1] = 99;
        for row in buf.rows_mut() {
            row[0] += 100;
        }
        assert_eq!(buf.row(0), &[100, 99, 2, 3]);
        assert_eq!(buf.row_mut(2), &mut [108, 9, 10, 11]);
    }

    #[test]
    fn a_region_of_interest_borrows_without_copying() {
        let samples: Vec<u16> = (0..20).collect();
        let buf = ImageBuf::new(5, 4, 1, samples).unwrap();

        let roi = buf.roi(1, 1, 3, 2).unwrap();
        assert_eq!((roi.width(), roi.height(), roi.stride()), (3, 2, 5));
        assert_eq!(roi.rows().collect::<Vec<_>>(), [&[6, 7, 8], &[11, 12, 13]]);
        assert_eq!(roi.pixel(2, 1), &[13]);

        let nested = roi.roi(1, 1, 2, 1).unwrap();
        assert_eq!(
            nested.to_buf(),
            ImageBuf::new(2, 1, 1, vec![12, 13]).unwrap()
        );

        assert_eq!(buf.roi(3, 0, 3, 1).unwrap_err(), ImageError::OutOfBounds);
        assert_eq!(buf.roi(0, 0, 1, 5).unwrap_err(), ImageError::OutOfBounds);
        assert_eq!(buf.roi(0, 0, 0, 1).unwrap_err(), ImageError::ZeroExtent);
        assert_eq!(
            roi.roi(u32::MAX, 0, 1, 1).unwrap_err(),
            ImageError::OutOfBounds
        );
    }

    #[test]
    fn a_view_reads_padded_external_rows() {
        // Two RGB pixels per row, padded to a stride of eight samples; the last row is unpadded.
        let memory = [
            1u8, 2, 3, 4, 5, 6, 0, 0, //
            7, 8, 9, 10, 11, 12,
        ];
        let view = ImageView::new(2, 2, 3, 8, &memory).unwrap();

        assert_eq!(view.row(1), &[7, 8, 9, 10, 11, 12]);
        assert_eq!(view.pixel(1, 0), &[4, 5, 6]);
        assert_eq!(
            view.to_buf().into_vec(),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        );
        assert_eq!(
            ImageView::new(2, 2, 3, 5, &memory).unwrap_err(),
            ImageError::Stride {
                stride: 5,
                row_len: 6
            }
        );
        assert_eq!(
            ImageView::new(2, 2, 3, 8, &memory[..13]).unwrap_err(),
            ImageError::SampleCount {
                expected: 14,
                actual: 13
            }
        );
    }

    #[test]
    fn a_mutable_region_writes_only_inside_itself() {
        let mut buf = ImageBuf::filled(4, 3, 1, 0i16).unwrap();
        let patch = ImageBuf::new(2, 1, 1, vec![-5i16, 5]).unwrap();

        let mut roi = buf.roi_mut(1, 0, 2, 2).unwrap();
        roi.fill(7);
        roi.roi_mut(0, 1, 2, 1).unwrap().copy_from(patch.view());
        roi.pixel_mut(1, 0)[0] = 8;
        assert_eq!(roi.as_view().row(0), &[7, 8]);

        assert_eq!(buf.as_slice(), &[0, 7, 8, 0, 0, -5, 5, 0, 0, 0, 0, 0]);
    }

    #[test]
    #[should_panic(expected = "cannot copy a 2x1 view with 1 channels into a 1x1 view")]
    fn copying_between_views_of_different_extents_panics() {
        let mut target = ImageBuf::filled(1, 1, 1, 0u8).unwrap();
        let source = ImageBuf::filled(2, 1, 1, 0u8).unwrap();
        target.view_mut().copy_from(source.view());
    }

    #[test]
    fn channel_planes_round_trip_through_f64() {
        let image = Image::new(2, 1, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();

        let planes = image.channel_planes();
        assert_eq!(planes, [vec![1.0, 4.0], vec![2.0, 5.0], vec![3.0, 6.0]]);
        assert_eq!(
            Image::from_channel_planes(2, 1, SampleType::I32, &planes).unwrap(),
            image
        );
        assert_eq!(
            Image::from_channel_planes(2, 1, SampleType::U8, &[vec![1.4, 300.0]])
                .unwrap()
                .as_slice::<u8>(),
            Some(&[1, 255][..])
        );
        assert_eq!(
            Image::from_channel_planes(2, 1, SampleType::U8, &[vec![0.0; 2], vec![0.0]])
                .unwrap_err(),
            ImageError::SampleCount {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            Image::from_channel_planes(2, 1, SampleType::U8, &[]).unwrap_err(),
            ImageError::ZeroExtent
        );
    }

    #[test]
    fn sample_types_are_named_like_rust_types() {
        for sample_type in SampleType::ALL {
            assert_eq!(SampleType::from_name(sample_type.name()), Some(sample_type));
        }
        assert_eq!(SampleType::I16.to_string(), "i16");
        assert_eq!(SampleType::from_name("U8"), None);
    }
}
