//! Image input: one trait for every place images come from.
//!
//! An [`ImageSource`] hands out [`Frame`]s one at a time, so a workflow or a host pulls frames
//! without knowing whether they come from a file, a camera, a network stream, or synthetic test
//! data. The crate ships [`RandomSource`] and [`file::FileSource`].
//!
//! [`ImageSource::next_frame`] may block, so call it from a worker thread. A source is driven by one
//! caller at a time, which is why the method takes `&mut self` and the trait requires [`Send`]. A
//! finite source returns `Ok(None)` once it has no more frames and keeps returning it afterwards; a
//! failure returns `Err`, and a caller may always try again.

use std::error::Error;
use std::fmt;
use std::time::SystemTime;

use crate::image::{Image, ImageError, Sample, SampleType};

pub mod file;

/// One image delivered by an [`ImageSource`].
#[derive(Clone, Debug)]
pub struct Frame {
    pub image: Image,
    /// The position of the frame in its source's sequence, starting at zero.
    pub index: u64,
    /// When the source produced the frame.
    pub captured_at: SystemTime,
}

/// Why a source could not be created or could not deliver a frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SourceError {
    /// The source's configuration was rejected when it was created.
    Invalid(String),
    /// The source could not deliver a frame, for example because a file could not be read.
    Failed(String),
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

impl Error for SourceError {}

impl From<ImageError> for SourceError {
    fn from(error: ImageError) -> Self {
        Self::Invalid(error.to_string())
    }
}

/// A producer of images, pulled one frame at a time.
///
/// See the [module documentation](self) for blocking, threading, and end-of-stream behavior.
pub trait ImageSource: Send {
    /// Produces the next frame, or `Ok(None)` when a finite source has no more.
    ///
    /// May block until a frame is available.
    fn next_frame(&mut self) -> Result<Option<Frame>, SourceError>;
}

/// An endless source of noise images, for testing.
///
/// Every sample is drawn independently and uniformly: over the full range of the sample type for
/// integers, and over `[0, 1)` for floating point. A source created with the same arguments
/// produces the same sequence of frames, so a test can rely on it. It never ends and never fails.
#[derive(Clone, Debug)]
pub struct RandomSource {
    width: u32,
    height: u32,
    channels: u32,
    sample_type: SampleType,
    random: SplitMix64,
    index: u64,
}

impl RandomSource {
    /// Creates a source whose frames are `width × height` pixels with `channels` samples of
    /// `sample_type`.
    ///
    /// Fails with [`SourceError::Invalid`] when a dimension is zero or the image would not fit in
    /// memory addressing.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        sample_type: SampleType,
        seed: u64,
    ) -> Result<Self, SourceError> {
        // Building one empty frame checks the extents with the image's own rules.
        Image::zeros(width, height, channels, sample_type)?;
        Ok(Self {
            width,
            height,
            channels,
            sample_type,
            random: SplitMix64(seed),
            index: 0,
        })
    }

    /// A frame of samples drawn one by one with `sample`.
    fn noise<T: Sample>(
        &mut self,
        mut sample: impl FnMut(&mut SplitMix64) -> T,
    ) -> Result<Image, ImageError> {
        let count = self.width as usize * self.height as usize * self.channels as usize;
        let samples = (0..count).map(|_| sample(&mut self.random)).collect();
        Image::new(self.width, self.height, self.channels, samples)
    }
}

impl ImageSource for RandomSource {
    fn next_frame(&mut self) -> Result<Option<Frame>, SourceError> {
        let image = match self.sample_type {
            SampleType::U8 => self.noise(|random| random.next() as u8),
            SampleType::U16 => self.noise(|random| random.next() as u16),
            SampleType::U32 => self.noise(|random| random.next() as u32),
            SampleType::I8 => self.noise(|random| random.next() as i8),
            SampleType::I16 => self.noise(|random| random.next() as i16),
            SampleType::I32 => self.noise(|random| random.next() as i32),
            SampleType::F32 => self.noise(|random| random.unit() as f32),
            SampleType::F64 => self.noise(SplitMix64::unit),
        };
        let frame = Frame {
            image: image?,
            index: self.index,
            captured_at: SystemTime::now(),
        };
        self.index += 1;
        Ok(Some(frame))
    }
}

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `[0, 1)` with 53 bits of precision.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_frames_have_the_requested_shape_and_a_running_index() {
        let mut source = RandomSource::new(7, 5, 3, SampleType::U16, 1).unwrap();

        for expected in 0..3 {
            let frame = source.next_frame().unwrap().unwrap();
            assert_eq!(frame.index, expected);
            assert_eq!(frame.image.width(), 7);
            assert_eq!(frame.image.height(), 5);
            assert_eq!(frame.image.channels(), 3);
            assert_eq!(frame.image.sample_type(), SampleType::U16);
        }
    }

    #[test]
    fn the_same_seed_repeats_the_sequence_and_frames_differ() {
        let mut first = RandomSource::new(8, 8, 1, SampleType::U8, 42).unwrap();
        let mut second = RandomSource::new(8, 8, 1, SampleType::U8, 42).unwrap();
        let mut other = RandomSource::new(8, 8, 1, SampleType::U8, 43).unwrap();

        let a = first.next_frame().unwrap().unwrap().image;
        let b = first.next_frame().unwrap().unwrap().image;

        assert_eq!(a, second.next_frame().unwrap().unwrap().image);
        assert_eq!(b, second.next_frame().unwrap().unwrap().image);
        assert_ne!(a, b);
        assert_ne!(a, other.next_frame().unwrap().unwrap().image);
    }

    #[test]
    fn floating_point_noise_stays_in_the_unit_interval() {
        for sample_type in [SampleType::F32, SampleType::F64] {
            let mut source = RandomSource::new(16, 16, 2, sample_type, 9).unwrap();
            let image = source.next_frame().unwrap().unwrap().image;

            let values: Vec<f64> = (0..16)
                .flat_map(|y| (0..16).flat_map(move |x| [(x, y, 0), (x, y, 1)]))
                .map(|(x, y, c)| image.get(x, y, c))
                .collect();
            assert!(values.iter().all(|value| (0.0..1.0).contains(value)));
            assert!(values.iter().any(|&value| value > 0.5));
            assert!(values.iter().any(|&value| value < 0.5));
        }
    }

    #[test]
    fn integer_noise_covers_the_range() {
        let mut source = RandomSource::new(64, 64, 1, SampleType::U8, 5).unwrap();
        let image = source.next_frame().unwrap().unwrap().image;

        let samples = image.as_slice::<u8>().unwrap();
        assert!(samples.iter().any(|&value| value < 16));
        assert!(samples.iter().any(|&value| value > 240));
    }

    #[test]
    fn an_empty_extent_is_rejected() {
        let error = RandomSource::new(0, 4, 1, SampleType::U8, 0).unwrap_err();

        assert!(matches!(error, SourceError::Invalid(_)));
    }

    #[test]
    fn sources_are_usable_as_trait_objects_on_another_thread() {
        let mut source: Box<dyn ImageSource> =
            Box::new(RandomSource::new(4, 4, 1, SampleType::F32, 0).unwrap());

        let frame = std::thread::spawn(move || source.next_frame().unwrap().unwrap())
            .join()
            .unwrap();

        assert_eq!(frame.index, 0);
    }
}
