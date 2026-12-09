//! Image files on disk: decoding and encoding supported image formats.
//!
//! [`open`] decodes a file into an [`Image`] and [`save`] writes one back, so this module is the
//! crate's only contact with the `image` dependency. Both touch the disk and may block, so call
//! them from a worker thread.
//!
//! A decoded image keeps the file's sample depth and channel layout: 8-bit files become `u8`
//! images, 16-bit files `u16`, and float files `f32`, with one channel for grayscale, two for
//! grayscale with alpha, three for RGB, and four for RGBA; other layouts are decoded as 8-bit RGBA.
//! [`save`] selects an enabled format from the extension, and JPEG converts every image to 8-bit RGB.

use std::error::Error;
use std::fmt;
use std::path::Path;

use image::{DynamicImage, ImageBuffer, ImageFormat, Pixel};

use crate::image::{Image, Samples};
use crate::preview::{self, DisplayRange};

/// Why an image file could not be read or written.
///
/// The message names the path, so it can be reported to the user as it stands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FileError(String);

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for FileError {}

/// Decodes an image file, choosing the sample type and channel layout described in the
/// [module documentation](self).
///
/// Fails with [`FileError`] when the file cannot be opened or decoded.
pub fn open(path: impl AsRef<Path>) -> Result<Image, FileError> {
    let path = path.as_ref();
    let failed = |error: &dyn fmt::Display| FileError(format!("{}: {error}", path.display()));
    let decoded = image::open(path).map_err(|error| failed(&error))?;
    let (width, height) = (decoded.width(), decoded.height());
    let (channels, samples) = match decoded {
        DynamicImage::ImageLuma8(buffer) => (1, Samples::U8(buffer.into_raw())),
        DynamicImage::ImageLumaA8(buffer) => (2, Samples::U8(buffer.into_raw())),
        DynamicImage::ImageRgb8(buffer) => (3, Samples::U8(buffer.into_raw())),
        DynamicImage::ImageRgba8(buffer) => (4, Samples::U8(buffer.into_raw())),
        DynamicImage::ImageLuma16(buffer) => (1, Samples::U16(buffer.into_raw())),
        DynamicImage::ImageLumaA16(buffer) => (2, Samples::U16(buffer.into_raw())),
        DynamicImage::ImageRgb16(buffer) => (3, Samples::U16(buffer.into_raw())),
        DynamicImage::ImageRgba16(buffer) => (4, Samples::U16(buffer.into_raw())),
        DynamicImage::ImageRgb32F(buffer) => (3, Samples::F32(buffer.into_raw())),
        DynamicImage::ImageRgba32F(buffer) => (4, Samples::F32(buffer.into_raw())),
        other => (4, Samples::U8(other.into_rgba8().into_raw())),
    };
    Image::new(width, height, channels, samples).map_err(|error| failed(&error))
}

/// Writes `image` to `path` as a PNG, creating or replacing the file.
///
/// The encoded layout is described in the [module documentation](self). Fails with [`FileError`]
/// when the file cannot be created or written.
pub fn save_png(image: &Image, path: impl AsRef<Path>) -> Result<(), FileError> {
    let path = path.as_ref();
    encode(image)
        .save_with_format(path, ImageFormat::Png)
        .map_err(|error| FileError(format!("{}: {error}", path.display())))
}

/// Writes `image` according to the extension of `path`.
///
/// PNG keeps all supported channel layouts and depths. JPEG writes lossily as 8-bit RGB, as
/// required by the format. Other formats use the enabled `image` crate encoder. Fails for missing
/// or unsupported extensions and when the file cannot be written.
pub fn save(image: &Image, path: impl AsRef<Path>) -> Result<(), FileError> {
    let path = path.as_ref();
    let format = path
        .extension()
        .and_then(ImageFormat::from_extension)
        .filter(|format| format.writing_enabled())
        .ok_or_else(|| {
            FileError(format!(
                "{}: output extension is missing or unsupported",
                path.display()
            ))
        })?;
    let encoded = if format == ImageFormat::Jpeg {
        DynamicImage::ImageRgb8(encode(image).into_rgb8())
    } else {
        encode(image)
    };
    encoded
        .save_with_format(path, format)
        .map_err(|error| FileError(format!("{}: {error}", path.display())))
}

fn encode(image: &Image) -> DynamicImage {
    let (width, height) = (image.width(), image.height());
    match (image.samples(), image.channels()) {
        (Samples::U8(samples), 1) => {
            DynamicImage::ImageLuma8(buffer(width, height, samples.clone()))
        }
        (Samples::U8(samples), 2) => {
            DynamicImage::ImageLumaA8(buffer(width, height, samples.clone()))
        }
        (Samples::U8(samples), 3) => {
            DynamicImage::ImageRgb8(buffer(width, height, samples.clone()))
        }
        (Samples::U8(samples), 4) => {
            DynamicImage::ImageRgba8(buffer(width, height, samples.clone()))
        }
        (Samples::U16(samples), 1) => {
            DynamicImage::ImageLuma16(buffer(width, height, samples.clone()))
        }
        (Samples::U16(samples), 2) => {
            DynamicImage::ImageLumaA16(buffer(width, height, samples.clone()))
        }
        (Samples::U16(samples), 3) => {
            DynamicImage::ImageRgb16(buffer(width, height, samples.clone()))
        }
        (Samples::U16(samples), 4) => {
            DynamicImage::ImageRgba16(buffer(width, height, samples.clone()))
        }
        _ => DynamicImage::ImageRgba8(buffer(
            width,
            height,
            preview::to_rgba(image, DisplayRange::Full).pixels,
        )),
    }
}

fn buffer<P: Pixel>(
    width: u32,
    height: u32,
    samples: Vec<P::Subpixel>,
) -> ImageBuffer<P, Vec<P::Subpixel>> {
    ImageBuffer::from_raw(width, height, samples).expect("an image keeps the extent of its samples")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::SampleType;
    use crate::testing::TempDir;

    #[test]
    fn a_round_trip_keeps_depth_channels_and_samples() {
        let dir = TempDir::new("io");
        let image = Image::new(
            2,
            2,
            3,
            vec![0u8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
        )
        .unwrap();

        save_png(&image, dir.path("a.png")).unwrap();
        let decoded = open(dir.path("a.png")).unwrap();

        assert_eq!(decoded, image);
    }

    #[test]
    fn sixteen_bit_grayscale_keeps_its_samples() {
        let dir = TempDir::new("io16");
        let image = Image::new(2, 1, 1, vec![0u16, 40_000]).unwrap();

        save_png(&image, dir.path("g.png")).unwrap();
        let decoded = open(dir.path("g.png")).unwrap();

        assert_eq!(decoded.sample_type(), SampleType::U16);
        assert_eq!(decoded.channels(), 1);
        assert_eq!(decoded.get(1, 0, 0), 40_000.0);
    }

    #[test]
    fn other_sample_types_are_written_as_rgba8_over_their_full_range() {
        let dir = TempDir::new("iofloat");
        let image = Image::new(2, 1, 1, vec![0.0f32, 1.0]).unwrap();

        save_png(&image, dir.path("f.png")).unwrap();
        let decoded = open(dir.path("f.png")).unwrap();

        assert_eq!(decoded.channels(), 4);
        assert_eq!(decoded.sample_type(), SampleType::U8);
        assert_eq!(decoded.get(0, 0, 0), 0.0);
        assert_eq!(decoded.get(1, 0, 0), 255.0);
        assert_eq!(decoded.get(1, 0, 3), 255.0);
    }

    #[test]
    fn a_path_that_cannot_be_written_fails_and_names_it() {
        let dir = TempDir::new("iofail");
        let image = Image::new(1, 1, 1, vec![0u8]).unwrap();

        let error = save_png(&image, dir.path("missing/a.png")).unwrap_err();

        assert!(error.to_string().contains("a.png"));
    }

    #[test]
    fn save_selects_an_enabled_format_from_the_extension() {
        let dir = TempDir::new("save-formats");
        let image = Image::new(2, 1, 3, vec![0u8, 0, 0, 255, 255, 255]).unwrap();

        save(&image, dir.path("image.PNG")).unwrap();
        let png = open(dir.path("image.PNG")).unwrap();
        assert_eq!(png, image);

        save(&image, dir.path("image.jpeg")).unwrap();
        let jpeg = open(dir.path("image.jpeg")).unwrap();
        assert_eq!((jpeg.width(), jpeg.height(), jpeg.channels()), (2, 1, 3));

        save(&image, dir.path("image.bmp")).unwrap();
        assert_eq!(open(dir.path("image.bmp")).unwrap().width(), 2);

        let error = save(&image, dir.path("image.txt")).unwrap_err();
        assert!(error.to_string().contains("unsupported"));
    }
}
