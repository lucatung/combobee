//! Image files on disk as an [`ImageSource`].
//!
//! [`FileSource`] lists the files when it opens and decodes one per
//! [`next_frame`](ImageSource::next_frame) on the calling thread, so it belongs on a worker thread.
//! The decoded image keeps the file's own sample depth and channel layout, as
//! [`crate::io::open`] describes.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::{Frame, ImageSource, SourceError};

const EXTENSIONS: [&str; 3] = ["png", "jpg", "jpeg"];

/// A source that reads one image file, or every image file in a folder, in name order.
#[derive(Clone, Debug)]
pub struct FileSource {
    paths: Vec<PathBuf>,
    next: usize,
    index: u64,
    looping: bool,
}

impl FileSource {
    /// Opens an image file, or a folder holding image files.
    ///
    /// A folder contributes its `.png`, `.jpg`, and `.jpeg` files, compared without regard to
    /// case and sorted by file name; subfolders are not searched. By default the source starts
    /// over after the last file, so it never ends; see [`looping`](Self::looping).
    ///
    /// Fails with [`SourceError::Invalid`] when the path does not exist or a folder holds no
    /// image files. A single file is not decoded here, so a corrupt file is reported by the first
    /// frame instead.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SourceError> {
        let path = path.as_ref();
        let paths = if path.is_dir() {
            let entries = std::fs::read_dir(path)
                .map_err(|error| SourceError::Invalid(format!("{}: {error}", path.display())))?;
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|entry| Some(entry.ok()?.path()))
                .filter(|path| path.is_file() && has_image_extension(path))
                .collect();
            paths.sort();
            if paths.is_empty() {
                return Err(SourceError::Invalid(format!(
                    "{} holds no PNG or JPEG files",
                    path.display()
                )));
            }
            paths
        } else if path.is_file() {
            vec![path.to_path_buf()]
        } else {
            return Err(SourceError::Invalid(format!(
                "{} is not a file or folder",
                path.display()
            )));
        };
        Ok(Self {
            paths,
            next: 0,
            index: 0,
            looping: true,
        })
    }

    /// Chooses whether the source starts over after its last file. A source that does not loop
    /// returns `Ok(None)` from then on.
    pub fn looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }
}

impl ImageSource for FileSource {
    /// Decodes the next file. A file that cannot be read or decoded fails with
    /// [`SourceError::Failed`] naming the path, and the source moves on, so the next call tries
    /// the following file.
    fn next_frame(&mut self) -> Result<Option<Frame>, SourceError> {
        if self.next == self.paths.len() {
            if !self.looping {
                return Ok(None);
            }
            self.next = 0;
        }
        let path = &self.paths[self.next];
        self.next += 1;
        let image =
            crate::io::open(path).map_err(|error| SourceError::Failed(error.to_string()))?;
        let frame = Frame {
            image,
            index: self.index,
            captured_at: SystemTime::now(),
        };
        self.index += 1;
        Ok(Some(frame))
    }
}

fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            EXTENSIONS
                .iter()
                .any(|known| known.eq_ignore_ascii_case(extension))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::SampleType;
    use crate::testing::TempDir;

    fn write_rgb(path: &Path, width: u32, height: u32, value: u8) {
        image::RgbImage::from_pixel(width, height, image::Rgb([value, value / 2, 0]))
            .save(path)
            .unwrap();
    }

    #[test]
    fn a_png_keeps_its_depth_and_channels() {
        let dir = TempDir::new("png");
        write_rgb(&dir.path("a.png"), 5, 4, 200);

        let frame = FileSource::open(dir.path("a.png"))
            .unwrap()
            .next_frame()
            .unwrap()
            .unwrap();

        assert_eq!(frame.index, 0);
        assert_eq!(frame.image.width(), 5);
        assert_eq!(frame.image.height(), 4);
        assert_eq!(frame.image.channels(), 3);
        assert_eq!(frame.image.sample_type(), SampleType::U8);
        assert_eq!(frame.image.get(2, 2, 0), 200.0);
        assert_eq!(frame.image.get(2, 2, 1), 100.0);
    }

    #[test]
    fn grayscale_sixteen_bit_files_become_u16_images() {
        let dir = TempDir::new("gray16");
        image::ImageBuffer::<image::Luma<u16>, _>::from_pixel(3, 3, image::Luma([40_000u16]))
            .save(dir.path("g.png"))
            .unwrap();

        let image = FileSource::open(dir.path("g.png"))
            .unwrap()
            .next_frame()
            .unwrap()
            .unwrap()
            .image;

        assert_eq!(image.sample_type(), SampleType::U16);
        assert_eq!(image.channels(), 1);
        assert_eq!(image.get(1, 1, 0), 40_000.0);
    }

    #[test]
    fn a_folder_is_read_in_name_order_and_loops_by_default() {
        let dir = TempDir::new("folder");
        write_rgb(&dir.path("b.png"), 2, 2, 20);
        write_rgb(&dir.path("a.PNG"), 3, 3, 10);
        std::fs::write(dir.path("notes.txt"), "not an image").unwrap();
        let mut source = FileSource::open(dir.folder()).unwrap();

        let widths: Vec<u32> = (0..3)
            .map(|_| source.next_frame().unwrap().unwrap().image.width())
            .collect();

        assert_eq!(widths, [3, 2, 3]);
    }

    #[test]
    fn a_source_that_does_not_loop_ends() {
        let dir = TempDir::new("finite");
        write_rgb(&dir.path("a.png"), 2, 2, 10);
        let mut source = FileSource::open(dir.folder()).unwrap().looping(false);

        assert!(source.next_frame().unwrap().is_some());
        assert!(source.next_frame().unwrap().is_none());
        assert!(source.next_frame().unwrap().is_none());
    }

    #[test]
    fn a_corrupt_file_fails_and_the_source_moves_on() {
        let dir = TempDir::new("corrupt");
        std::fs::write(dir.path("a.png"), "definitely not a png").unwrap();
        write_rgb(&dir.path("b.png"), 2, 2, 10);
        let mut source = FileSource::open(dir.folder()).unwrap();

        let error = source.next_frame().unwrap_err();
        let frame = source.next_frame().unwrap().unwrap();

        assert!(matches!(&error, SourceError::Failed(message) if message.contains("a.png")));
        assert_eq!(frame.image.width(), 2);
    }

    #[test]
    fn missing_paths_and_empty_folders_are_rejected() {
        let dir = TempDir::new("invalid");

        assert!(matches!(
            FileSource::open(dir.path("missing.png")),
            Err(SourceError::Invalid(_))
        ));
        assert!(matches!(
            FileSource::open(dir.folder()),
            Err(SourceError::Invalid(_))
        ));
    }
}
