//! Font fallback for text outside egui's built-in fonts.
//!
//! This build turns egui's bundled fonts off, so every glyph comes from the system: a character
//! egui cannot draw is taken from the first installed candidate that has it, and nothing is
//! bundled. Set `COMBOBEE_FONT` to put a font file first among the fallbacks.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use egui::{Context, FallbackRequest, FontData, FontInsert, FontProvider};
use skrifa::MetadataProvider as _;

/// The system fonts, mapped on demand.
struct SystemFonts {
    /// Candidate font files, best first.
    paths: Vec<PathBuf>,
    /// What each path has yielded so far: its font, or `None` if it could not be opened.
    loaded: Mutex<HashMap<PathBuf, Option<Arc<FontData>>>>,
}

impl SystemFonts {
    fn new(paths: Vec<PathBuf>) -> Self {
        Self {
            paths,
            loaded: Mutex::new(HashMap::new()),
        }
    }

    /// The font at `path`, or `None` if the file cannot be opened. Each path is opened at most
    /// once, and a failure is remembered too.
    fn load(&self, path: &Path) -> Option<Arc<FontData>> {
        let mut loaded = self
            .loaded
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        loaded
            .entry(path.to_path_buf())
            .or_insert_with(|| {
                let file = std::fs::File::open(path).ok()?;
                // SAFETY: font files are assumed not to shrink while mapped; system fonts are
                // replaced rather than edited in place, which an open mapping also prevents.
                // Mapped read-only, the pages are shared with every other process using the font.
                match unsafe { memmap2::Mmap::map(&file) } {
                    Ok(map) => Some(Arc::new(FontData::from_blob(Arc::new(map), 0))),
                    Err(_) => {
                        let bytes = std::fs::read(path).ok()?;
                        Some(Arc::new(FontData::from_owned(bytes)))
                    }
                }
            })
            .clone()
    }

    /// `path` as a font egui can use, if it has a glyph for `character`.
    fn insert_for(&self, path: &Path, character: char) -> Option<FontInsert> {
        let data = self.load(path)?;
        let covers = skrifa::FontRef::from_index(data.bytes(), data.index)
            .is_ok_and(|font| font.charmap().map(character).is_some());
        if !covers {
            return None;
        }
        let name = format!("fallback:{}", path.display());
        // No families: egui appends the font to the family that asked for it.
        Some(FontInsert::new(&name, (*data).clone(), Vec::new()))
    }
}

impl FontProvider for SystemFonts {
    fn font_for(&self, request: &FallbackRequest<'_>) -> Option<FontInsert> {
        let character = request.cluster.chars().next()?;
        self.paths
            .iter()
            .find_map(|path| self.insert_for(path, character))
    }
}

/// Registers the system fallback fonts. Nothing is mapped until egui asks for a missing character.
pub fn install(context: &Context) {
    context.add_font_provider(Arc::new(SystemFonts::new(candidates())));
}

/// The fallback fonts to try, in priority order, whether or not they exist.
fn candidates() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::env::var_os("COMBOBEE_FONT")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    paths.extend(system_fonts());
    paths
}

#[cfg(target_os = "windows")]
fn system_fonts() -> Vec<PathBuf> {
    let root =
        std::env::var_os("WINDIR").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    in_directory(
        &root.join("Fonts"),
        &[
            "segoeui.ttf",
            "msyh.ttc",
            "msjh.ttc",
            "YuGothR.ttc",
            "malgun.ttf",
            "seguisym.ttf",
        ],
    )
}

#[cfg(target_os = "macos")]
fn system_fonts() -> Vec<PathBuf> {
    in_directory(
        Path::new("/System/Library/Fonts"),
        &[
            "PingFang.ttc",
            "Hiragino Sans GB.ttc",
            "AppleSDGothicNeo.ttc",
            "Supplemental/Arial Unicode.ttf",
        ],
    )
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn system_fonts() -> Vec<PathBuf> {
    [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect()
}

#[cfg(any(target_os = "windows", target_os = "macos"))]
fn in_directory(directory: &Path, names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(|name| directory.join(name)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::FontFamily;

    fn temp_directory(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("combobee-fonts-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn a_file_that_is_missing_or_not_a_font_covers_nothing() {
        let directory = temp_directory("covers");
        let garbage = directory.join("garbage.ttf");
        std::fs::write(&garbage, b"not a font").unwrap();
        let fonts = SystemFonts::new(vec![directory.join("missing.ttf"), garbage]);

        let family = FontFamily::Proportional;
        let request = FallbackRequest {
            cluster: "中",
            family: &family,
        };
        let insert = fonts.font_for(&request);
        std::fs::remove_dir_all(&directory).unwrap();

        assert!(insert.is_none());
    }

    #[test]
    fn a_file_is_mapped_once_and_shared() {
        let directory = temp_directory("shared");
        let path = directory.join("only.ttf");
        let contents = b"not parsed until egui draws with it".to_vec();
        std::fs::write(&path, &contents).unwrap();
        let fonts = SystemFonts::new(vec![path.clone()]);

        let first = fonts.load(&path);
        let second = fonts.load(&path);
        std::fs::remove_dir_all(&directory).unwrap();

        assert_eq!(first.as_ref().unwrap().bytes(), contents);
        assert!(Arc::ptr_eq(
            first.as_ref().unwrap(),
            second.as_ref().unwrap()
        ));
    }

    #[test]
    fn a_font_named_by_the_environment_comes_before_the_system_fonts() {
        // SAFETY: no other test reads or writes this variable.
        unsafe { std::env::set_var("COMBOBEE_FONT", "/custom/font.ttf") };
        let paths = candidates();
        unsafe { std::env::remove_var("COMBOBEE_FONT") };

        assert_eq!(paths[0], PathBuf::from("/custom/font.ttf"));
        assert!(paths.len() > 1);
    }
}
