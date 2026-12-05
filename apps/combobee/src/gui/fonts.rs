//! System fonts for egui, which is built without its bundled fonts.
//!
//! The first installed candidate is the primary font; any character it lacks is taken from the
//! first later candidate that has it. Fonts are memory-mapped only when first needed. Set
//! `COMBOBEE_FONT` to put a font file first.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use egui::{Context, FallbackRequest, FontData, FontFamily, FontInsert, FontProvider};
use skrifa::MetadataProvider as _;

/// The system fonts, opened on demand.
struct SystemFonts {
    /// Candidate font files, best first.
    paths: Vec<PathBuf>,
    /// Each path's font once opened; `None` if it could not be.
    loaded: Mutex<HashMap<PathBuf, Option<Arc<FontData>>>>,
}

impl SystemFonts {
    fn new(paths: Vec<PathBuf>) -> Self {
        Self {
            paths,
            loaded: Mutex::new(HashMap::new()),
        }
    }

    /// The font at `path`, or `None` if it cannot be opened. Each path is opened at most once,
    /// failures included.
    fn load(&self, path: &Path) -> Option<Arc<FontData>> {
        let mut loaded = self
            .loaded
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        loaded
            .entry(path.to_path_buf())
            .or_insert_with(|| {
                let file = std::fs::File::open(path).ok()?;
                // SAFETY: system fonts are replaced rather than edited in place, so a mapped
                // file does not shrink underneath us.
                match unsafe { memmap2::Mmap::map(&file) } {
                    Ok(map) => Some(Arc::new(FontData::from_blob(Arc::new(map), 0))),
                    Err(_) => Some(Arc::new(FontData::from_owned(std::fs::read(path).ok()?))),
                }
            })
            .clone()
    }

    /// The font at `path` as an egui insert, if it parses and `accept` approves it.
    fn insert_if(
        &self,
        path: &Path,
        accept: impl Fn(&skrifa::FontRef) -> bool,
    ) -> Option<FontInsert> {
        let data = self.load(path)?;
        let font = skrifa::FontRef::from_index(data.bytes(), data.index).ok()?;
        // No families: egui appends the font to the family that asked for it.
        accept(&font).then(|| {
            FontInsert::new(
                &format!("fallback:{}", path.display()),
                (*data).clone(),
                Vec::new(),
            )
        })
    }
}

impl FontProvider for SystemFonts {
    /// egui measures a family's line height before it asks for missing glyphs. Without a primary
    /// font up front, the first text drawn is laid out and cached with fontless metrics and sits
    /// off the baseline of everything else.
    fn fonts_for_family(&self, _family: &FontFamily) -> Vec<FontInsert> {
        self.paths
            .iter()
            .find_map(|path| self.insert_if(path, |_| true))
            .into_iter()
            .collect()
    }

    fn font_for(&self, request: &FallbackRequest<'_>) -> Option<FontInsert> {
        let character = request.cluster.chars().next()?;
        self.paths
            .iter()
            .find_map(|path| self.insert_if(path, |font| font.charmap().map(character).is_some()))
    }
}

/// Registers the system fonts with egui.
pub fn install(context: &Context) {
    context.add_font_provider(Arc::new(SystemFonts::new(candidates())));
}

/// The fonts to try, in priority order, whether or not they exist.
fn candidates() -> Vec<PathBuf> {
    std::env::var_os("COMBOBEE_FONT")
        .map(PathBuf::from)
        .into_iter()
        .chain(system_fonts())
        .collect()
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

    fn temp_directory(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("combobee-fonts-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn a_file_that_is_missing_or_not_a_font_is_never_used() {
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
        let primary = fonts.fonts_for_family(&family);
        std::fs::remove_dir_all(&directory).unwrap();

        assert!(insert.is_none());
        assert!(primary.is_empty());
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
    fn the_first_text_laid_out_shares_the_baseline_of_later_text() {
        if !candidates().iter().any(|path| path.exists()) {
            return;
        }
        let context = Context::default();
        install(&context);
        context.begin_pass(egui::RawInput::default());
        let font = egui::FontId::proportional(14.0);
        let (first, second) = context.fonts_mut(|fonts| {
            let mut layout = |text: &str| {
                fonts.layout_no_wrap(text.to_owned(), font.clone(), egui::Color32::WHITE)
            };
            (layout("New"), layout("Open"))
        });
        context.end_pass().textures_delta.clear();

        assert_eq!(first.size().y, second.size().y);
        assert_eq!(
            first.rows[0].glyphs[0].pos.y,
            second.rows[0].glyphs[0].pos.y
        );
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
