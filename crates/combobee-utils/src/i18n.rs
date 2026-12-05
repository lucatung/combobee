//! Bilingual interface text: English and Simplified Chinese, switched at runtime.
//!
//! Static user-visible strings are rendered beside each use with the [`localized!`] macro, and catalogue
//! data carries explicitly constructed [`LocalizedText`] pairs. Text that contains runtime values is
//! formatted by the caller and stored in [`LocalizedDynamicText`].
//!
//! The choice is process-wide; it lasts for the session and starts in English.

use std::sync::atomic::{AtomicU8, Ordering};

/// User-facing text in each supported interface language.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalizedText {
    pub english: &'static str,
    pub chinese: &'static str,
}

impl LocalizedText {
    pub const fn new(english: &'static str, chinese: &'static str) -> Self {
        Self { english, chinese }
    }

    /// Renders the text in the current interface language.
    pub fn render(self) -> &'static str {
        match Language::current() {
            Language::English => self.english,
            Language::Chinese => self.chinese,
        }
    }
}

/// Owned text in each supported interface language.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalizedDynamicText {
    english: String,
    chinese: String,
}

impl LocalizedDynamicText {
    pub fn new(english: impl Into<String>, chinese: impl Into<String>) -> Self {
        Self {
            english: english.into(),
            chinese: chinese.into(),
        }
    }

    /// Renders the text in the current interface language.
    pub fn render(&self) -> &str {
        match Language::current() {
            Language::English => &self.english,
            Language::Chinese => &self.chinese,
        }
    }
}

impl From<LocalizedText> for LocalizedDynamicText {
    fn from(text: LocalizedText) -> Self {
        Self::new(text.english, text.chinese)
    }
}

/// The languages the interface offers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Language {
    English,
    Chinese,
}

/// The current language, encoded for the atomic that backs [`Language::current`].
static LANGUAGE: AtomicU8 = AtomicU8::new(Language::English as u8);

impl Language {
    /// The language the interface displays.
    pub fn current() -> Self {
        match LANGUAGE.load(Ordering::Relaxed) {
            1 => Self::Chinese,
            _ => Self::English,
        }
    }

    /// Switches the language used by subsequent localization calls.
    pub fn set(self) {
        LANGUAGE.store(self as u8, Ordering::Relaxed);
    }
}

/// The English or Chinese text for the current interface language.
#[macro_export]
macro_rules! localized {
    ($english:literal, $chinese:literal $(,)?) => {
        match $crate::i18n::Language::current() {
            $crate::i18n::Language::English => $english,
            $crate::i18n::Language::Chinese => $chinese,
        }
    };
}

// Re-export the macro so it also resolves through this module.
pub use crate::localized;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localized_text_follows_language_changes() {
        let static_text = LocalizedText::new("Models", "模型");
        let text = LocalizedDynamicText::new("2 models: example", "2 个模型：example");
        Language::Chinese.set();
        assert_eq!(localized!("Models", "模型"), "模型");
        assert_eq!(static_text.render(), "模型");
        assert_eq!(text.render(), "2 个模型：example");
        Language::English.set();
        assert_eq!(localized!("Models", "模型"), "Models");
        assert_eq!(static_text.render(), "Models");
        assert_eq!(text.render(), "2 models: example");
        Language::Chinese.set();
        assert_eq!(static_text.render(), "模型");
        assert_eq!(text.render(), "2 个模型：example");
        Language::English.set();
    }
}
