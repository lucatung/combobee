//! Bilingual interface text: English and Simplified Chinese, switched at runtime.
//!
//! Static user-visible strings are defined beside each use through the [`tr!`] and [`trf!`]
//! macros, and catalogue data carries [`LocalizedText`] pairs. For formatted text stored across
//! frames, [`LocalizedDynamicText`] retains the template and its arguments so it can be rendered
//! in the current language.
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
}

/// A template and owned arguments that can be rendered after the interface language changes.
///
/// Arguments are inserted verbatim; they are not themselves translated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalizedDynamicText {
    template: LocalizedText,
    args: Vec<String>,
}

impl LocalizedDynamicText {
    pub fn new(template: LocalizedText, args: Vec<String>) -> Self {
        Self { template, args }
    }

    /// Formats the text using the current interface language.
    pub fn render(&self) -> String {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        format_localized(self.template, &args)
    }
}

impl From<LocalizedText> for LocalizedDynamicText {
    fn from(template: LocalizedText) -> Self {
        Self::new(template, Vec::new())
    }
}

/// A localized error label followed by an untranslated runtime detail.
pub fn localized_error(detail: String) -> LocalizedDynamicText {
    LocalizedDynamicText::new(lt!("Error: {0}", "错误：{0}"), vec![detail])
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

/// The English or Chinese string for the current interface language.
#[macro_export]
macro_rules! tr {
    ($english:literal, $chinese:literal $(,)?) => {
        $crate::i18n::localized($crate::lt!($english, $chinese))
    };
}

/// A [`LocalizedText`] pair defined beside its use.
#[macro_export]
macro_rules! lt {
    ($english:literal, $chinese:literal $(,)?) => {
        $crate::i18n::LocalizedText::new($english, $chinese)
    };
}

/// The translated `template` with `{0}`-style placeholders replaced by `args`.
#[macro_export]
macro_rules! trf {
    ($english:literal, $chinese:literal, $args:expr $(,)?) => {
        $crate::i18n::format_localized($crate::lt!($english, $chinese), $args)
    };
}

// Re-export the macros in this module so `combobee_utils::i18n::tr!` also resolves.
pub use crate::{lt, tr, trf};

/// The translated `template` with its `{0}`, `{1}`, … placeholders replaced by `args`.
///
/// Placeholders an argument does not fill are left in place; a placeholder the Chinese template
/// drops (such as an English plural suffix) is simply unused.
pub fn format_localized(template: LocalizedText, args: &[&str]) -> String {
    let translated = localized(template);
    let mut text = String::with_capacity(translated.len());
    let mut rest = translated;
    while let Some(start) = rest.find('{') {
        text.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        if let Some(end) = after_open.find('}')
            && after_open[..end].bytes().all(|byte| byte.is_ascii_digit())
        {
            let index = after_open[..end].parse::<usize>().ok();
            if let Some(arg) = index.and_then(|index| args.get(index)) {
                text.push_str(arg);
            } else {
                text.push_str(&rest[start..=start + end + 1]);
            }
            rest = &after_open[end + 1..];
        } else {
            text.push('{');
            rest = after_open;
        }
    }
    text.push_str(rest);
    text
}

/// The catalogue text in the current interface language.
pub fn localized(text: LocalizedText) -> &'static str {
    match Language::current() {
        Language::English => text.english,
        Language::Chinese => text.chinese,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_text_follows_language_changes_and_keeps_arguments() {
        let text = LocalizedDynamicText::new(
            lt!("{0} models: {1}", "{0} 个模型：{1}"),
            vec!["2".into(), "example".into()],
        );
        Language::Chinese.set();
        assert_eq!(text.render(), "2 个模型：example");
        Language::English.set();
        assert_eq!(text.render(), "2 models: example");
        Language::Chinese.set();
        assert_eq!(text.render(), "2 个模型：example");
        Language::English.set();
    }
}
