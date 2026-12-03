//! Bilingual interface text: English and Simplified Chinese, switched at runtime.
//!
//! Static user-visible strings are defined beside each use through the [`tr!`] and [`trf!`]
//! macros, and catalogue data carries [`LocalizedText`] pairs; the selection functions below only
//! decide which language is presented. Runtime strings composed from stable English values — host
//! messages and errors — can be passed through [`tr_text`] at display time.
//!
//! The choice is process-wide; it lasts for the session and starts in English.

use std::borrow::Cow;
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

    /// Switches the language. Every string is selected per frame, so the change appears at once.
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

/// The Chinese form of runtime strings that begin with the stable `Error: ` prefix.
///
/// The prefix comes from composed host reports; the detail after it is left as supplied, because
/// it is produced at runtime and has no catalogue entry to look up. Unknown text is returned
/// unchanged rather than being mistaken for a translation failure.
pub fn tr_text(english: &str) -> Cow<'_, str> {
    if Language::current() != Language::Chinese {
        return Cow::Borrowed(english);
    }
    if let Some(detail) = english.strip_prefix("Error: ") {
        return Cow::Owned(format!("错误：{detail}"));
    }
    Cow::Borrowed(english)
}

/// The translated `template` with its `{0}`, `{1}`, … placeholders replaced by `args`.
///
/// Placeholders an argument does not fill are left in place; a placeholder the Chinese template
/// drops (such as an English plural suffix) is simply unused.
pub fn format_localized(template: LocalizedText, args: &[&str]) -> String {
    let translated = match Language::current() {
        Language::English => template.english,
        Language::Chinese => template.chinese,
    };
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
