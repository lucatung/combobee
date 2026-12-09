//! The application icon: the window icon decoded from `assets/logo.png`, and the executable icon
//! `build.rs` embeds from `assets/icon.ico` on Windows.

use winit::window::Icon;

const LOGO_PNG: &[u8] = include_bytes!("../../assets/logo.png");

/// The icon decoded from the embedded logo, or `None` if decoding failed or the platform ignores
/// window icons (macOS, Wayland). Decodes on every call and never panics.
pub fn window_icon() -> Option<Icon> {
    let decoded = image::load_from_memory(LOGO_PNG).ok()?.into_rgba8();
    let (width, height) = decoded.dimensions();
    Icon::from_rgba(decoded.into_raw(), width, height).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_logo_decodes_to_the_exported_size() {
        let decoded = image::load_from_memory(LOGO_PNG).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (256, 256));
        assert!(window_icon().is_some());
    }
}
