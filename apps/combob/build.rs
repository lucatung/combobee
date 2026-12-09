//! Build script: embeds `assets/icon.ico` into the executable's resources on Windows, so Explorer
//! and shortcuts show the app icon. The window icon is set at runtime in `gui::icon`.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_CFG_TARGET_OS").as_deref() == Some(std::ffi::OsStr::new("windows")) {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        winresource::WindowsResource::new()
            .set_icon("assets/icon.ico")
            .compile()
            .expect("failed to embed the Windows executable icon");
    }
}
