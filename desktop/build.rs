fn main() {
    for asset in [
        "icons/16x16.png",
        "icons/20x20.png",
        "icons/24x24.png",
        "icons/32x32.png",
        "icons/40x40.png",
        "icons/48x48.png",
        "icons/64x64.png",
        "icons/128x128.png",
        "icons/256x256.png",
        "icons/icon.png",
        "icons/icon.ico",
    ] {
        println!("cargo:rerun-if-changed={asset}");
    }
    tauri_build::build()
}
