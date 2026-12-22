// What: on Windows (MSVC), has the linker load GStreamer's DLLs when the program first calls them, not when it
// starts. Why: otherwise cubevision cannot start on a PC without GStreamer ("the code execution cannot proceed")
// and so cannot offer to install it; `cube_capture` checks the libraries are there before it calls them.
// Why only the bin: the tests link the same libraries and run where GStreamer is. [Claude Sonnet 5.5, 2026-12-22]

// The same list `cube_capture` loads by hand
include!("../cube-capture/src/dlls.rs");

fn main() {
    println!("cargo:rerun-if-changed=../cube-capture/src/dlls.rs");
    println!("cargo:rerun-if-changed=build.rs");
    let target = |name: &str| std::env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") == "windows" && target("CARGO_CFG_TARGET_ENV") == "msvc" {
        for dll in GSTREAMER_DLLS {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
}
