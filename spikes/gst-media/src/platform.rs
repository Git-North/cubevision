//! What: the only code here that differs between systems.
//! Why: the port's rule is one code path everywhere, with `cfg` kept in one small module per crate.
//! [Claude Sonnet 5.5, 2026-12-10]

/// What: runs the program the way GStreamer needs it run. Why: on macOS its OpenGL parts (used with the
/// hardware video decoder) want an NSApplication on the main thread, so `gst_macos_main` takes that thread and
/// runs the work on another; it warned without this. [Claude Sonnet 5.5, 2026-12-10]
#[cfg(target_os = "macos")]
pub fn run<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    gstreamer::macos_main(work)
}

/// What: elsewhere the work just runs. [Claude Sonnet 5.5, 2026-12-10]
#[cfg(not(target_os = "macos"))]
pub fn run<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    work()
}
