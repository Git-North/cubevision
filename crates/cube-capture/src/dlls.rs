// The GStreamer and GLib libraries the cubevision program links on Windows, by their file names in the official
// MSVC installer. Why a file of its own: the build script of cubevision includes it to delay their loading, and
// `libs` loads the same names by hand before GStreamer is first used; one list keeps the two the same.
// Why only these: a name the program does not import is ignored by the linker, but one this crate loads and the
// installer lacks would be reported missing. [Claude Sonnet 5.5, 2026-12-22]
pub const GSTREAMER_DLLS: [&str; 9] = [
    "gstreamer-1.0-0.dll",
    "gstapp-1.0-0.dll",
    "gstbase-1.0-0.dll",
    "gstvideo-1.0-0.dll",
    "gstaudio-1.0-0.dll",
    "gstpbutils-1.0-0.dll",
    "glib-2.0-0.dll",
    "gobject-2.0-0.dll",
    "gio-2.0-0.dll",
];
