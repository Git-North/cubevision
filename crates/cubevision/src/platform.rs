//! What differs between Windows, macOS and Linux in this crate: how to install GStreamer, and how to run a
//! program without a console window. Why one module: the port's rule is one code path everywhere, with `cfg`
//! kept in one small module per crate. The `cfg!` tests are plain `if`s, so every branch is compiled and checked
//! on every system; nothing is hidden from the compiler. [Claude Sonnet 5.5, 2026-12-18]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What: runs a program for its output without a console window of its own. Why: on Windows a program started
/// by a double click has no console, and each program it runs would open one. Nothing to do elsewhere.
/// Moved here from cube-capture, which no longer starts programs. [Claude Sonnet 5.5, 2026-12-18]
pub fn quiet(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW
        command.creation_flags(0x0800_0000);
    }
    command
}

/// What: lets go of the console the program owns when it was started by a double click. Why: that console is
/// empty and would stay open beside the window; a command typed in a terminal shares the terminal's console (more
/// than one process is attached to it) and keeps it. Checked after the move to GStreamer: it is called before
/// GStreamer starts and nothing there writes to the console that matters; the programs started later (winget)
/// are made without a window by `quiet`. Moved here from main.rs, where it was `cfg`'d twice.
/// [Claude Sonnet 5.5, 2026-12-18]
pub fn leave_own_console() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
            fn FreeConsole() -> i32;
        }
        let mut list = [0u32; 2];
        // SAFETY: the list is as long as told; FreeConsole takes nothing
        unsafe {
            if GetConsoleProcessList(list.as_mut_ptr(), 2) == 1 {
                FreeConsole();
            }
        }
    }
}

/// What to type to install GStreamer oneself, with the plugins the media layer uses (base, good, bad, libav).
/// Why these: base has `uridecodebin`, good has the camera sources and `videoflip`, libav and bad decode what
/// phones film (HEVC). [Claude Sonnet 5.5, 2026-12-18]
pub fn gstreamer_command() -> &'static str {
    if cfg!(windows) {
        "winget install gstreamerproject.gstreamer"
    } else if cfg!(target_os = "macos") {
        "brew install gstreamer"
    } else {
        "sudo apt install gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav"
    }
}

/// The libraries a window opens by name on Linux, on Wayland and on X11, and Debian's package of each. Nothing links them,
/// so a system can lack one and only find out as the window starts. From winit's source, each tried by taking it away in a
/// container. [Claude Opus 5.6, 2026-12-23]
const WAYLAND: [(&str, &str); 2] = [("libwayland-client.so.0", "libwayland-client0"), ("libxkbcommon.so.0", "libxkbcommon0")];
const X11: [(&str, &str); 6] = [
    ("libX11.so.6", "libx11-6"),
    ("libX11-xcb.so.1", "libx11-xcb1"),
    ("libXcursor.so.1", "libxcursor1"),
    ("libXi.so.6", "libxi6"),
    ("libxkbcommon.so.0", "libxkbcommon0"),
    ("libxkbcommon-x11.so.0", "libxkbcommon-x11-0"),
];

/// What: why this system cannot open a window, or None when nothing is known to be missing (always, on Windows and macOS).
/// Why before the window is tried: without one of these libraries winit panics, and without the others it names a line of
/// its own source. [Claude Opus 5.6, 2026-12-23]
pub fn window_problem() -> Option<String> {
    if cfg!(any(windows, target_os = "macos")) {
        return None;
    }
    window_lacks(|name| std::env::var_os(name), opens)
}

/// What: the same, told the environment and which libraries open. Wayland first, and empty variables as none: so chooses
/// winit. Why both are given: it is then tried on any system. [Claude Opus 5.6, 2026-12-23]
fn window_lacks(var: impl Fn(&str) -> Option<OsString>, opens: impl Fn(&str) -> bool) -> Option<String> {
    let set = |name: &str| var(name).is_some_and(|value| !value.is_empty());
    let needed: &[(&str, &str)] = if set("WAYLAND_DISPLAY") || set("WAYLAND_SOCKET") {
        &WAYLAND
    } else if set("DISPLAY") {
        &X11
    } else {
        return Some(
            "there is no desktop to open it on, as WAYLAND_DISPLAY and DISPLAY aren't set. \
             `cubevision --help` names the commands that need no window"
                .to_owned(),
        );
    };
    let missing: Vec<_> = needed.iter().filter(|(library, _)| !opens(library)).collect();
    if missing.is_empty() {
        return None;
    }
    let (libraries, packages): (Vec<_>, Vec<_>) = missing.into_iter().copied().unzip();
    Some(format!("it needs {}. To install: sudo apt install {}", libraries.join(", "), packages.join(" ")))
}

/// Whether the system finds this library. It stays open: the window opens it right after. [Claude Opus 5.6, 2026-12-23]
#[cfg(all(unix, not(target_os = "macos")))]
fn opens(library: &str) -> bool {
    unsafe extern "C" {
        fn dlopen(name: *const std::ffi::c_char, how: std::ffi::c_int) -> *mut std::ffi::c_void;
    }
    const RTLD_LAZY: std::ffi::c_int = 1;
    // SAFETY: the name ends with a zero, and the libraries asked for only set themselves up when opened
    std::ffi::CString::new(library).is_ok_and(|name| unsafe { !dlopen(name.as_ptr(), RTLD_LAZY).is_null() })
}

/// Windows and macOS open nothing by name for a window. [Claude Opus 5.6, 2026-12-23]
#[cfg(not(all(unix, not(target_os = "macos"))))]
fn opens(_library: &str) -> bool {
    true
}

/// Whether starting OpenGL can end the program: on Linux, where libEGL is there without a driver behind it. Seen in a
/// container; Windows and macOS start OpenGL in other ways. [Claude Opus 5.6, 2026-12-23]
pub const OPENGL_MAY_PANIC: bool = cfg!(all(unix, not(target_os = "macos")));

/// What to do when no graphics driver can draw the window. Mesa's also draw without a graphics card, on the processor.
/// [Claude Opus 5.6, 2026-12-23]
pub fn graphics_advice() -> &'static str {
    if cfg!(any(windows, target_os = "macos")) {
        "Installing the graphics card's current driver may help"
    } else {
        "To install Mesa's drivers, which also draw without a graphics card: sudo apt install mesa-vulkan-drivers libegl1 libgl1-mesa-dri"
    }
}

/// What to type to install ONNX Runtime oneself; None where no package manager is known to have one the program can
/// use. Why only Homebrew's: the released Windows zip carries its own, and Linux distributions' are often older than
/// the one the program asks for (the README tells how to name one). [Claude Opus 5.6, 2026-12-22]
pub fn runtime_command() -> Option<&'static str> {
    cfg!(target_os = "macos").then_some("brew install onnxruntime")
}

/// What: the folder `os` keeps a user's own program data in, from the environment variables `var` gives; None when
/// they tell nothing. Why the system and the variables are given: each system's rule is then tried on any of them.
/// Why a relative XDG folder is ignored: the XDG rules say so. [Claude Opus 5.6, 2026-12-22]
pub fn data_dir(os: &str, var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let folder = |name: &str| var(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    match os {
        "windows" => folder("LOCALAPPDATA"),
        "macos" => folder("HOME").map(|home| home.join("Library").join("Application Support")),
        _ => folder("XDG_DATA_HOME").filter(|dir| dir.has_root()).or_else(|| folder("HOME").map(|home| home.join(".local").join("share"))),
    }
}

/// What: the folder `os` keeps what a user's programs can make again, from the environment as `data_dir`. Why apart from
/// it: backups and cleaners tell the two apart. [Claude Opus 5.6, 2026-12-23]
pub fn cache_dir(os: &str, var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let folder = |name: &str| var(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    match os {
        "windows" => folder("LOCALAPPDATA"),
        "macos" => folder("HOME").map(|home| home.join("Library").join("Caches")),
        _ => folder("XDG_CACHE_HOME").filter(|dir| dir.has_root()).or_else(|| folder("HOME").map(|home| home.join(".cache"))),
    }
}

/// What: a file of the program's own in `folder` that only this user can read, and that the system deletes once the
/// program is done with it, even when it crashes. Why the system: a program that is killed cleans up nothing, and the
/// file holds pictures of the room. On Unix its name is taken away at once; Windows deletes it as it is closed. What a
/// power cut left there is cleared first. [Claude Opus 5.6, 2026-12-23]
pub fn own_temporary(folder: &Path, name: &str) -> std::io::Result<std::fs::File> {
    let mut dir = std::fs::DirBuilder::new();
    dir.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut dir, 0o700);
    dir.create(folder)?;
    let ours = |file: &str| file.starts_with(&format!("{name}-")) && file.ends_with(".tmp");
    for left in std::fs::read_dir(folder)?.flatten().filter(|file| file.file_name().to_str().is_some_and(ours)) {
        // One that another cubevision still uses is not harmed: elsewhere than on Windows it has no name, and there it is
        // opened below so that nobody else may touch it. [Claude Opus 5.6, 2026-12-23]
        let _ = std::fs::remove_file(left.path());
    }
    let path = folder.join(format!("{name}-{}.tmp", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    // Deleted as it is closed (FILE_FLAG_DELETE_ON_CLOSE), and shared with nobody: Rust lets others read and delete a file
    // it holds open, unless told otherwise. [Claude Opus 5.6, 2026-12-23]
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0400_0000).share_mode(0);
    }
    let file = options.open(&path)?;
    #[cfg(unix)]
    std::fs::remove_file(&path)?;
    Ok(file)
}

/// What: whether nobody can see the window: it is minimized, or on a Mac also covered whole by others or on another desktop. Why
/// macOS is asked itself: egui does not hand on what winit is told of it, nor there that a window is minimized. Windows and
/// Linux say nothing of windows that are covered. [Claude Opus 5.6, 2026-12-26]
pub fn hidden(ctx: &eframe::egui::Context, frame: &eframe::Frame) -> bool {
    ctx.input(|i| i.viewport().minimized == Some(true)) || covered(frame)
}

/// Whether macOS shows nothing of the window. [Claude Opus 5.6, 2026-12-26]
#[cfg(target_os = "macos")]
fn covered(frame: &eframe::Frame) -> bool {
    use objc2_app_kit::{NSView, NSWindowOcclusionState};
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    let Ok(handle) = frame.window_handle() else { return false };
    let RawWindowHandle::AppKit(handle) = handle.as_raw() else { return false };
    // SAFETY: winit's own view, alive as long as `frame` is, and this is the window's thread: `update` is called on no other
    let window = unsafe { handle.ns_view.cast::<NSView>().as_ref() }.window();
    window.is_some_and(|window| !window.occlusionState().contains(NSWindowOcclusionState::Visible))
}

/// The other systems do not tell. [Claude Opus 5.6, 2026-12-26]
#[cfg(not(target_os = "macos"))]
fn covered(_frame: &eframe::Frame) -> bool {
    false
}

/// The package winget installs GStreamer from (Windows only)
pub const WINGET_ID: &str = "gstreamerproject.gstreamer";

/// Whether this system can install GStreamer for the user: Windows, with winget. Why a run of `winget` and not
/// `cfg!(windows)`: a Windows without winget (older, or a server) cannot, and says so by not having it.
pub fn can_install_gstreamer() -> bool {
    cfg!(windows)
        && quiet(Command::new("winget").arg("--version")).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the install hint of the system this runs on is empty or names the wrong package manager.
    #[test]
    fn a_way_to_install_gstreamer_is_told() {
        let command = gstreamer_command();
        assert!(command.contains("gstreamer"), "{command}");
        let manager = if cfg!(windows) {
            "winget"
        } else if cfg!(target_os = "macos") {
            "brew"
        } else {
            "apt"
        };
        assert!(command.contains(manager), "{command}");
        assert!(WINGET_ID.contains("gstreamer"));
    }

    /// Breaks if a system that cannot open a window is not told why and what to install, or one that can is told anything: a
    /// missing library ended in a panic. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn what_a_window_lacks_is_named() {
        let on = |set: &'static [&'static str]| move |name: &str| set.contains(&name).then(|| OsString::from(":0"));
        let all = |_: &str| true;
        assert_eq!(window_lacks(on(&["DISPLAY"]), all), None);
        assert_eq!(window_lacks(on(&["WAYLAND_DISPLAY"]), all), None);
        for nothing in [window_lacks(|_| None, all), window_lacks(|_| Some("".into()), all)] {
            assert!(nothing.is_some_and(|why| why.contains("no desktop") && why.contains("--help")));
        }
        let without = |lacking: &'static str| move |name: &str| name != lacking;
        let said = window_lacks(on(&["DISPLAY"]), without("libxkbcommon-x11.so.0")).unwrap();
        assert_eq!(said, "it needs libxkbcommon-x11.so.0. To install: sudo apt install libxkbcommon-x11-0");
        // Each desktop is asked for its own only, and Wayland's is the one taken where both are there
        assert_eq!(window_lacks(on(&["WAYLAND_DISPLAY", "DISPLAY"]), without("libxkbcommon-x11.so.0")), None);
        assert!(window_lacks(on(&["WAYLAND_SOCKET"]), without("libwayland-client.so.0")).is_some());
        let none = window_lacks(on(&["DISPLAY"]), |_| false).unwrap();
        assert!(X11.iter().all(|(library, package)| none.contains(library) && none.contains(package)), "{none}");
        if cfg!(any(windows, target_os = "macos")) {
            assert_eq!(window_problem(), None);
        }
        assert!(!opens("libcubevision-is-not-a-library.so.9") || cfg!(any(windows, target_os = "macos")));
        assert!(graphics_advice().contains("driver"));
    }

    /// Breaks if a system's data folder is not its own, an empty or relative variable is taken, or a system that
    /// tells nothing gives a folder all the same. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn each_system_has_its_data_folder() {
        let vars = |name: &str| -> Option<OsString> {
            match name {
                "HOME" => Some("/home/u".into()),
                "LOCALAPPDATA" => Some("/local".into()),
                "XDG_DATA_HOME" => Some("/xdg".into()),
                _ => None,
            }
        };
        assert_eq!(data_dir("windows", vars), Some("/local".into()));
        assert_eq!(data_dir("macos", vars), Some(PathBuf::from("/home/u").join("Library").join("Application Support")));
        assert_eq!(data_dir("linux", vars), Some("/xdg".into()));
        let shared = Some(PathBuf::from("/home/u").join(".local").join("share"));
        for xdg in [None, Some(""), Some("relative")] {
            let vars = |name: &str| if name == "XDG_DATA_HOME" { xdg.map(OsString::from) } else { vars(name) };
            assert_eq!(data_dir("linux", vars), shared, "{xdg:?}");
        }
        for os in ["windows", "macos", "linux"] {
            assert_eq!(data_dir(os, |_| None), None, "{os}");
        }
        // The command is told where there is one, and names what it installs
        assert_eq!(runtime_command().is_some(), cfg!(target_os = "macos"));
        assert!(runtime_command().is_none_or(|command| command.contains("onnxruntime")));
    }

    /// Breaks if the file others must not read can be read, outlives its use, or what a crash left stays for ever.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_temporary_file_is_the_users_own_and_goes_by_itself() {
        use std::io::{Read, Seek, Write};
        let dir = std::env::temp_dir().join(format!("cubevision-own-{}", std::process::id())).join("deep");
        std::fs::create_dir_all(&dir).unwrap();
        for (file, _) in [("waiting-1.tmp", "left by a crash"), ("notes.txt", "not ours")] {
            std::fs::write(dir.join(file), b"old").unwrap();
        }
        let mut file = own_temporary(&dir, "waiting").unwrap();
        file.write_all(b"pictures").unwrap();
        file.rewind().unwrap();
        let mut read = String::new();
        file.read_to_string(&mut read).unwrap();
        assert_eq!(read, "pictures");
        // Nobody else can open it while it is used: it has no name, or (Windows) is not shared
        let path = dir.join(format!("waiting-{}.tmp", std::process::id()));
        assert!(std::fs::File::open(&path).is_err() && (cfg!(unix) || std::fs::remove_file(&path).is_err()));
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&file.metadata().unwrap().permissions()) & 0o777, 0o600);
        drop(file);
        let names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|file| file.unwrap().file_name()).collect();
        assert_eq!(names, ["notes.txt"]);
        std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
    }

    /// Breaks if a system's cache folder is not its own. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn each_system_has_its_cache_folder() {
        let vars = |name: &str| match name {
            "HOME" => Some("/home/u".into()),
            "LOCALAPPDATA" => Some("/local".into()),
            "XDG_CACHE_HOME" => Some("relative".into()),
            _ => None,
        };
        assert_eq!(cache_dir("windows", vars), Some("/local".into()));
        assert_eq!(cache_dir("macos", vars), Some(PathBuf::from("/home/u").join("Library").join("Caches")));
        assert_eq!(cache_dir("linux", vars), Some(PathBuf::from("/home/u").join(".cache")));
        assert_eq!(cache_dir("linux", |_| None), None);
    }

    /// Breaks if letting go of the console panics where there is none (the tests have none on CI, or share a
    /// terminal's); it must only do nothing then. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn letting_go_of_a_console_is_harmless() {
        leave_own_console();
    }

    /// Breaks if running a program without a console window runs it differently (same output, same status).
    #[test]
    fn a_program_run_quietly_still_runs() {
        let exe = std::env::current_exe().unwrap();
        let out = quiet(Command::new(exe).arg("--list")).output().unwrap();
        assert!(out.status.success());
        // Whether winget is there depends on the machine: only that asking does not fail is checked
        let _ = can_install_gstreamer();
    }
}
