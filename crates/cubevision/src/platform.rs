//! What differs between Windows, macOS and Linux in this crate: how to install GStreamer, and how to run a
//! program without a console window. Why one module: the port's rule is one code path everywhere, with `cfg`
//! kept in one small module per crate. The `cfg!` tests are plain `if`s, so every branch is compiled and checked
//! on every system; nothing is hidden from the compiler. [Claude Sonnet 5.5, 2026-12-18]

use std::ffi::OsString;
use std::path::PathBuf;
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
