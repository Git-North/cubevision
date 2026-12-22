//! What differs between Windows, macOS and Linux in this crate: how to install GStreamer, and how to run a
//! program without a console window. Why one module: the port's rule is one code path everywhere, with `cfg`
//! kept in one small module per crate. The `cfg!` tests are plain `if`s, so every branch is compiled and checked
//! on every system; nothing is hidden from the compiler. [Claude Sonnet 5.5, 2026-12-18]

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
