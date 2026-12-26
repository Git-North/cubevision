//! What a mode needs besides the program itself, and how to get it: GStreamer to read a camera or a video, the
//! models. GStreamer is checked by starting it and looking for the elements the media layer builds with;
//! what is missing is named, and Windows can install it with winget. [Claude Sonnet 5.5, 2026-12-18]

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Result, bail};

use crate::platform::{self, WINGET_ID, quiet};
use crate::settings::{self, Engine};

/// What: why GStreamer cannot be used, or None when it can. Why the text from the media layer: it says whether
/// GStreamer did not start or which element (and package) is missing. [Claude Sonnet 5.5, 2026-12-18]
pub fn gstreamer_problem() -> Option<String> {
    cube_capture::check().err().map(|e| format!("{e:#}"))
}

/// Whether GStreamer starts and has what the media layer needs
pub fn gstreamer_ready() -> bool {
    gstreamer_problem().is_none()
}

/// Whether this system can install GStreamer for the user (Windows, with winget)
pub fn can_install_gstreamer() -> bool {
    platform::can_install_gstreamer()
}

/// What to type to install it oneself
pub fn gstreamer_command() -> &'static str {
    platform::gstreamer_command()
}

/// What: why no ONNX Runtime can run the models, or None when one is there: in the program's `runtime` folder for
/// this engine, or where the library is looked for otherwise. Why: it was the one thing a mode needs that the first
/// screen did not say, so it failed only once a mode was started. That the library loads is not checked: it stays
/// loaded, and the engine may still be changed. [Claude Opus 5.6, 2026-12-22]
pub fn runtime_problem(engine: Engine, beside: &Path) -> Option<String> {
    runtime_lacking(settings::library(engine, beside), cube_infer::models::library)
}

/// What: the same, told what the two searches gave. Why a file that is named but not there counts too: ORT_DYLIB_PATH is
/// taken as it is, so a wrong one was only found out once a mode was started. A bare name is left to the system, which
/// looks for it in its own folders. [Claude Opus 5.6, 2026-12-22]
fn runtime_lacking(own: Option<PathBuf>, elsewhere: impl FnOnce() -> Result<PathBuf>) -> Option<String> {
    if own.is_some() {
        return None;
    }
    match elsewhere() {
        Ok(path) if path.components().count() > 1 && !path.is_file() => {
            Some(format!("ORT_DYLIB_PATH is set to {}, but there's no file there. Set it to ONNX Runtime's library.", path.display()))
        }
        Ok(_) => None,
        Err(e) => Some(format!("{e:#}")),
    }
}

/// What to type to install ONNX Runtime oneself, where a command does it
pub fn runtime_command() -> Option<&'static str> {
    platform::runtime_command()
}

/// What: GStreamer installed with winget. Why `--exact --id`: the name alone could match another package. It is
/// found at once: the program loads its libraries late and looks in the installer's folders (cube_capture's `libs`),
/// though it was started without GStreamer's folder in its path. [Claude Sonnet 5.5, 2026-12-22]
pub fn install_gstreamer() -> Result<()> {
    let run = quiet(std::process::Command::new("winget").args([
        "install",
        "--exact",
        "--id",
        WINGET_ID,
        "--accept-source-agreements",
        "--accept-package-agreements",
        "--disable-interactivity",
    ]))
    .stdin(Stdio::null())
    .output();
    match run {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let said = String::from_utf8_lossy(&out.stdout);
            let last = said.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("no message").trim().to_owned();
            bail!("winget couldn't install GStreamer. Try the command below in a terminal. (winget said: {last})")
        }
        Err(e) => bail!("winget couldn't be started. Get GStreamer from gstreamer.freedesktop.org instead. ({e})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the check of GStreamer says "ready" and "problem" at once, or the install hint comes empty.
    #[test]
    fn the_check_agrees_with_itself() {
        assert_eq!(gstreamer_ready(), gstreamer_problem().is_none());
        // Where the tests run, GStreamer is installed (the build needs it)
        assert!(gstreamer_ready(), "{:?}", gstreamer_problem());
        assert!(!gstreamer_command().is_empty());
        let _ = can_install_gstreamer();
    }

    /// Breaks if a runtime in the program's own folder is said to be missing, or what is said without one is not what
    /// loading the models would say. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn a_runtime_beside_the_program_is_enough() {
        let beside = std::env::temp_dir().join(format!("cubevision-needs-{}", std::process::id()));
        let folder = beside.join("runtime").join("directml");
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(runtime_problem(Engine::DirectMl, &beside), runtime_lacking(None, cube_infer::models::library));
        std::fs::write(folder.join(settings::library_name()), b"").unwrap();
        assert_eq!(runtime_problem(Engine::DirectMl, &beside), None);
        // The same whatever this computer has installed
        let own = settings::library(Engine::DirectMl, &beside).expect("the one beside the program");
        assert_eq!(runtime_lacking(Some(own.clone()), || bail!("none")), None);
        assert_eq!(runtime_lacking(None, || bail!("none")).as_deref(), Some("none"));
        assert_eq!(runtime_lacking(None, || Ok(own.clone())), None);
        assert_eq!(runtime_lacking(None, || Ok("onnxruntime.dll".into())), None);
        std::fs::remove_dir_all(&beside).unwrap();
        assert!(runtime_lacking(None, || Ok(own)).is_some_and(|why| why.contains("there's no file there")));
        assert_eq!(runtime_command(), platform::runtime_command());
    }

    /// Breaks if the install from winget is reported as done when winget is missing or fails: on a system
    /// without winget it must be an error, not a silent success.
    #[test]
    fn an_install_without_winget_fails_loudly() {
        if !can_install_gstreamer() {
            assert!(install_gstreamer().is_err());
        }
    }
}
