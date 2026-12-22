// What: starts the real program with nothing of GStreamer on its path, and checks it runs and says what is
// missing. Why: on Windows the program delay-loads GStreamer's DLLs so it can offer to install them; without that
// it dies before main with STATUS_DLL_NOT_FOUND (exit code 0xC0000135) on a PC that lacks GStreamer. The other
// systems link GStreamer at build time: there the test only checks the command works. [Claude Sonnet 5.5, 2026-12-22]

use std::process::Command;

/// Breaks if the program cannot start without GStreamer's folder on the PATH (Windows), or `needs` does not
/// say GStreamer is missing, or says it is there when it is not.
#[test]
fn it_starts_and_says_what_is_missing_when_gstreamer_is_not_found() {
    let nowhere = std::env::temp_dir().join(format!("cubevision-no-gstreamer-{}", std::process::id()));
    std::fs::create_dir_all(&nowhere).unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_cubevision"));
    run.arg("needs").env("CUBEVISION_GSTREAMER_DIR", &nowhere);
    if cfg!(windows) {
        // Only Windows' own folder: GStreamer's bin folder (put on the PATH by the installer) is gone
        let system = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
        run.env("PATH", format!("{system}\\System32;{system}"));
    }
    let out = run.output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    std::fs::remove_dir(&nowhere).unwrap();
    if cfg!(windows) {
        assert_eq!(out.status.code(), Some(3), "stdout: {said}\nstderr: {}", String::from_utf8_lossy(&out.stderr));
        assert!(said.contains("GStreamer's libraries were not found"), "{said}");
        assert!(said.contains("winget install gstreamerproject.gstreamer"), "{said}");
    } else {
        // Linked at build time: found wherever the program runs
        assert_eq!(out.status.code(), Some(0), "{said}");
        assert!(said.contains("GStreamer: ready"), "{said}");
    }
}
