//! Finding GStreamer's libraries before the first call into them. Why: on Windows cubevision delay-loads them (its
//! build script), so it starts without GStreamer and can offer to install it; but a call into a library that is
//! not there would crash, so this checks first, and looks in the places the installer puts them when they are not
//! on the PATH (a GStreamer installed while cubevision was open). Nothing to do on the other systems, whose
//! linkers find GStreamer at build time. The search is plain code that runs everywhere, with the system's calls
//! (`loads`, `use_dir`) passed in, so its tests need no Windows. [Claude Sonnet 5.5, 2026-12-22]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

include!("dlls.rs");

/// The folders to look in, in order. A folder named by `CUBEVISION_GSTREAMER_DIR` is the only one tried, so a
/// person (or a test) can say where GStreamer is, or that it is nowhere; else the installer's own variable, then
/// the places it installs to by default.
fn search_dirs(named: Option<&OsStr>, root: Option<&OsStr>, bases: &[PathBuf]) -> Vec<PathBuf> {
    if let Some(named) = named {
        return vec![PathBuf::from(named)];
    }
    let bin = |root: &Path| root.join("bin");
    let installed = |base: &PathBuf| base.join("gstreamer").join("1.0").join("msvc_x86_64");
    root.map(|root| bin(Path::new(root))).into_iter().chain(bases.iter().map(|base| bin(&installed(base)))).collect()
}

/// The names of `names` that `loads` cannot load
fn missing<'a>(names: &[&'a str], loads: &impl Fn(&str) -> bool) -> Vec<&'a str> {
    names.iter().copied().filter(|name| !loads(name)).collect()
}

/// What: every library loadable, or an error that names the ones that are not. Tries the PATH first, then each
/// folder in turn, adding the first one that holds GStreamer to the places libraries are searched for.
/// Why `holds` is asked before `use_dir`: a folder without GStreamer must not stay in the search path.
fn find(
    names: &[&str],
    dirs: &[PathBuf],
    loads: impl Fn(&str) -> bool,
    mut use_dir: impl FnMut(&Path),
    holds: impl Fn(&Path) -> bool,
) -> Result<()> {
    if missing(names, &loads).is_empty() {
        return Ok(());
    }
    for dir in dirs.iter().filter(|dir| holds(dir)) {
        use_dir(dir);
        if missing(names, &loads).is_empty() {
            return Ok(());
        }
    }
    let absent = missing(names, &loads);
    let looked = dirs.iter().map(|dir| dir.display().to_string()).collect::<Vec<_>>().join(", ");
    bail!(
        "GStreamer's libraries weren't found. Install GStreamer and try again. ({} could not be loaded; looked on the PATH and in {looked})",
        absent.join(", ")
    )
}

/// What: checks GStreamer's libraries can be loaded, as `find` does, with the system's own loader. Not kept
/// after a failure: a GStreamer installed meanwhile is found by the next call. Kept after a success: each load
/// adds a reference to the library that is never given back, so asking again would only pile them up.
/// [Claude Sonnet 5.5, 2026-12-22]
pub(crate) fn ensure() -> Result<()> {
    static FOUND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if FOUND.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(());
    }
    let bases: Vec<PathBuf> = [std::env::var_os("ProgramFiles"), Some("C:\\".into())].into_iter().flatten().map(PathBuf::from).collect();
    let dirs = search_dirs(
        std::env::var_os("CUBEVISION_GSTREAMER_DIR").as_deref(),
        std::env::var_os("GSTREAMER_1_0_ROOT_MSVC_X86_64").as_deref(),
        &bases,
    );
    find(&GSTREAMER_DLLS, &dirs, system::loads, system::use_dir, |dir| dir.join(GSTREAMER_DLLS[0]).is_file())?;
    FOUND.store(true, std::sync::atomic::Ordering::Release);
    Ok(())
}

#[cfg(windows)]
mod system {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }

    /// Whether the library (with the ones it needs) loads; it stays loaded, which is what the delay-loading wants
    pub fn loads(name: &str) -> bool {
        let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that lives through the call
        unsafe { !LoadLibraryW(wide.as_ptr()).is_null() }
    }

    /// Adds a folder to where libraries (and theirs) are searched for
    pub fn use_dir(dir: &Path) {
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that lives through the call
        unsafe {
            SetDllDirectoryW(wide.as_ptr());
        }
    }
}

#[cfg(not(windows))]
mod system {
    use std::path::Path;

    /// The other systems link GStreamer when the program is built: nothing to load by hand
    pub fn loads(_name: &str) -> bool {
        true
    }

    pub fn use_dir(_dir: &Path) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Breaks if a named folder is searched along with the defaults (a test could not say "nowhere"), or the
    /// installer's variable and the default places are searched in the wrong order.
    #[test]
    fn a_named_folder_is_the_only_one_and_the_installers_comes_first() {
        let bases = [PathBuf::from("P"), PathBuf::from("C:")];
        assert_eq!(search_dirs(Some(OsStr::new("X")), Some(OsStr::new("R")), &bases), [PathBuf::from("X")]);
        let dirs = search_dirs(None, Some(OsStr::new("R")), &bases);
        assert_eq!(dirs[0], Path::new("R").join("bin"));
        assert_eq!(dirs[1], ["P", "gstreamer", "1.0", "msvc_x86_64", "bin"].iter().collect::<PathBuf>());
        assert_eq!(dirs.len(), 3);
        assert_eq!(search_dirs(None, None, &[]), Vec::<PathBuf>::new());
    }

    /// Breaks if libraries on the PATH still make it look in folders (and add one to the search), or one that
    /// is found is not added, or a folder without GStreamer is.
    #[test]
    fn the_path_wins_then_the_first_folder_that_holds_it() {
        let used = RefCell::new(Vec::new());
        let dirs = [PathBuf::from("empty"), PathBuf::from("full"), PathBuf::from("other")];
        let holds = |dir: &Path| dir != Path::new("empty");
        // All load from the PATH: nothing is added
        find(&["a.dll"], &dirs, |_| true, |dir| used.borrow_mut().push(dir.to_owned()), holds).unwrap();
        assert!(used.borrow().is_empty());
        // They load once "full" is added, and not before: the result must follow that
        let added = RefCell::new(false);
        let loads = |_: &str| *added.borrow();
        assert!(find(&["a.dll"], &[PathBuf::from("empty")], loads, |_| {}, holds).is_err());
        find(
            &["a.dll", "b.dll"],
            &dirs,
            loads,
            |dir| {
                used.borrow_mut().push(dir.to_owned());
                *added.borrow_mut() = dir == Path::new("full");
            },
            holds,
        )
        .unwrap();
        assert_eq!(*used.borrow(), [PathBuf::from("full")]);
    }

    /// Breaks if a GStreamer that is nowhere is reported as found, or the error does not name what failed to
    /// load and where it looked.
    #[test]
    fn nothing_found_names_the_libraries_and_the_folders() {
        let dirs = [PathBuf::from("empty")];
        let error = find(&["a.dll", "b.dll"], &dirs, |name| name == "a.dll", |_| {}, |_| false).unwrap_err().to_string();
        // The text before "could not be loaded" lists what failed: b.dll alone, as a.dll loads
        let listed = error.split(" could not be loaded").next().unwrap();
        assert!(listed.ends_with("b.dll") && !listed.contains("a.dll"), "{error}");
        assert!(error.contains("empty") && error.contains("Install GStreamer"), "{error}");
        let none = find(&["a.dll"], &[], |_| false, |_| {}, |_| false).unwrap_err().to_string();
        assert!(none.contains("a.dll"), "{none}");
    }

    /// Breaks if the check fails where GStreamer is installed (the tests need it to build): on Windows its libraries
    /// are on the PATH, elsewhere the program was linked with them.
    #[test]
    fn the_check_passes_where_gstreamer_is() {
        assert!(ensure().is_ok());
    }
}
