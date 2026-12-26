//! Finished solves put on the disk by a thread of their own, so that neither the camera nor the window waits for it.
//! [Claude Opus 5.6, 2026-12-25]

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cube_solves::{Busy, Shelf, Solve};

use crate::settings::Settings;

/// When what could not be saved is tried again
const AGAIN: Duration = Duration::from_secs(60);
/// How long the end of the program waits for solves on their way to the disk
const AT_THE_END: Duration = Duration::from_secs(5);

/// What: the folder solves are kept in: `CUBEVISION_SOLVES` when set, else in the user's own data folder, beside the models.
/// Nothing in it leaves the computer. [Claude Opus 5.6, 2026-12-25]
pub fn folder() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name);
    let named = var("CUBEVISION_SOLVES").filter(|folder| !folder.is_empty()).map(PathBuf::from);
    named.or_else(|| Some(crate::platform::data_dir(std::env::consts::OS, var)?.join("cubevision").join("solves")))
}

/// How long a solve took, as cubers write it. [Claude Opus 5.6, 2026-12-25]
pub fn time(seconds: f64) -> String {
    let hundredths = (seconds * 100.0).round() as u64;
    let (minutes, rest) = (hundredths / 6000, hundredths % 6000);
    if minutes == 0 { format!("{}.{:02} s", rest / 100, rest % 100) } else { format!("{minutes}:{:02}.{:02}", rest / 100, rest % 100) }
}

#[derive(Default)]
struct State {
    /// Solves handed over and not dealt with yet
    left: usize,
    told: Vec<String>,
    last: Option<String>,
}

/// The way to the thread that saves; every screen may have one
#[derive(Clone)]
pub struct Saver {
    to: Sender<Solve>,
    shared: Arc<(Mutex<State>, Condvar)>,
}

impl Saver {
    /// `settings`: the file that says whether solves are saved, read each time as the window may change it while `serve` runs.
    /// `say`: told each thing that went wrong. [Claude Opus 5.6, 2026-12-25]
    pub fn start(folder: PathBuf, settings: Option<PathBuf>, say: fn(&str)) -> Saver {
        let (to, solves) = channel();
        let shared = Arc::new((Mutex::new(State::default()), Condvar::new()));
        let theirs = shared.clone();
        std::thread::spawn(move || saving(&folder, settings.as_ref(), &solves, &theirs, say));
        Saver { to, shared }
    }

    /// The one of a program run by its user; None where the system names no folder. [Claude Opus 5.6, 2026-12-25]
    pub fn usual(say: fn(&str)) -> Option<Saver> {
        Some(Saver::start(folder()?, Settings::file(), say))
    }

    pub fn save(&self, solve: Solve) {
        self.shared.0.lock().unwrap().left += 1;
        // The thread only ends with the last of these
        let _ = self.to.send(solve);
    }

    /// What there is to tell, once
    pub fn told(&self) -> Vec<String> {
        std::mem::take(&mut self.shared.0.lock().unwrap().told)
    }

    /// What became of the last solve
    pub fn last(&self) -> Option<String> {
        self.shared.0.lock().unwrap().last.clone()
    }

    /// The solves handed over waited for, but not for ever. [Claude Opus 5.6, 2026-12-25]
    pub fn finish(&self) {
        let (state, done) = &*self.shared;
        let _ = done.wait_timeout_while(state.lock().unwrap(), AT_THE_END, |state| state.left > 0);
    }
}

/// What: the thread's work. A solve goes to the disk before the database is opened, so another program that has it does no harm;
/// one the disk would not take stays in memory and is tried again. [Claude Opus 5.6, 2026-12-25]
fn saving(folder: &std::path::Path, settings: Option<&PathBuf>, solves: &Receiver<Solve>, shared: &(Mutex<State>, Condvar), say: fn(&str)) {
    let (mut unsaved, mut again, mut last_told) = (Vec::<Solve>::new(), false, Vec::new());
    loop {
        let next = if again { solves.recv_timeout(AGAIN) } else { solves.recv().map_err(|_| RecvTimeoutError::Disconnected) };
        let settings = settings.map_or_else(Settings::default, |file| Settings::load(file));
        let (came, over) = (next.is_ok(), next == Err(RecvTimeoutError::Disconnected));
        if over && !again {
            return;
        }
        let new = next.ok().filter(|_| settings.save_solves);
        if came && new.is_none() {
            let mut state = shared.0.lock().unwrap();
            (state.left, state.last) = (state.left - 1, None);
            shared.1.notify_all();
            continue;
        }
        let words = new.as_ref().map(|solve| format!("Solve saved: {}, {} turns", time(solve.seconds()), solve.count()));
        unsaved.extend(new);
        let shelf = Shelf::new(folder.to_path_buf(), settings.repair);
        let mut told = Vec::new();
        unsaved.retain(|solve| match shelf.put(solve) {
            Ok(()) => false,
            Err(e) => {
                told = vec![format!("A solve couldn't be saved yet: {e:#}. cubevision keeps trying while it's open.")];
                true
            }
        });
        let opened = if unsaved.is_empty() { shelf.open(cube_solves::solve::now()) } else { Ok(cube_solves::Kept::default()) };
        again = !unsaved.is_empty() || opened.is_err();
        match opened {
            Ok(kept) => told.extend(kept.told),
            // It is on the disk, and whoever has the folder now or opens it next takes it in
            Err(e) if e.is::<Busy>() => {}
            Err(e) => told.push(format!("The solve is on your disk, but not in the list yet: {e:#}")),
        }
        let mut state = shared.0.lock().unwrap();
        state.left -= usize::from(came);
        if let Some(words) = words {
            state.last = Some(if unsaved.is_empty() { words } else { "The solve couldn't be saved yet".to_owned() });
        }
        // The same trouble is told once, not every minute
        if told != last_told {
            told.iter().for_each(|told| say(told));
            state.told.extend(told.iter().cloned());
            last_told = told;
        }
        shared.1.notify_all();
        drop(state);
        if over {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_solves::{How, Parts};

    fn solve(ms: f64) -> Solve {
        Solve::new(&Parts { at: 5, ms, fps: 30.0, how: How::Live, scramble: "", turns: &[("U", 0.0), ("R", ms)] }).unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("cubevision-saving-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// Breaks if a solve handed over is not on the disk once `finish` is back, one is saved though the setting says no, or the
    /// setting is only read at the start. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn solves_are_saved_unless_the_setting_says_no() {
        let folder = scratch("setting");
        let (file, solves) = (folder.join("settings.json"), folder.join("solves"));
        let saver = Saver::start(solves.clone(), Some(file.clone()), |_| ());
        let kept = || Shelf::new(solves.clone(), 10.0).open(0).unwrap().solves.len();
        saver.save(solve(1000.0));
        saver.save(solve(62_345.0));
        saver.finish();
        assert_eq!((kept(), saver.last().as_deref()), (2, Some("Solve saved: 1:02.35, 2 turns")));
        Settings { save_solves: false, ..Settings::default() }.save(&file).unwrap();
        saver.save(solve(1000.0));
        saver.finish();
        assert_eq!((kept(), saver.last(), saver.told()), (2, None, Vec::new()));
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if a solve the disk does not take is lost without a word, or is not tried again. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_cannot_be_saved_is_told_and_tried_again() {
        let folder = scratch("again");
        let solves = folder.join("solves");
        // A file stands where the folder should be
        std::fs::write(&solves, "x").unwrap();
        let saver = Saver::start(solves.clone(), None, |_| ());
        saver.save(solve(1000.0));
        saver.finish();
        let told = saver.told();
        assert!(told.len() == 1 && told[0].contains("couldn't be saved yet") && saver.told().is_empty(), "{told:?}");
        assert_eq!(saver.last().as_deref(), Some("The solve couldn't be saved yet"));
        std::fs::remove_file(&solves).unwrap();
        saver.save(solve(2000.0));
        saver.finish();
        assert_eq!(Shelf::new(solves, 10.0).open(0).unwrap().solves.len(), 2);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn times_are_written_as_cubers_do() {
        assert_eq!([9.999, 23.4, 60.0, 754.321].map(time), ["10.00 s", "23.40 s", "1:00.00", "12:34.32"]);
    }
}
