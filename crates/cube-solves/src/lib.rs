//! Finished solves kept on this computer: one folder with a database, backups of our own and a lock.
//!
//! ```text
//! lock            held by the program that works here
//! waiting/        solves not in the database yet, a small plain file each
//! database/       Stoolap's
//! count           how many solves the database holds
//! backups/        one file for each day with new solves, the last seven
//! deleting        what is being deleted, until all of it is gone
//! *-damaged-N     what could not be read, put aside
//! ```
//!
//! A solve is written to `waiting` first, which needs no lock and no database, and leaves it once the database has it. Whatever
//! stops the program in between, the next one that opens the folder takes it in; its id keeps it from coming in twice.
//!
//! Why a lock of our own beside the database's: the backups, the count and the swap of a database for another are not covered by
//! that one. [Claude Opus 5.6, 2026-12-25]

pub mod backup;
pub mod solve;
mod store;

use std::collections::HashSet;
use std::fs::{self, File, TryLockError};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use backup::Unread;
pub use solve::{How, Parts, Solve};
use store::Store;

/// Days with new solves of which the backup is kept
pub const DAYS: usize = 7;

/// The notices of the two packages that hold and mend the solves, for the program to show
pub const NOTICES: [(&str, &str); 2] = [
    ("reed-solomon-simd", include_str!("../licenses/LICENSE-reed-solomon-simd.txt")),
    ("Stoolap", include_str!("../licenses/LICENSE-stoolap.txt")),
];

/// Another program works in the folder and did not let go of it in time
#[derive(Debug)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "another cubevision is using the saved solves")
    }
}

impl std::error::Error for Busy {}

/// The folder solves are kept in
#[derive(Clone, Debug)]
pub struct Shelf {
    pub folder: PathBuf,
    /// Repair data of the backups, percent
    pub repair: f64,
    /// How long another program is waited for
    pub patience: Duration,
}

/// What the folder holds, and what the user should be told about it
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kept {
    /// The oldest first
    pub solves: Vec<Solve>,
    /// How many came in just now
    pub new: usize,
    pub told: Vec<String>,
}

/// The newest backup, for the settings to show
#[derive(Clone, Debug, PartialEq)]
pub struct Newest {
    pub day: String,
    pub size: u64,
    pub strength: backup::Strength,
}

/// A folder's files as they are after a power cut too. Windows has no such call for a folder, and needs none. [Claude Opus 5.6, 2026-12-25]
fn settle(folder: &Path) {
    if let Ok(folder) = File::open(folder) {
        let _ = folder.sync_all();
    }
}

/// What: written whole beside its place, then put there. `check` looks at what the disk gives back before that. Why: a file cut
/// short by a full disk must never stand where a good one was. [Claude Opus 5.6, 2026-12-25]
fn write_whole(file: &Path, bytes: &[u8], check: impl FnOnce(&[u8]) -> Result<()>) -> Result<()> {
    let name = file.file_name().context("a file has a name")?.to_string_lossy();
    let part = file.with_file_name(format!("{name}.{}.part", std::process::id()));
    let written = (|| -> Result<()> {
        let mut out = File::create(&part)?;
        out.write_all(bytes)?;
        out.sync_all()?;
        drop(out);
        check(&fs::read(&part)?)?;
        Ok(fs::rename(&part, file)?)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    written.with_context(|| format!("writing {}", file.display()))?;
    file.parent().iter().for_each(|folder| settle(folder));
    Ok(())
}

fn gone(removed: std::io::Result<()>) -> std::io::Result<()> {
    removed.or_else(|e| if e.kind() == ErrorKind::NotFound { Ok(()) } else { Err(e) })
}

/// The files of a folder in the order of their names; none for a folder that is not there. [Claude Opus 5.6, 2026-12-25]
fn files(folder: &Path) -> Result<Vec<PathBuf>> {
    match fs::read_dir(folder) {
        Ok(files) => {
            let mut files: Vec<PathBuf> = files.map(|file| Ok(file?.path())).collect::<std::io::Result<_>>()?;
            files.sort();
            Ok(files)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e).with_context(|| format!("reading {}", folder.display())),
    }
}

fn plural(count: usize) -> String {
    format!("{count} {}", if count == 1 { "solve" } else { "solves" })
}

impl Shelf {
    pub fn new(folder: PathBuf, repair: f64) -> Shelf {
        Shelf { folder, repair, patience: Duration::from_secs(10) }
    }

    fn at(&self, name: &str) -> PathBuf {
        self.folder.join(name)
    }

    /// What: a finished solve put on the disk, for the next `open` to take in. Why apart from it: this takes no lock, so it works
    /// while another program has the folder, and a moment after it a crash loses nothing. [Claude Opus 5.6, 2026-12-25]
    pub fn put(&self, solve: &Solve) -> Result<()> {
        let folder = self.at("waiting");
        fs::create_dir_all(&folder).with_context(|| format!("creating {}", folder.display()))?;
        let text = solve::write(std::slice::from_ref(solve));
        write_whole(&folder.join(format!("{:012x}.csv", solve.id)), text.as_bytes(), |read| {
            if read != text.as_bytes() {
                bail!("the disk gave back something else than was written");
            }
            Ok(())
        })
    }

    /// What: the folder for this program alone. Why tried again and again: the system's waiting lock has no end, and a program
    /// that hangs would stop every other one. [Claude Opus 5.6, 2026-12-25]
    fn lock(&self) -> Result<File> {
        fs::create_dir_all(&self.folder).with_context(|| format!("creating {}", self.folder.display()))?;
        let file = self.at("lock");
        let file =
            File::options().create(true).truncate(false).write(true).open(&file).with_context(|| format!("opening {}", file.display()))?;
        let since = Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(TryLockError::WouldBlock) if since.elapsed() < self.patience => std::thread::sleep(Duration::from_millis(25)),
                Err(TryLockError::WouldBlock) => return Err(Busy.into()),
                Err(TryLockError::Error(e)) => return Err(e).context("this folder can't be locked"),
            }
        }
    }

    fn count(&self) -> Option<usize> {
        fs::read_to_string(self.at("count")).ok()?.trim().parse().ok()
    }

    fn set_count(&self, count: usize) -> Result<()> {
        if self.count() == Some(count) {
            return Ok(());
        }
        write_whole(&self.at("count"), format!("{count}\n").as_bytes(), |_| Ok(()))
    }

    /// What: a file or folder that cannot be read, under another name, whole; that name. Why never deleted: someone may still get
    /// something out of it. [Claude Opus 5.6, 2026-12-25]
    fn put_aside(&self, path: &Path) -> Result<PathBuf> {
        let name = path.file_name().context("a file has a name")?.to_string_lossy();
        let aside = (1..).map(|n| self.at(&format!("{name}-damaged-{n}"))).find(|aside| !aside.exists()).context("a free name")?;
        fs::rename(path, &aside).with_context(|| format!("renaming {}", path.display()))?;
        settle(&self.folder);
        Ok(aside)
    }

    /// The backups, the newest first
    fn backups(&self) -> Result<Vec<PathBuf>> {
        let mut files = files(&self.at("backups"))?;
        files.retain(|file| file.extension().is_some_and(|kind| kind == "backup"));
        files.reverse();
        Ok(files)
    }

    fn back_up(&self, file: &Path, solves: &[Solve]) -> Result<()> {
        fs::create_dir_all(self.at("backups"))?;
        write_whole(file, &backup::encode(solves, self.repair), |read| {
            if backup::decode(read)?.solves != solves {
                bail!("the disk gave back something else than was written");
            }
            Ok(())
        })
    }

    /// What: today's backup made anew, and those older than the last seven taken away. Why the same file all day: made once a day,
    /// it would lack the solves after it. [Claude Opus 5.6, 2026-12-25]
    fn back_up_today(&self, solves: &[Solve], now: i64) -> Result<()> {
        self.back_up(&self.at("backups").join(format!("{}.backup", solve::day(now))), solves)?;
        for old in self.backups()?.into_iter().skip(DAYS) {
            fs::remove_file(&old).with_context(|| format!("removing {}", old.display()))?;
        }
        Ok(())
    }

    /// What: a new database of these solves, in a folder of its own, read back. [Claude Opus 5.6, 2026-12-25]
    fn build(&self, solves: &[Solve]) -> Result<PathBuf> {
        let building = self.at("building");
        gone(fs::remove_dir_all(&building))?;
        let store = Store::open(&building)?;
        store.add(solves)?;
        store.close()?;
        let store = Store::open(&building)?;
        let same = store.all()? == solves;
        store.close()?;
        if !same {
            bail!("the new database gave back something else than was written");
        }
        Ok(building)
    }

    /// What: a database of these solves in the place of the one there, which goes. It takes its place only once it is whole;
    /// `swap` ends one that was cut off. [Claude Opus 5.6, 2026-12-25]
    fn replace(&self, solves: &[Solve]) -> Result<()> {
        fs::rename(self.build(solves)?, self.at("ready"))?;
        settle(&self.folder);
        self.swap()
    }

    /// What: an error when nothing can be written here now. Why asked before a database is called damaged: on a full disk a good
    /// one cannot be opened either. [Claude Opus 5.6, 2026-12-25]
    fn has_room(&self) -> Result<()> {
        let probe = self.at("probe");
        let written = write_whole(&probe, &[0; 1 << 18], |_| Ok(()));
        gone(fs::remove_file(&probe))?;
        written.context("nothing can be written to the disk")
    }

    /// The new database put in its place, if one is ready
    fn swap(&self) -> Result<()> {
        if self.at("ready").exists() {
            gone(fs::remove_dir_all(self.at("database")))?;
            fs::rename(self.at("ready"), self.at("database"))?;
            settle(&self.folder);
        }
        Ok(())
    }

    /// The database's solves. An error: it is damaged, or gone though it should be there. [Claude Opus 5.6, 2026-12-25]
    fn stored(&self) -> Result<Vec<Solve>> {
        let expected = self.count();
        if !self.at("database").exists() {
            // None yet, or lost
            return if expected.unwrap_or(0) == 0 && self.backups()?.is_empty() { Ok(Vec::new()) } else { bail!("it isn't there") };
        }
        let store = Store::open(&self.at("database"))?;
        let solves = store.all()?;
        store.close()?;
        // A database that lost its last pages may open all the same, with fewer solves than it had
        if expected.is_some_and(|expected| solves.len() < expected) {
            bail!("it holds {} of {}", solves.len(), plural(expected.unwrap_or(0)));
        }
        Ok(solves)
    }

    /// What: the solves after the database could not be read. The newest backup that can be read becomes the new database, and the
    /// old one is put aside only once that is made. What the user is told: from which day, and how many are missing.
    /// [Claude Opus 5.6, 2026-12-25]
    fn restored(&self, why: &anyhow::Error, told: &mut Vec<String>) -> Result<Vec<Solve>> {
        self.has_room()?;
        let mut found = None;
        for file in self.backups()? {
            let day = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            match backup::decode(&fs::read(&file).with_context(|| format!("reading {}", file.display()))?) {
                Ok(read) => {
                    found = Some((day, read.solves));
                    break;
                }
                Err(e @ Unread::Newer(_)) => return Err(e).with_context(|| format!("reading {}", file.display())),
                Err(e) => {
                    let aside = self.put_aside(&file)?;
                    told.push(format!("The backup of {day} can't be used: {e}. It has been kept as {}.", aside.display()));
                }
            }
        }
        let (day, solves) = found.map_or((None, Vec::new()), |(day, solves)| (Some(day), solves));
        let built = self.build(&solves)?;
        let mut said = "The file with your saved solves is gone. ".to_owned();
        if self.at("database").exists() {
            let aside = self.put_aside(&self.at("database"))?;
            said = format!("Your saved solves couldn't be read ({why:#}). The damaged file has been kept as {}. ", aside.display());
        }
        fs::rename(built, self.at("database"))?;
        settle(&self.folder);
        said += &match day {
            Some(day) => format!("{} came back from the backup of {day}. ", plural(solves.len())),
            None => "There is no backup that can be read. ".to_owned(),
        };
        said += &match self.count().map(|expected| expected.saturating_sub(solves.len())) {
            Some(0) => "None are missing.".to_owned(),
            Some(1) => "1 solve is missing.".to_owned(),
            Some(missing) => format!("{missing} solves are missing."),
            None => "How many are missing can't be told.".to_owned(),
        };
        told.push(said);
        self.set_count(solves.len())?;
        Ok(solves)
    }

    /// The solves that wait, with their files; a file that holds none is put aside. [Claude Opus 5.6, 2026-12-25]
    fn waiting(&self, told: &mut Vec<String>) -> Result<Vec<(PathBuf, Solve)>> {
        let mut out = Vec::new();
        for file in files(&self.at("waiting"))?.into_iter().filter(|file| file.extension().is_some_and(|kind| kind == "csv")) {
            let read = fs::read_to_string(&file).ok().and_then(|text| solve::read(&text).ok());
            match read.and_then(|mut read| read.solves.pop()) {
                Some(solve) => out.push((file, solve)),
                None => {
                    let aside = self.put_aside(&file)?;
                    told.push(format!("A solve couldn't be read. Its file has been kept as {}.", aside.display()));
                }
            }
        }
        Ok(out)
    }

    /// What: the solves kept, those that wait taken in, whatever a crash left finished and a damaged database replaced. Everything
    /// that reads or adds goes through here. [Claude Opus 5.6, 2026-12-25]
    pub fn open(&self, now: i64) -> Result<Kept> {
        let _locked = self.lock()?;
        self.opened(&[], now)
    }

    /// What: the solves kept, the oldest first, to count with. Why apart from `open`: nothing is backed up, put aside or told here,
    /// so whoever only looks takes no warning from the screen that shows them. [Claude Opus 5.6, 2026-12-26]
    pub fn look(&self) -> Result<Vec<Solve>> {
        if !self.folder.is_dir() {
            return Ok(Vec::new());
        }
        let _locked = self.lock()?;
        self.swap()?;
        self.finish_deleting()?;
        let mut solves = self.stored()?;
        let there: HashSet<u64> = solves.iter().map(|solve| solve.id).collect();
        for file in files(&self.at("waiting"))? {
            let taken = fs::read_to_string(&file).ok().and_then(|text| solve::read(&text).ok());
            solves.extend(taken.into_iter().flat_map(|taken| taken.solves).filter(|solve| !there.contains(&solve.id)));
        }
        solves.sort_by_key(|solve| (solve.at, solve.id));
        Ok(solves)
    }

    /// The same, with solves from elsewhere; those already there stay as they are. [Claude Opus 5.6, 2026-12-25]
    pub fn import(&self, solves: &[Solve], now: i64) -> Result<Kept> {
        let _locked = self.lock()?;
        self.opened(solves, now)
    }

    fn opened(&self, more: &[Solve], now: i64) -> Result<Kept> {
        let mut told = Vec::new();
        self.swap()?;
        self.finish_deleting()?;
        let mut solves = match self.stored() {
            Ok(solves) => solves,
            Err(why) if why.is::<store::Newer>() => return Err(why),
            Err(why) => self.restored(&why, &mut told)?,
        };
        let waiting = self.waiting(&mut told)?;
        let mut there: HashSet<u64> = solves.iter().map(|solve| solve.id).collect();
        let new: Vec<Solve> = waiting.iter().map(|(_, solve)| solve).chain(more).filter(|solve| there.insert(solve.id)).cloned().collect();
        if !new.is_empty() {
            let store = Store::open(&self.at("database"))?;
            store.add(&new)?;
            store.close()?;
            solves.extend(new.iter().cloned());
            solves.sort_by_key(|solve| (solve.at, solve.id));
        }
        self.set_count(solves.len())?;
        for (file, _) in &waiting {
            gone(fs::remove_file(file))?;
        }
        // Also when an earlier one failed, or was stopped before it was made
        let backed_up = self.newest().map(|newest| newest.strength.solves);
        let due = !solves.is_empty() && (!new.is_empty() || !told.is_empty() || backed_up != Some(solves.len()));
        if due && let Err(e) = self.back_up_today(&solves, now) {
            told.push(format!("Your solves are saved, but the backup couldn't be made: {e:#}"));
        }
        Ok(Kept { solves, new: new.len(), told })
    }

    /// The newest backup; None: there is none that says what it is. [Claude Opus 5.6, 2026-12-25]
    pub fn newest(&self) -> Option<Newest> {
        let file = self.backups().ok()?.into_iter().next()?;
        let bytes = fs::read(&file).ok()?;
        let strength = backup::strength(&bytes).ok()?;
        Some(Newest { day: file.file_stem()?.to_string_lossy().into_owned(), size: bytes.len() as u64, strength })
    }

    /// What: these solves gone from everywhere: the database, which is written anew as it keeps deleted rows for a while, the
    /// backups, and what waits. What is to go is written down first: a crash half way through, and the next program that opens
    /// the folder ends it. [Claude Opus 5.6, 2026-12-25]
    pub fn delete(&self, ids: &[u64], now: i64) -> Result<Kept> {
        let _locked = self.lock()?;
        let before = self.opened(&[], now)?;
        self.note_deleting("some", ids.iter().copied())?;
        self.finish_deleting()?;
        let ids: HashSet<u64> = ids.iter().copied().collect();
        let solves = before.solves.into_iter().filter(|solve| !ids.contains(&solve.id)).collect();
        let mut told = before.told;
        if files(&self.folder)?.iter().any(|file| file.to_string_lossy().contains("-damaged-")) {
            told.push(format!(
                "Damaged files that were put aside can't be searched and may still hold it. They are in {}.",
                self.folder.display()
            ));
        }
        Ok(Kept { solves, new: 0, told })
    }

    /// Every solve gone, with every backup and all that was put aside. [Claude Opus 5.6, 2026-12-25]
    pub fn delete_all(&self) -> Result<Kept> {
        let _locked = self.lock()?;
        let waiting = files(&self.at("waiting"))?;
        let waiting = waiting.iter().filter_map(|file| u64::from_str_radix(&file.file_stem()?.to_string_lossy(), 16).ok());
        self.note_deleting("all", waiting)?;
        self.finish_deleting()?;
        Ok(Kept::default())
    }

    fn note_deleting(&self, which: &str, ids: impl Iterator<Item = u64>) -> Result<()> {
        let text: String = ids.fold(which.to_owned(), |text, id| format!("{text}\n{id:012x}"));
        write_whole(&self.at("deleting"), text.as_bytes(), |_| Ok(()))
    }

    /// What: a deletion that was written down, done. Every step may be done twice. Why the count goes down first: else a database
    /// with fewer solves would be taken for a damaged one, and its backup brought back. [Claude Opus 5.6, 2026-12-25]
    fn finish_deleting(&self) -> Result<()> {
        let note = match fs::read_to_string(self.at("deleting")) {
            Ok(note) => note,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e).context("reading what was being deleted"),
        };
        let ids: HashSet<u64> = note.lines().skip(1).filter_map(|id| u64::from_str_radix(id, 16).ok()).collect();
        for id in &ids {
            gone(fs::remove_file(self.at("waiting").join(format!("{id:012x}.csv"))))?;
        }
        if note.lines().next() == Some("all") {
            gone(fs::remove_file(self.at("count")))?;
            for name in ["backups", "ready", "building", "database"] {
                gone(fs::remove_dir_all(self.at(name)))?;
            }
            for aside in files(&self.folder)?.into_iter().filter(|file| file.to_string_lossy().contains("-damaged-")) {
                gone(if aside.is_dir() { fs::remove_dir_all(&aside) } else { fs::remove_file(&aside) })?;
            }
        } else {
            let stays = |solves: Vec<Solve>| -> Vec<Solve> { solves.into_iter().filter(|solve| !ids.contains(&solve.id)).collect() };
            for file in self.backups()? {
                let Ok(read) = backup::decode(&fs::read(&file)?) else { continue };
                let solves = stays(read.solves.clone());
                if solves.is_empty() {
                    fs::remove_file(&file)?;
                } else if solves != read.solves {
                    self.back_up(&file, &solves)?;
                }
            }
            // One that cannot be read is put aside by `opened`, and what then comes back is from the backups above
            let read = || -> Result<Vec<Solve>> {
                let store = Store::open(&self.at("database"))?;
                let solves = store.all()?;
                store.close()?;
                Ok(solves)
            };
            if self.at("database").exists()
                && let Ok(before) = read()
            {
                let solves = stays(before.clone());
                if solves != before {
                    self.set_count(solves.len())?;
                    self.replace(&solves)?;
                }
            }
        }
        gone(fs::remove_file(self.at("deleting")))?;
        settle(&self.folder);
        Ok(())
    }
}
