//! The frames of a solve that wait to be read, on a computer slower than its camera: in memory first, then in a file.
//! Why every one is kept: a frame left out may be the one a turn is seen in. The solve is then read whole, later.
//! Why as the camera sent them (`Shot`): they come packed or half packed already, take 1.4 MB as NV12 and less as JPEG instead
//! of the 3.7 MB of their pixels, and the work of making pictures of them waits too. Packing them here would cost a slow computer
//! the time it lacks. [Claude Opus 5.6, 2026-12-24]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cube_capture::shot::Rest;
use cube_capture::{Image, Shot};

use crate::platform;

/// How much the waiting frames may take, bytes
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub memory: u64,
    pub disk: u64,
    /// Left free on the disk whatever happens: a full one stops other programs too
    pub leave: u64,
}

/// What: about ten seconds of a 1280×720 camera that sends NV12 in memory, then eight minutes of it on the disk; far more of
/// one that sends JPEG. Why less memory than the 1 GB there was: it holds the same ten seconds now that the frames are smaller.
/// [Claude Opus 5.6, 2026-12-24]
pub const LIMITS: Limits = Limits { memory: 400 << 20, disk: 20 << 30, leave: 2 << 30 };

/// What became of a solve while its frames were still waiting
#[derive(Clone, Debug, PartialEq)]
pub enum Fate {
    Cancelled,
    /// Its frames could not all be kept, and why
    Failed(String),
}

/// The solve whose frames the camera is giving
#[derive(Clone, Copy, Debug)]
struct Solve {
    number: u64,
    from: Instant,
    /// Until when its frames come; None: not stopped yet
    until: Option<Instant>,
}

/// What: the file, and what of it is free again. Why places of any length: JPEG frames all differ in size.
/// [Claude Opus 5.6, 2026-12-24]
struct Disk {
    file: File,
    folder: PathBuf,
    end: u64,
    /// Where each free piece before the end starts, and its length; two that touch are one
    free: BTreeMap<u64, u64>,
}

impl Disk {
    /// A free piece of `length` bytes, the first that is long enough
    fn reuse(&mut self, length: u64) -> Option<u64> {
        let (&start, &found) = self.free.iter().find(|(_, found)| **found >= length)?;
        self.free.remove(&start);
        if found > length {
            self.free.insert(start + length, found - length);
        }
        Some(start)
    }

    /// Gives a piece back; free pieces at the end are cut off the file
    fn give_back(&mut self, mut start: u64, mut length: u64) {
        if let Some(after) = self.free.remove(&(start + length)) {
            length += after;
        }
        if let Some((&before, &found)) = self.free.range(..start).next_back().filter(|(before, found)| **before + **found == start) {
            self.free.remove(&before);
            (start, length) = (before, found + length);
        }
        if start + length == self.end {
            self.end = start;
            let _ = self.file.set_len(start);
        } else {
            self.free.insert(start, length);
        }
    }
}

struct Inner {
    limits: Limits,
    folder: Option<PathBuf>,
    memory: AtomicU64,
    /// Frames kept and not read yet
    left: AtomicUsize,
    disk: Mutex<Option<Disk>>,
    solve: Mutex<Option<Solve>>,
    numbers: AtomicU64,
    fates: Mutex<BTreeMap<u64, Fate>>,
    /// What reading a frame takes, µs, smoothed
    pace: AtomicU64,
    /// All is read, and the moves are being found
    finding: std::sync::atomic::AtomicBool,
}

#[derive(Clone)]
pub struct Waiting(Arc<Inner>);

/// Where a frame waits. Dropped, read or not, it gives its place back
pub enum Kept {
    /// Handed over as it is, counted nowhere (a test's)
    Given(Image),
    Memory(Shot, Place),
    Disk(Rest, Place),
}

/// A place taken, given back when dropped
pub struct Place {
    waiting: Waiting,
    memory: u64,
    /// Where it starts in the file, and its length
    disk: Option<(u64, u64)>,
}

impl Drop for Place {
    fn drop(&mut self) {
        let inner = &self.waiting.0;
        inner.memory.fetch_sub(self.memory, Ordering::Relaxed);
        inner.left.fetch_sub(1, Ordering::Relaxed);
        if let Some((start, length)) = self.disk
            && let Some(disk) = inner.disk.lock().unwrap().as_mut()
        {
            disk.give_back(start, length);
        }
    }
}

impl From<Image> for Kept {
    fn from(image: Image) -> Self {
        Kept::Given(image)
    }
}

impl Kept {
    /// What: the frame as it is, not made a picture, its place given back. One out of the file is made one, so that it no longer
    /// needs its place there; None: it was broken. [Claude Opus 5.6, 2026-12-25]
    pub fn shot(self) -> Option<Shot> {
        match self {
            Kept::Given(image) => Some(image.into()),
            Kept::Memory(shot, _) => Some(shot),
            Kept::Disk(..) => self.image().ok().flatten().map(Shot::from),
        }
    }

    /// The picture of the frame, its place given back; None: the camera sent a broken one
    pub fn image(self) -> Result<Option<Image>> {
        match self {
            Kept::Given(image) => Ok(Some(image)),
            Kept::Memory(shot, _) => shot.image(),
            Kept::Disk(rest, place) => {
                let (start, length) = place.disk.context("a waiting frame without a place")?;
                let mut bytes = vec![0; length as usize];
                {
                    let mut disk = place.waiting.0.disk.lock().unwrap();
                    let disk = disk.as_mut().context("the file of the waiting frames is gone")?;
                    disk.file
                        .seek(SeekFrom::Start(start))
                        .and_then(|_| disk.file.read_exact(&mut bytes))
                        .context("reading a waiting frame back")?;
                }
                rest.whole(bytes)?.image()
            }
        }
    }
}

impl Waiting {
    /// `folder`: where the file goes, the user's own cache folder (None: there is none, only memory is used)
    pub fn new(limits: Limits, folder: Option<PathBuf>) -> Self {
        Waiting(Arc::new(Inner {
            limits,
            folder,
            memory: AtomicU64::new(0),
            left: AtomicUsize::new(0),
            disk: Mutex::new(None),
            solve: Mutex::new(None),
            numbers: AtomicU64::new(0),
            fates: Mutex::new(BTreeMap::new()),
            pace: AtomicU64::new(0),
            finding: Default::default(),
        }))
    }

    /// A solve starts at `from`: its number. Asked where the timer's word comes in, not where the frames are read, which
    /// may be a minute behind
    pub fn start(&self, from: Instant) -> u64 {
        let number = self.0.numbers.fetch_add(1, Ordering::Relaxed) + 1;
        *self.0.solve.lock().unwrap() = Some(Solve { number, from, until: None });
        number
    }

    /// Its last frames come until then
    pub fn stop(&self, until: Instant) {
        if let Some(solve) = self.0.solve.lock().unwrap().as_mut() {
            solve.until = Some(until);
        }
    }

    /// The solve is dropped: its waiting frames need not be read
    pub fn cancel(&self) {
        if let Some(solve) = self.0.solve.lock().unwrap().take() {
            self.0.fates.lock().unwrap().insert(solve.number, Fate::Cancelled);
        }
    }

    /// This solve is over, or never was: forgotten, unless another one started since
    pub fn over(&self, number: u64) {
        self.0.fates.lock().unwrap().remove(&number);
        let mut solve = self.0.solve.lock().unwrap();
        if solve.is_some_and(|solve| solve.number == number) {
            *solve = None;
        }
    }

    pub fn fate(&self, number: u64) -> Option<Fate> {
        self.0.fates.lock().unwrap().get(&number).cloned()
    }

    /// When the solve that a frame of this moment belongs to started; None: it belongs to none
    pub fn solving(&self, at: Instant) -> Option<Instant> {
        let solve = (*self.0.solve.lock().unwrap())?;
        solve.until.is_none_or(|until| at <= until).then_some(solve.from)
    }

    /// Frames not read yet
    pub fn left(&self) -> usize {
        self.0.left.load(Ordering::Relaxed)
    }

    /// One frame took this long to read
    pub fn read_in(&self, took: Duration) {
        let (before, now) = (self.0.pace.load(Ordering::Relaxed), took.as_micros() as u64);
        self.0.pace.store(if before == 0 { now } else { (before * 9 + now) / 10 }, Ordering::Relaxed);
    }

    /// The moves are being found, or no longer: nobody else can be answered meanwhile
    pub fn finding(&self, now: bool) {
        self.0.finding.store(now, Ordering::Relaxed);
    }

    pub fn is_finding(&self) -> bool {
        self.0.finding.load(Ordering::Relaxed)
    }

    /// How long the frames left take to read, as it goes now
    pub fn time_left(&self) -> Duration {
        Duration::from_micros(self.0.pace.load(Ordering::Relaxed) * self.left() as u64)
    }

    /// What: a place for a frame: in memory while there is room, in the file for a frame of a solve. Gives the frame back
    /// when it belongs to no solve and memory is full. Why a frame that cannot be kept ends the solve: read without it, the
    /// solve could come out wrong and nobody would know; its fate says why instead.
    pub fn keep(&self, shot: Shot, at: Instant) -> std::result::Result<Kept, Shot> {
        let inner = &self.0;
        let bytes = shot.size() as u64;
        let place = |memory, disk| Place { waiting: self.clone(), memory, disk };
        if inner.memory.fetch_add(bytes, Ordering::Relaxed) + bytes <= inner.limits.memory {
            inner.left.fetch_add(1, Ordering::Relaxed);
            return Ok(Kept::Memory(shot, place(bytes, None)));
        }
        inner.memory.fetch_sub(bytes, Ordering::Relaxed);
        let Some(number) = self.solving(at).and(inner.solve.lock().unwrap().map(|solve| solve.number)) else { return Err(shot) };
        if self.fate(number).is_some() {
            return Err(shot);
        }
        match self.write(&shot) {
            Ok((rest, there)) => {
                inner.left.fetch_add(1, Ordering::Relaxed);
                Ok(Kept::Disk(rest, place(0, Some(there))))
            }
            Err(why) => {
                let why = format!("this computer reads slower than the camera films, and the frames that wait cannot be kept: {why:#}");
                eprintln!("the solve is stopped: {why}");
                inner.fates.lock().unwrap().insert(number, Fate::Failed(why));
                Err(shot)
            }
        }
    }

    /// The frame's bytes put in the file: the rest of it, and where they are
    fn write(&self, shot: &Shot) -> Result<(Rest, (u64, u64))> {
        let inner = &self.0;
        let (rest, bytes) = shot.apart()?;
        let length = bytes.len() as u64;
        let mut disk = inner.disk.lock().unwrap();
        if disk.is_none() {
            let folder = inner.folder.clone().context("there is no folder for them")?;
            let file =
                platform::own_temporary(&folder, "waiting").with_context(|| format!("no file can be made in {}", folder.display()))?;
            eprintln!("note: reading is behind the camera: frames wait in {} until they are read", folder.display());
            *disk = Some(Disk { file, folder, end: 0, free: BTreeMap::new() });
        }
        let disk = disk.as_mut().expect("made above");
        let start = match disk.reuse(length) {
            Some(start) => start,
            None => {
                room(&disk.folder, disk.end + length, length, inner.limits)?;
                disk.end += length;
                disk.end - length
            }
        };
        if let Err(e) = disk.file.seek(SeekFrom::Start(start)).and_then(|_| disk.file.write_all(&bytes)) {
            disk.give_back(start, length);
            return Err(e).context("writing them to the disk");
        }
        Ok((rest, (start, length)))
    }
}

/// Whether the file may grow to `whole` bytes by `more`: within the limit, and with enough of the disk left to others
fn room(folder: &Path, whole: u64, more: u64, limits: Limits) -> Result<()> {
    let gigabytes = |bytes: u64| format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64);
    if whole > limits.disk {
        bail!("they take more than the {} they may", gigabytes(limits.disk));
    }
    let free = fs4::available_space(folder).context("asking how much of the disk is free")?;
    if free < limits.leave.saturating_add(more) {
        bail!("only {} of the disk is free, and {} is left alone", gigabytes(free), gigabytes(limits.leave));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: u64 = 16 * 8 * 4;

    fn frame(i: usize) -> Image {
        let data = (0..16 * 8).flat_map(|p| [(p + i) as u8, (p * 3 + i) as u8, i as u8, 255]).collect();
        Image { data, width: 16, height: 8, t: i as f64 }
    }

    fn shot(i: usize) -> Shot {
        frame(i).into()
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cubevision-waiting-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn few(memory: u64) -> Limits {
        Limits { memory: memory * FRAME, disk: 100 * FRAME, leave: 0 }
    }

    /// Breaks if a frame of a solve is lost, changed or out of place once memory is full, or its space is not given back.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn every_frame_of_a_solve_comes_back_as_it_was() {
        let dir = folder("whole");
        let waiting = Waiting::new(few(3), Some(dir.clone()));
        let now = Instant::now();
        let number = waiting.start(now);
        let mut kept: std::collections::VecDeque<Kept> =
            (0..20).map(|i| waiting.keep(shot(i), now).unwrap_or_else(|_| panic!("frame {i} was not kept"))).collect();
        assert_eq!(kept.iter().filter(|kept| matches!(kept, Kept::Disk(..))).count(), 17);
        assert_eq!(waiting.left(), 20);
        // Read one, film one: places are used again, and the order stays
        for i in 0..40 {
            assert_eq!(kept.pop_front().unwrap().image().unwrap(), Some(frame(i)), "frame {i}");
            kept.push_back(waiting.keep(shot(20 + i), now).unwrap_or_else(|_| panic!("frame {} was not kept", 20 + i)));
        }
        assert!(waiting.0.disk.lock().unwrap().as_ref().unwrap().end <= 18 * FRAME, "places are used again");
        for (i, kept) in kept.into_iter().enumerate() {
            assert_eq!(kept.image().unwrap(), Some(frame(40 + i)));
        }
        let disk = waiting.0.disk.lock().unwrap();
        assert_eq!((waiting.left(), disk.as_ref().unwrap().end, disk.as_ref().unwrap().file.metadata().unwrap().len()), (0, 0, 0));
        assert_eq!(waiting.fate(number), None);
        drop(disk);
        drop(waiting);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing stays behind");
        std::fs::remove_dir(&dir).unwrap();
    }

    /// Breaks if frames of different sizes (a JPEG camera's) overwrite each other in the file, or leave it growing or in pieces.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn frames_of_any_size_share_the_file() {
        let dir = folder("sizes");
        let waiting = Waiting::new(few(0), Some(dir.clone()));
        let now = Instant::now();
        waiting.start(now);
        let sized = |i: usize| {
            let width = 1 + i * 37 % 50;
            let data = (0..width * 8).flat_map(|p| [(p + i) as u8, (p * 3) as u8, i as u8, 255]).collect();
            Image { data, width, height: 8, t: i as f64 }
        };
        let mut kept: Vec<(usize, Kept)> = Vec::new();
        for i in 0..400 {
            kept.push((i, waiting.keep(sized(i).into(), now).unwrap_or_else(|_| panic!("frame {i} was not kept"))));
            // Read in no order, so the free pieces lie anywhere
            if kept.len() > 10 {
                let (i, frame) = kept.swap_remove(i * 7 % 10);
                assert_eq!(frame.image().unwrap(), Some(sized(i)), "frame {i}");
            }
        }
        // At most 10 to 11 frames of 1,200 bytes at once
        assert!(waiting.0.disk.lock().unwrap().as_ref().unwrap().end < 3 * 11 * 1200, "the file grows");
        kept.into_iter().for_each(|(i, frame)| assert_eq!(frame.image().unwrap(), Some(sized(i)), "frame {i}"));
        let disk = waiting.0.disk.lock().unwrap();
        assert_eq!((disk.as_ref().unwrap().end, disk.as_ref().unwrap().free.len()), (0, 0));
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Breaks if a full disk, a limit reached or no folder loses frames without a word, or the solve after it is lost too.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_solve_that_cannot_be_kept_says_why() {
        let dir = folder("full");
        let limited = Limits { disk: 2 * FRAME, ..few(1) };
        let crowded = Limits { leave: u64::MAX / 2, ..few(1) };
        for (limits, folder, why) in
            [(limited, Some(dir.clone()), "more than"), (crowded, Some(dir.clone()), "is free"), (few(1), None, "no folder")]
        {
            let waiting = Waiting::new(limits, folder);
            let now = Instant::now();
            let number = waiting.start(now);
            let kept: Vec<_> = (0..6).map(|i| waiting.keep(shot(i), now)).collect();
            assert!(kept.iter().any(std::result::Result::is_err));
            let Some(Fate::Failed(told)) = waiting.fate(number) else { panic!("{why}: nothing is told") };
            assert!(told.contains(why), "{told}");
            drop(kept);
            let next = waiting.start(now);
            assert!(waiting.keep(shot(0), now).is_ok());
            assert_eq!(waiting.fate(next), None, "the next one starts afresh");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Breaks if frames of no solve go to the disk, or a cancelled solve's still do. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn only_a_solves_frames_go_to_the_disk() {
        let dir = folder("only");
        let waiting = Waiting::new(few(1), Some(dir.clone()));
        let now = Instant::now();
        let _first = waiting.keep(shot(0), now);
        assert!(waiting.keep(shot(1), now).is_err() && !dir.exists());
        let number = waiting.start(now);
        waiting.stop(now + Duration::from_millis(400));
        assert_eq!(waiting.solving(now), Some(now));
        assert!(matches!(waiting.keep(shot(2), now), Ok(Kept::Disk(..))));
        assert!(waiting.keep(shot(3), now + Duration::from_secs(1)).is_err(), "after its end");
        waiting.cancel();
        assert_eq!((waiting.fate(number), waiting.solving(now)), (Some(Fate::Cancelled), None));
        waiting.over(number);
        assert_eq!(waiting.fate(number), None);
        waiting.read_in(Duration::from_millis(100));
        assert_eq!(waiting.time_left(), Duration::from_millis(100));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
