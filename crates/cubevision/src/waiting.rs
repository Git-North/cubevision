//! The frames of a solve that wait to be read, on a computer slower than its camera: in memory first, then in a file.
//! Why every one is kept: a frame left out may be the one a turn is seen in. The solve is then read whole, later.
//! Why raw pixels and not pictures: packing them would cost the slow computer the time it lacks, or change what is read.
//! [Claude Opus 5.6, 2026-12-23]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cube_capture::Image;

use crate::platform;

/// How much the waiting frames may take, bytes
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub memory: u64,
    pub disk: u64,
    /// Left free on the disk whatever happens: a full one stops other programs too
    pub leave: u64,
}

/// About ten seconds of a 1280×720 camera in memory, then four minutes of it on the disk
pub const LIMITS: Limits = Limits { memory: 1 << 30, disk: 20 << 30, leave: 2 << 30 };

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

/// The file, in places of one frame each, used again once read
struct Disk {
    file: File,
    folder: PathBuf,
    place: usize,
    /// Places made so far, and those free again
    made: u64,
    free: Vec<u64>,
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
    Memory(Image, Place),
    Disk {
        place: u64,
        width: usize,
        height: usize,
        t: f64,
        waiting: Place,
    },
}

/// A place taken, given back when dropped
pub struct Place {
    waiting: Waiting,
    memory: u64,
    disk: Option<u64>,
}

impl Drop for Place {
    fn drop(&mut self) {
        let inner = &self.waiting.0;
        inner.memory.fetch_sub(self.memory, Ordering::Relaxed);
        inner.left.fetch_sub(1, Ordering::Relaxed);
        if let Some(place) = self.disk
            && let Some(disk) = inner.disk.lock().unwrap().as_mut()
        {
            disk.free.push(place);
            // All read: the disk gets its space back at once
            if disk.free.len() as u64 == disk.made {
                disk.free.clear();
                disk.made = 0;
                let _ = disk.file.set_len(0);
            }
        }
    }
}

impl From<Image> for Kept {
    fn from(image: Image) -> Self {
        Kept::Given(image)
    }
}

impl Kept {
    /// The frame itself, its place given back
    pub fn image(self) -> Result<Image> {
        match self {
            Kept::Given(image) | Kept::Memory(image, _) => Ok(image),
            Kept::Disk { place, width, height, t, waiting } => {
                let mut rgb = vec![0; width * height * 3];
                {
                    let mut disk = waiting.waiting.0.disk.lock().unwrap();
                    let disk = disk.as_mut().context("the file of the waiting frames is gone")?;
                    disk.file
                        .seek(SeekFrom::Start(place * disk.place as u64))
                        .and_then(|_| disk.file.read_exact(&mut rgb))
                        .context("reading a waiting frame back")?;
                }
                let mut data = Vec::with_capacity(width * height * 4);
                rgb.as_chunks::<3>().0.iter().for_each(|&[r, g, b]| data.extend([r, g, b, 255]));
                Ok(Image { data, width, height, t })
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
    pub fn keep(&self, image: Image, at: Instant) -> std::result::Result<Kept, Image> {
        let inner = &self.0;
        let bytes = image.data.len() as u64;
        let place = |memory, disk| Place { waiting: self.clone(), memory, disk };
        if inner.memory.fetch_add(bytes, Ordering::Relaxed) + bytes <= inner.limits.memory {
            inner.left.fetch_add(1, Ordering::Relaxed);
            return Ok(Kept::Memory(image, place(bytes, None)));
        }
        inner.memory.fetch_sub(bytes, Ordering::Relaxed);
        let Some(number) = self.solving(at).and(inner.solve.lock().unwrap().map(|solve| solve.number)) else { return Err(image) };
        if self.fate(number).is_some() {
            return Err(image);
        }
        match self.write(&image) {
            Ok(there) => {
                inner.left.fetch_add(1, Ordering::Relaxed);
                Ok(Kept::Disk { place: there, width: image.width, height: image.height, t: image.t, waiting: place(0, Some(there)) })
            }
            Err(why) => {
                let why = format!("this computer reads slower than the camera films, and the frames that wait cannot be kept: {why:#}");
                eprintln!("the solve is stopped: {why}");
                inner.fates.lock().unwrap().insert(number, Fate::Failed(why));
                Err(image)
            }
        }
    }

    /// The frame in the file, without its alpha: its place there
    fn write(&self, image: &Image) -> Result<u64> {
        let inner = &self.0;
        let size = image.width * image.height * 3;
        let mut disk = inner.disk.lock().unwrap();
        // Another frame size (another camera): a file of its own, once the first is all read
        if disk.as_ref().is_some_and(|disk| disk.place != size && disk.made == 0) {
            *disk = None;
        }
        if disk.is_none() {
            let folder = inner.folder.clone().context("there is no folder for them")?;
            let file =
                platform::own_temporary(&folder, "waiting").with_context(|| format!("no file can be made in {}", folder.display()))?;
            eprintln!("note: reading is behind the camera: frames wait in {} until they are read", folder.display());
            *disk = Some(Disk { file, folder, place: size, made: 0, free: Vec::new() });
        }
        let disk = disk.as_mut().expect("made above");
        if disk.place != size {
            bail!("the camera's frames changed their size");
        }
        let there = match disk.free.pop() {
            Some(there) => there,
            None => {
                room(&disk.folder, (disk.made + 1) * size as u64, size as u64, inner.limits)?;
                disk.made += 1;
                disk.made - 1
            }
        };
        let rgb: Vec<u8> = image.data.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
        let written = disk.file.seek(SeekFrom::Start(there * size as u64)).and_then(|_| disk.file.write_all(&rgb));
        if let Err(e) = written {
            disk.free.push(there);
            return Err(e).context("writing them to the disk");
        }
        Ok(there)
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
            (0..20).map(|i| waiting.keep(frame(i), now).unwrap_or_else(|_| panic!("frame {i} was not kept"))).collect();
        assert_eq!(kept.iter().filter(|kept| matches!(kept, Kept::Disk { .. })).count(), 17);
        assert_eq!(waiting.left(), 20);
        // Read one, film one: places are used again, and the order stays
        for i in 0..40 {
            assert_eq!(kept.pop_front().unwrap().image().unwrap(), frame(i), "frame {i}");
            kept.push_back(waiting.keep(frame(20 + i), now).unwrap_or_else(|_| panic!("frame {} was not kept", 20 + i)));
        }
        assert!(waiting.0.disk.lock().unwrap().as_ref().unwrap().made <= 18, "places are used again");
        for (i, kept) in kept.into_iter().enumerate() {
            assert_eq!(kept.image().unwrap(), frame(40 + i));
        }
        let disk = waiting.0.disk.lock().unwrap();
        assert_eq!((waiting.left(), disk.as_ref().unwrap().made, disk.as_ref().unwrap().file.metadata().unwrap().len()), (0, 0, 0));
        assert_eq!(waiting.fate(number), None);
        drop(disk);
        drop(waiting);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing stays behind");
        std::fs::remove_dir(&dir).unwrap();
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
            let kept: Vec<_> = (0..6).map(|i| waiting.keep(frame(i), now)).collect();
            assert!(kept.iter().any(std::result::Result::is_err));
            let Some(Fate::Failed(told)) = waiting.fate(number) else { panic!("{why}: nothing is told") };
            assert!(told.contains(why), "{told}");
            drop(kept);
            let next = waiting.start(now);
            assert!(waiting.keep(frame(0), now).is_ok());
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
        let _first = waiting.keep(frame(0), now);
        assert!(waiting.keep(frame(1), now).is_err() && !dir.exists());
        let number = waiting.start(now);
        waiting.stop(now + Duration::from_millis(400));
        assert_eq!(waiting.solving(now), Some(now));
        assert!(matches!(waiting.keep(frame(2), now), Ok(Kept::Disk { .. })));
        assert!(waiting.keep(frame(3), now + Duration::from_secs(1)).is_err(), "after its end");
        waiting.cancel();
        assert_eq!((waiting.fate(number), waiting.solving(now)), (Some(Fate::Cancelled), None));
        waiting.over(number);
        assert_eq!(waiting.fate(number), None);
        waiting.read_in(Duration::from_millis(100));
        assert_eq!(waiting.time_left(), Duration::from_millis(100));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
