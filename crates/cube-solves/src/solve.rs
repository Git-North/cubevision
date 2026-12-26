//! One finished solve, as it is kept: its turns and the times between them as text, a letter each, and the plain file all of
//! them can be taken away in. Why letters: two short texts take less room than a row for every turn, and any tool can read
//! them. [Claude Opus 5.6, 2026-12-25]

use std::hash::{BuildHasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};

/// The turns by their letter: 'a' is U, 'r' is B'. The order is `cube_decode`'s, written here again as a kept solve must read
/// the same whatever that crate does later. [Claude Opus 5.6, 2026-12-25]
pub const TURNS: [&str; 18] = ["U", "U2", "U'", "R", "R2", "R'", "F", "F2", "F'", "D", "D2", "D'", "L", "L2", "L'", "B", "B2", "B'"];

/// The letters of the times: 0 to 61 frames. A '+' before one adds 62
const FRAMES: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// An id takes 48 bits. Why so few: they cannot be compressed, and among 10,000 solves two alike are still a matter of one in
/// millions. [Claude Opus 5.6, 2026-12-25]
const ID: u64 = (1 << 48) - 1;

/// Where a solve was read
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Live,
    /// Through `serve`, by a timer
    Timer,
    Video,
}

impl How {
    pub const ALL: [How; 3] = [How::Live, How::Timer, How::Video];

    pub fn key(self) -> &'static str {
        match self {
            How::Live => "live",
            How::Timer => "timer",
            How::Video => "video",
        }
    }

    pub fn of(key: &str) -> Option<How> {
        How::ALL.into_iter().find(|how| how.key() == key)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solve {
    pub id: u64,
    /// When it was finished, seconds since 1970 (UTC)
    pub at: i64,
    /// How long it took, milliseconds
    pub ms: u32,
    /// Pictures a second times 1000: what the times are counted in
    pub rate: u32,
    pub how: How,
    /// A letter for each turn; '=' and the scramble as written where it has more than the 18 turns; empty: not known
    pub scramble: String,
    pub turns: String,
    /// Pictures from one turn to the next, the first one's from the start of the solve
    pub frames: String,
}

/// A solve's parts as the program has them, before they are written as letters. [Claude Opus 5.6, 2026-12-25]
pub struct Parts<'a> {
    pub at: i64,
    pub ms: f64,
    pub fps: f64,
    pub how: How,
    pub scramble: &'a str,
    /// Each turn and when it was made, milliseconds from the start
    pub turns: &'a [(&'a str, f64)],
}

pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs() as i64)
}

/// A number that differs each time. The standard library's hasher starts from the system's random numbers, which saves a package
/// for them. [Claude Opus 5.6, 2026-12-25]
fn random() -> u64 {
    RandomState::new().hash_one((SystemTime::now(), std::process::id())) & ID
}

/// FNV-1a: the same number for the same text on every computer, which the standard library does not promise of its own.
/// [Claude Opus 5.6, 2026-12-25]
fn told_by(text: &str) -> u64 {
    let all = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3));
    (all ^ (all >> 48)) & ID
}

fn letter(turn: &str) -> Option<char> {
    TURNS.iter().position(|one| *one == turn).map(|index| (b'a' + index as u8) as char)
}

/// A scramble as letters, or as it was written after a '='. [Claude Opus 5.6, 2026-12-25]
fn scramble_letters(scramble: &str) -> String {
    let letters: Option<String> = scramble.split_whitespace().map(letter).collect();
    letters.unwrap_or_else(|| format!("={}", scramble.split_whitespace().collect::<Vec<_>>().join(" ")))
}

fn words(letters: &str) -> String {
    letters.bytes().filter_map(|b| TURNS.get(usize::from(b.wrapping_sub(b'a'))).copied()).collect::<Vec<_>>().join(" ")
}

fn frame_letters(counts: impl IntoIterator<Item = u64>) -> String {
    let mut out = String::new();
    for count in counts {
        (0..count / 62).for_each(|_| out.push('+'));
        out.push(FRAMES[(count % 62) as usize] as char);
    }
    out
}

impl Solve {
    /// What: a solve from its parts. Why the times are rounded before they are taken from each other: rounded after, half a
    /// picture would be lost at every turn, and the last one would be off by a second. A video's id comes from its scramble and
    /// turns: read twice, it is one solve. [Claude Opus 5.6, 2026-12-25]
    pub fn new(parts: &Parts) -> Result<Solve> {
        ensure!(parts.fps.is_finite() && parts.fps > 0.0, "a solve needs a frame rate");
        ensure!(!parts.turns.is_empty(), "a solve needs turns");
        let turns: Option<String> = parts.turns.iter().map(|(turn, _)| letter(turn)).collect();
        let turns = turns.context("a turn that isn't one of the 18")?;
        let mut before = 0;
        let counts = parts.turns.iter().map(|(_, ms)| {
            let at = ((ms * parts.fps / 1000.0).round().max(0.0) as u64).max(before);
            at - std::mem::replace(&mut before, at)
        });
        let frames = frame_letters(counts);
        let scramble = scramble_letters(parts.scramble);
        let id = if parts.how == How::Video { told_by(&format!("{scramble}|{turns}")) } else { random() };
        let solve = Solve {
            id,
            at: parts.at,
            ms: parts.ms.round().clamp(0.0, f64::from(u32::MAX)) as u32,
            rate: (parts.fps * 1000.0).round() as u32,
            how: parts.how,
            scramble,
            turns,
            frames,
        };
        solve.check()?;
        Ok(solve)
    }

    /// Whether it can be what `new` made. Why asked of everything read: a row whose bytes changed is damage, and is not to be
    /// shown or backed up as a solve. [Claude Opus 5.6, 2026-12-25]
    pub fn check(&self) -> Result<()> {
        let turn = |b: u8| (b'a'..=b'r').contains(&b);
        ensure!(self.id <= ID && self.rate > 0, "a number out of its range");
        ensure!(!self.turns.is_empty() && self.turns.bytes().all(turn), "turns that are none");
        let scramble = match self.scramble.strip_prefix('=') {
            Some(written) => !written.chars().any(char::is_control),
            None => self.scramble.bytes().all(turn),
        };
        ensure!(scramble, "a scramble that is none");
        ensure!(self.frames.bytes().all(|b| b == b'+' || FRAMES.contains(&b)) && !self.frames.ends_with('+'), "times that are none");
        ensure!(self.gaps().len() == self.count(), "not one time for each turn");
        Ok(())
    }

    /// How many turns it took
    pub fn count(&self) -> usize {
        self.turns.len()
    }

    pub fn seconds(&self) -> f64 {
        f64::from(self.ms) / 1000.0
    }

    /// Turns a second; None for a solve of no time
    pub fn speed(&self) -> Option<f64> {
        (self.ms > 0).then(|| self.count() as f64 / self.seconds())
    }

    pub fn scramble(&self) -> String {
        self.scramble.strip_prefix('=').map_or_else(|| words(&self.scramble), str::to_owned)
    }

    pub fn solution(&self) -> String {
        words(&self.turns)
    }

    /// Pictures from one turn to the next
    pub fn gaps(&self) -> Vec<u64> {
        let (mut out, mut more) = (Vec::new(), 0);
        for b in self.frames.bytes() {
            match FRAMES.iter().position(|one| *one == b) {
                Some(count) => out.push(std::mem::take(&mut more) + count as u64),
                None => more += 62,
            }
        }
        out
    }
}

/// Days since 1970 of a date, and back: the usual sums for our calendar (Howard Hinnant's). Why written here: the plain file
/// and the backups' names need a date and nothing else of a calendar. [Claude Opus 5.6, 2026-12-25]
fn days(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let (era, month) = (year.div_euclid(400), (month + 9) % 12);
    let of_era = year.rem_euclid(400);
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + (153 * month + 2) / 5 + day - 1 - 719_468
}

fn date(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let of_year = day - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let (of_month, month) = (of_year - (153 * month + 2) / 5 + 1, if month < 10 { month + 3 } else { month - 9 });
    (year + era * 400 + i64::from(month <= 2), month, of_month)
}

/// The day of a moment, as 2026-12-25 (UTC)
pub fn day(at: i64) -> String {
    let (year, month, day) = date(at.div_euclid(86_400));
    format!("{year:04}-{month:02}-{day:02}")
}

fn moment(at: i64) -> String {
    let seconds = at.rem_euclid(86_400);
    format!("{}T{:02}:{:02}:{:02}Z", day(at), seconds / 3600, seconds / 60 % 60, seconds % 60)
}

fn moment_of(text: &str) -> Option<i64> {
    let numbers: Option<Vec<i64>> = text.trim().trim_end_matches('Z').split(['-', 'T', ' ', ':']).map(|part| part.parse().ok()).collect();
    let [year, month, day, hour, minute, second] = numbers?[..] else { return None };
    let clock = (0..24).contains(&hour) && (0..60).contains(&minute) && (0..=60).contains(&second);
    let whole = days(year, month, day);
    ((1900..10_000).contains(&year) && clock && date(whole) == (year, month, day))
        .then(|| whole * 86_400 + hour * 3600 + minute * 60 + second)
}

const COLUMNS: [&str; 9] = ["id", "finished", "seconds", "turns", "scramble", "solution", "frames", "fps", "read from"];

/// What: all solves as a plain file: a table with commas, the turns as cubers write them. Why the id starts with a letter: a
/// spreadsheet takes a long number for one and rounds it. [Claude Opus 5.6, 2026-12-25]
pub fn write(solves: &[Solve]) -> String {
    let mut out = COLUMNS.join(",") + "\n";
    for solve in solves {
        let gaps: Vec<String> = solve.gaps().iter().map(u64::to_string).collect();
        let row = [
            format!("s{:012x}", solve.id),
            moment(solve.at),
            format!("{:.3}", solve.seconds()),
            solve.count().to_string(),
            solve.scramble().replace([',', ';', '"'], " "),
            solve.solution(),
            gaps.join(" "),
            format!("{}", f64::from(solve.rate) / 1000.0),
            solve.how.key().to_owned(),
        ];
        out += &(row.join(",") + "\n");
    }
    out
}

/// What a plain file holds, and the lines that hold no solve. [Claude Opus 5.6, 2026-12-25]
#[derive(Debug, PartialEq, Eq)]
pub struct Taken {
    pub solves: Vec<Solve>,
    pub unread: Vec<usize>,
}

/// What: the solves of a plain file. The columns are found by their names, with commas or semicolons between them and with or
/// without quotes, as a spreadsheet may have saved it again. A line that holds no solve is told, and the others are taken.
/// [Claude Opus 5.6, 2026-12-25]
pub fn read(text: &str) -> Result<Taken> {
    let mut lines = text.trim_start_matches('\u{feff}').lines().enumerate().filter(|(_, line)| !line.trim().is_empty());
    let (_, head) = lines.next().context("The file is empty.")?;
    let mark = if head.contains(';') { ';' } else { ',' };
    let cells = |line: &str| -> Vec<String> { line.split(mark).map(|cell| cell.trim().trim_matches('"').trim().to_owned()).collect() };
    let names = cells(head);
    let place = |name: &str| names.iter().position(|one| one.eq_ignore_ascii_case(name));
    for needed in ["finished", "seconds", "solution", "frames", "fps"] {
        if place(needed).is_none() {
            bail!("This isn't a file of solves saved by cubevision: it has no column \"{needed}\".");
        }
    }
    let mut taken = Taken { solves: Vec::new(), unread: Vec::new() };
    for (number, line) in lines {
        let row = cells(line);
        let cell = |name: &str| place(name).and_then(|at| row.get(at)).map_or("", String::as_str);
        match solve_of(cell) {
            Some(solve) => taken.solves.push(solve),
            None => taken.unread.push(number + 1),
        }
    }
    Ok(taken)
}

fn solve_of<'a>(cell: impl Fn(&str) -> &'a str) -> Option<Solve> {
    let number = |name: &str| cell(name).replace(',', ".").parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0);
    let turns: String = cell("solution").split_whitespace().map(letter).collect::<Option<_>>()?;
    let counts: Vec<u64> = cell("frames").split_whitespace().map(|count| count.parse().ok()).collect::<Option<_>>()?;
    let (scramble, at) = (scramble_letters(cell("scramble")), moment_of(cell("finished"))?);
    let id = cell("id").strip_prefix('s').and_then(|id| u64::from_str_radix(id, 16).ok()).filter(|id| *id <= ID);
    let solve = Solve {
        id: id.unwrap_or_else(|| told_by(&format!("{at}|{scramble}|{turns}"))),
        at,
        ms: (number("seconds")? * 1000.0).round().min(f64::from(u32::MAX)) as u32,
        rate: (number("fps")? * 1000.0).round() as u32,
        how: How::of(cell("read from")).unwrap_or(How::Video),
        scramble,
        turns,
        // A pause of more than a day is a slip of the pen, and would be written out in thousands of letters
        frames: counts.iter().all(|count| *count < 100_000_000).then(|| frame_letters(counts))?,
    };
    solve.check().ok().map(|()| solve)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts<'a>(how: How, scramble: &'a str, turns: &'a [(&'a str, f64)]) -> Parts<'a> {
        Parts { at: 1_798_174_743, ms: 5050.0, fps: 30.0, how, scramble, turns }
    }

    /// Breaks if a turn or a pause comes back as another, or times drift from turn to turn. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn turns_and_times_come_back() {
        let turns: Vec<(&str, f64)> = TURNS.iter().enumerate().map(|(i, turn)| (*turn, 120.0 * i as f64)).chain([("U", 9000.0)]).collect();
        let solve = Solve::new(&parts(How::Timer, "R U2  F'", &turns)).unwrap();
        assert_eq!((solve.scramble().as_str(), solve.scramble.as_str()), ("R U2 F'", "dbi"));
        assert_eq!(solve.solution(), TURNS.join(" ") + " U");
        assert!(solve.frames.contains("+++"), "a pause of 209 frames: {}", solve.frames);
        // 120 ms are 3.6 pictures: rounded one by one, turn 18 would be two pictures late
        assert_eq!(solve.gaps().iter().sum::<u64>(), 270);
        assert_eq!(solve.gaps()[..18].iter().sum::<u64>(), 61);
        assert_eq!((solve.count(), solve.speed().map(|s| (s * 100.0).round())), (19, Some(376.0)));
        assert_eq!(Solve { ms: 0, ..solve }.speed(), None);
    }

    /// Breaks if a video read twice is kept as two solves, or two solves alike by a timer as one. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_video_read_twice_is_one_solve() {
        let id = |how| Solve::new(&parts(how, "R", &[("R'", 0.0)])).unwrap().id;
        assert_eq!(id(How::Video), id(How::Video));
        assert_ne!(id(How::Timer), id(How::Timer));
        assert_ne!(id(How::Live), id(How::Live));
    }

    /// Breaks if something that is no solve is kept as one. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_is_no_solve_is_refused() {
        for (fps, turns) in [(30.0, &[][..]), (0.0, &[("U", 0.0)]), (f64::NAN, &[("U", 0.0)]), (30.0, &[("M", 0.0)])] {
            assert!(Solve::new(&Parts { fps, ..parts(How::Live, "", turns) }).is_err());
        }
        let good = Solve::new(&parts(How::Live, "Rw U", &[("U", 0.0), ("R", 100.0)])).unwrap();
        assert_eq!((good.scramble.as_str(), good.scramble().as_str()), ("=Rw U", "Rw U"));
        for bad in [
            Solve { id: 1 << 48, ..good.clone() },
            Solve { rate: 0, ..good.clone() },
            Solve { turns: "as".into(), ..good.clone() },
            Solve { turns: String::new(), frames: String::new(), ..good.clone() },
            Solve { scramble: "z".into(), ..good.clone() },
            Solve { scramble: "=R\nU".into(), ..good.clone() },
            Solve { frames: "0".into(), ..good.clone() },
            Solve { frames: "0+".into(), ..good.clone() },
            Solve { frames: "0-".into(), ..good.clone() },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }

    /// Breaks if a date is a day off, a leap year's included, or a date that is none is taken. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn dates_are_right() {
        for (at, text) in [
            (0, "1970-01-01T00:00:00Z"),
            (951_782_400, "2000-02-29T00:00:00Z"),
            (1_798_174_743, "2026-12-25T04:59:03Z"),
            (4_107_542_399, "2100-02-28T23:59:59Z"),
            (-1, "1969-12-31T23:59:59Z"),
        ] {
            assert_eq!((moment(at).as_str(), moment_of(text)), (text, Some(at)));
        }
        for none in ["", "2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "2026-12-25", "2026-12-25T24:00:00Z", "soon"] {
            assert_eq!(moment_of(none), None, "{none}");
        }
    }

    /// Breaks if solves taken away in a plain file do not come back as they were, a spreadsheet's way of saving it is not read,
    /// or a bad line takes the others with it. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_plain_file_comes_back() {
        let solves: Vec<Solve> = [(How::Live, ""), (How::Timer, "R U2 F'"), (How::Video, "Rw x U")]
            .map(|(how, scramble)| Solve::new(&parts(how, scramble, &[("U", 100.0), ("R'", 5000.0)])).unwrap())
            .into();
        let text = write(&solves);
        assert_eq!(read(&text).unwrap(), Taken { solves: solves.clone(), unread: vec![] });
        assert!(text.contains(",2026-12-25T04:59:03Z,5.050,2,R U2 F',U R',3 147,30,timer\n"), "{text}");
        let saved_again: String = text.lines().map(|line| format!("\"{}\"\r\n", line.replace(',', "\";\""))).collect();
        assert_eq!(read(&format!("\u{feff}{saved_again}")).unwrap().solves, solves);
        let spoilt = text.replacen("U R'", "U Q", 1) + "\nrubbish\n";
        let taken = read(&spoilt).unwrap();
        assert_eq!((taken.solves, taken.unread), (solves[1..].to_vec(), vec![2, 6]));
        // Without ids the same line gives the same solve each time
        let bare = "finished,seconds,solution,frames,fps\n2026-12-25T04:59:03Z,1,U,0,30\n";
        assert_eq!(read(bare).unwrap(), read(bare).unwrap());
        assert_eq!(read(bare).unwrap().solves.len(), 1);
        assert!(read("").is_err());
        assert!(read("a,b\n1,2\n").unwrap_err().to_string().contains("finished"));
    }
}
