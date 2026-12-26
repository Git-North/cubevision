//! The folder of saved solves as programs use it, with what goes wrong in real life: two of them at once, one killed, a full disk,
//! damaged files. [Claude Opus 5.6, 2026-12-25]

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use cube_solves::{Busy, How, Kept, Parts, Shelf, Solve, backup};

const DAY: i64 = 86_400;
const NOW: i64 = 1_798_174_743;

/// A folder of its own, gone at the end
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let folder = std::env::temp_dir().join(format!("cubevision-solves-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        Folder(folder)
    }

    fn shelf(&self) -> Shelf {
        Shelf::new(self.0.clone(), 10.0)
    }

    fn names(&self, within: &str) -> Vec<String> {
        let Ok(files) = fs::read_dir(self.0.join(within)) else { return Vec::new() };
        let mut names: Vec<String> = files.map(|file| file.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn solve(at: i64) -> Solve {
    let turns = [("R", 0.0), ("U'", 210.0), ("F2", 400.0), ("L", 3000.0)];
    Solve::new(&Parts { at, ms: 3000.0, fps: 30.0, how: How::Timer, scramble: "R U2 F'", turns: &turns }).unwrap()
}

/// Puts `count` solves in, one after the other, and gives them. [Claude Opus 5.6, 2026-12-25]
fn filled(shelf: &Shelf, count: i64) -> Vec<Solve> {
    let solves: Vec<Solve> = (0..count).map(|i| solve(NOW + i)).collect();
    shelf.import(&solves, NOW).unwrap();
    solves
}

/// Every file under a folder
fn all_files(folder: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for file in fs::read_dir(folder).into_iter().flatten().map(|file| file.unwrap().path()) {
        if file.is_dir() { out.extend(all_files(&file)) } else { out.push(file) }
    }
    out
}

/// Breaks if a first start on an empty folder fails or tells of something, or a saved solve is not there at the next one.
#[test]
fn a_solve_is_there_at_the_next_start() {
    let folder = Folder::new("first");
    let shelf = folder.shelf();
    assert_eq!(shelf.open(NOW).unwrap(), Kept::default());
    assert_eq!(shelf.newest(), None);
    let (first, second) = (solve(NOW), solve(NOW - 5));
    shelf.put(&first).unwrap();
    shelf.put(&first).unwrap();
    shelf.put(&second).unwrap();
    let kept = shelf.open(NOW).unwrap();
    assert_eq!((kept.solves, kept.new, kept.told.len()), (vec![second.clone(), first.clone()], 2, 0));
    assert_eq!(shelf.open(NOW).unwrap(), Kept { solves: vec![second.clone(), first.clone()], ..Kept::default() });
    assert_eq!(folder.names("waiting"), [""; 0]);
    let newest = shelf.newest().unwrap();
    assert_eq!((newest.day.as_str(), newest.strength.solves, newest.strength.bytes), ("2026-12-25", 2, 7 * 1024));
    // Put again by a program that did not hear that it had been saved
    shelf.put(&first).unwrap();
    assert_eq!(shelf.open(NOW).unwrap().solves.len(), 2);
}

/// Breaks if backups of more than the last seven days with new solves are kept, or a day without any takes one's place.
#[test]
fn seven_days_of_backups_are_kept() {
    let folder = Folder::new("days");
    let shelf = folder.shelf();
    for day in (0..10).filter(|day| *day != 5) {
        shelf.put(&solve(NOW + day * DAY)).unwrap();
        shelf.open(NOW + day * DAY).unwrap();
    }
    shelf.open(NOW + 40 * DAY).unwrap();
    let days = ["2026-12-27", "2026-12-28", "2026-12-29", "2026-12-31", "2027-01-01", "2027-01-02", "2027-01-03"];
    assert_eq!(folder.names("backups"), days.map(|day| format!("{day}.backup")));
}

/// Breaks if a database whose files are damaged, cut short or gone takes the solves with it, is deleted, or nothing is said.
#[test]
fn a_damaged_database_comes_back_from_its_backup() {
    type Harm = fn(&Path);
    fn spoil(database: &Path, harm: impl Fn(Vec<u8>) -> Vec<u8>) {
        for file in all_files(database).into_iter().filter(|file| file.file_name().unwrap() != "db.lock") {
            fs::write(&file, harm(fs::read(&file).unwrap())).unwrap();
        }
    }
    let harms: [(&str, Harm); 5] = [
        ("zeros", |database| spoil(database, |bytes| vec![0; bytes.len()])),
        ("noise", |database| spoil(database, |bytes| bytes.iter().map(|b| b.wrapping_mul(31) ^ 0x5a).collect())),
        ("short", |database| spoil(database, |bytes| bytes[..bytes.len() / 2].to_vec())),
        ("empty", |database| spoil(database, |_| Vec::new())),
        ("gone", |database| fs::remove_dir_all(database).unwrap()),
    ];
    for (name, harm) in harms {
        let folder = Folder::new(name);
        let shelf = folder.shelf();
        let solves = filled(&shelf, 40);
        harm(&folder.0.join("database"));
        let late = solve(NOW + 100);
        shelf.put(&late).unwrap();
        let kept = shelf.open(NOW).unwrap();
        assert_eq!(kept.told.len(), 1, "{name}: {:?}", kept.told);
        assert!(kept.told[0].contains("40 solves came back from the backup of 2026-12-25. None are missing."), "{name}: {:?}", kept.told);
        assert_eq!((kept.solves.len(), kept.solves[..40] == solves, kept.solves.last()), (41, true, Some(&late)), "{name}");
        let aside = folder.names("").iter().filter(|name| name.starts_with("database-damaged-")).count();
        assert_eq!(aside, usize::from(name != "gone"), "{name}");
        assert_eq!(shelf.open(NOW).unwrap().told, [""; 0], "{name}: told once");
    }
}

/// Breaks if one changed bit anywhere in the database gives a wrong solve without a word. [Claude Opus 5.6, 2026-12-25]
#[test]
fn no_changed_bit_gives_a_wrong_solve() {
    let folder = Folder::new("bits");
    let shelf = folder.shelf();
    let solves = filled(&shelf, 5);
    let files: Vec<(PathBuf, Vec<u8>)> = all_files(&folder.0.join("database"))
        .into_iter()
        .filter(|file| file.file_name().unwrap() != "db.lock")
        .map(|file| (file.clone(), fs::read(&file).unwrap()))
        .collect();
    let all: usize = files.iter().map(|(_, bytes)| bytes.len()).sum();
    // 60 places spread over all of the files
    for n in 0..60 {
        let mut at = all * n / 60;
        let (file, bytes) = files
            .iter()
            .find(|(_, bytes)| {
                at < bytes.len() || {
                    at -= bytes.len();
                    false
                }
            })
            .unwrap();
        let mut spoilt = bytes.clone();
        spoilt[at] ^= 1 << (n % 8);
        fs::write(file, spoilt).unwrap();
        assert_eq!(shelf.open(NOW).unwrap().solves, solves, "{} at {at}", file.display());
        let _ = fs::remove_dir_all(folder.0.join("database"));
        for (file, bytes) in &files {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, bytes).unwrap();
        }
    }
}

/// Breaks if a damaged backup is used or lost, the one of the day before is not taken in its place, or the solves missing then
/// are not counted. [Claude Opus 5.6, 2026-12-25]
#[test]
fn an_older_backup_steps_in() {
    let folder = Folder::new("older");
    let shelf = folder.shelf();
    let old = solve(NOW);
    shelf.put(&old).unwrap();
    shelf.open(NOW).unwrap();
    for i in 0..3 {
        shelf.put(&solve(NOW + DAY + i)).unwrap();
    }
    shelf.open(NOW + DAY).unwrap();
    let today = folder.0.join("backups/2026-12-26.backup");
    let spoilt: Vec<u8> = fs::read(&today).unwrap().chunks(500).flat_map(|part| [&[0xEE], &part[1..]].concat()).collect();
    fs::write(&today, &spoilt).unwrap();
    fs::remove_dir_all(folder.0.join("database")).unwrap();
    let kept = shelf.open(NOW + DAY).unwrap();
    assert_eq!(kept.solves, [old]);
    assert!(kept.told[0].contains("The backup of 2026-12-26 can't be used"), "{:?}", kept.told);
    assert!(kept.told[1].contains("1 solve came back from the backup of 2026-12-25. 3 solves are missing."), "{:?}", kept.told);
    assert_eq!(fs::read(folder.0.join("2026-12-26.backup-damaged-1")).unwrap(), spoilt);
}

/// Breaks if a backup made with 10 % cannot be read any more once the setting is another, or the new setting does not count from
/// the next backup on. [Claude Opus 5.6, 2026-12-25]
#[test]
fn the_setting_counts_from_the_next_backup() {
    let folder = Folder::new("setting");
    let mut shelf = folder.shelf();
    let solves = filled(&shelf, 300);
    let before = shelf.newest().unwrap();
    shelf.repair = 1000.0;
    shelf.open(NOW).unwrap();
    assert_eq!(shelf.newest().unwrap(), before);
    fs::remove_dir_all(folder.0.join("database")).unwrap();
    assert_eq!(shelf.open(NOW).unwrap().solves, solves);
    let after = shelf.newest().unwrap();
    assert!(after.strength.percent >= 1000.0 && after.size > 2 * before.size, "{before:?} {after:?}");
}

/// Breaks if a deleted solve is still in any file of the folder, others go with it, or it comes back. [Claude Opus 5.6, 2026-12-25]
#[test]
fn a_deleted_solve_is_gone_from_everywhere() {
    let folder = Folder::new("delete");
    let shelf = folder.shelf();
    let marked = |at| {
        let turns = [("B'", 0.0), ("D2", 100.0), ("B'", 200.0), ("D2", 300.0), ("B'", 400.0), ("D2", 500.0)];
        Solve::new(&Parts { at, ms: 500.0, fps: 30.0, how: How::Live, scramble: "=never seen before", turns: &turns }).unwrap()
    };
    let bad = marked(NOW);
    let solves = filled(&shelf, 3);
    shelf.put(&bad).unwrap();
    shelf.open(NOW).unwrap();
    let late = solve(NOW + DAY);
    shelf.put(&late).unwrap();
    shelf.open(NOW + DAY).unwrap();
    assert_eq!(folder.names("backups").len(), 2);
    let holds = |text: &str| {
        all_files(&folder.0).iter().any(|file| fs::read(file).unwrap().windows(text.len()).any(|bytes| bytes == text.as_bytes()))
    };
    let kept = shelf.delete(&[bad.id], NOW + DAY).unwrap();
    let left = [solves, vec![late]].concat();
    assert_eq!((&kept.solves, kept.told.len()), (&left, 0));
    assert!(!holds("never seen before") && !holds(&bad.turns), "still in a file");
    for file in folder.names("backups") {
        let read = backup::decode(&fs::read(folder.0.join("backups").join(file)).unwrap()).unwrap();
        assert!(read.solves.iter().all(|solve| solve.id != bad.id) && read.solves.len() >= 3);
    }
    assert_eq!(shelf.open(NOW + DAY).unwrap(), Kept { solves: left, ..Kept::default() });

    fs::create_dir(folder.0.join("database-damaged-1")).unwrap();
    fs::write(folder.0.join("database-damaged-1/part"), "x").unwrap();
    assert_eq!(shelf.delete(&[solve(1).id], NOW).unwrap().told.len(), 1, "what was put aside is told");
    shelf.put(&bad).unwrap();
    shelf.delete_all().unwrap();
    assert_eq!(all_files(&folder.0), [folder.0.join("lock")]);
    assert_eq!(shelf.open(NOW).unwrap(), Kept::default());
}

/// Breaks if a deletion, or the swap of a database for a new one, that a crash cut off is not ended by the next program.
/// [Claude Opus 5.6, 2026-12-25]
#[test]
fn what_a_crash_cut_off_is_ended() {
    let folder = Folder::new("cut");
    let shelf = folder.shelf();
    let solves = filled(&shelf, 3);
    // Written down, and nothing done yet
    fs::write(folder.0.join("deleting"), format!("some\n{:012x}", solves[1].id)).unwrap();
    let left = [solves[0].clone(), solves[2].clone()];
    assert_eq!(shelf.open(NOW).unwrap(), Kept { solves: left.to_vec(), ..Kept::default() });
    // The new database whole, the old one still there; then gone already
    fs::rename(folder.0.join("database"), folder.0.join("ready")).unwrap();
    assert_eq!(shelf.open(NOW).unwrap(), Kept { solves: left.to_vec(), ..Kept::default() });
    fs::create_dir(folder.0.join("building")).unwrap();
    fs::write(folder.0.join("building/half"), "x").unwrap();
    assert_eq!(shelf.delete(&[solves[0].id], NOW).unwrap().solves, left[1..]);
    // Being deleted while the database is damaged: what comes back is without it
    fs::write(folder.0.join("deleting"), format!("some\n{:012x}", solves[2].id)).unwrap();
    for file in all_files(&folder.0.join("database")) {
        fs::write(file, "rubbish").unwrap();
    }
    assert_eq!(shelf.open(NOW).unwrap().solves, []);
    fs::write(folder.0.join("deleting"), "all").unwrap();
    assert_eq!(shelf.open(NOW).unwrap(), Kept::default());
}

/// Breaks if a file that waits and cannot be read stops the others or is lost. [Claude Opus 5.6, 2026-12-25]
#[test]
fn a_damaged_file_that_waits_is_put_aside() {
    let folder = Folder::new("waits");
    let shelf = folder.shelf();
    shelf.put(&solve(NOW)).unwrap();
    fs::write(folder.0.join("waiting/0000.csv"), "half a so").unwrap();
    let kept = shelf.open(NOW).unwrap();
    assert_eq!((kept.solves.len(), kept.told.len()), (1, 1));
    assert_eq!(folder.names("").iter().filter(|name| *name == "0000.csv-damaged-1").count(), 1);
}

/// Breaks if who only looks changes the folder, misses a solve that waits, or is told nothing of a database it can't read.
/// [Claude Opus 5.6, 2026-12-26]
#[test]
fn looking_changes_nothing() {
    let nowhere = Folder::new("look-nowhere");
    assert_eq!(nowhere.shelf().look().unwrap(), []);
    assert!(!nowhere.0.exists());
    let folder = Folder::new("look");
    let shelf = folder.shelf();
    let mut kept = filled(&shelf, 3);
    shelf.put(&solve(NOW + 9)).unwrap();
    kept.push(solve(NOW + 9));
    fs::write(folder.0.join("waiting").join("broken.csv"), "no solve").unwrap();
    let files = || {
        let mut files = all_files(&folder.0);
        files.sort();
        files
    };
    let before = files();
    let days = |solves: &[Solve]| solves.iter().map(|solve| solve.at).collect::<Vec<_>>();
    assert_eq!(days(&shelf.look().unwrap()), days(&kept));
    assert_eq!(files(), before, "nothing was moved, made or deleted");
}

/// Breaks if a program waits for ever for another one, or takes the folder all the same; a solve can be put in meanwhile.
/// [Claude Opus 5.6, 2026-12-25]
#[test]
fn a_folder_in_use_is_told() {
    let folder = Folder::new("busy");
    let shelf = Shelf { patience: Duration::from_millis(80), ..folder.shelf() };
    shelf.open(NOW).unwrap();
    let other = fs::File::open(folder.0.join("lock")).unwrap();
    other.lock().unwrap();
    shelf.put(&solve(NOW)).unwrap();
    assert!(shelf.open(NOW).unwrap_err().is::<Busy>());
    drop(other);
    assert_eq!(shelf.open(NOW).unwrap().solves.len(), 1);
}

/// Breaks if a folder whose name the database would read as settings is used, or anything is put elsewhere.
#[test]
#[cfg_attr(windows, ignore = "Windows allows no question mark in a folder's name")]
fn a_question_mark_in_the_folders_name_is_refused() {
    let folder = Folder::new("what?sync_mode=none");
    let shelf = folder.shelf();
    shelf.put(&solve(NOW)).unwrap();
    assert!(format!("{:#}", shelf.open(NOW).unwrap_err()).contains("question mark"));
    assert_eq!(folder.names("waiting").len(), 1, "it still waits");
}

/// What: a program of its own that saves solves until it has as many as asked, and says the id of each once it is saved. Run by
/// the tests below, which start this same test program again. [Claude Opus 5.6, 2026-12-25]
#[test]
#[ignore = "started by other tests"]
fn child() {
    let Some(folder) = std::env::var_os("CUBE_SOLVES_FOLDER") else { return };
    let count: i64 = std::env::var("CUBE_SOLVES_COUNT").unwrap().parse().unwrap();
    let shelf = Shelf { patience: Duration::from_secs(60), ..Shelf::new(folder.into(), 10.0) };
    for i in 0..count {
        let solve = solve(NOW + i);
        match shelf.put(&solve).and_then(|()| shelf.open(NOW + i)) {
            Ok(kept) => println!("\nsaved {:x} {}", solve.id, kept.told.join(" / ")),
            Err(e) => println!("\nfailed {:x} {e:#}", solve.id),
        }
    }
}

fn start(folder: &Path, count: usize, limit: Option<&str>) -> std::process::Child {
    let this = std::env::current_exe().unwrap();
    let mut command = match limit {
        Some(limit) => {
            let mut shell = Command::new("sh");
            shell.args(["-c", &format!("trap '' XFSZ; ulimit -f {limit}; exec \"$0\" \"$@\"")]).arg(this);
            shell
        }
        None => Command::new(this),
    };
    command.args(["--exact", "child", "--ignored", "--nocapture"]);
    command.env("CUBE_SOLVES_FOLDER", folder).env("CUBE_SOLVES_COUNT", count.to_string());
    // Its own coverage is thrown away: one killed or without room leaves half a file, and the tool that sums them up then gives up on
    // all of them. What it runs is run by the other tests too. [Claude Opus 5.6, 2026-12-26]
    command.env("LLVM_PROFILE_FILE", if cfg!(windows) { "NUL" } else { "/dev/null" });
    command.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap()
}

/// The ids a child said were saved, and what it told beside them
fn said(out: impl std::io::Read, word: &str) -> Vec<(u64, String)> {
    let lines = BufReader::new(out).lines().map_while(Result::ok);
    let saved = lines.filter_map(|line| {
        let words = line.strip_prefix(word)?.trim();
        let (id, told) = words.split_once(' ').unwrap_or((words, ""));
        Some((u64::from_str_radix(id, 16).ok()?, told.to_owned()))
    });
    saved.collect()
}

/// Breaks if two programs that save at the same time lose a solve or save one twice. [Claude Opus 5.6, 2026-12-25]
#[test]
fn two_programs_at_once_lose_nothing() {
    let folder = Folder::new("two");
    let mut children: Vec<_> = (0..2).map(|_| start(&folder.0, 25, None)).collect();
    let saved: Vec<(u64, String)> = children.iter_mut().flat_map(|child| said(child.stdout.take().unwrap(), "saved ")).collect();
    children.iter_mut().for_each(|child| assert!(child.wait().unwrap().success()));
    assert!(saved.iter().all(|(_, told)| told.is_empty()), "{saved:?}");
    let kept = folder.shelf().open(NOW).unwrap();
    let ids: HashSet<u64> = kept.solves.iter().map(|solve| solve.id).collect();
    assert_eq!((kept.solves.len(), ids.len(), saved.len()), (50, 50, 50));
    assert!(saved.iter().all(|(id, _)| ids.contains(id)));
}

/// Breaks if a program killed at any moment, while it saves or makes a backup, loses a solve it said was saved, keeps one twice,
/// or leaves files that are then called damaged. [Claude Opus 5.6, 2026-12-25]
#[test]
fn a_program_killed_at_any_moment_loses_nothing() {
    let folder = Folder::new("killed");
    let mut promised = Vec::new();
    for round in 0..25u64 {
        let mut child = start(&folder.0, 1000, None);
        // One is saved first, then the kill falls somewhere in the next ones
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        while !line.starts_with("saved ") {
            line.clear();
            assert!(out.read_line(&mut line).unwrap() > 0, "round {round}: the program ended by itself");
        }
        promised.extend(said(line.as_bytes(), "saved "));
        std::thread::sleep(Duration::from_millis(round * 13 % 180));
        child.kill().unwrap();
        promised.extend(said(out, "saved "));
        child.wait().unwrap();
        let kept = folder.shelf().open(NOW).unwrap();
        assert_eq!(kept.told, [""; 0], "round {round}");
        let ids: HashSet<u64> = kept.solves.iter().map(|solve| solve.id).collect();
        assert_eq!(ids.len(), kept.solves.len(), "round {round}: one twice");
        assert!(promised.iter().all(|(id, told)| ids.contains(id) && told.is_empty()), "round {round}: {promised:?}");
        let newest = folder.shelf().newest();
        assert_eq!(newest.map_or(0, |newest| newest.strength.solves), ids.len(), "round {round}");
    }
}

/// Breaks if a disk that takes no more loses what was saved before, or a good database is called damaged. The limit on the size
/// of a file stands for the full disk, which a test cannot make without asking the system for one. [Claude Opus 5.6, 2026-12-25]
#[test]
#[cfg(unix)]
fn a_disk_that_takes_no_more_loses_nothing() {
    let folder = Folder::new("full");
    let before = filled(&folder.shelf(), 200);
    // In blocks of 512 bytes: enough for a solve that waits, not for a backup or a database
    for limit in ["0", "2", "16", "40"] {
        let mut child = start(&folder.0, 3, Some(limit));
        let (out, mut failed) = (child.stdout.take().unwrap(), Vec::new());
        failed.extend(said(out, "failed "));
        child.wait().unwrap();
        assert!(failed.iter().all(|(_, why)| !why.is_empty()), "{limit}: {failed:?}");
        assert!(limit != "0" || failed.len() == 3, "nothing can be written, and yet {failed:?}");
        println!("{limit}: {failed:?}");
        let kept = folder.shelf().open(NOW).unwrap();
        assert_eq!(kept.told, [""; 0], "{limit}");
        assert!(before.iter().all(|solve| kept.solves.contains(solve)), "{limit}: {} left", kept.solves.len());
        assert!(!folder.names("").iter().any(|name| name.contains("damaged")), "{limit}: {:?}", folder.names(""));
    }
}

/// What: `count` solves like real ones: the turns and times of the 40 recorded for the tests of `cube-decode`, each with its sides
/// changed about, its times moved by a picture at most and a scramble of its own. Why not the 40 again and again: repeats
/// compress to nothing, and the sizes would look better than they are. [Claude Opus 5.6, 2026-12-25]
fn like_real(count: usize) -> Vec<Solve> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cube-decode/tests/fixtures/solves.json");
    let read: serde_json::Value = serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap();
    let recorded: Vec<Vec<(String, f64)>> = read["solves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|solve| {
            let turns = solve["solve"].as_array().unwrap().iter();
            let turns = turns.map(|turn| (turn["move"].as_str().unwrap().to_owned(), turn["t"].as_f64().unwrap()));
            turns.filter(|(turn, _)| cube_solves::solve::TURNS.contains(&turn.as_str())).collect()
        })
        .collect();
    let mut seed = 77u64;
    let mut next = move |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % below
    };
    (0..count)
        .map(|i| {
            let mut sides = ['U', 'R', 'F', 'D', 'L', 'B'];
            (1..6).rev().for_each(|i| sides.swap(i, next(i + 1)));
            let turned = |turn: &str| {
                let side = "URFDLB".find(&turn[..1]).unwrap();
                cube_solves::solve::TURNS.into_iter().find(|one| *one == format!("{}{}", sides[side], &turn[1..])).unwrap()
            };
            let from = &recorded[i % recorded.len()];
            let start = from[0].1;
            let turns: Vec<(&str, f64)> = from.iter().map(|(turn, t)| (turned(turn), t - start + next(3) as f64 * 33.3)).collect();
            let scramble: Vec<&str> = (0..20).map(|_| cube_solves::solve::TURNS[next(18)]).collect();
            let parts = Parts {
                at: NOW + i as i64 * 97 + next(60) as i64,
                ms: turns.last().unwrap().1,
                fps: 30.0,
                how: How::Timer,
                scramble: &scramble.join(" "),
                turns: &turns,
            };
            Solve::new(&parts).unwrap()
        })
        .collect()
}

/// What: how much room solves take, and how long the folder needs. It tests nothing and prints:
/// `cargo test --release -p cube-solves --test shelf measured -- --ignored --nocapture`. [Claude Opus 5.6, 2026-12-25]
#[test]
#[ignore = "measures, and tests nothing"]
fn measured() {
    use std::time::Instant;
    for count in [100, 10_000] {
        let solves = like_real(count);
        let turns = solves.iter().map(Solve::count).sum::<usize>() as f64 / count as f64;
        println!("{count} solves of {turns:.1} turns; as a plain file {} bytes", cube_solves::solve::write(&solves).len());
        for repair in [0.0, 10.0, 40.0, 1000.0] {
            let since = Instant::now();
            let file = backup::encode(&solves, repair);
            let (made, since) = (since.elapsed(), Instant::now());
            assert_eq!(backup::decode(&file).unwrap().solves, solves);
            println!("  backup with {repair} %: {} bytes, made in {made:.1?}, read in {:.1?}", file.len(), since.elapsed());
        }
        let folder = Folder::new(&format!("measured-{count}"));
        let shelf = folder.shelf();
        shelf.import(&solves, NOW).unwrap();
        let size = || all_files(&folder.0.join("database")).iter().map(|file| file.metadata().unwrap().len()).sum::<u64>();
        println!("  database: {} bytes in {} files", size(), all_files(&folder.0.join("database")).len());
        let timed = |what: &str, work: &mut dyn FnMut(i64)| {
            let since = Instant::now();
            (0..10).for_each(&mut *work);
            println!("  {what}: {:.1?} each", since.elapsed() / 10);
        };
        timed("put", &mut |i| shelf.put(&solve(NOW + i)).unwrap());
        timed("open", &mut |_| drop(shelf.open(NOW).unwrap()));
        timed("put and open", &mut |i| {
            shelf.put(&solve(NOW + 50 + i)).unwrap();
            shelf.open(NOW).unwrap();
        });
        println!("  database after that: {} bytes in {} files", size(), all_files(&folder.0.join("database")).len());
        timed("delete one", &mut |i| drop(shelf.delete(&[solves[i as usize].id], NOW).unwrap()));
    }
}
