//! What a cuber has learnt: how well each case is known, and how fast it was done in practice. Kept in a file of its own
//! next to the settings. [Claude Opus 5.6, 2026-12-23]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use cube_teach::{Case, Set};
use serde_json::{Value, json};

use crate::settings::Settings;

/// How well a case is known, as its cuber says
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Known {
    #[default]
    No,
    Learning,
    Yes,
}

impl Known {
    pub const ALL: [Known; 3] = [Known::No, Known::Learning, Known::Yes];

    pub fn key(self) -> &'static str {
        match self {
            Known::No => "no",
            Known::Learning => "learning",
            Known::Yes => "yes",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Known::No => "Not yet",
            Known::Learning => "Learning",
            Known::Yes => "I know it",
        }
    }
}

/// The times kept of each case: the last ones tell how it goes now
const KEPT: usize = 12;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Record {
    pub known: Known,
    /// The last times it was done in practice, seconds, the newest last
    pub times: Vec<f32>,
}

impl Record {
    pub fn mean(&self) -> Option<f32> {
        (!self.times.is_empty()).then(|| self.times.iter().sum::<f32>() / self.times.len() as f32)
    }

    pub fn best(&self) -> Option<f32> {
        self.times.iter().copied().min_by(f32::total_cmp)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    /// By set and case ("pll/t")
    records: BTreeMap<String, Record>,
}

/// What came of reading the file
#[derive(Clone, Debug, PartialEq)]
pub struct Loaded {
    pub progress: Progress,
    /// Whether it may be saved: not over a file that is still there and could not be read
    pub save: bool,
    /// What to tell the user
    pub told: Option<String>,
}

fn key(set: &Set, case: &Case) -> String {
    format!("{}/{}", set.id, case.id)
}

impl Progress {
    /// The file it is kept in, beside the settings'
    pub fn file() -> Option<PathBuf> {
        Some(Settings::file()?.with_file_name("learning.json"))
    }

    pub fn of(&self, set: &Set, case: &Case) -> Record {
        self.records.get(&key(set, case)).cloned().unwrap_or_default()
    }

    pub fn mark(&mut self, set: &Set, case: &Case, known: Known) {
        self.records.entry(key(set, case)).or_default().known = known;
    }

    /// One more time it was done; what was not being learnt yet is from now on
    pub fn timed(&mut self, set: &Set, case: &Case, seconds: f32) {
        let record = self.records.entry(key(set, case)).or_default();
        record.times.push(seconds);
        let extra = record.times.len().saturating_sub(KEPT);
        record.times.drain(..extra);
        record.known = record.known.max(Known::Learning);
    }

    /// How many cases of a set are known
    pub fn known(&self, set: &Set) -> usize {
        set.cases.iter().filter(|case| self.of(set, case).known == Known::Yes).count()
    }

    /// What: how much a case should be practised next to the others, as a weight. Why these: what is being learnt comes
    /// first, then what was never timed or is slower than the set's usual; what is known still comes back at times.
    pub fn weight(&self, set: &Set, case: &Case) -> f32 {
        let record = self.of(set, case);
        let means: Vec<f32> = set.cases.iter().filter_map(|case| self.of(set, case).mean()).collect();
        let usual = means.iter().sum::<f32>() / means.len().max(1) as f32;
        let slow = record.mean().map_or(1.2, |mean| if usual > 0.0 { (mean / usual).clamp(0.5, 3.0) } else { 1.0 });
        slow * match record.known {
            Known::No => 1.0,
            Known::Learning => 3.0,
            Known::Yes => 0.4,
        }
    }

    /// What a file's text holds; None when any part of it is not as `save` writes it
    fn read(text: &str) -> Option<Progress> {
        let value: Value = serde_json::from_str(text).ok()?;
        let record = |value: &Value| {
            let known = value["known"].as_str()?;
            let times: Option<Vec<f32>> = value["times"].as_array()?.iter().map(|time| Some(time.as_f64()? as f32)).collect();
            Some(Record { known: Known::ALL.into_iter().find(|one| one.key() == known)?, times: times? })
        };
        let records: Option<BTreeMap<String, Record>> =
            value["cases"].as_object()?.iter().map(|(key, value)| Some((key.clone(), record(value)?))).collect();
        Some(Progress { records: records? })
    }

    /// What: what a file holds, and what to tell when that is not all it should. A damaged file is put aside under another
    /// name, whole, and a new one is begun. Why not read as far as it goes: the next save would write that over it, and what
    /// was learnt over months would be gone without a word. [Claude Opus 5.6, 2026-12-23]
    pub fn load(file: &Path) -> Loaded {
        let text = match std::fs::read(file) {
            Ok(bytes) => String::from_utf8(bytes).unwrap_or_default(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Loaded { progress: Progress::default(), save: true, told: None },
            Err(e) => {
                let told =
                    format!("Couldn't read {} ({e}). The file hasn't been changed, and new progress won't be saved.", file.display());
                return Loaded { progress: Progress::default(), save: false, told: Some(told) };
            }
        };
        if let Some(progress) = Progress::read(&text) {
            return Loaded { progress, save: true, told: None };
        }
        let aside = (1..).map(|n| file.with_file_name(format!("learning-damaged-{n}.json"))).find(|aside| !aside.exists());
        let aside = aside.expect("a name not taken yet");
        match std::fs::rename(file, &aside) {
            Ok(()) => {
                let told =
                    format!("Your progress file is damaged. It has been kept as {}, and you're starting with a new one.", aside.display());
                Loaded { progress: Progress::default(), save: true, told: Some(told) }
            }
            Err(e) => {
                let told = format!(
                    "{} is damaged and couldn't be renamed ({e}). The file hasn't been changed, and new progress won't be saved.",
                    file.display()
                );
                Loaded { progress: Progress::default(), save: false, told: Some(told) }
            }
        }
    }

    /// What: saved whole beside the file, then put in its place. Why: what was learnt over months must not be lost to a
    /// full disk half way through.
    pub fn save(&self, file: &Path) -> Result<()> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let cases: serde_json::Map<String, Value> =
            self.records.iter().map(|(key, record)| (key.clone(), json!({ "known": record.known.key(), "times": record.times }))).collect();
        let part = file.with_extension("json.part");
        std::fs::write(&part, serde_json::to_string_pretty(&json!({ "cases": cases }))?)
            .with_context(|| format!("writing {}", part.display()))?;
        std::fs::rename(&part, file).with_context(|| format!("writing {}", file.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_teach::set;

    /// Breaks if what was learnt does not come back as it was, or a file that is none stops the program.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn what_was_learnt_comes_back() {
        let file = std::env::temp_dir().join(format!("cubevision-learnt-{}", std::process::id())).join("deep").join("learning.json");
        let pll = set("pll").unwrap();
        let (t, y) = (pll.case("t").unwrap(), pll.case("y").unwrap());
        let mut progress = Progress::default();
        progress.mark(pll, y, Known::Yes);
        (0..20).for_each(|i| progress.timed(pll, t, i as f32 / 4.0));
        progress.save(&file).unwrap();
        progress.save(&file).unwrap();
        let read = Progress::load(&file).progress;
        assert_eq!(read, progress);
        assert_eq!((read.known(pll), read.of(pll, t).known, read.of(pll, t).times.len()), (1, Known::Learning, KEPT));
        assert_eq!((read.of(pll, t).best(), read.of(pll, y).mean()), (Some(2.0), None));
        std::fs::remove_dir_all(file.parent().unwrap().parent().unwrap()).unwrap();
    }

    /// Breaks if a damaged file is lost, by being overwritten or by being taken for whole; if the second one takes the first
    /// one's name; or if a file that cannot be read is written over. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_damaged_file_is_kept_aside_and_told() {
        let dir = std::env::temp_dir().join(format!("cubevision-damaged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("learning.json");
        assert_eq!(Progress::load(&file), Loaded { progress: Progress::default(), save: true, told: None }, "none yet: nothing to tell");
        let damaged = [
            &br#"{"cases": {"pll/t": {"known": "yes", "times": [1.5"#[..],
            br#"{"cases": {"pll/t": {"known": "perhaps", "times": []}}}"#,
            br#"{"cases": {"pll/t": {"known": "yes", "times": ["fast"]}}}"#,
            b"{}",
            b"",
            b"\xff\xfe not text",
        ];
        for (n, damaged) in damaged.iter().enumerate() {
            std::fs::write(&file, damaged).unwrap();
            let loaded = Progress::load(&file);
            let aside = format!("learning-damaged-{}.json", n + 1);
            assert!(loaded.save && loaded.told.is_some_and(|told| told.contains(&aside)), "{n}");
            loaded.progress.save(&file).unwrap();
            assert_eq!(std::fs::read(dir.join(&aside)).unwrap(), *damaged, "{n}: not whole any more");
        }
        // A folder in its place stands for a file that cannot be read
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        let loaded = Progress::load(&file);
        assert!(!loaded.save && loaded.told.is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Breaks if practice stops favouring what is being learnt and what is slow. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn what_is_slow_or_being_learnt_is_practised_more() {
        let pll = set("pll").unwrap();
        let [aa, ab, e, f] = ["aa", "ab", "e", "f"].map(|id| pll.case(id).unwrap());
        let mut progress = Progress::default();
        for (case, time) in [(aa, 1.0), (ab, 3.0), (e, 2.0)] {
            progress.timed(pll, case, time);
        }
        progress.mark(pll, e, Known::Yes);
        let weight = |case| progress.weight(pll, case);
        assert!(weight(ab) > weight(aa) && weight(aa) > weight(f) && weight(f) > weight(e));
    }
}
