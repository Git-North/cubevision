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

    /// What a file holds; nothing learnt when there is none, or it cannot be read
    pub fn load(file: &Path) -> Progress {
        let read = std::fs::read_to_string(file).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
        let cases = read.as_ref().and_then(|value| value["cases"].as_object());
        let record = |value: &Value| Record {
            known: Known::ALL.into_iter().find(|known| Some(known.key()) == value["known"].as_str()).unwrap_or_default(),
            times: value["times"].as_array().into_iter().flatten().filter_map(Value::as_f64).map(|time| time as f32).collect(),
        };
        Progress { records: cases.into_iter().flatten().map(|(key, value)| (key.clone(), record(value))).collect() }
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
        let read = Progress::load(&file);
        assert_eq!(read, progress);
        assert_eq!((read.known(pll), read.of(pll, t).known, read.of(pll, t).times.len()), (1, Known::Learning, KEPT));
        assert_eq!((read.of(pll, t).best(), read.of(pll, y).mean()), (Some(2.0), None));
        std::fs::write(&file, "[1, 2").unwrap();
        assert_eq!(Progress::load(&file), Progress::default());
        std::fs::remove_dir_all(file.parent().unwrap().parent().unwrap()).unwrap();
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
