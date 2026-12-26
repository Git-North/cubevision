//! How a cube is to be solved, as last chosen: in the fewest moves or with which algorithms, with a teacher or without, and
//! the cube itself where it is no usual one. Kept in a file of its own beside the settings, so that neither is lost with the
//! other. [Claude Opus 5.6, 2026-12-24]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use cube_decode::kind::Kind;
use cube_decode::reading::State;
use cube_solve::algos::Allowed;
use cube_teach::set;
use serde_json::{Value, json};

use crate::settings::Settings;

/// The most free moves that can be asked for: more than any plan has
pub const MOST_FREE: usize = 60;

/// The two ways to solve
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    #[default]
    Fewest,
    Algorithms,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Choices {
    pub method: Method,
    /// Whether every shorter solution is searched for, until the shortest is known to be that
    pub prove: bool,
    pub allowed: Allowed,
    /// The teacher: the next turn on the cube, what the step is for, a word when a turn was wrong
    pub teach: bool,
    /// Whether the live mode shows the solution
    pub shown: bool,
    /// What the cube looks like solved, in the reader's colour numbers; None: the usual one
    pub look: Option<State>,
}

impl Default for Choices {
    /// What a first start has. [Claude Opus 5.6, 2026-12-24]
    fn default() -> Self {
        Choices { method: Method::Fewest, prove: true, allowed: Allowed::default(), teach: true, shown: false, look: None }
    }
}

impl Choices {
    /// The file they are kept in, beside the settings'. [Claude Opus 5.6, 2026-12-24]
    pub fn file() -> Option<PathBuf> {
        Some(Settings::file()?.with_file_name("solving.json"))
    }

    /// The cube they are for. [Claude Opus 5.6, 2026-12-24]
    pub fn kind(&self) -> Kind {
        self.look.as_ref().map_or_else(Kind::default, Kind::painted)
    }

    /// What: those a file holds; what it lacks or holds wrongly is as at a first start. Why a set or case that is not there any
    /// more is left out: the algorithms are brought up to date now and then. [Claude Opus 5.6, 2026-12-24]
    pub fn load(file: &Path) -> Choices {
        let read = std::fs::read_to_string(file).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
        let (base, value) = (Choices::default(), read.unwrap_or_default());
        let words = |key: &str| -> Option<BTreeSet<String>> {
            Some(value[key].as_array()?.iter().filter_map(|word| word.as_str().map(str::to_owned)).collect())
        };
        let known = |case: &String| case.split_once('/').is_some_and(|(id, case)| set(id).is_some_and(|set| set.case(case).is_some()));
        let look = value["look"].as_str().and_then(|text| {
            let colours: Vec<u8> = text.bytes().filter_map(|b| b.checked_sub(b'0').filter(|c| *c < 6)).collect();
            State::try_from(colours).ok()
        });
        Choices {
            method: match value["method"].as_str() {
                Some("algorithms") => Method::Algorithms,
                _ => base.method,
            },
            prove: value["prove"].as_bool().unwrap_or(base.prove),
            allowed: Allowed {
                sets: words("sets").map_or(base.allowed.sets, |sets| sets.into_iter().filter(|id| set(id).is_some()).collect()),
                without: words("without").unwrap_or_default().into_iter().filter(known).collect(),
                free: value["free"].as_u64().map_or(base.allowed.free, |free| (free as usize).min(MOST_FREE)),
                cross: match &value["cross"] {
                    Value::String(any) if any == "any" => None,
                    cross => cross.as_u64().filter(|side| *side < 6).map_or(base.allowed.cross, |side| Some(side as u8)),
                },
            },
            teach: value["teach"].as_bool().unwrap_or(base.teach),
            shown: value["shown"].as_bool().unwrap_or(base.shown),
            look: look.filter(|look| !Kind::painted(look).is_usual()),
        }
    }

    /// Saved whole beside the file, then put in its place. [Claude Opus 5.6, 2026-12-24]
    pub fn save(&self, file: &Path) -> Result<()> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let value = json!({
            "method": match self.method { Method::Fewest => "fewest", Method::Algorithms => "algorithms" },
            "prove": self.prove,
            "sets": self.allowed.sets,
            "without": self.allowed.without,
            "free": self.allowed.free,
            "cross": self.allowed.cross.map_or(json!("any"), |side| json!(side)),
            "teach": self.teach,
            "shown": self.shown,
            "look": self.look.map(|look| look.iter().map(|c| char::from(b'0' + c)).collect::<String>()),
        });
        let part = file.with_extension("json.part");
        std::fs::write(&part, serde_json::to_string_pretty(&value)?).with_context(|| format!("writing {}", part.display()))?;
        std::fs::rename(&part, file).with_context(|| format!("writing {}", file.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a choice is lost between two starts, or a file with something wrong in it stops the program or switches on what
    /// does not exist. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn choices_come_back_as_they_were() {
        let file = std::env::temp_dir().join(format!("cubevision-choices-{}", std::process::id())).join("deep").join("solving.json");
        assert_eq!(Choices::load(&file), Choices::default());
        let mut look = Kind::default().look;
        look[8] = 1;
        let chosen = Choices {
            method: Method::Algorithms,
            prove: false,
            allowed: Allowed { sets: ["pll", "oll"].map(str::to_owned).into(), without: ["pll/t".to_owned()].into(), free: 7, cross: None },
            teach: false,
            shown: true,
            look: Some(look),
        };
        chosen.save(&file).unwrap();
        chosen.save(&file).unwrap();
        assert_eq!(Choices::load(&file), chosen);
        assert_eq!(chosen.kind().counts()[1], 10);
        let wrong = r#"{"method": 3, "sets": ["pll", "none such"], "without": ["pll/t", "pll/none", "t"], "free": 1000, "cross": 9, "look": "012"}"#;
        std::fs::write(&file, wrong).unwrap();
        let read = Choices::load(&file);
        assert_eq!((read.allowed.sets.len(), read.allowed.without.len(), read.allowed.free), (1, 1, MOST_FREE));
        assert_eq!((read.method, read.allowed.cross, read.look), (Method::Fewest, Some(0), None));
        std::fs::remove_dir_all(file.parent().unwrap().parent().unwrap()).unwrap();
    }
}
