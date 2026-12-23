//! The lessons, read from `data/lessons.txt` (its first lines say how it is written). [Claude Opus 5.6, 2026-12-23]

use std::sync::OnceLock;

use crate::sets::{Level, level};

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    /// A cube to watch: made by `setup` from a solved one, then `moves` played
    Show {
        setup: String,
        moves: String,
        words: String,
    },
    /// A set of algorithms to go on to, by its id
    Set(String),
    /// The map these steps draw (see `map`)
    Map {
        steps: Vec<String>,
        words: String,
    },
    /// These moves on a solved cube and on its circles; none: turns to try oneself. [Claude Opus 5.6, 2026-12-23]
    Circles {
        moves: String,
        words: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lesson {
    pub id: String,
    pub title: String,
    pub level: Level,
    pub parts: Vec<Part>,
}

/// The lessons of a text; a line that says nothing known is an error, told with its number
pub fn parse(text: &str) -> Result<Vec<Lesson>, String> {
    let mut lessons: Vec<Lesson> = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#')) {
        let wrong = || format!("line {}: {line}", i + 1);
        let parts = |rest: &str| -> Result<[String; 3], String> {
            let parts: Vec<String> = rest.split('|').map(|part| part.trim().to_owned()).collect();
            parts.try_into().map_err(|_| wrong())
        };
        if let Some(rest) = line.strip_prefix('=') {
            let [id, title, how] = parts(rest)?;
            lessons.push(Lesson { id, title, level: level(&how).ok_or_else(wrong)?, parts: Vec::new() });
            continue;
        }
        let part = if let Some(rest) = line.strip_prefix('@') {
            let [setup, moves, words] = parts(rest)?;
            Part::Show { setup, moves, words }
        } else if let Some(rest) = line.strip_prefix('%') {
            let (steps, words) = rest.split_once('|').ok_or_else(wrong)?;
            Part::Map { steps: steps.split(',').map(|step| step.trim().to_owned()).collect(), words: words.trim().to_owned() }
        } else if let Some(rest) = line.strip_prefix('&') {
            let (moves, words) = rest.split_once('|').ok_or_else(wrong)?;
            Part::Circles { moves: moves.trim().to_owned(), words: words.trim().to_owned() }
        } else if let Some(id) = line.strip_prefix('>') {
            Part::Set(id.trim().to_owned())
        } else {
            Part::Text(line.trim().to_owned())
        };
        lessons.last_mut().ok_or_else(wrong)?.parts.push(part);
    }
    Ok(lessons)
}

/// The chapters on the cube as a graph
pub fn chapters() -> &'static [Lesson] {
    static CHAPTERS: OnceLock<Vec<Lesson>> = OnceLock::new();
    CHAPTERS.get_or_init(|| parse(include_str!("../data/map.txt")).expect("the chapters' file, tested"))
}

/// The lessons that come with the program
pub fn lessons() -> &'static [Lesson] {
    static LESSONS: OnceLock<Vec<Lesson>> = OnceLock::new();
    LESSONS.get_or_init(|| parse(include_str!("../data/lessons.txt")).expect("the lessons' file, tested"))
}
