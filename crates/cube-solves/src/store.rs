//! The database, Stoolap's, and everything that is said to it. Why one small module: Stoolap is young, and another database can
//! take its place by giving these four functions. [Claude Opus 5.6, 2026-12-25]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use stoolap::Database;

use crate::solve::{How, Solve};

/// How the columns below are written. A later one would be told apart by it
const FORMAT: i64 = 1;

const TABLE: &str = "CREATE TABLE IF NOT EXISTS solves (id INTEGER PRIMARY KEY, format INTEGER NOT NULL, finished INTEGER NOT NULL, \
    ms INTEGER NOT NULL, rate INTEGER NOT NULL, how TEXT NOT NULL, scramble TEXT NOT NULL, turns TEXT NOT NULL, frames TEXT NOT NULL)";

pub struct Store(Database);

/// The database is of a later cubevision: not damaged, and not to be touched
#[derive(Debug)]
pub struct Newer(i64);

impl std::fmt::Display for Newer {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "a newer cubevision saved these solves (format {}). Update cubevision to use them", self.0)
    }
}

impl std::error::Error for Newer {}

/// What: `work`, with a panic in it as an error. Why: a damaged database is told to the user, whichever way the engine finds out.
/// [Claude Opus 5.6, 2026-12-25]
fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err(anyhow!("the database stopped inside its own code")))
}

impl Store {
    /// What: the database in this folder, a new one where there is none. `sync_mode=full`: a solve told as saved is on the disk.
    /// [Claude Opus 5.6, 2026-12-25]
    pub fn open(folder: &Path) -> Result<Store> {
        let path = folder.to_str().context("the folder's name isn't readable text")?;
        // It reads the rest of the name as its settings, and would open another folder
        ensure!(!path.contains('?'), "the database can't be kept in a folder with a question mark in its name");
        guarded(|| {
            let database = Database::open(&format!("file://{path}?sync_mode=full"))?;
            database.execute(TABLE, ())?;
            Ok(Store(database))
        })
    }

    /// Every solve, the oldest first. One row that cannot be is an error for all: the file is damaged. [Claude Opus 5.6, 2026-12-25]
    pub fn all(&self) -> Result<Vec<Solve>> {
        guarded(|| {
            let sql = "SELECT id, format, finished, ms, rate, how, scramble, turns, frames FROM solves ORDER BY finished, id";
            let mut out = Vec::new();
            for row in self.0.query(sql, ())? {
                let row = row?;
                let format: i64 = row.get(1)?;
                if format > FORMAT {
                    return Err(Newer(format).into());
                }
                ensure!(format == FORMAT, "a row of no known format");
                let solve = Solve {
                    id: u64::try_from(row.get::<i64>(0)?)?,
                    at: row.get(2)?,
                    ms: u32::try_from(row.get::<i64>(3)?)?,
                    rate: u32::try_from(row.get::<i64>(4)?)?,
                    how: How::of(&row.get::<String>(5)?).context("a solve read from nowhere known")?,
                    scramble: row.get(6)?,
                    turns: row.get(7)?,
                    frames: row.get(8)?,
                };
                solve.check()?;
                out.push(solve);
            }
            Ok(out)
        })
    }

    /// All of these, or none when it fails. [Claude Opus 5.6, 2026-12-25]
    pub fn add(&self, solves: &[Solve]) -> Result<()> {
        guarded(|| {
            let mut all = self.0.begin()?;
            for solve in solves {
                let row = (
                    solve.id as i64,
                    FORMAT,
                    solve.at,
                    i64::from(solve.ms),
                    i64::from(solve.rate),
                    solve.how.key(),
                    solve.scramble.as_str(),
                    solve.turns.as_str(),
                    solve.frames.as_str(),
                );
                all.execute("INSERT INTO solves VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)", row)?;
            }
            Ok(all.commit()?)
        })
    }

    /// Closed, with its files let go of. [Claude Opus 5.6, 2026-12-25]
    pub fn close(self) -> Result<()> {
        guarded(|| Ok(self.0.close()?))
    }
}
