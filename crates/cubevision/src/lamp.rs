//! "Learn my colours": the six sides of a solved cube held to the camera one after the other, from which the light they are
//! seen in is learnt (`cube_infer::light`), and kept in a file of its own beside the settings.
//!
//! Why the sides are asked for by name: under a warm lamp the reader takes orange for red, so it can't be asked which side
//! it sees. [Claude Opus 5.6, 2026-12-26]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use cube_infer::light::{Light, Sample, learn, score, share};
use cube_infer::output::Reader;
use eframe::egui;
use serde_json::{Value, json};

use crate::colours::COLOURS;
use crate::settings::Settings;
use crate::theme;

/// The sides in the order they are asked for, by the reader's numbers: the next one is a quarter turn away
const SIDES: [u8; 6] = [0, 2, 1, 5, 4, 3];
/// Pictures taken of a side, and the frames between two: a hand never holds quite still, and that is wanted
const EACH: usize = 2;
const APART: usize = 6;
/// Below this the colours are still not read well, whatever was tried
const CLEAR: f64 = 0.4;

/// The file the light is kept in, beside the settings'. [Claude Opus 5.6, 2026-12-26]
pub fn file() -> Option<PathBuf> {
    Some(Settings::file()?.with_file_name("light.json"))
}

/// The light a file holds; none where there is none, or none that can be. [Claude Opus 5.6, 2026-12-26]
pub fn load(file: Option<&Path>) -> Light {
    let read = file.and_then(|file| std::fs::read_to_string(file).ok()).and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let gain = |value: &Value, i: usize| value["gains"][i].as_f64().map(|gain| gain as f32);
    read.and_then(|value| Light::new([gain(&value, 0)?, gain(&value, 1)?, gain(&value, 2)?])).unwrap_or_default()
}

/// The light kept for the next start; none takes the file away. [Claude Opus 5.6, 2026-12-26]
fn keep(file: &Path, light: &Light) -> Result<()> {
    if light.is_none() {
        return match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e).with_context(|| format!("deleting {}", file.display())),
            _ => Ok(()),
        };
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(file, serde_json::to_string_pretty(&json!({ "gains": light.gains }))?)
        .with_context(|| format!("writing {}", file.display()))
}

/// What the window asks for
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    Begin,
    /// The side asked for is before the camera
    Take,
    /// The side before once more
    Back,
    Leave,
    /// The light learnt is no longer taken out
    Forget,
}

/// How it ended: how surely the sides were read before and after, 0 to 1
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    Better(f64, f64),
    /// Read well as it was: nothing changed
    Fine(f64),
    /// Not read well either way
    Unclear,
}

/// Where it is, for the window
#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    /// The side asked for, how many were taken, whether pictures of it are being taken
    Side {
        side: u8,
        taken: usize,
        taking: bool,
    },
    Learning(f32),
    Over(Outcome),
}

/// The light taken out of every crop, and the lesson while there is one
#[derive(Default)]
pub struct Lamp {
    pub light: Light,
    /// What the file did not take, to be told once. [Claude Opus 5.6, 2026-12-26]
    pub note: Option<String>,
    file: Option<PathBuf>,
    lesson: Option<Lesson>,
}

#[derive(Default)]
struct Lesson {
    samples: Vec<Sample>,
    taking: bool,
    /// Frames to let pass before the next picture
    wait: usize,
    outcome: Option<Outcome>,
}

impl Lesson {
    fn stage(&self) -> Stage {
        let taken = self.samples.len() / EACH;
        match (self.outcome, SIDES.get(taken)) {
            (Some(outcome), _) => Stage::Over(outcome),
            (None, Some(&side)) => Stage::Side { side, taken, taking: self.taking },
            (None, None) => Stage::Learning(0.0),
        }
    }

    /// One frame of the camera: its crop, None where no cube is in sight. [Claude Opus 5.6, 2026-12-26]
    fn see(&mut self, crop: Option<Vec<u8>>) {
        self.wait = self.wait.saturating_sub(1);
        let Stage::Side { side, taken, taking: true } = self.stage() else { return };
        let (0, Some(crop)) = (self.wait, crop) else { return };
        self.samples.push(Sample { side, crop });
        self.wait = APART;
        self.taking = self.samples.len() / EACH == taken;
    }

    fn ask(&mut self, ask: Ask) {
        match ask {
            Ask::Take => self.taking = true,
            Ask::Back => {
                // The side under way is dropped, or the one before if none is
                let whole = self.samples.len().div_ceil(EACH);
                self.samples.truncate(whole.saturating_sub(1) * EACH);
                self.taking = false;
            }
            _ => {}
        }
    }
}

impl Lamp {
    pub fn new(file: Option<PathBuf>) -> Lamp {
        Lamp { light: load(file.as_deref()), note: None, file, lesson: None }
    }

    /// What: this light from now on, and kept for the next start. Why a file that can't be written is only told: it stopped the
    /// camera and the whole live mode, though the light works without it. [Claude Opus 5.6, 2026-12-26]
    fn change(&mut self, light: Light) {
        self.light = light;
        if let Some(Err(e)) = self.file.as_deref().map(|file| keep(file, &light)) {
            self.note = Some(format!("Your colours are only changed until you quit: {e:#}"));
        }
    }

    /// What the window asked for since the last frame. [Claude Opus 5.6, 2026-12-26]
    pub fn heed(&mut self, asked: &Mutex<Vec<Ask>>) {
        for ask in std::mem::take(&mut *asked.lock().unwrap()) {
            match ask {
                Ask::Begin => self.lesson = Some(Lesson::default()),
                Ask::Leave => self.lesson = None,
                Ask::Forget => self.change(Light::default()),
                other => self.lesson.iter_mut().for_each(|lesson| lesson.ask(other)),
            }
        }
    }

    pub fn teaching(&self) -> bool {
        self.lesson.is_some()
    }

    /// What: one frame of a lesson. After the sixth side the light is learnt, which takes a second or two on a GPU and about ten on
    /// a processor. `told` hears where it is. [Claude Opus 5.6, 2026-12-26]
    pub fn see(&mut self, crop: Option<Vec<u8>>, reader: &mut dyn Reader, mut told: impl FnMut(Stage)) -> Result<()> {
        let Some(lesson) = &mut self.lesson else { return Ok(()) };
        lesson.see(crop);
        let mut learnt = None;
        if lesson.stage() == Stage::Learning(0.0) {
            told(Stage::Learning(0.0));
            let samples: Vec<&Sample> = lesson.samples.iter().collect();
            let light = learn(reader, &samples, |share| told(Stage::Learning(share)))?;
            let before = share(score(reader, &samples, &Light::default())?);
            let after = share(score(reader, &samples, &light)?);
            lesson.outcome = Some(match (light.is_none(), after >= CLEAR) {
                (_, false) => Outcome::Unclear,
                (true, true) => Outcome::Fine(after),
                (false, true) => Outcome::Better(before, after),
            });
            // Unclear: a light that makes no sense of the colours is not kept, and one learnt before stays
            learnt = (after >= CLEAR).then_some(light);
        }
        told(lesson.stage());
        if let Some(light) = learnt {
            self.change(light);
        }
        Ok(())
    }
}

/// What: the lesson as it stands, drawn; what was asked for by a click. `sees`: whether a cube is in sight. Why apart from the
/// live screen: it is tried without one. [Claude Opus 5.6, 2026-12-26]
pub fn panel(ui: &mut egui::Ui, stage: &Stage, sees: bool) -> Option<Ask> {
    let mut asked = None;
    let mut click = |ui: &mut egui::Ui, text: &str, ask: Ask| {
        if ui.button(text).clicked() {
            asked = Some(ask);
        }
    };
    match stage {
        Stage::Side { side, taken, taking } => {
            let colour = COLOURS[*side as usize];
            let middle = theme::sticker_colour(*side);
            theme::banner(ui, middle, &format!("Hold the {colour} side to the camera"), |ui| {
                let words = match (sees, taking) {
                    (false, _) => "The camera can't see a cube yet.",
                    (true, true) => "Hold it there…",
                    (true, false) => "Your cube has to be solved. Hold this side flat to the camera, then press Space.",
                };
                ui.add(egui::Label::new(words).wrap());
            });
            ui.label(theme::muted(format!("Side {} of 6", taken + 1)));
            ui.horizontal(|ui| {
                click(ui, "This is it", Ask::Take);
                if *taken > 0 {
                    click(ui, "One side back", Ask::Back);
                }
                click(ui, "Cancel", Ask::Leave);
            });
        }
        Stage::Learning(share) => {
            ui.label(theme::strong("Learning your colours…", 18.0));
            ui.add(egui::ProgressBar::new(*share).desired_height(6.0));
        }
        Stage::Over(outcome) => {
            let percent = |sure: &f64| format!("{:.0} %", sure * 100.0);
            let (colour, headline, words) = match outcome {
                Outcome::Better(before, after) => (
                    theme::GOOD,
                    "Your colours are learnt",
                    format!(
                        "The six sides were read {} surely before, and {} now. Learn them again if your light changes.",
                        percent(before),
                        percent(after)
                    ),
                ),
                Outcome::Fine(sure) => (
                    theme::GOOD,
                    "Your colours are read well already",
                    format!("All six sides are read {} surely, so nothing was changed.", percent(sure)),
                ),
                Outcome::Unclear => (
                    theme::WARNING,
                    "The colours still aren't clear",
                    "Nothing was changed. Try again with more light on the cube, and make sure each side was the one asked for.".to_owned(),
                ),
            };
            theme::banner(ui, colour, headline, |ui| ui.add(egui::Label::new(words).wrap()));
            ui.horizontal(|ui| {
                click(ui, "Done", Ask::Leave);
                click(ui, "Learn again", Ask::Begin);
            });
        }
    }
    asked
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_infer::output::ReaderOutput;

    /// A reader that knows a side by its picture's one shade, and reads it only when blue is made up for
    struct Lit {
        /// The least gain of blue it reads with
        needs: u8,
    }

    impl Reader for Lit {
        fn size(&self) -> usize {
            1
        }
        fn ordered(&self) -> bool {
            true
        }
        fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
            Ok(crops
                .iter()
                .map(|crop| {
                    let sure = if crop[2] >= self.needs { 0.95 } else { 0.05 };
                    ReaderOutput { present: [sure; 6], stickers: vec![sure; 6 * 9 * 7], turning: 0.0, orientation: None }
                })
                .collect())
        }
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cubevision-lamp-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Six sides shown one by one, and how it ended
    fn taught(lamp: &mut Lamp, reader: &mut Lit) -> Outcome {
        let asked = Mutex::new(vec![Ask::Begin]);
        let mut last = Stage::Learning(0.0);
        let mut sides = Vec::new();
        for _ in 0..400 {
            lamp.heed(&asked);
            lamp.see(Some(vec![100, 100, 100, 255]), reader, |stage| last = stage).unwrap();
            match &last {
                Stage::Over(outcome) => {
                    assert_eq!(sides, SIDES, "each side is asked for once");
                    return *outcome;
                }
                Stage::Side { side, taking: false, .. } => {
                    if sides.last() != Some(side) {
                        sides.push(*side);
                    }
                    asked.lock().unwrap().push(Ask::Take);
                }
                _ => {}
            }
        }
        panic!("it never ended: {last:?}");
    }

    /// Breaks if a light is not learnt from six sides, not kept for the next start, or stays after it is to be forgotten.
    #[test]
    fn a_light_is_learnt_kept_and_forgotten() {
        let dir = folder("kept");
        let file = dir.join("light.json");
        let mut lamp = Lamp::new(Some(file.clone()));
        assert!(lamp.light.is_none() && !lamp.teaching());
        let outcome = taught(&mut lamp, &mut Lit { needs: 130 });
        assert!(matches!(outcome, Outcome::Better(before, after) if before < 0.1 && after > 0.8), "{outcome:?}");
        assert!(lamp.light.gains[2] > 1.25, "{:?}", lamp.light);
        assert_eq!(Lamp::new(Some(file.clone())).light, lamp.light);
        lamp.heed(&Mutex::new(vec![Ask::Leave, Ask::Forget]));
        assert!(lamp.light.is_none() && !lamp.teaching() && !file.exists());
        // Forgotten twice is no error
        lamp.heed(&Mutex::new(vec![Ask::Forget]));
        assert_eq!(lamp.note, None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Breaks if a file that can't be written ends the lesson, and with it live mode, or is not told. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_light_that_cannot_be_kept_still_counts() {
        let dir = folder("full");
        std::fs::create_dir_all(&dir).unwrap();
        // A file where the folder should be
        std::fs::write(dir.join("no-folder"), "").unwrap();
        let mut lamp = Lamp::new(Some(dir.join("no-folder").join("light.json")));
        assert!(matches!(taught(&mut lamp, &mut Lit { needs: 130 }), Outcome::Better(..)));
        assert!(lamp.light.gains[2] > 1.25, "{:?}", lamp.light);
        assert!(lamp.note.take().is_some_and(|note| note.contains("until you quit")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Breaks if a side read perfectly is told as more than all of it. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn nothing_is_read_more_than_surely() {
        assert!(share(1.01f64.ln()) <= 1.0 && share(0.01f64.ln()) < 1e-9);
        assert!((share(0.51f64.ln()) - 0.5).abs() < 1e-9);
    }

    /// Breaks if colours read well are changed, or a light is kept that did not make them clear.
    #[test]
    fn nothing_is_changed_without_a_gain() {
        let mut lamp = Lamp::default();
        assert!(matches!(taught(&mut lamp, &mut Lit { needs: 0 }), Outcome::Fine(sure) if sure > 0.8));
        assert!(lamp.light.is_none());
        lamp.light = Light::new([1.0, 1.0, 1.5]).unwrap();
        assert_eq!(taught(&mut lamp, &mut Lit { needs: 255 }), Outcome::Unclear);
        assert_eq!(lamp.light.gains, [1.0, 1.0, 1.5], "the one before stays");
    }

    /// Breaks if a side can't be taken again, or a frame without the cube counts as one.
    #[test]
    fn a_side_is_taken_again() {
        let mut lesson = Lesson::default();
        let shown = |lesson: &mut Lesson, n: usize| (0..n).for_each(|_| lesson.see(Some(vec![0; 4])));
        shown(&mut lesson, 20);
        assert_eq!(lesson.stage(), Stage::Side { side: 0, taken: 0, taking: false }, "nothing is taken unasked");
        lesson.ask(Ask::Take);
        (0..20).for_each(|_| lesson.see(None));
        assert_eq!(lesson.stage(), Stage::Side { side: 0, taken: 0, taking: true });
        shown(&mut lesson, 20);
        assert_eq!(lesson.stage(), Stage::Side { side: 2, taken: 1, taking: false });
        lesson.ask(Ask::Back);
        assert_eq!(lesson.stage(), Stage::Side { side: 0, taken: 0, taking: false });
        lesson.ask(Ask::Back);
        assert!(lesson.samples.is_empty());
    }

    /// Breaks if a damaged file, or gains no lamp needs, change the picture.
    #[test]
    fn a_file_that_makes_no_sense_is_no_light() {
        let dir = folder("broken");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("light.json");
        for text in ["", "{", "{}", r#"{"gains":[1,2]}"#, r#"{"gains":[0,1,1]}"#, r#"{"gains":[1,1,900]}"#, r#"{"gains":["a",1,1]}"#] {
            std::fs::write(&file, text).unwrap();
            assert!(load(Some(&file)).is_none(), "{text}");
        }
        std::fs::write(&file, r#"{"gains":[0.8,0.9,2.0]}"#).unwrap();
        assert_eq!(load(Some(&file)).gains, [0.8, 0.9, 2.0]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
