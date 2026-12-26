//! The screen of the saved solves: the list with its best and average, one solve looked at, taking them away in a plain file and
//! bringing them back, deleting, and how they are saved. [Claude Opus 5.6, 2026-12-25]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cube_solves::{How, Kept, Newest, Shelf, Solve};
use eframe::egui;

use crate::app::Job;
use crate::cubes::Look;
use crate::progress_view::ProgressView;
use crate::replay_window::ReplayScreen;
use crate::saving::time;
use crate::settings::Settings;
use crate::stats::averages;
use crate::theme;
use crate::window::{Next, Screen};

/// The colour of this screen
pub const SOLVES: egui::Color32 = theme::YELLOW;

/// Where the list's columns begin, as shares of its width
const COLUMNS: [(&str, f32); 5] = [("Finished", 0.0), ("Time", 0.35), ("Turns", 0.53), ("Turns/s", 0.67), ("Read from", 0.83)];
/// The share of repair data the slider goes to; more can be typed
const SLIDER: f64 = 40.0;

/// What: how solves are saved, as the settings' file has it. Why shared with the first screen: that one writes the whole file when
/// a mode is left, and would put back what this screen changed. [Claude Opus 5.6, 2026-12-25]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saving {
    pub save: bool,
    /// Percent
    pub repair: f64,
}

/// What the list's thread brings back: what the folder holds, and a word on what was done
struct News {
    kept: Kept,
    newest: Option<Newest>,
    note: Option<String>,
}

/// What is asked before it is done
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    One(u64),
    All,
}

pub struct SolvesScreen {
    folder: Option<PathBuf>,
    /// The settings' file; None: nothing is kept (a test)
    file: Option<PathBuf>,
    saving: Arc<Mutex<Saving>>,
    unwritten: bool,
    /// The share of repair data as typed
    typed: String,
    job: Job<News>,
    /// The newest first
    solves: Vec<Solve>,
    newest: Option<Newest>,
    told: Vec<String>,
    failed: Option<String>,
    note: Option<String>,
    chosen: Option<u64>,
    ask: Option<Ask>,
    /// The chart and the steps in place of the list. [Claude Opus 5.6, 2026-12-26]
    progress: ProgressView,
    charted: bool,
    /// A solve looked at again, over this screen
    replay: Option<ReplayScreen>,
    look: Arc<Look>,
}

/// What: the share of repair data a text says; None when it says none. Any number that is not below 0, with a comma too and with
/// or without its percent sign. [Claude Opus 5.6, 2026-12-25]
fn share_of(text: &str) -> Option<f64> {
    let number = text.trim().trim_end_matches('%').trim_end().replace(',', ".");
    // Rust also reads "inf" and "nan"
    number.parse::<f64>().ok().filter(|share| share.is_finite() && *share >= 0.0)
}

/// A share without zeros after its point
fn share(percent: f64) -> String {
    format!("{}", (percent * 100.0).round() / 100.0)
}

fn size(bytes: u64) -> String {
    if bytes < 1 << 20 { format!("{} KB", bytes.div_ceil(1024)) } else { format!("{:.1} MB", bytes as f64 / f64::from(1 << 20)) }
}

/// A moment on the user's own clock
pub(crate) fn moment(at: i64) -> String {
    let there = chrono::DateTime::from_timestamp(at, 0);
    there.map_or_else(|| "?".to_owned(), |at| at.with_timezone(&chrono::Local).format("%-d %b %Y, %H:%M").to_string())
}

fn count(count: usize) -> String {
    format!("{count} {}", if count == 1 { "solve" } else { "solves" })
}

fn from(how: How) -> &'static str {
    match how {
        How::Live => "Camera",
        How::Timer => "Timer",
        How::Video => "Video",
    }
}

fn speed(solve: &Solve) -> String {
    solve.speed().map_or_else(String::new, |speed| format!("{speed:.1}"))
}

/// What a file brought in, in words. [Claude Opus 5.6, 2026-12-25]
fn imported(new: usize, all: usize, unread: &[usize]) -> String {
    let mut words = format!("{} imported.", count(new));
    if all > new {
        words += &format!(" {} already here.", if all - new == 1 { "1 was".to_owned() } else { format!("{} were", all - new) });
    }
    if !unread.is_empty() {
        let lines: Vec<String> = unread.iter().take(5).map(usize::to_string).collect();
        let more = if unread.len() > 5 { format!(" and {} more", unread.len() - 5) } else { String::new() };
        words += &format!(" Couldn't read line {}{more}.", lines.join(", "));
    }
    words
}

impl SolvesScreen {
    pub fn new(folder: Option<PathBuf>, file: Option<PathBuf>, saving: Arc<Mutex<Saving>>, look: Arc<Look>, ctx: &egui::Context) -> Self {
        let repair = saving.lock().unwrap().repair;
        let mut screen = SolvesScreen {
            typed: share(repair),
            folder,
            file,
            saving,
            unwritten: false,
            job: Job::Idle,
            solves: Vec::new(),
            newest: None,
            told: Vec::new(),
            failed: None,
            note: None,
            chosen: None,
            ask: None,
            progress: ProgressView::default(),
            charted: false,
            replay: None,
            look,
        };
        screen.run(ctx, |shelf| Ok((shelf.open(cube_solves::solve::now())?, None)));
        screen
    }

    fn saving(&self) -> Saving {
        *self.saving.lock().unwrap()
    }

    /// Something done with the folder in a thread of its own. [Claude Opus 5.6, 2026-12-25]
    fn run(&mut self, ctx: &egui::Context, work: impl FnOnce(&Shelf) -> anyhow::Result<(Kept, Option<String>)> + Send + 'static) {
        let Some(folder) = self.folder.clone() else {
            self.failed =
                Some("This computer names no folder for a program's data. Set CUBEVISION_SOLVES to the folder you want.".to_owned());
            return;
        };
        (self.failed, self.note, self.ask) = (None, None, None);
        let shelf = Shelf::new(folder, self.saving().repair);
        self.job = Job::start(ctx, move || {
            let (kept, note) = work(&shelf).map_err(|e| format!("{e:#}"))?;
            Ok(News { kept, newest: shelf.newest(), note })
        });
    }

    fn take(&mut self) {
        match self.job.take() {
            Some(Ok(news)) => {
                self.solves = news.kept.solves;
                self.solves.reverse();
                self.told.extend(news.kept.told);
                (self.newest, self.note) = (news.newest, news.note);
                self.chosen = self.chosen.filter(|id| self.solves.iter().any(|solve| solve.id == *id));
            }
            Some(Err(e)) => self.failed = Some(e),
            None => {}
        }
    }

    fn write(&mut self) {
        let Some(file) = self.file.as_ref().filter(|_| self.unwritten) else { return };
        let Saving { save, repair } = self.saving();
        if let Err(e) = (Settings { save_solves: save, repair, ..Settings::load(file) }).save(file) {
            self.failed = Some(format!("Your choice couldn't be saved: {e:#}"));
        }
        self.unwritten = false;
    }

    /// The numbers over the list
    fn sums(&self, ui: &mut egui::Ui) {
        let all = self.solves.iter().map(Solve::seconds);
        let (best, sum) = (all.clone().min_by(f64::total_cmp), all.sum::<f64>());
        let Some(best) = best else { return };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let numbers =
                [("Best", time(best)), ("Average", time(sum / self.solves.len() as f64)), ("Solves", self.solves.len().to_string())];
            for (name, number) in numbers {
                ui.label(theme::muted(name));
                ui.label(theme::strong(number, 22.0));
                ui.add_space(14.0);
            }
        });
    }

    /// The averages of the newest five and twelve, and the best there were; which of the two views is shown. [Claude Opus 5.6, 2026-12-26]
    fn averages(&mut self, ui: &mut egui::Ui) {
        let times: Vec<f64> = self.solves.iter().map(Solve::seconds).collect();
        ui.horizontal(|ui| {
            for n in [5, 12] {
                let Some((now, best)) = averages(&times, n) else { continue };
                ui.label(theme::muted(format!("Average of {n}")));
                ui.label(theme::strong(time(now), 15.0));
                ui.label(theme::muted(format!("best {}", time(best))));
                ui.add_space(10.0);
            }
        });
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.charted, false, "List");
            ui.selectable_value(&mut self.charted, true, "Progress");
        });
    }

    /// What: the list, of which only the lines in sight are drawn. The arrow keys go through it too. [Claude Opus 5.6, 2026-12-25]
    fn list(&mut self, ui: &mut egui::Ui) {
        let width = ui.available_width() - 14.0;
        let (head, _) = ui.allocate_exact_size(egui::vec2(width, 20.0), egui::Sense::hover());
        let font = |size| egui::FontId::new(size, theme::medium());
        let put = |ui: &egui::Ui, rect: egui::Rect, words: [&str; 5], size: f32, colour: egui::Color32| {
            for ((_, from), words) in COLUMNS.iter().zip(words) {
                let at = egui::pos2(rect.left() + 10.0 + (rect.width() - 10.0) * from, rect.center().y);
                ui.painter().text(at, egui::Align2::LEFT_CENTER, words, font(size), colour);
            }
        };
        put(ui, head, COLUMNS.map(|(name, _)| name), 12.5, theme::MUTED);
        let at = self.solves.iter().position(|solve| Some(solve.id) == self.chosen);
        let (up, down) = ui.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown)));
        // Not while a number is typed
        let step = (up || down) && ui.memory(|memory| memory.focused().is_none());
        let goes = step.then(|| at.map_or(0, |at| if up { at.saturating_sub(1) } else { (at + 1).min(self.solves.len() - 1) }));
        const LINE: f32 = 30.0;
        let mut area = egui::ScrollArea::vertical().auto_shrink([false, false]);
        if let Some(to) = goes {
            self.chosen = self.solves.get(to).map(|solve| solve.id);
            // In the middle, where there is a line before and after it
            let line = LINE + ui.spacing().item_spacing.y;
            area = area.vertical_scroll_offset((to as f32 * line - ui.available_height() / 2.0).max(0.0));
        }
        area.show_rows(ui, LINE, self.solves.len(), |ui, rows| {
            for solve in &self.solves[rows] {
                let (rect, line) = ui.allocate_exact_size(egui::vec2(width, LINE), egui::Sense::click());
                let chosen = Some(solve.id) == self.chosen;
                if chosen || line.hovered() {
                    ui.painter().rect_filled(rect, 7.0, if chosen { theme::RAISED } else { theme::PANEL });
                }
                let words = [moment(solve.at), time(solve.seconds()), solve.count().to_string(), speed(solve), from(solve.how).to_owned()];
                put(ui, rect, words.each_ref().map(String::as_str), 14.0, theme::TEXT);
                line.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, chosen, words.join(", ")));
                if line.clicked() {
                    self.chosen = Some(solve.id);
                    self.ask = None;
                }
            }
        });
    }

    /// The solve chosen, and the way to delete it. [Claude Opus 5.6, 2026-12-25]
    fn one(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(solve) = self.solves.iter().find(|solve| Some(solve.id) == self.chosen).cloned() else { return };
        theme::card(ui, Some(SOLVES), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::strong(time(solve.seconds()), 26.0));
            let words = |text: String| egui::Label::new(egui::RichText::new(text).color(theme::TEXT)).wrap();
            ui.label(theme::muted("Scramble"));
            let scramble = solve.scramble();
            // Live, a cube may come mixed already
            ui.add(words(if scramble.is_empty() { "It was mixed before the camera saw it.".to_owned() } else { scramble }));
            ui.label(theme::muted(format!("Solution, {} turns", solve.count())));
            ui.add(words(solve.solution()));
            if self.ask == Some(Ask::One(solve.id)) {
                ui.add(
                    egui::Label::new(theme::muted("Delete this solve? It's taken out of the backups too, and can't be brought back."))
                        .wrap(),
                );
                ui.horizontal(|ui| {
                    if theme::primary(ui, !self.job.running(), "Delete it", theme::RED).clicked() {
                        self.run(ctx, move |shelf| Ok((shelf.delete(&[solve.id], cube_solves::solve::now())?, None)));
                    }
                    if ui.button("Keep it").clicked() {
                        self.ask = None;
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    if theme::primary(ui, true, "Replay", SOLVES).clicked() {
                        self.replay = Some(ReplayScreen::new(crate::stats::shown(&solve), self.look.clone(), ctx));
                    }
                    if ui.button("Delete").clicked() {
                        self.ask = Some(Ask::One(solve.id));
                    }
                });
            }
        });
    }

    /// Whether solves are saved, and the repair data of the backups. [Claude Opus 5.6, 2026-12-25]
    fn settings(&mut self, ui: &mut egui::Ui) {
        let before = self.saving();
        let mut saving = before;
        theme::card(ui, None, |ui| {
            ui.set_width(ui.available_width());
            ui.checkbox(&mut saving.save, "Save finished solves");
            if let Some(folder) = &self.folder {
                ui.add(egui::Label::new(theme::faint(format!("They stay on this computer, in {}", folder.display()))).wrap());
            }
            ui.add_space(4.0);
            ui.label(theme::muted("Repair data in backups"));
            ui.horizontal(|ui| {
                ui.spacing_mut().slider_width = (ui.available_width() - 130.0).max(80.0);
                // A copy of its own, and whole numbers only once it is moved: the slider pulls a larger number typed back to its
                // end, and steps of its own made 0 of a typed 0.1
                let mut slid = saving.repair.min(SLIDER);
                if ui.add(egui::Slider::new(&mut slid, 0.0..=SLIDER).show_value(false)).changed() {
                    saving.repair = slid.round();
                    self.typed = share(saving.repair);
                }
                if ui.add(theme::field(&mut self.typed, "").desired_width(60.0)).changed()
                    && let Some(typed) = share_of(&self.typed)
                {
                    saving.repair = typed;
                }
                ui.label(theme::muted("%"));
            });
            if share_of(&self.typed).is_none() {
                let words = format!("Type a number that isn't below 0. Until then it stays at {} %.", share(saving.repair));
                ui.add(egui::Label::new(theme::wrong(words)).wrap());
            }
            let words = "With it, a damaged backup can be repaired. A larger share repairs more damage and makes the backup larger. A change \
                counts from the next backup on.";
            ui.add(egui::Label::new(theme::faint(words)).wrap());
            let Some(newest) = &self.newest else { return };
            let possible = newest.strength.possible(saving.repair);
            if possible < saving.repair {
                let words = format!("The most your solves can have is {} %, so that's what they get.", share(possible.floor()));
                ui.add(egui::Label::new(theme::muted(words)).wrap());
            }
            let can = match newest.strength.bytes {
                0 => "It has no repair data.".to_owned(),
                bytes => format!("It can repair up to {} of damage in one place.", size(bytes as u64)),
            };
            ui.add(egui::Label::new(theme::muted(format!("Newest backup: {}, {}. {can}", newest.day, size(newest.size)))).wrap());
        });
        if saving != before {
            *self.saving.lock().unwrap() = saving;
            self.unwritten = true;
        }
        // Not at every step of the slider
        if !ui.input(|i| i.pointer.any_down()) {
            self.write();
        }
    }

    /// The plain file, out and in, and everything deleted. [Claude Opus 5.6, 2026-12-25]
    fn files(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let dialog = || rfd::FileDialog::new().add_filter("Table (CSV)", &["csv"]);
        ui.add_enabled_ui(!self.job.running(), |ui| {
            ui.horizontal_wrapped(|ui| {
                let some = !self.solves.is_empty();
                let export =
                    ui.add_enabled(some, egui::Button::new("Export")).on_hover_text("Save all solves as a table for a spreadsheet");
                if export.clicked()
                    && let Some(file) = dialog().set_file_name("cubevision solves.csv").save_file()
                {
                    self.export(ctx, file);
                }
                let import = ui.button("Import").on_hover_text("Add the solves of a file exported before");
                if import.clicked()
                    && let Some(file) = dialog().pick_file()
                {
                    self.import(ctx, file);
                }
                if ui.add_enabled(some || self.newest.is_some(), egui::Button::new("Delete all")).clicked() {
                    self.ask = Some(Ask::All);
                }
            });
        });
        if self.ask == Some(Ask::All) {
            let words = "Every solve goes, with all backups and any damaged files that were put aside. They can't be brought back.";
            theme::banner(ui, theme::ERROR, &format!("Delete {}?", count(self.solves.len())), |ui| {
                ui.add(egui::Label::new(theme::noted(words)).wrap());
                ui.horizontal(|ui| {
                    if theme::primary(ui, !self.job.running(), "Delete everything", theme::RED).clicked() {
                        self.run(ctx, |shelf| Ok((shelf.delete_all()?, Some("Everything is deleted.".to_owned()))));
                    }
                    if ui.button("Keep them").clicked() {
                        self.ask = None;
                    }
                });
            });
        }
    }

    fn export(&mut self, ctx: &egui::Context, file: PathBuf) {
        self.run(ctx, move |shelf| {
            let kept = shelf.open(cube_solves::solve::now())?;
            std::fs::write(&file, cube_solves::solve::write(&kept.solves))?;
            let words = format!("{} exported to {}", count(kept.solves.len()), file.display());
            Ok((kept, Some(words)))
        });
    }

    fn import(&mut self, ctx: &egui::Context, file: PathBuf) {
        self.run(ctx, move |shelf| {
            let text = std::fs::read(&file)?;
            let taken = cube_solves::solve::read(&String::from_utf8_lossy(&text))?;
            let before = shelf.open(cube_solves::solve::now())?;
            let kept = shelf.import(&taken.solves, cube_solves::solve::now())?;
            let words = imported(kept.new, taken.solves.len(), &taken.unread);
            Ok((Kept { told: [before.told, kept.told].concat(), ..kept }, Some(words)))
        });
    }

    fn side(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.spacing_mut().item_spacing.y = 8.0;
        self.one(ui, ctx);
        self.settings(ui);
        self.files(ui, ctx);
        if let Some(note) = &self.note {
            ui.add(egui::Label::new(theme::muted(note)).wrap());
        }
        egui::CollapsingHeader::new(theme::muted("Licences")).show(ui, |ui| {
            ui.add(egui::Label::new(theme::muted("Stoolap keeps the solves and reed-solomon-simd makes the repair data.")).wrap());
            for (name, notice) in cube_solves::NOTICES {
                ui.label(theme::strong(name, 14.0));
                ui.add(egui::Label::new(theme::faint(notice)).wrap());
            }
        });
    }
}

impl Screen for SolvesScreen {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        self.take();
        if let Some(replay) = &mut self.replay {
            // Back to the list it was opened from
            if replay.show(ctx) == Next::Home {
                replay.leave();
                self.replay = None;
            }
            return Next::Stay;
        }
        let escape = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        let home = theme::top_bar(ctx, "Solves", SOLVES, |_| ());
        let frame = |left, right| egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left, right, top: 4, bottom: 10 });
        let side = egui::SidePanel::right("one").frame(frame(6, 14)).show_separator_line(false).resizable(false);
        side.exact_width((ctx.screen_rect().width() * 0.36).clamp(340.0, 440.0)).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.side(ui, ctx));
        });
        egui::CentralPanel::default().frame(frame(18, 12)).show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            if let Some(failed) = self.failed.clone() {
                theme::banner(ui, theme::ERROR, "That didn't work", |ui| {
                    ui.add(egui::Label::new(theme::noted(failed)).wrap());
                    if ui.button("Try again").clicked() {
                        self.run(ctx, |shelf| Ok((shelf.open(cube_solves::solve::now())?, None)));
                    }
                });
            }
            if !self.told.is_empty() {
                let ok = theme::banner(ui, theme::WARNING, "About your saved solves", |ui| {
                    for told in &self.told {
                        ui.add(egui::Label::new(theme::noted(told)).wrap());
                    }
                    ui.button("OK").clicked()
                });
                if ok {
                    self.told.clear();
                }
            }
            if self.solves.is_empty() {
                if self.job.running() {
                    ui.spinner();
                } else if self.failed.is_none() {
                    let words = "No solves yet. Solve a cube in front of the camera or open a video of a solve, and it's listed here.";
                    ui.add(egui::Label::new(theme::muted(words)).wrap());
                }
                return;
            }
            self.sums(ui);
            self.averages(ui);
            if self.charted {
                self.progress.show(ui, &self.solves);
            } else {
                self.list(ui);
            }
        });
        if home || escape { Next::Home } else { Next::Stay }
    }

    fn leave(&mut self) {
        if let Some(replay) = &mut self.replay {
            replay.leave();
        }
        self.write();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_solves::Parts;

    fn scratch(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("cubevision-list-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    fn solve(i: i64, ms: f64) -> Solve {
        let turns: Vec<(&str, f64)> = (0..60).map(|turn| (["R", "U'", "F2"][turn % 3], turn as f64 * ms / 59.0)).collect();
        let scramble = "R U2 F' L D2 B R' U F2 L' D B2 R2 U' F L2 D' B' U2 R";
        Solve::new(&Parts { at: 1_798_174_743 + i * 60, ms, fps: 30.0, how: How::Live, scramble, turns: &turns }).unwrap()
    }

    /// The screen in the smallest window, its thread waited for: each text and where it is. [Claude Opus 5.6, 2026-12-25]
    fn drawn(screen: &mut SolvesScreen, ctx: &egui::Context, events: Vec<egui::Event>) -> Vec<(String, egui::Rect)> {
        fn text(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) if clip.intersects(text.visual_bounding_rect()) => {
                    out.push((text.galley.text().to_owned(), text.visual_bounding_rect()));
                }
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| text(shape, clip, out)),
                _ => {}
            }
        }
        let since = std::time::Instant::now();
        while screen.job.running() {
            assert!(since.elapsed().as_secs() < 30, "no end of it");
            std::thread::sleep(std::time::Duration::from_millis(2));
            screen.take();
        }
        // Higher than the smallest window, so that nothing is scrolled out of sight
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 1100.0));
        let (mut out, mut events) = (Vec::new(), Some(events));
        for _ in 0..3 {
            // Half a second later each time: what folds out has done so
            let time = Some(ctx.input(|i| i.time) + 0.5);
            let input = egui::RawInput { screen_rect: Some(size), time, events: events.take().unwrap_or_default(), ..Default::default() };
            let shapes = ctx.run(input, |ctx| assert_eq!(screen.show(ctx), Next::Stay)).shapes;
            assert_eq!(crate::legible::hard_to_read(&shapes), [""; 0]);
            out.clear();
            shapes.iter().for_each(|clipped| text(&clipped.shape, clipped.clip_rect, &mut out));
        }
        for (words, at) in out.iter().filter(|(words, _)| !words.is_empty()) {
            assert!(at.right() <= 900.0 && at.left() >= 0.0, "{words:?} goes past the edge: {at:?}");
        }
        out
    }

    fn words(drawn: &[(String, egui::Rect)]) -> String {
        drawn.iter().map(|(words, _)| format!("{words}\n")).collect()
    }

    /// A click on a text, then what is shown. [Claude Opus 5.6, 2026-12-25]
    fn click(screen: &mut SolvesScreen, ctx: &egui::Context, on: &str) -> String {
        let before = drawn(screen, ctx, Vec::new());
        let pos =
            before.iter().find(|(words, _)| words == on).unwrap_or_else(|| panic!("{on:?} is not shown:\n{}", words(&before))).1.center();
        let button =
            |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        drawn(screen, ctx, vec![egui::Event::PointerMoved(pos)]);
        // Both at once: with time passing between them it would be a long press
        drawn(screen, ctx, vec![button(true), button(false)]);
        words(&drawn(screen, ctx, Vec::new()))
    }

    fn still() -> Arc<Look> {
        Arc::new(Look::new(false, crate::cubes::Second::None))
    }

    /// Solves with the example's turns, each a little faster than the one before. [Claude Opus 5.6, 2026-12-26]
    fn faster(n: i64) -> Vec<Solve> {
        let solution = crate::example::shown().result.timed;
        let of = |i: i64| {
            let slower = 1.6 - i as f64 * 0.02 + if i % 3 == 0 { 0.25 } else { 0.0 };
            let turns: Vec<(&str, f64)> = solution.iter().map(|turn| (turn.token.as_str(), (turn.t - 2200.0) * slower)).collect();
            let ms = turns.last().unwrap().1;
            Solve::new(&Parts { at: 1_798_174_743 + i * 600, ms, fps: 30.0, how: How::Timer, scramble: "", turns: &turns }).unwrap()
        };
        (0..n).map(of).collect()
    }

    /// Breaks if the averages, the chart's words, the steps or the slowest cases are missing, or a saved solve can't be replayed and
    /// left again. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn progress_is_shown_and_a_solve_replayed() {
        let (folder, ctx) = (scratch("progress"), egui::Context::default());
        Shelf::new(folder.clone(), 10.0).import(&faster(30), 0).unwrap();
        let mut screen = opened(&folder, None, &ctx);
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        assert!(said.contains("Average of 5") && said.contains("Average of 12") && !said.contains("One solve"), "{said}");
        click(&mut screen, &ctx, "Progress");
        while screen.progress.waits() {
            std::thread::sleep(std::time::Duration::from_millis(5));
            drawn(&mut screen, &ctx, Vec::new());
        }
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        for told in
            ["One solve", "First solve", "Newest", "Time for each step", "Cross", "Pairs", "OLL", "newest 30 solves", "Your slowest cases"]
        {
            assert!(said.contains(told), "{told} is not said:\n{said}");
        }
        click(&mut screen, &ctx, "List");
        let key = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        drawn(&mut screen, &ctx, vec![key(egui::Key::ArrowDown)]);
        click(&mut screen, &ctx, "Replay");
        assert!(screen.replay.is_some());
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        assert!(said.contains("didn't see the scramble"), "{said}");
        drawn(&mut screen, &ctx, vec![key(egui::Key::Escape)]);
        assert!(screen.replay.is_none() && words(&drawn(&mut screen, &ctx, Vec::new())).contains("Average of 5"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A picture of the progress, to look at: CUBE_PICTURES names its folder. [Claude Opus 5.6, 2026-12-26]
    #[test]
    #[ignore = "needs CUBE_PICTURES and a GPU"]
    fn pictures_of_the_progress() {
        let (folder, ctx) = (scratch("pictured"), egui::Context::default());
        Shelf::new(folder.clone(), 10.0).import(&faster(60), 0).unwrap();
        let mut screen = opened(&folder, None, &ctx);
        screen.charted = true;
        drawn(&mut screen, &ctx, Vec::new());
        while screen.progress.waits() {
            drawn(&mut screen, &ctx, Vec::new());
        }
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let to = PathBuf::from(std::env::var("CUBE_PICTURES").expect("CUBE_PICTURES names a folder")).join("progress.png");
        crate::pictured::picture(&ctx, &to, [1200, 800], |ctx| _ = screen.show(ctx)).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
    }

    fn opened(folder: &std::path::Path, file: Option<PathBuf>, ctx: &egui::Context) -> SolvesScreen {
        theme::install(ctx);
        SolvesScreen::new(Some(folder.to_path_buf()), file, Arc::new(Mutex::new(Saving { save: true, repair: 10.0 })), still(), ctx)
    }

    /// Breaks if the list lacks a solve or its numbers, a text runs over another or past the edge, or deleting does it unasked or
    /// takes another one. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn solves_are_listed_and_deleted() {
        let (folder, ctx) = (scratch("list"), egui::Context::default());
        let mut screen = opened(&folder, None, &ctx);
        assert!(words(&drawn(&mut screen, &ctx, Vec::new())).contains("No solves yet"));
        let solves = [solve(0, 20_000.0), solve(1, 10_000.0), solve(2, 754_321.0)];
        Shelf::new(folder.clone(), 10.0).import(&solves, 0).unwrap();
        let mut screen = opened(&folder, None, &ctx);
        let all = drawn(&mut screen, &ctx, Vec::new());
        let said = words(&all);
        for told in ["10.00 s", "20.00 s", "12:34.32", "4:21.44", "60", "6.0", "Camera", "Newest backup: 1970-01-01", "KB of damage"] {
            assert!(said.contains(told), "{told} is not said:\n{said}");
        }
        for (i, (one, at)) in all.iter().enumerate() {
            for (other, there) in all[i + 1..].iter().filter(|(words, _)| !words.is_empty()) {
                assert!(one.is_empty() || !at.shrink(1.0).intersects(there.shrink(1.0)), "{one:?} is on {other:?}");
            }
        }
        // The newest is on top; the keys go on from there
        let key = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        drawn(&mut screen, &ctx, vec![key(egui::Key::ArrowDown)]);
        assert_eq!(screen.chosen, Some(solves[2].id));
        drawn(&mut screen, &ctx, vec![key(egui::Key::ArrowDown)]);
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        assert!(said.contains(&solves[1].scramble()) && said.contains(&solves[1].solution()), "{said}");
        assert!(click(&mut screen, &ctx, "Delete").contains("Delete this solve?"));
        assert!(!click(&mut screen, &ctx, "Keep it").contains("Delete this solve?"));
        click(&mut screen, &ctx, "Delete");
        click(&mut screen, &ctx, "Delete it");
        drawn(&mut screen, &ctx, Vec::new());
        assert_eq!((screen.solves.len(), screen.chosen), (2, None));
        assert!(!screen.solves.iter().any(|solve| solve.id == solves[1].id));
        assert!(click(&mut screen, &ctx, "Delete all").contains("Delete 2 solves?"));
        click(&mut screen, &ctx, "Keep them");
        click(&mut screen, &ctx, "Delete all");
        click(&mut screen, &ctx, "Delete everything");
        assert!(words(&drawn(&mut screen, &ctx, Vec::new())).contains("Everything is deleted."));
        assert!(!folder.join("backups").exists());
        assert!(click(&mut screen, &ctx, "Licences").contains("Leopard-RS"));
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if a file taken out does not bring the same solves back, those there come twice, or a file that is none adds
    /// something. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_file_goes_out_and_comes_back() {
        let (folder, ctx) = (scratch("file"), egui::Context::default());
        let solves: Vec<Solve> = (0..3).map(|i| solve(i, 9000.0)).collect();
        Shelf::new(folder.clone(), 10.0).import(&solves, 0).unwrap();
        let mut screen = opened(&folder, None, &ctx);
        let file = folder.join("out.csv");
        drawn(&mut screen, &ctx, Vec::new());
        screen.export(&ctx, file.clone());
        assert!(words(&drawn(&mut screen, &ctx, Vec::new())).contains("3 solves exported to"));
        screen.run(&ctx, move |shelf| Ok((shelf.delete(&[solves[0].id], 0)?, None)));
        drawn(&mut screen, &ctx, Vec::new());
        screen.import(&ctx, file.clone());
        assert!(words(&drawn(&mut screen, &ctx, Vec::new())).contains("1 solve imported. 2 were already here."));
        assert_eq!(screen.solves.len(), 3);
        std::fs::write(&file, "nothing of ours").unwrap();
        screen.import(&ctx, file);
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        assert!(said.contains("That didn't work") && said.contains("no column"), "{said}");
        assert_eq!(screen.solves.len(), 3);
        assert_eq!(imported(2, 3, &[4, 9]), "2 solves imported. 1 was already here. Couldn't read line 4, 9.");
        assert_eq!(imported(0, 0, &[1, 2, 3, 4, 5, 6, 7]), "0 solves imported. Couldn't read line 1, 2, 3, 4, 5 and 2 more.");
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if a number typed is not the one used and written down, one that is none changes anything, or the slider pulls a
    /// large one back. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn any_share_of_repair_data_can_be_typed() {
        let (folder, ctx) = (scratch("share"), egui::Context::default());
        Shelf::new(folder.clone(), 10.0).import(&[solve(0, 9000.0)], 0).unwrap();
        let file = folder.join("settings.json");
        Settings { note: "kept".into(), ..Settings::default() }.save(&file).unwrap();
        let mut screen = opened(&folder, Some(file.clone()), &ctx);
        let field = drawn(&mut screen, &ctx, Vec::new()).iter().find(|(words, _)| words == "10").unwrap().1.center();
        let button = |pressed| egui::Event::PointerButton {
            pos: field,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        drawn(&mut screen, &ctx, vec![egui::Event::PointerMoved(field), button(true), button(false)]);
        let mut good = 10.0;
        for (typed, share) in [
            ("0", Some(0.0)),
            ("0.1", Some(0.1)),
            ("12.5", Some(12.5)),
            ("12,5", Some(12.5)),
            ("40", Some(40.0)),
            ("75", Some(75.0)),
            ("-5", None),
            ("1000", Some(1000.0)),
            ("many", None),
            ("", None),
            ("inf", None),
            (" 150 % ", Some(150.0)),
            ("1e12", Some(1e12)),
        ] {
            screen.typed.clear();
            let said = words(&drawn(&mut screen, &ctx, vec![egui::Event::Text(typed.to_owned())]));
            assert!(share.is_none() || share_of(&screen.typed) == share, "{typed}: {:?}", screen.typed);
            good = share.unwrap_or(good);
            assert_eq!((screen.saving().repair, Settings::load(&file).repair), (good, good), "{typed}");
            assert_eq!(said.contains("Type a number"), share.is_none(), "{typed}: {said}");
            assert_eq!(said.contains("The most your solves can have"), good > 1e9, "{typed}: {said}");
        }
        assert!(click(&mut screen, &ctx, "Save finished solves").contains("Save finished solves"));
        let read = Settings::load(&file);
        assert_eq!((read.save_solves, read.note.as_str()), (false, "kept"));
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if trouble with the folder is not told, or a computer without one stops the program. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn trouble_is_told() {
        let (folder, ctx) = (scratch("trouble"), egui::Context::default());
        std::fs::write(&folder, "a file, not a folder").unwrap();
        let mut screen = opened(&folder, None, &ctx);
        let said = words(&drawn(&mut screen, &ctx, Vec::new()));
        assert!(said.contains("That didn't work") && said.contains("Try again") && !said.contains("No solves yet"), "{said}");
        std::fs::remove_file(&folder).unwrap();
        Shelf::new(folder.clone(), 10.0).import(&[solve(0, 9000.0)], 0).unwrap();
        std::fs::remove_dir_all(folder.join("database")).unwrap();
        assert!(click(&mut screen, &ctx, "Try again").contains("came back from the backup"));
        assert!(!click(&mut screen, &ctx, "OK").contains("came back from the backup"));
        let mut nowhere = SolvesScreen::new(None, None, Arc::new(Mutex::new(Saving { save: true, repair: 10.0 })), still(), &ctx);
        assert!(words(&drawn(&mut nowhere, &ctx, Vec::new())).contains("CUBEVISION_SOLVES"));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
