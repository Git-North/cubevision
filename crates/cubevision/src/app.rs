//! The window: a first screen to choose what to do (the camera live, a video, labelling) and where the models
//! run, then that mode's screen. What a mode needs and lacks (GStreamer, the models) is said there, with the way
//! to get it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use cube_capture::CameraRequest;
use cube_core::Cube;
use cube_decode::kind::Kind;
use cube_decode::state::MOVES;
use cube_infer::device::Device;
use cube_view::CubeView;
use eframe::egui;

use crate::build_window::{BUILD, BuildScreen};
use crate::choices::Choices;
use crate::cubes::Look;
use crate::label_window::{self, LabelOptions};
use crate::learn_window::{LEARN, LearnScreen};
use crate::live::{LiveOptions, LiveScreen, Source};
use crate::map_window::{MAP, MapScreen};
use crate::replay_window::{ReplayScreen, Shown};
use crate::saving::{self, Saver};
use crate::settings::{self, Engine, Settings};
use crate::solve::{Progress, Request, Solve, solve};
use crate::solves_window::{SOLVES, Saving, SolvesScreen};
use crate::window::{Next, Screen, Snapshot};
use crate::{fetch, needs, theme};

/// The screen the window opens on, when the command line asked for a mode
pub enum First {
    Live(LiveOptions),
    /// The live screen as it is with a cube mixed so in front of the camera, to look at it without one. [Claude Opus 5.6, 2026-12-24]
    TryLive(Cube),
    /// The cube builder with a cube mixed so
    TryBuild(String),
    Label(LabelOptions),
    Replay(Box<Shown>),
    /// A video read in the window, then its replay
    Read(Request, Option<Device>),
}

pub struct Start {
    /// The models' folder
    pub models: PathBuf,
    pub first: Option<First>,
    /// Of the window whatever it shows, and of the screen a video read ends on
    pub snapshot: Snapshot,
    pub screen: Snapshot,
}

/// The button that shows a solve without anything to read
const EXAMPLE: &str = "Watch an example solve";

/// Said under the cube that shows the scramble
const SCRAMBLED: &str = "Your cube should look like this after the scramble, with white on top and green in front.";

/// How long the first screen's cube goes on turning, seconds, after the mouse or a key was last used
const WATCHED: f64 = 60.0;

/// Something run aside, and what it gave or why it failed
pub(crate) enum Job<T> {
    Idle,
    Running(Receiver<Result<T, String>>),
}

impl<T: Send + 'static> Job<T> {
    pub(crate) fn start(ctx: &egui::Context, work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Self {
        let (done, wait) = std::sync::mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = done.send(work());
            ctx.request_repaint();
        });
        Job::Running(wait)
    }

    pub(crate) fn running(&self) -> bool {
        matches!(self, Job::Running(_))
    }

    /// What: what it gave, once. Why a thread that ended without a word is an error: it panicked, and the screen that
    /// waited for it turned its spinner for ever. [Claude Opus 5.6, 2026-12-22]
    pub(crate) fn take(&mut self) -> Option<Result<T, String>> {
        let Job::Running(wait) = self else { return None };
        match wait.try_recv() {
            Ok(out) => {
                *self = Job::Idle;
                Some(out)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                *self = Job::Idle;
                Some(Err(crate::live::CRASHED.to_owned()))
            }
        }
    }
}

struct Home {
    /// What lists the cameras. Why given: the tests must not touch the computer's own. [Claude Opus 5.6, 2026-12-22]
    list_cameras: fn() -> Vec<(u32, String)>,
    /// The scramble the cube shows (None: no whole one is typed, the cube turns on its own)
    scrambled: Option<String>,
    /// The program's folder, where the released zip keeps its runtimes
    beside: PathBuf,
    models: PathBuf,
    settings: Settings,
    file: Option<PathBuf>,
    engines: Vec<Engine>,
    engine: Engine,
    cameras: Vec<(u32, String)>,
    mirror: Arc<AtomicBool>,
    /// Whether stickers are compared with each other. [Claude Opus 5.6, 2026-12-26]
    compare: Arc<AtomicBool>,
    look: Arc<Look>,
    /// The cube that turns on the first screen, and when it next does
    cube: CubeView,
    turn_at: f64,
    /// When the mouse or a key was last used on it
    touched: f64,
    seed: u64,
    video: Option<PathBuf>,
    /// The path typed or pasted, or the one the dialog or a drop gave
    typed: String,
    /// Why GStreamer cannot be used (None: it can). Kept, not asked every frame: the check looks into its registry
    gstreamer: Option<String>,
    /// Why no ONNX Runtime can run the models on the engine chosen (None: one is there)
    runtime: Option<String>,
    can_install: Option<bool>,
    installing: Job<()>,
    install_failed: Option<String>,
    have_models: bool,
    /// Bytes received and to come
    downloaded: Arc<Mutex<(u64, Option<u64>)>>,
    downloading: Job<()>,
    download_failed: Option<String>,
    /// What could not be started, said on top
    problem: Option<String>,
    /// The cube the live mode expects, where it is no usual one. [Claude Opus 5.6, 2026-12-24]
    painted: Option<Kind>,
    /// Where finished solves go (None: nowhere, as in a test), how they are saved, and what there is to tell about it.
    /// [Claude Opus 5.6, 2026-12-25]
    saver: Option<Saver>,
    saving: Arc<Mutex<Saving>>,
    told: Vec<String>,
}

/// The kinds of file the video dialog lists. Why more than the common few: GStreamer opens these too, and the dialog
/// hides every other kind. [Claude Sonnet 5.5, 2026-12-18]
const VIDEO_TYPES: [&str; 13] = ["mp4", "webm", "mov", "mkv", "avi", "m4v", "ts", "mts", "m2ts", "wmv", "flv", "ogv", "3gp"];

/// What: the folder to open the dialog in, only when it is still there. Why a function: the dialog's own settings
/// cannot be read back, so the choice is tested here. [Claude Sonnet 5.5, 2026-12-18]
fn start_folder(folder: Option<&Path>) -> Option<&Path> {
    folder.filter(|folder| folder.is_dir())
}

/// What: the system's file dialog for a video, opened in the folder of the last one when that folder is still
/// there. Why a function: the dialog cannot be opened in a test, but how it is asked for can be built.
/// [Claude Sonnet 5.5, 2026-12-18]
fn video_dialog(folder: Option<&Path>) -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new().add_filter("Videos", &VIDEO_TYPES);
    match start_folder(folder) {
        Some(folder) => dialog.set_directory(folder),
        None => dialog,
    }
}

/// What: the path typed in the box, if there is one. Why trimmed: a path pasted from a file manager often carries a
/// trailing space or line break. Why the untrimmed one first: a file whose name really starts or ends with a space
/// is then still found. [Claude Sonnet 5.5, 2026-12-18]
fn typed_video(typed: &str) -> Option<PathBuf> {
    let exact = PathBuf::from(typed);
    if exact.is_file() {
        return Some(exact);
    }
    let typed = typed.trim();
    (!typed.is_empty()).then(|| PathBuf::from(typed))
}

/// The cube painted in the builder; None: the usual one. [Claude Opus 5.6, 2026-12-24]
fn painted() -> Option<Kind> {
    Some(Choices::load(&Choices::file()?).kind()).filter(|kind| !kind.is_usual())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl Home {
    fn new(models: PathBuf, intel_graphics: bool, list_cameras: fn() -> Vec<(u32, String)>) -> Self {
        let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf)).unwrap_or_default();
        let file = Settings::file();
        let settings = file.as_deref().map_or_else(Settings::default, Settings::load);
        let engines = settings::engines(&beside, std::env::consts::OS);
        let engine =
            settings.engine.filter(|engine| engines.contains(engine)).unwrap_or_else(|| settings::first_engine(&engines, intel_graphics));
        let mut cube = CubeView::new(Cube::solved());
        cube.quarter_seconds = 0.45;
        Home {
            scrambled: None,
            have_models: fetch::present(&models),
            runtime: needs::runtime_problem(engine, &beside),
            beside,
            models,
            mirror: Arc::new(AtomicBool::new(settings.mirror)),
            compare: Arc::new(AtomicBool::new(settings.compare)),
            look: Arc::new(Look::new(settings.spin, settings.second)),
            typed: String::new(),
            saver: None,
            saving: Arc::new(Mutex::new(Saving { save: settings.save_solves, repair: settings.repair })),
            told: Vec::new(),
            settings,
            file,
            engines,
            engine,
            cameras: list_cameras(),
            list_cameras,
            cube,
            turn_at: 1.0,
            touched: 0.0,
            seed: now() | 1,
            video: None,
            gstreamer: needs::gstreamer_problem(),
            can_install: None,
            installing: Job::Idle,
            install_failed: None,
            downloaded: Arc::default(),
            downloading: Job::Idle,
            download_failed: None,
            problem: None,
            painted: painted(),
        }
    }

    fn save(&mut self) {
        self.settings.engine = Some(self.engine);
        self.settings.mirror = self.mirror.load(Ordering::Relaxed);
        self.settings.compare = self.compare.load(Ordering::Relaxed);
        (self.settings.spin, self.settings.second) = (self.look.spin(), self.look.second());
        let saving = *self.saving.lock().unwrap();
        (self.settings.save_solves, self.settings.repair) = (saving.save, saving.repair);
        if let Some(file) = &self.file
            && let Err(e) = self.settings.save(file)
        {
            eprintln!("note: the settings were not saved: {e:#}");
        }
    }

    /// What: the first screen's cube set to the scramble typed, or let turn on its own again when that is none. Why: a
    /// wrong scramble, or a cube turned by it wrongly, is found out only once the whole video has been read; next to the
    /// real cube it is seen at once. [Claude Opus 5.6, 2026-12-22]
    fn follow_scramble(&mut self) {
        let typed = self.settings.scramble.trim();
        let typed = crate::colours::scramble(typed).is_ok().then(|| typed.to_owned());
        if typed != self.scrambled {
            self.cube.set(Cube::solved().apply(typed.as_deref().unwrap_or_default()));
            self.scrambled = typed;
        }
    }

    /// Back from a mode: what may have changed meanwhile is looked at again
    fn back(&mut self) {
        self.look_again();
        self.save();
    }

    /// What: what the modes need, looked for again: GStreamer, the cameras it lists, ONNX Runtime, the models. Why one
    /// function: the cameras listed while GStreamer was missing are none, and stayed so where only one of the two was
    /// looked at again. [Claude Opus 5.6, 2026-12-22]
    fn look_again(&mut self) {
        self.gstreamer = needs::gstreamer_problem();
        self.cameras = if self.gstreamer.is_none() { (self.list_cameras)() } else { Vec::new() };
        self.runtime = needs::runtime_problem(self.engine, &self.beside);
        self.have_models = fetch::present(&self.models);
        self.painted = painted();
    }

    /// What: which cube the live mode expects, when that is not the usual one, and the way back to that one. Why here: a cube
    /// painted long ago would make the live mode misread every other one, and nothing would say why. [Claude Opus 5.6, 2026-12-24]
    fn painted_cube(&mut self, ui: &mut egui::Ui) {
        let Some(kind) = &self.painted else { return };
        let words = if kind.told_by_middles {
            "Live mode expects the cube you painted in the cube builder."
        } else {
            "The camera can't follow the cube you painted, because two of its middles look the same. Live mode expects a usual cube."
        };
        ui.add(egui::Label::new(theme::muted(words)).wrap());
        if kind.told_by_middles && ui.button("Use the usual cube").clicked() {
            if let Some(file) = Choices::file()
                && let Err(e) = (Choices { look: None, ..Choices::load(&file) }).save(&file)
            {
                self.problem = Some(format!("Your choice couldn't be saved: {e:#}"));
            }
            self.painted = painted();
        }
    }

    /// The models' runtime set for the engine chosen. False: this process already loaded another one, which it
    /// keeps until it ends; the program is started again and this window closes.
    fn use_engine(&mut self, ctx: &egui::Context) -> bool {
        let wanted = settings::point_at(self.engine, &self.beside);
        if let (Some(loaded), Some(wanted)) = (cube_infer::models::loaded_library(), wanted)
            && loaded != wanted
        {
            self.save();
            match std::env::current_exe().and_then(|exe| std::process::Command::new(exe).spawn()) {
                Ok(_) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                Err(e) => self.problem = Some(format!("cubevision couldn't restart to change where the models run: {e}")),
            }
            return false;
        }
        true
    }

    fn camera(&self) -> CameraRequest {
        CameraRequest { index: self.settings.camera, ..CameraRequest::default() }
    }

    fn next_random(&mut self, below: u64) -> u64 {
        // SplitMix64
        self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % below
    }

    fn show(&mut self, ctx: &egui::Context) -> Option<Box<dyn Screen>> {
        if let Some(result) = self.installing.take() {
            self.look_again();
            self.install_failed = match result {
                Err(e) => Some(e),
                // GStreamer's libraries are looked for again (see cube_capture's `libs`); one that still cannot be used
                // is found at the next start. [Claude Sonnet 5.5, 2026-12-22]
                Ok(()) if self.gstreamer.is_some() => Some("GStreamer is installed. Close cubevision and open it again to use it".into()),
                Ok(()) => None,
            };
        }
        if let Some(result) = self.downloading.take() {
            self.have_models = fetch::present(&self.models);
            self.download_failed = result.err();
        }
        // A video dropped on the window
        let (dropped, hovering) =
            ctx.input(|i| (i.raw.dropped_files.first().and_then(|file| file.path.clone()), !i.raw.hovered_files.is_empty()));
        if let Some(path) = dropped {
            self.typed = path.display().to_string();
            self.video = Some(path);
        }
        self.follow_scramble();
        // The cube of the first screen turns on its own, slowly, until it has a scramble to show. Why only while someone is at
        // the window: it was drawn all day behind other windows. [Claude Opus 5.6, 2026-12-25]
        let (time, focused, touched) = ctx.input(|i| (i.time, i.focused, !i.events.is_empty()));
        if touched {
            self.touched = time;
        }
        if self.scrambled.is_none() && focused && time - self.touched < WATCHED {
            if time >= self.turn_at && !self.cube.busy() {
                let m = self.next_random(18) as usize;
                self.cube.play(MOVES[m]);
                self.turn_at = time + 1.6;
            }
            ctx.request_repaint_after(std::time::Duration::from_secs_f64((self.turn_at - time).max(0.05)));
        }

        let mut next: Option<Box<dyn Screen>> = None;
        let frame = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin::symmetric(30, 22));
        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            let left = (ui.available_width() * 0.38).clamp(300.0, 500.0);
            let height = ui.available_height();
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(egui::vec2(left, height), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                    // The same width whatever is said under the cube: a longer line pushed the right side. [Claude Opus 5.6, 2026-12-22]
                    ui.set_width(left);
                    let size = left.min(height * 0.58);
                    self.cube.show(ui, size);
                    if self.scrambled.is_some() {
                        ui.add(egui::Label::new(theme::faint(SCRAMBLED)).wrap());
                    }
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("cubevision").font(egui::FontId::new(44.0, theme::semibold())).color(theme::TEXT));
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "Film a Rubik's Cube solve, or turn a cube in front of your camera, and cubevision writes down the moves.",
                            )
                            .size(16.0)
                            .color(theme::MUTED),
                        )
                        .wrap(),
                    );
                    ui.add_space(6.0);
                    ui.label(theme::faint(format!("Version {}", env!("CARGO_PKG_VERSION"))));
                });
                ui.add_space(26.0);
                ui.vertical(|ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 12.0;
                        next = self.modes(ui, ctx, hovering);
                    });
                });
            });
        });
        next
    }

    /// The right of the first screen: what stands in the way, the three modes, the settings
    fn modes(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, hovering: bool) -> Option<Box<dyn Screen>> {
        let mut next: Option<Box<dyn Screen>> = None;
        if let Some(problem) = self.problem.clone() {
            theme::banner(ui, theme::ERROR, "That didn't start", |ui| {
                ui.add(egui::Label::new(problem).wrap());
            });
        }
        self.told.extend(self.saver.as_ref().map(Saver::told).unwrap_or_default());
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
        if !self.have_models {
            self.models_missing(ui, ctx);
        }
        // What every mode needs is said on top, once: it was said in the Video card alone, while Live said there was no
        // camera. [Claude Opus 5.6, 2026-12-22]
        if self.gstreamer.is_some() {
            self.gstreamer_missing(ui, ctx);
        }
        if let Some(why) = self.runtime.clone() {
            self.runtime_missing(ui, &why);
        }
        let ready = self.have_models && self.runtime.is_none();
        let camera = !self.cameras.is_empty();

        theme::card(ui, Some(theme::LIVE), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Live"));
            ui.add(
                egui::Label::new(theme::muted(
                    "Turn your cube in front of the camera. The moves are written down as you make them, and the cube on screen follows along.",
                ))
                .wrap(),
            );
            if !camera && self.gstreamer.is_none() {
                // The button here too: the one beside the list of cameras is out of view in most windows. [Claude Opus 5.6, 2026-12-22]
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("No camera found. Plug one in and").color(theme::WARNING));
                    if ui.button("Look again").clicked() {
                        self.look_again();
                    }
                });
            }
            self.painted_cube(ui);
            if theme::primary(ui, ready && camera, "Start live", theme::LIVE).clicked() && self.use_engine(ctx) {
                self.problem = None;
                self.save();
                next = Some(Box::new(LiveScreen::new(
                    LiveOptions {
                        // More than its usual 30 pictures a second, all of them read only while it helps. [Claude Opus 5.6, 2026-12-26]
                        source: Source::Camera(CameraRequest { fps: crate::pace::QUICK, ..self.camera() }),
                        models: self.models.clone(),
                        device: self.engine.device(),
                        mirror: self.mirror.clone(),
                        compare: self.compare.clone(),
                        look: self.look.clone(),
                        start: None,
                        choices: self.file.as_ref().and_then(|_| Choices::file()),
                        light: self.file.as_ref().and_then(|_| crate::lamp::file()),
                        saver: self.saver.clone(),
                        snapshot: Snapshot::default(),
                    },
                    ctx,
                )));
            }
        });

        let lit = if hovering { theme::WHITE } else { theme::VIDEO };
        theme::card(ui, Some(lit), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Video"));
            ui.add(
                egui::Label::new(theme::muted("Open a video of a solve and enter the scramble to get every move with its time.")).wrap(),
            );
            self.choose_video(ui);
            ui.add(theme::field(&mut self.settings.scramble, "The scramble, as on the timer: R U2 F' D …"));
            let scramble = self.settings.scramble.trim().to_owned();
            let valid = match crate::colours::scramble(&scramble) {
                Ok(()) => !scramble.is_empty(),
                Err(e) => {
                    if !scramble.is_empty() {
                        ui.label(theme::wrong(format!("{e:#}")));
                    }
                    false
                }
            };
            let video = self.video.clone().filter(|video| video.is_file());
            if self.video.is_some() && video.is_none() {
                ui.label(theme::wrong("There's no file with that name."));
            }
            let can = ready && self.gstreamer.is_none() && valid && video.is_some();
            // The example beside it, in the mode it is an example of; it needs nothing. [Claude Opus 5.6, 2026-12-22]
            let (find, example) =
                ui.horizontal(|ui| (theme::primary(ui, can, "Find the moves", theme::VIDEO).clicked(), ui.button(EXAMPLE).clicked())).inner;
            if example {
                next = Some(Box::new(ReplayScreen::new(crate::example::shown(), self.look.clone(), ctx)));
            }
            if find
                && let Some(video) = video
                && self.use_engine(ctx)
            {
                self.problem = None;
                self.settings.folder = video.parent().map(Path::to_path_buf);
                self.save();
                next = Some(Box::new(ReadingScreen::new(
                    Request::new(video, scramble),
                    self.models.clone(),
                    self.engine.device(),
                    Snapshot::default(),
                    (self.look.clone(), self.saver.clone()),
                    ctx,
                )));
            }
        });

        theme::card(ui, Some(BUILD), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Solve your cube"));
            let words = "Paint your cube and get its solution move by move, without a camera. Cubes with unusual stickers work too.";
            ui.add(egui::Label::new(theme::muted(words)).wrap());
            if theme::primary(ui, true, "Open the cube builder", BUILD).clicked() {
                next = Some(Box::new(BuildScreen::new(self.file.as_ref().and_then(|_| Choices::file()))));
            }
        });

        theme::card(ui, Some(SOLVES), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Your solves"));
            let words = "Solves you finish are saved on this computer with their moves and times. Look at them again, or see your best and average.";
            ui.add(egui::Label::new(theme::muted(words)).wrap());
            if theme::primary(ui, true, "Open your solves", SOLVES).clicked() {
                next = Some(Box::new(SolvesScreen::new(
                    self.file.as_ref().and_then(|_| saving::folder()),
                    self.file.clone(),
                    self.saving.clone(),
                    self.look.clone(),
                    ctx,
                )));
            }
        });

        // Needs nothing either, neither models nor a camera. [Claude Opus 5.6, 2026-12-23]
        theme::card(ui, Some(LEARN), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Learn"));
            ui.add(
                egui::Label::new(theme::muted(
                    "Learn to solve the cube, look up and practise algorithms, or see how the cube works as a map.",
                ))
                .wrap(),
            );
            ui.horizontal(|ui| {
                if theme::primary(ui, true, "Lessons and algorithms", LEARN).clicked() {
                    // Nothing is kept where the settings are not (a test)
                    let learnt = self.file.as_ref().and_then(|_| crate::progress::Progress::file());
                    let solves = self.file.as_ref().and_then(|_| saving::folder());
                    next = Some(Box::new(LearnScreen::new(learnt).with_solves(solves, ctx)));
                }
                if theme::primary(ui, true, "The cube's map", MAP).clicked() {
                    next = Some(Box::new(MapScreen::default()));
                }
            });
        });

        theme::card(ui, Some(theme::LABEL), |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::title("Label"));
            ui.add(egui::Label::new(theme::muted("Take pictures of your own cube that can be used to train the reader. You follow the moves it asks for, and it saves each picture together with what's on the cube.")).wrap());
            ui.add(theme::field(&mut self.settings.note, "Room, lighting and cube"));
            if theme::primary(ui, ready && camera, "Start labelling", theme::LABEL).clicked() && self.use_engine(ctx) {
                self.problem = None;
                self.save();
                let stamp = now();
                let note = self.settings.note.trim();
                let options = LabelOptions {
                    source: Source::Camera(self.camera()),
                    models: self.models.clone(),
                    device: self.engine.device(),
                    out: PathBuf::from("cubevision-labels").join(format!("session-{stamp}")),
                    seed: stamp,
                    length: 20,
                    note: if note.is_empty() { "not told".to_owned() } else { note.to_owned() },
                    auto: None,
                    snapshot: Snapshot::default(),
                };
                match label_window::screen(options, ctx) {
                    Ok(screen) => next = Some(Box::new(screen)),
                    Err(e) => self.problem = Some(format!("{e:#}")),
                }
            }
        });

        theme::card(ui, None, |ui| {
            ui.set_width(ui.available_width());
            // What the words before the lists and the button after them leave, in a small window too. [Claude Opus 5.6, 2026-12-22]
            let list = (ui.available_width() - 230.0).clamp(140.0, 280.0);
            egui::Grid::new("settings").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
                ui.label(theme::muted("Camera"));
                let shown = self.cameras.iter().find(|(index, _)| *index == self.settings.camera).or(self.cameras.first());
                let name = shown.map_or("None found".to_owned(), |(_, name)| name.clone());
                if let Some((index, _)) = shown {
                    self.settings.camera = *index;
                }
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("camera").selected_text(name).width(list).show_ui(ui, |ui| {
                        for (index, name) in &self.cameras {
                            ui.selectable_value(&mut self.settings.camera, *index, name);
                        }
                    });
                    // A camera plugged in after the start was listed only once a mode had been left. [Claude Opus 5.6, 2026-12-22]
                    if ui.button("Look again").on_hover_text("Check for new cameras").clicked() {
                        self.look_again();
                    }
                });
                ui.end_row();
                ui.label(theme::muted("Models run on"));
                let before = self.engine;
                let os = std::env::consts::OS;
                egui::ComboBox::from_id_salt("engine").selected_text(self.engine.label(os)).width(list).show_ui(ui, |ui| {
                    for &engine in &self.engines {
                        ui.selectable_value(&mut self.engine, engine, engine.label(os));
                    }
                });
                if self.engine != before {
                    self.runtime = needs::runtime_problem(self.engine, &self.beside);
                    self.save();
                    self.use_engine(ctx);
                }
                ui.end_row();
            });
            ui.add(egui::Label::new(theme::faint(Engine::advice(std::env::consts::OS))).wrap());
            // Only the released zip has a runtime per engine, and only a change of runtime needs a restart. [Claude Opus 5.6, 2026-12-22]
            if self.beside.join("runtime").is_dir() {
                ui.label(theme::faint("If you've already used a mode, changing this restarts cubevision."));
            }
        });
        next
    }

    /// What: the video to read: a button that opens the system's file dialog, a box to type or paste the path in,
    /// and the window itself, where a file can be dropped. Why all three on every system: one code path, and the
    /// box is the way out where no dialog can open (a Linux without a desktop portal). [Claude Sonnet 5.5, 2026-12-18]
    fn choose_video(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Choose a video").clicked()
                && let Some(path) = video_dialog(self.settings.folder.as_deref()).pick_file()
            {
                self.typed = path.display().to_string();
                self.video = Some(path);
            }
            // What the words after it leave: a share of the width pushed them past the edge of a small window. [Claude Opus 5.6, 2026-12-22]
            let edit = theme::field(&mut self.typed, "The video's path").desired_width((ui.available_width() - 190.0).max(100.0));
            if ui.add(edit).changed() {
                self.video = typed_video(&self.typed);
            }
            ui.label(theme::faint("or drop one on this window"));
        });
    }

    /// What: says GStreamer cannot be used and how to get it: winget on Windows (a button), a command to type
    /// elsewhere. Why the reason is shown: it names the element or package that is missing, so a half installed
    /// GStreamer is told from none. [Claude Sonnet 5.5, 2026-12-18]
    fn gstreamer_missing(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let can = *self.can_install.get_or_insert_with(needs::can_install_gstreamer);
        theme::banner(ui, theme::WARNING, "GStreamer is missing or incomplete. You need it for videos and the camera", |ui| {
            if self.installing.running() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Installing GStreamer. It's a download of a few hundred MB and takes a few minutes.");
                });
                return;
            }
            if let Some(why) = self.gstreamer.clone() {
                ui.add(egui::Label::new(theme::noted(why)).wrap());
            }
            if let Some(failed) = &self.install_failed {
                ui.add(egui::Label::new(theme::wrong(failed)).wrap());
            }
            ui.horizontal_wrapped(|ui| {
                if can && ui.button("Install GStreamer").on_hover_text("With winget, Windows' own installer").clicked() {
                    self.install_failed = None;
                    self.installing = Job::start(ctx, || needs::install_gstreamer().map_err(|e| format!("{e:#}")));
                }
                if ui.button("Check again").clicked() {
                    self.look_again();
                }
            });
            ui.label(theme::noted(if can {
                "Or run this in a terminal and press Check again:"
            } else {
                "Type this in a terminal, then press Check again:"
            }));
            theme::command(ui, needs::gstreamer_command());
        });
    }

    /// What: says no ONNX Runtime was found and how to get one. Why the reason too: it names the variable that names a
    /// library, the way out where no command is known. [Claude Opus 5.6, 2026-12-22]
    fn runtime_missing(&mut self, ui: &mut egui::Ui, why: &str) {
        theme::banner(ui, theme::WARNING, "The models need ONNX Runtime", |ui| {
            ui.add(egui::Label::new(theme::noted(why)).wrap());
            if let Some(command) = needs::runtime_command() {
                ui.label(theme::noted("Type this in a terminal, then press Check again:"));
                theme::command(ui, command);
            }
            if ui.button("Check again").clicked() {
                self.look_again();
            }
        });
    }

    fn models_missing(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let folder = self.models.display().to_string();
        theme::banner(ui, theme::WARNING, "Download the models to read cubes", |ui| {
            if self.downloading.running() {
                let (got, all) = *self.downloaded.lock().unwrap();
                let megabytes = got as f32 / (1 << 20) as f32;
                match all {
                    Some(all) if all > 0 => {
                        let text = format!("{megabytes:.0} of {:.0} MB", all as f32 / (1 << 20) as f32);
                        ui.add(egui::ProgressBar::new(got as f32 / all as f32).fill(theme::WARNING).text(text).desired_width(360.0));
                    }
                    _ => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(format!("Downloading: {megabytes:.0} MB"));
                        });
                    }
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
                return;
            }
            if let Some(failed) = &self.download_failed {
                ui.add(egui::Label::new(theme::wrong(failed)).wrap());
            }
            ui.horizontal(|ui| {
                if ui.button("Download the models").on_hover_text("About 70 MB from cubevision's GitHub page").clicked() {
                    self.download_failed = None;
                    *self.downloaded.lock().unwrap() = (0, None);
                    let (dir, told) = (self.models.clone(), self.downloaded.clone());
                    self.downloading = Job::start(ctx, move || {
                        fetch::download(&dir, fetch::URL, &mut |got, all| *told.lock().unwrap() = (got, all))
                            .map(|_| ())
                            .map_err(|e| format!("{e:#}"))
                    });
                }
            });
            // On a line of its own: beside the button, a long path was wrapped onto the cube. [Claude Opus 5.6, 2026-12-22]
            ui.add(egui::Label::new(theme::noted(format!("They'll be saved in {folder}"))).wrap());
        });
    }
}

/// A video being read, then its replay
struct ReadingScreen {
    title: String,
    request: Arc<Request>,
    progress: Arc<Mutex<Progress>>,
    cancel: Arc<AtomicBool>,
    job: Job<Option<Solve>>,
    failed: Option<(String, String)>,
    replay: Option<ReplayScreen>,
    started: Option<f64>,
    /// Of the replay, or of this screen when told to be taken before the replay comes
    snapshot: Snapshot,
    look: Arc<Look>,
}

impl ReadingScreen {
    /// `saver`: where the solve goes once it is found. [Claude Opus 5.6, 2026-12-25]
    fn new(
        request: Request,
        models: PathBuf,
        device: Option<Device>,
        snapshot: Snapshot,
        (look, saver): (Arc<Look>, Option<Saver>),
        ctx: &egui::Context,
    ) -> Self {
        let request = Arc::new(request);
        let progress = Arc::new(Mutex::new(Progress::Loading));
        let cancel = Arc::new(AtomicBool::new(false));
        let job = {
            let (request, progress, cancel, repaint) = (request.clone(), progress.clone(), cancel.clone(), ctx.clone());
            Job::start(ctx, move || {
                let mut tell = |now: Progress| {
                    *progress.lock().unwrap() = now;
                    repaint.request_repaint();
                    !cancel.load(Ordering::Relaxed)
                };
                let found = solve(&request, &models, device, &mut tell).map_err(|e| format!("{e:#}"))?;
                if let (Some(found), Some(saver)) = (&found, saver) {
                    match crate::finished::of_video(&request, found) {
                        Some(Ok(solve)) => saver.save(solve),
                        Some(Err(e)) => eprintln!("note: the solve was not saved: {e:#}"),
                        None => {}
                    }
                }
                Ok(found)
            })
        };
        let title = request.video.file_name().unwrap_or_default().to_string_lossy().into_owned();
        ReadingScreen { title, request, progress, cancel, job, failed: None, replay: None, started: None, snapshot, look }
    }
}

/// What a solve found in a video shows in its replay
pub fn shown(request: &Request, solve: Solve, snapshot: Snapshot) -> Shown {
    Shown {
        video: Some(request.video.clone()),
        title: request.video.file_name().unwrap_or_default().to_string_lossy().into_owned(),
        scramble: request.scramble.clone(),
        ms_per_frame: crate::solve::ms_per_frame(solve.read_seconds, solve.frames_read),
        device: solve.device,
        mirrored: solve.mirrored,
        warning: solve.warning.map(str::to_owned),
        result: solve.result,
        about: String::new(),
        snapshot,
    }
}

impl Screen for ReadingScreen {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        if let Some(replay) = &mut self.replay {
            return replay.show(ctx);
        }
        match self.job.take() {
            Some(Ok(Some(solve))) if solve.mismatch => {
                self.failed = Some((
                    "The scramble doesn't seem to match the video".to_owned(),
                    "Most of what the video shows doesn't fit the moves that were found. Check that this is the right scramble and that it was done with white on top and green in front.".to_owned(),
                ));
            }
            Some(Ok(Some(solve))) => {
                let shown = shown(&self.request, solve, std::mem::take(&mut self.snapshot));
                let replay = self.replay.insert(ReplayScreen::new(shown, self.look.clone(), ctx));
                return replay.show(ctx);
            }
            Some(Ok(None)) => return Next::Home,
            Some(Err(e)) => self.failed = Some(("Couldn't read the video".to_owned(), e)),
            None => {}
        }
        let time = ctx.input(|i| i.time);
        let since = time - *self.started.get_or_insert(time);
        let escape = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        let title = self.title.clone();
        let home = theme::top_bar(ctx, "Video", theme::VIDEO, |ui| {
            ui.label(theme::faint(title));
        });
        let frame = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin::symmetric(30, 20));
        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            if let Some((headline, error)) = &self.failed {
                theme::failure(ui, headline, error);
                return;
            }
            ui.add_space(ui.available_height() * 0.3);
            ui.vertical_centered(|ui| {
                ui.set_max_width(520.0);
                let progress = self.progress.lock().unwrap().clone();
                match progress {
                    Progress::Loading => {
                        ui.label(theme::title("Loading the models"));
                        ui.add_space(6.0);
                        ui.spinner();
                    }
                    Progress::Reading { read, all } => {
                        ui.label(theme::title("Reading the video"));
                        ui.add_space(6.0);
                        match all.filter(|&all| all > 0) {
                            Some(all) => {
                                let bar = egui::ProgressBar::new((read as f32 / all as f32).min(1.0))
                                    .fill(theme::VIDEO)
                                    .text(format!("{read} of {all} frames"));
                                ui.add(bar.desired_width(520.0));
                            }
                            None => {
                                ui.label(theme::muted(format!("{read} frames")));
                            }
                        }
                    }
                    Progress::Decoding { read, seconds } => {
                        ui.label(theme::title("Finding the moves"));
                        ui.add_space(6.0);
                        ui.spinner();
                        ui.label(theme::muted(format!("{read} frames read in {seconds:.0} s. This can take up to a minute.")));
                    }
                }
                ui.add_space(10.0);
                ui.label(theme::faint(format!("{since:.0} s")));
            });
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        });
        if home || escape { Next::Home } else { Next::Stay }
    }

    fn leave(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(replay) = &mut self.replay {
            replay.leave();
        }
    }
}

struct Shell {
    home: Home,
    screen: Option<Box<dyn Screen>>,
    snapshot: Snapshot,
}

impl eframe::App for Shell {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        match &mut self.screen {
            Some(screen) => {
                screen.hidden(crate::platform::hidden(ctx, frame));
                if screen.show(ctx) == Next::Home {
                    screen.leave();
                    self.screen = None;
                    self.home.back();
                }
            }
            None => self.screen = self.home.show(ctx),
        }
        self.snapshot.tick(ctx);
    }

    fn on_exit(&mut self) {
        if let Some(screen) = &mut self.screen {
            screen.leave();
        }
        self.home.save();
        if let Some(saver) = &self.home.saver {
            saver.finish();
        }
    }
}

/// Opens the window; returns when it is closed
pub fn run(start: Start) -> Result<()> {
    crate::window::run("cubevision", [1240.0, 780.0], move |cc| {
        // Intel's graphics, as the window's own renderer names them: OpenVINO is their fastest engine
        let intel = cc.wgpu_render_state.as_ref().is_some_and(|state| state.adapter.get_info().vendor == 0x8086);
        let mut home = Home::new(start.models, intel, cube_capture::cameras);
        home.saver = Saver::usual(|_| ());
        let ctx = &cc.egui_ctx;
        let screen: Option<Box<dyn Screen>> = match start.first {
            None => None,
            Some(First::Live(options)) => {
                let (look, compare, saver) = (home.look.clone(), home.compare.clone(), home.saver.clone());
                Some(Box::new(LiveScreen::new(LiveOptions { look, compare, saver, ..options }, ctx)))
            }
            Some(First::TryLive(mixed)) => Some(Box::new(LiveScreen::staged(home.look.clone(), Some(&mixed), Choices::file()))),
            Some(First::TryBuild(mixed)) => Some(Box::new(BuildScreen::mixed(&mixed, Choices::file()))),
            Some(First::Replay(shown)) => Some(Box::new(ReplayScreen::new(*shown, home.look.clone(), ctx))),
            Some(First::Read(request, device)) => {
                let shared = (home.look.clone(), home.saver.clone());
                Some(Box::new(ReadingScreen::new(request, home.models.clone(), device, start.screen.clone(), shared, ctx)))
            }
            Some(First::Label(options)) => match label_window::screen(options, ctx) {
                Ok(screen) => Some(Box::new(screen)),
                Err(e) => {
                    home.problem = Some(format!("{e:#}"));
                    None
                }
            },
        };
        Box::new(Shell { home, screen, snapshot: start.snapshot })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the path typed or pasted is not trimmed (a file manager's copy carries a space or a line break),
    /// or an empty box still names a video. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_typed_path_is_trimmed_and_may_be_empty() {
        assert_eq!(typed_video("  /videos/solve.mp4\n"), Some(PathBuf::from("/videos/solve.mp4")));
        assert_eq!(typed_video(""), None);
        assert_eq!(typed_video(" \t\n"), None);
    }

    /// Breaks if the dialog would open in a folder that is gone, or ignore one that is there, or if a path whose
    /// name really ends in a space is trimmed into another file. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_dialog_opens_in_a_folder_only_when_it_is_there_and_a_spaced_name_is_kept() {
        let here = std::env::temp_dir();
        assert_eq!(start_folder(Some(&here)), Some(here.as_path()));
        assert_eq!(start_folder(Some(Path::new("/no/such/folder"))), None);
        assert_eq!(start_folder(None), None);
        let _ = video_dialog(Some(&here));
        assert!(VIDEO_TYPES.contains(&"mp4") && VIDEO_TYPES.contains(&"ts"));
        let spaced = here.join(format!("cubevision-spaced-{} .mp4 ", std::process::id()));
        std::fs::write(&spaced, b"x").unwrap();
        let kept = typed_video(spaced.to_str().unwrap());
        std::fs::remove_file(&spaced).unwrap();
        assert_eq!(kept, Some(spaced));
    }

    /// The words on the first screen, drawn without a window once `set` has changed what it knows. Why two passes: egui
    /// measures some widgets in the first and shows them in the next. [Claude Opus 5.6, 2026-12-22]
    fn words(models: &Path, set: impl FnOnce(&mut Home)) -> String {
        drawn(models, egui::vec2(1240.0, 2400.0), set).into_iter().map(|(words, _)| words + "\n").collect()
    }

    /// The same in a window of a given size: each text drawn, with where it is. [Claude Opus 5.6, 2026-12-22]
    fn drawn(models: &Path, size: egui::Vec2, set: impl FnOnce(&mut Home)) -> Vec<(String, egui::Rect)> {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut home = Home::new(models.to_path_buf(), false, Vec::new);
        // Nothing of the test is kept in the user's settings
        home.file = None;
        set(&mut home);
        let input = || egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)), ..Default::default() };
        let mut shapes = Vec::new();
        for _ in 0..2 {
            shapes = ctx
                .run(input(), |ctx| {
                    assert!(home.show(ctx).is_none(), "no mode starts by itself");
                })
                .shapes;
        }
        fn text(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) => out.push((text.galley.text().to_owned(), text.visual_bounding_rect())),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| text(shape, out)),
                _ => {}
            }
        }
        let mut out = Vec::new();
        shapes.iter().for_each(|clipped| text(&clipped.shape, &mut out));
        assert_eq!(crate::legible::hard_to_read(&shapes), [""; 0]);
        out
    }

    /// Breaks if, in the smallest window, a text of the right side is drawn over the cube or past the window's edge, as the
    /// models' folder was: seen only in a real window. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_first_screen_fits_the_smallest_window() {
        let folder = PathBuf::from("/Users/somebody/Library/Application Support/cubevision/a folder with a long name/models");
        let all = drawn(&folder, egui::vec2(900.0, 2400.0), |home| (home.gstreamer, home.cameras) = (None, Vec::new()));
        let lacking = drawn(&folder, egui::vec2(900.0, 2400.0), |home| {
            home.gstreamer = Some("GStreamer is there but lacks videoflip (gst-plugins-good), avdec_h265 (gst-libav)".into());
            home.runtime = Some("ONNX Runtime not found: set ORT_DYLIB_PATH to its library, or put it next to the executable".into());
        });
        assert!(lacking.iter().any(|(words, _)| words == needs::gstreamer_command()), "the command stands alone, to be copied");
        for (words, at) in all.iter().chain(&lacking).filter(|(words, _)| !words.is_empty()) {
            assert!(at.right() <= 900.0, "{words:?} goes past the edge: {at:?}");
        }
        let (_, models) = all.iter().find(|(words, _)| words.contains("They'll be saved in")).unwrap();
        let (_, title) = all.iter().find(|(words, _)| words == "Live").unwrap();
        assert!(models.left() >= title.left() - 8.0, "{models:?} is not on the right side, {title:?}");
    }

    /// Breaks if what a mode lacks is not said on the first screen, is said when nothing lacks, or a missing GStreamer
    /// is blamed on the camera. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_first_screen_says_what_is_missing() {
        let nowhere = std::env::temp_dir().join(format!("cubevision-app-{}-none", std::process::id()));
        let nothing = |home: &mut Home| {
            home.gstreamer = Some("GStreamer lacks videoflip".into());
            home.runtime = Some("set ORT_DYLIB_PATH".into());
            home.cameras = Vec::new();
            home.download_failed = Some("the disk is full".into());
        };
        let lacking = words(&nowhere, nothing);
        for said in [
            EXAMPLE,
            "GStreamer is missing",
            "videoflip",
            "The models need ONNX Runtime",
            "ORT_DYLIB_PATH",
            "Download the models",
            "the disk is full",
        ] {
            assert!(lacking.contains(said), "{said} is not said:\n{lacking}");
        }
        assert!(!lacking.contains("No camera found"), "{lacking}");
        let whole = words(&nowhere, |home| {
            (home.gstreamer, home.runtime, home.have_models, home.cameras) = (None, None, true, Vec::new());
        });
        assert!(whole.contains("No camera found") && whole.contains("Look again"), "{whole}");
        assert!(whole.contains(Engine::advice(std::env::consts::OS)), "{whole}");
        for said in ["GStreamer is missing", "The models need ONNX Runtime", "Download the models", "restarts cubevision"] {
            assert!(!whole.contains(said), "{said} is said for nothing:\n{whole}");
        }
    }

    /// Breaks if nothing says that the live mode expects another cube than the usual one, or that it cannot follow the one
    /// painted. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_cube_expected_is_told() {
        let nowhere = std::env::temp_dir().join("cubevision-no-models");
        let with =
            |look: [u8; 6]| words(&nowhere, |home| home.painted = Some(Kind::painted(&std::array::from_fn(|sticker| look[sticker / 9]))));
        let followed = with([0, 1, 2, 5, 4, 3]);
        assert!(followed.contains("expects the cube you painted") && followed.contains("Use the usual cube"), "{followed}");
        let twins = with([0, 1, 2, 0, 4, 5]);
        assert!(twins.contains("two of its middles look the same") && !twins.contains("Use the usual cube"), "{twins}");
        let usual = words(&nowhere, |home| home.painted = None);
        assert!(usual.contains("Open the cube builder") && !usual.contains("cube you painted"), "{usual}");
    }

    /// Breaks if the cube does not follow the scramble typed, half a scramble or a wrong one is shown as if it were whole,
    /// or an empty box leaves the cube scrambled. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_cube_shows_the_scramble_typed() {
        let mut home = Home::new(std::env::temp_dir().join("cubevision-no-models"), false, Vec::new);
        home.file = None;
        let mut typed = |scramble: &str| {
            home.settings.scramble = scramble.into();
            home.follow_scramble();
            (home.cube.cube().colors(), home.scrambled.clone())
        };
        let solved = Cube::solved().colors();
        assert_eq!(typed(""), (solved, None));
        assert_eq!(typed(" R U2 F' "), (Cube::solved().apply("R U2 F'").colors(), Some("R U2 F'".into())));
        assert_eq!(typed("R U2 F' Q"), (solved, None));
        assert_eq!(typed("R"), (Cube::solved().apply("R").colors(), Some("R".into())));
        assert_eq!(typed(""), (solved, None));
        // Said under the cube, and only then
        let nowhere = std::env::temp_dir().join("cubevision-no-models");
        assert!(words(&nowhere, |home| home.settings.scramble = "R U2 F'".into()).contains(SCRAMBLED));
        assert!(!words(&nowhere, |home| home.settings.scramble = String::new()).contains(SCRAMBLED));
    }

    /// Breaks if looking again does not find GStreamer (the tests run where it is), or takes a folder without models
    /// for one with them. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn looking_again_finds_what_was_installed() {
        let mut home = Home::new(std::env::temp_dir().join("cubevision-no-models"), false, Vec::new);
        home.file = None;
        (home.gstreamer, home.have_models) = (Some("missing".into()), true);
        home.back();
        assert_eq!(home.gstreamer, None);
        assert!(!home.have_models);
    }

    /// Breaks if work that panicked leaves its screen waiting for ever, or what it gave comes twice. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn work_that_dies_is_an_error() {
        let ctx = egui::Context::default();
        let result = |mut job: Job<u32>| {
            let since = std::time::Instant::now();
            loop {
                if let Some(result) = job.take() {
                    assert!(!job.running() && job.take().is_none(), "given once");
                    return result;
                }
                assert!(since.elapsed().as_secs() < 10, "no word of the end");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        assert_eq!(result(Job::start(&ctx, || Ok(7))), Ok(7));
        assert_eq!(result(Job::start(&ctx, || Err("no".into()))), Err("no".into()));
        let died = result(Job::start(&ctx, || panic!("a panic made by a test")));
        assert_eq!(died, Err(crate::live::CRASHED.to_owned()));
    }
}
