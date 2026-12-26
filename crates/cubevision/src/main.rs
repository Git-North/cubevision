//! cubevision: a Rubik's Cube read from a video or a camera

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use cube_capture::CameraRequest;
use cube_infer::device::Device;
use cube_infer::models::Models;
use cubevision::app::{self, First, Start};
use cubevision::colours::{colour, hold};
use cubevision::live::{LiveOptions, Source};
use cubevision::saving::Saver;
use cubevision::settings::{self, Engine};
use cubevision::solve::{Progress, Request, solve};
use cubevision::window::Snapshot;
use serde_json::json;

#[derive(Parser)]
#[command(name = "cubevision", version, about = "Reads a Rubik's Cube from a camera or a video")]
struct Cli {
    /// Without a command: the window, on its first screen
    #[command(subcommand)]
    command: Option<Command>,
    /// Folder with the models (default: `models` next to the program if it exists, otherwise your data folder)
    #[arg(long, env = "CUBE_MODELS")]
    models: Option<PathBuf>,
    #[arg(long, value_name = "PNG", hide = true)]
    screenshot: Option<PathBuf>,
    #[arg(long, default_value_t = 4.0, hide = true)]
    after: f64,
    /// Opens the window on this video being read, with --try-scramble (to check that screen unattended)
    #[arg(long, value_name = "VIDEO", hide = true, requires = "try_scramble")]
    try_video: Option<PathBuf>,
    #[arg(long, value_name = "SCRAMBLE", hide = true)]
    try_scramble: Option<String>,
    /// With --try-video: the screenshot is of the reading, not of the replay
    #[arg(long, hide = true)]
    try_reading: bool,
    /// Opens the live screen as it is with a cube mixed so in front of the camera (to look at it without one)
    #[arg(long, value_name = "SCRAMBLE", hide = true)]
    try_live: Option<String>,
    /// Opens the cube builder with a cube mixed so
    #[arg(long, value_name = "SCRAMBLE", hide = true, conflicts_with = "try_live")]
    try_build: Option<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Follow a cube in front of the camera and write down its moves
    Live(LiveArgs),
    /// Read the moves of a solve from its video and scramble, and play them on a 3D cube
    Video(VideoArgs),
    /// Take labelled pictures of your cube, for training the reader
    Label(LabelArgs),
    /// Check whether the models run on this computer, how fast they are, and what the camera delivers
    Check(CheckArgs),
    /// Download the models and check the files
    FetchModels(FetchArgs),
    /// Measure how long each step takes on a video
    Bench(BenchArgs),
    /// Compare the moves read from a computer-made video with the real ones
    Eval(EvalArgs),
    /// Check whether GStreamer works, and how to install it if it doesn't
    Needs,
    /// Run a local API that a timer can use to read each solve through the camera
    Serve(ServeArgs),
}

#[derive(clap::Args)]
struct ServeArgs {
    /// The port, on 127.0.0.1
    #[arg(long, default_value_t = 4731)]
    port: u16,
    /// Web page allowed to use it, given as its origin (http://localhost:4730). Can be repeated; "*" allows any page
    #[arg(long = "allow-origin", default_values_t = ["http://localhost:4730".to_string(), "http://localhost:5173".to_string()])]
    origins: Vec<String>,
    /// Which camera: /dev/video<N>
    #[arg(long, default_value_t = 0)]
    camera: u32,
    /// The size and rate asked of the camera
    #[arg(long, default_value_t = 1920)]
    width: u32,
    #[arg(long, default_value_t = 1080)]
    height: u32,
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// Part of the frame to read, as W:H:X:Y (default: the whole frame, scaled to 1280 wide)
    #[arg(long)]
    crop: Option<String>,
    /// Camera controls set with v4l2-ctl before it opens, as name=value,name=value
    #[arg(long)]
    controls: Option<String>,
    /// Use a video instead of the camera
    #[arg(long, value_name = "VIDEO")]
    source: Option<PathBuf>,
    #[command(flatten)]
    shared: Shared,
}

#[derive(clap::Args, Default)]
struct Shared {
    /// Save a picture of the window after --after seconds and close it (to check it unattended)
    #[arg(long, value_name = "PNG", hide = true)]
    screenshot: Option<PathBuf>,
    #[arg(long, default_value_t = 6.0, hide = true)]
    after: f64,
    /// Where the models run: cpu, cuda, directml, openvino-cpu, openvino-gpu, openvino-npu, migraphx, coreml, coreml-gpu, coreml-ane (default: the first that works)
    #[arg(long)]
    device: Option<Device>,
    /// Folder with the models (default: `models` next to the program if it exists, otherwise your data folder)
    #[arg(long, env = "CUBE_MODELS")]
    models: Option<PathBuf>,
}

#[derive(clap::Args)]
struct LabelArgs {
    /// The session's folder (default: cubevision-labels/session-<time> in the current folder)
    #[arg(long)]
    out: Option<PathBuf>,
    /// Note saved with the pictures: the room, the lighting, the cube
    #[arg(long, default_value = "")]
    note: String,
    /// Number of scrambling moves in a sequence. The same number undoes them
    #[arg(long, default_value_t = 20)]
    length: usize,
    /// Seed for choosing the moves (default: the current time)
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long, hide = true)]
    auto: Option<f64>,
    #[command(flatten)]
    camera: LiveArgs,
}

#[derive(clap::Args)]
struct FetchArgs {
    /// The folder to fill (default: `models` next to the program if it is there, else in the user's data folder)
    #[arg(long, env = "CUBE_MODELS")]
    models: Option<PathBuf>,
    /// Where the models' zip is
    #[arg(long, default_value = cubevision::fetch::URL)]
    url: String,
}

#[derive(clap::Args)]
struct BenchArgs {
    /// A video of a solve
    video: PathBuf,
    /// Its scramble
    #[arg(long)]
    scramble: String,
    #[command(flatten)]
    shared: Shared,
}

#[derive(clap::Args)]
struct EvalArgs {
    /// A synthetic solve's video
    video: PathBuf,
    /// Its truth (default: the video's name with .truth.json)
    #[arg(long)]
    truth: Option<PathBuf>,
    #[command(flatten)]
    shared: Shared,
}

#[derive(clap::Args)]
struct CheckArgs {
    /// How many seconds to time the models and read the camera
    #[arg(long, default_value_t = 10.0)]
    seconds: f64,
    /// Also run the models on the camera's picture, like live mode
    #[arg(long)]
    with_camera: bool,
    /// Which camera: 0 is the system's first
    #[arg(long, default_value_t = 0)]
    camera: u32,
    /// With the camera, save the clearest picture of the cube to this PNG
    #[arg(long, value_name = "PNG")]
    save_crop: Option<PathBuf>,
    #[command(flatten)]
    shared: Shared,
}

#[derive(clap::Args, Default)]
struct LiveArgs {
    /// Which camera: 0 is the system's first
    #[arg(long, default_value_t = 0)]
    camera: u32,
    /// Size and frame rate to ask the camera for. It uses the closest it has
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    /// Default: 60 for live mode, which reads them all only while it helps, and 30 for labelling
    #[arg(long)]
    fps: Option<u32>,
    /// Use a video instead of the camera
    #[arg(long, value_name = "VIDEO")]
    source: Option<PathBuf>,
    /// The scramble the cube starts from, held white on top and green in front (default: solved)
    #[arg(long, value_name = "SCRAMBLE", hide = true)]
    from: Option<String>,
    #[command(flatten)]
    shared: Shared,
}

#[derive(clap::Args)]
struct VideoArgs {
    /// The video of the solve
    video: PathBuf,
    /// The scramble, in WCA notation
    #[arg(long)]
    scramble: String,
    /// Colour on top when scrambling
    #[arg(long, default_value = "white")]
    top: String,
    /// Colour in front when scrambling
    #[arg(long, default_value = "green")]
    front: String,
    /// Colour of the cross (default: found from the solve)
    #[arg(long)]
    cross: Option<String>,
    /// Print the result as JSON, without opening a window
    #[arg(long)]
    json: bool,
    /// Print the result as text, without opening a window
    #[arg(long)]
    no_window: bool,
    /// Read frame by frame and look for the cube only in every Nth frame (default: every frame, in batches)
    #[arg(long, value_name = "FRAMES")]
    detect_every: Option<u32>,
    /// Also save what was read from each frame to this JSON file
    #[arg(long, value_name = "FILE")]
    dump: Option<PathBuf>,
    #[command(flatten)]
    shared: Shared,
}

/// The models' folder: the one named, else the default one (see `fetch::folder`)
fn models_dir(named: &Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = named {
        return Ok(dir.clone());
    }
    let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from));
    let data = cubevision::platform::data_dir(std::env::consts::OS, |name| std::env::var_os(name));
    cubevision::fetch::folder(beside.as_deref(), data.as_deref())
        .context("there's no default folder for the models here. Choose one with --models")
}

/// What: the engine whose bundled runtime runs this device (None: none does, the system's is left to load).
/// Why: asked of the table: an engine is the one whose device is in the same row, and a row with no `bundles`
/// (MIGraphX, CoreML) has none; split out of `point_at_runtime` so it is tried alone. [Claude Sonnet 5.5, 2026-12-18]
fn engine_of(device: Option<Device>) -> Option<Engine> {
    let Some(device) = device else { return Some(Engine::Auto) };
    let row = device.provider();
    Engine::ALL.into_iter().find(|engine| engine.device().is_some_and(|d| std::ptr::eq(d.provider(), row)) && !row.bundles.is_empty())
}

/// The ONNX Runtime of the program's own `runtime` folder that runs this device, unless one is named already
/// (`ORT_DYLIB_PATH`): a command needs no script to set it
fn point_at_runtime(device: Option<Device>) {
    if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|path| !path.is_empty()) {
        return;
    }
    let Some(engine) = engine_of(device) else { return };
    if let Some(beside) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.to_path_buf())) {
        settings::point_at(engine, &beside);
    }
}

fn load(shared: &Shared) -> Result<Models> {
    point_at_runtime(shared.device);
    let models = Models::load(&models_dir(&shared.models)?, shared.device)?;
    if let Some(why) = &models.fallback {
        eprintln!("note: {why}");
    }
    Ok(models)
}

fn video(args: &VideoArgs) -> Result<bool> {
    cubevision::colours::scramble(&args.scramble)?;
    let request = Request {
        video: args.video.clone(),
        scramble: args.scramble.clone(),
        hold: hold(colour(&args.top)?, colour(&args.front)?)?,
        cross: args.cross.as_deref().map(colour).transpose()?,
        detect_every: args.detect_every,
        dump: args.dump.clone(),
    };
    point_at_runtime(args.shared.device);
    // A long video takes a while: how far the reading is, every second, on the error stream
    let mut told = Instant::now();
    let mut progress = |now: Progress| {
        match now {
            Progress::Reading { read, all } if told.elapsed().as_secs_f64() >= 1.0 => {
                told = Instant::now();
                match all {
                    Some(all) => eprintln!("reading: {read} of {all} frames"),
                    None => eprintln!("reading: {read} frames"),
                }
            }
            Progress::Decoding { read, seconds } => eprintln!("read {read} frames in {seconds:.1} s; finding the moves…"),
            _ => {}
        }
        true
    };
    let found =
        solve(&request, &models_dir(&args.shared.models)?, args.shared.device, &mut progress)?.context("the reading was stopped")?;
    if let Some(why) = &found.note {
        eprintln!("note: {why}");
    }
    let (info, result) = (&found.info, &found.result);
    if args.json {
        let mut out = json!({
            "video": { "file": args.video.display().to_string(), "width": info.width, "height": info.height, "fps": info.fps, "codec": info.codec, "mirrored": found.mirrored },
            "device": found.device,
            "scramble": args.scramble,
            "cubeFound": found.found,
            "seconds": { "read": found.read_seconds, "decode": found.decode_seconds },
            "warning": found.warning,
        });
        let fields = out.as_object_mut().unwrap();
        for (key, value) in cubevision::json::result(result, found.mismatch).as_object().unwrap() {
            fields.insert(key.clone(), value.clone());
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "{}: {}×{} at {:.2} fps{}",
            args.video.display(),
            info.width,
            info.height,
            info.fps,
            if found.mirrored { ", mirrored" } else { "" }
        );
        println!("read on {} in {:.1} s, decoded in {:.1} s", found.device, found.read_seconds, found.decode_seconds);
        println!("frames read: {} of {} (cube found in {})", result.read_frames, result.frames, found.found);
        if !found.mismatch {
            let r = &result.reconstruction;
            println!("solution ({} moves, {:.2} s, {:.2} turns a second):", r.moves, r.time / 1000.0, r.tps);
            for step in &r.splits {
                println!("  {:<6} {:>6.2} s  {}", format!("{:?}", step.phase).to_lowercase(), step.duration / 1000.0, step.alg);
            }
            println!("{}", cubevision::replay::stillness(r));
            println!("stickers read that fit the moves: {:.1} %", result.agreement * 100.0);
        }
    }
    if let Some(warning) = found.warning {
        eprintln!("warning: {warning}");
    }
    let solved = result.solved;
    if !args.json && !args.no_window && !found.mismatch {
        // With --json or --no-window it is a tool for a script, which leaves nothing behind. [Claude Opus 5.6, 2026-12-25]
        match cubevision::finished::of_video(&request, &found) {
            Some(Ok(solve)) => {
                if let Some(saver) = Saver::usual(|told| eprintln!("saved solves: {told}")) {
                    saver.save(solve);
                    saver.finish();
                }
            }
            Some(Err(e)) => eprintln!("note: the solve was not saved: {e:#}"),
            None => {}
        }
        let snapshot = Snapshot::new(args.shared.screenshot.clone(), args.shared.after);
        let shown = app::shown(&request, found, snapshot);
        app::run(Start {
            models: models_dir(&args.shared.models)?,
            first: Some(First::Replay(Box::new(shown))),
            snapshot: Snapshot::default(),
            screen: Snapshot::default(),
        })?;
    }
    Ok(solved)
}

fn live(args: &LiveArgs) -> Result<bool> {
    let source = match &args.source {
        Some(video) => Source::Video(video.clone()),
        None => Source::Camera(CameraRequest {
            index: args.camera,
            width: args.width,
            height: args.height,
            fps: args.fps.unwrap_or(cubevision::pace::QUICK),
        }),
    };
    point_at_runtime(args.shared.device);
    let models = models_dir(&args.shared.models)?;
    let options = LiveOptions {
        source,
        models: models.clone(),
        device: args.shared.device,
        mirror: Arc::new(AtomicBool::new(true)),
        // The window gives its own, as saved
        look: Arc::default(),
        compare: Arc::default(),
        start: args.from.clone(),
        choices: cubevision::choices::Choices::file(),
        light: cubevision::lamp::file(),
        // The window's own
        saver: None,
        snapshot: Snapshot::new(args.shared.screenshot.clone(), args.shared.after),
    };
    app::run(Start { models, first: Some(First::Live(options)), snapshot: Snapshot::default(), screen: Snapshot::default() })?;
    Ok(true)
}

fn label(args: &LabelArgs) -> Result<bool> {
    let live = &args.camera;
    let source = match &live.source {
        Some(video) => Source::Video(video.clone()),
        None => Source::Camera(CameraRequest {
            index: live.camera,
            width: live.width,
            height: live.height,
            fps: live.fps.unwrap_or(CameraRequest::default().fps),
        }),
    };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("cubevision-labels").join(format!("session-{now}")));
    point_at_runtime(live.shared.device);
    let models = models_dir(&live.shared.models)?;
    let options = cubevision::label_window::LabelOptions {
        source,
        models: models.clone(),
        device: live.shared.device,
        out,
        seed: args.seed.unwrap_or(now),
        length: args.length,
        note: args.note.clone(),
        auto: args.auto,
        snapshot: Snapshot::new(live.shared.screenshot.clone(), live.shared.after),
    };
    app::run(Start { models, first: Some(First::Label(options)), snapshot: Snapshot::default(), screen: Snapshot::default() })?;
    Ok(true)
}

fn run() -> Result<bool> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Video(args)) => video(&args),
        Some(Command::Live(args)) => live(&args),
        Some(Command::Label(args)) => label(&args),
        Some(Command::FetchModels(args)) => {
            cubevision::fetch::fetch(&models_dir(&args.models)?, &args.url)?;
            Ok(true)
        }
        Some(Command::Bench(args)) => {
            cubevision::tools::bench(&args.video, &args.scramble, load(&args.shared)?)?;
            Ok(true)
        }
        Some(Command::Eval(args)) => {
            let truth = args.truth.clone().unwrap_or_else(|| args.video.with_extension("truth.json"));
            cubevision::tools::eval(&args.video, &truth, load(&args.shared)?)
        }
        // Exit 3 when GStreamer cannot be used: the first thing that fails on a PC that lacks it, so it is a test's
        Some(Command::Needs) => {
            // One check, for the text and the exit status both: two could disagree if GStreamer appeared between them.
            // [Claude Sonnet 5.5, 2026-12-22]
            let problem = cubevision::needs::gstreamer_problem();
            match &problem {
                None => println!("GStreamer: ready"),
                Some(problem) => {
                    println!("GStreamer: {problem}");
                    println!("To install it: {}", cubevision::needs::gstreamer_command());
                }
            }
            Ok(problem.is_none())
        }
        Some(Command::Serve(args)) => {
            let camera = cubevision::serve::CameraConfig {
                index: args.camera,
                width: args.width,
                height: args.height,
                fps: args.fps,
                crop: args.crop.as_deref().map(cubevision::serve::parse_crop).transpose()?,
                controls: args.controls.clone(),
                source: args.source.clone(),
            };
            let options = cubevision::serve::ServeOptions { port: args.port, origins: args.origins.clone(), camera };
            cubevision::serve::serve(load(&args.shared)?, options)?;
            Ok(true)
        }
        Some(Command::Check(args)) => {
            point_at_runtime(args.shared.device);
            let models = cubevision::check::models(&models_dir(&args.shared.models)?, args.shared.device, args.seconds)?;
            if args.with_camera {
                cubevision::check::camera(
                    models,
                    &CameraRequest { index: args.camera, ..CameraRequest::default() },
                    args.seconds,
                    args.save_crop.as_deref(),
                )?;
            }
            Ok(true)
        }
        None => {
            cubevision::platform::leave_own_console();
            let snapshot = Snapshot::new(cli.screenshot, cli.after);
            let first = cli.try_video.zip(cli.try_scramble).map(|(video, scramble)| {
                point_at_runtime(None);
                First::Read(Request::new(video, scramble), None)
            });
            let replay = first.is_some() && !cli.try_reading;
            let first = first.or(cli.try_live.map(|scramble| First::TryLive(cube_core::Cube::solved().apply(&scramble))));
            let first = first.or(cli.try_build.map(First::TryBuild));
            // The picture of whatever the window shows, or the replay's own
            let (shell, screen) = if !replay { (snapshot, Snapshot::default()) } else { (Snapshot::default(), snapshot) };
            app::run(Start { models: models_dir(&cli.models)?, first, snapshot: shell, screen })?;
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    // SAFETY: first thing in the program, while it has a single thread
    unsafe { cube_infer::providers::prepare() };
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        // Read, but not to a solved cube (2 is the command line's own, for a usage error)
        Ok(false) => ExitCode::from(3),
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if MIGraphX is given a bundled runtime (none has it), or another device loses its own.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn migraphx_uses_the_systems_runtime() {
        assert_eq!(engine_of(Some(Device::MiGraphX)), None);
        assert_eq!(engine_of(None), Some(Engine::Auto));
        assert_eq!(engine_of(Some(Device::Cpu)), Some(Engine::Cpu));
        assert_eq!(engine_of(Some(Device::Cuda)), Some(Engine::Cuda));
        assert_eq!(engine_of(Some(Device::DirectMl)), Some(Engine::DirectMl));
        assert_eq!(engine_of(Some(Device::OpenVinoNpu)), Some(Engine::IntelGpu));
    }
}
