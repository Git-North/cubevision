//! What the window remembers from one start to the next (the engine, the camera, the last scramble), and the
//! engines an install can run the models on

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use cube_infer::device::Device;
use cube_infer::providers::AUTO_BUNDLES;
use serde_json::{Value, json};

use crate::cubes::Second;

/// Where the models run, as the window offers it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// The first device that works
    Auto,
    CoreMl,
    DirectMl,
    IntelGpu,
    IntelCpu,
    Cuda,
    Cpu,
}

impl Engine {
    pub const ALL: [Engine; 7] =
        [Engine::Auto, Engine::CoreMl, Engine::DirectMl, Engine::IntelGpu, Engine::IntelCpu, Engine::Cuda, Engine::Cpu];

    /// Its name in the settings' file
    pub fn key(self) -> &'static str {
        match self {
            Engine::Auto => "auto",
            Engine::CoreMl => "coreml",
            Engine::DirectMl => "directml",
            Engine::IntelGpu => "openvino-gpu",
            Engine::IntelCpu => "openvino-cpu",
            Engine::Cuda => "cuda",
            Engine::Cpu => "cpu",
        }
    }

    pub fn of(key: &str) -> Option<Engine> {
        Engine::ALL.into_iter().find(|engine| engine.key() == key)
    }

    /// What: its name in the window, on `os`. Why the system: the processor alone is the slow choice next to a PC's
    /// graphics card, and quick enough for live mode on a Mac (see Core ML's row in `providers.rs`). [Claude Opus 5.6, 2026-12-24]
    pub fn label(self, os: &str) -> &'static str {
        match self {
            Engine::Cpu if os == "macos" => "Processor",
            Engine::Auto => "Automatic",
            Engine::CoreMl => "Apple graphics and Neural Engine (Core ML)",
            Engine::DirectMl => "Graphics card (DirectML)",
            Engine::IntelGpu => "Intel graphics (OpenVINO)",
            Engine::IntelCpu => "Processor (OpenVINO)",
            Engine::Cuda => "NVIDIA graphics (CUDA)",
            Engine::Cpu => "Processor alone (slow)",
        }
    }

    /// What: what helps to choose among the engines of `os`. Why: the window told a Mac's or a Linux user of DirectML,
    /// which they cannot have. [Claude Opus 5.6, 2026-12-22]
    pub fn advice(os: &str) -> &'static str {
        match os {
            "windows" => "Intel graphics are fastest with OpenVINO, other graphics cards with DirectML.",
            "macos" => {
                "On an M2 Max, Core ML was more than twice as fast as the processor. To compare on your Mac, look at the time per frame that each mode shows."
            }
            _ => "Use CUDA for NVIDIA graphics, OpenVINO for Intel and MIGraphX for AMD. Each one needs its own build of ONNX Runtime.",
        }
    }

    /// The device asked of the models; None: the first that works
    pub fn device(self) -> Option<Device> {
        match self {
            Engine::Auto => None,
            Engine::CoreMl => Some(Device::CoreMl),
            Engine::DirectMl => Some(Device::DirectMl),
            Engine::IntelGpu => Some(Device::OpenVinoGpu),
            Engine::IntelCpu => Some(Device::OpenVinoCpu),
            Engine::Cuda => Some(Device::Cuda),
            Engine::Cpu => Some(Device::Cpu),
        }
    }

    /// What: the folders of `runtime` whose ONNX Runtime runs it, the preferred one first: the table's `bundles`
    /// of its device's row, and for the automatic choice `AUTO_BUNDLES`. Why: the vendors' folders are named in
    /// `providers.rs` only. [Claude Sonnet 5.5, 2026-12-18]
    fn folders(self) -> &'static [&'static str] {
        match self.device() {
            Some(device) => device.provider().bundles,
            None => &AUTO_BUNDLES,
        }
    }

    /// Whether `os` (`std::env::consts::OS`) has it: the automatic choice and the processor everywhere, a
    /// vendor's engine where the table has the vendor
    fn on(self, os: &str) -> bool {
        self.device().is_none_or(|device| device.provider().on(os))
    }
}

/// What: the name of the ONNX Runtime library on this system. Why: the system's own prefix and suffix, from
/// `cube-infer`, not a `cfg` per system. [Claude Sonnet 5.5, 2026-12-18]
pub fn library_name() -> String {
    cube_infer::models::library_name()
}

/// The ONNX Runtime an engine runs on, in the `runtime` folder beside the program (the released zip has one
/// folder per runtime); None: there is none there, the one the system names is used
pub fn library(engine: Engine, beside: &Path) -> Option<PathBuf> {
    engine.folders().iter().map(|folder| beside.join("runtime").join(folder).join(library_name())).find(|file| file.is_file())
}

/// The engines offered: with a `runtime` folder beside the program, those it holds a runtime for; without one
/// (a build run from its sources), those the table has for `os` (`std::env::consts::OS`). Both only keep the
/// engines the table has for `os`: a runtime folder of a vendor that is not on this system is not offered (said by
/// a Sourcery review). An engine with no folder of its own in the table (Core ML) runs on the system's ONNX Runtime
/// and is offered with a `runtime` folder too, or a packaged install could not choose it. [Claude Sonnet 5.5, 2026-12-22]
pub fn engines(beside: &Path, os: &str) -> Vec<Engine> {
    let released = beside.join("runtime").is_dir();
    let has_runtime = |engine: Engine| engine.folders().is_empty() || library(engine, beside).is_some();
    Engine::ALL.into_iter().filter(|&engine| engine.on(os) && (!released || has_runtime(engine))).collect()
}

/// The engine of a first start: Intel graphics run the models about twice as fast with OpenVINO as with DirectML
pub fn first_engine(offered: &[Engine], intel_graphics: bool) -> Engine {
    let wanted = if intel_graphics { [Engine::IntelGpu, Engine::DirectMl] } else { [Engine::DirectMl, Engine::Auto] };
    wanted.into_iter().find(|engine| offered.contains(engine)).or(offered.first().copied()).unwrap_or(Engine::Auto)
}

/// Points this process at an engine's runtime, when the program has one beside it: to call before the models
/// are first loaded. The library it will load, if it is one of the program's.
pub fn point_at(engine: Engine, beside: &Path) -> Option<PathBuf> {
    let file = library(engine, beside)?;
    let folder = file.parent()?.to_path_buf();
    let mut path = vec![folder];
    path.extend(std::env::var_os("PATH").iter().flat_map(std::env::split_paths));
    // SAFETY: called from the window's thread before any model is loaded; the reading threads start after
    unsafe {
        std::env::set_var("ORT_DYLIB_PATH", &file);
        if let Ok(joined) = std::env::join_paths(path) {
            std::env::set_var("PATH", joined);
        }
    }
    Some(file)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// None: not chosen yet
    pub engine: Option<Engine>,
    pub camera: u32,
    /// The camera shown as a mirror
    pub mirror: bool,
    /// Stickers compared with each other in a strongly coloured light (`cube_infer::relative`). [Claude Opus 5.6, 2026-12-26]
    pub compare: bool,
    /// The cube on screen turns as the one in the hands; the second cube beside it
    pub spin: bool,
    pub second: Second,
    /// The last video's scramble and folder, the last labelling note
    pub scramble: String,
    pub folder: Option<PathBuf>,
    pub note: String,
    /// Whether finished solves are saved, and how much repair data their backups get, percent
    pub save_solves: bool,
    pub repair: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            engine: None,
            camera: 0,
            mirror: true,
            // Off: only tried on drawn cubes so far
            compare: false,
            spin: true,
            second: Second::None,
            scramble: String::new(),
            folder: None,
            note: String::new(),
            save_solves: true,
            repair: 10.0,
        }
    }
}

impl Settings {
    /// The settings' file: `CUBEVISION_SETTINGS` when set, else `cubevision/settings.json` in the user's
    /// configuration folder
    pub fn file() -> Option<PathBuf> {
        if let Some(file) = std::env::var_os("CUBEVISION_SETTINGS").filter(|f| !f.is_empty()) {
            return Some(PathBuf::from(file));
        }
        let base = if cfg!(windows) {
            std::env::var_os("APPDATA").map(PathBuf::from)
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .filter(|dir| !dir.is_empty())
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        };
        Some(base?.join("cubevision").join("settings.json"))
    }

    /// The settings a file holds; what it lacks, or a file that cannot be read, gives the defaults
    pub fn load(file: &Path) -> Settings {
        let read = std::fs::read_to_string(file).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
        let Some(value) = read else { return Settings::default() };
        let base = Settings::default();
        let text = |key: &str| value[key].as_str().map(str::to_owned);
        Settings {
            engine: value["engine"].as_str().and_then(Engine::of),
            camera: value["camera"].as_u64().map_or(base.camera, |index| index as u32),
            mirror: value["mirror"].as_bool().unwrap_or(base.mirror),
            compare: value["compare"].as_bool().unwrap_or(base.compare),
            spin: value["spin"].as_bool().unwrap_or(base.spin),
            second: value["second"].as_str().and_then(Second::of).unwrap_or(base.second),
            scramble: text("scramble").unwrap_or_default(),
            folder: text("folder").map(PathBuf::from),
            note: text("note").unwrap_or_default(),
            save_solves: value["saveSolves"].as_bool().unwrap_or(base.save_solves),
            repair: value["repair"].as_f64().filter(|share| *share >= 0.0).unwrap_or(base.repair),
        }
    }

    pub fn save(&self, file: &Path) -> Result<()> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let value = json!({
            "engine": self.engine.map(Engine::key),
            "camera": self.camera,
            "mirror": self.mirror,
            "compare": self.compare,
            "spin": self.spin,
            "second": self.second.key(),
            "scramble": self.scramble,
            "folder": self.folder.as_ref().map(|folder| folder.display().to_string()),
            "note": self.note,
            "saveSolves": self.save_solves,
            "repair": self.repair,
        });
        std::fs::write(file, serde_json::to_string_pretty(&value)?).with_context(|| format!("writing {}", file.display()))
    }
}
