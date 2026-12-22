//! The ONNX Runtime execution providers, one row per vendor: the only place that names a vendor.
//!
//! What: for each vendor, its devices, the systems it runs on, the weights it wants, whether batches work on
//! it, the runtime folders of the released zip that have it, and how its `ort` provider is built. Why: the
//! vendors differ by a few lines each, so one table is easier to read and to test than a file per vendor, and
//! `device.rs`, `models.rs`, `solve.rs`, `settings.rs` and `main.rs` read it instead of matching on a vendor.
//! [Claude Sonnet 5.5, 2026-12-18]

use std::path::PathBuf;

use ort::ep::{self, ExecutionProviderDispatch};

use crate::device::Device;

/// The `std::env::consts::OS` of the three systems the program runs on
const EVERYWHERE: &[&str] = &["windows", "linux", "macos"];

/// One vendor's way of running the models. [Claude Sonnet 5.5, 2026-12-18]
pub struct Provider {
    pub vendor: &'static str,
    /// The devices it runs and their names in `--device` and the settings
    pub devices: &'static [(Device, &'static str)],
    /// The device the automatic order tries for this vendor
    pub auto: Device,
    /// The systems (`std::env::consts::OS`) it is offered on; the others never have it
    pub systems: &'static [&'static str],
    /// The automatic order tries it (on the systems above); false: only when asked for, in the settings or by
    /// `--device`
    pub in_auto: bool,
    /// Takes the fp16 weights; false: the fp32 ones (the vendor converts them itself where it can)
    pub fp16: bool,
    /// A session fed batches of images works on it; false: one image at a time
    pub batches: bool,
    /// The folders of the released zip's `runtime` whose ONNX Runtime runs it, the preferred first; none:
    /// the system's ONNX Runtime is the one to use
    pub bundles: &'static [&'static str],
    /// The provider `ort` gets for a device of this row; None: ONNX Runtime's own (the processor)
    pub build: fn(Device) -> Option<ExecutionProviderDispatch>,
    /// What to set up before any thread starts (the environment is read then), if anything
    pub prepare: Option<unsafe fn()>,
}

/// In the order the automatic choice tries them: the processor last, always. [Claude Sonnet 5.5, 2026-12-18]
pub static PROVIDERS: [Provider; 6] = [
    Provider {
        vendor: "Apple Core ML",
        devices: &[(Device::CoreMl, "coreml"), (Device::CoreMlGpu, "coreml-gpu"), (Device::CoreMlNeuralEngine, "coreml-ane")],
        auto: Device::CoreMl,
        systems: &["macos"],
        // Measured on an M2 Max with both models: 34 to 45 ms a frame on Core ML against 29 ms on the processor, and
        // 180 to 191 ms a batch of 8 against 138 ms. Slower than the processor, so it is a choice, not the default
        in_auto: false,
        // Core ML computes in fp16 on the GPU and the Neural Engine by itself from the fp32 model, as OpenVINO does
        fp16: false,
        batches: true,
        // No released zip carries it: the system's ONNX Runtime has the provider (Homebrew's does)
        bundles: &[],
        build: coreml,
        prepare: None,
    },
    Provider {
        vendor: "NVIDIA CUDA",
        devices: &[(Device::Cuda, "cuda")],
        auto: Device::Cuda,
        systems: &["windows", "linux"],
        in_auto: true,
        fp16: true,
        batches: true,
        bundles: &["cuda"],
        build: |_| Some(ep::CUDA::default().build().error_on_failure()),
        prepare: None,
    },
    Provider {
        vendor: "Microsoft DirectML",
        devices: &[(Device::DirectMl, "directml")],
        auto: Device::DirectMl,
        systems: &["windows"],
        in_auto: true,
        fp16: true,
        batches: true,
        bundles: &["directml"],
        build: |_| Some(ep::DirectML::default().build().error_on_failure()),
        prepare: None,
    },
    Provider {
        vendor: "AMD MIGraphX",
        devices: &[(Device::MiGraphX, "migraphx")],
        auto: Device::MiGraphX,
        systems: &["linux"],
        in_auto: true,
        // Converts the fp32 model itself (CUBE_MIGRAPHX_FP16), the fp16 files would not load
        fp16: false,
        // It caches one compiled model per file whatever the batch size: a batch session would load the program
        // of the single image
        batches: false,
        bundles: &[],
        build: migraphx,
        prepare: Some(default_migraphx_cache),
    },
    Provider {
        vendor: "Intel OpenVINO",
        devices: &[(Device::OpenVinoCpu, "openvino-cpu"), (Device::OpenVinoGpu, "openvino-gpu"), (Device::OpenVinoNpu, "openvino-npu")],
        auto: Device::OpenVinoGpu,
        systems: &["windows", "linux"],
        in_auto: true,
        // Runs a GPU or an NPU in fp16 by itself from the fp32 model (its GPU plugin does not compile every fp16
        // conversion of the reader): the same network
        fp16: false,
        batches: true,
        bundles: &["openvino"],
        build: openvino,
        prepare: None,
    },
    Provider {
        vendor: "Processor",
        devices: &[(Device::Cpu, "cpu")],
        auto: Device::Cpu,
        systems: EVERYWHERE,
        in_auto: true,
        fp16: false,
        batches: true,
        // Any of the runtimes runs it, the OpenVINO one is the lightest
        bundles: &["openvino", "directml", "cuda"],
        build: |_| None,
        prepare: None,
    },
];

/// The folders of the released zip's `runtime` the automatic choice looks in, the preferred first: DirectML
/// runs on any graphics card of Windows, so it comes before CUDA. [Claude Sonnet 5.5, 2026-12-18]
pub const AUTO_BUNDLES: [&str; 3] = ["directml", "cuda", "openvino"];

impl Provider {
    /// The provider `ort` gets for `device`, a device of this row. A device of another row is a mistake of the
    /// caller and panics: it would run the wrong backend (said by a Sourcery review). [Claude Sonnet 5.5, 2026-12-22]
    pub fn provider(&self, device: Device) -> Option<ExecutionProviderDispatch> {
        assert!(self.devices.iter().any(|(d, _)| *d == device), "{device:?} is not a device of {}", self.vendor);
        (self.build)(device)
    }

    /// Whether this vendor is tried and offered on `os`
    pub fn on(&self, os: &str) -> bool {
        self.systems.contains(&os)
    }
}

/// What: the devices tried, in order, when none is asked for, on `os`: each vendor that runs there and is in the
/// automatic order once, the processor last. Why: a runtime check on the system's name, not a `cfg`, so one build
/// holds every row and the test reads each system's order; Core ML is left out of it as it measured slower than
/// the processor (see its row). [Claude Sonnet 5.5, 2026-12-22]
pub fn auto_for(os: &str) -> Vec<Device> {
    PROVIDERS.iter().filter(|row| row.on(os) && row.in_auto).map(|row| row.auto).collect()
}

/// The automatic order on this system
pub fn auto() -> Vec<Device> {
    auto_for(std::env::consts::OS)
}

/// What: sets up the vendors that run on this system, to call first thing in `main`, while the program has one
/// thread. Why: MIGraphX reads its cache folder from the environment, which cannot be changed safely later; it is
/// `unsafe` since it sets environment variables, which no other thread may touch meanwhile (a Sourcery review
/// pointed out that a safe function hid that precondition). [Claude Sonnet 5.5, 2026-12-22]
///
/// # Safety
/// No other thread of the process may read or write the environment while it runs.
pub unsafe fn prepare() {
    for row in PROVIDERS.iter().filter(|row| row.on(std::env::consts::OS)) {
        if let Some(prepare) = row.prepare {
            // SAFETY: the caller's promise above
            unsafe { prepare() };
        }
    }
}

/// What: whether MIGraphX runs the fp32 model in fp16 itself: only when CUBE_MIGRAPHX_FP16 is "1". Why: split out
/// of `migraphx` so it is tried without setting the environment. [Claude Sonnet 5.5, 2026-12-18]
fn migraphx_fp16(setting: Option<&str>) -> bool {
    setting == Some("1")
}

/// MIGraphX with the fp16 choice of the environment. [Claude Sonnet 5.5, 2026-12-18]
fn migraphx(_: Device) -> Option<ExecutionProviderDispatch> {
    let fp16 = migraphx_fp16(std::env::var("CUBE_MIGRAPHX_FP16").ok().as_deref());
    Some(ep::MIGraphX::default().with_fp16(fp16).build().error_on_failure())
}

/// OpenVINO on the processor, the GPU or the NPU, named by the device. Compiled models are kept: a GPU or an
/// NPU takes seconds to compile them at each start otherwise. An NPU runs fixed shapes only: compiled again for
/// each batch size met. [Claude Sonnet 5.5, 2026-12-18]
fn openvino(device: Device) -> Option<ExecutionProviderDispatch> {
    let target = device.name().trim_start_matches("openvino-").to_uppercase();
    let cache = cache_dir("cubevision-openvino", std::env::var_os("XDG_CACHE_HOME"), std::env::var_os("HOME"), std::env::temp_dir());
    let openvino = ep::OpenVINO::default().with_device_type(target).with_cache_dir(cache.display());
    let openvino = if device == Device::OpenVinoNpu { openvino.with_dynamic_shapes(false) } else { openvino };
    Some(openvino.build().error_on_failure())
}

/// Core ML on the compute units the device names, in the "NeuralNetwork" model format (`ort`'s default). Why that
/// format: tried on a Mac with Homebrew's ONNX Runtime 1.32, the newer "MLProgram" format fails to build the
/// reader's execution plan (error -14) on every compute unit, the older one loads and runs. Not in the automatic
/// order: on an M2 Max it ran 34 to 45 ms a frame against 29 ms on the processor, so it is chosen in the
/// settings or with `--device coreml`. [Claude Sonnet 5.5, 2026-12-22]
fn coreml(device: Device) -> Option<ExecutionProviderDispatch> {
    let units = match device {
        Device::CoreMlGpu => ep::coreml::ComputeUnits::CPUAndGPU,
        Device::CoreMlNeuralEngine => ep::coreml::ComputeUnits::CPUAndNeuralEngine,
        _ => ep::coreml::ComputeUnits::All,
    };
    Some(ep::CoreML::default().with_compute_units(units).build().error_on_failure())
}

/// What: the folder `name` of a vendor's compiled models: under XDG_CACHE_HOME, else ~/.cache, else the temporary
/// folder (Windows, where it is the user's own). Why apart from its callers: tried without setting the environment.
/// Why not the temporary folder everywhere: on Linux all users share it, so another one could put compiled models there
/// for this program to run. A variable that is empty or no whole path counts as not set, as the XDG rules ask. [Claude Opus 5.6, 2026-12-22]
fn cache_dir(name: &str, xdg_cache_home: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>, temp: PathBuf) -> PathBuf {
    let whole = |folder: Option<std::ffi::OsString>| folder.map(PathBuf::from).filter(|folder| folder.has_root());
    let base = whole(xdg_cache_home).or_else(|| whole(home).map(|home| home.join(".cache"))).unwrap_or(temp);
    base.join(name)
}

/// MIGraphX compiles the models for minutes and saves them to this folder; ONNX Runtime 1.29 writes them to "/"
/// when none is named. Set before any thread starts, as the environment must be. Moved here from `main.rs`.
/// [Claude Sonnet 5.5, 2026-12-18]
///
/// # Safety
/// As `prepare`: no other thread may touch the environment meanwhile.
unsafe fn default_migraphx_cache() {
    if std::env::var_os("ORT_MIGRAPHX_MODEL_CACHE_PATH").is_some() {
        return;
    }
    let dir = cache_dir("cubevision-migraphx", std::env::var_os("XDG_CACHE_HOME"), std::env::var_os("HOME"), std::env::temp_dir());
    // A failure is said, not hidden: without the folder MIGraphX fails later with no clue why
    match std::fs::create_dir_all(&dir) {
        // SAFETY: called first thing in main, while the program has a single thread
        Ok(()) => unsafe { std::env::set_var("ORT_MIGRAPHX_MODEL_CACHE_PATH", &dir) },
        Err(e) => eprintln!("note: cannot create {} ({e}): MIGraphX will not be able to save its compiled models", dir.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a device is in no row or in two, a name is used twice, or a row's automatic device is not one of
    /// its own. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn every_device_is_in_one_row_and_named_once() {
        let devices: Vec<_> = PROVIDERS.iter().flat_map(|row| row.devices.iter().copied()).collect();
        for (i, (device, name)) in devices.iter().enumerate() {
            assert!(devices[..i].iter().all(|(d, n)| d != device && n != name), "{device:?} {name}");
            assert_eq!(device.provider().vendor, PROVIDERS.iter().find(|r| r.devices.contains(&(*device, *name))).unwrap().vendor);
        }
        for row in &PROVIDERS {
            assert!(row.devices.iter().any(|(d, _)| *d == row.auto), "{}", row.vendor);
            assert!(!row.systems.is_empty(), "{}", row.vendor);
        }
    }

    /// Breaks if the automatic order changes unseen on one of the three systems: the vendors that run there, once
    /// each, the processor last, and Core ML never in it (slower than the processor on the Mac measured, so only
    /// asked for) though it is offered on the Mac. [Claude Sonnet 5.5, 2026-12-22]
    #[test]
    fn each_system_has_its_own_automatic_order() {
        use Device::*;
        assert_eq!(auto_for("windows"), [Cuda, DirectMl, OpenVinoGpu, Cpu]);
        assert_eq!(auto_for("linux"), [Cuda, MiGraphX, OpenVinoGpu, Cpu]);
        assert_eq!(auto_for("macos"), [Cpu]);
        assert_eq!(auto().last(), Some(&Cpu));
        assert!(Device::CoreMl.provider().on("macos") && !auto_for("macos").contains(&CoreMl));
    }

    /// Breaks if MIGraphX is given fp16 weights (it converts the fp32 model itself, the fp16 files would not load)
    /// or batches (it caches one compiled model per file), or CUDA and DirectML lose theirs.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_rows_say_what_each_vendor_takes() {
        for (device, fp16, batches) in [
            (Device::Cuda, true, true),
            (Device::DirectMl, true, true),
            (Device::MiGraphX, false, false),
            (Device::OpenVinoCpu, false, true),
            (Device::OpenVinoGpu, false, true),
            (Device::OpenVinoNpu, false, true),
            (Device::CoreMl, false, true),
            (Device::CoreMlGpu, false, true),
            (Device::CoreMlNeuralEngine, false, true),
            (Device::Cpu, false, true),
        ] {
            assert_eq!((device.provider().fp16, device.provider().batches), (fp16, batches), "{device:?}");
        }
    }

    /// Breaks if a vendor without a bundled runtime is given one, or the automatic choice looks in a folder no
    /// row owns. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn bundled_runtimes_are_the_rows_that_have_one() {
        assert!(Device::MiGraphX.provider().bundles.is_empty() && Device::CoreMl.provider().bundles.is_empty());
        for folder in AUTO_BUNDLES {
            assert!(PROVIDERS.iter().any(|row| row.bundles.contains(&folder)), "{folder}");
        }
        assert_eq!(Device::OpenVinoNpu.provider().bundles, ["openvino"]);
        assert_eq!(Device::Cpu.provider().bundles.first(), Some(&"openvino"));
    }

    /// Breaks if MIGraphX's fp16 is switched on by anything but "1", or the processor gets a provider (it must
    /// run without one) or another device gets none. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_provider_is_built_for_each_device_but_the_processor() {
        assert!(migraphx_fp16(Some("1")));
        for setting in [None, Some("0"), Some(""), Some("true")] {
            assert!(!migraphx_fp16(setting), "{setting:?}");
        }
        assert!(Device::Cpu.provider().provider(Device::Cpu).is_none());
        // A device handed to another vendor's row is refused, not built as that vendor's provider
        assert!(std::panic::catch_unwind(|| Device::Cuda.provider().provider(Device::Cpu)).is_err());
        for row in PROVIDERS.iter().filter(|row| row.vendor != "Processor") {
            for (device, _) in row.devices {
                assert!(row.provider(*device).is_some(), "{device:?}");
            }
        }
    }

    /// Breaks if MIGraphX's compiled models go to "/" (where ONNX Runtime puts them with no folder named) instead
    /// of the cache folder, whichever of the variables is set. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn migraphx_caches_under_the_users_cache_folder() {
        let (xdg, home) = (Some("/x".into()), Some("/home/u".into()));
        assert_eq!(
            cache_dir("cubevision-migraphx", xdg.clone(), home.clone(), "/tmp".into()),
            PathBuf::from("/x").join("cubevision-migraphx")
        );
        assert_eq!(
            cache_dir("cubevision-migraphx", None, home.clone(), "/tmp".into()),
            PathBuf::from("/home/u").join(".cache").join("cubevision-migraphx")
        );
        // Not whole paths: as if they were not set
        for xdg in ["", "cache"] {
            let dir = cache_dir("cubevision-migraphx", Some(xdg.into()), home.clone(), "/tmp".into());
            assert_eq!(dir, PathBuf::from("/home/u").join(".cache").join("cubevision-migraphx"), "{xdg:?}");
        }
        assert_eq!(cache_dir("cubevision-migraphx", None, None, "/tmp".into()), PathBuf::from("/tmp").join("cubevision-migraphx"));
    }
}
