//! The window: what its screens share

use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use eframe::{egui, egui_wgpu};

/// A picture of the window saved once it has run for some seconds, then the window closed: to check what it
/// shows without anyone in front of it
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub file: Option<PathBuf>,
    pub after: f64,
    asked: bool,
}

impl Snapshot {
    pub fn new(file: Option<PathBuf>, after: f64) -> Self {
        Snapshot { file, after, asked: false }
    }

    /// To call at each frame
    pub fn tick(&mut self, ctx: &egui::Context) {
        let Some(file) = &self.file else { return };
        let taken = ctx.input(|i| {
            i.events.iter().find_map(|event| match event {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = taken {
            if let Err(e) = save(file, &image) {
                eprintln!("error: {e:#}");
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else if !self.asked && ctx.input(|i| i.time) >= self.after {
            self.asked = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        }
        ctx.request_repaint();
    }
}

fn save(file: &std::path::Path, image: &egui::ColorImage) -> Result<()> {
    let out = std::io::BufWriter::new(std::fs::File::create(file)?);
    let mut encoder = png::Encoder::new(out, image.width() as u32, image.height() as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
    encoder.write_header()?.write_image_data(&data)?;
    Ok(())
}

/// Opens the window and runs the app until it is closed
pub fn run(title: &str, size: [f32; 2], app: impl FnOnce(&eframe::CreationContext) -> Box<dyn eframe::App> + 'static) -> Result<()> {
    if let Some(why) = crate::platform::window_problem() {
        bail!("the window cannot be opened: {why}");
    }
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(size).with_min_inner_size([900.0, 600.0]).with_title(title),
        ..Default::default()
    };
    if let egui_wgpu::WgpuSetup::CreateNew(new) = &mut options.wgpu_options.wgpu_setup {
        new.instance_descriptor.backends = usable(&new.instance_descriptor, opengl_starts);
    }
    // eframe's own setting: the cube's pipeline must draw into a pass of the same sample count
    let samples = u32::from(options.multisampling).max(1);
    eframe::run_native(
        title,
        options,
        Box::new(move |cc| {
            crate::theme::install(&cc.egui_ctx);
            // The cube is drawn by the GPU through the window's own wgpu device; no such device, the painter does it.
            // Why here: every screen's window starts through this function. [Claude Sonnet 5.5, 2026-12-18]
            if let Some(state) = &cc.wgpu_render_state {
                cube_view::gpu::init(&cc.egui_ctx, state, samples);
            }
            Ok(app(cc))
        }),
    )
    .map_err(told)
}

/// What is said when the window did not open. Why the graphics have words of their own: what wgpu says of a computer without
/// a driver ("any enabled backend: {}") helps nobody. [Claude Opus 5.6, 2026-12-23]
fn told(error: eframe::Error) -> anyhow::Error {
    match error {
        eframe::Error::Wgpu(why) => {
            anyhow!("the window could not be opened: no graphics driver can draw it. {} ({why})", crate::platform::graphics_advice())
        }
        other => anyhow!("the window could not be opened: {}", without_source(&other.to_string())),
    }
}

/// winit's errors start with the file and line of its own source they come from: what follows is the error.
/// [Claude Opus 5.6, 2026-12-23]
fn without_source(said: &str) -> &str {
    said.split_once(".rs:").map_or(said, |(_, rest)| rest.trim_start_matches(|c: char| c.is_ascii_digit()).trim_start_matches(": "))
}

/// What: the ways to draw that wgpu may try, without OpenGL where only trying it would end the program. Why: on a Linux with
/// libEGL but no OpenGL driver behind it wgpu panics, though Vulkan would have drawn the window. Not asked where OpenGL is not
/// wanted, nor on the systems it was not seen on. [Claude Opus 5.6, 2026-12-23]
fn usable(wanted: &wgpu::InstanceDescriptor, starts: impl FnOnce(wgpu::InstanceDescriptor) -> bool) -> wgpu::Backends {
    let opengl = wgpu::Backends::GL;
    let asked = crate::platform::OPENGL_MAY_PANIC && wanted.backends.contains(opengl);
    if asked && !starts(wgpu::InstanceDescriptor { backends: opengl, ..wanted.clone() }) {
        return wanted.backends - opengl;
    }
    wanted.backends
}

/// Whether wgpu gets through starting OpenGL. Its panic is caught, and not printed: the window opens all the same.
/// [Claude Opus 5.6, 2026-12-23]
fn opengl_starts(opengl: wgpu::InstanceDescriptor) -> bool {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| ()));
    let started = std::panic::catch_unwind(|| drop(wgpu::Instance::new(&opengl))).is_ok();
    std::panic::set_hook(hook);
    started
}

/// What a screen asks for once it has drawn itself
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Stay,
    /// Back to the first screen
    Home,
}

/// One of the window's screens: a mode, running
pub trait Screen {
    /// Draws the screen for this frame of the window
    fn show(&mut self, ctx: &egui::Context) -> Next;
    /// Told before each frame whether nobody can see the window. [Claude Opus 5.6, 2026-12-26]
    fn hidden(&mut self, _hidden: bool) {}
    /// The screen is left: what it started (a camera, a thread) is let go
    fn leave(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a computer without a graphics driver is told only what wgpu calls it. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn no_graphics_driver_is_explained() {
        let said = told(eframe::Error::Wgpu(egui_wgpu::WgpuError::NoSurfaceFormatsAvailable)).to_string();
        assert!(said.contains("no graphics driver") && said.contains(crate::platform::graphics_advice()), "{said}");
        let winits = "winit EventLoopError: os error at /src/linux/mod.rs:788: Failed to open connection to X server";
        assert_eq!(without_source(winits), "Failed to open connection to X server");
        assert_eq!(without_source("no source: named"), "no source: named");
    }

    /// Breaks if OpenGL is still tried where that ends the program, or given up where it starts. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn opengl_is_left_out_only_where_it_cannot_start() {
        let all = wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN | wgpu::Backends::GL, ..Default::default() };
        let left = if crate::platform::OPENGL_MAY_PANIC { wgpu::Backends::VULKAN } else { all.backends };
        assert_eq!(usable(&all, |opengl| opengl.backends != wgpu::Backends::GL), left);
        assert_eq!(usable(&all, |_| true), all.backends);
        let vulkan = wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() };
        assert_eq!(usable(&vulkan, |_| panic!("asked for nothing")), wgpu::Backends::VULKAN);
        assert!(opengl_starts(wgpu::InstanceDescriptor { backends: wgpu::Backends::empty(), ..Default::default() }));
    }
}
