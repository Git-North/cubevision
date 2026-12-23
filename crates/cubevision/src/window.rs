//! The window: what its screens share

use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use eframe::egui;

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
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(size).with_min_inner_size([900.0, 600.0]).with_title(title),
        ..Default::default()
    };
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
        other => anyhow!("the window could not be opened: {other}"),
    }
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
    /// The screen is left: what it started (a camera, a thread) is let go
    fn leave(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a computer without a graphics driver is told only what wgpu calls it. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn no_graphics_driver_is_explained() {
        let said = told(eframe::Error::Wgpu(eframe::egui_wgpu::WgpuError::NoSurfaceFormatsAvailable)).to_string();
        assert!(said.contains("no graphics driver") && said.contains(crate::platform::graphics_advice()), "{said}");
    }
}
