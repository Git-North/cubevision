//! A window with one cube, to see the GPU renderer and the painter side by side and to take a picture of either.
//!
//!   cargo run -p cube-view --example cube --release -- [--painter] [--moves "R U R' U'"] [--hints "U R2 M'"] [--shot out.png] [--bench | --cpu]
//!
//! With --hints, one cube for each turn, with the arrows that show it.
//!
//! Why it exists: the cube widget only runs inside the full app, which needs models and a camera.
//! [Claude Sonnet 5.5, 2026-12-18]

use cube_core::Cube;
use cube_view::CubeView;
use eframe::egui;

struct Demo {
    cube: CubeView,
    moves: Vec<String>,
    /// Turns to show as arrows, a cube each. [Claude Opus 5.6, 2026-12-24]
    hints: Vec<String>,
    next: usize,
    shot: Option<std::path::PathBuf>,
    asked: bool,
    bench: bool,
    frames: u32,
    started: std::time::Instant,
}

impl eframe::App for Demo {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.cube.busy() && !self.moves.is_empty() {
            self.cube.play(&self.moves[self.next % self.moves.len()]);
            self.next += 1;
        }
        egui::CentralPanel::default().frame(egui::Frame::new().fill(egui::Color32::from_rgb(24, 26, 30))).show(ctx, |ui| {
            let side = ui.available_width().min(ui.available_height());
            if self.hints.is_empty() {
                ui.vertical_centered(|ui| self.cube.show(ui, side));
                return;
            }
            let side = side / (self.hints.len() as f32).sqrt().ceil() - 8.0;
            ui.horizontal_wrapped(|ui| {
                for hint in &self.hints {
                    self.cube.hint = cube_view::widget::sliding(hint);
                    self.cube.show(ui, side);
                }
            });
        });
        self.frames += 1;
        if self.bench {
            ctx.request_repaint();
            if self.started.elapsed().as_secs_f32() > 5.0 {
                println!("{} frames in 5 s: {:.2} ms a frame", self.frames, 5000.0 / self.frames as f32);
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        let Some(file) = &self.shot else { return };
        // A picture once the first move has turned a little (frame 20), then close
        let taken = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = taken {
            let out = std::io::BufWriter::new(std::fs::File::create(file).unwrap());
            let mut encoder = png::Encoder::new(out, image.width() as u32, image.height() as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let data: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
            encoder.write_header().unwrap().write_image_data(&data).unwrap();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else if !self.asked && self.frames >= 20 {
            self.asked = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        }
        ctx.request_repaint();
    }
}

/// What one frame costs the CPU, with no window, for the cube's own part only: its shapes made and tessellated
/// (painter: an egui frame and its tessellation), or its corners made and written into the GPU's buffer (gpu: no
/// egui frame, whose callback shape costs next to nothing, and not egui_wgpu's own draw). Not a full frame each. Why not wall time: a window is held to the
/// screen's refresh rate (8.3 ms here), which hides both.
fn cpu_cost() {
    const FRAMES: u32 = 2000;
    let ctx = egui::Context::default();
    let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).expect("an adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
    let mut gpu = cube_view::gpu::CubeGpu::new(&device, wgpu::TextureFormat::Bgra8Unorm, 1);
    let mut view = CubeView::new(Cube::solved().apply("R U2 F' L D2 B"));
    // A turn in progress (stuck at its start, as the headless clock does not move): the busiest the cube gets
    view.play("R");
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 800.0));
    for (name, on_gpu) in [("painter", false), ("gpu", true)] {
        view.gpu = false;
        let (mut total, mut made_total) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut vertices = Vec::new();
        for frame in 0..FRAMES + 100 {
            view.yaw = frame as f32;
            let start = std::time::Instant::now();
            if on_gpu {
                let pieces = cube_view::geometry::quads(
                    &view.cube().colors(),
                    Some(cube_view::geometry::Turning::of_face(1, 0.5)),
                    &cube_view::geometry::view(view.yaw, view.pitch),
                );
                cube_view::mesh::build(&pieces, 640.0, &mut vertices);
                let made = start.elapsed();
                gpu.upload(&device, &queue, 0, &vertices);
                if frame >= 100 {
                    made_total += made;
                }
            } else {
                let output = ctx.run(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        view.show(ui, 640.0);
                    });
                });
                std::hint::black_box(ctx.tessellate(output.shapes, output.pixels_per_point));
            }
            if frame >= 100 {
                total += start.elapsed();
            }
        }
        let per = |d: std::time::Duration| d.as_secs_f64() * 1e6 / FRAMES as f64;
        println!(
            "{name}: {:.1} µs a frame for the cube's part{}",
            per(total),
            if on_gpu { format!(" ({:.1} of it making the corners, the rest writing the buffer)", per(made_total)) } else { String::new() }
        );
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--cpu") {
        cpu_cost();
        return Ok(());
    }
    let value = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let painter = args.iter().any(|a| a == "--painter");
    let words = |text: String| text.split_whitespace().map(String::from).collect::<Vec<_>>();
    let hints = value("--hints").map(words).unwrap_or_default();
    let moves = if hints.is_empty() { words(value("--moves").unwrap_or_else(|| "R U R' U' F".into())) } else { Vec::new() };
    let (shot, bench) = (value("--shot").map(Into::into), args.iter().any(|a| a == "--bench"));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([640.0, 640.0]).with_title("cube"),
        // Not vsync-bound when timing: a frame's cost is what is measured
        vsync: !bench,
        ..Default::default()
    };
    eframe::run_native(
        "cube",
        options,
        Box::new(move |cc| {
            if let Some(state) = &cc.wgpu_render_state {
                cube_view::gpu::init(&cc.egui_ctx, state, 1);
            }
            let mut cube = CubeView::new(Cube::solved().apply("R U2 F' L D2 B"));
            cube.gpu = !painter;
            Ok(Box::new(Demo { cube, moves, hints, next: 0, shot, asked: false, bench, frames: 0, started: std::time::Instant::now() }))
        }),
    )
}
