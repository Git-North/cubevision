//! The shader and the pipeline: the shader is checked on any machine; one frame is drawn off-screen where there
//! is an adapter, and skipped (said so) where there is none, as on a CI runner with no GPU.
//! What breaks if one fails: the cube would be blank or the wrong colours on screen. [Claude Sonnet 5.5, 2026-12-18]

use cube_view::geometry::{COLOURS, Turning, default_view, quads, view};
use cube_view::gpu::{CubeGpu, SHADER};
use cube_view::mesh::{MAX_QUADS, VERTICES_PER_QUAD, Vertex, build};

#[test]
fn the_shader_is_valid_wgsl_with_the_entry_points_the_pipeline_names() {
    let module = naga::front::wgsl::parse_str(SHADER).expect("the shader parses");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .expect("the shader is valid");
    let names: Vec<_> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
    for want in ["vs_main", "fs_main", "fs_main_linear"] {
        assert!(names.contains(&want), "{want} in {names:?}");
    }
}

const SIDE: u32 = 256;

/// What: held by a test as long as it has a graphics device. Why: three devices at once, one of them let go while the others drew, ended
/// this program on Windows' software graphics (an access violation, one run in several). A window has one. To take first, so
/// that it is given back last. [Claude Opus 5.6, 2026-12-26]
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // A test that failed holding it is no reason for the next one to fail
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Something to draw on, or None (and a line on stderr) with no adapter
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("no GPU adapter here: the off-screen frame is not drawn");
        return None;
    };
    // An adapter that will not give a device is a failure, not a reason to skip
    Some(pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device from the adapter"))
}

/// What `vertices` draw on a SIDE-square target of `format`, cleared to nothing: RGBA bytes, row by row
fn render(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, vertices: &[Vertex], indices: u32) -> Vec<u8> {
    let size = wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (SIDE * SIDE * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut gpu = CubeGpu::new(device, format, 1);
    // More than the buffer holds is cut, not a wgpu panic
    let too_many = vec![vertices[0]; MAX_QUADS * VERTICES_PER_QUAD + 40];
    gpu.upload(device, queue, 1, &too_many);
    gpu.upload(device, queue, 0, vertices);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let view = target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        gpu.draw(&mut pass, 1, u32::MAX);
        gpu.draw(&mut pass, 0, indices);
        gpu.draw(&mut pass, 5, indices); // a slot never uploaded draws nothing and does not panic
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE * 4), rows_per_image: Some(SIDE) },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    device.poll(wgpu::PollType::Wait).unwrap();
    readback.slice(..).get_mapped_range().to_vec()
}

fn pixel(frame: &[u8], x: f32, y: f32) -> [u8; 4] {
    let at = ((y as usize) * SIDE as usize + x as usize) * 4;
    [frame[at], frame[at + 1], frame[at + 2], frame[at + 3]]
}

/// Checks every sticker's centre in `frame`: the widget's square is `side` pixels wide with its corner at `origin`.
/// `tolerance`: how far a channel may be from the sticker's colour (an sRGB target encodes and rounds).
fn check_stickers(frame: &[u8], pieces: &[cube_view::geometry::Quad], origin: f32, side: f32, tolerance: i32) -> usize {
    let mut stickers = 0;
    for quad in pieces.iter().filter(|q| q.colour != [0, 0, 0]) {
        let centre = quad.points.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / 4.0, a[1] + p[1] / 4.0]);
        let got = pixel(frame, origin + (centre[0] + 1.0) * 0.5 * side, origin + (centre[1] + 1.0) * 0.5 * side);
        let [r, g, b] = quad.colour;
        let close = [r, g, b].iter().zip(got).all(|(&want, got)| (want as i32 - got as i32).abs() <= tolerance);
        assert!(close && got[3] == 255, "the sticker at {centre:?} is {got:?}, not {:?}", quad.colour);
        stickers += 1;
    }
    stickers
}

#[test]
fn a_cube_drawn_off_screen_has_every_sticker_in_its_colour() {
    let _alone = alone();
    let Some((device, queue)) = device() else { return };
    // Each face a colour of its own, seen from the corner the widget starts at
    let colours: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
    let pieces = quads(&colours, None, &default_view());
    let mut vertices = Vec::new();
    let indices = build(&pieces, SIDE as f32, &mut vertices);
    let frame = render(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, &vertices, indices);
    // Outside the cube nothing is drawn
    assert_eq!(pixel(&frame, 1.0, 1.0), [0, 0, 0, 0]);
    // Three faces are seen from a corner
    assert_eq!(check_stickers(&frame, &pieces, 0.0, SIDE as f32, 0), 27);
    assert!(COLOURS.contains(&[245, 245, 245]));
}

#[test]
fn a_layer_mid_turn_and_an_srgb_target_draw_too() {
    let _alone = alone();
    let Some((device, queue)) = device() else { return };
    let colours: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
    let pieces = quads(&colours, Some(Turning::of_face(2, 0.6)), &view(-30.0, 25.0));
    let mut vertices = Vec::new();
    let indices = build(&pieces, SIDE as f32, &mut vertices);
    for format in [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba8UnormSrgb] {
        let frame = render(&device, &queue, format, &vertices, indices);
        let drawn = frame.chunks(4).filter(|p| p[3] == 255).count();
        assert!(drawn > (SIDE * SIDE / 4) as usize, "{format:?}: {drawn} pixels drawn");
        assert_eq!(pixel(&frame, 1.0, 1.0)[3], 0);
    }
    // The sRGB path must give the same colours back: the target encodes what the shader decodes (±2 for rounding)
    let rest = quads(&colours, None, &default_view());
    let indices = build(&rest, SIDE as f32, &mut vertices);
    let frame = render(&device, &queue, wgpu::TextureFormat::Rgba8UnormSrgb, &vertices, indices);
    assert_eq!(check_stickers(&frame, &rest, 0.0, SIDE as f32, 2), 27);
}

/// What breaks if this fails: the cube would be blank, misplaced or wrongly coloured in the real window, though
/// the shader and the pipeline pass above. It goes the whole way a frame does: `gpu::init`, `CubeView::show`,
/// egui_wgpu's own renderer, its callback's `prepare` and `paint`, and the viewport it sets from the widget's rectangle.
#[test]
fn egui_wgpu_draws_the_cube_through_its_callback() {
    use std::sync::Arc;

    let _alone = alone();
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("no GPU adapter here: the egui_wgpu frame is not drawn");
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device from the adapter");
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
    let state = egui_wgpu::RenderState {
        adapter: adapter.clone(),
        available_adapters: vec![adapter],
        device: device.clone(),
        queue: queue.clone(),
        target_format: format,
        renderer: Arc::new(egui::mutex::RwLock::new(renderer)),
    };
    let ctx = egui::Context::default();
    assert!(!cube_view::gpu::ready(&ctx));
    cube_view::gpu::init(&ctx, &state, 1);
    assert!(cube_view::gpu::ready(&ctx));

    let mut cube = cube_view::CubeView::new(cube_core::Cube::solved());
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::splat(SIDE as f32));
    let output = ctx.run(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ctx| {
        // A widget half the target's width, 40 points from its corner: the viewport must be its rectangle
        egui::CentralPanel::default().frame(egui::Frame::NONE.inner_margin(egui::Margin::same(40))).show(ctx, |ui| {
            cube.show(ui, SIDE as f32 / 2.0);
        });
    });
    let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
    let descriptor = egui_wgpu::ScreenDescriptor { size_in_pixels: [SIDE, SIDE], pixels_per_point: output.pixels_per_point };
    let mut renderer = state.renderer.write();
    for (id, delta) in &output.textures_delta.set {
        renderer.update_texture(&device, &queue, *id, delta);
    }

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (SIDE * SIDE * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let extra = renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &descriptor);
    {
        let view = target.create_view(&Default::default());
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &descriptor);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE * 4), rows_per_image: Some(SIDE) },
        },
        wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
    );
    queue.submit(extra.into_iter().chain([encoder.finish()]));
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    device.poll(wgpu::PollType::Wait).unwrap();
    let frame = readback.slice(..).get_mapped_range().to_vec();

    // The widget starts at the default view of a solved cube: every sticker of a face is its face's colour
    let colours: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
    let pieces = quads(&colours, None, &default_view());
    assert_eq!(check_stickers(&frame, &pieces, 40.0, SIDE as f32 / 2.0, 0), 27);
    // Outside the widget nothing is drawn, not even the cube's corner pixel
    assert_eq!(pixel(&frame, 1.0, 1.0), [0, 0, 0, 0]);
    assert_eq!(pixel(&frame, 200.0, 200.0), [0, 0, 0, 0]);
}
