//! For tests: a screen drawn to a picture without a window, to look at it. [Claude Opus 5.6, 2026-12-26]

use eframe::{egui, egui_wgpu};

/// What: `draw` run a few times, as a window would, and what it shows then written to `file` as a PNG. Why the window's own
/// renderer: the picture is then what a window shows, but for the 3D cube, which the painter draws. None without a GPU.
pub fn picture(ctx: &egui::Context, file: &std::path::Path, [width, height]: [u32; 2], mut draw: impl FnMut(&egui::Context)) -> Option<()> {
    const SCALE: f32 = 2.0;
    let instance = wgpu::Instance::default();
    let adapter = pollster(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    let (device, queue) = pollster(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
    let size = egui::vec2(width as f32, height as f32);
    ctx.set_pixels_per_point(SCALE);
    let mut shapes = Vec::new();
    for i in 0..4 {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            time: Some(100.0 + f64::from(i) / 30.0),
            ..Default::default()
        };
        let out = ctx.run(input, &mut draw);
        out.textures_delta.set.iter().for_each(|(id, delta)| renderer.update_texture(&device, &queue, *id, delta));
        shapes = out.shapes;
    }
    let jobs = ctx.tessellate(shapes, SCALE);
    let [wide, high] = [width, height].map(|side| side * SCALE as u32);
    let extent = wgpu::Extent3d { width: wide, height: high, depth_or_array_layers: 1 };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let row = (wide * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * high),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [wide, high], pixels_per_point: SCALE };
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut commands = renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
    {
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let load = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store };
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, ops: load })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None };
    encoder.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout }, extent);
    commands.push(encoder.finish());
    queue.submit(commands);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    device.poll(wgpu::PollType::Wait).ok()?;
    let data = buffer.slice(..).get_mapped_range();
    let pixels: Vec<u8> = data.chunks_exact(row as usize).flat_map(|line| &line[..wide as usize * 4]).copied().collect();
    let mut encoder = png::Encoder::new(std::fs::File::create(file).ok()?, wide, high);
    encoder.set_color(png::ColorType::Rgba);
    encoder.write_header().ok()?.write_image_data(&pixels).ok()
}

/// A future waited for: wgpu's are ready at once on the systems with threads
fn pollster<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut context) {
            return out;
        }
        std::thread::yield_now();
    }
}
