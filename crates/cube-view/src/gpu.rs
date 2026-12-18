//! The cube drawn by the GPU inside egui's own render pass, through `egui_wgpu`'s paint callback.
//!
//! The pipeline, the index buffer and one vertex buffer per cube on screen are made once (`init`) and kept in
//! egui_wgpu's callback resources; each frame only rewrites the vertex buffer in place. Why not a view matrix
//! in a uniform: `geometry.rs` already projects and depth-sorts the pieces (egui's pass has no depth buffer),
//! and the cube is 110 pieces, so the GPU is left the filling, with the same look as the painter's.
//! [Claude Sonnet 5.5, 2026-12-18]

use egui::{Context, Id};
use egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use wgpu::util::DeviceExt;

use crate::mesh::{INDICES_PER_QUAD, MAX_QUADS, VERTICES_PER_QUAD, Vertex, all_indices};

pub const SHADER: &str = include_str!("shader.wgsl");

/// What the cubes share and what each has
pub struct CubeGpu {
    pipeline: wgpu::RenderPipeline,
    indices: wgpu::Buffer,
    /// One vertex buffer per cube drawn in the same frame, grown when one more is shown
    slots: Vec<wgpu::Buffer>,
}

impl CubeGpu {
    /// The pipeline for a pass on `format` with `samples` (eframe's `multisampling`, at least 1) and no depth buffer.
    /// Why no depth: eframe's default; the pieces arrive sorted, and a pass with one would not take this pipeline.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, samples: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 8, shader_location: 1 },
        ];
        // As egui_wgpu's own: colours are blended premultiplied
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cube pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if format.is_srgb() { "fs_main_linear" } else { "fs_main" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: samples.max(1), ..Default::default() },
            multiview: None,
            cache: None,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube indices"),
            contents: bytemuck::cast_slice(&all_indices()),
            usage: wgpu::BufferUsages::INDEX,
        });
        CubeGpu { pipeline, indices, slots: Vec::new() }
    }

    /// Writes a cube's corners into its buffer, in place (the buffer is made the first time the slot is used).
    /// Corners past what the buffer holds (`MAX_QUADS` pieces) are left out: an oversized write is a wgpu
    /// validation panic, and `mesh::build` never makes more. [Claude Sonnet 5.5, 2026-12-18]
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, slot: usize, vertices: &[Vertex]) {
        let vertices = &vertices[..vertices.len().min(MAX_QUADS * VERTICES_PER_QUAD)];
        while self.slots.len() <= slot {
            self.slots.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cube vertices"),
                size: (MAX_QUADS * VERTICES_PER_QUAD * size_of::<Vertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        queue.write_buffer(&self.slots[slot], 0, bytemuck::cast_slice(vertices));
    }

    /// Draws what `upload` left in the slot: `count` indices, at most the index buffer's (same reason as `upload`)
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, count: u32) {
        let Some(vertices) = self.slots.get(slot) else { return };
        let count = count.min((MAX_QUADS * INDICES_PER_QUAD) as u32);
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..count, 0, 0..1);
    }
}

/// Marks the window as able to draw cubes on the GPU and makes what they share. To call once, with eframe's
/// `CreationContext::wgpu_render_state` and the `multisampling` of its options. Without it `CubeView` falls back
/// to egui's painter.
pub fn init(ctx: &Context, state: &RenderState, samples: u32) {
    let gpu = CubeGpu::new(&state.device, state.target_format, samples);
    state.renderer.write().callback_resources.insert(gpu);
    mark_ready(ctx);
}

fn ready_id() -> Id {
    Id::new("cube-view gpu ready")
}

/// Whether `init` has run for this context
pub fn ready(ctx: &Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(ready_id())).unwrap_or(false)
}

pub(crate) fn mark_ready(ctx: &Context) {
    ctx.data_mut(|d| d.insert_temp(ready_id(), true));
}

/// Which of this frame's cubes this is (0 for the first): each one has its own vertex buffer, as the buffers are
/// all written before any is drawn. Why the pass number: it names the frame, so it counts again from 0 on the next.
pub(crate) fn next_slot(ctx: &Context) -> usize {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| {
        let seen = d.get_temp_mut_or::<(u64, usize)>(Id::new("cube-view slots"), (pass, 0));
        if seen.0 != pass {
            *seen = (pass, 0);
        }
        seen.1 += 1;
        seen.1 - 1
    })
}

/// One cube for one frame: its corners and where they go
pub struct CubeCallback {
    pub slot: usize,
    pub vertices: Vec<Vertex>,
    pub indices: u32,
}

impl CallbackTrait for CubeCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<CubeGpu>() {
            gpu.upload(device, queue, self.slot, &self.vertices);
        }
        Vec::new()
    }

    // The viewport is not set here: egui_wgpu sets it to the callback's rectangle just before calling this, which
    // is what maps the shader's -1..1 square onto the widget (tests/gpu.rs checks it with a widget off the corner).
    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &CallbackResources) {
        if let Some(gpu) = resources.get::<CubeGpu>() {
            gpu.draw(pass, self.slot, self.indices);
        }
    }
}
