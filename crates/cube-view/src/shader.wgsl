// The cube's flat pieces: a position on the widget's square (-1..1, y down, as geometry.rs gives it) and a
// colour whose alpha is 1 inside a piece and 0 half a pixel outside it (the feathered edge).
// Why: the pass egui_wgpu gives has no depth buffer and no MSAA by default, so the edge is smoothed here, the
// way egui's own painter does it. [Claude Sonnet 5.5, 2026-12-18]

struct Vertex {
    @location(0) position: vec2<f32>,
    @location(1) colour: vec4<f32>,
}

struct Fragment {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
}

@vertex
fn vs_main(in: Vertex) -> Fragment {
    // The viewport egui_wgpu sets is the widget's rectangle, so the square maps straight on it; y is flipped
    return Fragment(vec4<f32>(in.position.x, -in.position.y, 0.0, 1.0), in.colour);
}

// The colours are sRGB bytes. egui blends in that space on a plain target (the usual one), premultiplied.
@fragment
fn fs_main(in: Fragment) -> @location(0) vec4<f32> {
    return vec4<f32>(in.colour.rgb * in.colour.a, in.colour.a);
}

fn linear_from_gamma(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// The same for an sRGB target (the hardware encodes on write), as egui_wgpu's own shader has two entry points
@fragment
fn fs_main_linear(in: Fragment) -> @location(0) vec4<f32> {
    return vec4<f32>(linear_from_gamma(in.colour.rgb) * in.colour.a, in.colour.a);
}
