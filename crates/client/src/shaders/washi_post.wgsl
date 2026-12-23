// Full-screen washi paper fiber grain & gentle warm vignette overlay.
// Drawn as a single 3-vertex triangle via @builtin(vertex_index) with ALPHA_BLENDING.

struct PostUniforms {
    params: vec4<f32>, // x = time_s, y = night_factor, z = is_srgb (0/1), w = aspect
};

@group(0) @binding(0)
var<uniform> post: PostUniforms;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    var pos = vec2<f32>(-1.0, -1.0);
    switch idx {
        case 0u: { pos = vec2<f32>(-1.0, -1.0); }
        case 1u: { pos = vec2<f32>(3.0, -1.0); }
        default: { pos = vec2<f32>(-1.0, 3.0); }
    }
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = pos * 0.5 + vec2<f32>(0.5, 0.5);
    return out;
}

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p = p + dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn smooth_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn srgb_to_linear_vec3(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return mix(lo, hi, step(vec3<f32>(0.04045), c));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let frag = in.clip_pos.xy;
    let night_factor = post.params.y;
    let is_srgb = post.params.z;

    // Silky smooth bilinear washi mottling + delicate 1px organic laid-paper fiber streaks.
    let mottle = smooth_noise(frag * 0.11) * 0.56
        + smooth_noise(frag * 0.27 + vec2<f32>(19.7, 7.3)) * 0.30
        + smooth_noise(frag * 0.55 + vec2<f32>(43.1, 29.4)) * 0.14;
    let fiber_h = smooth_noise(vec2<f32>(frag.x * 0.028, frag.y * 0.85)) * 2.0 - 1.0;
    let fiber_v = smooth_noise(vec2<f32>(frag.x * 0.78 + 31.2, frag.y * 0.032 + 11.4)) * 2.0 - 1.0;
    let grain = (mottle - 0.5) * 1.15 + fiber_h * 0.34 + fiber_v * 0.22;

    // Delicate warm/dark ink tone shifts for tactile handmade washi feel (~2.5-3.2% alpha).
    let grain_light = smoothstep(-0.2, 0.2, grain);
    var paper_rgb = mix(vec3<f32>(0.24, 0.20, 0.16), vec3<f32>(0.99, 0.97, 0.93), grain_light);
    let grain_alpha = clamp(abs(grain), 0.0, 1.0) * mix(0.032, 0.025, night_factor);

    // Gentle warm corner vignette (never heavy or dark).
    let centered = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.15, 1.05);
    let edge = clamp(length(centered) - 0.34, 0.0, 1.0);
    let vig_alpha = edge * edge * mix(0.11, 0.16, night_factor);
    let vig_rgb = mix(vec3<f32>(0.22, 0.18, 0.15), vec3<f32>(0.08, 0.11, 0.18), night_factor);

    let total_alpha = clamp(grain_alpha + vig_alpha, 0.0, 0.22);
    let w = vig_alpha / max(total_alpha, 0.0001);
    var out_rgb = mix(paper_rgb, vig_rgb, clamp(w, 0.0, 1.0));

    if (is_srgb > 0.5) {
        out_rgb = srgb_to_linear_vec3(out_rgb);
    }

    return vec4<f32>(out_rgb, total_alpha);
}
