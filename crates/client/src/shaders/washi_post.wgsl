// Full-screen post-process pass: warm filmic grading, delicate celestial god-rays,
// handmade washi paper fiber grain, and gentle warm vignette.
// Drawn as a single 3-vertex triangle via @builtin(vertex_index).

struct PostUniforms {
    params: vec4<f32>,     // x = time_s, y = night_factor, z = is_srgb (0/1), w = aspect
    sun_uv_ray: vec4<f32>, // xy = celestial screen UV (0..1), z = god_ray_strength, w = reduced_motion (0/1)
    grade_tint: vec4<f32>, // rgb = warm light tint, w = phase_progress (0..4)
};

@group(0) @binding(0)
var scene_tex: texture_2d<f32>;

@group(0) @binding(1)
var scene_sampler: sampler;

@group(0) @binding(2)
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
    // Flip Y from NDC (+Y up) to texture UV (+Y down) so scene_tex is never upside-down.
    out.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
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

fn linear_to_srgb_vec3(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    let lo = v * 12.92;
    let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return mix(lo, hi, step(vec3<f32>(0.0031308), v));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Gentle high-key soft-shoulder curve preserving #F4EDE1 cream while unifying highlights.
fn soft_shoulder(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let knee = 0.78;
    let excess = max(v - vec3<f32>(knee), vec3<f32>(0.0));
    let rolled = vec3<f32>(knee) + excess / (vec3<f32>(1.0) + excess * 0.85);
    let curve = min(v, rolled);
    // Tiny warm midtone lift keeps shadows open like ink-on-washi rather than crushed digital black.
    let lift = curve * (vec3<f32>(1.03) - curve * 0.02);
    return clamp(lift, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let frag = in.clip_pos.xy;
    let time_s = post.params.x;
    let night_factor = clamp(post.params.y, 0.0, 1.0);
    let is_srgb = post.params.z;
    let aspect = max(post.params.w, 0.25);

    let sun_uv = post.sun_uv_ray.xy;
    let raw_ray_strength = clamp(post.sun_uv_ray.z, 0.0, 1.0);
    let reduced_motion = post.sun_uv_ray.w > 0.5;

    let raw_scene = textureSample(scene_tex, scene_sampler, in.uv).rgb;
    var rgb = raw_scene;
    var tint = post.grade_tint.rgb;

    // On non-sRGB WebGL2 surfaces, decode sRGB -> linear before grading & re-encode at the end.
    if (is_srgb < 0.5) {
        rgb = srgb_to_linear_vec3(rgb);
        tint = srgb_to_linear_vec3(tint);
    }

    // Delicate radial sun/moon god-rays (softened and static when reduced_motion is active).
    let ray_strength = raw_ray_strength * select(1.0, 0.42, reduced_motion);
    if (ray_strength > 0.002) {
        let on_screen = 1.0 - smoothstep(0.55, 1.35, length(sun_uv - vec2<f32>(0.5, 0.5)));
        let delta_uv = (in.uv - sun_uv) * (0.42 / 8.0);
        var ray_accum = 0.0;
        var decay = 1.0;
        var sample_uv = in.uv;
        for (var i = 0; i < 8; i = i + 1) {
            sample_uv = clamp(sample_uv - delta_uv, vec2<f32>(0.002), vec2<f32>(0.998));
            var s_rgb = textureSample(scene_tex, scene_sampler, sample_uv).rgb;
            if (is_srgb < 0.5) {
                s_rgb = srgb_to_linear_vec3(s_rgb);
            }
            let bright = smoothstep(0.58, 0.96, luminance(s_rgb));
            ray_accum = ray_accum + bright * decay;
            decay = decay * 0.80;
        }
        ray_accum = ray_accum / 4.2;

        let dir_aspect = vec2<f32>((in.uv.x - sun_uv.x) * aspect, in.uv.y - sun_uv.y);
        let radial_dist = length(dir_aspect);
        let radial_falloff = exp(-radial_dist * 1.45);
        let breathe = select(0.92 + 0.08 * sin(time_s * 0.55), 1.0, reduced_motion);
        let ray_amount = clamp(ray_accum * radial_falloff * on_screen * ray_strength * breathe * 0.24, 0.0, 0.22);
        rgb = rgb + tint * ray_amount;
    }

    // Restrained warm filmic color grading unifying layers under the current day-phase light tint.
    let graded = soft_shoulder(rgb);
    let lum = luminance(graded);
    let warm_wash = mix(vec3<f32>(1.0), mix(vec3<f32>(1.0), tint, 0.28), smoothstep(0.30, 0.95, lum));
    let shadow_cool = mix(srgb_to_linear_vec3(vec3<f32>(0.96, 0.97, 0.99)), srgb_to_linear_vec3(vec3<f32>(0.88, 0.92, 1.00)), night_factor);
    let split_grade = mix(shadow_cool, warm_wash, smoothstep(0.18, 0.72, lum));
    rgb = mix(graded, graded * split_grade, 0.42);

    // Silky handmade washi paper fiber grain + gentle laid-paper streaks.
    let mottle = smooth_noise(frag * 0.11) * 0.56
        + smooth_noise(frag * 0.27 + vec2<f32>(19.7, 7.3)) * 0.30
        + smooth_noise(frag * 0.55 + vec2<f32>(43.1, 29.4)) * 0.14;
    let fiber_h = smooth_noise(vec2<f32>(frag.x * 0.028, frag.y * 0.85)) * 2.0 - 1.0;
    let fiber_v = smooth_noise(vec2<f32>(frag.x * 0.78 + 31.2, frag.y * 0.032 + 11.4)) * 2.0 - 1.0;
    let grain = (mottle - 0.5) * 1.15 + fiber_h * 0.34 + fiber_v * 0.22;

    let grain_light = smoothstep(-0.2, 0.2, grain);
    let paper_rgb = srgb_to_linear_vec3(mix(vec3<f32>(0.24, 0.20, 0.16), vec3<f32>(0.99, 0.97, 0.93), grain_light));
    let grain_alpha = clamp(abs(grain), 0.0, 1.0) * mix(0.036, 0.026, night_factor);
    rgb = mix(rgb, paper_rgb, grain_alpha);

    // Gentle warm corner vignette (slightly cooler indigo-slate at night, never heavy).
    let centered = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.15, 1.05);
    let edge = clamp(length(centered) - 0.34, 0.0, 1.0);
    let vig_alpha = edge * edge * mix(0.11, 0.16, night_factor);
    let vig_rgb = srgb_to_linear_vec3(mix(vec3<f32>(0.22, 0.18, 0.15), vec3<f32>(0.08, 0.11, 0.18), night_factor));
    rgb = mix(rgb, vig_rgb, clamp(vig_alpha, 0.0, 0.22));

    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (is_srgb < 0.5) {
        rgb = linear_to_srgb_vec3(rgb);
    }

    return vec4<f32>(rgb, 1.0);
}
