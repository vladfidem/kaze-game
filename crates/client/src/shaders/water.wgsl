// Planar-reflective ukiyo-e pond water shader.
// WebGL2-safe: strictly 16-byte aligned uniforms, no storage buffers, no clip_distances.

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    sun_dir_time: vec4<f32>,       // xyz = normalized light dir, w = time_s
    sun_color_wet: vec4<f32>,      // rgb = light color, w = wetness
    ambient_sky_night: vec4<f32>,  // rgb = sky ambient, w = night_factor
    ambient_ground_fog: vec4<f32>, // rgb = ground ambient, w = fog_density
    fog_color_clip: vec4<f32>,     // rgb = horizon fog color, w = clip_y_enabled (0.0/1.0)
    camera_pos_phase: vec4<f32>,   // xyz = camera eye, w = phase_progress (0..4)
};

struct WaterUniforms {
    refl_view_proj: mat4x4<f32>,
    celestial_info: vec4<f32>,       // x = active sun/moon world X, y = world Y, z = moon_alpha, w = sun_alpha
    highlight_color_srgb: vec4<f32>, // rgb = celestial shimmer tint, w = is_srgb (0.0/1.0)
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

@group(1) @binding(0)
var refl_tex: texture_2d<f32>;

@group(1) @binding(1)
var refl_sampler: sampler;

@group(1) @binding(2)
var<uniform> water: WaterUniforms;

struct VertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) material: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) material: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = scene.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    out.material = in.material;
    return out;
}

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(127.1, 311.7));
    p = p + dot(p, p + 34.5);
    return fract(p.x * p.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let time_s = scene.sun_dir_time.w;
    let night_factor = scene.ambient_sky_night.w;
    let fog_weight = in.material.y;

    let n = in.normal / max(length(in.normal), 0.0001);
    let to_cam = scene.camera_pos_phase.xyz - in.world_pos;
    let view_dist = length(to_cam);
    let view_dir = to_cam / max(view_dist, 0.0001);

    // Planar reflection projection.
    let refl_clip = water.refl_view_proj * vec4<f32>(in.world_pos, 1.0);
    let refl_ndc = refl_clip.xy / max(abs(refl_clip.w), 0.0001);
    let base_uv = vec2<f32>(refl_ndc.x * 0.5 + 0.5, 0.5 - refl_ndc.y * 0.5);

    // Calm horizontal ukiyo-e ripple distortion attenuated with distance.
    let dist_atten = 1.0 / (1.0 + view_dist * 0.045);
    let ripple_a = sin(in.world_pos.z * 3.8 + sin(in.world_pos.x * 0.52 + time_s * 0.85) * 0.9 - time_s * 0.62);
    let ripple_b = sin(in.world_pos.z * 7.4 - in.world_pos.x * 0.34 + time_s * 0.94);
    let ripple_c = value_noise(vec2<f32>(in.world_pos.x * 0.35 + time_s * 0.08, in.world_pos.z * 1.65)) - 0.5;
    let warp_x = (ripple_a * 0.0042 + ripple_b * 0.0020 + ripple_c * 0.0036) * dist_atten;
    let warp_y = (ripple_a * 0.0068 + ripple_b * 0.0034) * dist_atten;
    let refl_uv = clamp(base_uv + vec2<f32>(warp_x, warp_y), vec2<f32>(0.002), vec2<f32>(0.998));

    let refl_rgb = textureSample(refl_tex, refl_sampler, refl_uv).rgb;

    // Gentle pond tint shaded by sky/ground ambient so water stays cohesive in all day phases.
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(scene.ambient_ground_fog.rgb, scene.ambient_sky_night.rgb, hemi);
    let tint_lit = in.color.rgb * mix(ambient * 0.86 + scene.sun_color_wet.rgb * 0.24, vec3<f32>(1.0), 0.22);

    // Subtle woodblock horizontal ink-wash ripple bands on the water surface.
    let band_wave = (ripple_a * 0.62 + ripple_b * 0.38) * 0.5 + 0.5;
    let ripple_line = smoothstep(0.76, 0.96, band_wave) * dist_atten;
    let pond_rgb = mix(
        tint_lit,
        mix(scene.fog_color_clip.rgb, water.highlight_color_srgb.rgb, 0.45),
        ripple_line * mix(0.18, 0.11, night_factor),
    );

    // Calm Fresnel reflection blend (woodblock pond keeps rich reflections at glancing angles).
    let ndv = clamp(dot(n, view_dir), 0.0, 1.0);
    let fresnel = 0.26 + 0.48 * pow(1.0 - ndv, 2.2);
    var rgb = mix(pond_rgb, refl_rgb, clamp(fresnel, 0.24, 0.72));

    // Broken horizontal ukiyo-e sun/moon shimmer path aligned with celestial_info.x.
    let cel_x = water.celestial_info.x;
    let cel_alpha = max(water.celestial_info.z, water.celestial_info.w);
    let dx = abs(in.world_pos.x - cel_x);
    let path_width = 1.65 + max(-in.world_pos.z, 0.0) * 0.19;
    let horiz_falloff = exp(-(dx * dx) / max(path_width * path_width, 0.5));
    let depth_fade = smoothstep(0.2, 4.5, max(-in.world_pos.z, 0.0) + 1.4);

    let dash_row = sin(in.world_pos.z * 5.6 + ripple_c * 4.2 - time_s * 0.52);
    let dash_break = value_noise(vec2<f32>(in.world_pos.x * 0.92 + time_s * 0.05, in.world_pos.z * 3.1));
    let shimmer_mask = smoothstep(0.32, 0.88, dash_row * 0.5 + 0.5)
        * smoothstep(0.24, 0.78, dash_break)
        * horiz_falloff
        * depth_fade
        * clamp(cel_alpha, 0.0, 1.0);

    let shimmer_strength = mix(0.58, 0.46, night_factor);
    rgb = mix(rgb, water.highlight_color_srgb.rgb, clamp(shimmer_mask * shimmer_strength, 0.0, 0.65));

    // Gentle horizon fog fade so distant pond melts smoothly into valley mist.
    let dist_z = max(-in.world_pos.z, 0.0);
    let fog_amount = clamp((dist_z / 24.0) * fog_weight * scene.ambient_ground_fog.w, 0.0, 0.88);
    rgb = mix(rgb, scene.fog_color_clip.rgb, fog_amount);

    return vec4<f32>(rgb, in.color.a);
}
