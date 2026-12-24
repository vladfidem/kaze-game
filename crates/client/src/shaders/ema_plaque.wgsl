// Textured cedar ema score plaque shader.
// Shares SceneUniforms, clip_y planar reflection discard, lighting, and fog with diorama.wgsl.

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    sun_dir_time: vec4<f32>,       // xyz = normalized light dir, w = time_s
    sun_color_wet: vec4<f32>,      // rgb = light color, w = wetness
    ambient_sky_night: vec4<f32>,  // rgb = sky ambient, w = night_factor
    ambient_ground_fog: vec4<f32>, // rgb = ground ambient, w = fog_density
    fog_color_clip: vec4<f32>,     // rgb = horizon fog color, w = clip_y_enabled (0.0/1.0)
    camera_pos_phase: vec4<f32>,   // xyz = camera eye, w = phase_progress (0..4)
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

@group(1) @binding(0)
var ema_tex: texture_2d<f32>;

@group(1) @binding(1)
var ema_sampler: sampler;

struct EmaVertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) fog_weight: f32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) fog_weight: f32,
};

@vertex
fn vs_main(in: EmaVertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = scene.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.fog_weight = in.fog_weight;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Sample before conditional discard so implicit derivatives stay defined on WebGL2/GLSL ES 3.0.
    let tex = textureSample(ema_tex, ema_sampler, in.uv);

    // Planar reflection clip plane (no clip_distances builtin for WebGL2 compatibility).
    if ((scene.fog_color_clip.w > 0.5 && in.world_pos.y < -0.02) || tex.a < 0.02) {
        discard;
    }

    let n = in.normal / max(length(in.normal), 0.0001);
    let sun_dir = scene.sun_dir_time.xyz;
    let night_factor = scene.ambient_sky_night.w;

    // Warm half-Lambert wrapped diffuse blended with crisp accent + hemisphere ambient.
    let ndl_raw = dot(n, sun_dir);
    let half_lambert = ndl_raw * 0.5 + 0.5;
    let wrapped = half_lambert * half_lambert;
    let crisp = max(ndl_raw, 0.0);
    let diff = mix(wrapped, crisp, 0.34);
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(scene.ambient_ground_fog.rgb, scene.ambient_sky_night.rgb, hemi);

    let amb_strength = mix(0.68, 0.60, night_factor);
    let sun_strength = mix(0.50, 0.34, night_factor);
    let lit = ambient * amb_strength + scene.sun_color_wet.rgb * (diff * sun_strength);

    var rgb = tex.rgb * lit;

    // Soft contact AO near y = 0 and underside crevice darkening.
    let ground_ao = mix(0.78, 1.0, smoothstep(-0.05, 0.55, in.world_pos.y));
    let crevice_ao = mix(0.86, 1.0, smoothstep(-0.85, 0.35, n.y));
    rgb = rgb * ground_ao * crevice_ao;

    // Gentle readability lift at night (as if kissed by nearby lantern glow).
    rgb = mix(rgb, tex.rgb, 0.14 + night_factor * 0.18);

    // Subtle warm atmospheric rim-light.
    let to_cam = scene.camera_pos_phase.xyz - in.world_pos;
    let view_dir = to_cam / max(length(to_cam), 0.0001);
    let rim = pow(max(1.0 - max(dot(n, view_dir), 0.0), 0.0001), 2.6) * 0.12;
    let rim_color = mix(scene.sun_color_wet.rgb, scene.fog_color_clip.rgb, 0.35);
    rgb = rgb + rim_color * rim;

    // Horizon depth fog + height-based valley mist matching diorama.wgsl.
    let dist_z = max(-in.world_pos.z, 0.0);
    let depth_fog = clamp((dist_z / 24.0) * in.fog_weight * scene.ambient_ground_fog.w, 0.0, 0.82);
    let height_mist = exp(-max(in.world_pos.y, 0.0) * 0.58)
        * clamp(in.fog_weight * 1.45, 0.0, 0.76)
        * (0.24 + clamp(dist_z / 18.0, 0.0, 0.52));
    let fog_amount = clamp(max(depth_fog, height_mist), 0.0, 0.84);
    rgb = mix(rgb, scene.fog_color_clip.rgb, fog_amount);

    return vec4<f32>(rgb, tex.a);
}
