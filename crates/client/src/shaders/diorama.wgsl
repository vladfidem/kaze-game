// WebGL2-safe 2.5D Japanese diorama shader.
// Uniforms are strictly 16-byte aligned (vec4 / mat4x4 only).

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    sun_dir_time: vec4<f32>,       // xyz = normalized sun dir, w = time_s
    sun_color_wet: vec4<f32>,      // rgb = sun light color, w = wetness
    ambient_sky_night: vec4<f32>,  // rgb = sky hemisphere ambient, w = night_factor
    ambient_ground_fog: vec4<f32>, // rgb = ground hemisphere ambient, w = fog_density
    fog_color_unused: vec4<f32>,   // rgb = horizon fog color, w = camera_z
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

struct VertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) material: vec4<f32>, // [emissive, fog_weight, is_water, wetness]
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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let emissive = in.material.x;
    let fog_weight = in.material.y;
    let is_water = in.material.z;
    let time_s = scene.sun_dir_time.w;

    // Safe normal for WebGL2.
    let n_len = max(length(in.normal), 0.0001);
    let n = in.normal / n_len;
    let sun_dir = scene.sun_dir_time.xyz;

    // Warm half-Lambert wrapped diffuse blended with crisp origami fold accent + hemisphere ambient.
    let ndl_raw = dot(n, sun_dir);
    let half_lambert = ndl_raw * 0.5 + 0.5;
    let wrapped = half_lambert * half_lambert;
    let crisp = max(ndl_raw, 0.0);
    let diff = mix(wrapped, crisp, 0.34);
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(scene.ambient_ground_fog.rgb, scene.ambient_sky_night.rgb, hemi);
    let night_factor = scene.ambient_sky_night.w;

    // Keep daylight crisp and warm; gently deepen shadow contrast at sunset/night.
    let amb_strength = mix(0.62, 0.50, night_factor);
    let sun_strength = mix(0.52, 0.34, night_factor);
    let lit = ambient * amb_strength + scene.sun_color_wet.rgb * (diff * sun_strength);

    var rgb = in.color.rgb * lit;

    // Subtle warm atmospheric rim-light for rounded diorama forms.
    let view_dir = normalize(vec3<f32>(0.0, 0.08, 1.0));
    let rim = pow(max(1.0 - max(dot(n, view_dir), 0.0), 0.0001), 2.6) * 0.14;
    let rim_color = mix(scene.sun_color_wet.rgb, scene.fog_color_unused.rgb, 0.35);
    rgb = rgb + rim_color * rim * (1.0 - is_water * 0.75) * (1.0 - clamp(emissive, 0.0, 1.0));

    // Calm horizontal ukiyo-e water shimmer streaks (high Z freq, very gentle X drift).
    if (is_water > 0.5) {
        let wave_a = sin(in.world_pos.z * 4.2 + sin(in.world_pos.x * 0.45 + time_s * 0.9) * 1.1 - time_s * 0.55);
        let wave_b = sin(in.world_pos.z * 7.5 - in.world_pos.x * 0.28 + time_s * 0.72);
        let shimmer = (wave_a * 0.65 + wave_b * 0.35) * 0.5 + 0.5;
        let streak = smoothstep(0.76, 0.97, shimmer);
        let tint = mix(scene.fog_color_unused.rgb, scene.sun_color_wet.rgb, 0.45);
        rgb = mix(rgb, tint, streak * mix(0.20, 0.11, night_factor));
    }

    // Soft emissive override (sky gradient, lanterns, fireflies, sun glow).
    rgb = mix(rgb, in.color.rgb, clamp(emissive, 0.0, 1.0));

    // Gentle atmospheric horizon fog + height-based valley mist so bases melt naturally.
    let dist_z = max(-in.world_pos.z, 0.0);
    let depth_fog = clamp((dist_z / 24.0) * fog_weight * scene.ambient_ground_fog.w, 0.0, 0.82);
    let height_mist = exp(-max(in.world_pos.y, 0.0) * 0.58)
        * clamp(fog_weight * 1.45, 0.0, 0.76)
        * (1.0 - is_water)
        * (0.24 + clamp(dist_z / 18.0, 0.0, 0.52));
    let fog_amount = clamp(max(depth_fog, height_mist), 0.0, 0.84);
    rgb = mix(rgb, scene.fog_color_unused.rgb, fog_amount);

    return vec4<f32>(rgb, in.color.a);
}
