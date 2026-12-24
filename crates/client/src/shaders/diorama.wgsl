// WebGL2-safe 2.5D Japanese diorama shader with procedural painted materials.
// Uniforms are strictly 16-byte aligned (vec4 / mat4x4 only).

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

struct VertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) material: vec4<f32>, // [emissive, fog_weight, mat_id, wetness]
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) material: vec4<f32>,
};

// Material IDs encoded in in.material.z.
const MAT_DEFAULT: f32 = 0.0;
const MAT_WOOD: f32 = 1.0;
const MAT_STONE: f32 = 2.0;
const MAT_TERRAIN: f32 = 3.0;
const MAT_FOLIAGE: f32 = 4.0;
const MAT_PAPER: f32 = 5.0;
const MAT_WATER: f32 = 6.0;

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

// WebGL2-safe hash wrapping inputs before multiplication to avoid mediump overflow.
fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p = p + dot(p, p + 45.32);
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

fn fbm2(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.65 + value_noise(p * 2.13 + vec2<f32>(17.3, 9.7)) * 0.35;
}

fn fbm3(p: vec2<f32>) -> f32 {
    let n0 = value_noise(p) * 0.56;
    let n1 = value_noise(p * 2.07 + vec2<f32>(13.1, 7.7)) * 0.29;
    let n2 = value_noise(p * 4.19 + vec2<f32>(31.4, 19.2)) * 0.15;
    return n0 + n1 + n2;
}

fn mat_eq(mat_id: f32, expected: f32) -> bool {
    return abs(mat_id - expected) < 0.25;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Planar reflection clip plane (no clip_distances builtin for WebGL2 compatibility).
    if (scene.fog_color_clip.w > 0.5 && in.world_pos.y < -0.02) {
        discard;
    }

    let emissive = clamp(in.material.x, 0.0, 1.0);
    let fog_weight = in.material.y;
    let mat_id = in.material.z;
    let wetness = clamp(in.material.w, 0.0, 1.0);
    let is_water = mat_eq(mat_id, MAT_WATER);
    let time_s = scene.sun_dir_time.w;
    let night_factor = scene.ambient_sky_night.w;

    // Safe normal for WebGL2.
    let n_len = max(length(in.normal), 0.0001);
    let n = in.normal / n_len;
    let sun_dir = scene.sun_dir_time.xyz;

    let to_cam = scene.camera_pos_phase.xyz - in.world_pos;
    let view_dir = to_cam / max(length(to_cam), 0.0001);

    // Procedural painted albedo + surface sheen modulation (skipped on pure emissives).
    var albedo = in.color.rgb;
    var spec_strength = 0.0;
    var spec_power = 22.0;
    var backlit_boost = 0.0;

    if (emissive < 0.99) {
        if (mat_eq(mat_id, MAT_WOOD)) {
            // Align cedar/lacquer wood fibers along pillar (vertical) or beam (horizontal) axis.
            let is_horizontal_face = abs(n.y) > 0.65;
            var grain_uv = vec2<f32>(in.world_pos.x * 5.8 + in.world_pos.z * 5.8, in.world_pos.y * 0.85);
            if (is_horizontal_face) {
                grain_uv = vec2<f32>(in.world_pos.x * 4.8, in.world_pos.z * 0.75);
            }
            let warp = value_noise(grain_uv * 0.48 + vec2<f32>(3.1, 7.4)) * 1.65;
            let ring = sin(grain_uv.x * 3.14159 + warp * 2.4) * 0.5 + 0.5;
            let fine_fiber = value_noise(vec2<f32>(grain_uv.x * 2.6, grain_uv.y * 0.55));
            let grain = mix(ring, fine_fiber, 0.48);
            // Gentle darkened grain bands & subtle warm lacquer sheen.
            albedo = albedo * (0.88 + grain * 0.22);
            spec_strength = mix(0.14, 0.08, night_factor) * (0.75 + grain * 0.25);
            spec_power = 28.0;
        } else if (mat_eq(mat_id, MAT_STONE)) {
            // Multi-octave stone grain + damp mossy patina near y = 0.
            let uv_s = in.world_pos.xy * 1.8 + vec2<f32>(in.world_pos.z * 1.37, -in.world_pos.z * 0.91);
            let coarse = fbm3(uv_s);
            let speckle = value_noise(uv_s * 5.2 + vec2<f32>(11.7, 23.3));
            let stone_mod = 0.84 + coarse * 0.24 + (speckle - 0.5) * 0.12;
            albedo = albedo * stone_mod;

            let base_moss = 1.0 - smoothstep(0.0, 0.65, in.world_pos.y);
            let moss_patch = smoothstep(0.32, 0.78, fbm2(vec2<f32>(in.world_pos.x * 2.2, in.world_pos.z * 2.2 + in.world_pos.y * 1.4)));
            let moss_mask = base_moss * (0.45 + moss_patch * 0.55) * (0.65 + clamp(n.y, 0.0, 1.0) * 0.35);
            // Derive mossy olive tint from ambient ground/sky so it stays harmonious in all color spaces & phases.
            let moss_tint = mix(scene.ambient_ground_fog.rgb, albedo * vec3<f32>(0.62, 0.95, 0.66), 0.55);
            albedo = mix(albedo, moss_tint, moss_mask * 0.62);
        } else if (mat_eq(mat_id, MAT_TERRAIN)) {
            // Watercolor forest-slope brush texture on mountains & valley hills.
            let slope_uv = vec2<f32>(in.world_pos.x * 0.24 + in.world_pos.z * 0.11, in.world_pos.y * 0.52);
            let wash = fbm3(slope_uv);
            let brush_stroke = value_noise(vec2<f32>(in.world_pos.x * 0.68, in.world_pos.y * 1.85 + in.world_pos.z * 0.25));
            let slope_steep = clamp(1.0 - abs(n.y), 0.0, 1.0);
            let dapple = mix(wash, brush_stroke, 0.38);
            let ridge_warmth = smoothstep(0.4, 3.8, in.world_pos.y) * 0.06;
            albedo = albedo * (0.87 + dapple * 0.24 - slope_steep * 0.04 + ridge_warmth);
        } else if (mat_eq(mat_id, MAT_FOLIAGE)) {
            // Painterly cedar/pine canopy & bamboo botanical dapple + backlit leaf edge.
            let leaf_uv = vec2<f32>(in.world_pos.x * 2.4 + in.world_pos.z * 1.7, in.world_pos.y * 2.9);
            let cluster = fbm2(leaf_uv);
            let speck = value_noise(leaf_uv * 2.7 + vec2<f32>(5.3, 14.9));
            let dapple = cluster * 0.65 + speck * 0.35;
            albedo = albedo * (0.82 + dapple * 0.34);
            let back_dot = max(dot(-sun_dir, view_dir), 0.0);
            backlit_boost = pow(back_dot, 3.0) * (0.28 + dapple * 0.30) * mix(0.24, 0.08, night_factor);
        } else if (mat_eq(mat_id, MAT_PAPER)) {
            // Delicate washi micro-fiber texture; wetness dampens sheen and cools tone slightly.
            let paper_uv = in.world_pos.xy * 11.5 + vec2<f32>(in.world_pos.z * 9.3, -in.world_pos.z * 7.1);
            let mottle = fbm2(paper_uv * 0.55);
            let fiber_u = value_noise(vec2<f32>(paper_uv.x * 0.45, paper_uv.y * 3.8));
            let fiber_v = value_noise(vec2<f32>(paper_uv.x * 3.5 + 19.2, paper_uv.y * 0.52 + 8.6));
            let washi = (mottle - 0.5) * 0.08 + (fiber_u - 0.5) * 0.04 + (fiber_v - 0.5) * 0.03;
            let dry_factor = 1.0 - wetness;
            albedo = albedo * (1.0 + washi * (0.65 + dry_factor * 0.35));
            // Damp paper cools very gently and loses crisp warm brightness.
            let cool_damp = albedo * vec3<f32>(0.84, 0.88, 0.94);
            albedo = mix(albedo, cool_damp, wetness * 0.38);
            spec_strength = mix(0.015, 0.075, dry_factor) * mix(1.0, 0.45, night_factor);
            spec_power = mix(12.0, 20.0, dry_factor);
        }
    }

    // Warm half-Lambert wrapped diffuse blended with crisp origami fold accent + hemisphere ambient.
    let ndl_raw = dot(n, sun_dir);
    let half_lambert = ndl_raw * 0.5 + 0.5;
    let wrapped = half_lambert * half_lambert;
    let crisp = max(ndl_raw, 0.0);
    let diff = mix(wrapped, crisp, 0.34);
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(scene.ambient_ground_fog.rgb, scene.ambient_sky_night.rgb, hemi);

    // Keep daylight crisp and warm; gently deepen shadow contrast at sunset/night.
    let amb_strength = mix(0.62, 0.50, night_factor);
    let sun_strength = mix(0.54, 0.34, night_factor);
    let lit = ambient * amb_strength + scene.sun_color_wet.rgb * (diff * sun_strength);

    var rgb = albedo * lit;

    // Contact Ambient Occlusion near y = 0 & soft underside crevice AO for non-emissive solid geometry.
    if (!is_water && emissive < 0.99) {
        let ground_ao = mix(0.76, 1.0, smoothstep(-0.05, 0.55, in.world_pos.y));
        let crevice_ao = mix(0.84, 1.0, smoothstep(-0.85, 0.35, n.y));
        let ao = mix(ground_ao * crevice_ao, 1.0, emissive);
        rgb = rgb * ao;
    }

    // Soft backlit foliage edge + restrained wood lacquer / dry washi sheen.
    if (backlit_boost > 0.0) {
        rgb = rgb + scene.sun_color_wet.rgb * albedo * backlit_boost * (1.0 - emissive);
    }
    if (spec_strength > 0.0) {
        let half_vec = normalize(sun_dir + view_dir);
        let spec = pow(max(dot(n, half_vec), 0.0), spec_power) * spec_strength;
        rgb = rgb + scene.sun_color_wet.rgb * spec * (1.0 - emissive);
    }

    // Subtle warm atmospheric rim-light for rounded diorama forms.
    let rim = pow(max(1.0 - max(dot(n, view_dir), 0.0), 0.0001), 2.6) * 0.14;
    let rim_color = mix(scene.sun_color_wet.rgb, scene.fog_color_clip.rgb, 0.35);
    let water_rim_damp = select(1.0, 0.25, is_water);
    rgb = rgb + rim_color * rim * water_rim_damp * (1.0 - emissive);

    // Fallback calm horizontal ukiyo-e shimmer if water geometry is routed through diorama.wgsl.
    if (is_water) {
        let wave_a = sin(in.world_pos.z * 4.2 + sin(in.world_pos.x * 0.45 + time_s * 0.9) * 1.1 - time_s * 0.55);
        let wave_b = sin(in.world_pos.z * 7.5 - in.world_pos.x * 0.28 + time_s * 0.72);
        let shimmer = (wave_a * 0.65 + wave_b * 0.35) * 0.5 + 0.5;
        let streak = smoothstep(0.76, 0.97, shimmer);
        let tint = mix(scene.fog_color_clip.rgb, scene.sun_color_wet.rgb, 0.45);
        rgb = mix(rgb, tint, streak * mix(0.20, 0.11, night_factor));
    }

    // Soft emissive override (sky gradient, lanterns, fireflies, sun/moon glow).
    rgb = mix(rgb, in.color.rgb, emissive);

    // Gentle atmospheric horizon fog + height-based valley mist so bases melt naturally.
    let dist_z = max(-in.world_pos.z, 0.0);
    let depth_fog = clamp((dist_z / 24.0) * fog_weight * scene.ambient_ground_fog.w, 0.0, 0.82);
    let water_mist_mask = select(1.0, 0.0, is_water);
    let height_mist = exp(-max(in.world_pos.y, 0.0) * 0.58)
        * clamp(fog_weight * 1.45, 0.0, 0.76)
        * water_mist_mask
        * (0.24 + clamp(dist_z / 18.0, 0.0, 0.52));
    let fog_amount = clamp(max(depth_fog, height_mist), 0.0, 0.84);
    rgb = mix(rgb, scene.fog_color_clip.rgb, fog_amount);

    return vec4<f32>(rgb, in.color.a);
}
