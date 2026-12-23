use bytemuck::{Pod, Zeroable};
use kaze_core::{
    DayPhase, WorldSnapshot, CEILING_Y, CRANE_VISUAL_HALF_H, CRANE_VISUAL_HALF_W,
    GATE_PILLAR_HALF_W, LANTERN_RADIUS, WATER_Y,
};

pub const WORLD_MIN_Y: f32 = -0.6;
pub const WORLD_MAX_Y: f32 = 10.6;
pub const WORLD_HEIGHT: f32 = WORLD_MAX_Y - WORLD_MIN_Y;
pub const CRANE_SCREEN_X_RATIO: f32 = 0.30;

// Day-phase palettes matching DESIGN.md exactly.
pub const DAWN_SKY: u32 = 0xF4EDE1;
pub const DAWN_HORIZON: u32 = 0xDCE5E2;
pub const DAWN_TORII: u32 = 0xC84B31;
pub const DAWN_TORII_SHADOW: u32 = 0xA83B24;
pub const DAWN_BAMBOO: u32 = 0x5D7A62;
pub const DAWN_INDIGO: u32 = 0x4A5E7A;
pub const DAWN_LIGHT: u32 = 0xFFF5E4;

pub const SUNSET_SKY: u32 = 0xF6CFA6;
pub const SUNSET_HORIZON: u32 = 0xE08E6D;
pub const SUNSET_TORII: u32 = 0xB83A2D;
pub const SUNSET_TORII_SHADOW: u32 = 0x8E2A20;
pub const SUNSET_BAMBOO: u32 = 0x6E5448;
pub const SUNSET_DUSK: u32 = 0x3B3E52;
pub const SUNSET_LIGHT: u32 = 0xFFD28A;

pub const NIGHT_SKY: u32 = 0x1F2B46;
pub const NIGHT_HORIZON: u32 = 0x374B6E;
pub const NIGHT_TORII: u32 = 0xD45B3F;
pub const NIGHT_TORII_SHADOW: u32 = 0xA6412B;
pub const NIGHT_PINE: u32 = 0x1D2F32;
pub const NIGHT_LIGHT: u32 = 0xFFB85C;

pub const SUMI_INK: u32 = 0x2A2622;
pub const WASHI_SURFACE: u32 = 0xFAF5EC;
pub const EMA_CEDAR: u32 = 0xC4A882;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
    };
}

pub fn srgb_to_linear(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb_hex_to_linear(hex: u32, alpha: f32) -> [f32; 4] {
    let r = f64::from((hex >> 16) & 0xFF) / 255.0;
    let g = f64::from((hex >> 8) & 0xFF) / 255.0;
    let b = f64::from(hex & 0xFF) / 255.0;
    [
        srgb_to_linear(r) as f32,
        srgb_to_linear(g) as f32,
        srgb_to_linear(b) as f32,
        alpha,
    ]
}

pub fn srgb_hex_to_color(hex: u32, alpha: f32, is_srgb: bool) -> [f32; 4] {
    if is_srgb {
        srgb_hex_to_linear(hex, alpha)
    } else {
        let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
        let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
        let b = (hex & 0xFF) as f32 / 255.0;
        [r, g, b, alpha]
    }
}

/// Applies the damp paper luminance drop (up to ~22% darker and slightly cooler at `wetness = 1.0`).
pub fn wet_paper_color(hex: u32, wetness: f32, alpha: f32, is_srgb: bool) -> [f32; 4] {
    let w = wetness.clamp(0.0, 1.0);
    let r = ((hex >> 16) & 0xFF) as f64 / 255.0;
    let g = ((hex >> 8) & 0xFF) as f64 / 255.0;
    let b = (hex & 0xFF) as f64 / 255.0;

    let r = (r * (1.0 - 0.24 * f64::from(w))).clamp(0.0, 1.0);
    let g = (g * (1.0 - 0.22 * f64::from(w))).clamp(0.0, 1.0);
    let b = (b * (1.0 - 0.16 * f64::from(w))).clamp(0.0, 1.0);

    if is_srgb {
        [
            srgb_to_linear(r) as f32,
            srgb_to_linear(g) as f32,
            srgb_to_linear(b) as f32,
            alpha,
        ]
    } else {
        [r as f32, g as f32, b as f32, alpha]
    }
}

pub fn sky_hex_for_phase(phase: DayPhase) -> u32 {
    match phase {
        DayPhase::DawnMist => DAWN_SKY,
        DayPhase::AutumnSunset => SUNSET_SKY,
        DayPhase::LanternFestival => NIGHT_SKY,
    }
}

pub fn clear_color_for_phase(phase: DayPhase, is_srgb: bool) -> wgpu::Color {
    let [r, g, b, a] = srgb_hex_to_color(sky_hex_for_phase(phase), 1.0, is_srgb);
    wgpu::Color {
        r: f64::from(r),
        g: f64::from(g),
        b: f64::from(b),
        a: f64::from(a),
    }
}

#[derive(Debug, Clone, Copy)]
struct PhasePalette {
    sky: u32,
    horizon: u32,
    hill: u32,
    water_top: u32,
    water_deep: u32,
    water_foam: u32,
    torii: u32,
    torii_shadow: u32,
    torii_cap: u32,
    bamboo: u32,
    bamboo_leaf: u32,
    mist: u32,
    light: u32,
    lantern_body: u32,
    crane_upper: u32,
    crane_body: u32,
    crane_far: u32,
    crane_accent: u32,
}

impl PhasePalette {
    fn for_phase(phase: DayPhase) -> Self {
        match phase {
            DayPhase::DawnMist => Self {
                sky: DAWN_SKY,
                horizon: DAWN_HORIZON,
                hill: 0xC8D5D2,
                water_top: 0xDCE5E2,
                water_deep: 0xA8BFBB,
                water_foam: 0xFAF5EC,
                torii: DAWN_TORII,
                torii_shadow: DAWN_TORII_SHADOW,
                torii_cap: SUMI_INK,
                bamboo: DAWN_BAMBOO,
                bamboo_leaf: 0x76947A,
                mist: DAWN_HORIZON,
                light: DAWN_LIGHT,
                lantern_body: 0xDF8F44,
                crane_upper: WASHI_SURFACE,
                crane_body: 0xECE2D0,
                crane_far: 0xD7CBB6,
                crane_accent: DAWN_TORII,
            },
            DayPhase::AutumnSunset => Self {
                sky: SUNSET_SKY,
                horizon: SUNSET_HORIZON,
                hill: 0xC98D72,
                water_top: 0xD99679,
                water_deep: 0x8F5B54,
                water_foam: SUNSET_LIGHT,
                torii: SUNSET_TORII,
                torii_shadow: SUNSET_TORII_SHADOW,
                torii_cap: SUNSET_DUSK,
                bamboo: SUNSET_BAMBOO,
                bamboo_leaf: 0x8A6650,
                mist: 0xEBC2A4,
                light: SUNSET_LIGHT,
                lantern_body: 0xE88F3C,
                crane_upper: WASHI_SURFACE,
                crane_body: 0xF0DAC0,
                crane_far: 0xD9BC9E,
                crane_accent: SUNSET_TORII,
            },
            DayPhase::LanternFestival => Self {
                sky: NIGHT_SKY,
                horizon: NIGHT_HORIZON,
                hill: 0x283854,
                water_top: 0x2B3D5E,
                water_deep: 0x182339,
                water_foam: DAWN_INDIGO,
                torii: NIGHT_TORII,
                torii_shadow: NIGHT_TORII_SHADOW,
                torii_cap: NIGHT_PINE,
                bamboo: NIGHT_PINE,
                bamboo_leaf: 0x2C4547,
                mist: 0x4A5E7A,
                light: NIGHT_LIGHT,
                lantern_body: 0xEB9434,
                crane_upper: 0xF4EDE1,
                crane_body: 0xDCD3C6,
                crane_far: 0xBFB7AC,
                crane_accent: NIGHT_TORII,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub left: f32,
    pub right: f32,
    pub width: f32,
    pub bottom: f32,
    pub top: f32,
}

impl Camera {
    /// Always preserves vertical world corridor `[-0.6, 10.6]`, derives visible
    /// width from aspect ratio, and anchors `crane_x` at 30% from the left edge.
    pub fn from_viewport(crane_x: f32, pixel_width: u32, pixel_height: u32) -> Self {
        let aspect = (pixel_width as f32 / pixel_height.max(1) as f32).clamp(0.25, 4.0);
        let width = WORLD_HEIGHT * aspect;
        let left = crane_x - width * CRANE_SCREEN_X_RATIO;
        Self {
            left,
            right: left + width,
            width,
            bottom: WORLD_MIN_Y,
            top: WORLD_MAX_Y,
        }
    }

    pub fn world_to_ndc(&self, wx: f32, wy: f32) -> [f32; 2] {
        let nx = ((wx - self.left) / self.width) * 2.0 - 1.0;
        let ny = ((wy - self.bottom) / WORLD_HEIGHT) * 2.0 - 1.0;
        [nx, ny]
    }
}

struct MeshBuilder {
    camera: Camera,
    is_srgb: bool,
    vertices: Vec<Vertex>,
}

impl MeshBuilder {
    fn new(camera: Camera, is_srgb: bool) -> Self {
        Self {
            camera,
            is_srgb,
            vertices: Vec::with_capacity(512),
        }
    }

    fn color(&self, hex: u32, alpha: f32) -> [f32; 4] {
        srgb_hex_to_color(hex, alpha, self.is_srgb)
    }

    fn tri(&mut self, a: [f32; 2], b: [f32; 2], c: [f32; 2], color: [f32; 4]) {
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(a[0], a[1]),
            color,
        });
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(b[0], b[1]),
            color,
        });
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(c[0], c[1]),
            color,
        });
    }

    fn tri_grad(
        &mut self,
        a: ([f32; 2], [f32; 4]),
        b: ([f32; 2], [f32; 4]),
        c: ([f32; 2], [f32; 4]),
    ) {
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(a.0[0], a.0[1]),
            color: a.1,
        });
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(b.0[0], b.0[1]),
            color: b.1,
        });
        self.vertices.push(Vertex {
            pos: self.camera.world_to_ndc(c.0[0], c.0[1]),
            color: c.1,
        });
    }

    fn quad_grad(&mut self, x0: f32, x1: f32, y0: f32, y1: f32, bottom: [f32; 4], top: [f32; 4]) {
        self.tri_grad(([x0, y0], bottom), ([x1, y0], bottom), ([x1, y1], top));
        self.tri_grad(([x0, y0], bottom), ([x1, y1], top), ([x0, y1], top));
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4]) {
        self.tri([x0, y0], [x1, y0], [x1, y1], color);
        self.tri([x0, y0], [x1, y1], [x0, y1], color);
    }

    fn line_quad(&mut self, a: [f32; 2], b: [f32; 2], half_thickness: f32, color: [f32; 4]) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len <= 1e-5 {
            return;
        }
        let nx = (-dy / len) * half_thickness;
        let ny = (dx / len) * half_thickness;
        let p0 = [a[0] + nx, a[1] + ny];
        let p1 = [a[0] - nx, a[1] - ny];
        let p2 = [b[0] - nx, b[1] - ny];
        let p3 = [b[0] + nx, b[1] + ny];
        self.tri(p0, p1, p2, color);
        self.tri(p0, p2, p3, color);
    }

    fn rotated_rect(
        &mut self,
        center: [f32; 2],
        half_w: f32,
        half_h: f32,
        angle: f32,
        color: [f32; 4],
    ) {
        let (s, c) = angle.sin_cos();
        let xform = |lx: f32, ly: f32| [center[0] + lx * c - ly * s, center[1] + lx * s + ly * c];
        let p0 = xform(-half_w, -half_h);
        let p1 = xform(half_w, -half_h);
        let p2 = xform(half_w, half_h);
        let p3 = xform(-half_w, half_h);
        self.tri(p0, p1, p2, color);
        self.tri(p0, p2, p3, color);
    }

    fn regular_polygon(
        &mut self,
        center: [f32; 2],
        rx: f32,
        ry: f32,
        segments: usize,
        color: [f32; 4],
    ) {
        let step = std::f32::consts::TAU / segments as f32;
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            self.tri(
                center,
                [center[0] + a0.cos() * rx, center[1] + a0.sin() * ry],
                [center[0] + a1.cos() * rx, center[1] + a1.sin() * ry],
                color,
            );
        }
    }
}

pub fn build_scene_vertices(
    snapshot: &WorldSnapshot,
    pixel_width: u32,
    pixel_height: u32,
    is_srgb: bool,
) -> Vec<Vertex> {
    let camera = Camera::from_viewport(snapshot.crane.x, pixel_width, pixel_height);
    let palette = PhasePalette::for_phase(snapshot.day_phase);
    let mut m = MeshBuilder::new(camera, is_srgb);
    let time_s = snapshot.tick as f32 * kaze_core::FIXED_DT;

    // 1. Sky horizon gradient band.
    let sky_c = m.color(palette.sky, 1.0);
    let horizon_c = m.color(palette.horizon, 1.0);
    m.quad_grad(
        camera.left,
        camera.right,
        WATER_Y,
        WORLD_MAX_Y,
        horizon_c,
        sky_c,
    );

    // 2. Soft parallax mountain silhouette (layer 1).
    let hill_c = m.color(palette.hill, 0.55);
    let parallax = snapshot.crane.x * 0.14;
    let span = 8.0;
    let start_idx = ((camera.left + parallax) / span).floor() as i32 - 1;
    let end_idx = ((camera.right + parallax) / span).ceil() as i32 + 1;
    for idx in start_idx..=end_idx {
        let base_x = idx as f32 * span - parallax;
        let peak_h = 2.4 + ((idx.abs() * 37) % 10) as f32 * 0.22;
        m.tri(
            [base_x - 2.5, WATER_Y],
            [base_x + span + 2.5, WATER_Y],
            [base_x + span * 0.5, peak_h],
            hill_c,
        );
    }

    // 3. Mist zones (translucent cool bands).
    for mist in &snapshot.mist_zones {
        let x0 = mist.x;
        let x1 = mist.x + mist.width;
        if x1 < camera.left - 1.0 || x0 > camera.right + 1.0 {
            continue;
        }
        let alpha = (0.14 + mist.intensity * 0.22).clamp(0.10, 0.42);
        let mist_low = m.color(palette.mist, alpha);
        let mist_high = m.color(palette.mist, alpha * 0.35);
        m.quad_grad(x0, x1, WATER_Y, CEILING_Y + 0.4, mist_low, mist_high);
        let ribbon_c = m.color(palette.light, alpha * 0.45);
        let drift = (time_s * 0.35 + mist.id as f32).sin() * 0.25;
        m.rect(x0 + 0.2, 3.2 + drift, x1 - 0.2, 4.1 + drift, ribbon_c);
        m.rect(x0 + 0.5, 6.4 - drift, x1 - 0.4, 7.1 - drift, ribbon_c);
    }

    // 4. Bamboo stalks swaying with wake & wind.
    let bamboo_c = m.color(palette.bamboo, 0.90);
    let leaf_c = m.color(palette.bamboo_leaf, 0.85);
    for bamboo in &snapshot.bamboos {
        if bamboo.x < camera.left - 2.0 || bamboo.x > camera.right + 2.0 {
            continue;
        }
        let segments = 5usize;
        let seg_len = bamboo.height / segments as f32;
        let mut cur = [bamboo.x, WATER_Y];
        for i in 0..segments {
            let t = (i + 1) as f32 / segments as f32;
            let angle = bamboo.sway_angle * (t * t);
            let next = [
                cur[0] + angle.sin() * seg_len,
                cur[1] + angle.cos() * seg_len,
            ];
            let half_w = 0.085 - 0.032 * t;
            m.line_quad(cur, next, half_w, bamboo_c);
            if i >= 3 {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                m.tri(
                    next,
                    [next[0] + side * 0.42, next[1] + 0.16],
                    [next[0] + side * 0.24, next[1] - 0.06],
                    leaf_c,
                );
            }
            cur = next;
        }
    }

    // 5. Onsen pools and rising warm steam columns.
    let cedar_c = m.color(EMA_CEDAR, 0.95);
    let steam_low = m.color(palette.light, 0.34);
    let steam_high = m.color(palette.light, 0.0);
    for onsen in &snapshot.onsens {
        let x0 = onsen.x;
        let x1 = onsen.x + onsen.width;
        if x1 < camera.left - 1.0 || x0 > camera.right + 1.0 {
            continue;
        }
        // Subtle rising steam curtain (3 overlapping translucent plumes).
        for i in 0..3 {
            let frac = (i as f32 + 0.5) / 3.0;
            let cx = x0 + onsen.width * frac;
            let sway = (time_s * 1.4 + onsen.id as f32 + i as f32 * 1.3).sin() * 0.18;
            let w = onsen.width * 0.26;
            m.quad_grad(
                cx - w + sway * 0.3,
                cx + w + sway * 0.3,
                WATER_Y + 0.04,
                5.4 + (i % 2) as f32 * 1.1,
                steam_low,
                steam_high,
            );
        }
        // Warm pool basin rim.
        m.rect(
            x0 - 0.12,
            WATER_Y - 0.10,
            x1 + 0.12,
            WATER_Y + 0.12,
            cedar_c,
        );
        let warm_water = m.color(palette.light, 0.55);
        m.rect(
            x0 + 0.04,
            WATER_Y - 0.04,
            x1 - 0.04,
            WATER_Y + 0.09,
            warm_water,
        );
    }

    // 6. Vermilion Torii gates matching physics hitbox dimensions.
    let torii_c = m.color(palette.torii, 1.0);
    let torii_shadow_c = m.color(palette.torii_shadow, 1.0);
    let torii_cap_c = m.color(palette.torii_cap, 1.0);
    let guide_c = m.color(palette.light, 0.26);
    for gate in &snapshot.gates {
        if gate.x < camera.left - 2.0 || gate.x > camera.right + 2.0 {
            continue;
        }
        let gap_top = gate.gap_center_y + gate.gap_half_height;
        let gap_bottom = gate.gap_center_y - gate.gap_half_height;
        let hw = GATE_PILLAR_HALF_W;

        // Subtle center flow guide before gate is cleared.
        if !gate.passed {
            m.rect(
                gate.x - 0.04,
                gate.gap_center_y - 0.34,
                gate.x + 0.04,
                gate.gap_center_y + 0.34,
                guide_c,
            );
            m.regular_polygon([gate.x, gate.gap_center_y], 0.10, 0.10, 8, guide_c);
        }

        // Lower pillar (solid hitbox below gap).
        if gap_bottom > WATER_Y {
            m.rect(gate.x - hw, WATER_Y, gate.x + hw, gap_bottom, torii_c);
            m.rect(gate.x, WATER_Y, gate.x + hw, gap_bottom, torii_shadow_c);
            // Crossbar cap at lower opening edge.
            m.rect(
                gate.x - hw - 0.22,
                gap_bottom - 0.18,
                gate.x + hw + 0.22,
                gap_bottom,
                torii_c,
            );
            m.rect(
                gate.x - hw - 0.06,
                WATER_Y,
                gate.x + hw + 0.06,
                WATER_Y + 0.28,
                torii_cap_c,
            );
        }

        // Upper pillar & overhanging kasagi crossbeam (solid hitbox above gap).
        if gap_top < CEILING_Y {
            m.rect(gate.x - hw, gap_top, gate.x + hw, CEILING_Y + 0.6, torii_c);
            m.rect(
                gate.x,
                gap_top,
                gate.x + hw,
                CEILING_Y + 0.6,
                torii_shadow_c,
            );
            // Lower nuki beam above gap.
            m.rect(
                gate.x - hw - 0.34,
                gap_top,
                gate.x + hw + 0.34,
                gap_top + 0.18,
                torii_c,
            );
            // Signature overhanging kasagi beam + dark cap.
            m.rect(
                gate.x - hw - 0.56,
                gap_top + 0.28,
                gate.x + hw + 0.56,
                gap_top + 0.52,
                torii_c,
            );
            m.rect(
                gate.x - hw - 0.62,
                gap_top + 0.48,
                gate.x + hw + 0.62,
                gap_top + 0.60,
                torii_cap_c,
            );
        }
    }

    // 7. Hanging lanterns (rope + warm halo + swaying amber body).
    let rope_c = m.color(SUMI_INK, 0.72);
    let cap_c = m.color(SUMI_INK, 0.90);
    let glow_alpha = if snapshot.day_phase == DayPhase::LanternFestival {
        0.28
    } else {
        0.16
    };
    let halo_c = m.color(palette.light, glow_alpha);
    let lantern_c = m.color(palette.lantern_body, 0.96);
    let lantern_inner_c = m.color(palette.light, 0.75);
    for lantern in &snapshot.lanterns {
        if lantern.x < camera.left - 2.0 || lantern.x > camera.right + 2.0 {
            continue;
        }
        m.line_quad(
            [lantern.anchor_x, lantern.anchor_y],
            [lantern.x, lantern.y],
            0.025,
            rope_c,
        );
        m.regular_polygon(
            [lantern.x, lantern.y],
            LANTERN_RADIUS * 2.1,
            LANTERN_RADIUS * 2.1,
            12,
            halo_c,
        );
        m.rotated_rect(
            [lantern.x, lantern.y],
            LANTERN_RADIUS * 0.76,
            LANTERN_RADIUS * 0.96,
            lantern.angle,
            lantern_c,
        );
        m.rotated_rect(
            [lantern.x, lantern.y],
            LANTERN_RADIUS * 0.36,
            LANTERN_RADIUS * 0.56,
            lantern.angle,
            lantern_inner_c,
        );
        let (s, c) = lantern.angle.sin_cos();
        let top = [
            lantern.x - s * LANTERN_RADIUS * 0.98,
            lantern.y + c * LANTERN_RADIUS * 0.98,
        ];
        let bot = [
            lantern.x + s * LANTERN_RADIUS * 0.98,
            lantern.y - c * LANTERN_RADIUS * 0.98,
        ];
        m.rotated_rect(top, LANTERN_RADIUS * 0.55, 0.055, lantern.angle, cap_c);
        m.rotated_rect(bot, LANTERN_RADIUS * 0.48, 0.055, lantern.angle, cap_c);
    }

    // 8. Water band below y = 0 + skim ripple indicator.
    let water_top_c = m.color(palette.water_top, 0.96);
    let water_deep_c = m.color(palette.water_deep, 1.0);
    m.quad_grad(
        camera.left,
        camera.right,
        WORLD_MIN_Y,
        WATER_Y,
        water_deep_c,
        water_top_c,
    );
    let foam_c = m.color(palette.water_foam, 0.75);
    m.rect(
        camera.left,
        WATER_Y - 0.03,
        camera.right,
        WATER_Y + 0.03,
        foam_c,
    );

    if snapshot.crane.skimming {
        let ripple_c = m.color(palette.light, 0.72);
        let pulse = (time_s * 8.0).sin() * 0.14;
        m.rect(
            snapshot.crane.x - 0.75 - pulse,
            WATER_Y - 0.02,
            snapshot.crane.x + 0.55 + pulse,
            WATER_Y + 0.06,
            ripple_c,
        );
        m.rect(
            snapshot.crane.x - 1.35 + pulse * 0.5,
            WATER_Y - 0.14,
            snapshot.crane.x - 0.15,
            WATER_Y - 0.08,
            m.color(palette.light, 0.42),
        );
    }

    // 9. Origami crane silhouette (3 main faceted paper triangles + wetness darkening).
    let crane = &snapshot.crane;
    let hw = CRANE_VISUAL_HALF_W;
    let hh = CRANE_VISUAL_HALF_H;
    let (sp, cp) = crane.pitch.sin_cos();
    let xform = |lx: f32, ly: f32| [crane.x + lx * cp - ly * sp, crane.y + lx * sp + ly * cp];

    let dive_tuck = if crane.diving { 0.35 } else { 1.0 };
    let wing_y = hh * 1.45 * crane.wing_angle.sin() * dive_tuck;
    let far_wing_y = -hh * 0.92 * crane.wing_angle.sin() * dive_tuck - hh * 0.25;

    let upper_c = wet_paper_color(palette.crane_upper, snapshot.wetness, 1.0, is_srgb);
    let body_c = wet_paper_color(palette.crane_body, snapshot.wetness, 1.0, is_srgb);
    let far_c = wet_paper_color(palette.crane_far, snapshot.wetness, 1.0, is_srgb);

    // Triangle 1: Far wing / tail lower fold.
    m.tri(
        xform(-hw * 0.85, hh * 0.08),
        xform(hw * 0.12, -hh * 0.10),
        xform(-hw * 0.25, far_wing_y),
        far_c,
    );
    // Triangle 2: Main folded body (tail -> chest -> beak).
    m.tri(
        xform(-hw * 1.05, hh * 0.22),
        xform(hw * 1.12, 0.0),
        xform(-hw * 0.12, -hh * 0.56),
        body_c,
    );
    // Triangle 3: Upper sweeping origami wing.
    m.tri(
        xform(-hw * 0.38, hh * 0.04),
        xform(hw * 0.38, hh * 0.10),
        xform(-hw * 0.18, wing_y.max(hh * 0.36)),
        upper_c,
    );
    // Subtle vermilion crown/fold tip for high readability against pale sky.
    let accent_c = wet_paper_color(palette.crane_accent, snapshot.wetness, 0.95, is_srgb);
    m.tri(
        xform(hw * 0.72, hh * 0.06),
        xform(hw * 1.12, 0.0),
        xform(hw * 0.68, -hh * 0.12),
        accent_c,
    );

    m.vertices
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_core::{GameMode, Simulation};

    #[test]
    fn camera_preserves_vertical_corridor_and_anchors_crane_at_30_percent() {
        for (w, h) in [(1280, 720), (390, 844)] {
            let crane_x = 14.5;
            let cam = Camera::from_viewport(crane_x, w, h);
            let [cx_ndc, _] = cam.world_to_ndc(crane_x, 5.0);
            assert!(
                (cx_ndc - (-0.40)).abs() < 1e-5,
                "expected crane at 30% width (ndc -0.40) for {w}x{h}, got {cx_ndc}"
            );
            let [_, bot_ndc] = cam.world_to_ndc(crane_x, WORLD_MIN_Y);
            let [_, top_ndc] = cam.world_to_ndc(crane_x, WORLD_MAX_Y);
            assert!((bot_ndc - (-1.0)).abs() < 1e-5);
            assert!((top_ndc - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn wet_paper_color_darkens_up_to_approx_22_percent() {
        let dry = wet_paper_color(WASHI_SURFACE, 0.0, 1.0, false);
        let wet = wet_paper_color(WASHI_SURFACE, 1.0, 1.0, false);
        assert!(wet[0] < dry[0] && wet[1] < dry[1] && wet[2] < dry[2]);
        let ratio_g = wet[1] / dry[1];
        assert!(
            (0.75..=0.81).contains(&ratio_g),
            "expected ~22% green/luma drop, got ratio {ratio_g}"
        );
    }

    #[test]
    fn srgb_hex_to_linear_converts_dawn_sky() {
        let linear = srgb_hex_to_linear(DAWN_SKY, 1.0);
        assert_eq!(linear[3], 1.0);
        assert!(linear[0] < (0xF4 as f32 / 255.0));
        assert!(linear[1] < (0xED as f32 / 255.0));
        assert!(linear[2] < (0xE1 as f32 / 255.0));
    }

    #[test]
    fn scene_vertices_are_non_empty_multiple_of_three_and_finite() {
        let sim = Simulation::new(12, GameMode::Classic);
        let snap = sim.snapshot();
        let verts = build_scene_vertices(&snap, 1280, 720, true);
        assert!(!verts.is_empty());
        assert_eq!(verts.len() % 3, 0);
        for v in &verts {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
            for c in v.color {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            }
        }
    }
}
