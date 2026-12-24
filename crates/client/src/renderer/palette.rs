use kaze_core::DayPhase;

// Approved day-phase hex tokens matching DESIGN.md exactly.
pub const DAY_SKY: u32 = 0xF4EDE1;
pub const DAY_HORIZON: u32 = 0xDCE5E2;
pub const DAY_TORII: u32 = 0xC84B31;
pub const DAY_TORII_SHADOW: u32 = 0xA83B24;
pub const DAY_BAMBOO: u32 = 0x5D7A62;
pub const DAY_INDIGO: u32 = 0x4A5E7A;
pub const DAY_LIGHT: u32 = 0xFFF5E4;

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

pub const DAWN_SKY: u32 = 0xC7B8C8;
pub const DAWN_HORIZON: u32 = 0xF3C8B2;
pub const DAWN_TORII: u32 = 0xC9523A;
pub const DAWN_TORII_SHADOW: u32 = 0x9C3A28;
pub const DAWN_SAGE: u32 = 0x566B66;
pub const DAWN_SLATE: u32 = 0x677487;
pub const DAWN_LIGHT: u32 = 0xFFE2BE;

pub const SUMI_INK: u32 = 0x2A2622;
pub const WASHI_SURFACE: u32 = 0xFAF5EC;
pub const EMA_CEDAR: u32 = 0xC4A882;
pub const WASHI_CREAM_SRGB: [u8; 3] = [0xF4, 0xED, 0xE1];

#[inline]
pub fn srgb_to_linear(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn hex_to_srgb_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xFF) as f32 / 255.0,
        ((hex >> 8) & 0xFF) as f32 / 255.0,
        (hex & 0xFF) as f32 / 255.0,
    ]
}

pub fn srgb_rgb_to_color(rgb: [f32; 3], alpha: f32, is_srgb: bool) -> [f32; 4] {
    if is_srgb {
        [
            srgb_to_linear(f64::from(rgb[0])) as f32,
            srgb_to_linear(f64::from(rgb[1])) as f32,
            srgb_to_linear(f64::from(rgb[2])) as f32,
            alpha,
        ]
    } else {
        [
            rgb[0].clamp(0.0, 1.0),
            rgb[1].clamp(0.0, 1.0),
            rgb[2].clamp(0.0, 1.0),
            alpha,
        ]
    }
}

pub fn srgb_hex_to_color(hex: u32, alpha: f32, is_srgb: bool) -> [f32; 4] {
    srgb_rgb_to_color(hex_to_srgb_rgb(hex), alpha, is_srgb)
}

#[inline]
pub fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Applies the damp paper luminance drop (up to ~22% darker and slightly cooler at `wetness = 1.0`).
pub fn wet_paper_rgb(base: [f32; 3], wetness: f32) -> [f32; 3] {
    let w = wetness.clamp(0.0, 1.0);
    [
        (base[0] * (1.0 - 0.24 * w)).clamp(0.0, 1.0),
        (base[1] * (1.0 - 0.22 * w)).clamp(0.0, 1.0),
        (base[2] * (1.0 - 0.16 * w)).clamp(0.0, 1.0),
    ]
}

pub fn wet_paper_color(hex: u32, wetness: f32, alpha: f32, is_srgb: bool) -> [f32; 4] {
    srgb_rgb_to_color(wet_paper_rgb(hex_to_srgb_rgb(hex), wetness), alpha, is_srgb)
}

pub fn washi_clear_color(format: wgpu::TextureFormat) -> wgpu::Color {
    let [r, g, b] = WASHI_CREAM_SRGB.map(|v| f64::from(v) / 255.0);
    if format.is_srgb() {
        wgpu::Color {
            r: srgb_to_linear(r),
            g: srgb_to_linear(g),
            b: srgb_to_linear(b),
            a: 1.0,
        }
    } else {
        wgpu::Color { r, g, b, a: 1.0 }
    }
}

/// Blended sRGB `[0..1]` color palette for the living Japanese diorama.
#[derive(Debug, Clone, Copy)]
pub struct DioramaPalette {
    pub sky_top: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub fog: [f32; 3],
    pub cloud: [f32; 3],
    pub mountain_far: [f32; 3],
    pub mountain_mid: [f32; 3],
    pub snow_cap: [f32; 3],
    pub pagoda_wall: [f32; 3],
    pub pagoda_roof: [f32; 3],
    pub hillside: [f32; 3],
    pub pine_fg: [f32; 3],
    pub water_shallow: [f32; 3],
    pub water_deep: [f32; 3],
    pub water_foam: [f32; 3],
    pub torii: [f32; 3],
    pub torii_shadow: [f32; 3],
    pub torii_cap: [f32; 3],
    pub bamboo: [f32; 3],
    pub bamboo_leaf: [f32; 3],
    pub cedar: [f32; 3],
    pub stone: [f32; 3],
    pub mist: [f32; 3],
    pub light: [f32; 3],
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
    pub lantern_body: [f32; 3],
    pub lantern_glow: f32,
    pub crane_upper: [f32; 3],
    pub crane_body: [f32; 3],
    pub crane_far: [f32; 3],
    pub crane_accent: [f32; 3],
    pub petal: [f32; 3],
    pub petal_alt: [f32; 3],
    pub night_factor: f32,
}

impl DioramaPalette {
    pub fn day() -> Self {
        Self {
            sky_top: hex_to_srgb_rgb(DAY_SKY),
            sky_horizon: hex_to_srgb_rgb(DAY_HORIZON),
            fog: hex_to_srgb_rgb(0xE6EAE4),
            cloud: hex_to_srgb_rgb(WASHI_SURFACE),
            mountain_far: hex_to_srgb_rgb(0x9BAFB3),
            mountain_mid: hex_to_srgb_rgb(0x7C9496),
            snow_cap: hex_to_srgb_rgb(0xFAF5EC),
            pagoda_wall: hex_to_srgb_rgb(0xEDE3D2),
            pagoda_roof: hex_to_srgb_rgb(DAY_INDIGO),
            hillside: hex_to_srgb_rgb(0x6D8972),
            pine_fg: hex_to_srgb_rgb(0x3B5346),
            water_shallow: hex_to_srgb_rgb(0xC9DBD7),
            water_deep: hex_to_srgb_rgb(0x88A4A6),
            water_foam: hex_to_srgb_rgb(WASHI_SURFACE),
            torii: hex_to_srgb_rgb(DAY_TORII),
            torii_shadow: hex_to_srgb_rgb(DAY_TORII_SHADOW),
            torii_cap: hex_to_srgb_rgb(SUMI_INK),
            bamboo: hex_to_srgb_rgb(DAY_BAMBOO),
            bamboo_leaf: hex_to_srgb_rgb(0x749476),
            cedar: hex_to_srgb_rgb(EMA_CEDAR),
            stone: hex_to_srgb_rgb(0x959086),
            mist: hex_to_srgb_rgb(DAY_HORIZON),
            light: hex_to_srgb_rgb(DAY_LIGHT),
            sun_dir: [0.48, 0.72, 0.50],
            sun_color: hex_to_srgb_rgb(0xFFF6E6),
            ambient_sky: hex_to_srgb_rgb(0xE5EBE8),
            ambient_ground: hex_to_srgb_rgb(0xC9BEA9),
            lantern_body: hex_to_srgb_rgb(0xE4974C),
            lantern_glow: 0.24,
            crane_upper: hex_to_srgb_rgb(0xFFFBF2),
            crane_body: hex_to_srgb_rgb(0xEFE5D3),
            crane_far: hex_to_srgb_rgb(0xD4C6B0),
            crane_accent: hex_to_srgb_rgb(DAY_TORII),
            petal: hex_to_srgb_rgb(0xF2C2BF),
            petal_alt: hex_to_srgb_rgb(0xF9DDD7),
            night_factor: 0.0,
        }
    }

    pub fn sunset() -> Self {
        Self {
            sky_top: hex_to_srgb_rgb(SUNSET_SKY),
            sky_horizon: hex_to_srgb_rgb(SUNSET_HORIZON),
            fog: hex_to_srgb_rgb(0xE9B28B),
            cloud: hex_to_srgb_rgb(0xFAD9B2),
            mountain_far: hex_to_srgb_rgb(0xA66E68),
            mountain_mid: hex_to_srgb_rgb(0x7E5054),
            snow_cap: hex_to_srgb_rgb(0xFCE0BC),
            pagoda_wall: hex_to_srgb_rgb(0xE7C7A5),
            pagoda_roof: hex_to_srgb_rgb(SUNSET_DUSK),
            hillside: hex_to_srgb_rgb(SUNSET_BAMBOO),
            pine_fg: hex_to_srgb_rgb(0x3E3538),
            water_shallow: hex_to_srgb_rgb(0xDA9A78),
            water_deep: hex_to_srgb_rgb(0x7E504E),
            water_foam: hex_to_srgb_rgb(SUNSET_LIGHT),
            torii: hex_to_srgb_rgb(SUNSET_TORII),
            torii_shadow: hex_to_srgb_rgb(SUNSET_TORII_SHADOW),
            torii_cap: hex_to_srgb_rgb(SUNSET_DUSK),
            bamboo: hex_to_srgb_rgb(SUNSET_BAMBOO),
            bamboo_leaf: hex_to_srgb_rgb(0x9A6144),
            cedar: hex_to_srgb_rgb(0xB8916A),
            stone: hex_to_srgb_rgb(0x7C6B62),
            mist: hex_to_srgb_rgb(0xEBC2A4),
            light: hex_to_srgb_rgb(SUNSET_LIGHT),
            sun_dir: [0.68, 0.44, 0.58],
            sun_color: hex_to_srgb_rgb(0xFFD090),
            ambient_sky: hex_to_srgb_rgb(0xF0BA92),
            ambient_ground: hex_to_srgb_rgb(0x875B53),
            lantern_body: hex_to_srgb_rgb(0xEF9B3E),
            lantern_glow: 0.48,
            crane_upper: hex_to_srgb_rgb(0xFFF3DE),
            crane_body: hex_to_srgb_rgb(0xEED3B3),
            crane_far: hex_to_srgb_rgb(0xCEAB88),
            crane_accent: hex_to_srgb_rgb(SUNSET_TORII),
            petal: hex_to_srgb_rgb(0xC85334),
            petal_alt: hex_to_srgb_rgb(0xDF8544),
            night_factor: 0.18,
        }
    }

    pub fn night() -> Self {
        Self {
            sky_top: hex_to_srgb_rgb(NIGHT_SKY),
            sky_horizon: hex_to_srgb_rgb(NIGHT_HORIZON),
            fog: hex_to_srgb_rgb(0x2F4262),
            cloud: hex_to_srgb_rgb(0x475E82),
            mountain_far: hex_to_srgb_rgb(0x273754),
            mountain_mid: hex_to_srgb_rgb(0x213049),
            snow_cap: hex_to_srgb_rgb(0xB8C6D8),
            pagoda_wall: hex_to_srgb_rgb(0x524A4E),
            pagoda_roof: hex_to_srgb_rgb(NIGHT_PINE),
            hillside: hex_to_srgb_rgb(0x21363A),
            pine_fg: hex_to_srgb_rgb(0x162428),
            water_shallow: hex_to_srgb_rgb(0x2C4062),
            water_deep: hex_to_srgb_rgb(0x162035),
            water_foam: hex_to_srgb_rgb(0x6D82A1),
            torii: hex_to_srgb_rgb(NIGHT_TORII),
            torii_shadow: hex_to_srgb_rgb(NIGHT_TORII_SHADOW),
            torii_cap: hex_to_srgb_rgb(NIGHT_PINE),
            bamboo: hex_to_srgb_rgb(NIGHT_PINE),
            bamboo_leaf: hex_to_srgb_rgb(0x2D4749),
            cedar: hex_to_srgb_rgb(0x73614F),
            stone: hex_to_srgb_rgb(0x464B58),
            mist: hex_to_srgb_rgb(0x44597A),
            light: hex_to_srgb_rgb(NIGHT_LIGHT),
            sun_dir: [0.35, 0.78, 0.52],
            sun_color: hex_to_srgb_rgb(0xB7C7E3),
            ambient_sky: hex_to_srgb_rgb(0x495D82),
            ambient_ground: hex_to_srgb_rgb(0x283242),
            lantern_body: hex_to_srgb_rgb(0xF6A440),
            lantern_glow: 0.78,
            crane_upper: hex_to_srgb_rgb(0xF4EDE1),
            crane_body: hex_to_srgb_rgb(0xD8CFC1),
            crane_far: hex_to_srgb_rgb(0xB4ACA0),
            crane_accent: hex_to_srgb_rgb(NIGHT_TORII),
            petal: hex_to_srgb_rgb(NIGHT_LIGHT),
            petal_alt: hex_to_srgb_rgb(0xFFE0A3),
            night_factor: 1.0,
        }
    }

    pub fn dawn() -> Self {
        Self {
            sky_top: hex_to_srgb_rgb(DAWN_SKY),
            sky_horizon: hex_to_srgb_rgb(DAWN_HORIZON),
            fog: hex_to_srgb_rgb(0xE8CBBF),
            cloud: hex_to_srgb_rgb(0xF8E3DC),
            mountain_far: hex_to_srgb_rgb(0x8C8299),
            mountain_mid: hex_to_srgb_rgb(0x6E6C80),
            snow_cap: hex_to_srgb_rgb(0xFAF0EB),
            pagoda_wall: hex_to_srgb_rgb(0xE8D6CC),
            pagoda_roof: hex_to_srgb_rgb(DAWN_SLATE),
            hillside: hex_to_srgb_rgb(DAWN_SAGE),
            pine_fg: hex_to_srgb_rgb(0x364746),
            water_shallow: hex_to_srgb_rgb(0xD9BFA9),
            water_deep: hex_to_srgb_rgb(DAWN_SLATE),
            water_foam: hex_to_srgb_rgb(0xF6E5DA),
            torii: hex_to_srgb_rgb(DAWN_TORII),
            torii_shadow: hex_to_srgb_rgb(DAWN_TORII_SHADOW),
            torii_cap: hex_to_srgb_rgb(0x3A3842),
            bamboo: hex_to_srgb_rgb(DAWN_SAGE),
            bamboo_leaf: hex_to_srgb_rgb(0x708780),
            cedar: hex_to_srgb_rgb(0xBA9A82),
            stone: hex_to_srgb_rgb(0x857D82),
            mist: hex_to_srgb_rgb(0xE8CBBF),
            light: hex_to_srgb_rgb(DAWN_LIGHT),
            sun_dir: [-0.62, 0.42, 0.56],
            sun_color: hex_to_srgb_rgb(0xFFD6B0),
            ambient_sky: hex_to_srgb_rgb(0xDEC7CE),
            ambient_ground: hex_to_srgb_rgb(0x8F7D7B),
            lantern_body: hex_to_srgb_rgb(0xEB9C52),
            lantern_glow: 0.38,
            crane_upper: hex_to_srgb_rgb(0xFFF6EE),
            crane_body: hex_to_srgb_rgb(0xEBDDD2),
            crane_far: hex_to_srgb_rgb(0xC9B9B2),
            crane_accent: hex_to_srgb_rgb(DAWN_TORII),
            petal: hex_to_srgb_rgb(0xF4C8C6),
            petal_alt: hex_to_srgb_rgb(0xFAE2DC),
            night_factor: 0.28,
        }
    }

    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            sky_top: lerp_rgb(a.sky_top, b.sky_top, t),
            sky_horizon: lerp_rgb(a.sky_horizon, b.sky_horizon, t),
            fog: lerp_rgb(a.fog, b.fog, t),
            cloud: lerp_rgb(a.cloud, b.cloud, t),
            mountain_far: lerp_rgb(a.mountain_far, b.mountain_far, t),
            mountain_mid: lerp_rgb(a.mountain_mid, b.mountain_mid, t),
            snow_cap: lerp_rgb(a.snow_cap, b.snow_cap, t),
            pagoda_wall: lerp_rgb(a.pagoda_wall, b.pagoda_wall, t),
            pagoda_roof: lerp_rgb(a.pagoda_roof, b.pagoda_roof, t),
            hillside: lerp_rgb(a.hillside, b.hillside, t),
            pine_fg: lerp_rgb(a.pine_fg, b.pine_fg, t),
            water_shallow: lerp_rgb(a.water_shallow, b.water_shallow, t),
            water_deep: lerp_rgb(a.water_deep, b.water_deep, t),
            water_foam: lerp_rgb(a.water_foam, b.water_foam, t),
            torii: lerp_rgb(a.torii, b.torii, t),
            torii_shadow: lerp_rgb(a.torii_shadow, b.torii_shadow, t),
            torii_cap: lerp_rgb(a.torii_cap, b.torii_cap, t),
            bamboo: lerp_rgb(a.bamboo, b.bamboo, t),
            bamboo_leaf: lerp_rgb(a.bamboo_leaf, b.bamboo_leaf, t),
            cedar: lerp_rgb(a.cedar, b.cedar, t),
            stone: lerp_rgb(a.stone, b.stone, t),
            mist: lerp_rgb(a.mist, b.mist, t),
            light: lerp_rgb(a.light, b.light, t),
            sun_dir: lerp_rgb(a.sun_dir, b.sun_dir, t),
            sun_color: lerp_rgb(a.sun_color, b.sun_color, t),
            ambient_sky: lerp_rgb(a.ambient_sky, b.ambient_sky, t),
            ambient_ground: lerp_rgb(a.ambient_ground, b.ambient_ground, t),
            lantern_body: lerp_rgb(a.lantern_body, b.lantern_body, t),
            lantern_glow: a.lantern_glow + (b.lantern_glow - a.lantern_glow) * t,
            crane_upper: lerp_rgb(a.crane_upper, b.crane_upper, t),
            crane_body: lerp_rgb(a.crane_body, b.crane_body, t),
            crane_far: lerp_rgb(a.crane_far, b.crane_far, t),
            crane_accent: lerp_rgb(a.crane_accent, b.crane_accent, t),
            petal: lerp_rgb(a.petal, b.petal, t),
            petal_alt: lerp_rgb(a.petal_alt, b.petal_alt, t),
            night_factor: a.night_factor + (b.night_factor - a.night_factor) * t,
        }
    }

    /// Maps a circular phase coordinate (`0.0 = Day`, `1.0 = Sunset`, `2.0 = Night`, `3.0 = Dawn`, wrapping at `4.0`).
    pub fn from_phase_progress(progress: f32) -> Self {
        let p = progress.rem_euclid(4.0);
        if p < 1.0 {
            Self::lerp(&Self::day(), &Self::sunset(), p)
        } else if p < 2.0 {
            Self::lerp(&Self::sunset(), &Self::night(), p - 1.0)
        } else if p < 3.0 {
            Self::lerp(&Self::night(), &Self::dawn(), p - 2.0)
        } else {
            Self::lerp(&Self::dawn(), &Self::day(), p - 3.0)
        }
    }

    pub fn clear_color(&self, is_srgb: bool) -> wgpu::Color {
        let [r, g, b, a] = srgb_rgb_to_color(self.sky_top, 1.0, is_srgb);
        wgpu::Color {
            r: f64::from(r),
            g: f64::from(g),
            b: f64::from(b),
            a: f64::from(a),
        }
    }
}

pub const fn phase_target_progress(phase: DayPhase) -> f32 {
    match phase {
        DayPhase::Day => 0.0,
        DayPhase::Sunset => 1.0,
        DayPhase::Night => 2.0,
        DayPhase::Dawn => 3.0,
    }
}

/// Advances `current` forward along the circular `[0, 4)` day cycle
/// (`0 -> 1 -> 2 -> 3 -> 0`) toward `target`, never rewinding backward.
pub fn advance_phase_progress_circular(current: f32, target: f32, rate: f32) -> f32 {
    let cur = current.rem_euclid(4.0);
    let tgt = target.rem_euclid(4.0);
    let forward = (tgt - cur).rem_euclid(4.0);
    let clamped_rate = rate.clamp(0.0, 1.0);
    if forward <= 1e-3 || clamped_rate >= 1.0 {
        return tgt;
    }
    let next = (cur + forward * clamped_rate).rem_euclid(4.0);
    let remaining = (tgt - next).rem_euclid(4.0);
    if remaining <= 1e-3 {
        tgt
    } else {
        next
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CelestialState {
    pub sun_offset: [f32; 2],
    pub moon_offset: [f32; 2],
    pub sun_alpha: f32,
    pub moon_alpha: f32,
    pub star_visibility: f32,
    pub god_ray_strength: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes normalized sun/moon arc positions, disc opacities, star visibility,
/// and god-ray strength for a circular day-cycle progress (`[0, 4)`).
pub fn celestial_state(phase_progress: f32) -> CelestialState {
    let p = phase_progress.rem_euclid(4.0);
    let angle = p * std::f32::consts::FRAC_PI_2;
    let sun_x = angle.sin();
    let sun_y = angle.cos();
    let moon_x = -sun_x;
    let moon_y = -sun_y;

    let sun_alpha = smoothstep(-0.35, 0.15, sun_y);
    let moon_alpha = smoothstep(0.0, 0.65, moon_y);
    let star_visibility = smoothstep(0.05, 0.75, moon_y);

    let horizon_glow = (1.0 - sun_y.abs()).powf(1.2);
    let day_rays = smoothstep(0.0, 1.0, sun_y) * 0.35;
    let god_ray_strength = (day_rays + horizon_glow * 0.85 * sun_alpha).clamp(0.0, 1.0);

    CelestialState {
        sun_offset: [sun_x, sun_y],
        moon_offset: [moon_x, moon_y],
        sun_alpha,
        moon_alpha,
        star_visibility,
        god_ray_strength,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_to_linear_endpoints_and_curve() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
        assert!((srgb_to_linear(0.04045) - (0.04045 / 12.92)).abs() < 1e-12);
        assert!(srgb_to_linear(0.5) < 0.5);
        assert_eq!(srgb_to_linear(-0.5), 0.0);
        assert_eq!(srgb_to_linear(1.5), 1.0);
    }

    #[test]
    fn washi_clear_color_for_srgb_and_non_srgb_formats() {
        let [er, eg, eb] = WASHI_CREAM_SRGB.map(|v| f64::from(v) / 255.0);

        let non_srgb = washi_clear_color(wgpu::TextureFormat::Rgba8Unorm);
        assert!((non_srgb.r - er).abs() < 1e-12);
        assert!((non_srgb.g - eg).abs() < 1e-12);
        assert!((non_srgb.b - eb).abs() < 1e-12);
        assert_eq!(non_srgb.a, 1.0);

        let srgb = washi_clear_color(wgpu::TextureFormat::Bgra8UnormSrgb);
        assert!((srgb.r - srgb_to_linear(er)).abs() < 1e-12);
        assert!((srgb.g - srgb_to_linear(eg)).abs() < 1e-12);
        assert!((srgb.b - srgb_to_linear(eb)).abs() < 1e-12);
        assert_eq!(srgb.a, 1.0);
        assert!(srgb.r < non_srgb.r);
        assert!(srgb.g < non_srgb.g);
        assert!(srgb.b < non_srgb.b);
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
    fn phase_palette_interpolates_circularly_across_four_phases() {
        let day = DioramaPalette::day();
        let sunset = DioramaPalette::sunset();
        let night = DioramaPalette::night();
        let dawn = DioramaPalette::dawn();

        assert_eq!(day.night_factor, 0.0);
        assert!((sunset.night_factor - 0.18).abs() < 1e-6);
        assert_eq!(night.night_factor, 1.0);
        assert!((dawn.night_factor - 0.28).abs() < 1e-6);
        assert!((dawn.lantern_glow - 0.38).abs() < 1e-6);

        let mid_day_sunset = DioramaPalette::from_phase_progress(0.5);
        assert!(
            (mid_day_sunset.lantern_glow - (day.lantern_glow + sunset.lantern_glow) * 0.5).abs()
                < 1e-5
        );

        let mid_dawn_day = DioramaPalette::from_phase_progress(3.5);
        assert!(
            (mid_dawn_day.lantern_glow - (dawn.lantern_glow + day.lantern_glow) * 0.5).abs() < 1e-5
        );
        assert!(
            (mid_dawn_day.night_factor - (dawn.night_factor + day.night_factor) * 0.5).abs() < 1e-5
        );
        assert!((mid_dawn_day.sky_top[0] - (dawn.sky_top[0] + day.sky_top[0]) * 0.5).abs() < 1e-5);

        let wrapped = DioramaPalette::from_phase_progress(4.0);
        assert_eq!(wrapped.sky_top, day.sky_top);
        assert_eq!(wrapped.night_factor, day.night_factor);
        assert_eq!(wrapped.lantern_glow, day.lantern_glow);
    }

    #[test]
    fn advance_phase_progress_circular_moves_forward_and_snaps() {
        assert_eq!(phase_target_progress(DayPhase::Day), 0.0);
        assert_eq!(phase_target_progress(DayPhase::Sunset), 1.0);
        assert_eq!(phase_target_progress(DayPhase::Night), 2.0);
        assert_eq!(phase_target_progress(DayPhase::Dawn), 3.0);

        // Forward progression through Dawn -> Day stays in [3.0, 4.0) until snapping to 0.0.
        let p1 = advance_phase_progress_circular(3.0, 0.0, 0.2);
        assert!((p1 - 3.2).abs() < 1e-5, "expected 3.2, got {p1}");
        let p2 = advance_phase_progress_circular(p1, 0.0, 0.5);
        assert!((p2 - 3.6).abs() < 1e-5, "expected 3.6, got {p2}");
        let p3 = advance_phase_progress_circular(p2, 0.0, 0.875);
        assert!((p3 - 3.95).abs() < 1e-5, "expected 3.95, got {p3}");
        let p4 = advance_phase_progress_circular(3.9995, 0.0, 0.1);
        assert_eq!(p4, 0.0, "tiny remaining distance must snap to target");

        // Regular forward steps never rewind.
        assert!((advance_phase_progress_circular(0.0, 1.0, 0.25) - 0.25).abs() < 1e-5);
        assert!((advance_phase_progress_circular(1.0, 2.0, 0.5) - 1.5).abs() < 1e-5);
        assert!((advance_phase_progress_circular(2.0, 3.0, 0.4) - 2.4).abs() < 1e-5);
        assert_eq!(advance_phase_progress_circular(1.0, 1.0, 0.5), 1.0);
        assert_eq!(advance_phase_progress_circular(3.0, 0.0, 1.0), 0.0);
    }

    #[test]
    fn celestial_state_tracks_all_four_phases_and_wraps() {
        let day = celestial_state(0.0);
        let sunset = celestial_state(1.0);
        let night = celestial_state(2.0);
        let dawn = celestial_state(3.0);
        let wrapped = celestial_state(4.0);

        assert_eq!(day.sun_alpha, 1.0);
        assert_eq!(day.moon_alpha, 0.0);
        assert_eq!(day.star_visibility, 0.0);
        assert!(day.sun_offset[1] > 0.99);
        assert!(day.god_ray_strength > 0.2 && day.god_ray_strength < sunset.god_ray_strength);

        assert!(sunset.sun_alpha > 0.6);
        assert!(sunset.moon_alpha < 1e-6, "got {}", sunset.moon_alpha);
        assert_eq!(sunset.star_visibility, 0.0);
        assert!(sunset.sun_offset[0] > 0.99);
        assert!(sunset.god_ray_strength > 0.5);

        assert_eq!(night.sun_alpha, 0.0);
        assert_eq!(night.moon_alpha, 1.0);
        assert_eq!(night.star_visibility, 1.0);
        assert!(night.moon_offset[1] > 0.99);
        assert_eq!(night.god_ray_strength, 0.0);

        assert!(dawn.sun_alpha > 0.6);
        assert!(dawn.moon_alpha < 1e-6, "got {}", dawn.moon_alpha);
        assert_eq!(dawn.star_visibility, 0.0);
        assert!(dawn.sun_offset[0] < -0.99);
        assert!(dawn.god_ray_strength > 0.5);

        assert!((wrapped.sun_alpha - day.sun_alpha).abs() < 1e-6);
        assert!((wrapped.moon_alpha - day.moon_alpha).abs() < 1e-6);
        assert!((wrapped.star_visibility - day.star_visibility).abs() < 1e-6);
        assert!((wrapped.god_ray_strength - day.god_ray_strength).abs() < 1e-6);
    }
}
