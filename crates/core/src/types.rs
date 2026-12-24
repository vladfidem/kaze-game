pub const FIXED_DT: f32 = 1.0 / 120.0;

pub const WATER_Y: f32 = 0.0;
pub const CEILING_Y: f32 = 10.0;
pub const WATER_SKIM_HEIGHT: f32 = 0.45;
pub const SOAKED_WETNESS_THRESHOLD: f32 = 0.95;

pub const CRANE_VISUAL_HALF_W: f32 = 0.34;
pub const CRANE_VISUAL_HALF_H: f32 = 0.22;
/// Generous hitbox (~20% smaller than visual wing edges).
pub const CRANE_HITBOX_HALF_W: f32 = 0.27;
pub const CRANE_HITBOX_HALF_H: f32 = 0.17;

pub const GATE_PILLAR_HALF_W: f32 = 0.22;
pub const LANTERN_RADIUS: f32 = 0.30;
pub const WINDOW_BACK: f32 = 8.0;
pub const WINDOW_AHEAD: f32 = 28.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GameMode {
    #[default]
    Classic,
    Zen,
}

pub const GATES_PER_DAY_PHASE: u32 = 20;
pub const DAY_CYCLE_GATES: u32 = GATES_PER_DAY_PHASE * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DayPhase {
    #[default]
    Day,
    Sunset,
    Night,
    Dawn,
}

impl DayPhase {
    pub const fn from_gates(gates_passed: u32) -> Self {
        match (gates_passed % DAY_CYCLE_GATES) / GATES_PER_DAY_PHASE {
            0 => Self::Day,
            1 => Self::Sunset,
            2 => Self::Night,
            _ => Self::Dawn,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Sunset => "sunset",
            Self::Night => "night",
            Self::Dawn => "dawn",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InputState {
    pub pressed: bool,
    pub flap_triggered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimConfig {
    pub start_x: f32,
    pub start_y: f32,
    pub cruise_vx: f32,
    pub min_vx: f32,
    pub max_vx: f32,
    pub max_vy: f32,
    pub min_vy: f32,
    pub gravity: f32,
    pub flap_impulse: f32,
    pub glide_drag_y: f32,
    pub glide_drag_x: f32,
    pub dive_gravity_mult: f32,
    pub dive_accel_x: f32,
    pub swoop_lift_ratio: f32,
    pub stall_vx: f32,
    pub stall_max_sink: f32,
    pub skim_cushion_accel: f32,
    pub skim_speed_bonus: f32,
    pub ceiling_soft_y: f32,
    pub ceiling_pushdown: f32,
    pub onsen_thermal_accel: f32,
    pub lantern_thermal_accel: f32,
    pub mist_wet_rate: f32,
    pub heat_dry_rate: f32,
    pub ambient_dry_rate: f32,
    pub classic_wet_mass_bonus: f32,
    pub zen_wet_mass_bonus: f32,
    pub crash_vy_threshold: f32,
    pub clean_pass_ratio: f32,
    pub zen_bounce_grace_ticks: u32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            start_x: 0.0,
            start_y: 5.2,
            cruise_vx: 5.2,
            min_vx: 1.8,
            max_vx: 10.5,
            max_vy: 7.5,
            min_vy: -8.5,
            gravity: 7.8,
            flap_impulse: 4.9,
            glide_drag_y: 2.2,
            glide_drag_x: 0.85,
            dive_gravity_mult: 1.85,
            dive_accel_x: 5.6,
            swoop_lift_ratio: 0.92,
            stall_vx: 2.6,
            stall_max_sink: -2.1,
            skim_cushion_accel: 10.5,
            skim_speed_bonus: 1.4,
            ceiling_soft_y: 9.2,
            ceiling_pushdown: 18.0,
            onsen_thermal_accel: 13.5,
            lantern_thermal_accel: 5.5,
            mist_wet_rate: 0.42,
            heat_dry_rate: 0.72,
            ambient_dry_rate: 0.035,
            classic_wet_mass_bonus: 0.25,
            zen_wet_mass_bonus: 0.15,
            crash_vy_threshold: -2.4,
            clean_pass_ratio: 0.45,
            zen_bounce_grace_ticks: 36,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CraneSnapshot {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub pitch: f32,
    pub wing_angle: f32,
    pub diving: bool,
    pub stalling: bool,
    pub skimming: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToriiGateSnapshot {
    pub id: u32,
    pub x: f32,
    pub gap_center_y: f32,
    pub gap_half_height: f32,
    pub passed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LanternSnapshot {
    pub id: u32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub rope_len: f32,
    pub angle: f32,
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BambooSnapshot {
    pub id: u32,
    pub x: f32,
    pub height: f32,
    pub sway_angle: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnsenSnapshot {
    pub id: u32,
    pub x: f32,
    pub width: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MistZoneSnapshot {
    pub id: u32,
    pub x: f32,
    pub width: f32,
    pub intensity: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RunStats {
    pub gates_passed: u32,
    pub clean_passes: u32,
    pub current_streak: u32,
    pub best_streak: u32,
    pub lanterns_brushed: u32,
    pub max_speed: f32,
    pub distance: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub mode: GameMode,
    pub day_phase: DayPhase,
    pub wetness: f32,
    pub score: u32,
    pub active: bool,
    pub crane: CraneSnapshot,
    pub wind_x: f32,
    pub stats: RunStats,
    pub gates: Vec<ToriiGateSnapshot>,
    pub lanterns: Vec<LanternSnapshot>,
    pub bamboos: Vec<BambooSnapshot>,
    pub onsens: Vec<OnsenSnapshot>,
    pub mist_zones: Vec<MistZoneSnapshot>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimEvent {
    Flap,
    DiveStart,
    DiveRelease,
    GatePassed { clean: bool, streak: u32 },
    LanternBrush,
    WaterSkim,
    WetnessChanged,
    DriedByHeat,
    ZenBounce,
    Crash,
    DayPhaseChanged,
}
