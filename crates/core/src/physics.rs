use crate::types::{
    CraneSnapshot, GameMode, InputState, RunStats, SimConfig, SimEvent, CEILING_Y, FIXED_DT,
    WATER_SKIM_HEIGHT, WATER_Y,
};

#[derive(Debug, Clone)]
pub(crate) struct CraneState {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub pitch: f32,
    pub wing_angle: f32,
    pub wing_phase: f32,
    pub flap_boost_ticks: u8,
    pub flap_boost_per_tick: f32,
    pub diving: bool,
    pub stalling: bool,
    pub skimming: bool,
}

impl CraneState {
    pub fn from_config(config: &SimConfig) -> Self {
        Self {
            x: config.start_x,
            y: config.start_y,
            vx: config.cruise_vx,
            vy: 0.0,
            pitch: 0.0,
            wing_angle: 0.0,
            wing_phase: 0.0,
            flap_boost_ticks: 0,
            flap_boost_per_tick: 0.0,
            diving: false,
            stalling: false,
            skimming: false,
        }
    }

    pub fn snapshot(&self) -> CraneSnapshot {
        CraneSnapshot {
            x: self.x,
            y: self.y,
            vx: self.vx,
            vy: self.vy,
            pitch: self.pitch,
            wing_angle: self.wing_angle,
            diving: self.diving,
            stalling: self.stalling,
            skimming: self.skimming,
        }
    }
}

pub(crate) fn wetness_mass_multiplier(mode: GameMode, wetness: f32, config: &SimConfig) -> f32 {
    let bonus = match mode {
        GameMode::Classic => config.classic_wet_mass_bonus,
        GameMode::Zen => config.zen_wet_mass_bonus,
    };
    1.0 + wetness.clamp(0.0, 1.0) * bonus
}

pub(crate) fn step_wetness(
    wetness: &mut f32,
    last_quantized_step: &mut i32,
    heat_dry_active: &mut bool,
    config: &SimConfig,
    mist_intensity: f32,
    heat: f32,
    events: &mut Vec<SimEvent>,
) {
    let prev = *wetness;
    if heat > 0.05 {
        *wetness -= config.heat_dry_rate * heat * FIXED_DT;
        if prev > 0.01 && !*heat_dry_active {
            *heat_dry_active = true;
            events.push(SimEvent::DriedByHeat);
        }
    } else {
        *heat_dry_active = false;
        if mist_intensity > 0.0 {
            *wetness += config.mist_wet_rate * mist_intensity * FIXED_DT;
        } else {
            *wetness -= config.ambient_dry_rate * FIXED_DT;
        }
    }

    *wetness = wetness.clamp(0.0, 1.0);
    let q = (*wetness * 20.0).round() as i32; // quantized 0.05 steps
    if q != *last_quantized_step {
        *last_quantized_step = q;
        events.push(SimEvent::WetnessChanged);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_crane(
    crane: &mut CraneState,
    config: &SimConfig,
    input: InputState,
    tick: u64,
    wetness_mass: f32,
    soaked: bool,
    wind_x: f32,
    thermal_accel: f32,
    events: &mut Vec<SimEvent>,
) -> bool {
    let dt = FIXED_DT;
    let soaked_lift_mult = if soaked { 0.85 } else { 1.0 };

    // Dive transitions.
    if input.pressed && !crane.diving {
        crane.diving = true;
        crane.flap_boost_ticks = 0;
        crane.flap_boost_per_tick = 0.0;
        events.push(SimEvent::DiveStart);
    } else if !input.pressed && crane.diving {
        crane.diving = false;
        let excess_vx = (crane.vx - config.cruise_vx).max(0.0);
        if excess_vx > 0.0 {
            let swoop_boost =
                (excess_vx * config.swoop_lift_ratio * soaked_lift_mult) / wetness_mass;
            // Convert forward excess speed smoothly into upward lift and slightly bleed excess vx.
            crane.vy = (crane.vy.max(-1.0) + swoop_boost + 1.8).clamp(config.min_vy, config.max_vy);
            crane.vx = (crane.vx - excess_vx * 0.35).clamp(config.min_vx, config.max_vx);
        }
        events.push(SimEvent::DiveRelease);
    }

    if input.flap_triggered {
        let lift = (config.flap_impulse * soaked_lift_mult) / wetness_mass;
        let immediate = lift * 0.55;
        let remaining = lift - immediate;
        crane.vy = (crane.vy.max(0.0) * 0.25 + immediate).clamp(config.min_vy, config.max_vy);
        crane.flap_boost_ticks = 5;
        crane.flap_boost_per_tick = remaining / 5.0;
        crane.vx = (crane.vx + 0.15).clamp(config.min_vx, config.max_vx);
        crane.wing_phase = 0.0;
        events.push(SimEvent::Flap);
    } else if crane.flap_boost_ticks > 0 {
        crane.vy = (crane.vy + crane.flap_boost_per_tick).clamp(config.min_vy, config.max_vy);
        crane.flap_boost_ticks -= 1;
        if crane.flap_boost_ticks == 0 {
            crane.flap_boost_per_tick = 0.0;
        }
    }

    let (mut ay, mut ax) = if crane.diving {
        // Folded wings: heavier effective gravity, lower vertical drag, strong horizontal build-up.
        let dive_ay = -config.gravity * config.dive_gravity_mult * wetness_mass
            - crane.vy * (config.glide_drag_y * 0.35);
        let dive_ax = config.dive_accel_x * (0.8 + 0.2 * wetness_mass);
        (dive_ay, dive_ax)
    } else {
        let glide_ay = -config.gravity * wetness_mass - crane.vy * config.glide_drag_y;
        let speed_lift = ((crane.vx - config.cruise_vx).max(0.0)) * 0.65;
        let glide_ax = (config.cruise_vx - crane.vx) * config.glide_drag_x;
        (glide_ay + speed_lift, glide_ax)
    };

    // Ambient horizontal breeze and vertical thermals (onsen steam / lantern updrafts).
    ax += wind_x * 0.55;
    ay += thermal_accel;
    if soaked && !crane.diving {
        // Waterlogged paper sags gently until dried by an onsen or lantern.
        ay -= 0.75;
    }

    // Water skim ground effect (0.05..=WATER_SKIM_HEIGHT above water).
    let was_skimming = crane.skimming;
    let height_above_water = crane.y - WATER_Y;
    if (0.05..=WATER_SKIM_HEIGHT).contains(&height_above_water) {
        crane.skimming = true;
        let cushion = 1.0 - (height_above_water / WATER_SKIM_HEIGHT);
        ay += config.skim_cushion_accel * (0.35 + 0.65 * cushion);
        ax += config.skim_speed_bonus * (0.4 + 0.6 * cushion);
        if !was_skimming {
            events.push(SimEvent::WaterSkim);
        }
    } else {
        crane.skimming = false;
    }

    crane.vx = (crane.vx + ax * dt).clamp(config.min_vx, config.max_vx);
    crane.vy = (crane.vy + ay * dt).clamp(config.min_vy, config.max_vy);

    // Stall flutter: low horizontal speed without diving caps sink rate with gentle deterministic flutter.
    if crane.vx < config.stall_vx && !crane.diving {
        crane.stalling = true;
        if crane.vy < config.stall_max_sink {
            let flutter = ((tick as f32) * 0.45).sin() * 0.12;
            crane.vy = config.stall_max_sink + flutter;
        }
    } else {
        crane.stalling = false;
    }

    // Soft ceiling pushdown near top of play corridor.
    if crane.y > config.ceiling_soft_y {
        let depth = (crane.y - config.ceiling_soft_y) / (CEILING_Y - config.ceiling_soft_y);
        crane.vy -= config.ceiling_pushdown * depth.clamp(0.0, 1.0) * dt;
    }

    crane.x += crane.vx * dt;
    crane.y += crane.vy * dt;

    let mut steep_water_hit = false;
    if crane.y <= WATER_Y {
        crane.y = WATER_Y;
        if crane.vy < config.crash_vy_threshold || crane.diving {
            steep_water_hit = true;
            crane.vy = 0.0;
        } else if crane.vy < 0.0 {
            // Glancing skim cushions gently without crashing.
            crane.vy = 0.0;
        }
    } else if crane.y >= CEILING_Y {
        crane.y = CEILING_Y;
        if crane.vy > 0.0 {
            crane.vy = 0.0;
        }
    }

    let target_pitch = if crane.diving {
        -0.78
    } else {
        (crane.vy / config.max_vy).clamp(-1.0, 1.0) * 0.65
    };
    crane.pitch += (target_pitch - crane.pitch) * (dt * 11.0).min(1.0);

    let target_wing = if crane.diving {
        -0.85
    } else if crane.stalling {
        crane.wing_phase = (crane.wing_phase + dt * 26.0) % std::f32::consts::TAU;
        crane.wing_phase.sin() * 0.45
    } else {
        crane.wing_phase = (crane.wing_phase + dt * 11.0).min(std::f32::consts::TAU);
        crane.wing_phase.sin() * 0.6
    };
    crane.wing_angle += (target_wing - crane.wing_angle) * (dt * 15.0).min(1.0);

    steep_water_hit
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_solid_hit(
    mode: GameMode,
    crane: &mut CraneState,
    config: &SimConfig,
    stats: &mut RunStats,
    active: &mut bool,
    bounce_grace_ticks: &mut u32,
    bounce_vy: f32,
    safe_y: Option<f32>,
    events: &mut Vec<SimEvent>,
) {
    match mode {
        GameMode::Classic => {
            *active = false;
            crane.diving = false;
            crane.flap_boost_ticks = 0;
            crane.flap_boost_per_tick = 0.0;
            events.push(SimEvent::Crash);
        }
        GameMode::Zen => {
            stats.current_streak = 0;
            *bounce_grace_ticks = config.zen_bounce_grace_ticks;
            crane.diving = false;
            crane.flap_boost_ticks = 0;
            crane.flap_boost_per_tick = 0.0;
            crane.vy = bounce_vy;
            crane.vx = (crane.vx * 0.72).clamp(config.min_vx, config.max_vx);
            if let Some(y) = safe_y {
                crane.y = y.clamp(WATER_Y + 0.3, CEILING_Y - 0.3);
            }
            events.push(SimEvent::ZenBounce);
        }
    }
}
