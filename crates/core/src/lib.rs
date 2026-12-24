pub mod pendulum;
pub mod physics;
pub mod replay;
pub mod rng;
pub mod types;
pub mod world;

pub use replay::{ReplayError, ReplayEvent, ReplayLog, ReplaySummary};
pub use rng::{daily_seed_utc, SplitMix64};
pub use types::{
    BambooSnapshot, CraneSnapshot, DayPhase, GameMode, InputState, LanternSnapshot,
    MistZoneSnapshot, OnsenSnapshot, RunStats, SimConfig, SimEvent, ToriiGateSnapshot,
    WorldSnapshot, CEILING_Y, CRANE_HITBOX_HALF_H, CRANE_HITBOX_HALF_W, CRANE_VISUAL_HALF_H,
    CRANE_VISUAL_HALF_W, DAY_CYCLE_GATES, FIXED_DT, GATES_PER_DAY_PHASE, GATE_PILLAR_HALF_W,
    LANTERN_RADIUS, SOAKED_WETNESS_THRESHOLD, WATER_SKIM_HEIGHT, WATER_Y, WINDOW_AHEAD,
    WINDOW_BACK,
};

use physics::CraneState;
use world::World;

pub struct Simulation {
    seed: u64,
    mode: GameMode,
    config: SimConfig,
    tick: u64,
    day_phase: DayPhase,
    wetness: f32,
    wetness_quantized: i32,
    heat_dry_active: bool,
    bounce_grace_ticks: u32,
    score: u32,
    active: bool,
    wind_x: f32,
    crane: CraneState,
    world: World,
    stats: RunStats,
    replay_log: ReplayLog,
    events: Vec<SimEvent>,
}

impl Simulation {
    pub fn new(seed: u64, mode: GameMode) -> Self {
        Self::with_config(seed, mode, SimConfig::default())
    }

    pub fn with_config(seed: u64, mode: GameMode, config: SimConfig) -> Self {
        let crane = CraneState::from_config(&config);
        let mut world = World::new(seed);
        world.ensure_generated_ahead(crane.x);
        let wind_x = world.wind_x(crane.x);
        Self {
            seed,
            mode,
            config,
            tick: 0,
            day_phase: DayPhase::Day,
            wetness: 0.0,
            wetness_quantized: 0,
            heat_dry_active: false,
            bounce_grace_ticks: 0,
            score: 0,
            active: true,
            wind_x,
            crane,
            world,
            stats: RunStats::default(),
            replay_log: ReplayLog::new(),
            events: Vec::with_capacity(8),
        }
    }

    pub fn reset(&mut self, seed: u64, mode: GameMode) {
        *self = Self::with_config(seed, mode, self.config);
    }

    pub fn step(&mut self, input: InputState) -> &[SimEvent] {
        self.events.clear();
        if !self.active {
            return &self.events;
        }

        self.tick = self.tick.saturating_add(1);
        self.replay_log.record(self.tick, input);
        if self.bounce_grace_ticks > 0 {
            self.bounce_grace_ticks -= 1;
        }
        self.wind_x = self.world.wind_x(self.crane.x);

        let onsen_strength = self.world.onsen_thermal_at(self.crane.x, self.crane.y);
        let lantern_heat = self.world.lantern_heat_at(self.crane.x, self.crane.y);
        let mist_intensity = self.world.mist_intensity_at(self.crane.x);
        let thermal_accel = onsen_strength * self.config.onsen_thermal_accel
            + lantern_heat * self.config.lantern_thermal_accel;

        physics::step_wetness(
            &mut self.wetness,
            &mut self.wetness_quantized,
            &mut self.heat_dry_active,
            &self.config,
            mist_intensity,
            onsen_strength.max(lantern_heat),
            &mut self.events,
        );
        let wetness_mass = physics::wetness_mass_multiplier(self.mode, self.wetness, &self.config);
        let soaked = self.wetness >= SOAKED_WETNESS_THRESHOLD;

        let steep_water_hit = physics::step_crane(
            &mut self.crane,
            &self.config,
            input,
            self.tick,
            wetness_mass,
            soaked,
            self.wind_x,
            thermal_accel,
            &mut self.events,
        );

        if steep_water_hit && self.bounce_grace_ticks == 0 {
            physics::apply_solid_hit(
                self.mode,
                &mut self.crane,
                &self.config,
                &mut self.stats,
                &mut self.active,
                &mut self.bounce_grace_ticks,
                3.6,
                Some(WATER_Y + 0.55),
                &mut self.events,
            );
        }

        // Check Torii gate collisions and passes.
        if self.active {
            let mut gate_hit: Option<(f32, f32)> = None;
            for gate in &mut self.world.gates {
                let dx = (self.crane.x - gate.x).abs();
                let gap_top = gate.gap_center_y + gate.gap_half_height;
                let gap_bottom = gate.gap_center_y - gate.gap_half_height;
                if self.bounce_grace_ticks == 0
                    && dx <= GATE_PILLAR_HALF_W + CRANE_HITBOX_HALF_W
                    && (self.crane.y + CRANE_HITBOX_HALF_H > gap_top
                        || self.crane.y - CRANE_HITBOX_HALF_H < gap_bottom)
                {
                    let (bounce_vy, safe_y) = if self.crane.y >= gate.gap_center_y {
                        (-2.4, gap_top - CRANE_HITBOX_HALF_H - 0.12)
                    } else {
                        (3.2, gap_bottom + CRANE_HITBOX_HALF_H + 0.12)
                    };
                    gate_hit = Some((bounce_vy, safe_y));
                    break;
                }

                if !gate.passed && self.crane.x > gate.x {
                    gate.passed = true;
                    self.score = self.score.saturating_add(1);
                    self.stats.gates_passed = self.stats.gates_passed.saturating_add(1);
                    let clean = (self.crane.y - gate.gap_center_y).abs()
                        <= gate.gap_half_height * self.config.clean_pass_ratio;
                    if clean {
                        self.stats.clean_passes = self.stats.clean_passes.saturating_add(1);
                        self.stats.current_streak = self.stats.current_streak.saturating_add(1);
                        if self.stats.current_streak > self.stats.best_streak {
                            self.stats.best_streak = self.stats.current_streak;
                        }
                        self.crane.vx =
                            (self.crane.vx + 0.35).clamp(self.config.min_vx, self.config.max_vx);
                    } else {
                        self.stats.current_streak = 0;
                    }
                    self.events.push(SimEvent::GatePassed {
                        clean,
                        streak: self.stats.current_streak,
                    });
                    let new_phase = DayPhase::from_gates(self.stats.gates_passed);
                    if new_phase != self.day_phase {
                        self.day_phase = new_phase;
                        self.events.push(SimEvent::DayPhaseChanged);
                    }
                }
            }

            if let Some((bounce_vy, safe_y)) = gate_hit {
                physics::apply_solid_hit(
                    self.mode,
                    &mut self.crane,
                    &self.config,
                    &mut self.stats,
                    &mut self.active,
                    &mut self.bounce_grace_ticks,
                    bounce_vy,
                    Some(safe_y),
                    &mut self.events,
                );
            }
        }

        // Step hanging lanterns & bamboo sway + wake turbulence + non-lethal lantern brush.
        if self.active {
            let brush_dist = LANTERN_RADIUS + CRANE_HITBOX_HALF_W;
            let brush_dist_sq = brush_dist * brush_dist;
            for lantern in &mut self.world.lanterns {
                lantern.apply_wake_impulse(
                    self.crane.x,
                    self.crane.y,
                    self.crane.vx,
                    self.crane.vy,
                );
                lantern.step(self.wind_x);

                if lantern.brush_cooldown == 0 {
                    let (lx, ly) = lantern.tip_pos();
                    let dx = self.crane.x - lx;
                    let dy = self.crane.y - ly;
                    if dx * dx + dy * dy <= brush_dist_sq {
                        lantern.brush_cooldown = 72; // 0.6s per-lantern cooldown
                        lantern.angular_vel =
                            (lantern.angular_vel + self.crane.vx * 0.55).clamp(-4.5, 4.5);
                        self.crane.vx =
                            (self.crane.vx * 0.92).clamp(self.config.min_vx, self.config.max_vx);
                        self.stats.lanterns_brushed = self.stats.lanterns_brushed.saturating_add(1);
                        self.events.push(SimEvent::LanternBrush);
                    }
                }
            }

            for bamboo in &mut self.world.bamboos {
                bamboo.apply_wake_impulse(self.crane.x, self.crane.y, self.crane.vx, self.crane.vy);
                bamboo.step(self.wind_x);
            }
        }

        self.world.ensure_generated_ahead(self.crane.x);

        self.stats.distance = (self.crane.x - self.config.start_x).max(0.0);
        if self.crane.vx > self.stats.max_speed {
            self.stats.max_speed = self.crane.vx;
        }
        &self.events
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        let cx = self.crane.x;
        WorldSnapshot {
            tick: self.tick,
            mode: self.mode,
            day_phase: self.day_phase,
            wetness: self.wetness,
            score: self.score,
            active: self.active,
            crane: self.crane.snapshot(),
            wind_x: self.wind_x,
            stats: self.stats,
            gates: self.world.windowed_gates(cx),
            lanterns: self.world.windowed_lanterns(cx),
            bamboos: self.world.windowed_bamboos(cx),
            onsens: self.world.windowed_onsens(cx),
            mist_zones: self.world.windowed_mist_zones(cx),
        }
    }

    pub fn replay_log(&self) -> &ReplayLog {
        &self.replay_log
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_dt_is_120hz() {
        assert_eq!(FIXED_DT, 1.0 / 120.0);
        assert!((FIXED_DT * 120.0 - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn initial_snapshot_for_classic_and_zen() {
        let classic = Simulation::new(42, GameMode::Classic);
        assert_eq!(classic.seed(), 42);
        assert_eq!(classic.tick(), 0);
        let snap = classic.snapshot();
        assert_eq!(snap.mode, GameMode::Classic);
        assert_eq!(snap.wetness, 0.0);
        assert_eq!(snap.score, 0);
        assert!(snap.active);

        let zen = Simulation::new(99, GameMode::Zen);
        assert_eq!(zen.seed(), 99);
        assert_eq!(zen.tick(), 0);
        let zsnap = zen.snapshot();
        assert_eq!(zsnap.mode, GameMode::Zen);
        assert!(zsnap.active);
    }

    #[test]
    fn deterministic_tick_progression() {
        let mut a = Simulation::new(7, GameMode::Classic);
        let mut b = Simulation::new(7, GameMode::Classic);

        let inputs = [
            InputState {
                pressed: true,
                flap_triggered: true,
            },
            InputState {
                pressed: true,
                flap_triggered: false,
            },
            InputState::default(),
        ];

        for input in inputs {
            assert_eq!(a.step(input), b.step(input));
            assert_eq!(a.snapshot(), b.snapshot());
        }

        assert_eq!(a.tick(), 3);
        assert_eq!(b.tick(), 3);
    }
}
