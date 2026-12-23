use kaze_core::{SimEvent, WorldSnapshot};

use crate::meshes::math::{Mat4, Vec3};
use crate::renderer::palette::{phase_target_progress, DioramaPalette};

const MAX_RIPPLES: usize = 16;
const MAX_BURST_PARTICLES: usize = 40;
const AMBIENT_PARTICLE_COUNT: usize = 26;
const AMBIENT_PARTICLE_COUNT_REDUCED: usize = 9;
const WIND_RIBBON_COUNT: usize = 4;
const WIND_RIBBON_COUNT_REDUCED: usize = 2;

#[derive(Debug, Clone, Copy)]
pub struct WindRibbon {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub len: f32,
    pub wave_phase: f32,
    pub amp: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterRipple {
    pub x: f32,
    pub z: f32,
    pub age: f32,
    pub max_age: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct PetalParticle {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub rot: f32,
    pub rot_speed: f32,
    pub size: f32,
    pub age: f32,
    pub max_age: f32,
    pub alt_color: bool,
    pub ambient: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CameraRig {
    pub eye: Vec3,
    pub target: Vec3,
    pub view_proj: Mat4,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub anchor_x: f32,
    pub visible_half_w: f32,
}

/// Pure-Rust visual & camera state driven read-only from `WorldSnapshot` + `SimEvent`.
#[derive(Debug, Clone)]
pub struct VisualEffects {
    phase_progress: f32,
    cam_lag_x: f32,
    cam_lag_y: f32,
    cam_zoom: f32,
    shake_time: f32,
    shake_amp: f32,
    time_s: f32,
    skim_ripple_cooldown: f32,
    rng_state: u32,
    reduced_motion: bool,
    pub ripples: Vec<WaterRipple>,
    pub particles: Vec<PetalParticle>,
    pub wind_ribbons: Vec<WindRibbon>,
}

impl Default for VisualEffects {
    fn default() -> Self {
        Self::new(false)
    }
}

impl VisualEffects {
    pub fn new(reduced_motion: bool) -> Self {
        let mut fx = Self {
            phase_progress: 0.0,
            cam_lag_x: 0.0,
            cam_lag_y: 5.0,
            cam_zoom: 0.0,
            shake_time: 0.0,
            shake_amp: 0.0,
            time_s: 0.0,
            skim_ripple_cooldown: 0.0,
            rng_state: 0x9E37_79B9,
            reduced_motion,
            ripples: Vec::with_capacity(MAX_RIPPLES),
            particles: Vec::with_capacity(AMBIENT_PARTICLE_COUNT + MAX_BURST_PARTICLES),
            wind_ribbons: Vec::with_capacity(WIND_RIBBON_COUNT),
        };
        fx.seed_ambient_particles(0.0);
        fx.seed_wind_ribbons(0.0);
        fx
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        if self.reduced_motion != reduced {
            self.reduced_motion = reduced;
            let keep_bursts: Vec<PetalParticle> = self
                .particles
                .iter()
                .copied()
                .filter(|p| !p.ambient)
                .collect();
            self.particles = keep_bursts;
            self.seed_ambient_particles(self.cam_lag_x);
            self.seed_wind_ribbons(self.cam_lag_x);
        }
    }

    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    pub fn time_s(&self) -> f32 {
        self.time_s
    }

    pub fn phase_progress(&self) -> f32 {
        self.phase_progress
    }

    pub fn palette(&self) -> DioramaPalette {
        DioramaPalette::from_phase_progress(self.phase_progress)
    }

    pub fn reset(&mut self, snapshot: &WorldSnapshot) {
        self.phase_progress = phase_target_progress(snapshot.day_phase);
        self.cam_lag_x = snapshot.crane.x;
        self.cam_lag_y = snapshot.crane.y.clamp(3.6, 6.4);
        self.cam_zoom = 0.0;
        self.shake_time = 0.0;
        self.shake_amp = 0.0;
        self.skim_ripple_cooldown = 0.0;
        self.ripples.clear();
        self.particles.clear();
        self.seed_ambient_particles(snapshot.crane.x);
        self.seed_wind_ribbons(snapshot.crane.x);
    }

    fn next_rand(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    fn seed_ambient_particles(&mut self, center_x: f32) {
        let target = if self.reduced_motion {
            AMBIENT_PARTICLE_COUNT_REDUCED
        } else {
            AMBIENT_PARTICLE_COUNT
        };
        let current = self.particles.iter().filter(|p| p.ambient).count();
        for _ in current..target {
            let x = center_x - 8.0 + self.next_rand() * 28.0;
            let y = 0.9 + self.next_rand() * 9.2;
            let z = 0.8 + self.next_rand() * 3.1;
            let vx = -0.35 - self.next_rand() * 0.55;
            let vy = -0.22 - self.next_rand() * 0.34;
            let rot = self.next_rand() * std::f32::consts::TAU;
            let rot_speed = (self.next_rand() - 0.5) * 3.0;
            let size = 0.08 + self.next_rand() * 0.075;
            let alt_color = self.next_rand() > 0.5;
            self.particles.push(PetalParticle {
                x,
                y,
                z,
                vx,
                vy,
                rot,
                rot_speed,
                size,
                age: 0.0,
                max_age: 999.0,
                alt_color,
                ambient: true,
            });
        }
    }

    fn seed_wind_ribbons(&mut self, center_x: f32) {
        self.wind_ribbons.clear();
        let target = if self.reduced_motion {
            WIND_RIBBON_COUNT_REDUCED
        } else {
            WIND_RIBBON_COUNT
        };
        let min_x = center_x - 10.0;
        let span_x = 34.0;
        for i in 0..target {
            let slot = (i as f32 + 0.15 + self.next_rand() * 0.7) / target as f32;
            let x = min_x + slot * span_x;
            let y = (1.9 + (i as f32 + 0.35 + self.next_rand() * 0.3) * (6.8 / target as f32))
                .clamp(1.7, 8.9);
            let z = -0.65 + (i % 2) as f32 * 1.45;
            let len = 3.0 + self.next_rand() * 1.1;
            let wave_phase = self.next_rand() * std::f32::consts::TAU;
            let amp = 0.18 + self.next_rand() * 0.10;
            self.wind_ribbons.push(WindRibbon {
                x,
                y,
                z,
                len,
                wave_phase,
                amp,
            });
        }
    }

    fn spawn_ripple(&mut self, x: f32) {
        if self.ripples.len() >= MAX_RIPPLES {
            self.ripples.remove(0);
        }
        self.ripples.push(WaterRipple {
            x,
            z: 0.0,
            age: 0.0,
            max_age: 1.45,
        });
    }

    fn spawn_petal_burst(&mut self, x: f32, y: f32, count: usize) {
        let burst_count = if self.reduced_motion {
            (count / 2).max(3)
        } else {
            count
        };
        let active_bursts = self.particles.iter().filter(|p| !p.ambient).count();
        if active_bursts >= MAX_BURST_PARTICLES {
            return;
        }
        let room = MAX_BURST_PARTICLES - active_bursts;
        for i in 0..burst_count.min(room) {
            let angle = (i as f32 / burst_count.max(1) as f32) * std::f32::consts::TAU
                + (self.next_rand() - 0.5) * 0.6;
            let speed = 1.4 + self.next_rand() * 2.1;
            let z = 0.1 + (self.next_rand() - 0.5) * 1.4;
            let rot = self.next_rand() * std::f32::consts::TAU;
            let rot_speed = (self.next_rand() - 0.5) * 6.5;
            let size = 0.09 + self.next_rand() * 0.08;
            let max_age = 0.85 + self.next_rand() * 0.65;
            let alt_color = self.next_rand() > 0.45;
            self.particles.push(PetalParticle {
                x,
                y,
                z,
                vx: angle.cos() * speed,
                vy: angle.sin() * speed + 0.5,
                rot,
                rot_speed,
                size,
                age: 0.0,
                max_age,
                alt_color,
                ambient: false,
            });
        }
    }

    pub fn update(&mut self, snapshot: &WorldSnapshot, events: &[SimEvent], dt_s: f32) {
        let dt = dt_s.clamp(0.0, 0.05);
        self.time_s += dt;

        // Smooth day-phase transition.
        let target_phase = phase_target_progress(snapshot.day_phase);
        let phase_rate = (dt * 0.85).min(1.0);
        self.phase_progress += (target_phase - self.phase_progress) * phase_rate;

        // Smooth camera follow lag & gentle dive zoom-out (attenuated for reduced motion).
        let follow_x = (dt * 9.0).min(1.0);
        let follow_y = (dt * 3.8).min(1.0);
        if (snapshot.crane.x - self.cam_lag_x).abs() > 8.0 {
            self.reset(snapshot);
            return;
        }
        self.cam_lag_x += (snapshot.crane.x - self.cam_lag_x) * follow_x;
        let desired_y = (snapshot.crane.y * 0.30 + 4.9 * 0.70).clamp(4.0, 6.2);
        self.cam_lag_y += (desired_y - self.cam_lag_y) * follow_y;

        let target_zoom = if self.reduced_motion {
            0.0
        } else {
            let speed_extra = ((snapshot.crane.vx - 5.2) / 5.3).clamp(0.0, 1.0) * 1.1;
            let dive_extra = if snapshot.crane.diving { 1.85 } else { 0.0 };
            speed_extra + dive_extra
        };
        self.cam_zoom += (target_zoom - self.cam_zoom) * (dt * 2.8).min(1.0);

        // Handle simulation events read-only.
        for ev in events {
            match ev {
                SimEvent::LanternBrush => {
                    self.spawn_petal_burst(snapshot.crane.x + 0.3, snapshot.crane.y, 12);
                }
                SimEvent::GatePassed { clean: true, .. } => {
                    self.spawn_petal_burst(snapshot.crane.x + 0.5, snapshot.crane.y, 7);
                }
                SimEvent::WaterSkim => {
                    self.spawn_ripple(snapshot.crane.x);
                }
                SimEvent::ZenBounce => {
                    self.spawn_petal_burst(snapshot.crane.x, snapshot.crane.y, 10);
                    if !self.reduced_motion {
                        self.shake_time = 0.22;
                        self.shake_amp = 0.14;
                    }
                }
                SimEvent::Crash => {
                    self.spawn_petal_burst(snapshot.crane.x, snapshot.crane.y, 16);
                    if !self.reduced_motion {
                        self.shake_time = 0.34;
                        self.shake_amp = 0.26;
                    }
                }
                _ => {}
            }
        }

        // Continuous subtle ripples while skimming over the pond.
        self.skim_ripple_cooldown = (self.skim_ripple_cooldown - dt).max(0.0);
        if snapshot.crane.skimming && self.skim_ripple_cooldown <= 0.0 {
            self.spawn_ripple(snapshot.crane.x - 0.1);
            self.skim_ripple_cooldown = 0.14;
        }

        if self.shake_time > 0.0 {
            self.shake_time = (self.shake_time - dt).max(0.0);
        }

        // Advance water ripples.
        for ripple in &mut self.ripples {
            ripple.age += dt;
        }
        self.ripples.retain(|r| r.age < r.max_age);

        // Advance drifting petals/fireflies & bursts.
        let wind_x = snapshot.wind_x;
        let is_night = self.phase_progress > 1.35;
        let min_x = snapshot.crane.x - 10.0;
        let max_x = snapshot.crane.x + 22.0;

        for p in &mut self.particles {
            p.age += dt;
            if p.ambient {
                let flutter = (self.time_s * 2.1 + p.rot).sin() * 0.35;
                if is_night {
                    p.x += (p.vx * 0.3 + wind_x * 0.12) * dt;
                    p.y += flutter * 0.55 * dt;
                } else {
                    p.x += (p.vx + wind_x * 0.45) * dt;
                    p.y += (p.vy + flutter * 0.25) * dt;
                }
                p.rot += p.rot_speed * dt;
                if p.x < min_x {
                    p.x = max_x;
                } else if p.x > max_x {
                    p.x = min_x;
                }
                if p.y < 0.35 {
                    p.y = 9.8;
                } else if p.y > 10.2 {
                    p.y = 0.8;
                }
            } else {
                p.vx *= (1.0 - dt * 1.4).max(0.0);
                p.vy -= 1.2 * dt;
                p.x += (p.vx + wind_x * 0.3) * dt;
                p.y += p.vy * dt;
                p.rot += p.rot_speed * dt;
            }
        }
        self.particles.retain(|p| p.ambient || p.age < p.max_age);

        // Smoothly integrate calm leftward wind ribbons (immune to wind_x sign flips).
        let ribbon_min_x = snapshot.crane.x - 14.0;
        let ribbon_max_x = snapshot.crane.x + 24.0;
        for ribbon in &mut self.wind_ribbons {
            ribbon.x += (-0.85 + wind_x * 0.28) * dt;
            ribbon.wave_phase += dt * 1.15;
            if ribbon.x < ribbon_min_x {
                ribbon.x = ribbon_max_x;
            } else if ribbon.x > ribbon_max_x {
                ribbon.x = ribbon_min_x;
            }
        }
    }

    /// Computes perspective 3/4 camera rig keeping vertical corridor `[-0.6, 10.6]` framed
    /// and giving portrait mobile viewports extra lookahead distance + left crane anchor.
    pub fn camera_rig(&self, pixel_width: u32, pixel_height: u32) -> CameraRig {
        let aspect = (pixel_width as f32 / pixel_height.max(1) as f32).clamp(0.32, 3.6);
        let is_portrait = aspect < 0.8;
        let fov_y_deg = if is_portrait { 38.0 } else { 36.0 };
        let fov_y_rad = fov_y_deg * (std::f32::consts::PI / 180.0);
        let half_tan = (fov_y_rad * 0.5).tan();

        // Keep at least the full vertical corridor visible, and pull back on portrait for lookahead.
        let corridor_half_h = 5.75;
        let base_z = corridor_half_h / half_tan;
        let portrait_pullback = if is_portrait {
            ((0.88 - aspect) * 19.5).clamp(4.0, 9.8)
        } else {
            0.0
        };
        let eye_z = base_z + portrait_pullback + self.cam_zoom;
        let visible_half_w = eye_z * half_tan * aspect;

        // Position crane around ~28–32% from the left edge (~24% on portrait for extra lookahead).
        let anchor_ratio = if is_portrait { 0.24 } else { 0.30 };
        let look_offset_x = visible_half_w * (1.0 - 2.0 * anchor_ratio);
        let anchor_x = self.cam_lag_x + look_offset_x;

        let (shake_x, shake_y) = if self.shake_time > 0.0 && !self.reduced_motion {
            let decay = self.shake_time * 3.2;
            (
                (self.time_s * 47.0).sin() * self.shake_amp * decay.min(1.0),
                (self.time_s * 59.0).cos() * self.shake_amp * 0.7 * decay.min(1.0),
            )
        } else {
            (0.0, 0.0)
        };

        // Subtle 3/4 view offset tilted slightly upward to reveal crane wings, torii depth, and water.
        let eye = Vec3::new(
            anchor_x - 0.85 + shake_x,
            self.cam_lag_y + 1.15 + shake_y,
            eye_z,
        );
        let target = Vec3::new(anchor_x + 0.45, self.cam_lag_y - 0.12, -0.5);

        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(fov_y_rad, aspect, 0.5, 90.0);
        let view_proj = proj.mul(view);

        CameraRig {
            eye,
            target,
            view_proj,
            fov_y_rad,
            aspect,
            anchor_x,
            visible_half_w,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_core::{GameMode, Simulation};

    #[test]
    fn portrait_camera_pulls_back_for_generous_lookahead() {
        let sim = Simulation::new(1, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);

        let land = fx.camera_rig(1280, 720);
        let port = fx.camera_rig(390, 844);

        assert!(
            port.eye.z > land.eye.z,
            "portrait camera should pull back farther than landscape ({} vs {})",
            port.eye.z,
            land.eye.z
        );
        let crane_ndc_land =
            land.view_proj
                .transform_point(Vec3::new(snap.crane.x, snap.crane.y, 0.0));
        let crane_ndc_port =
            port.view_proj
                .transform_point(Vec3::new(snap.crane.x, snap.crane.y, 0.0));
        assert!(
            crane_ndc_land.x < -0.25 && crane_ndc_land.x > -0.75,
            "landscape crane should sit on left third, got {}",
            crane_ndc_land.x
        );
        assert!(
            crane_ndc_port.x < -0.20 && crane_ndc_port.x > -0.85,
            "portrait crane should sit on left side with lookahead, got {}",
            crane_ndc_port.x
        );
    }

    #[test]
    fn reduced_motion_lowers_particle_density_and_disables_dive_zoom() {
        let sim = Simulation::new(1, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.crane.diving = true;
        snap.crane.vx = 9.0;

        let mut fx_normal = VisualEffects::new(false);
        let mut fx_reduced = VisualEffects::new(true);
        fx_normal.reset(&snap);
        fx_reduced.reset(&snap);

        assert!(fx_reduced.particles.len() < fx_normal.particles.len());

        for _ in 0..40 {
            fx_normal.update(&snap, &[], 0.016);
            fx_reduced.update(&snap, &[], 0.016);
        }
        assert!(
            fx_normal.camera_rig(1280, 720).eye.z > fx_reduced.camera_rig(1280, 720).eye.z,
            "normal motion should zoom out gently during dive while reduced motion stays steady"
        );
    }

    #[test]
    fn lantern_brush_and_water_skim_spawn_and_expire_effects() {
        let sim = Simulation::new(7, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let base_count = fx.particles.len();

        fx.update(&snap, &[SimEvent::LanternBrush, SimEvent::WaterSkim], 0.016);
        assert!(fx.particles.len() > base_count);
        assert_eq!(fx.ripples.len(), 1);

        for _ in 0..120 {
            fx.update(&snap, &[], 0.025);
        }
        assert!(fx.ripples.is_empty());
        assert_eq!(fx.particles.len(), base_count);
    }

    #[test]
    fn wind_ribbons_drift_smoothly_when_wind_flips_sign() {
        let sim = Simulation::new(11, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.wind_x = 1.0;

        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        assert_eq!(fx.wind_ribbons.len(), 4);

        let dt = 1.0 / 60.0;
        let mut prev_xs: Vec<f32> = fx.wind_ribbons.iter().map(|r| r.x).collect();
        let mut prev_phases: Vec<f32> = fx.wind_ribbons.iter().map(|r| r.wave_phase).collect();

        for frame in 0..60 {
            snap.wind_x = if frame < 30 { 1.0 } else { -1.0 };
            fx.update(&snap, &[], dt);

            for (i, ribbon) in fx.wind_ribbons.iter().enumerate() {
                let dx = ribbon.x - prev_xs[i];
                let expected_dx = (-0.85 + snap.wind_x * 0.28) * dt;
                assert!(
                    (dx - expected_dx).abs() < 1e-4,
                    "ribbon {i} jumped discontinuously on frame {frame}: dx={dx}, expected={expected_dx}"
                );
                assert!(
                    dx < 0.0,
                    "ribbon {i} should drift gently leftward without reversing, got dx={dx}"
                );
                let dphase = ribbon.wave_phase - prev_phases[i];
                assert!((dphase - dt * 1.15).abs() < 1e-4);
                prev_xs[i] = ribbon.x;
                prev_phases[i] = ribbon.wave_phase;
            }
        }

        fx.set_reduced_motion(true);
        assert_eq!(fx.wind_ribbons.len(), 2);
        fx.reset(&snap);
        assert_eq!(fx.wind_ribbons.len(), 2);
    }
}
