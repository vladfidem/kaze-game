use kaze_core::{CraneSnapshot, SimEvent, WorldSnapshot};

use crate::meshes::math::{Mat4, Vec3};
use crate::renderer::palette::{
    advance_phase_progress_circular, phase_target_progress, DioramaPalette,
};

const MAX_RIPPLES: usize = 16;
const MAX_BURST_PARTICLES: usize = 48;
const AMBIENT_PARTICLE_COUNT: usize = 26;
const AMBIENT_PARTICLE_COUNT_REDUCED: usize = 9;
const WIND_RIBBON_COUNT: usize = 4;
const WIND_RIBBON_COUNT_REDUCED: usize = 2;
const MAX_WING_TRAIL_POINTS: usize = 22;
const MAX_WING_TRAIL_POINTS_REDUCED: usize = 10;
const MAX_CLEAN_RINGS: usize = 8;
const MAX_DROPLETS: usize = 28;
const MAX_DROPLETS_REDUCED: usize = 10;
const MAX_STEAM_PUFFS: usize = 24;
const MAX_STEAM_PUFFS_REDUCED: usize = 8;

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
pub struct WingTrailPoint {
    pub pos: Vec3,
    pub age: f32,
    pub max_age: f32,
    pub intensity: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct CleanRing {
    pub x: f32,
    pub y: f32,
    pub age: f32,
    pub max_age: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct WaterDroplet {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub age: f32,
    pub max_age: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SteamPuff {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub size: f32,
    pub age: f32,
    pub max_age: f32,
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

impl CameraRig {
    /// Returns the planar water reflection view-projection mirrored across `y = 0`.
    pub fn reflection_view_proj(&self) -> Mat4 {
        let refl_eye = Vec3::new(self.eye.x, -self.eye.y, self.eye.z);
        let refl_target = Vec3::new(self.target.x, -self.target.y, self.target.z);
        let view = Mat4::look_at_rh(refl_eye, refl_target, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y_rad, self.aspect, 0.5, 90.0);
        proj.mul(view)
    }

    /// Projects a world-space point into `[0..1]` screen UV coordinates.
    pub fn project_to_uv(&self, world_pos: Vec3) -> [f32; 2] {
        let m = self.view_proj.cols;
        let cx = m[0][0] * world_pos.x + m[1][0] * world_pos.y + m[2][0] * world_pos.z + m[3][0];
        let cy = m[0][1] * world_pos.x + m[1][1] * world_pos.y + m[2][1] * world_pos.z + m[3][1];
        let cw = m[0][3] * world_pos.x + m[1][3] * world_pos.y + m[2][3] * world_pos.z + m[3][3];
        if cw <= 1e-4 {
            let safe_w = cw.abs().max(1e-4);
            let ndc_x = cx / safe_w;
            let ndc_y = cy / safe_w;
            return [
                (ndc_x * 0.5 + 0.5).clamp(0.0, 1.0),
                (0.5 - ndc_y * 0.5).clamp(0.0, 1.0),
            ];
        }
        let ndc_x = cx / cw;
        let ndc_y = cy / cw;
        [ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5]
    }
}

/// Pure-Rust visual & camera state driven read-only from `WorldSnapshot` + `SimEvent`.
#[derive(Debug, Clone)]
pub struct VisualEffects {
    phase_progress: f32,
    cam_lag_x: f32,
    cam_lag_y: f32,
    cam_zoom: f32,
    cam_look_ahead_x: f32,
    cam_look_ahead_y: f32,
    cam_fov_offset_deg: f32,
    shake_time: f32,
    shake_amp: f32,
    time_s: f32,
    skim_ripple_cooldown: f32,
    droplet_cooldown: f32,
    steam_cooldown: f32,
    trail_sample_cooldown: f32,
    last_wetness: f32,
    rng_state: u32,
    reduced_motion: bool,
    pub parallax_x_offset: f32,
    pub ripples: Vec<WaterRipple>,
    pub particles: Vec<PetalParticle>,
    pub wind_ribbons: Vec<WindRibbon>,
    pub wing_trail_near: Vec<WingTrailPoint>,
    pub wing_trail_far: Vec<WingTrailPoint>,
    pub clean_rings: Vec<CleanRing>,
    pub droplets: Vec<WaterDroplet>,
    pub steam_puffs: Vec<SteamPuff>,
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
            cam_look_ahead_x: 0.0,
            cam_look_ahead_y: 0.0,
            cam_fov_offset_deg: 0.0,
            shake_time: 0.0,
            shake_amp: 0.0,
            time_s: 0.0,
            skim_ripple_cooldown: 0.0,
            droplet_cooldown: 0.0,
            steam_cooldown: 0.0,
            trail_sample_cooldown: 0.0,
            last_wetness: 0.0,
            rng_state: 0x9E37_79B9,
            reduced_motion,
            parallax_x_offset: 0.0,
            ripples: Vec::with_capacity(MAX_RIPPLES),
            particles: Vec::with_capacity(AMBIENT_PARTICLE_COUNT + MAX_BURST_PARTICLES),
            wind_ribbons: Vec::with_capacity(WIND_RIBBON_COUNT),
            wing_trail_near: Vec::with_capacity(MAX_WING_TRAIL_POINTS),
            wing_trail_far: Vec::with_capacity(MAX_WING_TRAIL_POINTS),
            clean_rings: Vec::with_capacity(MAX_CLEAN_RINGS),
            droplets: Vec::with_capacity(MAX_DROPLETS),
            steam_puffs: Vec::with_capacity(MAX_STEAM_PUFFS),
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

            let max_trail = self.max_wing_trail_points();
            if self.wing_trail_near.len() > max_trail {
                let drop_n = self.wing_trail_near.len() - max_trail;
                self.wing_trail_near.drain(0..drop_n);
            }
            if self.wing_trail_far.len() > max_trail {
                let drop_n = self.wing_trail_far.len() - max_trail;
                self.wing_trail_far.drain(0..drop_n);
            }
            let max_drops = self.max_droplets();
            if self.droplets.len() > max_drops {
                self.droplets.truncate(max_drops);
            }
            let max_steam = self.max_steam_puffs();
            if self.steam_puffs.len() > max_steam {
                self.steam_puffs.truncate(max_steam);
            }
            if reduced {
                self.cam_look_ahead_x = 0.0;
                self.cam_look_ahead_y = 0.0;
                self.cam_fov_offset_deg = 0.0;
                self.cam_zoom = 0.0;
                self.shake_time = 0.0;
                self.shake_amp = 0.0;
            }
        }
    }

    fn max_wing_trail_points(&self) -> usize {
        if self.reduced_motion {
            MAX_WING_TRAIL_POINTS_REDUCED
        } else {
            MAX_WING_TRAIL_POINTS
        }
    }

    fn max_droplets(&self) -> usize {
        if self.reduced_motion {
            MAX_DROPLETS_REDUCED
        } else {
            MAX_DROPLETS
        }
    }

    fn max_steam_puffs(&self) -> usize {
        if self.reduced_motion {
            MAX_STEAM_PUFFS_REDUCED
        } else {
            MAX_STEAM_PUFFS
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
        self.cam_look_ahead_x = 0.0;
        self.cam_look_ahead_y = 0.0;
        self.cam_fov_offset_deg = 0.0;
        self.shake_time = 0.0;
        self.shake_amp = 0.0;
        self.skim_ripple_cooldown = 0.0;
        self.droplet_cooldown = 0.0;
        self.steam_cooldown = 0.0;
        self.trail_sample_cooldown = 0.0;
        self.last_wetness = snapshot.wetness;
        self.parallax_x_offset = 0.0;
        self.ripples.clear();
        self.particles.clear();
        self.wing_trail_near.clear();
        self.wing_trail_far.clear();
        self.clean_rings.clear();
        self.droplets.clear();
        self.steam_puffs.clear();
        self.seed_ambient_particles(snapshot.crane.x);
        self.seed_wind_ribbons(snapshot.crane.x);
    }

    /// Transitions seamlessly from Title Glide into tick 0 of an active run,
    /// preserving world parallax continuity and shifting ambient effects into the run frame.
    pub fn begin_run_from_title(&mut self, title_x: f32, run_snapshot: &WorldSnapshot) {
        let dx = run_snapshot.crane.x - title_x;
        self.parallax_x_offset += title_x - run_snapshot.crane.x;

        for p in &mut self.particles {
            p.x += dx;
        }
        for ribbon in &mut self.wind_ribbons {
            ribbon.x += dx;
        }
        for pt in &mut self.wing_trail_near {
            pt.pos.x += dx;
        }
        for pt in &mut self.wing_trail_far {
            pt.pos.x += dx;
        }
        for ripple in &mut self.ripples {
            ripple.x += dx;
        }
        for ring in &mut self.clean_rings {
            ring.x += dx;
        }
        for drop in &mut self.droplets {
            drop.x += dx;
        }
        for puff in &mut self.steam_puffs {
            puff.x += dx;
        }

        self.phase_progress = phase_target_progress(run_snapshot.day_phase);
        self.cam_lag_x = run_snapshot.crane.x;
        self.cam_lag_y = (run_snapshot.crane.y * 0.30 + 4.9 * 0.70).clamp(4.0, 6.2);
        self.cam_zoom = 0.0;
        self.cam_look_ahead_x = 0.0;
        self.cam_look_ahead_y = 0.0;
        self.cam_fov_offset_deg = 0.0;
        self.shake_time = 0.0;
        self.shake_amp = 0.0;
        self.last_wetness = run_snapshot.wetness;

        self.seed_ambient_particles(run_snapshot.crane.x);
        if self.wind_ribbons.is_empty() {
            self.seed_wind_ribbons(run_snapshot.crane.x);
        }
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

    fn spawn_clean_ring(&mut self, x: f32, y: f32) {
        if self.clean_rings.len() >= MAX_CLEAN_RINGS {
            self.clean_rings.remove(0);
        }
        self.clean_rings.push(CleanRing {
            x,
            y,
            age: 0.0,
            max_age: 0.72,
        });
    }

    fn spawn_droplet(&mut self, origin: Vec3, crane_vx: f32) {
        let cap = self.max_droplets();
        if self.droplets.len() >= cap {
            self.droplets.remove(0);
        }
        let vx = crane_vx * 0.14 - 0.15 - self.next_rand() * 0.65;
        let vy = -0.55 - self.next_rand() * 0.95;
        let max_age = 0.72 + self.next_rand() * 0.36;
        let dx = (self.next_rand() - 0.5) * 0.14;
        let dz = (self.next_rand() - 0.5) * 0.08;
        self.droplets.push(WaterDroplet {
            x: origin.x + dx,
            y: origin.y - 0.04,
            z: origin.z + dz,
            vx,
            vy,
            age: 0.0,
            max_age,
        });
    }

    fn spawn_steam_puff(&mut self, x: f32, y: f32, count: usize) {
        let cap = self.max_steam_puffs();
        let spawn_n = if self.reduced_motion {
            (count / 2).max(1)
        } else {
            count
        };
        for _ in 0..spawn_n {
            if self.steam_puffs.len() >= cap {
                self.steam_puffs.remove(0);
            }
            let ox = (self.next_rand() - 0.5) * 0.65;
            let oy = (self.next_rand() - 0.5) * 0.25;
            let oz = (self.next_rand() - 0.5) * 0.75;
            let vx = -0.25 + (self.next_rand() - 0.5) * 0.55;
            let vy = 0.85 + self.next_rand() * 0.85;
            let size = 0.15 + self.next_rand() * 0.14;
            let max_age = 0.82 + self.next_rand() * 0.48;
            self.steam_puffs.push(SteamPuff {
                x: x + ox,
                y: y + oy,
                z: oz,
                vx,
                vy,
                size,
                age: 0.0,
                max_age,
            });
        }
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

    fn trail_intensity(crane: &CraneSnapshot) -> f32 {
        let base = 0.42;
        let speed_boost = ((crane.vx - 6.8) / 3.7).clamp(0.0, 1.0) * 0.40;
        let dive_boost = if crane.diving { 0.45 } else { 0.0 };
        (base + speed_boost + dive_boost).clamp(0.0, 1.0)
    }

    fn step_wing_trails(&mut self, crane: &CraneSnapshot, dt: f32, force_calm: bool) {
        for pt in &mut self.wing_trail_near {
            pt.age += dt;
        }
        for pt in &mut self.wing_trail_far {
            pt.age += dt;
        }
        self.wing_trail_near.retain(|p| p.age < p.max_age);
        self.wing_trail_far.retain(|p| p.age < p.max_age);

        self.trail_sample_cooldown = (self.trail_sample_cooldown - dt).max(0.0);
        if self.trail_sample_cooldown <= 0.0 || self.wing_trail_near.is_empty() {
            let (near_tip, far_tip) = crate::meshes::crane_wingtip_positions(crane, self.time_s);
            let intensity = if force_calm {
                0.42
            } else {
                Self::trail_intensity(crane)
            };
            let max_age = if crane.diving && !force_calm {
                0.52
            } else {
                0.42
            };
            let cap = self.max_wing_trail_points();
            if self.wing_trail_near.len() >= cap {
                self.wing_trail_near.remove(0);
            }
            if self.wing_trail_far.len() >= cap {
                self.wing_trail_far.remove(0);
            }
            self.wing_trail_near.push(WingTrailPoint {
                pos: near_tip,
                age: 0.0,
                max_age,
                intensity,
            });
            self.wing_trail_far.push(WingTrailPoint {
                pos: far_tip,
                age: 0.0,
                max_age,
                intensity,
            });
            self.trail_sample_cooldown = if self.reduced_motion { 0.036 } else { 0.018 };
        }
    }

    fn step_ripples_and_rings(&mut self, dt: f32) {
        for ripple in &mut self.ripples {
            ripple.age += dt;
        }
        self.ripples.retain(|r| r.age < r.max_age);

        for ring in &mut self.clean_rings {
            ring.age += dt;
        }
        self.clean_rings.retain(|r| r.age < r.max_age);
    }

    fn step_droplets_and_steam(&mut self, snapshot: &WorldSnapshot, dt: f32, emit_steam: bool) {
        self.droplet_cooldown = (self.droplet_cooldown - dt).max(0.0);
        if snapshot.wetness > 0.35 && self.droplet_cooldown <= 0.0 {
            let (near_tip, far_tip) =
                crate::meshes::crane_wingtip_positions(&snapshot.crane, self.time_s);
            let origin = if self.next_rand() > 0.5 {
                near_tip
            } else {
                far_tip
            };
            self.spawn_droplet(origin, snapshot.crane.vx);
            let wet_t = ((snapshot.wetness - 0.35) / 0.65).clamp(0.0, 1.0);
            let base_cd = 0.20 - wet_t * 0.11;
            self.droplet_cooldown = if self.reduced_motion {
                base_cd * 1.9
            } else {
                base_cd
            };
        }

        self.steam_cooldown = (self.steam_cooldown - dt).max(0.0);
        if emit_steam && self.last_wetness - snapshot.wetness > 0.002 && self.steam_cooldown <= 0.0
        {
            self.spawn_steam_puff(snapshot.crane.x, snapshot.crane.y + 0.12, 1);
            self.steam_cooldown = if self.reduced_motion { 0.26 } else { 0.12 };
        }

        for drop in &mut self.droplets {
            drop.age += dt;
            drop.vy -= 7.5 * dt;
            drop.x += drop.vx * dt;
            drop.y += drop.vy * dt;
        }
        self.droplets.retain(|d| d.age < d.max_age && d.y > 0.02);

        for puff in &mut self.steam_puffs {
            puff.age += dt;
            puff.x += (puff.vx + snapshot.wind_x * 0.22) * dt;
            puff.y += puff.vy * dt;
            puff.size += dt * 0.28;
        }
        self.steam_puffs.retain(|s| s.age < s.max_age);
    }

    fn step_particles_and_ribbons(&mut self, snapshot: &WorldSnapshot, dt: f32) {
        let wind_x = snapshot.wind_x;
        let is_night = self.phase_progress >= 1.5 && self.phase_progress < 2.65;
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

    /// Advances calm morning title-screen diorama glide without crash shake or dive zoom.
    pub fn update_title_glide(&mut self, title_snapshot: &WorldSnapshot, dt_s: f32) {
        let dt = dt_s.clamp(0.0, 0.05);
        self.time_s += dt;
        self.phase_progress = 0.0;

        if (title_snapshot.crane.x - self.cam_lag_x).abs() > 16.0 {
            self.cam_lag_x = title_snapshot.crane.x;
            self.cam_lag_y = (title_snapshot.crane.y * 0.30 + 4.9 * 0.70).clamp(4.0, 6.2);
            self.wing_trail_near.clear();
            self.wing_trail_far.clear();
            self.particles.retain(|p| !p.ambient);
            self.seed_ambient_particles(title_snapshot.crane.x);
            self.seed_wind_ribbons(title_snapshot.crane.x);
        } else {
            self.cam_lag_x += (title_snapshot.crane.x - self.cam_lag_x) * (dt * 9.0).min(1.0);
            let desired_y = (title_snapshot.crane.y * 0.30 + 4.9 * 0.70).clamp(4.0, 6.2);
            self.cam_lag_y += (desired_y - self.cam_lag_y) * (dt * 3.8).min(1.0);
        }

        self.cam_zoom += (0.0 - self.cam_zoom) * (dt * 3.0).min(1.0);
        self.cam_look_ahead_x = 0.0;
        self.cam_look_ahead_y = 0.0;
        self.cam_fov_offset_deg = 0.0;
        self.shake_time = 0.0;
        self.shake_amp = 0.0;

        self.step_wing_trails(&title_snapshot.crane, dt, true);
        self.step_ripples_and_rings(dt);
        self.step_droplets_and_steam(title_snapshot, dt, false);
        self.step_particles_and_ribbons(title_snapshot, dt);
        self.last_wetness = title_snapshot.wetness;
    }

    pub fn update(&mut self, snapshot: &WorldSnapshot, events: &[SimEvent], dt_s: f32) {
        let dt = dt_s.clamp(0.0, 0.05);
        self.time_s += dt;

        // Smooth circular 4-phase day-cycle progression (`Dawn -> Day` wraps forward).
        let target_phase = phase_target_progress(snapshot.day_phase);
        let phase_rate = (dt * 0.85).min(1.0);
        self.phase_progress =
            advance_phase_progress_circular(self.phase_progress, target_phase, phase_rate);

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

        let (target_zoom, target_la_x, target_la_y, target_fov_off) = if self.reduced_motion {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let speed_extra = ((snapshot.crane.vx - 5.2) / 5.3).clamp(0.0, 1.0) * 1.1;
            let dive_extra = if snapshot.crane.diving { 1.85 } else { 0.0 };
            let la_x = ((snapshot.crane.vx - 5.2) * 0.18).clamp(-0.25, 0.95);
            let la_y = (snapshot.crane.vy * 0.08).clamp(-0.35, 0.35);
            let high_speed = ((snapshot.crane.vx - 6.8) / 3.7).clamp(0.0, 1.0);
            let dive_f = if snapshot.crane.diving { 1.0 } else { 0.0 };
            let fov_off = -0.8 + high_speed.max(dive_f) * 3.0;
            (speed_extra + dive_extra, la_x, la_y, fov_off)
        };
        self.cam_zoom += (target_zoom - self.cam_zoom) * (dt * 2.8).min(1.0);
        self.cam_look_ahead_x += (target_la_x - self.cam_look_ahead_x) * (dt * 3.2).min(1.0);
        self.cam_look_ahead_y += (target_la_y - self.cam_look_ahead_y) * (dt * 2.8).min(1.0);
        self.cam_fov_offset_deg += (target_fov_off - self.cam_fov_offset_deg) * (dt * 2.6).min(1.0);

        // Handle simulation events read-only.
        for ev in events {
            match ev {
                SimEvent::LanternBrush => {
                    self.spawn_petal_burst(snapshot.crane.x + 0.3, snapshot.crane.y, 12);
                }
                SimEvent::GatePassed { clean: true, .. } => {
                    self.spawn_clean_ring(snapshot.crane.x + 0.5, snapshot.crane.y);
                    self.spawn_petal_burst(snapshot.crane.x + 0.5, snapshot.crane.y, 8);
                }
                SimEvent::DriedByHeat => {
                    self.spawn_steam_puff(snapshot.crane.x, snapshot.crane.y + 0.1, 3);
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

        self.step_wing_trails(&snapshot.crane, dt, false);
        self.step_ripples_and_rings(dt);
        self.step_droplets_and_steam(snapshot, dt, true);
        self.step_particles_and_ribbons(snapshot, dt);
        self.last_wetness = snapshot.wetness;
    }

    /// Computes perspective 3/4 camera rig keeping vertical corridor `[-0.6, 10.6]` framed
    /// and giving portrait mobile viewports extra lookahead distance + left crane anchor.
    pub fn camera_rig(&self, pixel_width: u32, pixel_height: u32) -> CameraRig {
        let aspect = (pixel_width as f32 / pixel_height.max(1) as f32).clamp(0.32, 3.6);
        let is_portrait = aspect < 0.8;
        let base_fov_deg = if is_portrait { 38.0 } else { 36.0 };
        let fov_offset = if self.reduced_motion {
            0.0
        } else {
            self.cam_fov_offset_deg.clamp(-0.8, 2.2)
        };
        let fov_y_deg = (base_fov_deg + fov_offset).clamp(34.0, 42.0);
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
        let la_x = if self.reduced_motion {
            0.0
        } else {
            self.cam_look_ahead_x
        };
        let la_y = if self.reduced_motion {
            0.0
        } else {
            self.cam_look_ahead_y
        };
        let anchor_x = self.cam_lag_x + look_offset_x + la_x;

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
        let target = Vec3::new(anchor_x + 0.45, self.cam_lag_y - 0.12 + la_y, -0.5);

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
    use kaze_core::{DayPhase, GameMode, Simulation};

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
        let rig_normal = fx_normal.camera_rig(1280, 720);
        let rig_reduced = fx_reduced.camera_rig(1280, 720);
        assert!(
            rig_normal.eye.z > rig_reduced.eye.z,
            "normal motion should zoom out gently during dive while reduced motion stays steady"
        );
        assert!(
            rig_normal.fov_y_rad > rig_reduced.fov_y_rad,
            "normal motion should breathe FOV wider during dive"
        );
        assert!(
            rig_normal.anchor_x > rig_reduced.anchor_x,
            "normal motion should apply velocity look-ahead while reduced motion stays steady"
        );
    }

    #[test]
    fn circular_phase_progress_wraps_forward_from_dawn_to_day() {
        let sim = Simulation::new(3, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.day_phase = DayPhase::Dawn;

        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        assert!((fx.phase_progress() - 3.0).abs() < 1e-5);

        snap.day_phase = DayPhase::Day;
        let mut prev = fx.phase_progress();
        for _ in 0..20 {
            fx.update(&snap, &[], 0.04);
            let cur = fx.phase_progress();
            if cur > 0.0 {
                assert!(
                    cur >= prev && (3.0..4.0).contains(&cur),
                    "Dawn->Day must advance forward through 3.x (prev={prev}, cur={cur})"
                );
                prev = cur;
            }
        }
    }

    #[test]
    fn begin_run_from_title_preserves_parallax_continuity() {
        let sim = Simulation::new(5, GameMode::Classic);
        let mut title_snap = sim.snapshot();
        title_snap.crane.x = 18.0;

        let mut fx = VisualEffects::new(false);
        for _ in 0..10 {
            fx.update_title_glide(&title_snap, 0.016);
        }
        assert_eq!(fx.phase_progress(), 0.0);
        assert!(!fx.wing_trail_near.is_empty());

        let title_scroll = title_snap.crane.x + fx.parallax_x_offset;
        let prev_ribbon_x = fx.wind_ribbons[0].x;

        let run_snap = sim.snapshot();
        fx.begin_run_from_title(title_snap.crane.x, &run_snap);

        let run_scroll = run_snap.crane.x + fx.parallax_x_offset;
        assert!(
            (run_scroll - title_scroll).abs() < 1e-4,
            "parallax world scroll must stay continuous across title->run ({title_scroll} vs {run_scroll})"
        );
        let expected_dx = run_snap.crane.x - title_snap.crane.x;
        assert!((fx.wind_ribbons[0].x - (prev_ribbon_x + expected_dx)).abs() < 1e-4);
    }

    #[test]
    fn wing_trails_clean_rings_droplets_and_steam_respond_to_state() {
        let sim = Simulation::new(9, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.wetness = 0.72;
        snap.crane.diving = true;
        snap.crane.vx = 9.2;

        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);

        for _ in 0..20 {
            fx.update(&snap, &[], 0.025);
        }
        assert!(!fx.wing_trail_near.is_empty());
        assert!(!fx.wing_trail_far.is_empty());
        assert!(
            fx.wing_trail_near.last().expect("trail point").intensity > 0.8,
            "dive/high-speed should boost wingtip trail intensity"
        );
        assert!(
            !fx.droplets.is_empty(),
            "wet crane (wetness > 0.35) should emit droplets"
        );

        fx.update(
            &snap,
            &[
                SimEvent::GatePassed {
                    clean: true,
                    streak: 1,
                },
                SimEvent::DriedByHeat,
            ],
            0.016,
        );
        assert_eq!(fx.clean_rings.len(), 1);
        assert!(!fx.steam_puffs.is_empty());

        for _ in 0..100 {
            fx.update(&snap, &[], 0.025);
        }
        assert!(fx.clean_rings.is_empty());
    }

    #[test]
    fn camera_rig_reflection_view_proj_and_project_to_uv() {
        let sim = Simulation::new(1, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(1280, 720);

        let uv_center = rig.project_to_uv(rig.target);
        assert!(
            (uv_center[0] - 0.5).abs() < 1e-4 && (uv_center[1] - 0.5).abs() < 1e-4,
            "camera target should project to center UV [0.5, 0.5], got {uv_center:?}"
        );

        let behind = rig.eye.add(rig.eye.sub(rig.target).normalize().scale(5.0));
        let uv_behind = rig.project_to_uv(behind);
        assert!(
            uv_behind
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
            "behind-camera UV must clamp safely, got {uv_behind:?}"
        );

        let refl_vp = rig.reflection_view_proj();
        let mirrored_target = Vec3::new(rig.target.x, -rig.target.y, rig.target.z);
        let ndc_refl = refl_vp.transform_point(mirrored_target);
        assert!(
            ndc_refl.x.abs() < 1e-4 && ndc_refl.y.abs() < 1e-4,
            "mirrored target should project to center of reflection buffer, got {ndc_refl:?}"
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
