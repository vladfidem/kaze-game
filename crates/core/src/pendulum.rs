use crate::types::{BambooSnapshot, LanternSnapshot, FIXED_DT};

const PENDULUM_GRAVITY: f32 = 13.5;
const PENDULUM_DAMPING: f32 = 0.95;
const PENDULUM_MAX_ANGLE: f32 = 1.18;
const PENDULUM_RESTITUTION: f32 = 0.38;

const BAMBOO_STIFFNESS: f32 = 28.0;
const BAMBOO_DAMPING: f32 = 2.0;
const BAMBOO_MAX_SWAY: f32 = 0.62;
const BAMBOO_RESTITUTION: f32 = 0.45;

#[derive(Debug, Clone)]
pub(crate) struct LanternState {
    pub id: u32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub rope_len: f32,
    pub angle: f32,
    pub angular_vel: f32,
    pub brush_cooldown: u32,
}

impl LanternState {
    pub fn new(id: u32, anchor_x: f32, anchor_y: f32, rope_len: f32) -> Self {
        Self {
            id,
            anchor_x,
            anchor_y,
            rope_len,
            angle: 0.0,
            angular_vel: 0.0,
            brush_cooldown: 0,
        }
    }

    pub fn tip_pos(&self) -> (f32, f32) {
        let x = self.anchor_x + self.rope_len * self.angle.sin();
        let y = self.anchor_y - self.rope_len * self.angle.cos();
        (x, y)
    }

    pub fn apply_wake_impulse(&mut self, crane_x: f32, crane_y: f32, crane_vx: f32, crane_vy: f32) {
        let (lx, ly) = self.tip_pos();
        let dx = crane_x - lx;
        let dy = crane_y - ly;
        let dist_sq = dx * dx + dy * dy;
        let wake_radius = 1.85;
        if dist_sq <= wake_radius * wake_radius {
            let dist = dist_sq.sqrt();
            let falloff = (1.0 - dist / wake_radius).clamp(0.0, 1.0);
            let torque = (crane_vx * 0.50 - crane_vy * 0.22) * falloff / self.rope_len.max(0.5);
            self.angular_vel = (self.angular_vel + torque * FIXED_DT * 11.5).clamp(-5.0, 5.0);
        }
    }

    pub fn step(&mut self, wind_x: f32) {
        if self.brush_cooldown > 0 {
            self.brush_cooldown -= 1;
        }
        let len = self.rope_len.max(0.5);
        let restoring = -(PENDULUM_GRAVITY / len) * self.angle.sin();
        let wind_torque = (wind_x * 0.55) / len;
        let angular_acc = restoring + wind_torque - self.angular_vel * PENDULUM_DAMPING;
        self.angular_vel += angular_acc * FIXED_DT;

        let next_angle = self.angle + self.angular_vel * FIXED_DT;
        if next_angle > PENDULUM_MAX_ANGLE {
            self.angle = PENDULUM_MAX_ANGLE;
            if self.angular_vel > 0.0 {
                self.angular_vel = -self.angular_vel * PENDULUM_RESTITUTION;
            }
        } else if next_angle < -PENDULUM_MAX_ANGLE {
            self.angle = -PENDULUM_MAX_ANGLE;
            if self.angular_vel < 0.0 {
                self.angular_vel = -self.angular_vel * PENDULUM_RESTITUTION;
            }
        } else {
            self.angle = next_angle;
        }
    }

    pub fn snapshot(&self) -> LanternSnapshot {
        let (x, y) = self.tip_pos();
        LanternSnapshot {
            id: self.id,
            anchor_x: self.anchor_x,
            anchor_y: self.anchor_y,
            rope_len: self.rope_len,
            angle: self.angle,
            x,
            y,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BambooState {
    pub id: u32,
    pub x: f32,
    pub height: f32,
    pub sway_angle: f32,
    pub sway_vel: f32,
}

impl BambooState {
    pub fn new(id: u32, x: f32, height: f32) -> Self {
        Self {
            id,
            x,
            height,
            sway_angle: 0.0,
            sway_vel: 0.0,
        }
    }

    pub fn apply_wake_impulse(&mut self, crane_x: f32, crane_y: f32, crane_vx: f32, crane_vy: f32) {
        let dx = (crane_x - self.x).abs();
        if dx <= 1.65 && crane_y >= 0.0 && crane_y <= self.height + 0.9 {
            let falloff = (1.0 - dx / 1.65).clamp(0.0, 1.0);
            let impulse = (crane_vx * 0.55 - crane_vy * 0.15) * falloff;
            self.sway_vel = (self.sway_vel + impulse * FIXED_DT * 16.0).clamp(-3.5, 3.5);
        }
    }

    pub fn step(&mut self, wind_x: f32) {
        let height_factor = (3.2 / self.height.max(1.5)).clamp(0.75, 1.35);
        let stiffness = BAMBOO_STIFFNESS * height_factor;
        let spring_acc =
            -stiffness * self.sway_angle - BAMBOO_DAMPING * self.sway_vel + wind_x * 0.35;
        self.sway_vel += spring_acc * FIXED_DT;

        let next_sway = self.sway_angle + self.sway_vel * FIXED_DT;
        if next_sway > BAMBOO_MAX_SWAY {
            self.sway_angle = BAMBOO_MAX_SWAY;
            if self.sway_vel > 0.0 {
                self.sway_vel = -self.sway_vel * BAMBOO_RESTITUTION;
            }
        } else if next_sway < -BAMBOO_MAX_SWAY {
            self.sway_angle = -BAMBOO_MAX_SWAY;
            if self.sway_vel < 0.0 {
                self.sway_vel = -self.sway_vel * BAMBOO_RESTITUTION;
            }
        } else {
            self.sway_angle = next_sway;
        }
    }

    pub fn snapshot(&self) -> BambooSnapshot {
        BambooSnapshot {
            id: self.id,
            x: self.x,
            height: self.height,
            sway_angle: self.sway_angle,
        }
    }
}
