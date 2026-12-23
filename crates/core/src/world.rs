use crate::pendulum::{BambooState, LanternState};
use crate::rng::SplitMix64;
use crate::types::{
    MistZoneSnapshot, OnsenSnapshot, ToriiGateSnapshot, CEILING_Y, WATER_Y, WINDOW_AHEAD,
    WINDOW_BACK,
};

#[derive(Debug, Clone)]
pub(crate) struct ToriiGate {
    pub id: u32,
    pub x: f32,
    pub gap_center_y: f32,
    pub gap_half_height: f32,
    pub passed: bool,
}

impl ToriiGate {
    pub fn snapshot(&self) -> ToriiGateSnapshot {
        ToriiGateSnapshot {
            id: self.id,
            x: self.x,
            gap_center_y: self.gap_center_y,
            gap_half_height: self.gap_half_height,
            passed: self.passed,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct OnsenZone {
    pub id: u32,
    pub x: f32,
    pub width: f32,
}

impl OnsenZone {
    pub fn snapshot(&self) -> OnsenSnapshot {
        OnsenSnapshot {
            id: self.id,
            x: self.x,
            width: self.width,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MistZone {
    pub id: u32,
    pub x: f32,
    pub width: f32,
    pub intensity: f32,
}

impl MistZone {
    pub fn snapshot(&self) -> MistZoneSnapshot {
        MistZoneSnapshot {
            id: self.id,
            x: self.x,
            width: self.width,
            intensity: self.intensity,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct World {
    rng: SplitMix64,
    next_gate_x: f32,
    last_gap_y: f32,
    next_id: u32,
    wind_phase: f32,
    pub gates: Vec<ToriiGate>,
    pub lanterns: Vec<LanternState>,
    pub bamboos: Vec<BambooState>,
    pub onsens: Vec<OnsenZone>,
    pub mist_zones: Vec<MistZone>,
}

impl World {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);
        let wind_phase = rng.range_f32(0.0, std::f32::consts::TAU);
        let mut world = Self {
            rng,
            next_gate_x: 12.0,
            last_gap_y: 5.0,
            next_id: 1,
            wind_phase,
            gates: Vec::new(),
            lanterns: Vec::new(),
            bamboos: Vec::new(),
            onsens: Vec::new(),
            mist_zones: Vec::new(),
        };
        world.ensure_generated_ahead(0.0);
        world
    }

    pub fn wind_x(&self, x: f32) -> f32 {
        let gentle = (x * 0.045 + self.wind_phase).sin() * 0.75;
        let gust = (x * 0.11 + self.wind_phase * 0.5).cos() * 0.35;
        gentle + gust
    }

    pub fn ensure_generated_ahead(&mut self, crane_x: f32) {
        let target_x = crane_x + WINDOW_AHEAD + 16.0;
        while self.next_gate_x <= target_x {
            let gate_index = self.gates.len() as u32;
            let gap_half_height = (1.65 - (gate_index as f32) * 0.008).clamp(1.35, 1.65);

            // Constrain Δy <= 2.8 and gap center in [2.4, 7.6].
            let delta_y = self.rng.range_f32(-2.6, 2.6);
            let gap_center_y = (self.last_gap_y + delta_y).clamp(2.4, 7.6);
            let gate_x = self.next_gate_x;

            let gate_id = self.alloc_id();
            self.gates.push(ToriiGate {
                id: gate_id,
                x: gate_x,
                gap_center_y,
                gap_half_height,
                passed: false,
            });

            let spacing = self.rng.range_f32(9.5, 12.5);
            let mid_x = gate_x + spacing * 0.5;

            // Spawn decorative/interactive props in the corridor between gates without blocking openings.
            let prop_roll = self.rng.next_f32_unit();
            if prop_roll < 0.75 {
                let anchor_y = CEILING_Y - self.rng.range_f32(0.8, 1.6);
                let rope_len = self.rng.range_f32(1.4, 2.4);
                let lantern_x = mid_x + self.rng.range_f32(-1.2, 1.2);
                let id = self.alloc_id();
                self.lanterns
                    .push(LanternState::new(id, lantern_x, anchor_y, rope_len));
            }

            if self.rng.next_f32_unit() < 0.65 {
                let bamboo_x = gate_x + spacing * self.rng.range_f32(0.28, 0.72);
                let height = self.rng.range_f32(2.2, 4.2);
                let id = self.alloc_id();
                self.bamboos.push(BambooState::new(id, bamboo_x, height));
            }

            // Guarantee mist on segment 0 and onsen on segment 1, and keep them in separate
            // corridor segments thereafter so mist and drying steam never cancel each other out.
            if gate_index == 0 {
                let mist_x = gate_x + spacing * 0.48;
                let width = self.rng.range_f32(3.8, 5.6);
                let intensity = self.rng.range_f32(0.7, 1.0);
                let id = self.alloc_id();
                self.mist_zones.push(MistZone {
                    id,
                    x: mist_x,
                    width,
                    intensity,
                });
            } else if gate_index == 1 {
                let onsen_x = mid_x + self.rng.range_f32(-0.5, 0.5);
                let width = self.rng.range_f32(3.2, 4.4);
                let id = self.alloc_id();
                self.onsens.push(OnsenZone {
                    id,
                    x: onsen_x,
                    width,
                });
            } else {
                let zone_roll = self.rng.next_f32_unit();
                if zone_roll < 0.36 {
                    let mist_x = gate_x + spacing * 0.48;
                    let width = self.rng.range_f32(3.6, 5.6);
                    let intensity = self.rng.range_f32(0.6, 1.0);
                    let id = self.alloc_id();
                    self.mist_zones.push(MistZone {
                        id,
                        x: mist_x,
                        width,
                        intensity,
                    });
                } else if zone_roll < 0.72 {
                    let onsen_x = mid_x + self.rng.range_f32(-0.8, 0.8);
                    let width = self.rng.range_f32(2.8, 4.2);
                    let id = self.alloc_id();
                    self.onsens.push(OnsenZone {
                        id,
                        x: onsen_x,
                        width,
                    });
                }
            }

            self.last_gap_y = gap_center_y;
            self.next_gate_x = gate_x + spacing;
        }
        self.prune_behind(crane_x - WINDOW_BACK - 8.0);
    }

    fn prune_behind(&mut self, cutoff_x: f32) {
        self.gates.retain(|g| g.x >= cutoff_x);
        self.lanterns.retain(|l| l.anchor_x >= cutoff_x);
        self.bamboos.retain(|b| b.x >= cutoff_x);
        self.onsens.retain(|o| o.x + o.width * 0.5 >= cutoff_x);
        self.mist_zones.retain(|m| m.x + m.width * 0.5 >= cutoff_x);
    }

    pub fn onsen_thermal_at(&self, x: f32, y: f32) -> f32 {
        for o in &self.onsens {
            let half_w = o.width * 0.5;
            if (x - o.x).abs() <= half_w && (WATER_Y..=6.2).contains(&y) {
                let horiz = 1.0 - ((x - o.x).abs() / half_w);
                let vert = 1.0 - (y / 6.2) * 0.5;
                return (horiz * vert).max(0.0);
            }
        }
        0.0
    }

    pub fn lantern_heat_at(&self, x: f32, y: f32) -> f32 {
        let mut heat = 0.0f32;
        for l in &self.lanterns {
            let (lx, ly) = l.tip_pos();
            let dx = (x - lx).abs();
            let dy = y - ly;
            if dx <= 1.15 && (-0.5..=2.2).contains(&dy) {
                let h = 1.0 - dx / 1.15;
                heat = heat.max(h);
            }
        }
        heat
    }

    pub fn mist_intensity_at(&self, x: f32) -> f32 {
        let mut best = 0.0f32;
        for m in &self.mist_zones {
            let half_w = m.width * 0.5;
            if (x - m.x).abs() <= half_w {
                best = best.max(m.intensity);
            }
        }
        best
    }

    pub fn windowed_gates(&self, crane_x: f32) -> Vec<ToriiGateSnapshot> {
        let min_x = crane_x - WINDOW_BACK;
        let max_x = crane_x + WINDOW_AHEAD;
        self.gates
            .iter()
            .filter(|g| g.x >= min_x && g.x <= max_x)
            .map(ToriiGate::snapshot)
            .collect()
    }

    pub fn windowed_lanterns(&self, crane_x: f32) -> Vec<crate::types::LanternSnapshot> {
        let min_x = crane_x - WINDOW_BACK;
        let max_x = crane_x + WINDOW_AHEAD;
        self.lanterns
            .iter()
            .filter(|l| l.anchor_x >= min_x && l.anchor_x <= max_x)
            .map(LanternState::snapshot)
            .collect()
    }

    pub fn windowed_bamboos(&self, crane_x: f32) -> Vec<crate::types::BambooSnapshot> {
        let min_x = crane_x - WINDOW_BACK;
        let max_x = crane_x + WINDOW_AHEAD;
        self.bamboos
            .iter()
            .filter(|b| b.x >= min_x && b.x <= max_x)
            .map(BambooState::snapshot)
            .collect()
    }

    pub fn windowed_onsens(&self, crane_x: f32) -> Vec<OnsenSnapshot> {
        let min_x = crane_x - WINDOW_BACK;
        let max_x = crane_x + WINDOW_AHEAD;
        self.onsens
            .iter()
            .filter(|o| o.x + o.width * 0.5 >= min_x && o.x - o.width * 0.5 <= max_x)
            .map(OnsenZone::snapshot)
            .collect()
    }

    pub fn windowed_mist_zones(&self, crane_x: f32) -> Vec<MistZoneSnapshot> {
        let min_x = crane_x - WINDOW_BACK;
        let max_x = crane_x + WINDOW_AHEAD;
        self.mist_zones
            .iter()
            .filter(|m| m.x + m.width * 0.5 >= min_x && m.x - m.width * 0.5 <= max_x)
            .map(MistZone::snapshot)
            .collect()
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        id
    }
}
