pub mod types;

pub use types::{GameMode, InputState, SimEvent, WorldSnapshot, FIXED_DT};

pub struct Simulation {
    seed: u64,
    mode: GameMode,
    tick: u64,
    wetness: f32,
    score: u32,
    active: bool,
    events: Vec<SimEvent>,
}

impl Simulation {
    pub fn new(seed: u64, mode: GameMode) -> Self {
        Self {
            seed,
            mode,
            tick: 0,
            wetness: 0.0,
            score: 0,
            active: true,
            events: Vec::new(),
        }
    }

    pub fn step(&mut self, _input: InputState) -> &[SimEvent] {
        self.events.clear();
        self.tick = self.tick.saturating_add(1);
        &self.events
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            mode: self.mode,
            wetness: self.wetness,
            score: self.score,
            active: self.active,
        }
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
        assert_eq!(
            classic.snapshot(),
            WorldSnapshot {
                tick: 0,
                mode: GameMode::Classic,
                wetness: 0.0,
                score: 0,
                active: true,
            }
        );

        let zen = Simulation::new(99, GameMode::Zen);
        assert_eq!(zen.seed(), 99);
        assert_eq!(zen.tick(), 0);
        assert_eq!(
            zen.snapshot(),
            WorldSnapshot {
                tick: 0,
                mode: GameMode::Zen,
                wetness: 0.0,
                score: 0,
                active: true,
            }
        );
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
        assert_eq!(a.snapshot().tick, 3);
    }
}
