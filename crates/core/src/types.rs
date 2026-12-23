pub const FIXED_DT: f32 = 1.0 / 120.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GameMode {
    #[default]
    Classic,
    Zen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InputState {
    pub pressed: bool,
    pub flap_triggered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub mode: GameMode,
    pub wetness: f32,
    pub score: u32,
    pub active: bool,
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
