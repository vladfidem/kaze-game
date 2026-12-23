#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic float uniformly distributed in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / (1u32 << 24) as f32)
    }

    /// Returns a deterministic float uniformly distributed in `[min, max)`.
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32_unit()
    }
}

/// Deterministic Daily Route seed keyed by UTC calendar date (`YYYY-MM-DD`).
pub fn daily_seed_utc(year: u16, month: u8, day: u8) -> u64 {
    const DAILY_DOMAIN_SALT: u64 = 0x4B41_5A45_4441_5931; // "KAZEDAY1"
    let packed = ((year as u64) << 16) | ((month as u64) << 8) | (day as u64);
    let mut rng = SplitMix64::new(packed ^ DAILY_DOMAIN_SALT);
    rng.next_u64()
}
