use crate::types::{GameMode, InputState};
use crate::Simulation;

const REPLAY_MAGIC: [u8; 4] = *b"KZRP";
const REPLAY_VERSION: u8 = 1;
const FLAG_PRESSED: u8 = 0b01;
const FLAG_FLAP: u8 = 0b10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayEvent {
    pub tick: u64,
    pub pressed: bool,
    pub flap_triggered: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReplayLog {
    pub total_ticks: u64,
    pub events: Vec<ReplayEvent>,
    last_pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u8),
    InvalidVarint,
    InvalidFlags(u8),
    TickOutOfOrder,
    EventAfterEnd,
    TrailingBytes,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplaySummary {
    pub tick: u64,
    pub score: u32,
    pub active: bool,
    pub crane_x: f32,
    pub crane_y: f32,
    pub crane_vx: f32,
    pub crane_vy: f32,
    pub wetness: f32,
}

impl ReplayLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an input transition or flap at `tick` (1-indexed simulation tick).
    pub fn record(&mut self, tick: u64, input: InputState) {
        self.total_ticks = tick;
        if input.flap_triggered || input.pressed != self.last_pressed {
            self.events.push(ReplayEvent {
                tick,
                pressed: input.pressed,
                flap_triggered: input.flap_triggered,
            });
            self.last_pressed = input.pressed;
        }
    }

    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(17 + self.events.len() * 3);
        out.extend_from_slice(&REPLAY_MAGIC);
        out.push(REPLAY_VERSION);
        out.extend_from_slice(&self.total_ticks.to_le_bytes());
        out.extend_from_slice(&(self.events.len() as u32).to_le_bytes());

        let mut prev_tick = 0u64;
        for ev in &self.events {
            let delta = ev.tick.saturating_sub(prev_tick);
            prev_tick = ev.tick;
            write_varint_u64(delta, &mut out);
            let mut flags = 0u8;
            if ev.pressed {
                flags |= FLAG_PRESSED;
            }
            if ev.flap_triggered {
                flags |= FLAG_FLAP;
            }
            out.push(flags);
        }
        out
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, ReplayError> {
        if bytes.len() < 17 {
            return Err(ReplayError::TooShort);
        }
        if bytes[0..4] != REPLAY_MAGIC {
            return Err(ReplayError::InvalidMagic);
        }
        let version = bytes[4];
        if version != REPLAY_VERSION {
            return Err(ReplayError::UnsupportedVersion(version));
        }

        let total_ticks = u64::from_le_bytes([
            bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12],
        ]);
        let event_count = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as usize;

        let mut cursor = 17usize;
        let mut events = Vec::with_capacity(event_count.min(bytes.len().saturating_sub(cursor)));
        let mut prev_tick = 0u64;
        let mut last_pressed = false;

        for _ in 0..event_count {
            let delta = read_varint_u64(bytes, &mut cursor)?;
            let tick = prev_tick
                .checked_add(delta)
                .ok_or(ReplayError::TickOutOfOrder)?;
            if tick < prev_tick {
                return Err(ReplayError::TickOutOfOrder);
            }
            if tick > total_ticks {
                return Err(ReplayError::EventAfterEnd);
            }
            prev_tick = tick;

            let flags = *bytes.get(cursor).ok_or(ReplayError::TooShort)?;
            cursor += 1;
            if flags & !(FLAG_PRESSED | FLAG_FLAP) != 0 {
                return Err(ReplayError::InvalidFlags(flags));
            }
            let pressed = flags & FLAG_PRESSED != 0;
            let flap_triggered = flags & FLAG_FLAP != 0;
            last_pressed = pressed;
            events.push(ReplayEvent {
                tick,
                pressed,
                flap_triggered,
            });
        }

        if cursor != bytes.len() {
            return Err(ReplayError::TrailingBytes);
        }

        Ok(Self {
            total_ticks,
            events,
            last_pressed,
        })
    }
}

/// Deterministically replays `log` from scratch through `Simulation` and returns the final summary.
pub fn verify(seed: u64, mode: GameMode, log: &ReplayLog) -> ReplaySummary {
    let mut sim = Simulation::new(seed, mode);
    let mut idx = 0usize;
    let mut pressed = false;

    for tick in 1..=log.total_ticks {
        let mut flap_triggered = false;
        while idx < log.events.len() && log.events[idx].tick == tick {
            pressed = log.events[idx].pressed;
            if log.events[idx].flap_triggered {
                flap_triggered = true;
            }
            idx += 1;
        }
        sim.step(InputState {
            pressed,
            flap_triggered,
        });
        if !sim.snapshot().active {
            break;
        }
    }

    let snap = sim.snapshot();
    ReplaySummary {
        tick: snap.tick,
        score: snap.score,
        active: snap.active,
        crane_x: snap.crane.x,
        crane_y: snap.crane.y,
        crane_vx: snap.crane.vx,
        crane_vy: snap.crane.vy,
        wetness: snap.wetness,
    }
}

fn write_varint_u64(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value as u8) & 0x7F) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_varint_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, ReplayError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *bytes.get(*cursor).ok_or(ReplayError::TooShort)?;
        *cursor += 1;
        result |= ((byte & 0x7F) as u64)
            .checked_shl(shift)
            .ok_or(ReplayError::InvalidVarint)?;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(ReplayError::InvalidVarint);
        }
    }
}
