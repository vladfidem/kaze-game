use kaze_core::InputState;

/// Hold duration (ms) before a press transitions from a flap tap into a dive.
/// Within the approved GDD range (110-140 ms).
pub const HOLD_THRESHOLD_MS: f64 = 125.0;

/// Fixed simulation step duration (120 Hz).
pub const FIXED_DT_S: f64 = 1.0 / 120.0;

/// Maximum accepted frame delta (seconds) to avoid spiral-of-death lag spikes.
pub const MAX_FRAME_DT_S: f64 = 0.05;

/// Translates pointer/key press timings into `kaze_core::InputState`.
#[derive(Debug, Default)]
pub struct InputController {
    held: bool,
    press_start_ms: f64,
    flap_pending: bool,
}

impl InputController {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a press at `now_ms` (monotonic clock in milliseconds).
    /// Immediately queues a single flap; repeated calls while held are ignored.
    pub fn press(&mut self, now_ms: f64) {
        if self.held {
            return;
        }
        self.held = true;
        self.press_start_ms = now_ms;
        self.flap_pending = true;
    }

    /// Registers a release, clearing the held/dive state.
    pub fn release(&mut self) {
        self.held = false;
    }

    /// Clears any held or queued input (used on pause / focus loss / restart).
    pub fn reset(&mut self) {
        self.held = false;
        self.press_start_ms = 0.0;
        self.flap_pending = false;
    }

    /// Returns true while the player is holding past `HOLD_THRESHOLD_MS`.
    pub fn is_diving(&self, now_ms: f64) -> bool {
        self.held && (now_ms - self.press_start_ms) >= HOLD_THRESHOLD_MS
    }

    /// Produces the `InputState` for the next simulation tick.
    /// Consumes any queued `flap_triggered` event.
    pub fn next_input(&mut self, now_ms: f64) -> InputState {
        let flap_triggered = std::mem::take(&mut self.flap_pending);
        let pressed = self.is_diving(now_ms);
        InputState {
            pressed,
            flap_triggered,
        }
    }
}

/// Fixed-timestep accumulator with spiral-of-death clamping.
#[derive(Debug, Default)]
pub struct FixedStepper {
    accumulator: f64,
    last_time_s: Option<f64>,
}

impl FixedStepper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets accumulated time and previous frame timestamp (pause / visibilitychange).
    pub fn reset(&mut self) {
        self.accumulator = 0.0;
        self.last_time_s = None;
    }

    /// Advances the accumulator by `raw_dt_s` (clamped to `MAX_FRAME_DT_S`) and
    /// returns the number of 120 Hz simulation ticks to execute.
    pub fn advance_by(&mut self, raw_dt_s: f64) -> u32 {
        if !raw_dt_s.is_finite() || raw_dt_s <= 0.0 {
            return 0;
        }
        let clamped = raw_dt_s.min(MAX_FRAME_DT_S);
        self.accumulator += clamped;

        let mut ticks = 0u32;
        while self.accumulator + 1e-9 >= FIXED_DT_S {
            self.accumulator = (self.accumulator - FIXED_DT_S).max(0.0);
            ticks = ticks.saturating_add(1);
        }
        ticks
    }

    /// Computes frame delta from a monotonic timestamp in seconds and returns
    /// how many fixed ticks should run.
    pub fn tick_at(&mut self, now_s: f64) -> u32 {
        if !now_s.is_finite() {
            return 0;
        }
        let Some(prev) = self.last_time_s.replace(now_s) else {
            return 0;
        };
        self.advance_by(now_s - prev)
    }

    /// Interpolation remainder in `0.0..1.0`.
    pub fn alpha(&self) -> f32 {
        (self.accumulator / FIXED_DT_S).clamp(0.0, 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_tap_flaps_without_diving() {
        for tap_ms in [50.0, 100.0] {
            let mut ctrl = InputController::new();
            ctrl.press(1000.0);

            let first = ctrl.next_input(1000.0);
            assert!(first.flap_triggered);
            assert!(!first.pressed);

            let mid = ctrl.next_input(1000.0 + tap_ms);
            assert!(!mid.flap_triggered);
            assert!(!mid.pressed, "tap of {tap_ms} ms must not trigger dive");

            ctrl.release();
            let after = ctrl.next_input(1000.0 + tap_ms + 50.0);
            assert!(!after.flap_triggered);
            assert!(!after.pressed);
        }
    }

    #[test]
    fn hold_at_or_past_threshold_triggers_dive_and_release_clears() {
        let mut ctrl = InputController::new();
        ctrl.press(500.0);

        let initial = ctrl.next_input(500.0);
        assert!(initial.flap_triggered);
        assert!(!initial.pressed);

        let before = ctrl.next_input(500.0 + HOLD_THRESHOLD_MS - 1.0);
        assert!(!before.flap_triggered);
        assert!(!before.pressed);

        // Simulated auto-repeat press must not queue another flap or reset hold start.
        ctrl.press(500.0 + HOLD_THRESHOLD_MS);
        let at_threshold = ctrl.next_input(500.0 + HOLD_THRESHOLD_MS);
        assert!(!at_threshold.flap_triggered);
        assert!(at_threshold.pressed);

        let held_longer = ctrl.next_input(500.0 + 300.0);
        assert!(!held_longer.flap_triggered);
        assert!(held_longer.pressed);

        ctrl.release();
        let released = ctrl.next_input(500.0 + 310.0);
        assert!(!released.flap_triggered);
        assert!(!released.pressed);
    }

    #[test]
    fn fixed_stepper_clamps_spike_to_six_ticks_and_resets() {
        let mut stepper = FixedStepper::new();
        assert_eq!(stepper.advance_by(0.5), 6);

        // Invalid or non-positive deltas do not step.
        assert_eq!(stepper.advance_by(0.0), 0);
        assert_eq!(stepper.advance_by(-0.1), 0);
        assert_eq!(stepper.advance_by(f64::NAN), 0);
        assert_eq!(stepper.advance_by(f64::INFINITY), 0);

        // Timestamp-based stepping starts cleanly on first sample, then clamps spikes.
        assert_eq!(stepper.tick_at(10.0), 0);
        assert_eq!(stepper.tick_at(10.5), 6);

        stepper.reset();
        assert_eq!(stepper.alpha(), 0.0);
        assert_eq!(stepper.tick_at(20.0), 0);
        assert_eq!(stepper.tick_at(20.0 + FIXED_DT_S * 2.0), 2);
    }

    #[test]
    fn fixed_stepper_alpha_tracks_sub_tick_remainder() {
        let mut stepper = FixedStepper::new();
        assert_eq!(stepper.alpha(), 0.0);

        // Advance by half a tick: 0 ticks executed, alpha ~= 0.5.
        assert_eq!(stepper.advance_by(FIXED_DT_S * 0.5), 0);
        assert!(
            (stepper.alpha() - 0.5).abs() < 1e-4,
            "expected alpha ~0.5, got {}",
            stepper.alpha()
        );

        // Advance by 1.25 more ticks: total 1.75 -> executes 1 tick, alpha ~= 0.75.
        assert_eq!(stepper.advance_by(FIXED_DT_S * 1.25), 1);
        assert!(
            (stepper.alpha() - 0.75).abs() < 1e-4,
            "expected alpha ~0.75, got {}",
            stepper.alpha()
        );

        stepper.reset();
        assert_eq!(stepper.alpha(), 0.0);
    }
}
