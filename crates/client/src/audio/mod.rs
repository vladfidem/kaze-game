//! Procedural Japanese sound synthesizer backed by the Web Audio API on `wasm32`.
//!
//! Zero external audio files are used. On native builds the engine is a clean
//! state-tracking no-op so host tests and clippy run without audio hardware.

pub mod theory;

use kaze_core::{SimEvent, WorldSnapshot};

pub const MUTE_STORAGE_KEY: &str = "kaze.muted";

/// Read-only audio adapter driven by `WorldSnapshot` and `SimEvent`s.
pub struct AudioEngine {
    muted: bool,
    unlocked: bool,
    paused: bool,
    #[cfg(target_arch = "wasm32")]
    web: Option<web::WebAudioState>,
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioEngine {
    /// Creates the engine and loads any persisted mute preference.
    ///
    /// Never creates an `AudioContext` here; browsers require a user gesture
    /// via [`Self::unlock_on_gesture`].
    pub fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        let muted = web::load_muted_pref().unwrap_or(false);
        #[cfg(not(target_arch = "wasm32"))]
        let muted = false;

        Self {
            muted,
            unlocked: false,
            paused: false,
            #[cfg(target_arch = "wasm32")]
            web: None,
        }
    }

    /// Initializes or resumes the Web Audio graph on the first user gesture.
    ///
    /// Defensively ignores browser errors so audio failures never crash the game.
    pub fn unlock_on_gesture(&mut self) {
        #[cfg(target_arch = "wasm32")]
        {
            if self.web.is_none() {
                match web::WebAudioState::new(self.muted) {
                    Ok(state) => {
                        self.unlocked = true;
                        self.web = Some(state);
                    }
                    Err(err) => {
                        log::warn!("Audio initialization failed gracefully: {err:?}");
                        self.unlocked = false;
                        return;
                    }
                }
            }
            if let Some(state) = &mut self.web {
                state.resume_if_suspended();
                state.apply_mute(self.muted);
                state.set_wind_target(0.0, 320.0, true);
                self.unlocked = true;
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.unlocked = true;
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    pub fn is_unlocked(&self) -> bool {
        self.unlocked
    }

    /// Toggles mute state, persists it to `localStorage`, and immediately updates wind gain.
    pub fn toggle_mute(&mut self) -> bool {
        self.muted = !self.muted;
        #[cfg(target_arch = "wasm32")]
        {
            web::save_muted_pref(self.muted);
            if let Some(state) = &mut self.web {
                state.apply_mute(self.muted);
                if self.muted {
                    state.set_wind_target(0.0, 320.0, true);
                }
            }
        }
        self.muted
    }

    /// Smoothly ducks the wind bed to silence while paused or backgrounded.
    pub fn set_paused(&mut self, paused: bool) {
        if self.paused == paused {
            return;
        }
        self.paused = paused;
        #[cfg(target_arch = "wasm32")]
        if paused {
            if let Some(state) = &mut self.web {
                state.set_wind_target(0.0, 320.0, true);
            }
        }
    }

    /// Updates continuous wind and synthesizes all discrete simulation events.
    pub fn update(&mut self, snapshot: &WorldSnapshot, events: &[SimEvent], paused: bool) {
        self.paused = paused;
        #[cfg(target_arch = "wasm32")]
        {
            let Some(state) = &mut self.web else {
                return;
            };
            let (wind_gain, wind_freq) =
                theory::wind_bed_params(snapshot.crane.vx, paused, self.muted);
            state.set_wind_target(wind_gain, wind_freq, paused || self.muted);

            if self.muted || paused {
                return;
            }
            for event in events {
                match *event {
                    SimEvent::Flap => state.play_flap(snapshot.wetness),
                    SimEvent::GatePassed { clean, streak } => {
                        let phrase = theory::koto_phrase(
                            snapshot.day_phase,
                            snapshot.stats.gates_passed,
                            clean,
                            streak,
                        );
                        state.play_koto_phrase(phrase, clean);
                    }
                    SimEvent::DayPhaseChanged => {
                        let phrase = theory::day_phase_chord(snapshot.day_phase);
                        state.play_koto_phrase(phrase, true);
                    }
                    SimEvent::LanternBrush => state.play_furin(),
                    SimEvent::WaterSkim => state.play_water_skim(snapshot.crane.vx),
                    SimEvent::DriedByHeat => state.play_steam_dry(),
                    SimEvent::Crash => state.play_shishi_odoshi(false),
                    SimEvent::ZenBounce => state.play_shishi_odoshi(true),
                    SimEvent::DiveStart | SimEvent::DiveRelease | SimEvent::WetnessChanged => {}
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (snapshot, events);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{theory, MUTE_STORAGE_KEY};
    use wasm_bindgen::JsValue;
    use web_sys::{
        AudioBuffer, AudioBufferSourceNode, AudioContext, AudioContextState, AudioNode,
        AudioScheduledSourceNode, BiquadFilterNode, BiquadFilterType, GainNode, OscillatorNode,
        OscillatorType,
    };

    const WIND_UPDATE_INTERVAL_S: f64 = 0.04;
    const WATER_SKIM_COOLDOWN_S: f64 = 0.22;
    const STEAM_DRY_COOLDOWN_S: f64 = 0.26;
    const MIN_EXP_GAIN: f32 = 0.0001;

    pub(super) fn load_muted_pref() -> Option<bool> {
        let storage = web_sys::window()?.local_storage().ok()??;
        let raw = storage.get_item(MUTE_STORAGE_KEY).ok()??;
        theory::parse_muted_pref(&raw)
    }

    pub(super) fn save_muted_pref(muted: bool) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let Ok(Some(storage)) = window.local_storage() else {
            return;
        };
        let _ = storage.set_item(MUTE_STORAGE_KEY, if muted { "true" } else { "false" });
    }

    pub(super) struct WebAudioState {
        ctx: AudioContext,
        master_gain: GainNode,
        wind_filter: BiquadFilterNode,
        wind_gain: GainNode,
        // Keep the looping source node referenced for lifetime hygiene.
        _wind_source: AudioBufferSourceNode,
        noise_buffer: AudioBuffer,
        last_wind_update_s: f64,
        last_wind_active: bool,
        last_water_skim_s: f64,
        last_steam_dry_s: f64,
    }

    impl WebAudioState {
        pub(super) fn new(muted: bool) -> Result<Self, JsValue> {
            let ctx = AudioContext::new()?;
            let now = ctx.current_time();

            let master_gain = ctx.create_gain()?;
            master_gain
                .gain()
                .set_value_at_time(if muted { 0.0 } else { 0.85 }, now)?;
            master_gain.connect_with_audio_node(&ctx.destination())?;

            let noise_buffer = build_warm_noise_buffer(&ctx, 2.0)?;

            let wind_source = ctx.create_buffer_source()?;
            wind_source.set_buffer(Some(&noise_buffer));
            wind_source.set_loop(true);

            let wind_filter = ctx.create_biquad_filter()?;
            wind_filter.set_type(BiquadFilterType::Bandpass);
            wind_filter.frequency().set_value_at_time(320.0, now)?;
            wind_filter.q().set_value_at_time(0.9, now)?;

            let wind_gain = ctx.create_gain()?;
            wind_gain.gain().set_value_at_time(0.0, now)?;

            wind_source.connect_with_audio_node(&wind_filter)?;
            wind_filter.connect_with_audio_node(&wind_gain)?;
            wind_gain.connect_with_audio_node(&master_gain)?;
            wind_source.start_with_when(now)?;

            Ok(Self {
                ctx,
                master_gain,
                wind_filter,
                wind_gain,
                _wind_source: wind_source,
                noise_buffer,
                last_wind_update_s: -1.0,
                last_wind_active: false,
                last_water_skim_s: -1.0,
                last_steam_dry_s: -1.0,
            })
        }

        pub(super) fn resume_if_suspended(&self) {
            if self.ctx.state() == AudioContextState::Suspended {
                let _ = self.ctx.resume();
            }
        }

        pub(super) fn apply_mute(&self, muted: bool) {
            let now = self.ctx.current_time();
            let target = if muted { 0.0 } else { 0.85 };
            let gain = self.master_gain.gain();
            let _ = gain.cancel_scheduled_values(now);
            let _ = gain.set_target_at_time(target, now, 0.02);
        }

        pub(super) fn set_wind_target(&mut self, gain_target: f32, center_freq: f32, force: bool) {
            let now = self.ctx.current_time();
            let active = gain_target > 0.0;
            let state_changed = active != self.last_wind_active;
            if !force && !state_changed && (now - self.last_wind_update_s) < WIND_UPDATE_INTERVAL_S
            {
                return;
            }
            self.last_wind_update_s = now;
            self.last_wind_active = active;

            let time_constant = if active { 0.10 } else { 0.05 };
            let _ =
                self.wind_gain
                    .gain()
                    .set_target_at_time(gain_target.max(0.0), now, time_constant);
            let _ = self.wind_filter.frequency().set_target_at_time(
                center_freq.clamp(120.0, 2400.0),
                now,
                0.12,
            );
        }

        /// Short filtered noise rustle simulating dry/wet washi paper wings.
        pub(super) fn play_flap(&self, wetness: f32) {
            let (cutoff_hz, q, peak_gain) = theory::flap_filter_params(wetness);
            let now = self.ctx.current_time();
            let duration = 0.095;

            let Ok((src, filter, env)) = self.make_noise_voice(BiquadFilterType::Bandpass) else {
                return;
            };
            let _ = filter.frequency().set_value_at_time(cutoff_hz, now);
            let _ = filter
                .frequency()
                .exponential_ramp_to_value_at_time((cutoff_hz * 0.62).max(200.0), now + duration);
            let _ = filter.q().set_value_at_time(q, now);

            let g = env.gain();
            let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
            let _ = g.linear_ramp_to_value_at_time(peak_gain, now + 0.012);
            let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + duration);

            let _ = src.start_with_when(now);
            let _ = AudioScheduledSourceNode::stop_with_when(&src, now + duration + 0.02);
        }

        /// Plucked Japanese koto phrase supporting staggered grace chords and phase scales.
        pub(super) fn play_koto_phrase(&self, phrase: theory::KotoPhrase, resonant: bool) {
            let now = self.ctx.current_time();
            let decay = if resonant { 0.92 } else { 0.52 };
            let base_peak = if resonant { 0.16 } else { 0.10 };

            for note in phrase.as_slice() {
                let start = now + note.delay_s;
                let freq = note.freq_hz;
                let peak = base_peak * note.gain_scale;

                let Ok(filter) = self.ctx.create_biquad_filter() else {
                    continue;
                };
                filter.set_type(BiquadFilterType::Lowpass);
                let filter_start = if resonant {
                    (freq * 4.5).clamp(1200.0, 5200.0)
                } else {
                    1200.0
                };
                let _ = filter.frequency().set_value_at_time(filter_start, start);
                let _ = filter.frequency().exponential_ramp_to_value_at_time(
                    (freq * 1.4).max(280.0),
                    start + decay * 0.65,
                );
                let _ = filter.q().set_value_at_time(1.1, start);

                let Ok(env) = self.ctx.create_gain() else {
                    continue;
                };
                let g = env.gain();
                let _ = g.set_value_at_time(MIN_EXP_GAIN, start);
                let _ = g.linear_ramp_to_value_at_time(peak, start + 0.006);
                let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, start + decay);

                if filter.connect_with_audio_node(&env).is_err()
                    || env.connect_with_audio_node(&self.master_gain).is_err()
                {
                    continue;
                }

                // Primary plucked string body (triangle).
                if let Ok(osc) = self.make_osc_into(OscillatorType::Triangle, freq, &filter) {
                    let _ = osc.start_with_when(start);
                    let _ = AudioScheduledSourceNode::stop_with_when(&osc, start + decay + 0.03);
                }

                // Subtle detuned harmonic overtone (sine) for shimmering string resonance.
                if let Ok(sub_gain) = self.ctx.create_gain() {
                    let _ = sub_gain
                        .gain()
                        .set_value_at_time(if resonant { 0.36 } else { 0.20 }, start);
                    if sub_gain.connect_with_audio_node(&filter).is_ok() {
                        if let Ok(overtone) =
                            self.make_osc_into(OscillatorType::Sine, freq * 2.004, &sub_gain)
                        {
                            let _ = overtone.start_with_when(start);
                            let _ = AudioScheduledSourceNode::stop_with_when(
                                &overtone,
                                start + decay + 0.03,
                            );
                        }
                    }
                }
            }
        }

        /// Delicate glass furin wind-chime bell (dual inharmonic high sine partials).
        pub(super) fn play_furin(&self) {
            let now = self.ctx.current_time();
            let partials: [(f32, f32, f64); 2] = [(1760.0, 0.075, 1.05), (2792.0, 0.045, 0.80)];

            for (freq, peak, decay) in partials {
                let Ok(env) = self.ctx.create_gain() else {
                    continue;
                };
                let g = env.gain();
                let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
                let _ = g.linear_ramp_to_value_at_time(peak, now + 0.005);
                let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + decay);
                if env.connect_with_audio_node(&self.master_gain).is_err() {
                    continue;
                }
                if let Ok(osc) = self.make_osc_into(OscillatorType::Sine, freq, &env) {
                    let _ = osc.start_with_when(now);
                    let _ = AudioScheduledSourceNode::stop_with_when(&osc, now + decay + 0.03);
                }
            }
        }

        /// Soft rate-limited high-pass whisper when skimming above the pond.
        pub(super) fn play_water_skim(&mut self, vx: f32) {
            let now = self.ctx.current_time();
            if (now - self.last_water_skim_s) < WATER_SKIM_COOLDOWN_S {
                return;
            }
            self.last_water_skim_s = now;

            let speed_t = ((vx.abs() - 2.0) / 8.0).clamp(0.0, 1.0);
            let peak = 0.032 + speed_t * 0.036;
            let duration = 0.24;

            let Ok((src, filter, env)) = self.make_noise_voice(BiquadFilterType::Highpass) else {
                return;
            };
            let _ = filter
                .frequency()
                .set_value_at_time(1900.0 + speed_t * 900.0, now);
            let _ = filter.q().set_value_at_time(0.6, now);

            let g = env.gain();
            let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
            let _ = g.linear_ramp_to_value_at_time(peak, now + 0.06);
            let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + duration);

            let _ = src.start_with_when(now);
            let _ = AudioScheduledSourceNode::stop_with_when(&src, now + duration + 0.02);
        }

        /// Soft rate-limited steam hiss when warm lantern or onsen air dries the paper.
        pub(super) fn play_steam_dry(&mut self) {
            let now = self.ctx.current_time();
            if (now - self.last_steam_dry_s) < STEAM_DRY_COOLDOWN_S {
                return;
            }
            self.last_steam_dry_s = now;

            let duration = 0.28;
            let Ok((src, filter, env)) = self.make_noise_voice(BiquadFilterType::Bandpass) else {
                return;
            };
            let _ = filter.frequency().set_value_at_time(2600.0, now);
            let _ = filter
                .frequency()
                .exponential_ramp_to_value_at_time(3400.0, now + duration);
            let _ = filter.q().set_value_at_time(1.1, now);

            let g = env.gain();
            let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
            let _ = g.linear_ramp_to_value_at_time(0.055, now + 0.07);
            let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + duration);

            let _ = src.start_with_when(now);
            let _ = AudioScheduledSourceNode::stop_with_when(&src, now + duration + 0.02);
        }

        /// Cozy wooden shishi-odoshi bamboo-on-stone knock for crashes and Zen bounces.
        pub(super) fn play_shishi_odoshi(&self, zen_bounce: bool) {
            let now = self.ctx.current_time();
            let (f_start, f_end, peak, decay) = if zen_bounce {
                (370.0, 210.0, 0.14, 0.16)
            } else {
                (310.0, 148.0, 0.22, 0.21)
            };

            // Hollow woody resonance.
            if let Ok(env) = self.ctx.create_gain() {
                let g = env.gain();
                let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
                let _ = g.linear_ramp_to_value_at_time(peak, now + 0.004);
                let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + decay);
                if env.connect_with_audio_node(&self.master_gain).is_ok() {
                    if let Ok(osc) = self.make_osc_into(OscillatorType::Triangle, f_start, &env) {
                        let _ = osc
                            .frequency()
                            .exponential_ramp_to_value_at_time(f_end, now + 0.085);
                        let _ = osc.start_with_when(now);
                        let _ = AudioScheduledSourceNode::stop_with_when(&osc, now + decay + 0.03);
                    }
                }
            }

            // Short percussive knock transient.
            if let Ok((src, filter, env)) = self.make_noise_voice(BiquadFilterType::Bandpass) {
                let _ = filter
                    .frequency()
                    .set_value_at_time(if zen_bounce { 920.0 } else { 760.0 }, now);
                let _ = filter.q().set_value_at_time(2.2, now);

                let dur = 0.045;
                let g = env.gain();
                let _ = g.set_value_at_time(MIN_EXP_GAIN, now);
                let _ = g.linear_ramp_to_value_at_time(peak * 0.45, now + 0.003);
                let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, now + dur);

                let _ = src.start_with_when(now);
                let _ = AudioScheduledSourceNode::stop_with_when(&src, now + dur + 0.02);
            }

            // Subtle second stone rebound tap on Classic crash.
            if !zen_bounce {
                let tap_at = now + 0.095;
                if let Ok(env) = self.ctx.create_gain() {
                    let g = env.gain();
                    let _ = g.set_value_at_time(MIN_EXP_GAIN, tap_at);
                    let _ = g.linear_ramp_to_value_at_time(0.08, tap_at + 0.003);
                    let _ = g.exponential_ramp_to_value_at_time(MIN_EXP_GAIN, tap_at + 0.11);
                    if env.connect_with_audio_node(&self.master_gain).is_ok() {
                        if let Ok(osc) = self.make_osc_into(OscillatorType::Sine, 240.0, &env) {
                            let _ = osc
                                .frequency()
                                .exponential_ramp_to_value_at_time(132.0, tap_at + 0.06);
                            let _ = osc.start_with_when(tap_at);
                            let _ = AudioScheduledSourceNode::stop_with_when(&osc, tap_at + 0.13);
                        }
                    }
                }
            }
        }

        fn make_noise_voice(
            &self,
            filter_type: BiquadFilterType,
        ) -> Result<(AudioBufferSourceNode, BiquadFilterNode, GainNode), JsValue> {
            let src = self.ctx.create_buffer_source()?;
            src.set_buffer(Some(&self.noise_buffer));
            src.set_loop(true);

            let filter = self.ctx.create_biquad_filter()?;
            filter.set_type(filter_type);

            let env = self.ctx.create_gain()?;
            src.connect_with_audio_node(&filter)?;
            filter.connect_with_audio_node(&env)?;
            env.connect_with_audio_node(&self.master_gain)?;
            Ok((src, filter, env))
        }

        fn make_osc_into(
            &self,
            kind: OscillatorType,
            freq_hz: f32,
            dest: &AudioNode,
        ) -> Result<OscillatorNode, JsValue> {
            let osc = self.ctx.create_oscillator()?;
            osc.set_type(kind);
            osc.frequency()
                .set_value_at_time(freq_hz, self.ctx.current_time())?;
            osc.connect_with_audio_node(dest)?;
            Ok(osc)
        }
    }

    /// Generates a mildly warm, seamless 1-pole-filtered deterministic noise buffer.
    fn build_warm_noise_buffer(ctx: &AudioContext, seconds: f32) -> Result<AudioBuffer, JsValue> {
        let sample_rate = ctx.sample_rate().max(8000.0);
        let len = (sample_rate * seconds).round() as usize;
        let buffer = ctx.create_buffer(1, len as u32, sample_rate)?;

        let mut samples = Vec::with_capacity(len);
        let mut state: u32 = 0xA341_316C;
        let mut prev = 0.0_f32;
        for _ in 0..len {
            // Deterministic xorshift32 noise in [-1.0, 1.0].
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let white = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            prev = prev * 0.35 + white * 0.65;
            samples.push(prev);
        }
        buffer.copy_to_channel(&samples, 0)?;
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_engine_tracks_mute_and_unlock_state() {
        let mut engine = AudioEngine::new();
        assert!(!engine.is_unlocked());
        assert!(!engine.is_muted());

        engine.unlock_on_gesture();
        assert!(engine.is_unlocked());

        assert!(engine.toggle_mute());
        assert!(engine.is_muted());
        assert!(!engine.toggle_mute());
        assert!(!engine.is_muted());

        engine.set_paused(true);
        engine.set_paused(false);
    }
}
