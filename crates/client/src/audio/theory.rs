//! Pure music theory and parameter mappings for KAZE procedural audio.

use kaze_core::DayPhase;

/// Day — Japanese **Yo** pentatonic scale across two octaves (D4..B5).
pub const YO_FREQS_HZ: [f32; 10] = [
    293.66, // D4
    329.63, // E4
    392.00, // G4
    440.00, // A4
    493.88, // B4
    587.33, // D5
    659.25, // E5
    783.99, // G5
    880.00, // A5
    987.77, // B5
];

/// Sunset — Japanese **Hirajoshi** pentatonic scale across two octaves (D4..Bb5).
pub const HIRAJOSHI_FREQS_HZ: [f32; 10] = [
    293.66, // D4
    329.63, // E4
    349.23, // F4
    440.00, // A4
    466.16, // Bb4
    587.33, // D5
    659.25, // E5
    698.46, // F5
    880.00, // A5
    932.33, // Bb5
];

/// Night — Japanese **In-sen / Miyako-bushi** scale across two octaves (D4..C6).
pub const INSEN_FREQS_HZ: [f32; 10] = [
    293.66,  // D4
    311.13,  // Eb4
    392.00,  // G4
    440.00,  // A4
    523.25,  // C5
    587.33,  // D5
    622.25,  // Eb5
    783.99,  // G5
    880.00,  // A5
    1046.50, // C6
];

/// Dawn — Japanese **Akebono** pentatonic scale across two octaves (D4..B5).
pub const AKEBONO_FREQS_HZ: [f32; 10] = [
    293.66, // D4
    329.63, // E4
    349.23, // F4
    440.00, // A4
    493.88, // B4
    587.33, // D5
    659.25, // E5
    698.46, // F5
    880.00, // A5
    987.77, // B5
];

/// Four 8-note melodic motifs cycled continuously past streak 10 so melodies never plateau.
const MOTIFS: [[usize; 8]; 4] = [
    // Wave descent/rise
    [9, 7, 5, 4, 2, 4, 6, 8],
    // Pentatonic call-and-response
    [5, 8, 6, 9, 4, 7, 3, 5],
    // Undulating middle dance
    [6, 4, 7, 5, 8, 6, 3, 7],
    // Rising summit arpeggio
    [2, 4, 5, 7, 4, 6, 8, 9],
];

/// Calm lower 4-note pentatonic ostinato for non-clean passes.
const NON_CLEAN_OSTINATO: [usize; 4] = [0, 2, 1, 3];

/// A single staggered plucked note in a koto phrase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KotoNote {
    pub freq_hz: f32,
    pub delay_s: f64,
    pub gain_scale: f32,
}

/// Up to 3 staggered notes played when passing a gate or entering a new day phase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KotoPhrase {
    notes: [KotoNote; 3],
    len: usize,
}

impl KotoPhrase {
    pub const fn single(freq_hz: f32, gain_scale: f32) -> Self {
        let n = KotoNote {
            freq_hz,
            delay_s: 0.0,
            gain_scale,
        };
        Self {
            notes: [n, n, n],
            len: 1,
        }
    }

    pub const fn pair(a: KotoNote, b: KotoNote) -> Self {
        Self {
            notes: [a, b, b],
            len: 2,
        }
    }

    pub const fn triad(a: KotoNote, b: KotoNote, c: KotoNote) -> Self {
        Self {
            notes: [a, b, c],
            len: 3,
        }
    }

    pub fn as_slice(&self) -> &[KotoNote] {
        &self.notes[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Returns the 10-note pentatonic scale associated with the current day phase.
pub fn scale_for_phase(phase: DayPhase) -> &'static [f32; 10] {
    match phase {
        DayPhase::Day => &YO_FREQS_HZ,
        DayPhase::Sunset => &HIRAJOSHI_FREQS_HZ,
        DayPhase::Night => &INSEN_FREQS_HZ,
        DayPhase::Dawn => &AKEBONO_FREQS_HZ,
    }
}

/// Builds an expressive koto phrase for passing a Torii gate.
///
/// - Clean streaks `1..=10` climb smoothly across scale indices `0..=9`.
/// - Clean streaks `11+` cycle continuously through 4 distinct 8-note motifs so
///   the melody never plateaus.
/// - Every 5th clean gate (`streak > 0 && streak % 5 == 0`) adds a strummed
///   2-3 note grace chord staggered by ~`0.045s`.
/// - Non-clean passes gently vary along a calm lower 4-note ostinato.
pub fn koto_phrase(phase: DayPhase, gates_passed: u32, clean: bool, streak: u32) -> KotoPhrase {
    let scale = scale_for_phase(phase);

    if !clean {
        let idx = NON_CLEAN_OSTINATO[(gates_passed as usize) % NON_CLEAN_OSTINATO.len()];
        return KotoPhrase::single(scale[idx], 0.72);
    }

    let step = streak.saturating_sub(1) as usize;
    let main_idx = if streak <= 10 {
        step.min(scale.len() - 1)
    } else {
        let motif_pos = step - 10;
        let motif_idx = (motif_pos / 8) % MOTIFS.len();
        let note_idx = motif_pos % 8;
        MOTIFS[motif_idx][note_idx]
    };

    if streak > 0 && streak.is_multiple_of(5) {
        let second_idx = if main_idx >= 2 {
            main_idx - 2
        } else {
            main_idx + 2
        };
        let third_idx = if main_idx >= 4 {
            main_idx - 4
        } else if main_idx + 4 < scale.len() {
            main_idx + 4
        } else {
            main_idx.saturating_sub(1)
        };
        let n0 = KotoNote {
            freq_hz: scale[main_idx],
            delay_s: 0.0,
            gain_scale: 1.0,
        };
        let n1 = KotoNote {
            freq_hz: scale[second_idx],
            delay_s: 0.045,
            gain_scale: 0.64,
        };
        if third_idx != main_idx && third_idx != second_idx {
            let n2 = KotoNote {
                freq_hz: scale[third_idx],
                delay_s: 0.090,
                gain_scale: 0.48,
            };
            return KotoPhrase::triad(n0, n1, n2);
        }
        return KotoPhrase::pair(n0, n1);
    }

    KotoPhrase::single(scale[main_idx], 1.0)
}

/// Soft warm 3-note ascending koto chord introducing a new day phase's scale.
pub fn day_phase_chord(phase: DayPhase) -> KotoPhrase {
    let scale = scale_for_phase(phase);
    KotoPhrase::triad(
        KotoNote {
            freq_hz: scale[0],
            delay_s: 0.0,
            gain_scale: 0.62,
        },
        KotoNote {
            freq_hz: scale[2],
            delay_s: 0.085,
            gain_scale: 0.56,
        },
        KotoNote {
            freq_hz: scale[5],
            delay_s: 0.170,
            gain_scale: 0.50,
        },
    )
}

/// Returns `(cutoff_hz, q, gain)` for the filtered noise paper-flap rustle.
///
/// Dry paper (`wetness = 0.0`) sounds crisp around ~2100 Hz.
/// Wet paper (`wetness = 1.0`) sounds noticeably lower and more muffled (~750 Hz).
pub fn flap_filter_params(wetness: f32) -> (f32, f32, f32) {
    let w = if wetness.is_finite() {
        wetness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cutoff_hz = 2100.0 + (750.0 - 2100.0) * w;
    let q = 1.25 + (0.85 - 1.25) * w;
    let gain = 0.16 + (0.11 - 0.16) * w;
    (cutoff_hz, q, gain)
}

/// Returns `(gain, center_freq_hz)` for the continuous band-pass wind bed.
///
/// Gain is strictly `0.0` when `paused` or `muted`.
pub fn wind_bed_params(vx: f32, paused: bool, muted: bool) -> (f32, f32) {
    let speed = if vx.is_finite() { vx.abs() } else { 0.0 };
    let t = ((speed - 1.5) / 9.0).clamp(0.0, 1.0);
    let center_freq_hz = 260.0 + t * 680.0;
    if paused || muted {
        return (0.0, center_freq_hz);
    }
    let gain = 0.018 + t * 0.052;
    (gain, center_freq_hz)
}

/// Parses a persisted mute preference from local storage.
pub fn parse_muted_pref(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn clean_streaks_one_through_ten_climb_each_phase_scale() {
        for phase in [
            DayPhase::Day,
            DayPhase::Sunset,
            DayPhase::Night,
            DayPhase::Dawn,
        ] {
            let scale = scale_for_phase(phase);
            let mut prev = koto_phrase(phase, 1, true, 1).as_slice()[0].freq_hz;
            assert!((prev - scale[0]).abs() < 0.01);

            for streak in 2..=10 {
                let phrase = koto_phrase(phase, streak, true, streak);
                let freq = phrase.as_slice()[0].freq_hz;
                assert!(
                    freq > prev,
                    "phase {phase:?} streak {streak}: expected {freq} > {prev}"
                );
                assert!((freq - scale[(streak - 1) as usize]).abs() < 0.01);
                prev = freq;
            }
        }
    }

    #[test]
    fn streaks_past_ten_cycle_melodic_motifs_and_never_plateau() {
        for phase in [
            DayPhase::Day,
            DayPhase::Sunset,
            DayPhase::Night,
            DayPhase::Dawn,
        ] {
            let seq: Vec<u32> = (11..=35)
                .map(|s| {
                    let f = koto_phrase(phase, s, true, s).as_slice()[0].freq_hz;
                    (f * 100.0).round() as u32
                })
                .collect();

            // Every 8-gate sliding window past gate 15 must contain at least 5 distinct pitches.
            let start = 4; // streak 15
            for w in seq[start..].windows(8) {
                let distinct: HashSet<u32> = w.iter().copied().collect();
                assert!(
                    distinct.len() >= 5,
                    "phase {phase:?} window {w:?} plateaued with only {} distinct pitches",
                    distinct.len()
                );
            }
        }
    }

    #[test]
    fn every_fifth_clean_gate_yields_staggered_multi_note_chord() {
        for streak in [5, 10, 15, 20, 25, 30] {
            let phrase = koto_phrase(DayPhase::Day, streak, true, streak);
            let notes = phrase.as_slice();
            assert!(
                notes.len() >= 2,
                "expected multi-note grace chord at streak {streak}, got {}",
                notes.len()
            );
            assert_eq!(notes[0].delay_s, 0.0);
            assert!((notes[1].delay_s - 0.045).abs() < 1e-6);
            if notes.len() == 3 {
                assert!((notes[2].delay_s - 0.090).abs() < 1e-6);
            }
        }

        // Non-fifth streaks produce a single melody note.
        assert_eq!(koto_phrase(DayPhase::Day, 3, true, 3).len(), 1);
        assert_eq!(koto_phrase(DayPhase::Day, 12, true, 12).len(), 1);
    }

    #[test]
    fn non_clean_passes_vary_calmly_and_phases_have_distinct_scales() {
        let mut prev = koto_phrase(DayPhase::Day, 0, false, 0).as_slice()[0].freq_hz;
        for g in 1..=8 {
            let f = koto_phrase(DayPhase::Day, g, false, 0).as_slice()[0].freq_hz;
            assert_ne!(
                (f * 100.0).round() as u32,
                (prev * 100.0).round() as u32,
                "consecutive non-clean gate {g} should vary gently"
            );
            prev = f;
        }

        let phases = [
            DayPhase::Day,
            DayPhase::Sunset,
            DayPhase::Night,
            DayPhase::Dawn,
        ];
        for (i, &a) in phases.iter().enumerate() {
            for &b in &phases[i + 1..] {
                assert_ne!(
                    scale_for_phase(a),
                    scale_for_phase(b),
                    "scales for {a:?} and {b:?} must be distinct"
                );
            }
        }

        let dawn_chord = day_phase_chord(DayPhase::Dawn);
        assert_eq!(dawn_chord.len(), 3);
        let n = dawn_chord.as_slice();
        assert!((n[0].freq_hz - AKEBONO_FREQS_HZ[0]).abs() < 0.01);
        assert!((n[1].freq_hz - AKEBONO_FREQS_HZ[2]).abs() < 0.01);
        assert!((n[2].freq_hz - AKEBONO_FREQS_HZ[5]).abs() < 0.01);
        assert!(n[0].freq_hz < n[1].freq_hz && n[1].freq_hz < n[2].freq_hz);
        assert!(n[0].delay_s < n[1].delay_s && n[1].delay_s < n[2].delay_s);
    }

    #[test]
    fn flap_filter_darkens_with_wetness() {
        let (dry_cut, dry_q, dry_gain) = flap_filter_params(0.0);
        let (mid_cut, _, _) = flap_filter_params(0.5);
        let (wet_cut, wet_q, wet_gain) = flap_filter_params(1.0);

        assert!((dry_cut - 2100.0).abs() < 1.0);
        assert!((wet_cut - 750.0).abs() < 1.0);
        assert!(dry_cut > mid_cut && mid_cut > wet_cut);
        assert!(dry_q > wet_q);
        assert!(dry_gain > wet_gain);

        // Out-of-range and NaN inputs clamp safely.
        assert_eq!(flap_filter_params(-0.5), flap_filter_params(0.0));
        assert_eq!(flap_filter_params(1.8), flap_filter_params(1.0));
        assert_eq!(flap_filter_params(f32::NAN), flap_filter_params(0.0));
    }

    #[test]
    fn wind_bed_silenced_when_paused_or_muted_and_scales_with_speed() {
        let (slow_gain, slow_freq) = wind_bed_params(2.0, false, false);
        let (cruise_gain, cruise_freq) = wind_bed_params(5.2, false, false);
        let (dive_gain, dive_freq) = wind_bed_params(10.5, false, false);

        assert!(slow_gain > 0.0);
        assert!(dive_gain > cruise_gain && cruise_gain > slow_gain);
        assert!(dive_freq > cruise_freq && cruise_freq > slow_freq);

        let (paused_gain, _) = wind_bed_params(8.0, true, false);
        let (muted_gain, _) = wind_bed_params(8.0, false, true);
        let (both_gain, _) = wind_bed_params(8.0, true, true);
        assert_eq!(paused_gain, 0.0);
        assert_eq!(muted_gain, 0.0);
        assert_eq!(both_gain, 0.0);

        // NaN speed falls back cleanly without panicking.
        let (nan_gain, nan_freq) = wind_bed_params(f32::NAN, false, false);
        assert!(nan_gain.is_finite() && nan_freq.is_finite());
    }

    #[test]
    fn muted_pref_parsing() {
        assert_eq!(parse_muted_pref("true"), Some(true));
        assert_eq!(parse_muted_pref(" 1 "), Some(true));
        assert_eq!(parse_muted_pref("YES"), Some(true));
        assert_eq!(parse_muted_pref("false"), Some(false));
        assert_eq!(parse_muted_pref("0"), Some(false));
        assert_eq!(parse_muted_pref("No"), Some(false));
        assert_eq!(parse_muted_pref("invalid"), None);
    }
}
