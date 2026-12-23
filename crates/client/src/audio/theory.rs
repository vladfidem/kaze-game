//! Pure music theory and parameter mappings for KAZE procedural audio.

/// Japanese Hirajoshi pentatonic scale frequencies across two octaves (D4..Bb5).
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

/// Returns the koto pluck frequency for passing a torii gate.
///
/// Clean passes climb the Hirajoshi scale with `streak`; non-clean passes
/// play the gentle low root (D4).
pub fn koto_frequency_hz(clean: bool, streak: u32) -> f32 {
    if !clean {
        return HIRAJOSHI_FREQS_HZ[0];
    }
    let idx = (streak.saturating_sub(1) as usize).min(HIRAJOSHI_FREQS_HZ.len() - 1);
    HIRAJOSHI_FREQS_HZ[idx]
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

    #[test]
    fn hirajoshi_clean_streak_climbs_and_clamps() {
        let mut prev = koto_frequency_hz(true, 1);
        assert!((prev - 293.66).abs() < 0.01);

        for streak in 2..=10 {
            let freq = koto_frequency_hz(true, streak);
            assert!(
                freq > prev,
                "expected streak {streak} ({freq}) > previous ({prev})"
            );
            prev = freq;
        }

        assert!((prev - 932.33).abs() < 0.01);
        assert!((koto_frequency_hz(true, 25) - 932.33).abs() < 0.01);
    }

    #[test]
    fn non_clean_gate_plays_gentle_low_root() {
        assert!((koto_frequency_hz(false, 0) - 293.66).abs() < 0.01);
        assert!((koto_frequency_hz(false, 7) - 293.66).abs() < 0.01);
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
