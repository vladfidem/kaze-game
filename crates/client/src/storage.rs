use kaze_core::{daily_seed_utc, GameMode, RunStats};
use serde::{Deserialize, Serialize};

pub const PROFILE_STORAGE_KEY: &str = "kaze.profile.v1";
pub const MAX_PLAYER_NAME_CHARS: usize = 20;
const DEFAULT_ENDLESS_SEED: u64 = 42;
#[cfg(not(target_arch = "wasm32"))]
const FALLBACK_UTC_DATE: &str = "2026-01-01";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RouteKind {
    #[default]
    Endless,
    Daily,
}

impl RouteKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Endless => "endless",
            Self::Daily => "daily",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Endless => Self::Daily,
            Self::Daily => Self::Endless,
        }
    }
}

pub fn parse_utc_date(date: &str) -> Option<(u16, u8, u8)> {
    let mut parts = date.trim().split('-');
    let year: u16 = parts.next()?.parse().ok()?;
    let month: u8 = parts.next()?.parse().ok()?;
    let day: u8 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some((year, month, day))
}

pub fn route_seed(route: RouteKind, utc_date: &str, run_counter: u64) -> u64 {
    match route {
        RouteKind::Endless => DEFAULT_ENDLESS_SEED.wrapping_add(run_counter),
        RouteKind::Daily => {
            let (y, m, d) = parse_utc_date(utc_date).unwrap_or((2026, 1, 1));
            daily_seed_utc(y, m, d)
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub fn current_utc_date() -> String {
    let date = js_sys::Date::new_0();
    let year = date.get_utc_full_year();
    let month = date.get_utc_month() + 1;
    let day = date.get_utc_date();
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(not(target_arch = "wasm32"))]
pub fn current_utc_date() -> String {
    FALLBACK_UTC_DATE.to_string()
}

/// Sanitizes a player display name: strips control characters, collapses whitespace,
/// trims ends, and caps at 20 Unicode scalar values (preserving Ukrainian and Latin).
pub fn sanitize_player_name(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_PLAYER_NAME_CHARS * 4));
    let mut char_count = 0usize;
    let mut pending_space = false;

    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if char_count + 1 >= MAX_PLAYER_NAME_CHARS {
                break;
            }
            out.push(' ');
            char_count += 1;
            pending_space = false;
        }
        if char_count >= MAX_PLAYER_NAME_CHARS {
            break;
        }
        out.push(ch);
        char_count += 1;
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerProfile {
    pub name: Option<String>,
    pub all_time_best: u32,
    pub daily_best: u32,
    pub daily_date: String,
    pub total_distance: f32,
    pub best_streak: u32,
    pub total_lanterns_brushed: u32,
    pub max_speed: f32,
    pub total_runs: u32,
    pub zen_distance: f32,
    pub zen_gates: u32,
    pub zen_ticks: u64,
    pub name_prompt_dismissed: bool,
}

impl Default for PlayerProfile {
    fn default() -> Self {
        Self {
            name: None,
            all_time_best: 0,
            daily_best: 0,
            daily_date: String::new(),
            total_distance: 0.0,
            best_streak: 0,
            total_lanterns_brushed: 0,
            max_speed: 0.0,
            total_runs: 0,
            zen_distance: 0.0,
            zen_gates: 0,
            zen_ticks: 0,
            name_prompt_dismissed: false,
        }
    }
}

impl PlayerProfile {
    pub fn from_json_str(raw: &str) -> Self {
        let mut profile: Self = serde_json::from_str(raw).unwrap_or_default();
        profile.name = profile.name.as_deref().and_then(sanitize_player_name);
        if !profile.total_distance.is_finite() || profile.total_distance < 0.0 {
            profile.total_distance = 0.0;
        }
        if !profile.max_speed.is_finite() || profile.max_speed < 0.0 {
            profile.max_speed = 0.0;
        }
        if !profile.zen_distance.is_finite() || profile.zen_distance < 0.0 {
            profile.zen_distance = 0.0;
        }
        profile
    }

    pub fn to_json_string(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn rollover_daily(&mut self, today_utc: &str) {
        if self.daily_date != today_utc {
            self.daily_date = today_utc.to_string();
            self.daily_best = 0;
        }
    }

    pub fn active_best_for_date(&self, route: RouteKind, today_utc: &str) -> u32 {
        match route {
            RouteKind::Endless => self.all_time_best,
            RouteKind::Daily => {
                if self.daily_date == today_utc {
                    self.daily_best
                } else {
                    0
                }
            }
        }
    }

    pub fn set_name(&mut self, raw: &str) -> Option<String> {
        let clean = sanitize_player_name(raw)?;
        self.name = Some(clean.clone());
        self.name_prompt_dismissed = false;
        Some(clean)
    }

    pub fn dismiss_name_prompt(&mut self) {
        self.name_prompt_dismissed = true;
    }

    pub fn record_run(
        &mut self,
        mode: GameMode,
        is_daily: bool,
        today_utc: &str,
        stats: &RunStats,
        score: u32,
    ) {
        self.rollover_daily(today_utc);
        self.total_runs = self.total_runs.saturating_add(1);

        let dist = if stats.distance.is_finite() && stats.distance > 0.0 {
            stats.distance
        } else {
            0.0
        };
        let speed = if stats.max_speed.is_finite() && stats.max_speed > 0.0 {
            stats.max_speed
        } else {
            0.0
        };

        self.total_distance += dist;
        if speed > self.max_speed {
            self.max_speed = speed;
        }
        if stats.best_streak > self.best_streak {
            self.best_streak = stats.best_streak;
        }
        self.total_lanterns_brushed = self
            .total_lanterns_brushed
            .saturating_add(stats.lanterns_brushed);

        match mode {
            GameMode::Classic => {
                if score > self.all_time_best {
                    self.all_time_best = score;
                }
                if is_daily && score > self.daily_best {
                    self.daily_best = score;
                }
            }
            GameMode::Zen => {
                self.zen_distance += dist;
                self.zen_gates = self.zen_gates.saturating_add(stats.gates_passed);
            }
        }
    }

    pub fn record_zen_ticks(&mut self, ticks: u64) {
        self.zen_ticks = self.zen_ticks.saturating_add(ticks);
    }

    /// True only when unnamed in `Classic` after passing at least 3 gates (never before first flight).
    pub fn should_prompt_name(&self, mode: GameMode, gates_passed: u32) -> bool {
        self.name.is_none()
            && !self.name_prompt_dismissed
            && mode == GameMode::Classic
            && gates_passed >= 3
    }
}

#[cfg(target_arch = "wasm32")]
pub fn load_profile() -> PlayerProfile {
    let Some(window) = web_sys::window() else {
        return PlayerProfile::default();
    };
    let Ok(Some(storage)) = window.local_storage() else {
        return PlayerProfile::default();
    };
    let Ok(Some(raw)) = storage.get_item(PROFILE_STORAGE_KEY) else {
        return PlayerProfile::default();
    };
    PlayerProfile::from_json_str(&raw)
}

#[cfg(target_arch = "wasm32")]
pub fn save_profile(profile: &PlayerProfile) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Ok(Some(storage)) = window.local_storage() else {
        return;
    };
    let _ = storage.set_item(PROFILE_STORAGE_KEY, &profile.to_json_string());
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_profile() -> PlayerProfile {
    PlayerProfile::default()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn save_profile(_profile: &PlayerProfile) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_player_name_handles_ukrainian_latin_whitespace_control_and_length() {
        assert_eq!(sanitize_player_name("   "), None);
        assert_eq!(sanitize_player_name("\n\t\u{0007}"), None);
        assert_eq!(
            sanitize_player_name("  Олена  \t  Кравченко  "),
            Some("Олена Кравченко".to_string())
        );
        assert_eq!(
            sanitize_player_name("Kaze\u{0000}Flyer\n"),
            Some("KazeFlyer".to_string())
        );

        let long_uk = "ОлександраКиївськаЖуравлик";
        let sanitized = sanitize_player_name(long_uk).expect("non-empty name");
        assert_eq!(sanitized.chars().count(), MAX_PLAYER_NAME_CHARS);
        assert_eq!(sanitized, "ОлександраКиївськаЖу");

        // Never leave a trailing space when capped right between words.
        assert_eq!(
            sanitize_player_name("1234567890123456789 word"),
            Some("1234567890123456789".to_string())
        );
    }

    #[test]
    fn profile_json_roundtrip_and_corrupt_recovery() {
        let mut profile = PlayerProfile {
            name: Some("Олена".to_string()),
            all_time_best: 28,
            daily_best: 14,
            daily_date: "2026-12-23".to_string(),
            total_distance: 412.5,
            best_streak: 9,
            total_lanterns_brushed: 7,
            max_speed: 9.4,
            total_runs: 5,
            zen_distance: 120.0,
            zen_gates: 11,
            zen_ticks: 4800,
            name_prompt_dismissed: false,
        };
        let encoded = profile.to_json_string();
        let decoded = PlayerProfile::from_json_str(&encoded);
        assert_eq!(decoded, profile);

        assert_eq!(
            PlayerProfile::from_json_str("{not valid json"),
            PlayerProfile::default()
        );
        assert_eq!(PlayerProfile::from_json_str(""), PlayerProfile::default());

        // Control chars / oversized names in tampered storage are sanitized on load.
        let dirty = r#"{"name":"  Іван\u0007   Петренко  ","all_time_best":10}"#;
        let recovered = PlayerProfile::from_json_str(dirty);
        assert_eq!(recovered.name.as_deref(), Some("Іван Петренко"));
        assert_eq!(recovered.all_time_best, 10);

        profile.rollover_daily("2026-12-24");
        assert_eq!(profile.daily_date, "2026-12-24");
        assert_eq!(profile.daily_best, 0);
        assert_eq!(profile.all_time_best, 28);
    }

    #[test]
    fn record_run_updates_classic_daily_endless_zen_and_rollover() {
        let mut profile = PlayerProfile::default();
        let stats1 = RunStats {
            gates_passed: 8,
            clean_passes: 5,
            current_streak: 3,
            best_streak: 4,
            lanterns_brushed: 2,
            max_speed: 8.2,
            distance: 96.5,
        };
        profile.record_run(GameMode::Classic, true, "2026-12-23", &stats1, 8);
        assert_eq!(profile.all_time_best, 8);
        assert_eq!(profile.daily_best, 8);
        assert_eq!(profile.daily_date, "2026-12-23");
        assert_eq!(profile.total_runs, 1);
        assert_eq!(profile.best_streak, 4);
        assert_eq!(profile.total_lanterns_brushed, 2);
        assert!((profile.max_speed - 8.2).abs() < 1e-5);
        assert!((profile.total_distance - 96.5).abs() < 1e-5);

        // Next UTC day resets daily_best while preserving all_time_best.
        let stats2 = RunStats {
            gates_passed: 5,
            best_streak: 2,
            lanterns_brushed: 1,
            max_speed: 9.1,
            distance: 50.0,
            ..RunStats::default()
        };
        profile.record_run(GameMode::Classic, true, "2026-12-24", &stats2, 5);
        assert_eq!(profile.all_time_best, 8);
        assert_eq!(profile.daily_best, 5);
        assert_eq!(profile.daily_date, "2026-12-24");
        assert_eq!(profile.total_runs, 2);
        assert_eq!(profile.best_streak, 4);
        assert_eq!(profile.total_lanterns_brushed, 3);
        assert!((profile.max_speed - 9.1).abs() < 1e-5);

        // Zen updates zen stats without overwriting Classic best scores.
        let zen_stats = RunStats {
            gates_passed: 12,
            distance: 140.0,
            max_speed: 7.0,
            ..RunStats::default()
        };
        profile.record_run(GameMode::Zen, false, "2026-12-24", &zen_stats, 12);
        profile.record_zen_ticks(600);
        assert_eq!(profile.all_time_best, 8);
        assert_eq!(profile.daily_best, 5);
        assert_eq!(profile.zen_gates, 12);
        assert!((profile.zen_distance - 140.0).abs() < 1e-5);
        assert_eq!(profile.zen_ticks, 600);
    }

    #[test]
    fn should_prompt_name_only_in_classic_after_three_gates_when_unnamed() {
        let mut profile = PlayerProfile::default();
        assert!(!profile.should_prompt_name(GameMode::Classic, 0));
        assert!(!profile.should_prompt_name(GameMode::Classic, 2));
        assert!(profile.should_prompt_name(GameMode::Classic, 3));
        assert!(profile.should_prompt_name(GameMode::Classic, 10));
        assert!(!profile.should_prompt_name(GameMode::Zen, 10));

        profile.dismiss_name_prompt();
        assert!(!profile.should_prompt_name(GameMode::Classic, 5));

        profile.set_name("Олена");
        assert!(!profile.should_prompt_name(GameMode::Classic, 5));
    }

    #[test]
    fn parse_utc_date_and_daily_seed_are_deterministic() {
        assert_eq!(parse_utc_date("2026-12-23"), Some((2026, 12, 23)));
        assert_eq!(parse_utc_date("2026-13-01"), None);
        assert_eq!(parse_utc_date("invalid"), None);

        let a = route_seed(RouteKind::Daily, "2026-12-23", 0);
        let b = route_seed(RouteKind::Daily, "2026-12-23", 99);
        let c = route_seed(RouteKind::Daily, "2026-12-24", 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
