use kaze_core::{GameMode, WorldSnapshot, CEILING_Y};
use serde::{Deserialize, Serialize};

use crate::renderer::effects::CameraRig;
use crate::storage::{PlayerProfile, RouteKind};

pub const EMA_Z: f32 = 1.28;
pub const MAX_REPLAY_B64_CHARS: usize = 16_384;
const MAX_RIVAL_EMA_MARKERS: usize = 3;

/// Shared horizontal sway offset keeping the 3D *ema* plaque and projected label in lockstep.
pub fn ema_sway_x(time_s: f32, gate_index: u32) -> f32 {
    (time_s * 1.35 + gate_index as f32 * 0.9).sin() * 0.06 * 0.45
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeaderboardTab {
    #[default]
    Daily,
    AllTime,
}

impl LeaderboardTab {
    pub const fn as_query_mode(self) -> &'static str {
        match self {
            Self::Daily => "daily",
            Self::AllTime => "all",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    pub player_name: String,
    pub score: u32,
    #[serde(default)]
    pub clean_gates: u32,
    #[serde(default)]
    pub best_streak: u32,
    #[serde(default)]
    pub route_date: Option<String>,
    #[serde(default)]
    pub is_self: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunSubmission {
    pub mode: String,
    pub player_name: String,
    pub route_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route_date: Option<String>,
    pub seed: String,
    pub score: u32,
    pub clean_gates: u32,
    pub best_streak: u32,
    pub distance: f32,
    pub max_speed: f32,
    pub elapsed_ticks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_b64: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmaMarker {
    pub gate_index: u32,
    pub world_x: f32,
    pub world_y: f32,
    pub label: String,
    pub is_personal_best: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedEma {
    pub gate_index: u32,
    pub left_pct: f32,
    pub top_pct: f32,
    pub label: String,
    pub is_personal_best: bool,
}

/// Encodes bytes using standard RFC 4648 Base64 with `=` padding.
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);

        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

pub fn format_ema_label(name: &str, score: u32) -> String {
    format!("{name} • {score}")
}

/// Builds calm local personal-best entries when offline or unconfigured.
pub fn fallback_entries(
    profile: &PlayerProfile,
    tab: LeaderboardTab,
    today_utc: &str,
    self_fallback_name: &str,
) -> Vec<LeaderboardEntry> {
    let score = match tab {
        LeaderboardTab::Daily => {
            if profile.daily_date == today_utc {
                profile.daily_best
            } else {
                0
            }
        }
        LeaderboardTab::AllTime => profile.all_time_best,
    };
    if score == 0 {
        return Vec::new();
    }
    let display_name = profile
        .name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(self_fallback_name)
        .to_string();
    vec![LeaderboardEntry {
        player_name: display_name,
        score,
        clean_gates: 0,
        best_streak: profile.best_streak,
        route_date: if tab == LeaderboardTab::Daily {
            Some(today_utc.to_string())
        } else {
            None
        },
        is_self: true,
    }]
}

/// Computes visible 3D wooden *ema* markers aligned with real Torii gates in `snapshot.gates`.
pub fn compute_ema_markers(
    snapshot: &WorldSnapshot,
    profile: &PlayerProfile,
    route: RouteKind,
    today_utc: &str,
    remote_entries: &[LeaderboardEntry],
    self_fallback_name: &str,
) -> Vec<EmaMarker> {
    if snapshot.mode != GameMode::Classic || snapshot.gates.is_empty() {
        return Vec::new();
    }

    let passed_in_window = snapshot.gates.iter().filter(|g| g.passed).count() as u32;
    let base_index = snapshot.stats.gates_passed.saturating_sub(passed_in_window);

    let mut targets: Vec<(u32, String, bool)> = Vec::with_capacity(1 + MAX_RIVAL_EMA_MARKERS);

    let pb_score = profile.active_best_for_date(route, today_utc);
    if pb_score > 0 {
        let pb_name = profile
            .name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(self_fallback_name);
        targets.push((pb_score, format_ema_label(pb_name, pb_score), true));
    }

    let mut rivals_added = 0usize;
    for entry in remote_entries {
        if rivals_added >= MAX_RIVAL_EMA_MARKERS {
            break;
        }
        if entry.is_self || entry.score == 0 {
            continue;
        }
        if targets.iter().any(|(idx, _, _)| *idx == entry.score) {
            continue;
        }
        targets.push((
            entry.score,
            format_ema_label(&entry.player_name, entry.score),
            false,
        ));
        rivals_added += 1;
    }

    let mut markers = Vec::new();
    for (local_idx, gate) in snapshot.gates.iter().enumerate() {
        let gate_index = base_index.saturating_add(local_idx as u32 + 1);
        if let Some((_, label, is_pb)) = targets.iter().find(|(idx, _, _)| *idx == gate_index) {
            let world_y = (gate.gap_center_y + gate.gap_half_height + 0.65).min(CEILING_Y - 0.55);
            markers.push(EmaMarker {
                gate_index,
                world_x: gate.x,
                world_y,
                label: label.clone(),
                is_personal_best: *is_pb,
            });
        }
    }
    markers
}

/// Projects active 3D *ema* plaques into percentage viewport coordinates for crisp DOM labels.
pub fn project_ema_markers(
    markers: &[EmaMarker],
    rig: &CameraRig,
    time_s: f32,
) -> Vec<ProjectedEma> {
    let mut out = Vec::with_capacity(markers.len());
    for marker in markers {
        let ndc = rig
            .view_proj
            .transform_point(crate::meshes::math::Vec3::new(
                marker.world_x + ema_sway_x(time_s, marker.gate_index),
                marker.world_y,
                EMA_Z + 0.035,
            ));
        if !ndc.x.is_finite() || !ndc.y.is_finite() || !ndc.z.is_finite() {
            continue;
        }
        if !(-1.05..=1.05).contains(&ndc.x)
            || !(-1.05..=1.05).contains(&ndc.y)
            || !(0.0..=1.0).contains(&ndc.z)
        {
            continue;
        }
        out.push(ProjectedEma {
            gate_index: marker.gate_index,
            left_pct: (ndc.x * 0.5 + 0.5) * 100.0,
            top_pct: (1.0 - (ndc.y * 0.5 + 0.5)) * 100.0,
            label: marker.label.clone(),
            is_personal_best: marker.is_personal_best,
        });
    }
    out
}

pub fn normalize_api_base(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        None
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Some(trimmed.to_string())
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub enum FetchOutcome {
    Entries {
        tab: LeaderboardTab,
        entries: Vec<LeaderboardEntry>,
    },
    Offline,
    RunSubmitted {
        route_type: String,
    },
}

#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Deserialize)]
struct LeaderboardResponse {
    #[serde(default)]
    entries: Vec<LeaderboardEntry>,
}

#[cfg(target_arch = "wasm32")]
fn read_configured_api_url() -> Option<String> {
    use wasm_bindgen::JsCast;
    let win = web_sys::window()?;
    if let Ok(val) = js_sys::Reflect::get(&win, &"__KAZE_API_URL__".into()) {
        if let Some(s) = val.as_string() {
            if let Some(url) = normalize_api_base(&s) {
                return Some(url);
            }
        }
    }
    let doc = win.document()?;
    let meta = doc
        .query_selector("meta[name=\"kaze-api-url\"]")
        .ok()??
        .dyn_into::<web_sys::HtmlMetaElement>()
        .ok()?;
    normalize_api_base(&meta.content())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_configured_api_url() -> Option<String> {
    None
}

pub struct LeaderboardState {
    pub tab: LeaderboardTab,
    pub api_base_url: Option<String>,
    pub offline: bool,
    pub loading: bool,
    pub daily_entries: Vec<LeaderboardEntry>,
    pub all_time_entries: Vec<LeaderboardEntry>,
    #[cfg(target_arch = "wasm32")]
    outcomes: std::rc::Rc<std::cell::RefCell<Vec<FetchOutcome>>>,
}

impl Default for LeaderboardState {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaderboardState {
    pub fn new() -> Self {
        let api_base_url = read_configured_api_url();
        let offline = api_base_url.is_none();
        Self {
            tab: LeaderboardTab::Daily,
            api_base_url,
            offline,
            loading: false,
            daily_entries: Vec::new(),
            all_time_entries: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            outcomes: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
        }
    }

    pub fn set_tab(&mut self, tab: LeaderboardTab) {
        self.tab = tab;
    }

    pub fn active_remote_entries(&self) -> &[LeaderboardEntry] {
        match self.tab {
            LeaderboardTab::Daily => &self.daily_entries,
            LeaderboardTab::AllTime => &self.all_time_entries,
        }
    }

    pub fn entries_for_route(&self, route: RouteKind) -> &[LeaderboardEntry] {
        match route {
            RouteKind::Daily => &self.daily_entries,
            RouteKind::Endless => &self.all_time_entries,
        }
    }

    pub fn display_entries(
        &self,
        profile: &PlayerProfile,
        today_utc: &str,
        self_fallback_name: &str,
    ) -> Vec<LeaderboardEntry> {
        let remote = self.active_remote_entries();
        if !self.offline && !remote.is_empty() {
            return remote
                .iter()
                .cloned()
                .map(|mut e| {
                    if let Some(name) = profile.name.as_deref() {
                        if e.player_name == name {
                            e.is_self = true;
                        }
                    }
                    e
                })
                .collect();
        }
        fallback_entries(profile, self.tab, today_utc, self_fallback_name)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn poll_outcomes(&mut self, today_utc: &str) {
        let batch: Vec<FetchOutcome> = self.outcomes.borrow_mut().drain(..).collect();
        for outcome in batch {
            match outcome {
                FetchOutcome::Entries { tab, entries } => {
                    self.offline = false;
                    self.loading = false;
                    match tab {
                        LeaderboardTab::Daily => self.daily_entries = entries,
                        LeaderboardTab::AllTime => self.all_time_entries = entries,
                    }
                }
                FetchOutcome::Offline => {
                    self.offline = true;
                    self.loading = false;
                }
                FetchOutcome::RunSubmitted { route_type } => {
                    let tab = if route_type == "daily" {
                        LeaderboardTab::Daily
                    } else {
                        LeaderboardTab::AllTime
                    };
                    self.request_refresh(tab, today_utc);
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn poll_outcomes(&mut self, _today_utc: &str) {}

    #[cfg(target_arch = "wasm32")]
    pub fn request_refresh(&mut self, tab: LeaderboardTab, today_utc: &str) {
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;

        let Some(base) = self.api_base_url.clone() else {
            self.offline = true;
            self.loading = false;
            return;
        };
        let Some(win) = web_sys::window() else {
            self.offline = true;
            return;
        };

        self.loading = true;
        let mode = tab.as_query_mode();
        let url = format!("{base}/leaderboard?mode={mode}&date={today_utc}");
        let outcomes = self.outcomes.clone();

        wasm_bindgen_futures::spawn_local(async move {
            let result = async {
                let opts = web_sys::RequestInit::new();
                opts.set_method("GET");
                opts.set_mode(web_sys::RequestMode::Cors);
                let req = web_sys::Request::new_with_str_and_init(&url, &opts).ok()?;
                let resp_val = JsFuture::from(win.fetch_with_request(&req)).await.ok()?;
                let resp: web_sys::Response = resp_val.dyn_into().ok()?;
                if !resp.ok() {
                    return None;
                }
                let text_val = JsFuture::from(resp.text().ok()?).await.ok()?;
                let text = text_val.as_string()?;
                let parsed: LeaderboardResponse = serde_json::from_str(&text).ok()?;
                Some(parsed.entries)
            }
            .await;

            match result {
                Some(entries) => outcomes
                    .borrow_mut()
                    .push(FetchOutcome::Entries { tab, entries }),
                None => outcomes.borrow_mut().push(FetchOutcome::Offline),
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn request_refresh(&mut self, _tab: LeaderboardTab, _today_utc: &str) {
        self.offline = true;
        self.loading = false;
    }

    #[cfg(target_arch = "wasm32")]
    pub fn submit_run(&mut self, submission: RunSubmission) {
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;

        let Some(base) = self.api_base_url.clone() else {
            return;
        };
        if submission
            .replay_b64
            .as_deref()
            .is_some_and(|r| r.len() > MAX_REPLAY_B64_CHARS)
        {
            return;
        }
        let Some(win) = web_sys::window() else {
            return;
        };
        let Ok(body_json) = serde_json::to_string(&submission) else {
            return;
        };

        let url = format!("{base}/runs");
        let route_type = submission.route_type.clone();
        let outcomes = self.outcomes.clone();

        wasm_bindgen_futures::spawn_local(async move {
            let ok = async {
                let headers = web_sys::Headers::new().ok()?;
                headers.set("Content-Type", "application/json").ok()?;
                let opts = web_sys::RequestInit::new();
                opts.set_method("POST");
                opts.set_mode(web_sys::RequestMode::Cors);
                opts.set_headers(&headers);
                opts.set_body(&body_json.into());
                let req = web_sys::Request::new_with_str_and_init(&url, &opts).ok()?;
                let resp_val = JsFuture::from(win.fetch_with_request(&req)).await.ok()?;
                let resp: web_sys::Response = resp_val.dyn_into().ok()?;
                if resp.ok() {
                    Some(())
                } else {
                    None
                }
            }
            .await;

            match ok {
                Some(()) => outcomes
                    .borrow_mut()
                    .push(FetchOutcome::RunSubmitted { route_type }),
                None => outcomes.borrow_mut().push(FetchOutcome::Offline),
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_run(&mut self, _submission: RunSubmission) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_core::Simulation;

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64(b"KZRP\x01"), "S1pSUAE=");
    }

    #[test]
    fn ema_markers_match_visible_gates_and_format_ukrainian_labels() {
        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        assert!(!snap.gates.is_empty());

        let mut profile = PlayerProfile::default();
        profile.set_name("Олена");
        profile.all_time_best = 1;

        let rivals = vec![
            LeaderboardEntry {
                player_name: "Taro".to_string(),
                score: 2,
                clean_gates: 1,
                best_streak: 1,
                route_date: None,
                is_self: false,
            },
            LeaderboardEntry {
                player_name: "Олена".to_string(),
                score: 1,
                clean_gates: 1,
                best_streak: 1,
                route_date: None,
                is_self: true,
            },
        ];

        let markers = compute_ema_markers(
            &snap,
            &profile,
            RouteKind::Endless,
            "2026-12-23",
            &rivals,
            "Your best",
        );
        assert!(markers
            .iter()
            .any(|m| m.gate_index == 1 && m.label == "Олена • 1" && m.is_personal_best));
        assert!(markers
            .iter()
            .any(|m| m.gate_index == 2 && m.label == "Taro • 2" && !m.is_personal_best));

        let mut zen_snap = snap.clone();
        zen_snap.mode = GameMode::Zen;
        assert!(compute_ema_markers(
            &zen_snap,
            &profile,
            RouteKind::Endless,
            "2026-12-23",
            &rivals,
            "Your best"
        )
        .is_empty());
    }

    #[test]
    fn fallback_entries_respect_daily_date_and_all_time_best() {
        let mut profile = PlayerProfile {
            name: Some("Олена".to_string()),
            all_time_best: 28,
            daily_best: 12,
            daily_date: "2026-12-23".to_string(),
            best_streak: 6,
            ..PlayerProfile::default()
        };

        let daily_today = fallback_entries(&profile, LeaderboardTab::Daily, "2026-12-23", "You");
        assert_eq!(daily_today.len(), 1);
        assert_eq!(daily_today[0].player_name, "Олена");
        assert_eq!(daily_today[0].score, 12);
        assert!(daily_today[0].is_self);

        let daily_next = fallback_entries(&profile, LeaderboardTab::Daily, "2026-12-24", "You");
        assert!(daily_next.is_empty());

        profile.name = None;
        let all_time = fallback_entries(&profile, LeaderboardTab::AllTime, "2026-12-24", "Твій");
        assert_eq!(all_time.len(), 1);
        assert_eq!(all_time[0].player_name, "Твій");
        assert_eq!(all_time[0].score, 28);
    }

    #[test]
    fn normalize_api_base_rejects_empty_and_non_http() {
        assert_eq!(normalize_api_base(""), None);
        assert_eq!(normalize_api_base("   "), None);
        assert_eq!(normalize_api_base("ftp://example.com"), None);
        assert_eq!(
            normalize_api_base("https://kaze.example.workers.dev/"),
            Some("https://kaze.example.workers.dev".to_string())
        );
    }

    #[test]
    fn leaderboard_response_deserializes_cleanly() {
        let raw = r#"{"entries":[{"player_name":"Олена","score":28,"clean_gates":20,"best_streak":9,"route_date":"2026-12-23"}]}"#;
        let parsed: LeaderboardResponse = serde_json::from_str(raw).expect("valid JSON");
        assert_eq!(parsed.entries.len(), 1);
        assert_eq!(parsed.entries[0].player_name, "Олена");
        assert_eq!(parsed.entries[0].score, 28);
    }

    #[test]
    fn ema_sits_in_foreground_and_projection_centers_and_tracks_sway() {
        const { assert!(EMA_Z > 1.0) };

        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = crate::renderer::effects::VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(1280, 720);

        let marker = EmaMarker {
            gate_index: 3,
            world_x: snap.crane.x + 5.0,
            world_y: 6.2,
            label: "Олена • 28".to_string(),
            is_personal_best: true,
        };

        for t in [0.0_f32, 1.16_f32, 3.49_f32] {
            let expected_ndc = rig
                .view_proj
                .transform_point(crate::meshes::math::Vec3::new(
                    marker.world_x + ema_sway_x(t, marker.gate_index),
                    marker.world_y,
                    EMA_Z + 0.035,
                ));
            let expected_left = (expected_ndc.x * 0.5 + 0.5) * 100.0;
            let expected_top = (1.0 - (expected_ndc.y * 0.5 + 0.5)) * 100.0;

            let projected = project_ema_markers(std::slice::from_ref(&marker), &rig, t);
            assert_eq!(projected.len(), 1);
            assert!((projected[0].left_pct - expected_left).abs() < 1e-4);
            assert!((projected[0].top_pct - expected_top).abs() < 1e-4);
        }

        let p0 = project_ema_markers(std::slice::from_ref(&marker), &rig, 0.0);
        let p1 = project_ema_markers(std::slice::from_ref(&marker), &rig, 1.16);
        assert!(
            (p0[0].left_pct - p1[0].left_pct).abs() > 1e-3,
            "projected ema label must sway horizontally with ema_sway_x"
        );
    }
}
