use kaze_core::WorldSnapshot;

use crate::i18n::Locale;
use crate::leaderboard::{LeaderboardEntry, LeaderboardTab, ProjectedEma};
use crate::storage::{PlayerProfile, RouteKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiCommand {
    ToggleMode,
    ToggleRoute,
    ToggleLocale,
    ToggleMute,
    TogglePause,
    OpenLeaderboard,
    CloseLeaderboard,
    SelectLeaderboardTab(LeaderboardTab),
    SavePlayerName(String),
    DismissNamePrompt,
    Restart,
    RestartIfInactive,
    FlapPress,
    FlapRelease,
    VisibilityHidden,
}

#[derive(Debug, Clone)]
pub struct HudState<'a> {
    pub snapshot: &'a WorldSnapshot,
    pub locale: Locale,
    pub route: RouteKind,
    pub today_utc: &'a str,
    pub profile: &'a PlayerProfile,
    pub paused: bool,
    pub muted: bool,
    pub audio_unlocked: bool,
    pub reduced_motion: bool,
    pub leaderboard_open: bool,
    pub leaderboard_tab: LeaderboardTab,
    pub leaderboard_offline: bool,
    pub leaderboard_entries: &'a [LeaderboardEntry],
    pub ema_count: usize,
    pub projected_ema: &'a [ProjectedEma],
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use kaze_core::GameMode;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::JsCast;
    use web_sys::{
        Document, Element, Event, HtmlButtonElement, HtmlElement, HtmlInputElement,
        HtmlTextAreaElement, KeyboardEvent,
    };

    use super::*;
    use crate::i18n::save_locale;

    fn set_attr(el: &Element, name: &str, value: &str) {
        if el.get_attribute(name).as_deref() != Some(value) {
            let _ = el.set_attribute(name, value);
        }
    }

    fn set_text(el: &Element, text: &str) {
        if el.text_content().as_deref() != Some(text) {
            el.set_text_content(Some(text));
        }
    }

    fn set_hidden(el: &Element, hidden: bool) {
        if let Some(html) = el.dyn_ref::<HtmlElement>() {
            html.set_hidden(hidden);
        }
    }

    fn is_text_input_target(kev: &KeyboardEvent) -> bool {
        let Some(target) = kev.target() else {
            return false;
        };
        target.dyn_ref::<HtmlInputElement>().is_some()
            || target.dyn_ref::<HtmlTextAreaElement>().is_some()
    }

    fn wire_stop_propagation(el: &Element, closures: &mut Vec<Closure<dyn FnMut(Event)>>) {
        for event_name in ["pointerdown", "mousedown", "touchstart"] {
            let stop_cb = Closure::wrap(Box::new(|ev: Event| {
                ev.stop_propagation();
            }) as Box<dyn FnMut(Event)>);
            let _ =
                el.add_event_listener_with_callback(event_name, stop_cb.as_ref().unchecked_ref());
            closures.push(stop_cb);
        }
    }

    fn wire_button_stop_and_emit(
        button: &Element,
        commands: &Rc<RefCell<Vec<UiCommand>>>,
        cmd: UiCommand,
        closures: &mut Vec<Closure<dyn FnMut(Event)>>,
    ) {
        wire_stop_propagation(button, closures);

        let queue = commands.clone();
        let button_el = button.clone();
        let click_cb = Closure::wrap(Box::new(move |ev: Event| {
            ev.stop_propagation();
            queue.borrow_mut().push(cmd.clone());
            if let Some(html) = button_el.dyn_ref::<HtmlElement>() {
                let _ = html.blur();
            }
        }) as Box<dyn FnMut(Event)>);
        let _ = button.add_event_listener_with_callback("click", click_cb.as_ref().unchecked_ref());
        closures.push(click_cb);
    }

    fn wire_name_save(
        input_el: &Element,
        button_el: &Element,
        commands: &Rc<RefCell<Vec<UiCommand>>>,
        closures: &mut Vec<Closure<dyn FnMut(Event)>>,
    ) {
        wire_stop_propagation(input_el, closures);
        wire_stop_propagation(button_el, closures);

        let queue = commands.clone();
        let inp = input_el.clone();
        let btn = button_el.clone();
        let click_cb = Closure::wrap(Box::new(move |ev: Event| {
            ev.stop_propagation();
            if let Some(input) = inp.dyn_ref::<HtmlInputElement>() {
                let val = input.value();
                queue.borrow_mut().push(UiCommand::SavePlayerName(val));
                let _ = input.blur();
            }
            if let Some(html) = btn.dyn_ref::<HtmlElement>() {
                let _ = html.blur();
            }
        }) as Box<dyn FnMut(Event)>);
        let _ =
            button_el.add_event_listener_with_callback("click", click_cb.as_ref().unchecked_ref());
        closures.push(click_cb);

        let key_queue = commands.clone();
        let key_inp = input_el.clone();
        let enter_cb = Closure::wrap(Box::new(move |ev: Event| {
            let Some(kev) = ev.dyn_ref::<KeyboardEvent>() else {
                return;
            };
            ev.stop_propagation();
            if kev.code() == "Enter" {
                kev.prevent_default();
                if let Some(input) = key_inp.dyn_ref::<HtmlInputElement>() {
                    let val = input.value();
                    key_queue.borrow_mut().push(UiCommand::SavePlayerName(val));
                    let _ = input.blur();
                }
            }
        }) as Box<dyn FnMut(Event)>);
        let _ =
            input_el.add_event_listener_with_callback("keydown", enter_cb.as_ref().unchecked_ref());
        closures.push(enter_cb);
    }

    fn el(doc: &Document, id: &str) -> Option<Element> {
        doc.get_element_by_id(id)
    }

    pub struct HudHandle {
        doc: Document,
        root: Element,
        ema_layer: Element,
        score_el: Element,
        streak_wrap: Element,
        streak_label_el: Element,
        streak_val_el: Element,
        speed_label_el: Element,
        speed_val_el: Element,
        speed_fill_el: Element,
        distance_label_el: Element,
        distance_val_el: Element,
        wetness_wrap: Element,
        wetness_label_el: Element,
        wetness_fill_el: Element,
        route_btn: Element,
        mode_btn: Element,
        leaderboard_btn: Element,
        lang_btn: Element,
        mute_btn: Element,
        pause_btn: Element,
        pause_overlay: Element,
        pause_title_el: Element,
        pause_settings_title_el: Element,
        resume_btn: Element,
        pause_restart_btn: Element,
        crash_overlay: Element,
        crash_title_el: Element,
        crash_gates_label_el: Element,
        crash_gates_val_el: Element,
        crash_streak_label_el: Element,
        crash_streak_val_el: Element,
        crash_name_prompt: Element,
        crash_name_label: Element,
        crash_name_input: Element,
        crash_save_name_btn: Element,
        crash_skip_name_btn: Element,
        crash_restart_btn: Element,
        crash_leaderboard_btn: Element,
        lb_overlay: Element,
        lb_title_el: Element,
        lb_close_btn: Element,
        lb_tab_daily_btn: Element,
        lb_tab_all_btn: Element,
        lb_offline_notice: Element,
        lb_list: Element,
        lb_empty: Element,
        lb_stats_title: Element,
        lb_stat_all_label: Element,
        lb_stat_all_val: Element,
        lb_stat_daily_label: Element,
        lb_stat_daily_val: Element,
        lb_stat_runs_label: Element,
        lb_stat_runs_val: Element,
        lb_stat_streak_label: Element,
        lb_stat_streak_val: Element,
        lb_stat_distance_label: Element,
        lb_stat_distance_val: Element,
        lb_stat_lanterns_label: Element,
        lb_stat_lanterns_val: Element,
        lb_stat_speed_label: Element,
        lb_stat_speed_val: Element,
        lb_name_label: Element,
        lb_name_input: Element,
        lb_save_name_btn: Element,
        last_lb_open: Cell<bool>,
        last_lb_key: RefCell<String>,
        last_ema_key: RefCell<String>,
        commands: Rc<RefCell<Vec<UiCommand>>>,
        modal_open_flag: Rc<Cell<bool>>,
        _closures: Vec<Closure<dyn FnMut(Event)>>,
    }

    impl HudHandle {
        pub fn attach() -> Option<Self> {
            let win = web_sys::window()?;
            let doc = win.document()?;
            let root = el(&doc, "kaze-hud")?;
            let ema_layer = el(&doc, "kaze-ema-layer")?;

            let score_el = el(&doc, "hud-score")?;
            let streak_wrap = el(&doc, "hud-streak-wrap")?;
            let streak_label_el = el(&doc, "hud-streak-label")?;
            let streak_val_el = el(&doc, "hud-streak-val")?;
            let speed_label_el = el(&doc, "hud-speed-label")?;
            let speed_val_el = el(&doc, "hud-speed-val")?;
            let speed_fill_el = el(&doc, "hud-speed-fill")?;
            let distance_label_el = el(&doc, "hud-distance-label")?;
            let distance_val_el = el(&doc, "hud-distance-val")?;
            let wetness_wrap = el(&doc, "hud-wetness-wrap")?;
            let wetness_label_el = el(&doc, "hud-wetness-label")?;
            let wetness_fill_el = el(&doc, "hud-wetness-fill")?;

            let route_btn = el(&doc, "btn-route")?;
            let mode_btn = el(&doc, "btn-mode")?;
            let leaderboard_btn = el(&doc, "btn-leaderboard")?;
            let lang_btn = el(&doc, "btn-lang")?;
            let mute_btn = el(&doc, "btn-mute")?;
            let pause_btn = el(&doc, "btn-pause")?;

            let pause_overlay = el(&doc, "hud-pause-overlay")?;
            let pause_title_el = el(&doc, "hud-pause-title")?;
            let pause_settings_title_el = el(&doc, "hud-pause-settings-title")?;
            let resume_btn = el(&doc, "btn-resume")?;
            let pause_restart_btn = el(&doc, "btn-pause-restart")?;

            let crash_overlay = el(&doc, "hud-crash-overlay")?;
            let crash_title_el = el(&doc, "hud-crash-title")?;
            let crash_gates_label_el = el(&doc, "hud-crash-gates-label")?;
            let crash_gates_val_el = el(&doc, "hud-crash-gates-val")?;
            let crash_streak_label_el = el(&doc, "hud-crash-streak-label")?;
            let crash_streak_val_el = el(&doc, "hud-crash-streak-val")?;
            let crash_name_prompt = el(&doc, "crash-name-prompt")?;
            let crash_name_label = el(&doc, "crash-name-label")?;
            let crash_name_input = el(&doc, "crash-name-input")?;
            let crash_save_name_btn = el(&doc, "btn-crash-save-name")?;
            let crash_skip_name_btn = el(&doc, "btn-crash-skip-name")?;
            let crash_restart_btn = el(&doc, "btn-crash-restart")?;
            let crash_leaderboard_btn = el(&doc, "btn-crash-leaderboard")?;

            let lb_overlay = el(&doc, "hud-leaderboard-overlay")?;
            let lb_title_el = el(&doc, "lb-title")?;
            let lb_close_btn = el(&doc, "btn-lb-close")?;
            let lb_tab_daily_btn = el(&doc, "btn-tab-daily")?;
            let lb_tab_all_btn = el(&doc, "btn-tab-all")?;
            let lb_offline_notice = el(&doc, "lb-offline-notice")?;
            let lb_list = el(&doc, "lb-list")?;
            let lb_empty = el(&doc, "lb-empty")?;
            let lb_stats_title = el(&doc, "lb-stats-title")?;
            let lb_stat_all_label = el(&doc, "lb-stat-all-label")?;
            let lb_stat_all_val = el(&doc, "lb-stat-all-val")?;
            let lb_stat_daily_label = el(&doc, "lb-stat-daily-label")?;
            let lb_stat_daily_val = el(&doc, "lb-stat-daily-val")?;
            let lb_stat_runs_label = el(&doc, "lb-stat-runs-label")?;
            let lb_stat_runs_val = el(&doc, "lb-stat-runs-val")?;
            let lb_stat_streak_label = el(&doc, "lb-stat-streak-label")?;
            let lb_stat_streak_val = el(&doc, "lb-stat-streak-val")?;
            let lb_stat_distance_label = el(&doc, "lb-stat-distance-label")?;
            let lb_stat_distance_val = el(&doc, "lb-stat-distance-val")?;
            let lb_stat_lanterns_label = el(&doc, "lb-stat-lanterns-label")?;
            let lb_stat_lanterns_val = el(&doc, "lb-stat-lanterns-val")?;
            let lb_stat_speed_label = el(&doc, "lb-stat-speed-label")?;
            let lb_stat_speed_val = el(&doc, "lb-stat-speed-val")?;
            let lb_name_label = el(&doc, "lb-name-label")?;
            let lb_name_input = el(&doc, "lb-name-input")?;
            let lb_save_name_btn = el(&doc, "btn-lb-save-name")?;

            let commands = Rc::new(RefCell::new(Vec::new()));
            let modal_open_flag = Rc::new(Cell::new(false));
            let mut closures = Vec::new();

            wire_button_stop_and_emit(&route_btn, &commands, UiCommand::ToggleRoute, &mut closures);
            wire_button_stop_and_emit(&mode_btn, &commands, UiCommand::ToggleMode, &mut closures);
            wire_button_stop_and_emit(
                &leaderboard_btn,
                &commands,
                UiCommand::OpenLeaderboard,
                &mut closures,
            );
            wire_button_stop_and_emit(&lang_btn, &commands, UiCommand::ToggleLocale, &mut closures);
            wire_button_stop_and_emit(&mute_btn, &commands, UiCommand::ToggleMute, &mut closures);
            wire_button_stop_and_emit(&pause_btn, &commands, UiCommand::TogglePause, &mut closures);
            wire_button_stop_and_emit(
                &resume_btn,
                &commands,
                UiCommand::TogglePause,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &pause_restart_btn,
                &commands,
                UiCommand::Restart,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &crash_restart_btn,
                &commands,
                UiCommand::Restart,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &crash_leaderboard_btn,
                &commands,
                UiCommand::OpenLeaderboard,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &crash_skip_name_btn,
                &commands,
                UiCommand::DismissNamePrompt,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &lb_close_btn,
                &commands,
                UiCommand::CloseLeaderboard,
                &mut closures,
            );
            wire_button_stop_and_emit(
                &lb_tab_daily_btn,
                &commands,
                UiCommand::SelectLeaderboardTab(LeaderboardTab::Daily),
                &mut closures,
            );
            wire_button_stop_and_emit(
                &lb_tab_all_btn,
                &commands,
                UiCommand::SelectLeaderboardTab(LeaderboardTab::AllTime),
                &mut closures,
            );

            wire_name_save(
                &crash_name_input,
                &crash_save_name_btn,
                &commands,
                &mut closures,
            );
            wire_name_save(&lb_name_input, &lb_save_name_btn, &commands, &mut closures);

            for panel in [&pause_overlay, &crash_overlay, &lb_overlay] {
                wire_stop_propagation(panel, &mut closures);
            }

            // Clicking the dark scrim outside the leaderboard plaque closes it calmly.
            let scrim_queue = commands.clone();
            let scrim_target = lb_overlay.clone();
            let scrim_cb = Closure::wrap(Box::new(move |ev: Event| {
                if ev.target().as_ref() == Some(scrim_target.as_ref()) {
                    scrim_queue.borrow_mut().push(UiCommand::CloseLeaderboard);
                }
            }) as Box<dyn FnMut(Event)>);
            let _ = lb_overlay
                .add_event_listener_with_callback("click", scrim_cb.as_ref().unchecked_ref());
            closures.push(scrim_cb);

            let vis_queue = commands.clone();
            let vis_cb = Closure::wrap(Box::new(move |_ev: Event| {
                vis_queue.borrow_mut().push(UiCommand::VisibilityHidden);
            }) as Box<dyn FnMut(Event)>);
            let _ = doc.add_event_listener_with_callback(
                "visibilitychange",
                vis_cb.as_ref().unchecked_ref(),
            );
            closures.push(vis_cb);

            // Global keyboard listener ignores text inputs/textareas/buttons and open leaderboard modal.
            let keydown_queue = commands.clone();
            let keydown_modal = modal_open_flag.clone();
            let keydown_cb = Closure::wrap(Box::new(move |ev: Event| {
                let Some(kev) = ev.dyn_ref::<KeyboardEvent>() else {
                    return;
                };
                if is_text_input_target(kev) {
                    return;
                }
                if keydown_modal.get() {
                    if kev.code() == "Escape" {
                        keydown_queue.borrow_mut().push(UiCommand::CloseLeaderboard);
                    }
                    return;
                }
                if kev
                    .target()
                    .and_then(|t| t.dyn_into::<HtmlButtonElement>().ok())
                    .is_some()
                {
                    return;
                }
                if kev.repeat() {
                    if matches!(kev.code().as_str(), "Space" | "ArrowUp") {
                        kev.prevent_default();
                    }
                    return;
                }
                match kev.code().as_str() {
                    "Space" | "ArrowUp" | "KeyW" => {
                        kev.prevent_default();
                        keydown_queue.borrow_mut().push(UiCommand::FlapPress);
                    }
                    "KeyP" | "Escape" => {
                        keydown_queue.borrow_mut().push(UiCommand::TogglePause);
                    }
                    "KeyR" => {
                        keydown_queue.borrow_mut().push(UiCommand::Restart);
                    }
                    "Enter" => {
                        keydown_queue
                            .borrow_mut()
                            .push(UiCommand::RestartIfInactive);
                    }
                    "KeyM" => {
                        keydown_queue.borrow_mut().push(UiCommand::ToggleMode);
                    }
                    _ => {}
                }
            }) as Box<dyn FnMut(Event)>);
            let _ = win
                .add_event_listener_with_callback("keydown", keydown_cb.as_ref().unchecked_ref());
            closures.push(keydown_cb);

            let keyup_queue = commands.clone();
            let keyup_modal = modal_open_flag.clone();
            let keyup_cb = Closure::wrap(Box::new(move |ev: Event| {
                let Some(kev) = ev.dyn_ref::<KeyboardEvent>() else {
                    return;
                };
                if is_text_input_target(kev) || keyup_modal.get() {
                    return;
                }
                if matches!(kev.code().as_str(), "Space" | "ArrowUp" | "KeyW") {
                    keyup_queue.borrow_mut().push(UiCommand::FlapRelease);
                }
            }) as Box<dyn FnMut(Event)>);
            let _ =
                win.add_event_listener_with_callback("keyup", keyup_cb.as_ref().unchecked_ref());
            closures.push(keyup_cb);

            if let Some(canvas) =
                el(&doc, "kaze-canvas").and_then(|c| c.dyn_into::<HtmlElement>().ok())
            {
                let _ = canvas.focus();
            }

            Some(Self {
                doc,
                root,
                ema_layer,
                score_el,
                streak_wrap,
                streak_label_el,
                streak_val_el,
                speed_label_el,
                speed_val_el,
                speed_fill_el,
                distance_label_el,
                distance_val_el,
                wetness_wrap,
                wetness_label_el,
                wetness_fill_el,
                route_btn,
                mode_btn,
                leaderboard_btn,
                lang_btn,
                mute_btn,
                pause_btn,
                pause_overlay,
                pause_title_el,
                pause_settings_title_el,
                resume_btn,
                pause_restart_btn,
                crash_overlay,
                crash_title_el,
                crash_gates_label_el,
                crash_gates_val_el,
                crash_streak_label_el,
                crash_streak_val_el,
                crash_name_prompt,
                crash_name_label,
                crash_name_input,
                crash_save_name_btn,
                crash_skip_name_btn,
                crash_restart_btn,
                crash_leaderboard_btn,
                lb_overlay,
                lb_title_el,
                lb_close_btn,
                lb_tab_daily_btn,
                lb_tab_all_btn,
                lb_offline_notice,
                lb_list,
                lb_empty,
                lb_stats_title,
                lb_stat_all_label,
                lb_stat_all_val,
                lb_stat_daily_label,
                lb_stat_daily_val,
                lb_stat_runs_label,
                lb_stat_runs_val,
                lb_stat_streak_label,
                lb_stat_streak_val,
                lb_stat_distance_label,
                lb_stat_distance_val,
                lb_stat_lanterns_label,
                lb_stat_lanterns_val,
                lb_stat_speed_label,
                lb_stat_speed_val,
                lb_name_label,
                lb_name_input,
                lb_save_name_btn,
                last_lb_open: Cell::new(false),
                last_lb_key: RefCell::new(String::new()),
                last_ema_key: RefCell::new(String::new()),
                commands,
                modal_open_flag,
                _closures: closures,
            })
        }

        pub fn drain_commands(&self) -> Vec<UiCommand> {
            let mut q = self.commands.borrow_mut();
            if q.is_empty() {
                Vec::new()
            } else {
                q.drain(..).collect()
            }
        }

        pub fn persist_locale(&self, locale: Locale) {
            save_locale(locale);
        }

        fn sync_ema_dom(&self, projected: &[ProjectedEma]) {
            let mut key = String::with_capacity(projected.len() * 32);
            for item in projected {
                key.push_str(&format!(
                    "{}:{:.1}:{:.1}:{}:{};",
                    item.gate_index, item.left_pct, item.top_pct, item.is_personal_best, item.label
                ));
            }
            if *self.last_ema_key.borrow() == key {
                return;
            }
            *self.last_ema_key.borrow_mut() = key;
            self.ema_layer.set_inner_html("");
            for item in projected {
                let Ok(tag) = self.doc.create_element("div") else {
                    continue;
                };
                let cls = if item.is_personal_best {
                    "ema-tag ema-tag-self"
                } else {
                    "ema-tag"
                };
                let _ = tag.set_attribute("class", cls);
                let _ = tag.set_attribute(
                    "style",
                    &format!("left: {:.2}%; top: {:.2}%;", item.left_pct, item.top_pct),
                );
                tag.set_text_content(Some(&item.label));
                let _ = self.ema_layer.append_child(&tag);
            }
        }

        fn sync_leaderboard_rows(&self, entries: &[LeaderboardEntry], tab: LeaderboardTab) {
            let mut key = String::with_capacity(entries.len() * 32 + 16);
            key.push_str(tab.as_query_mode());
            key.push('|');
            for e in entries {
                key.push_str(&format!("{}:{}:{};", e.player_name, e.score, e.is_self));
            }
            if *self.last_lb_key.borrow() == key {
                return;
            }
            *self.last_lb_key.borrow_mut() = key;
            self.lb_list.set_inner_html("");
            for (idx, entry) in entries.iter().enumerate() {
                let Ok(li) = self.doc.create_element("li") else {
                    continue;
                };
                let cls = if entry.is_self {
                    "lb-row lb-row-self"
                } else {
                    "lb-row"
                };
                let _ = li.set_attribute("class", cls);

                let Ok(left) = self.doc.create_element("span") else {
                    continue;
                };
                let _ = left.set_attribute("class", "lb-row-left");

                if let Ok(rank) = self.doc.create_element("span") {
                    let _ = rank.set_attribute("class", "lb-rank");
                    rank.set_text_content(Some(&(idx + 1).to_string()));
                    let _ = left.append_child(&rank);
                }
                if let Ok(name) = self.doc.create_element("span") {
                    let _ = name.set_attribute("class", "lb-name");
                    name.set_text_content(Some(&entry.player_name));
                    let _ = left.append_child(&name);
                }
                let _ = li.append_child(&left);

                if let Ok(score) = self.doc.create_element("span") {
                    let _ = score.set_attribute("class", "lb-score");
                    score.set_text_content(Some(&entry.score.to_string()));
                    let _ = li.append_child(&score);
                }
                let _ = self.lb_list.append_child(&li);
            }
        }

        pub fn sync(&self, state: &HudState<'_>) {
            let snapshot = state.snapshot;
            let s = state.locale.strings();
            let mode_attr = match snapshot.mode {
                GameMode::Classic => "classic",
                GameMode::Zen => "zen",
            };
            let mode_text = match snapshot.mode {
                GameMode::Classic => s.mode_classic,
                GameMode::Zen => s.mode_zen,
            };
            let daily_best = if state.profile.daily_date == state.today_utc {
                state.profile.daily_best
            } else {
                0
            };

            self.modal_open_flag.set(state.leaderboard_open);

            set_attr(&self.root, "data-tick", &snapshot.tick.to_string());
            set_attr(&self.root, "data-score", &snapshot.score.to_string());
            set_attr(&self.root, "data-mode", mode_attr);
            set_attr(&self.root, "data-route", state.route.as_str());
            set_attr(&self.root, "data-locale", state.locale.code());
            set_attr(
                &self.root,
                "data-active",
                if snapshot.active { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-crane-y",
                &format!("{:.3}", snapshot.crane.y),
            );
            set_attr(
                &self.root,
                "data-crane-vx",
                &format!("{:.3}", snapshot.crane.vx),
            );
            let distance_m = if snapshot.stats.distance.is_finite() {
                snapshot.stats.distance.max(0.0)
            } else {
                0.0
            };
            set_attr(
                &self.root,
                "data-speed",
                &format!("{:.3}", snapshot.crane.vx),
            );
            set_attr(&self.root, "data-distance", &format!("{distance_m:.1}"));
            set_attr(
                &self.root,
                "data-wetness",
                &format!("{:.3}", snapshot.wetness),
            );
            set_attr(
                &self.root,
                "data-diving",
                if snapshot.crane.diving {
                    "true"
                } else {
                    "false"
                },
            );
            set_attr(
                &self.root,
                "data-paused",
                if state.paused { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-muted",
                if state.muted { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-audio-unlocked",
                if state.audio_unlocked {
                    "true"
                } else {
                    "false"
                },
            );
            set_attr(
                &self.root,
                "data-reduced-motion",
                if state.reduced_motion {
                    "true"
                } else {
                    "false"
                },
            );
            set_attr(
                &self.root,
                "data-haptics-enabled",
                if state.reduced_motion {
                    "false"
                } else {
                    "true"
                },
            );
            set_attr(
                &self.root,
                "data-player-name",
                state.profile.name.as_deref().unwrap_or(""),
            );
            set_attr(
                &self.root,
                "data-all-time-best",
                &state.profile.all_time_best.to_string(),
            );
            set_attr(&self.root, "data-daily-best", &daily_best.to_string());
            set_attr(&self.root, "data-ema-count", &state.ema_count.to_string());

            let is_night = snapshot.day_phase == kaze_core::DayPhase::LanternFestival;
            set_attr(
                &self.root,
                "data-phase",
                if is_night { "night" } else { "day" },
            );

            set_text(&self.score_el, &snapshot.score.to_string());
            set_text(&self.streak_label_el, s.streak_label);
            set_text(
                &self.streak_val_el,
                &snapshot.stats.current_streak.to_string(),
            );
            set_hidden(&self.streak_wrap, snapshot.stats.current_streak <= 1);

            set_text(&self.speed_label_el, s.speed_label);
            set_text(&self.speed_val_el, &format!("{:.1}", snapshot.crane.vx));
            let speed_ratio = ((snapshot.crane.vx - 2.0) / 8.5).clamp(0.0, 1.0);
            let speed_pct = (8.0 + speed_ratio * 92.0).round() as u32;
            set_attr(
                &self.speed_fill_el,
                "style",
                &format!("width: {speed_pct}%"),
            );
            let is_fast = snapshot.crane.diving || snapshot.crane.vx >= 6.8;
            set_attr(
                &self.speed_fill_el,
                "data-fast",
                if is_fast { "true" } else { "false" },
            );

            set_text(&self.distance_label_el, s.distance_label);
            set_text(
                &self.distance_val_el,
                &format_distance(snapshot.stats.distance),
            );

            set_text(&self.wetness_label_el, s.wetness_label);
            let wet_pct = (snapshot.wetness.clamp(0.0, 1.0) * 100.0).round() as u32;
            set_attr(
                &self.wetness_fill_el,
                "style",
                &format!("width: {wet_pct}%"),
            );
            set_attr(
                &self.wetness_wrap,
                "data-soaked",
                if snapshot.wetness >= kaze_core::SOAKED_WETNESS_THRESHOLD {
                    "true"
                } else {
                    "false"
                },
            );
            set_hidden(&self.wetness_wrap, snapshot.wetness <= 0.02);

            let route_text = match state.route {
                RouteKind::Endless => s.route_endless,
                RouteKind::Daily => s.route_daily,
            };
            set_text(&self.route_btn, route_text);
            set_hidden(&self.route_btn, snapshot.mode != GameMode::Classic);

            set_text(&self.mode_btn, mode_text);
            set_text(&self.leaderboard_btn, s.leaderboard_btn);
            set_text(&self.lang_btn, s.language_toggle);
            let mute_label = if state.muted { s.sound_off } else { s.sound_on };
            set_text(&self.mute_btn, mute_label);
            set_attr(
                &self.mute_btn,
                "aria-pressed",
                if state.muted { "true" } else { "false" },
            );
            set_text(
                &self.pause_btn,
                if state.paused { s.resume } else { s.pause },
            );

            set_text(&self.pause_title_el, s.paused_label);
            set_text(&self.pause_settings_title_el, s.settings);
            set_text(&self.resume_btn, s.resume);
            set_text(&self.pause_restart_btn, s.restart);
            set_hidden(
                &self.pause_overlay,
                !(state.paused && snapshot.active && !state.leaderboard_open),
            );

            set_text(&self.crash_title_el, s.crashed_title);
            set_text(&self.crash_gates_label_el, s.gates_label);
            set_text(
                &self.crash_gates_val_el,
                &snapshot.stats.gates_passed.to_string(),
            );
            set_text(&self.crash_streak_label_el, s.best_streak_label);
            set_text(
                &self.crash_streak_val_el,
                &snapshot.stats.best_streak.to_string(),
            );
            set_text(&self.crash_name_label, s.name_prompt);
            set_attr(&self.crash_name_input, "placeholder", s.name_placeholder);
            set_text(&self.crash_save_name_btn, s.save);
            set_text(&self.crash_skip_name_btn, s.skip);
            set_text(&self.crash_restart_btn, s.restart);
            set_text(&self.crash_leaderboard_btn, s.leaderboard_btn);
            let show_crash =
                snapshot.mode == GameMode::Classic && !snapshot.active && !state.leaderboard_open;
            set_hidden(&self.crash_overlay, !show_crash);
            let show_name_prompt = show_crash
                && state
                    .profile
                    .should_prompt_name(snapshot.mode, snapshot.stats.gates_passed);
            set_hidden(&self.crash_name_prompt, !show_name_prompt);

            // Leaderboard & Stats modal.
            set_text(&self.lb_title_el, s.leaderboard_btn);
            set_text(&self.lb_close_btn, s.close);
            set_text(&self.lb_tab_daily_btn, s.daily_tab);
            set_text(&self.lb_tab_all_btn, s.all_time_tab);
            set_attr(
                &self.lb_tab_daily_btn,
                "aria-selected",
                if state.leaderboard_tab == LeaderboardTab::Daily {
                    "true"
                } else {
                    "false"
                },
            );
            set_attr(
                &self.lb_tab_all_btn,
                "aria-selected",
                if state.leaderboard_tab == LeaderboardTab::AllTime {
                    "true"
                } else {
                    "false"
                },
            );
            set_text(&self.lb_offline_notice, s.offline_notice);
            set_hidden(&self.lb_offline_notice, !state.leaderboard_offline);

            self.sync_leaderboard_rows(state.leaderboard_entries, state.leaderboard_tab);
            set_text(&self.lb_empty, s.empty_leaderboard);
            set_hidden(&self.lb_empty, !state.leaderboard_entries.is_empty());

            set_text(&self.lb_stats_title, s.stats_title);
            set_text(&self.lb_stat_all_label, s.best_label);
            set_text(
                &self.lb_stat_all_val,
                &state.profile.all_time_best.to_string(),
            );
            set_text(&self.lb_stat_daily_label, s.daily_best_label);
            set_text(&self.lb_stat_daily_val, &daily_best.to_string());
            set_text(&self.lb_stat_runs_label, s.runs_label);
            set_text(
                &self.lb_stat_runs_val,
                &state.profile.total_runs.to_string(),
            );
            set_text(&self.lb_stat_streak_label, s.best_streak_label);
            set_text(
                &self.lb_stat_streak_val,
                &state.profile.best_streak.to_string(),
            );
            set_text(&self.lb_stat_distance_label, s.distance_label);
            set_text(
                &self.lb_stat_distance_val,
                &format!("{} m", state.profile.total_distance.round() as u32),
            );
            set_text(&self.lb_stat_lanterns_label, s.lanterns_label);
            set_text(
                &self.lb_stat_lanterns_val,
                &state.profile.total_lanterns_brushed.to_string(),
            );
            set_text(&self.lb_stat_speed_label, s.max_speed_label);
            set_text(
                &self.lb_stat_speed_val,
                &format!("{:.1}", state.profile.max_speed),
            );

            set_text(&self.lb_name_label, s.edit_name);
            set_attr(&self.lb_name_input, "placeholder", s.name_placeholder);
            set_text(&self.lb_save_name_btn, s.save);

            if state.leaderboard_open && !self.last_lb_open.get() {
                if let Some(inp) = self.lb_name_input.dyn_ref::<HtmlInputElement>() {
                    inp.set_value(state.profile.name.as_deref().unwrap_or(""));
                }
            }
            self.last_lb_open.set(state.leaderboard_open);
            set_hidden(&self.lb_overlay, !state.leaderboard_open);

            let show_ema = !state.paused && !state.leaderboard_open && snapshot.active;
            set_hidden(&self.ema_layer, !show_ema);
            if show_ema {
                self.sync_ema_dom(state.projected_ema);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;

    pub struct HudHandle;

    impl HudHandle {
        pub fn attach() -> Option<Self> {
            Some(Self)
        }

        pub fn drain_commands(&self) -> Vec<UiCommand> {
            Vec::new()
        }

        pub fn persist_locale(&self, _locale: Locale) {}

        pub fn sync(&self, _state: &HudState<'_>) {}
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::HudHandle;
#[cfg(target_arch = "wasm32")]
pub use web::HudHandle;

pub fn format_distance(meters: f32) -> String {
    let clamped = if meters.is_finite() {
        meters.max(0.0)
    } else {
        0.0
    };
    if clamped >= 1000.0 {
        format!("{:.2} km", clamped / 1000.0)
    } else {
        format!("{} m", clamped.round() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::format_distance;

    #[test]
    fn format_distance_clamps_and_switches_to_km() {
        assert_eq!(format_distance(-12.5), "0 m");
        assert_eq!(format_distance(f32::NAN), "0 m");
        assert_eq!(format_distance(f32::INFINITY), "0 m");
        assert_eq!(format_distance(f32::NEG_INFINITY), "0 m");
        assert_eq!(format_distance(0.0), "0 m");
        assert_eq!(format_distance(42.4), "42 m");
        assert_eq!(format_distance(42.6), "43 m");
        assert_eq!(format_distance(999.4), "999 m");
        assert_eq!(format_distance(1000.0), "1.00 km");
        assert_eq!(format_distance(1234.5), "1.23 km");
        assert_eq!(format_distance(4200.0), "4.20 km");
    }
}
