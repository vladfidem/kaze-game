use kaze_core::WorldSnapshot;

use crate::i18n::Locale;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiCommand {
    ToggleMode,
    ToggleLocale,
    ToggleMute,
    TogglePause,
    Restart,
    RestartIfInactive,
    FlapPress,
    FlapRelease,
    VisibilityHidden,
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    use std::rc::Rc;

    use kaze_core::GameMode;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::JsCast;
    use web_sys::{Document, Element, Event, HtmlButtonElement, HtmlElement, KeyboardEvent};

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

    fn wire_button_stop_and_emit(
        button: &Element,
        commands: &Rc<RefCell<Vec<UiCommand>>>,
        cmd: UiCommand,
        closures: &mut Vec<Closure<dyn FnMut(Event)>>,
    ) {
        // Prevent clicks/touches on HUD controls from bubbling to canvas flap handlers.
        for event_name in ["pointerdown", "mousedown", "touchstart"] {
            let stop_cb = Closure::wrap(Box::new(|ev: Event| {
                ev.stop_propagation();
            }) as Box<dyn FnMut(Event)>);
            let _ = button
                .add_event_listener_with_callback(event_name, stop_cb.as_ref().unchecked_ref());
            closures.push(stop_cb);
        }

        let queue = commands.clone();
        let button_el = button.clone();
        let click_cb = Closure::wrap(Box::new(move |ev: Event| {
            ev.stop_propagation();
            queue.borrow_mut().push(cmd);
            // Release keyboard focus so Space/R continue controlling the crane cleanly.
            if let Some(html) = button_el.dyn_ref::<HtmlElement>() {
                let _ = html.blur();
            }
        }) as Box<dyn FnMut(Event)>);
        let _ = button.add_event_listener_with_callback("click", click_cb.as_ref().unchecked_ref());
        closures.push(click_cb);
    }

    fn el(doc: &Document, id: &str) -> Option<Element> {
        doc.get_element_by_id(id)
    }

    pub struct HudHandle {
        root: Element,
        score_el: Element,
        mode_tag_el: Element,
        streak_wrap: Element,
        streak_label_el: Element,
        streak_val_el: Element,
        wetness_label_el: Element,
        wetness_fill_el: Element,
        mode_btn: Element,
        lang_btn: Element,
        mute_btn: Element,
        pause_btn: Element,
        pause_overlay: Element,
        pause_title_el: Element,
        resume_btn: Element,
        pause_restart_btn: Element,
        crash_overlay: Element,
        crash_title_el: Element,
        crash_gates_label_el: Element,
        crash_gates_val_el: Element,
        crash_streak_label_el: Element,
        crash_streak_val_el: Element,
        crash_restart_btn: Element,
        commands: Rc<RefCell<Vec<UiCommand>>>,
        _closures: Vec<Closure<dyn FnMut(Event)>>,
    }

    impl HudHandle {
        pub fn attach() -> Option<Self> {
            let win = web_sys::window()?;
            let doc = win.document()?;
            let root = el(&doc, "kaze-hud")?;

            let score_el = el(&doc, "hud-score")?;
            let mode_tag_el = el(&doc, "hud-mode-tag")?;
            let streak_wrap = el(&doc, "hud-streak-wrap")?;
            let streak_label_el = el(&doc, "hud-streak-label")?;
            let streak_val_el = el(&doc, "hud-streak-val")?;
            let wetness_label_el = el(&doc, "hud-wetness-label")?;
            let wetness_fill_el = el(&doc, "hud-wetness-fill")?;

            let mode_btn = el(&doc, "btn-mode")?;
            let lang_btn = el(&doc, "btn-lang")?;
            let mute_btn = el(&doc, "btn-mute")?;
            let pause_btn = el(&doc, "btn-pause")?;

            let pause_overlay = el(&doc, "hud-pause-overlay")?;
            let pause_title_el = el(&doc, "hud-pause-title")?;
            let resume_btn = el(&doc, "btn-resume")?;
            let pause_restart_btn = el(&doc, "btn-pause-restart")?;

            let crash_overlay = el(&doc, "hud-crash-overlay")?;
            let crash_title_el = el(&doc, "hud-crash-title")?;
            let crash_gates_label_el = el(&doc, "hud-crash-gates-label")?;
            let crash_gates_val_el = el(&doc, "hud-crash-gates-val")?;
            let crash_streak_label_el = el(&doc, "hud-crash-streak-label")?;
            let crash_streak_val_el = el(&doc, "hud-crash-streak-val")?;
            let crash_restart_btn = el(&doc, "btn-crash-restart")?;

            let commands = Rc::new(RefCell::new(Vec::new()));
            let mut closures = Vec::new();

            wire_button_stop_and_emit(&mode_btn, &commands, UiCommand::ToggleMode, &mut closures);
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

            // Prevent taps on overlay panels from bleeding through to the canvas.
            for panel in [&pause_overlay, &crash_overlay] {
                for event_name in ["pointerdown", "mousedown", "touchstart"] {
                    let cb = Closure::wrap(Box::new(|ev: Event| {
                        ev.stop_propagation();
                    }) as Box<dyn FnMut(Event)>);
                    let _ = panel
                        .add_event_listener_with_callback(event_name, cb.as_ref().unchecked_ref());
                    closures.push(cb);
                }
            }

            // Reset fixed-timestep accumulator and held keys whenever tab visibility changes.
            let vis_queue = commands.clone();
            let vis_cb = Closure::wrap(Box::new(move |_ev: Event| {
                vis_queue.borrow_mut().push(UiCommand::VisibilityHidden);
            }) as Box<dyn FnMut(Event)>);
            let _ = doc.add_event_listener_with_callback(
                "visibilitychange",
                vis_cb.as_ref().unchecked_ref(),
            );
            closures.push(vis_cb);

            // Listen for keyboard controls on window so Space/R/P/M work immediately
            // even before clicking the canvas (and inside headless Chromium).
            let keydown_queue = commands.clone();
            let keydown_cb = Closure::wrap(Box::new(move |ev: Event| {
                let Some(kev) = ev.dyn_ref::<KeyboardEvent>() else {
                    return;
                };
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
            let keyup_cb = Closure::wrap(Box::new(move |ev: Event| {
                let Some(kev) = ev.dyn_ref::<KeyboardEvent>() else {
                    return;
                };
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
                root,
                score_el,
                mode_tag_el,
                streak_wrap,
                streak_label_el,
                streak_val_el,
                wetness_label_el,
                wetness_fill_el,
                mode_btn,
                lang_btn,
                mute_btn,
                pause_btn,
                pause_overlay,
                pause_title_el,
                resume_btn,
                pause_restart_btn,
                crash_overlay,
                crash_title_el,
                crash_gates_label_el,
                crash_gates_val_el,
                crash_streak_label_el,
                crash_streak_val_el,
                crash_restart_btn,
                commands,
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

        pub fn sync(
            &self,
            snapshot: &WorldSnapshot,
            locale: Locale,
            paused: bool,
            muted: bool,
            audio_unlocked: bool,
            reduced_motion: bool,
        ) {
            let s = locale.strings();
            let mode_attr = match snapshot.mode {
                GameMode::Classic => "classic",
                GameMode::Zen => "zen",
            };
            let mode_text = match snapshot.mode {
                GameMode::Classic => s.mode_classic,
                GameMode::Zen => s.mode_zen,
            };
            let other_mode_text = match snapshot.mode {
                GameMode::Classic => s.mode_zen,
                GameMode::Zen => s.mode_classic,
            };

            set_attr(&self.root, "data-tick", &snapshot.tick.to_string());
            set_attr(&self.root, "data-score", &snapshot.score.to_string());
            set_attr(&self.root, "data-mode", mode_attr);
            set_attr(&self.root, "data-locale", locale.code());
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
                if paused { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-muted",
                if muted { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-audio-unlocked",
                if audio_unlocked { "true" } else { "false" },
            );
            set_attr(
                &self.root,
                "data-reduced-motion",
                if reduced_motion { "true" } else { "false" },
            );

            let is_night = snapshot.day_phase == kaze_core::DayPhase::LanternFestival;
            set_attr(
                &self.root,
                "data-phase",
                if is_night { "night" } else { "day" },
            );

            set_text(&self.score_el, &snapshot.score.to_string());
            set_text(&self.mode_tag_el, mode_text);
            set_text(&self.streak_label_el, s.streak_label);
            set_text(
                &self.streak_val_el,
                &snapshot.stats.current_streak.to_string(),
            );
            set_hidden(&self.streak_wrap, snapshot.stats.current_streak == 0);

            set_text(&self.wetness_label_el, s.wetness_label);
            let wet_pct = (snapshot.wetness.clamp(0.0, 1.0) * 100.0).round() as u32;
            set_attr(
                &self.wetness_fill_el,
                "style",
                &format!("width: {wet_pct}%"),
            );

            set_text(&self.mode_btn, other_mode_text);
            set_text(&self.lang_btn, s.language_toggle);
            let mute_label = if muted { s.sound_off } else { s.sound_on };
            set_text(&self.mute_btn, mute_label);
            set_attr(
                &self.mute_btn,
                "aria-pressed",
                if muted { "true" } else { "false" },
            );
            set_text(&self.pause_btn, if paused { s.resume } else { s.pause });

            set_text(&self.pause_title_el, s.paused_label);
            set_text(&self.resume_btn, s.resume);
            set_text(&self.pause_restart_btn, s.restart);
            set_hidden(&self.pause_overlay, !(paused && snapshot.active));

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
            set_text(&self.crash_restart_btn, s.restart);
            let show_crash = snapshot.mode == GameMode::Classic && !snapshot.active;
            set_hidden(&self.crash_overlay, !show_crash);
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

        pub fn sync(
            &self,
            _snapshot: &WorldSnapshot,
            _locale: Locale,
            _paused: bool,
            _muted: bool,
            _audio_unlocked: bool,
            _reduced_motion: bool,
        ) {
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::HudHandle;
#[cfg(target_arch = "wasm32")]
pub use web::HudHandle;
