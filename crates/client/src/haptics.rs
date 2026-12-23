//! Lightweight tactile feedback helper with graceful fallback on unsupported browsers.
//!
//! Pure event-to-pulse mapping stays testable on host targets; on `wasm32`,
//! `navigator.vibrate` is invoked reflectively so Safari and Firefox never panic.

use kaze_core::SimEvent;

/// Maps a simulation event to a gentle vibration duration in milliseconds.
///
/// Returns `None` whenever `reduced_motion` is enabled or the event is silent.
pub fn haptic_pattern_ms(event: &SimEvent, reduced_motion: bool) -> Option<u32> {
    if reduced_motion {
        return None;
    }
    match event {
        SimEvent::GatePassed { clean: true, .. } => Some(12),
        SimEvent::LanternBrush => Some(10),
        SimEvent::ZenBounce => Some(18),
        SimEvent::Crash => Some(35),
        _ => None,
    }
}

/// Returns the strongest haptic pulse for a batch of events from a frame.
pub fn strongest_haptic_ms(events: &[SimEvent], reduced_motion: bool) -> Option<u32> {
    events
        .iter()
        .filter_map(|ev| haptic_pattern_ms(ev, reduced_motion))
        .max()
}

/// Triggers a gentle tactile pulse if supported by the host browser.
pub fn trigger_haptics(events: &[SimEvent], reduced_motion: bool) {
    let Some(ms) = strongest_haptic_ms(events, reduced_motion) else {
        return;
    };
    platform::vibrate_ms(ms);
}

#[cfg(target_arch = "wasm32")]
mod platform {
    use wasm_bindgen::{JsCast, JsValue};

    pub fn vibrate_ms(ms: u32) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let navigator = window.navigator();
        let Ok(vibrate_val) = js_sys::Reflect::get(&navigator, &JsValue::from_str("vibrate"))
        else {
            return;
        };
        if let Ok(vibrate_fn) = vibrate_val.dyn_into::<js_sys::Function>() {
            let _ = vibrate_fn.call1(&navigator, &JsValue::from_f64(ms as f64));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod platform {
    pub fn vibrate_ms(_ms: u32) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_gentle_haptic_pulses_when_motion_allowed() {
        assert_eq!(
            haptic_pattern_ms(
                &SimEvent::GatePassed {
                    clean: true,
                    streak: 2
                },
                false
            ),
            Some(12)
        );
        assert_eq!(
            haptic_pattern_ms(
                &SimEvent::GatePassed {
                    clean: false,
                    streak: 0
                },
                false
            ),
            None
        );
        assert_eq!(haptic_pattern_ms(&SimEvent::LanternBrush, false), Some(10));
        assert_eq!(haptic_pattern_ms(&SimEvent::ZenBounce, false), Some(18));
        assert_eq!(haptic_pattern_ms(&SimEvent::Crash, false), Some(35));
        assert_eq!(haptic_pattern_ms(&SimEvent::Flap, false), None);
        assert_eq!(haptic_pattern_ms(&SimEvent::DiveStart, false), None);
        assert_eq!(haptic_pattern_ms(&SimEvent::WaterSkim, false), None);
    }

    #[test]
    fn disables_all_haptics_under_reduced_motion() {
        for event in [
            SimEvent::GatePassed {
                clean: true,
                streak: 5,
            },
            SimEvent::LanternBrush,
            SimEvent::ZenBounce,
            SimEvent::Crash,
            SimEvent::Flap,
        ] {
            assert_eq!(haptic_pattern_ms(&event, true), None);
        }
    }

    #[test]
    fn strongest_haptic_picks_single_max_pulse() {
        let events = [
            SimEvent::LanternBrush,
            SimEvent::GatePassed {
                clean: true,
                streak: 3,
            },
            SimEvent::ZenBounce,
        ];
        assert_eq!(strongest_haptic_ms(&events, false), Some(18));
        assert_eq!(strongest_haptic_ms(&events, true), None);
        assert_eq!(strongest_haptic_ms(&[], false), None);
    }
}
