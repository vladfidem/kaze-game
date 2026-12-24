use kaze_core::{
    daily_seed_utc, replay, DayPhase, GameMode, InputState, ReplayLog, SimConfig, SimEvent,
    Simulation, CEILING_Y, CRANE_HITBOX_HALF_H, CRANE_VISUAL_HALF_H, DAY_CYCLE_GATES,
    GATES_PER_DAY_PHASE, WATER_Y,
};

#[test]
fn daily_seed_utc_is_stable_for_same_date_and_distinct_across_dates() {
    let a = daily_seed_utc(2026, 12, 23);
    let b = daily_seed_utc(2026, 12, 23);
    let next_day = daily_seed_utc(2026, 12, 24);
    let next_month = daily_seed_utc(2027, 1, 23);
    let next_year = daily_seed_utc(2027, 12, 23);

    assert_eq!(a, b);
    assert_ne!(a, next_day);
    assert_ne!(a, next_month);
    assert_ne!(a, next_year);
}

#[test]
fn flap_lifts_crane_and_flight_stays_finite_and_bounded() {
    let mut idle = Simulation::new(42, GameMode::Zen);
    let mut flapped = Simulation::new(42, GameMode::Zen);

    let start_y = flapped.snapshot().crane.y;
    let events = flapped.step(InputState {
        pressed: false,
        flap_triggered: true,
    });
    assert!(events.contains(&SimEvent::Flap));
    idle.step(InputState::default());

    for _ in 0..20 {
        idle.step(InputState::default());
        flapped.step(InputState::default());
    }

    let idle_c = idle.snapshot().crane;
    let flap_c = flapped.snapshot().crane;
    assert!(
        flap_c.y > idle_c.y && flap_c.y > start_y,
        "flap should lift crane above idle trajectory and start height (start={start_y}, idle={}, flap={})",
        idle_c.y,
        flap_c.y
    );

    // Long idle flight stays bounded & finite.
    for _ in 0..1200 {
        idle.step(InputState::default());
        let s = idle.snapshot();
        assert!(s.crane.x.is_finite() && s.crane.y.is_finite());
        assert!(s.crane.vx.is_finite() && s.crane.vy.is_finite());
        assert!(
            s.crane.y >= WATER_Y && s.crane.y <= CEILING_Y,
            "idle crane left vertical bounds: y={}",
            s.crane.y
        );
    }

    // Long rapid-flap flight stays bounded & finite.
    for t in 0..1200 {
        let flap_triggered = t % 10 == 0;
        flapped.step(InputState {
            pressed: false,
            flap_triggered,
        });
        let s = flapped.snapshot();
        assert!(s.crane.x.is_finite() && s.crane.y.is_finite());
        assert!(s.crane.vx.is_finite() && s.crane.vy.is_finite());
        assert!(
            s.crane.y >= WATER_Y && s.crane.y <= CEILING_Y,
            "flapping crane left vertical bounds: y={}",
            s.crane.y
        );
    }
}

#[test]
fn dive_builds_speed_release_swoops_up_and_low_speed_stall_flutters() {
    let config = SimConfig {
        start_y: 8.5,
        ..SimConfig::default()
    };
    let mut glide = Simulation::with_config(11, GameMode::Zen, config);
    let mut dive = Simulation::with_config(11, GameMode::Zen, config);

    let start_ev = dive.step(InputState {
        pressed: true,
        flap_triggered: false,
    });
    assert!(start_ev.contains(&SimEvent::DiveStart));
    assert!(dive.snapshot().crane.diving);
    glide.step(InputState::default());

    for _ in 0..45 {
        glide.step(InputState::default());
        dive.step(InputState {
            pressed: true,
            flap_triggered: false,
        });
    }

    let glide_after_dive = glide.snapshot().crane;
    let dive_after_dive = dive.snapshot().crane;
    assert!(
        dive_after_dive.vx > glide_after_dive.vx + 1.0,
        "diving must build horizontal speed (dive_vx={}, glide_vx={})",
        dive_after_dive.vx,
        glide_after_dive.vx
    );
    assert!(
        dive_after_dive.y < glide_after_dive.y,
        "diving must descend faster than gliding (dive_y={}, glide_y={})",
        dive_after_dive.y,
        glide_after_dive.y
    );

    let vy_before_release = dive_after_dive.vy;
    let rel_ev = dive.step(InputState::default());
    assert!(rel_ev.contains(&SimEvent::DiveRelease));
    assert!(!dive.snapshot().crane.diving);

    let vy_after_release = dive.snapshot().crane.vy;
    assert!(
        vy_after_release > vy_before_release + 1.5,
        "releasing dive should convert excess speed into upward swoop (before={vy_before_release}, after={vy_after_release})"
    );

    // Stall flutter check: low vx caps sink rate instead of stone-dropping.
    let stall_cfg = SimConfig {
        start_y: 7.5,
        cruise_vx: 2.0,
        min_vx: 1.8,
        stall_vx: 2.6,
        stall_max_sink: -2.1,
        ..SimConfig::default()
    };
    let mut stalling = Simulation::with_config(19, GameMode::Zen, stall_cfg);
    for _ in 0..90 {
        stalling.step(InputState::default());
    }
    let sc = stalling.snapshot().crane;
    assert!(
        sc.stalling,
        "expected crane to enter stall flutter at low vx={}",
        sc.vx
    );
    assert!(
        sc.vy >= stall_cfg.stall_max_sink - 0.15,
        "stall flutter should cap sink rate near {}, got vy={}",
        stall_cfg.stall_max_sink,
        sc.vy
    );
}

#[test]
fn water_skim_reduces_sink_rate_and_onsen_thermal_lifts_crane() {
    let skim_cfg = SimConfig {
        start_y: 0.35,
        ..SimConfig::default()
    };
    let mut skim_sim = Simulation::with_config(5, GameMode::Zen, skim_cfg);
    let mut air_sim = Simulation::with_config(
        5,
        GameMode::Zen,
        SimConfig {
            start_y: 6.0,
            ..SimConfig::default()
        },
    );

    let mut saw_skim = false;
    for _ in 0..10 {
        if skim_sim
            .step(InputState::default())
            .contains(&SimEvent::WaterSkim)
        {
            saw_skim = true;
        }
        air_sim.step(InputState::default());
    }
    assert!(
        saw_skim,
        "expected WaterSkim event while skimming above water"
    );
    assert!(skim_sim.snapshot().crane.skimming);
    assert!(
        skim_sim.snapshot().crane.vy > air_sim.snapshot().crane.vy,
        "water skim ground effect should reduce sink rate (skim_vy={}, air_vy={})",
        skim_sim.snapshot().crane.vy,
        air_sim.snapshot().crane.vy
    );

    // Find an onsen in the deterministic world and compare flight over it with vs without thermal.
    let mut probe = Simulation::new(101, GameMode::Zen);
    let mut onsen_x = None;
    for _ in 0..2000 {
        let s = probe.snapshot();
        if let Some(onsen) = s.onsens.first() {
            onsen_x = Some(onsen.x);
            break;
        }
        probe.step(InputState {
            pressed: false,
            flap_triggered: probe.tick().is_multiple_of(30),
        });
    }
    let ox = onsen_x.expect("world generator must spawn onsens");

    let with_thermal_cfg = SimConfig {
        start_x: ox - 0.5,
        start_y: 2.5,
        ..SimConfig::default()
    };
    let no_thermal_cfg = SimConfig {
        onsen_thermal_accel: 0.0,
        ..with_thermal_cfg
    };
    let mut with_thermal = Simulation::with_config(101, GameMode::Zen, with_thermal_cfg);
    let mut no_thermal = Simulation::with_config(101, GameMode::Zen, no_thermal_cfg);
    for _ in 0..30 {
        with_thermal.step(InputState::default());
        no_thermal.step(InputState::default());
    }
    assert!(
        with_thermal.snapshot().crane.vy > no_thermal.snapshot().crane.vy + 0.5,
        "onsen thermal should lift crane vertically (with={}, without={})",
        with_thermal.snapshot().crane.vy,
        no_thermal.snapshot().crane.vy
    );
}

#[test]
fn mist_raises_wetness_heavier_in_classic_than_zen_and_onsen_dries_with_event() {
    // Find the first mist zone and first onsen in a deterministic world.
    let mut probe = Simulation::new(202, GameMode::Zen);
    let mist = probe
        .snapshot()
        .mist_zones
        .first()
        .copied()
        .expect("world generator must spawn mist zones");
    let mut onsen = None;
    for t in 0..600 {
        if let Some(o) = probe.snapshot().onsens.first().copied() {
            onsen = Some(o);
            break;
        }
        probe.step(InputState {
            pressed: false,
            flap_triggered: t % 28 == 0,
        });
    }
    let onsen = onsen.expect("world generator must spawn onsens");

    let cfg = SimConfig {
        start_x: mist.x - mist.width * 0.45,
        start_y: 5.5,
        ..SimConfig::default()
    };

    let mut classic = Simulation::with_config(202, GameMode::Classic, cfg);
    let mut zen = Simulation::with_config(202, GameMode::Zen, cfg);

    let mut saw_wet_event = false;
    for _ in 0..90 {
        if classic
            .step(InputState::default())
            .contains(&SimEvent::WetnessChanged)
        {
            saw_wet_event = true;
        }
        zen.step(InputState::default());
    }
    assert!(saw_wet_event, "expected WetnessChanged event in mist zone");
    let wet_classic = classic.snapshot().wetness;
    let wet_zen = zen.snapshot().wetness;
    assert!(
        wet_classic > 0.1,
        "expected wetness > 0.1, got {wet_classic}"
    );
    assert!(
        (wet_classic - wet_zen).abs() < 1e-4,
        "both modes should accumulate same wetness in same mist"
    );

    // Equal wetness: flapping in Classic (up to +25% mass) is heavier than Zen (up to +15% mass).
    classic.step(InputState {
        pressed: false,
        flap_triggered: true,
    });
    zen.step(InputState {
        pressed: false,
        flap_triggered: true,
    });
    assert!(
        classic.snapshot().crane.vy < zen.snapshot().crane.vy,
        "wet paper should feel heavier in Classic than Zen (classic_vy={}, zen_vy={})",
        classic.snapshot().crane.vy,
        zen.snapshot().crane.vy
    );

    // Move crane over the onsen while already wet and verify drying + DriedByHeat event.
    // We do this naturally by flying from just before the onsen in the same world?
    // Wait: first mist zone is right near gate 0, first onsen is around gate 1.
    // Let's fly through mist and keep flying toward the onsen (or start just before mist and keep flapping at altitude 3.0).
    let mut drying_sim = Simulation::with_config(
        202,
        GameMode::Zen,
        SimConfig {
            start_x: mist.x - mist.width * 0.4,
            start_y: 4.5,
            ..SimConfig::default()
        },
    );
    let mut max_wet = 0.0f32;
    let mut wet_before_onsen = 0.0f32;
    let mut saw_dried = false;
    for _ in 0..420 {
        let should_flap =
            drying_sim.snapshot().crane.y < 3.8 && drying_sim.snapshot().crane.vy < 0.0;
        let dried_here = drying_sim
            .step(InputState {
                pressed: false,
                flap_triggered: should_flap,
            })
            .contains(&SimEvent::DriedByHeat);
        if dried_here {
            saw_dried = true;
        }
        let s = drying_sim.snapshot();
        if s.wetness > max_wet {
            max_wet = s.wetness;
        }
        if s.crane.x < onsen.x - onsen.width * 0.5 {
            wet_before_onsen = s.wetness;
        }
        if s.crane.x > onsen.x + onsen.width * 0.6 {
            break;
        }
    }
    assert!(
        max_wet > 0.15,
        "expected to get wet in mist before reaching onsen (max_wet={max_wet})"
    );
    assert!(
        saw_dried,
        "expected DriedByHeat event when crossing onsen steam while wet"
    );
    assert!(
        drying_sim.snapshot().wetness < wet_before_onsen,
        "expected wetness to drop over onsen (before={wet_before_onsen}, after={})",
        drying_sim.snapshot().wetness
    );
}

#[test]
fn gate_pass_clean_streak_generous_hitbox_and_classic_crash_vs_zen_bounce() {
    let gate = Simulation::new(303, GameMode::Classic)
        .snapshot()
        .gates
        .first()
        .copied()
        .expect("first gate must be present");

    // 1) Clean center pass awards score, streak, and GatePassed { clean: true, streak: 1 }.
    let mut clean_sim = Simulation::with_config(
        303,
        GameMode::Classic,
        SimConfig {
            start_x: gate.x - 1.2,
            start_y: gate.gap_center_y + 0.1,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut gate_event = None;
    for _ in 0..80 {
        for ev in clean_sim.step(InputState::default()) {
            if let SimEvent::GatePassed { clean, streak } = *ev {
                gate_event = Some((clean, streak));
            }
        }
        if gate_event.is_some() {
            break;
        }
    }
    assert_eq!(gate_event, Some((true, 1)));
    let cs = clean_sim.snapshot();
    assert_eq!(cs.score, 1);
    assert_eq!(cs.stats.gates_passed, 1);
    assert_eq!(cs.stats.clean_passes, 1);
    assert_eq!(cs.stats.current_streak, 1);
    assert_eq!(cs.stats.best_streak, 1);
    assert!(cs.active);

    // 2) Generous hitbox: visual edge overlaps lintel, hitbox edge clears safely.
    const {
        assert!(CRANE_HITBOX_HALF_H < CRANE_VISUAL_HALF_H);
    }
    let edge_y = gate.gap_center_y + gate.gap_half_height - (CRANE_HITBOX_HALF_H + 0.02);
    assert!(
        edge_y + CRANE_VISUAL_HALF_H > gate.gap_center_y + gate.gap_half_height,
        "test setup must place visual edge past lintel while hitbox clears"
    );
    let mut edge_sim = Simulation::with_config(
        303,
        GameMode::Classic,
        SimConfig {
            start_x: gate.x - 0.8,
            start_y: edge_y,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut edge_passed = false;
    for _ in 0..60 {
        for ev in edge_sim.step(InputState::default()) {
            if matches!(ev, SimEvent::GatePassed { clean: false, .. }) {
                edge_passed = true;
            }
        }
    }
    assert!(
        edge_passed,
        "generous hitbox should allow non-clean pass without crash"
    );
    assert!(edge_sim.snapshot().active);
    assert_eq!(edge_sim.snapshot().score, 1);

    // 3) Solid Torii lintel hit: Classic crashes and stops advancing; Zen bounces and resets streak.
    let solid_y = gate.gap_center_y + gate.gap_half_height + 0.6;
    let mut classic_hit = Simulation::with_config(
        303,
        GameMode::Classic,
        SimConfig {
            start_x: gate.x - 0.8,
            start_y: solid_y,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut saw_crash = false;
    for _ in 0..60 {
        if classic_hit
            .step(InputState::default())
            .contains(&SimEvent::Crash)
        {
            saw_crash = true;
            break;
        }
    }
    assert!(saw_crash, "Classic solid gate hit must emit Crash");
    assert!(!classic_hit.snapshot().active);
    let frozen_tick = classic_hit.tick();
    classic_hit.step(InputState {
        pressed: false,
        flap_triggered: true,
    });
    assert_eq!(
        classic_hit.tick(),
        frozen_tick,
        "inactive simulation must not advance tick"
    );

    // In Zen, first build a streak of 1, then hit the next gate solidly.
    let mut zen_hit = Simulation::with_config(
        303,
        GameMode::Zen,
        SimConfig {
            start_x: gate.x - 0.8,
            start_y: gate.gap_center_y,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut saw_zen_bounce = false;
    for _ in 0..450 {
        let s = zen_hit.snapshot();
        // Once gate 1 is passed, dive or steer toward solid part of gate 2.
        let flap = s.stats.gates_passed >= 1 && s.crane.y < 9.2;
        if zen_hit
            .step(InputState {
                pressed: false,
                flap_triggered: flap,
            })
            .contains(&SimEvent::ZenBounce)
        {
            saw_zen_bounce = true;
            break;
        }
    }
    assert!(saw_zen_bounce, "Zen solid hit must emit ZenBounce");
    let zs = zen_hit.snapshot();
    assert!(zs.active, "Zen must remain active after bounce");
    assert_eq!(
        zs.stats.current_streak, 0,
        "Zen bounce must reset current streak"
    );
    assert!(zs.stats.best_streak >= 1, "best streak should be preserved");

    // 4) Steep water impact crashes in Classic and bounces in Zen.
    let mut water_classic = Simulation::with_config(
        303,
        GameMode::Classic,
        SimConfig {
            start_y: 4.5,
            ..SimConfig::default()
        },
    );
    let mut water_crashed = false;
    for _ in 0..300 {
        if water_classic
            .step(InputState {
                pressed: true,
                flap_triggered: false,
            })
            .contains(&SimEvent::Crash)
        {
            water_crashed = true;
            break;
        }
    }
    assert!(water_crashed, "steep dive into water in Classic must crash");

    // 5) DayPhase transitions at 20 gates (Day -> Sunset).
    let mut pilot = Simulation::new(404, GameMode::Classic);
    assert_eq!(pilot.snapshot().day_phase, DayPhase::Day);
    let mut saw_phase_change = false;
    for _ in 0..9000 {
        let s = pilot.snapshot();
        let target_y = s
            .gates
            .iter()
            .find(|g| !g.passed)
            .map(|g| g.gap_center_y)
            .unwrap_or(5.0);
        let flap = s.crane.y < target_y - 0.15 && s.crane.vy < 0.8;
        let evs = pilot.step(InputState {
            pressed: false,
            flap_triggered: flap,
        });
        if evs.contains(&SimEvent::DayPhaseChanged) {
            saw_phase_change = true;
            break;
        }
    }
    let ps = pilot.snapshot();
    assert!(
        saw_phase_change,
        "expected DayPhaseChanged at 20 gates (passed={})",
        ps.stats.gates_passed
    );
    assert_eq!(ps.day_phase, DayPhase::Sunset);
}

#[test]
fn day_phase_cycles_infinitely_every_twenty_gates() {
    assert_eq!(GATES_PER_DAY_PHASE, 20);
    assert_eq!(DAY_CYCLE_GATES, 80);

    assert_eq!(DayPhase::default(), DayPhase::Day);
    assert_eq!(DayPhase::Day.as_str(), "day");
    assert_eq!(DayPhase::Sunset.as_str(), "sunset");
    assert_eq!(DayPhase::Night.as_str(), "night");
    assert_eq!(DayPhase::Dawn.as_str(), "dawn");

    let expected_ranges = [
        (0..=19, DayPhase::Day),
        (20..=39, DayPhase::Sunset),
        (40..=59, DayPhase::Night),
        (60..=79, DayPhase::Dawn),
        (80..=99, DayPhase::Day),
        (100..=119, DayPhase::Sunset),
    ];
    for (range, expected) in expected_ranges {
        for gates in range {
            assert_eq!(
                DayPhase::from_gates(gates),
                expected,
                "gates={gates} should map to {expected:?}"
            );
        }
    }

    // Fly through a full 4-phase loop back to Day and record each DayPhaseChanged transition.
    let mut pilot = Simulation::new(404, GameMode::Zen);
    let mut transitions = Vec::new();
    for _ in 0..40_000 {
        let s = pilot.snapshot();
        let target_y = s
            .gates
            .iter()
            .find(|g| !g.passed)
            .map(|g| g.gap_center_y)
            .unwrap_or(5.0);
        let flap = s.crane.y < target_y - 0.15 && s.crane.vy < 0.8;
        let evs = pilot.step(InputState {
            pressed: false,
            flap_triggered: flap,
        });
        if evs.contains(&SimEvent::DayPhaseChanged) {
            let after = pilot.snapshot();
            transitions.push((after.stats.gates_passed, after.day_phase));
            if transitions.len() == 4 {
                break;
            }
        }
    }
    assert_eq!(
        transitions,
        vec![
            (20, DayPhase::Sunset),
            (40, DayPhase::Night),
            (60, DayPhase::Dawn),
            (80, DayPhase::Day),
        ],
        "expected full infinite cycle transitions Day -> Sunset -> Night -> Dawn -> Day"
    );
}

#[test]
fn wake_turbulence_swings_lantern_and_bamboo_and_lantern_brush_never_kills() {
    let mut probe = Simulation::new(505, GameMode::Classic);
    let mut lantern = None;
    let mut bamboo = None;
    for t in 0..800 {
        let s = probe.snapshot();
        if lantern.is_none() {
            lantern = s.lanterns.first().copied();
        }
        if bamboo.is_none() {
            bamboo = s.bamboos.first().copied();
        }
        if lantern.is_some() && bamboo.is_some() {
            break;
        }
        probe.step(InputState {
            pressed: false,
            flap_triggered: t % 35 == 0,
        });
    }
    let lantern = lantern.expect("world must spawn lanterns");
    let bamboo = bamboo.expect("world must spawn bamboos");

    // 1) Direct fly-through of lantern in Classic emits LanternBrush once (cooldown) and stays active.
    let mut brush_sim = Simulation::with_config(
        505,
        GameMode::Classic,
        SimConfig {
            start_x: lantern.x - 1.2,
            start_y: lantern.y,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut brush_events = 0u32;
    let mut max_lantern_angle = 0.0f32;
    for _ in 0..80 {
        for ev in brush_sim.step(InputState::default()) {
            if *ev == SimEvent::LanternBrush {
                brush_events += 1;
            }
        }
        if let Some(l) = brush_sim
            .snapshot()
            .lanterns
            .iter()
            .find(|l| l.id == lantern.id)
        {
            max_lantern_angle = max_lantern_angle.max(l.angle.abs());
        }
    }
    assert_eq!(
        brush_events, 1,
        "expected a single LanternBrush event per lantern pass (cooldown)"
    );
    assert!(
        brush_sim.snapshot().active,
        "brushing a lantern must never kill in Classic"
    );
    assert_eq!(brush_sim.snapshot().stats.lanterns_brushed, 1);
    assert!(
        max_lantern_angle > 0.02,
        "lantern pendulum must swing after wake/brush, got max angle {max_lantern_angle}"
    );

    // 2) Nearby flyby bends bamboo stalk via wake turbulence.
    let mut bamboo_sim = Simulation::with_config(
        505,
        GameMode::Zen,
        SimConfig {
            start_x: bamboo.x - 1.2,
            start_y: bamboo.height * 0.75,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut max_sway = 0.0f32;
    for _ in 0..80 {
        bamboo_sim.step(InputState::default());
        if let Some(b) = bamboo_sim
            .snapshot()
            .bamboos
            .iter()
            .find(|b| b.id == bamboo.id)
        {
            max_sway = max_sway.max(b.sway_angle.abs());
        }
    }
    assert!(
        max_sway > 0.02,
        "bamboo stalk must bend from nearby flyby wake turbulence, got max sway {max_sway}"
    );
}

#[test]
fn lantern_and_bamboo_rebound_elastically_without_sticking_at_limits() {
    let mut probe = Simulation::new(505, GameMode::Classic);
    let mut lantern = None;
    let mut bamboo = None;
    for t in 0..800 {
        let s = probe.snapshot();
        if lantern.is_none() {
            lantern = s.lanterns.first().copied();
        }
        if bamboo.is_none() {
            bamboo = s.bamboos.first().copied();
        }
        if lantern.is_some() && bamboo.is_some() {
            break;
        }
        probe.step(InputState {
            pressed: false,
            flap_triggered: t % 35 == 0,
        });
    }
    let lantern = lantern.expect("world must spawn lanterns");
    let bamboo = bamboo.expect("world must spawn bamboos");

    // 1) High-speed brush on a lantern must not pin/stick it at the angle limit for many ticks,
    // and gravity must swing it back across center (sign change).
    let mut lantern_sim = Simulation::with_config(
        505,
        GameMode::Zen,
        SimConfig {
            start_x: lantern.x - 1.4,
            start_y: lantern.y,
            cruise_vx: 10.2,
            max_vx: 10.5,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut peak_pos = 0.0_f32;
    let mut peak_neg = 0.0_f32;
    let mut consecutive_pinned = 0u32;
    let mut max_consecutive_pinned = 0u32;
    let mut prev_angle = 0.0_f32;
    for _ in 0..320 {
        lantern_sim.step(InputState::default());
        if let Some(l) = lantern_sim
            .snapshot()
            .lanterns
            .iter()
            .find(|l| l.id == lantern.id)
        {
            peak_pos = peak_pos.max(l.angle);
            peak_neg = peak_neg.min(l.angle);
            if l.angle.abs() > 0.85 && (l.angle - prev_angle).abs() < 1e-4 {
                consecutive_pinned += 1;
                max_consecutive_pinned = max_consecutive_pinned.max(consecutive_pinned);
            } else {
                consecutive_pinned = 0;
            }
            prev_angle = l.angle;
        }
    }
    assert!(
        max_consecutive_pinned <= 2,
        "lantern must not stick at its angle limit (max_consecutive_pinned={max_consecutive_pinned})"
    );
    assert!(
        peak_pos > 0.25 && peak_neg < -0.05,
        "lantern should swing out and rebound past center under gravity (peak_pos={peak_pos}, peak_neg={peak_neg})"
    );

    // 2) High-speed flyby on bamboo must spring back across center without sticking at max sway.
    let mut bamboo_sim = Simulation::with_config(
        505,
        GameMode::Zen,
        SimConfig {
            start_x: bamboo.x - 1.4,
            start_y: bamboo.height * 0.7,
            cruise_vx: 10.2,
            max_vx: 10.5,
            gravity: 0.0,
            ..SimConfig::default()
        },
    );
    let mut b_peak_pos = 0.0_f32;
    let mut b_peak_neg = 0.0_f32;
    let mut b_pinned = 0u32;
    let mut b_max_pinned = 0u32;
    let mut prev_sway = 0.0_f32;
    for _ in 0..240 {
        bamboo_sim.step(InputState::default());
        if let Some(b) = bamboo_sim
            .snapshot()
            .bamboos
            .iter()
            .find(|b| b.id == bamboo.id)
        {
            b_peak_pos = b_peak_pos.max(b.sway_angle);
            b_peak_neg = b_peak_neg.min(b.sway_angle);
            if b.sway_angle.abs() > 0.40 && (b.sway_angle - prev_sway).abs() < 1e-4 {
                b_pinned += 1;
                b_max_pinned = b_max_pinned.max(b_pinned);
            } else {
                b_pinned = 0;
            }
            prev_sway = b.sway_angle;
        }
    }
    assert!(
        b_max_pinned <= 2,
        "bamboo must not stick at max sway limit (b_max_pinned={b_max_pinned})"
    );
    assert!(
        b_peak_pos > 0.15 && b_peak_neg < -0.05,
        "bamboo should bend and spring back past center (peak_pos={b_peak_pos}, peak_neg={b_peak_neg})"
    );
}

#[test]
fn soaked_max_wetness_adds_extra_sag_and_weakens_flap_without_killing() {
    let probe = Simulation::new(202, GameMode::Zen);
    let mist = probe
        .snapshot()
        .mist_zones
        .first()
        .copied()
        .expect("world generator must spawn mist zones");

    // Create two runs that both enter the mist zone: one reaches ~0.80 wetness (heavy, not soaked),
    // the other reaches 1.0 wetness (soaked). Compare flap lift and glide sag.
    let almost_cfg = SimConfig {
        start_x: mist.x - mist.width * 0.45,
        start_y: 6.5,
        mist_wet_rate: 1.95,
        ..SimConfig::default()
    };
    let soaked_cfg = SimConfig {
        start_x: mist.x - mist.width * 0.45,
        start_y: 6.5,
        mist_wet_rate: 3.6,
        ..SimConfig::default()
    };

    let mut almost = Simulation::with_config(202, GameMode::Classic, almost_cfg);
    let mut soaked = Simulation::with_config(202, GameMode::Classic, soaked_cfg);

    for _ in 0..55 {
        almost.step(InputState::default());
        soaked.step(InputState::default());
    }

    let w_almost = almost.snapshot().wetness;
    let w_soaked = soaked.snapshot().wetness;
    assert!(
        (0.65..0.90).contains(&w_almost),
        "expected almost-soaked wetness in 0.65..0.90, got {w_almost}"
    );
    assert!(
        w_soaked >= 0.99,
        "expected soaked wetness near 1.0, got {w_soaked}"
    );
    assert!(
        soaked.snapshot().active,
        "reaching max wetness must never instantly kill the crane"
    );

    let vy_before_almost = almost.snapshot().crane.vy;
    let vy_before_soaked = soaked.snapshot().crane.vy;
    almost.step(InputState {
        pressed: false,
        flap_triggered: true,
    });
    soaked.step(InputState {
        pressed: false,
        flap_triggered: true,
    });

    // Delta vy from flap at soaked (>= 0.95) should be noticeably weaker than linear mass scaling alone.
    // Linear mass ratio between 0.73 and 1.0 is ~1.182 vs 1.25 (~5.4% weaker). With Option A's 15% soaked
    // flap penalty, the soaked flap impulse should be at least 12% weaker.
    let lift_almost = almost.snapshot().crane.vy - vy_before_almost.max(0.0) * 0.25;
    let lift_soaked = soaked.snapshot().crane.vy - vy_before_soaked.max(0.0) * 0.25;
    assert!(
        lift_soaked < lift_almost * 0.88,
        "soaked paper should reduce flap lift by >= 12% vs wet-but-not-soaked (almost={lift_almost}, soaked={lift_soaked})"
    );
}

#[test]
fn replay_log_roundtrip_and_bit_exact_determinism() {
    let seed = daily_seed_utc(2026, 12, 23);
    let mut sim = Simulation::new(seed, GameMode::Classic);

    for t in 0..900 {
        let s = sim.snapshot();
        if !s.active {
            break;
        }
        let target_y = s
            .gates
            .iter()
            .find(|g| !g.passed)
            .map(|g| g.gap_center_y)
            .unwrap_or(5.0);
        let dive = (200..240).contains(&t) && s.crane.y > 4.5;
        let flap = !dive && (t % 42 == 0 || (s.crane.y < target_y - 0.25 && s.crane.vy < 0.2));
        sim.step(InputState {
            pressed: dive,
            flap_triggered: flap,
        });
    }

    let expected = sim.snapshot();
    let encoded = sim.replay_log().encode_bytes();
    assert!(
        encoded.len() < 1024,
        "compact replay log should stay well under 1KB for a 7.5s run (got {} bytes)",
        encoded.len()
    );
    let decoded = ReplayLog::decode_bytes(&encoded).expect("valid replay bytes must decode");
    let summary = replay::verify(seed, GameMode::Classic, &decoded);

    assert_eq!(summary.tick, expected.tick);
    assert_eq!(summary.score, expected.score);
    assert_eq!(summary.active, expected.active);
    assert_eq!(summary.crane_x.to_bits(), expected.crane.x.to_bits());
    assert_eq!(summary.crane_y.to_bits(), expected.crane.y.to_bits());
    assert_eq!(summary.crane_vx.to_bits(), expected.crane.vx.to_bits());
    assert_eq!(summary.crane_vy.to_bits(), expected.crane.vy.to_bits());
    assert_eq!(summary.wetness.to_bits(), expected.wetness.to_bits());

    // Malformed buffers must fail cleanly without panicking.
    assert!(ReplayLog::decode_bytes(&[]).is_err());
    assert!(ReplayLog::decode_bytes(b"NOPE12345678").is_err());
    let mut truncated = encoded;
    truncated.pop();
    assert!(ReplayLog::decode_bytes(&truncated).is_err());
}

#[test]
fn flapping_out_of_dive_smooths_pitch_lifts_cleanly_and_replays_bit_exact() {
    let seed = 777;
    let mut sim = Simulation::new(seed, GameMode::Zen);

    // Dive steeply downward to establish negative pitch and velocity.
    for _ in 0..35 {
        sim.step(InputState {
            pressed: true,
            flap_triggered: false,
        });
    }
    let before = sim.snapshot().crane;
    assert!(
        before.pitch < -0.5,
        "expected nose-down dive pitch before recovery, got {}",
        before.pitch
    );

    // Release dive and flap cleanly out of descent; verify smooth per-tick pitch change.
    let mut prev_pitch = before.pitch;
    let mut max_delta_pitch = 0.0_f32;
    let mut vy_tick_1 = 0.0_f32;
    for t in 0..24 {
        let flap = t == 0;
        sim.step(InputState {
            pressed: false,
            flap_triggered: flap,
        });
        let c = sim.snapshot().crane;
        if t == 0 {
            vy_tick_1 = c.vy;
        }
        let delta = (c.pitch - prev_pitch).abs();
        max_delta_pitch = max_delta_pitch.max(delta);
        assert!(
            delta < 0.16,
            "tick {t}: expected smooth pitch transition (|delta_pitch| < 0.16), got {delta} (prev={prev_pitch}, curr={})",
            c.pitch
        );
        prev_pitch = c.pitch;
    }

    let after = sim.snapshot().crane;
    assert!(
        after.y > before.y,
        "buoyant flap takeoff should lift crane above dive low point (before={}, after={})",
        before.y,
        after.y
    );
    assert!(
        vy_tick_1 > before.vy,
        "flap should deliver crisp immediate upward lift on tick 1"
    );
    assert!(
        max_delta_pitch > 0.05 && max_delta_pitch < 0.16,
        "pitch should animate responsively without snapping (max_delta_pitch={max_delta_pitch})"
    );

    // Verify replay determinism matches bit-for-bit via the public replay verifier.
    let expected = sim.snapshot();
    let encoded = sim.replay_log().encode_bytes();
    let decoded = ReplayLog::decode_bytes(&encoded).expect("replay should decode");
    let summary = replay::verify(seed, GameMode::Zen, &decoded);
    assert_eq!(summary.tick, expected.tick);
    assert_eq!(summary.crane_x.to_bits(), expected.crane.x.to_bits());
    assert_eq!(summary.crane_y.to_bits(), expected.crane.y.to_bits());
    assert_eq!(summary.crane_vx.to_bits(), expected.crane.vx.to_bits());
    assert_eq!(summary.crane_vy.to_bits(), expected.crane.vy.to_bits());
}
