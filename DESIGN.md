# DESIGN.md — KAZE Visual System

## Aesthetic Direction

KAZE is a quiet, tactile Japanese *washi* paper diorama inspired by *ukiyo-e* woodblock prints and Ghibli daylight. Every surface reads like folded handmade paper, weathered cedar, warm ink, and misty valley air. The game opens directly onto the live sky and horizon — the diorama itself is the hero, not a marketing panel or modal.

**Explicitly forbidden:**

- Neon, cyberpunk, dark-acid, or sci-fi glows and palettes.
- SaaS card kits (identical rounded cards, uniform grey drop shadows, decorative gradient washes).
- Tracked-out ALL-CAPS eyebrow labels above headings.
- Monospace stat pills or technical readout badges.
- Arrow-suffixed CTAs (`Play →`), spaced em-dash labels (`MODE — text`), or middle-dot meta strings (`A · B · C`).
- Single-word italic or accent-color gimmicks inside headlines.

## Color Tokens

Exact hex values match [docs/GDD.md](docs/GDD.md). Day phases transition smoothly with gate progress.

### Day-Phase Palettes

| Phase (gates) | Sky / mist gradient | Primary accent (torii) | Nature & shadows | Warm light |
| --- | --- | --- | --- | --- |
| Dawn Mist (`0–19`) | `#F4EDE1` to `#DCE5E2` | Vermilion `#C84B31` | Moss `#5D7A62`, Indigo `#4A5E7A` | `#FFF5E4` |
| Autumn Sunset (`20–44`) | `#F6CFA6` to `#E08E6D` | Deep Maple `#B83A2D` | Cedar `#6E5448`, Dusk `#3B3E52` | `#FFD28A` |
| Lantern Festival Night (`45+`) | `#1F2B46` to `#374B6E` | Lit Torii `#D45B3F` | Night Pine `#1D2F32` | Candle Glow `#FFB85C` |

### UI, Ink, Border & Wetness Tokens

| Token | Value | Role |
| --- | --- | --- |
| Sumi ink | `#2A2622` | Primary text and strong UI marks (never pure `#000` or tinted near-black `#0B0B0B`) |
| Muted ink | `#5C554C` | Secondary HUD labels and helper text |
| Washi surface | `#FAF5EC` | Light translucent overlays, pause panel, and settings sheet |
| Ema cedar border | `#C4A882` | Fine wooden hairline borders for plaques and *ema* score markers |
| Focus ring | `#C84B31` | Visible keyboard `:focus-visible` outline (`2px` solid with offset) |
| Wetness tint shift | Up to ~22% luminance drop at `wetness = 1.0` | Dampens crane paper into a heavier, cooler tone as mist/rain accumulates; restores warmth when dried by lanterns or *onsen* steam |

> **Color-space note:** In `wgpu`, clear and shader colors must be converted from sRGB to linear on sRGB surfaces and left normalized on non-sRGB surfaces (such as WebGL2 fallbacks) so `#F4EDE1` renders identically across WebGPU and WebGL2.

## Typography

Use two distinct families with full Cyrillic (`uk`) and Latin (`en`) coverage and clean offline system fallbacks (no blocking web-font downloads on first paint):

- **Display (title, phase banners, end-of-run mark):** warm serif stack — `"Iowan Old Style", "Palatino Linotype", "Book Antiqua", "Noto Serif", Georgia, serif`. Airy line-height (`1.2–1.35`).
- **HUD & controls (counters, buttons, settings, plaques):** humanist sans stack — `"Avenir Next", "Segoe UI", "Noto Sans", system-ui, -apple-system, sans-serif`. Always apply `font-variant-numeric: tabular-nums` on gate counts, distances, streaks, and leaderboard ranks so numbers never jitter mid-flight.

Copy rules:

- **Sentence case** everywhere (`Play`, `Pause`, `Save name`, `Classic`, `Zen`).
- **Active, concrete voice:** buttons state what happens; errors tell the player what failed and how to continue without apologizing or blocking flight.
- **Line length:** keep overlay prose under `60–72` characters (never past `80`).
- **Bilingual source of truth:** all strings live in `crates/client/src/i18n.rs` (`uk` and `en`), matching device locale (`uk* -> uk`, else `en`) with a persisted `UA / EN` switch in settings.

## Layout & Mobile Ergonomics

Full-bleed canvas fills `100dvw × 100dvh` with adaptive `portrait` and `landscape` framing. The camera preserves the visible vertical play corridor so narrow phones never crop torii tops or the water surface.

- **Crane offset:** positioned roughly `28–32%` from the left edge so the player's thumb never covers upcoming gates or wind ribbons.
- **Safe areas:** overlay controls respect `env(safe-area-inset-top)`, `env(safe-area-inset-right)`, `env(safe-area-inset-bottom)`, and `env(safe-area-inset-left)`.
- **Touch hygiene:** `<canvas>` uses `touch-action: none; user-select: none; -webkit-user-select: none; overscroll-behavior: none; overflow: hidden;` to prevent scrolling, pinch-zoom, text selection, and pull-to-refresh.
- **Input feel:** flap triggers on `pointerdown`; dive engages smoothly after a ~`110–140 ms` hold threshold so short rhythmic taps never misfire into a plunge.
- **Motion & keyboard accessibility:** respect `prefers-reduced-motion` (reduce camera shake and petal density); maintain visible `#C84B31` focus rings for every interactive HTML control.
- **No first-flight gate:** start directly into flight on `Play`. Prompt for a player name only on an *ema* cedar plaque after a run (e.g., >= 3 gates) or when opening the leaderboard.

### Wireframe Sketches

Landscape (`1280×720`):

```text
+------------------------------------------------------------------+
|  12                                                 [🔊] [⏸]    |
|                                                                  |
|                    /\                     [===]                  |
|            ~>  ---/  \---                  | |     (chōchin)     |
|                  (crane,                   | |        (_)        |
|                  ~30% X)                   | |                   |
| ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ |
|                          (water + ripples)                       |
+------------------------------------------------------------------+
```

Portrait (`390×844`):

```text
+----------------------------+
| 12               [🔊] [⏸] |
|    (safe-area inset)       |
|                            |
|                  [===]     |
|        /\         | |      |
|    ---/  \---     | |      |
|     (~30% X)      | |      |
|                            |
|   (thumb tap zone clear)   |
| ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ |
|     (water + ripples)      |
+----------------------------+
```

Alignment: score anchors left, quiet icon controls (mute, pause) anchor right, single-run summary plaques center cleanly over the misty diorama without dimming it into a black box.

## 2.5D Diorama Craft & Shaders

- **Camera:** perspective FOV ~`34–38°`, slight 3/4 side offset to reveal torii crossbeam depth, paper wing thickness, mountain parallax, and water reflections. Subtle lag and zoom-out during dives expand sightlines.
- **5 depth layers:**
  1. **Sky & distant mountains:** smooth phase gradient, hazy mountain silhouette, slow clouds.
  2. **Midground:** pagodas, shrine roofs, terraced hillsides, soft valley fog.
  3. **Gameplay plane:** vermilion torii gates, flexible bamboo groves, pendulum *chōchin* lanterns, steaming *onsen* springs, crane, and wind ribbons.
  4. **Water:** reflective pond plane with expanding rings from water-skim flight.
  5. **Foreground:** soft translucent pine branches and drifting sakura/maple petals near the lens.
- **Origami geometry & lighting:** low-poly paper crane with flat/faceted lighting so every fold catches directional light clearly, paired with procedural wing/tail flex tied to speed and stall flutter.
- **Washi grain:** subtle post-process fiber texture across the frame so flat surfaces feel printed on paper rather than plastic.
- **Soft glow only:** warm, restrained amber halo solely around evening lanterns and fireflies; no harsh full-screen bloom.

## Self-Critique Note

Warm cream (`#F4EDE1`) paired with a serif display face and warm red-clay (`#C84B31`) often appears as an AI default when slapped onto generic web apps. Here both choices are anchored directly in the brief's physical materials — unbleached *washi* paper and vermilion *torii* lacquer — rather than template styling. To stay unmistakably KAZE rather than a cream-and-terracotta SaaS page:

1. **Zero editorial chrome:** no ALL-CAPS eyebrows, hairline broadsheet grids, pill badges, or arrow-suffixed links appear anywhere in the HUD.
2. **One focal point:** the paper crane and upcoming vermilion gate carry all contrast; the HUD stays sparse (score plus two quiet controls) and lets the 3-phase sky do the emotional work.
3. **Physical UI metaphors:** leaderboards and name prompts borrow *ema* cedar plaques (`#FAF5EC` with `#C4A882` edge and `#2A2622` sumi ink) rather than grey-shadowed rounded cards.
4. **Adaptive warmth:** unlike static cream layouts, the palette actually travels into Autumn Sunset and Lantern Festival Night and darkens locally on the crane when damp.
