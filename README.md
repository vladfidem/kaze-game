# KAZE

KAZE is a 2.5D aerodynamic arcade flight game built in Rust (`wgpu` + `winit` + WebAssembly) where you guide a *washi* paper crane through a living Japanese diorama with one-input `Tap` + `Hold` controls.

## Aesthetic Philosophy

Every frame is crafted to read like folded handmade *washi* paper, weathered cedar, warm sumi ink, and misty valley air—inspired by *ukiyo-e* woodblock prints and Ghibli daylight. As you pass through torii gates, the diorama shifts smoothly across three day phases:

- **Dawn Mist (`0–19` gates):** `#F4EDE1` to `#DCE5E2`, vermilion torii `#C84B31`, moss `#5D7A62`
- **Autumn Sunset (`20–44` gates):** `#F6CFA6` to `#E08E6D`, deep maple `#B83A2D`, cedar `#6E5448`
- **Lantern Festival Night (`45+` gates):** `#1F2B46` to `#374B6E`, lit torii `#D45B3F`, candle glow `#FFB85C`

Zero neon, zero cyberpunk, zero dark-acid UI chrome. See [DESIGN.md](DESIGN.md) for the complete visual system.

## Key Features

- **Custom deterministic aerodynamics:** Soft paper gravity, lift tied to forward speed, dive/swoop energy conversion, stall flutter, horizontal wind breezes, *onsen*/lantern thermals, and ground-effect water skimming—written directly in `crates/core` without heavy physics engines.
- **Wet paper mechanic:** Mist and rain raise `wetness: 0.0..1.0`, darkening the crane's paper and adding up to `+25%` mass in `Classic` (`+15%` in `Zen`). Passing through warm lantern updrafts or *onsen* steam dries it again.
- **Two game modes & Daily Route:**
  - **Classic (ranked):** Supports `Endless` (fresh random seed) and `Daily` (shared UTC `YYYY-MM-DD` seed for all players).
  - **Zen (relaxing):** Soft bounce on solid hits, gentler wetness, no game over.
- **Living 2.5D diorama:** Low-poly faceted origami crane with procedural wing flex, vermilion torii gates, pendulum *chōchin* lanterns, swaying bamboo, reflective water ripples, drifting petals, *washi* fiber grain, and world-anchored cedar *ema* score markers.
- **Procedural Web Audio:** Synthesized on the fly with zero external MP3s—paper wing rustle (dampened when wet), velocity-mapped wind, *Hirajoshi* pentatonic *koto* plucks on clean gate passes, glass *fūrin* chimes, water skimming, and bamboo *shishi-odoshi* knocks. Unlocks cleanly on first user gesture and works offline.
- **Bilingual `uk` / `en` localization:** Auto-detects `uk*` locales on first launch (defaults to `en` otherwise) with a persisted `UA / EN` switch (`localStorage` key `kaze.locale`).
- **Adaptive & offline-safe:** Full-bleed `portrait` and `landscape` support, safe-area insets, `prefers-reduced-motion` awareness, optional gentle haptics, and zero premature name gate before first flight.

## Controls

| Action | Desktop | Mobile / Touch |
| --- | --- | --- |
| Flap wings | Tap `Space` / `↑` / `W` / `LMB` | Short tap anywhere on canvas |
| Fold wings & dive | Hold `Space` / `↑` / `W` / `LMB` (`~110–140 ms` threshold) | Hold finger on canvas |
| Swoop upward | Release key or mouse button | Release finger |
| Pause / Resume | `Esc` or `P` | Pause button (top right) |
| Toggle `Classic` / `Zen` | `M` | Mode button (top right) |
| Quick restart | `R` (or `Enter` after flight ends) | Restart button |

## Workspace Architecture

| Path | Role |
| --- | --- |
| `crates/core` (`kaze-core`) | Pure deterministic simulation (`FIXED_DT = 1.0 / 120.0`, tick-based `u64` time, seeded PRNG, flight/wetness/mode rules, world generation, pendulums, replay log). Zero GPU, OS, Web, or Audio dependencies. |
| `crates/client` (`kaze-client`) | Thin read-only adapters over `kaze-core`: `wgpu` + `winit` renderer (with WebGL2 fallback), procedural audio, input threshold handling, haptics mapping, local storage, `i18n.rs`, leaderboard client, and minimal DOM HUD. |
| `web/` | Static shell (`index.html`, `styles.css`, `manifest.webmanifest`) hosting `#kaze-canvas` with mobile touch/viewport hygiene and Trunk asset tags. |
| `worker/` | Cloudflare Workers + D1 leaderboard API (`Daily` & `All-Time` for `Classic`), SQL migrations, rate limiting, validation, and Node unit tests. |

One-way dependency flow: `kaze-core` never depends on `kaze-client` or `worker`. Rendering, HUD, and audio consume only immutable `WorldSnapshot` and `SimEvent` values.

## Local Verification & Build

Prerequisites: Rust stable (with `rustfmt`, `clippy`, and `wasm32-unknown-unknown` target), [`trunk`](https://trunkrs.dev/) (`v0.22.3`), and Node.js 22 (for Worker tests).

```sh
# Format, lint, and test Rust workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Check WASM compilation
cargo check -p kaze-client --target wasm32-unknown-unknown

# Run Cloudflare Worker unit tests
node --test worker/tests/worker.test.ts

# Build optimized release bundle into dist/
trunk build --release

# Serve locally for interactive playtesting
trunk serve
```

## Deployment (Cloudflare Workers + D1 + Pages + GitHub Actions)

The game runs completely offline out of the box—if no API URL is configured, the leaderboard gracefully displays an offline notice.

### GitHub Actions CI/CD (`.github/workflows/ci-deploy.yml`)

- **`check` job** runs on every push and pull request targeting `main` or `develop`: `cargo fmt`, `cargo clippy`, `cargo test`, `wasm32` check, `node --test worker/tests/worker.test.ts`, and `trunk build --release` (uploads `dist/` as the `kaze-dist` artifact).
- **`deploy` job** runs on pushes to `main` after `check` succeeds. If Cloudflare secrets are not configured yet, it logs a notice and exits cleanly so CI stays green.

Configure these in **GitHub Repository Settings → Secrets and variables → Actions**:

| Name | Type | Required for deploy | Purpose |
| --- | --- | --- | --- |
| `CLOUDFLARE_API_TOKEN` | Secret | Yes | Cloudflare API token with Workers Scripts, D1, and Pages edit permissions |
| `CLOUDFLARE_ACCOUNT_ID` | Secret | Yes | Your Cloudflare Account ID |
| `KAZE_API_URL` | Variable | Optional | Deployed Worker origin (e.g. `https://kaze-leaderboard.<subdomain>.workers.dev`), injected into `<meta name="kaze-api-url">` at build time |

### One-time Cloudflare setup

1. Create the D1 database and update `d1_databases[0].database_id` in [worker/wrangler.jsonc](worker/wrangler.jsonc):
   ```sh
   cd worker
   npx wrangler login
   npx wrangler d1 create kaze-leaderboard
   ```
2. Once `database_id` is no longer the placeholder `00000000-0000-0000-0000-000000000000`, pushing to `main` automatically applies remote D1 migrations, deploys `worker/` via Wrangler, and deploys `dist/` to Cloudflare Pages (`kaze-game`).

For manual deployment commands and the native iOS/Android packaging checklist, see [docs/DEPLOY_AND_MOBILE.md](docs/DEPLOY_AND_MOBILE.md).

## Documentation

- [DESIGN.md](DESIGN.md) — Visual tokens, typography, day-phase palettes, and mobile ergonomics
- [docs/GDD.md](docs/GDD.md) — Approved v1.0 game design document
- [docs/DEPLOY_AND_MOBILE.md](docs/DEPLOY_AND_MOBILE.md) — Manual deploy & mobile wrapper checklist
- [AGENTS.md](AGENTS.md) — Engineering conventions, module seams, and workflow rules
