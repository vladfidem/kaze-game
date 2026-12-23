# AGENTS.md — KAZE Engineering Handbook

Read this file together with [docs/GDD.md](docs/GDD.md) and [docs/AGENT_BRIEF.md](docs/AGENT_BRIEF.md) before editing code.

## Project Summary & Approved v1.0 Decisions

KAZE (working title; alternative: Orizuru) is a 2.5D aerodynamic arcade flight game built in Rust where the player guides a *washi* paper crane through a living Japanese diorama using one-input `Tap` + `Hold` controls.

Locked v1.0 decisions:

- **Render & window stack:** `wgpu` + `winit` with WebGL2 fallback for browsers (including iOS Safari and headless Chromium).
- **Wet paper mechanic:** `wetness: 0.0..1.0` — mist/rain darkens the paper and adds up to `+25%` mass in `Classic` (up to `+15%` in `Zen`); warm lantern updrafts and *onsen* steam dry it.
- **Game modes:** `Classic` (ranked: Endless + Daily Route keyed by UTC `YYYY-MM-DD`) and `Zen` (relaxing flight, soft bounce on solid hits, no game over).
- **Localization:** centralized bilingual `uk` / `en` dictionary in `crates/client/src/i18n.rs`. First-launch auto-detection maps `uk*` tags (`uk`, `uk-UA`, `uk_UA`) to `uk` and everything else to `en`. Manual `UA / EN` override persists locally (`localStorage` key `kaze.locale`) and takes precedence over auto-detection.
- **Leaderboard backend:** Cloudflare Workers + D1, deferred strictly to **M3**. Do **not** create `worker/` before M3.
- **Orientation:** adaptive `portrait` and `landscape` support from the start.

## Architecture & Module Seams

Design vocabulary follows `codebase-design`: **module**, **interface**, **depth**, **seam**, **adapter**, **leverage**, and **locality**.

| Path | Role | Depth & Seam Contract |
| --- | --- | --- |
| `crates/core` (`kaze-core`) | Deep pure-Rust simulation module | Zero GPU, OS, Web, Audio, or heavy-physics dependencies. Owns `FIXED_DT = 1.0 / 120.0`, tick-based time (`u64`), deterministic seeded PRNG (`seed: u64`), flight/wetness/mode rules, world generation, pendulums, and replay validation. External seam: `step(input: InputState)` returns/exposes an immutable `WorldSnapshot` (including `mode` and `wetness`) plus a `SimEvent` queue. |
| `crates/client` (`kaze-client`) | Thin read-only adapters | Sits on the `kaze-core` seam without mutating simulation state. Contains adapters for rendering (`wgpu` + `winit`), procedural audio, input (`pointerdown` flap, ~110–140 ms hold threshold for dive), local storage, `i18n.rs`, and minimal UI. |
| `web/` | Static web shell | `index.html` and `styles.css` hosting `#kaze-canvas` with mobile touch/viewport hygiene and Trunk asset tags. |
| `worker/` | Deferred (M3 only) | Cloudflare Workers + D1 leaderboard API and optional WASM replay check. Must not exist before M3. |

Key invariants:

- **One-way flow:** `kaze-core` never depends on `kaze-client` or `worker`. Rendering and audio only read `WorldSnapshot` and `SimEvent`.
- **High leverage & locality:** physics rules, hitboxes, PRNG, and replay determinism live solely inside `kaze-core` so host tests, Web WASM, future mobile builds, and M3 server replay validation all exercise the exact same interface.
- **Determinism:** no `SystemTime::now()` or ambient randomness inside `kaze-core`; clamp frame delta (`raw_dt.min(0.05)`) in the client accumulator to prevent spiral-of-death lag spikes and reset on pause/visibility change.
- **Two-adapter discipline:** keep seams minimal and real (e.g., native vs `wasm32` storage/canvas/audio, `sRGB` vs non-`sRGB` surface clear color). Do not add speculative abstractions.

## TDD Workflow

Follow red -> green vertical slices for behavior in `crates/core` and pure client modules (`i18n`, color conversion, input thresholds):

1. **Agree the seam first:** state which public interface is under test before writing tests. Tests cross the public seam, never private internals.
2. **One vertical slice at a time:** write one failing behavioral test -> implement only enough code to pass -> repeat. Avoid horizontal slicing (bulk test suites written ahead of implementation).
3. **Avoid anti-patterns:** no tautological assertions that recompute the expected value the same way as the implementation, and no implementation-coupled tests that break on internal refactors. Expected values come from the spec or known-good literals.
4. **Keep refactoring separate:** do not fold broad refactoring into the red -> green cycle; handle it during review.

## Git Flow Policy

- `main`: release-only branch. Every merge into `main` bumps SemVer and creates an annotated tag `vX.Y.Z`.
- `develop`: integration branch for completed milestone work.
- Working branches: branch off `develop` using `feat/`, `fix/`, `chore/`, or `docs/` (for example, `feat/m0-bootstrap`).
- Commits: focused **Conventional Commits** (`feat(core): ...`, `fix(client): ...`, `docs: ...`, `chore: ...`).
- Never push, publish, deploy, or advance to a later milestone without explicit user approval.

## Local Verification Commands

Run from the repository root (ensure `/Users/vladis43/.cargo/bin` is on `PATH` if `cargo`/`rustup` are not already exposed):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p kaze-client --target wasm32-unknown-unknown
trunk build
trunk serve
```

- `trunk build` compiles the WASM bundle into `dist/` (ignored by Git).
- `trunk serve` runs a local dev server for interactive browser testing.
- Visual/browser checks should verify both desktop (`1280x720`) and mobile portrait (`390x844`) viewports with zero console errors.

## Non-Negotiable Rules

- **Aesthetic guardrails:** warm *washi* / *ukiyo-e* / Ghibli palette only. Zero neon, cyberpunk, dark-acid, or sci-fi visuals. See [DESIGN.md](DESIGN.md).
- **No heavy physics crates:** never add `rapier`, `box2d`, `bullet`, or similar engines. Aerodynamics and pendulums are written directly in `crates/core`.
- **No premature name gate:** do not block the first flight behind a player-name input form. Prompt after a run (e.g., >= 3 gates) or on first leaderboard open.
- **Player-generous hitboxes:** keep the crane hitbox 15–25% smaller than its visual wing edges.
- **Offline-safe play:** audio unlock occurs only on first user gesture and failures never crash the game; unavailable storage or leaderboard backend must degrade gracefully.
- **No unapproved tooling/skills:** do not install additional skills or packages without explicit user approval.
- **Milestone gate:** M0 creates the workspace, `i18n.rs`, `AGENTS.md`, `DESIGN.md`, and cream `#F4EDE1` canvas; M1 aerodynamics and M3 `worker/` must wait for their respective milestones.
