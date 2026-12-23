# Deployment & Mobile Packaging Guide

This guide covers deploying the KAZE leaderboard API (`worker/`), the static web release (`dist/`), and preparing native iOS/Android wrappers that share `crates/core` and `crates/client::haptics`.

> **Offline safety:** Flight, local stats, and bilingual (`uk` / `en`) UI work fully offline without a deployed API. The leaderboard gracefully shows an offline notice when unreachable.

## 1. Cloudflare Workers + D1 Leaderboard (`worker/`)

Prerequisites: Node.js, Wrangler CLI (`npm i -g wrangler` or `npx wrangler`), and a Cloudflare account.

```sh
cd worker

# 1. Authenticate (one-time)
npx wrangler login

# 2. Create the D1 database and copy the returned database_id
npx wrangler d1 create kaze-leaderboard
```

Update `d1_databases[0].database_id` in [worker/wrangler.jsonc](../worker/wrangler.jsonc) with the UUID returned above.

```sh
# 3. Apply SQL schema migrations locally and remotely
npx wrangler d1 migrations apply kaze-leaderboard --local
npx wrangler d1 migrations apply kaze-leaderboard --remote

# 4. Run Worker unit tests before deploying
node --test tests/worker.test.ts

# 5. Deploy Worker
npx wrangler deploy
```

Smoke-test the deployed endpoint:

```sh
curl -sS "https://<your-worker-subdomain>.workers.dev/api/leaderboard?mode=daily"
```

## 2. Static Web Release (`dist/`)

Build the optimized WebAssembly bundle from the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p kaze-client --target wasm32-unknown-unknown
trunk build --release
```

Verify release artifacts inside `dist/`:

- `index.html`
- `manifest.webmanifest`
- `styles-*.css`
- `kaze-client-*.js` and `kaze-client-*_bg.wasm`

Before publishing to production with leaderboards enabled, set the API origin in [web/index.html](../web/index.html):

```html
<meta name="kaze-api-url" content="https://<your-worker-subdomain>.workers.dev" />
```

Deploy `dist/` to Cloudflare Pages (or any static HTTPS host serving `.wasm` as `application/wasm`):

```sh
npx wrangler pages deploy dist --project-name kaze-game
```

Post-deploy checks:

- `/manifest.webmanifest` returns HTTP `200` with valid JSON.
- No console errors on desktop (`1280x720`) or mobile portrait (`390x844`).
- `UA / EN` locale toggle persists across reload (`kaze.locale`).
- `prefers-reduced-motion: reduce` disables gentle haptic pulses and trims camera/petal motion.

## 3. iOS & Android Native Packaging Checklist

KAZE keeps deterministic simulation strictly inside `crates/core` (`kaze-core`) and pure event-to-pulse haptic mapping inside `crates/client::haptics::haptic_pattern_ms`.

- [ ] **Shared simulation core:** Reuse `crates/core` unchanged (zero platform/GPU dependencies, `FIXED_DT = 1.0 / 120.0`).
- [ ] **Shell option:** Choose Tauri v2 mobile / Capacitor (reusing `dist/` + WebGL2/WebGPU) or a native `winit` + `wgpu` binary (Metal on iOS, Vulkan on Android) linking `kaze-client`.
- [ ] **Tactile haptics adapter:** Map `haptics::strongest_haptic_ms(&events, reduced_motion)` directly to:
  - iOS: `UIImpactFeedbackGenerator` (`light` for `10–12 ms`, `medium` for `18 ms`, `heavy`/notification for `35 ms`).
  - Android: `VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE)` with `VIBRATE` permission.
- [ ] **Display & performance:** Keep DPR cap `<= 2.0`, test both portrait and landscape orientations, verify safe-area insets on notched/island devices.
- [ ] **Audio lifecycle:** Keep Web/OS audio session paused on background/interruption and unlocked only on first user gesture; never fail launch if audio hardware is busy.
- [ ] **Touch hygiene:** Verify single-tap flap (`pointerdown`) and ~110–140 ms hold dive have zero browser scroll, callout, or zoom interference.
- [ ] **Offline & privacy:** Confirm no first-launch name modal, offline play works cleanly without leaderboard access, and privacy manifest / data-safety forms reflect only optional leaderboard score + display name submission.
