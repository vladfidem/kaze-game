export const TICKS_PER_SECOND = 120;
export const MIN_TICKS_PER_GATE = 120;
export const MAX_ALLOWED_SPEED = 16.0;
export const MAX_SCORE = 10_000;
export const MAX_DISTANCE = 1_000_000;
export const MAX_REPLAY_B64_LEN = 16_384;
export const MAX_NAME_CODE_POINTS = 20;
export const MAX_BODY_BYTES = 32_768;

const MAX_U64 = 18_446_744_073_709_551_615n;
const DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;
const UINT_RE = /^\d+$/;
const BASE64_RE = /^[A-Za-z0-9+/]*={0,2}$/;

export type RouteType = "daily" | "endless";
export type LeaderboardMode = "daily" | "all";

export interface ValidatedRun {
  player_name: string;
  route_type: RouteType;
  route_date: string | null;
  seed: string;
  score: number;
  clean_gates: number;
  best_streak: number;
  distance: number;
  max_speed: number;
  elapsed_ticks: number;
  replay_b64: string | null;
}

export type ValidationResult<T> =
  | { ok: true; value: T }
  | { ok: false; error: string };

function hasControlChar(value: string): boolean {
  for (const ch of value) {
    const code = ch.codePointAt(0);
    if (code === undefined) {
      continue;
    }
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f)) {
      return true;
    }
  }
  return false;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isValidDateString(raw: string): boolean {
  const match = DATE_RE.exec(raw);
  if (!match) {
    return false;
  }
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (month < 1 || month > 12 || day < 1 || day > 31) {
    return false;
  }
  const dt = new Date(Date.UTC(year, month - 1, day));
  return (
    dt.getUTCFullYear() === year &&
    dt.getUTCMonth() === month - 1 &&
    dt.getUTCDate() === day
  );
}

export function formatUtcDate(timestampMs: number): string {
  return new Date(timestampMs).toISOString().slice(0, 10);
}

function validatePlayerName(raw: unknown): ValidationResult<string> {
  if (typeof raw !== "string") {
    return { ok: false, error: "invalid_player_name" };
  }
  if (hasControlChar(raw)) {
    return { ok: false, error: "invalid_player_name" };
  }
  const normalized = raw.trim().replace(/\s+/g, " ");
  const len = Array.from(normalized).length;
  if (len < 1 || len > MAX_NAME_CODE_POINTS) {
    return { ok: false, error: "invalid_player_name" };
  }
  return { ok: true, value: normalized };
}

function validateSeed(raw: unknown): ValidationResult<string> {
  if (typeof raw === "number") {
    if (!Number.isFinite(raw) || !Number.isInteger(raw) || raw < 0 || !Number.isSafeInteger(raw)) {
      return { ok: false, error: "invalid_seed" };
    }
    return { ok: true, value: String(raw) };
  }
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!UINT_RE.test(trimmed)) {
      return { ok: false, error: "invalid_seed" };
    }
    const parsed = BigInt(trimmed);
    if (parsed < 0n || parsed > MAX_U64) {
      return { ok: false, error: "invalid_seed" };
    }
    return { ok: true, value: parsed.toString() };
  }
  return { ok: false, error: "invalid_seed" };
}

function validateNonNegativeInt(
  raw: unknown,
  error: string,
  max: number = Number.MAX_SAFE_INTEGER,
): ValidationResult<number> {
  if (typeof raw !== "number" || !Number.isFinite(raw) || !Number.isInteger(raw)) {
    return { ok: false, error };
  }
  if (raw < 0 || raw > max) {
    return { ok: false, error };
  }
  return { ok: true, value: raw };
}

function validateFiniteNonNegative(
  raw: unknown,
  error: string,
  max: number,
): ValidationResult<number> {
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 0 || raw > max) {
    return { ok: false, error };
  }
  return { ok: true, value: raw };
}

function validateReplay(raw: unknown): ValidationResult<string | null> {
  if (raw === undefined || raw === null) {
    return { ok: true, value: null };
  }
  if (typeof raw !== "string") {
    return { ok: false, error: "invalid_replay" };
  }
  if (raw.length === 0) {
    return { ok: true, value: null };
  }
  if (raw.length > MAX_REPLAY_B64_LEN) {
    return { ok: false, error: "replay_too_large" };
  }
  if (raw.length % 4 !== 0 || !BASE64_RE.test(raw)) {
    return { ok: false, error: "invalid_replay" };
  }
  return { ok: true, value: raw };
}

export function validateRunSubmission(payload: unknown): ValidationResult<ValidatedRun> {
  if (!isPlainObject(payload)) {
    return { ok: false, error: "invalid_payload" };
  }

  // Only Classic mode is ranked. Reject Zen or anything else.
  if (typeof payload.mode !== "string" || payload.mode.trim().toLowerCase() !== "classic") {
    return { ok: false, error: "classic_mode_only" };
  }

  const nameResult = validatePlayerName(payload.player_name);
  if (!nameResult.ok) {
    return nameResult;
  }

  const routeTypeRaw = payload.route_type;
  if (routeTypeRaw !== "daily" && routeTypeRaw !== "endless") {
    return { ok: false, error: "invalid_route_type" };
  }
  const routeType: RouteType = routeTypeRaw;

  let routeDate: string | null = null;
  if (payload.route_date !== undefined && payload.route_date !== null && payload.route_date !== "") {
    if (typeof payload.route_date !== "string" || !isValidDateString(payload.route_date)) {
      return { ok: false, error: "invalid_route_date" };
    }
    routeDate = payload.route_date;
  } else if (routeType === "daily") {
    return { ok: false, error: "missing_route_date" };
  }

  const seedResult = validateSeed(payload.seed);
  if (!seedResult.ok) {
    return seedResult;
  }

  const scoreResult = validateNonNegativeInt(payload.score, "invalid_score", MAX_SCORE);
  if (!scoreResult.ok) {
    return scoreResult;
  }
  const score = scoreResult.value;

  const cleanResult = validateNonNegativeInt(payload.clean_gates, "invalid_clean_gates", score);
  if (!cleanResult.ok) {
    return cleanResult;
  }

  const streakResult = validateNonNegativeInt(payload.best_streak, "invalid_best_streak", score);
  if (!streakResult.ok) {
    return streakResult;
  }

  const distanceResult = validateFiniteNonNegative(payload.distance, "invalid_distance", MAX_DISTANCE);
  if (!distanceResult.ok) {
    return distanceResult;
  }

  const speedResult = validateFiniteNonNegative(payload.max_speed, "invalid_max_speed", MAX_ALLOWED_SPEED);
  if (!speedResult.ok) {
    return speedResult;
  }

  const ticksResult = validateNonNegativeInt(payload.elapsed_ticks, "invalid_elapsed_ticks");
  if (!ticksResult.ok) {
    return ticksResult;
  }
  if (ticksResult.value < score * MIN_TICKS_PER_GATE) {
    return { ok: false, error: "elapsed_ticks_too_low" };
  }

  const replayResult = validateReplay(payload.replay_b64);
  if (!replayResult.ok) {
    return replayResult;
  }

  return {
    ok: true,
    value: {
      player_name: nameResult.value,
      route_type: routeType,
      route_date: routeDate,
      seed: seedResult.value,
      score,
      clean_gates: cleanResult.value,
      best_streak: streakResult.value,
      distance: distanceResult.value,
      max_speed: speedResult.value,
      elapsed_ticks: ticksResult.value,
      replay_b64: replayResult.value,
    },
  };
}
