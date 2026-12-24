import { SlidingWindowRateLimiter, extractClientIp } from "./rate_limit.ts";
import type { RateLimiterOptions } from "./rate_limit.ts";
import {
  MAX_BODY_BYTES,
  formatUtcDate,
  isValidDateString,
  validateRunSubmission,
} from "./validation.ts";
import type { LeaderboardMode } from "./validation.ts";

export interface D1StatementLike {
  bind(...values: unknown[]): D1StatementLike;
  all<T = Record<string, unknown>>(): Promise<{ results: T[] }>;
  run(): Promise<{ success: boolean }>;
}

export interface D1DatabaseLike {
  prepare(query: string): D1StatementLike;
}

export interface WorkerEnv {
  DB: D1DatabaseLike;
}

export interface LeaderboardEntryRow {
  player_name: string;
  score: number;
  clean_gates: number;
  best_streak: number;
  distance: number;
  route_date: string | null;
  created_at: string;
}

export interface WorkerOptions {
  rateLimit?: RateLimiterOptions;
  now?: () => number;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Access-Control-Max-Age": "86400",
};

function jsonResponse(
  body: unknown,
  status: number,
  extraHeaders: Record<string, string> = {},
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  });
}

async function readJsonWithLimit(
  request: Request,
  maxBytes: number,
): Promise<{ ok: true; data: unknown } | { ok: false; status: number; error: string }> {
  const contentLengthHeader = request.headers.get("Content-Length");
  if (contentLengthHeader !== null) {
    const contentLength = Number(contentLengthHeader);
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
      return { ok: false, status: 413, error: "payload_too_large" };
    }
  }

  if (!request.body) {
    return { ok: false, status: 400, error: "invalid_json" };
  }

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    totalBytes += value.byteLength;
    if (totalBytes > maxBytes) {
      await reader.cancel();
      return { ok: false, status: 413, error: "payload_too_large" };
    }
    chunks.push(value);
  }

  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  const text = new TextDecoder().decode(merged);
  try {
    return { ok: true, data: JSON.parse(text) };
  } catch {
    return { ok: false, status: 400, error: "invalid_json" };
  }
}

export function createWorker(options: WorkerOptions = {}) {
  const now = options.now ?? Date.now;
  const limiter = new SlidingWindowRateLimiter({
    ...options.rateLimit,
    now: options.rateLimit?.now ?? now,
  });

  return {
    async fetch(request: Request, env: WorkerEnv): Promise<Response> {
      const url = new URL(request.url);
      const path = url.pathname;
      const method = request.method.toUpperCase();

      if (method === "OPTIONS") {
        return new Response(null, { status: 204, headers: CORS_HEADERS });
      }

      try {
        if (path === "/health") {
          if (method !== "GET") {
            return jsonResponse({ ok: false, error: "method_not_allowed" }, 405);
          }
          return jsonResponse({ ok: true }, 200);
        }

        if (path === "/leaderboard") {
          if (method !== "GET") {
            return jsonResponse({ ok: false, error: "method_not_allowed" }, 405);
          }

          const rawMode = (url.searchParams.get("mode") ?? "all").trim().toLowerCase();
          if (rawMode !== "daily" && rawMode !== "all") {
            return jsonResponse({ ok: false, error: "invalid_mode" }, 400);
          }
          const mode: LeaderboardMode = rawMode;

          if (mode === "daily") {
            const rawDate = url.searchParams.get("date");
            const date = rawDate && rawDate.length > 0 ? rawDate : formatUtcDate(now());
            if (!isValidDateString(date)) {
              return jsonResponse({ ok: false, error: "invalid_date" }, 400);
            }

            const result = await env.DB.prepare(
              `SELECT player_name, score, clean_gates, best_streak, distance, route_date, created_at
               FROM (
                 SELECT player_name, score, clean_gates, best_streak, distance, route_date, created_at,
                        ROW_NUMBER() OVER (
                          PARTITION BY LOWER(player_name)
                          ORDER BY score DESC, clean_gates DESC, created_at ASC
                        ) AS rn
                 FROM runs
                 WHERE route_type = 'daily' AND route_date = ?
               )
               WHERE rn = 1
               ORDER BY score DESC, clean_gates DESC, created_at ASC
               LIMIT 10`,
            )
              .bind(date)
              .all<LeaderboardEntryRow>();

            return jsonResponse({ ok: true, mode, date, entries: result.results }, 200);
          }

          const result = await env.DB.prepare(
            `SELECT player_name, score, clean_gates, best_streak, distance, route_date, created_at
             FROM (
               SELECT player_name, score, clean_gates, best_streak, distance, route_date, created_at,
                      ROW_NUMBER() OVER (
                        PARTITION BY LOWER(player_name)
                        ORDER BY score DESC, clean_gates DESC, created_at ASC
                      ) AS rn
               FROM runs
             )
             WHERE rn = 1
             ORDER BY score DESC, clean_gates DESC, created_at ASC
             LIMIT 10`,
          ).all<LeaderboardEntryRow>();

          return jsonResponse({ ok: true, mode, date: null, entries: result.results }, 200);
        }

        if (path === "/runs") {
          if (method !== "POST") {
            return jsonResponse({ ok: false, error: "method_not_allowed" }, 405);
          }

          const ip = extractClientIp(request);
          const rate = limiter.check(ip);
          if (!rate.allowed) {
            const retryAfterSec = Math.max(1, Math.ceil(rate.retryAfterMs / 1000));
            return jsonResponse(
              { ok: false, error: "rate_limit_exceeded", retry_after_ms: rate.retryAfterMs },
              429,
              { "Retry-After": String(retryAfterSec) },
            );
          }

          const parsed = await readJsonWithLimit(request, MAX_BODY_BYTES);
          if (!parsed.ok) {
            return jsonResponse({ ok: false, error: parsed.error }, parsed.status);
          }

          const validated = validateRunSubmission(parsed.data);
          if (!validated.ok) {
            return jsonResponse({ ok: false, error: validated.error }, 400);
          }

          const run = validated.value;
          const id = crypto.randomUUID();
          const createdAt = new Date(now()).toISOString();

          await env.DB.prepare(
            `INSERT INTO runs (
               id, player_name, route_type, route_date, seed,
               score, clean_gates, best_streak, distance, max_speed,
               elapsed_ticks, replay_b64, created_at
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          )
            .bind(
              id,
              run.player_name,
              run.route_type,
              run.route_date,
              run.seed,
              run.score,
              run.clean_gates,
              run.best_streak,
              run.distance,
              run.max_speed,
              run.elapsed_ticks,
              run.replay_b64,
              createdAt,
            )
            .run();

          console.log(
            JSON.stringify({
              message: "run_recorded",
              id,
              route_type: run.route_type,
              route_date: run.route_date,
              score: run.score,
            }),
          );

          return jsonResponse(
            {
              ok: true,
              id,
              score: run.score,
              route_type: run.route_type,
            },
            201,
          );
        }

        return jsonResponse({ ok: false, error: "not_found" }, 404);
      } catch (err) {
        console.error(
          JSON.stringify({
            message: "request_failed",
            method,
            path,
            error: err instanceof Error ? err.message : String(err),
          }),
        );
        return jsonResponse({ ok: false, error: "internal_error" }, 500);
      }
    },
  };
}

export default createWorker();
