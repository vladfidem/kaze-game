import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createWorker } from "../src/index.ts";
import type { D1DatabaseLike, D1StatementLike, LeaderboardEntryRow } from "../src/index.ts";

interface StoredRun extends LeaderboardEntryRow {
  id: string;
  route_type: "daily" | "endless";
  seed: string;
  max_speed: number;
  elapsed_ticks: number;
  replay_b64: string | null;
}

class InMemoryD1 implements D1DatabaseLike {
  readonly rows: StoredRun[] = [];
  failNext = false;

  prepare(query: string): D1StatementLike {
    const db = this;
    const normalized = query.replace(/\s+/g, " ").trim().toUpperCase();
    let params: unknown[] = [];

    const statement: D1StatementLike = {
      bind(...values: unknown[]): D1StatementLike {
        params = values;
        return statement;
      },
      async run(): Promise<{ success: boolean }> {
        if (db.failNext) {
          db.failNext = false;
          throw new Error("simulated d1 write failure");
        }
        if (normalized.startsWith("INSERT INTO RUNS")) {
          const [
            id,
            player_name,
            route_type,
            route_date,
            seed,
            score,
            clean_gates,
            best_streak,
            distance,
            max_speed,
            elapsed_ticks,
            replay_b64,
            created_at,
          ] = params;
          db.rows.push({
            id: String(id),
            player_name: String(player_name),
            route_type: route_type as "daily" | "endless",
            route_date: route_date === null ? null : String(route_date),
            seed: String(seed),
            score: Number(score),
            clean_gates: Number(clean_gates),
            best_streak: Number(best_streak),
            distance: Number(distance),
            max_speed: Number(max_speed),
            elapsed_ticks: Number(elapsed_ticks),
            replay_b64: replay_b64 === null ? null : String(replay_b64),
            created_at: String(created_at),
          });
          return { success: true };
        }
        throw new Error(`Unsupported SQL run: ${query}`);
      },
      async all<T = Record<string, unknown>>(): Promise<{ results: T[] }> {
        if (db.failNext) {
          db.failNext = false;
          throw new Error("simulated d1 read failure");
        }
        let filtered = [...db.rows];
        if (normalized.includes("WHERE ROUTE_TYPE = 'DAILY' AND ROUTE_DATE = ?")) {
          const targetDate = String(params[0]);
          filtered = filtered.filter(
            (r) => r.route_type === "daily" && r.route_date === targetDate,
          );
        }
        filtered.sort((a, b) => {
          if (b.score !== a.score) return b.score - a.score;
          if (b.clean_gates !== a.clean_gates) return b.clean_gates - a.clean_gates;
          return a.created_at.localeCompare(b.created_at);
        });
        if (normalized.includes("PARTITION BY LOWER(PLAYER_NAME)") && normalized.includes("WHERE RN = 1")) {
          const seen = new Set<string>();
          filtered = filtered.filter((r) => {
            const key = r.player_name.toLowerCase();
            if (seen.has(key)) return false;
            seen.add(key);
            return true;
          });
        }
        const results = filtered.slice(0, 10).map((r) => ({
          player_name: r.player_name,
          score: r.score,
          clean_gates: r.clean_gates,
          best_streak: r.best_streak,
          distance: r.distance,
          route_date: r.route_date,
          created_at: r.created_at,
        })) as T[];
        return { results };
      },
    };
    return statement;
  }
}

function makeValidRun(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    mode: "classic",
    player_name: "Олена",
    route_type: "endless",
    route_date: null,
    seed: "1234567890123456789",
    score: 12,
    clean_gates: 6,
    best_streak: 4,
    distance: 142.5,
    max_speed: 9.8,
    elapsed_ticks: 12 * 180,
    replay_b64: "S1pSUAEAAAAAAAAAAAA=",
    ...overrides,
  };
}

function postJson(
  path: string,
  body: unknown,
  headers: Record<string, string> = {},
): Request {
  return new Request(`https://kaze.example${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "CF-Connecting-IP": "203.0.113.10",
      ...headers,
    },
    body: JSON.stringify(body),
  });
}

describe("kaze-leaderboard worker", () => {
  it("responds to GET /health with ok: true and CORS headers", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();
    const res = await worker.fetch(new Request("https://kaze.example/health"), { DB: db });
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
    assert.deepEqual(await res.json(), { ok: true });
  });

  it("handles OPTIONS CORS preflight requests", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();
    for (const path of ["/runs", "/leaderboard"]) {
      const res = await worker.fetch(
        new Request(`https://kaze.example${path}`, { method: "OPTIONS" }),
        { DB: db },
      );
      assert.equal(res.status, 204);
      assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
      assert.match(res.headers.get("Access-Control-Allow-Methods") ?? "", /POST/);
      assert.match(res.headers.get("Access-Control-Allow-Methods") ?? "", /GET/);
    }
  });

  it("accepts valid Endless and Daily Classic runs (including Unicode names)", async () => {
    const db = new InMemoryD1();
    const worker = createWorker({ now: () => Date.parse("2026-12-23T12:00:00.000Z") });

    const endlessRes = await worker.fetch(postJson("/runs", makeValidRun()), { DB: db });
    assert.equal(endlessRes.status, 201);
    const endlessBody = (await endlessRes.json()) as Record<string, unknown>;
    assert.equal(endlessBody.ok, true);
    assert.equal(typeof endlessBody.id, "string");
    assert.equal(endlessBody.score, 12);
    assert.equal(endlessBody.route_type, "endless");

    const dailyRes = await worker.fetch(
      postJson(
        "/runs",
        makeValidRun({
          player_name: "  Кирило   Вітер  ",
          route_type: "daily",
          route_date: "2026-12-23",
          seed: 424242,
          score: 20,
          clean_gates: 10,
          best_streak: 7,
          elapsed_ticks: 20 * 140,
        }),
      ),
      { DB: db },
    );
    assert.equal(dailyRes.status, 201);
    const dailyBody = (await dailyRes.json()) as Record<string, unknown>;
    assert.equal(dailyBody.ok, true);
    assert.equal(dailyBody.score, 20);
    assert.equal(dailyBody.route_type, "daily");
    assert.equal(db.rows.length, 2);
    assert.equal(db.rows[1].player_name, "Кирило Вітер");
    assert.equal(db.rows[1].route_date, "2026-12-23");
  });

  it("rejects Zen and non-classic runs with 400", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();

    for (const mode of ["zen", "Zen", "practice", "", null, 123]) {
      const res = await worker.fetch(postJson("/runs", makeValidRun({ mode })), { DB: db });
      assert.equal(res.status, 400);
      const body = (await res.json()) as Record<string, unknown>;
      assert.equal(body.ok, false);
      assert.equal(body.error, "classic_mode_only");
    }
    assert.equal(db.rows.length, 0);
  });

  it("rejects invalid player names", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();

    const invalidNames = [
      "",
      "   ",
      "A".repeat(21),
      "Я".repeat(21),
      "bad\nname",
      "bad\u0000name",
      "bad\u007fname",
      42,
    ];
    for (const player_name of invalidNames) {
      const res = await worker.fetch(
        postJson("/runs", makeValidRun({ player_name })),
        { DB: db },
      );
      assert.equal(res.status, 400, `expected 400 for name ${JSON.stringify(player_name)}`);
    }

    // Exactly 20 Ukrainian code points should succeed.
    const okRes = await worker.fetch(
      postJson("/runs", makeValidRun({ player_name: "Я".repeat(20) })),
      { DB: db },
    );
    assert.equal(okRes.status, 201);
  });

  it("rejects invalid route_type and route_date values", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();

    const cases: Array<Record<string, unknown>> = [
      { route_type: "weekly" },
      { route_type: "daily", route_date: null },
      { route_type: "daily", route_date: "2026-13-01" },
      { route_type: "daily", route_date: "2026-02-31" },
      { route_type: "daily", route_date: "23-12-2026" },
      { route_type: "endless", route_date: "not-a-date" },
    ];
    for (const patch of cases) {
      const res = await worker.fetch(postJson("/runs", makeValidRun(patch)), { DB: db });
      assert.equal(res.status, 400, `expected 400 for ${JSON.stringify(patch)}`);
    }
  });

  it("rejects tampered/impossible metrics and oversized replay payloads", async () => {
    const db = new InMemoryD1();
    const worker = createWorker({ rateLimit: { maxRequests: 100, windowMs: 60_000 } });

    const badPayloads: Array<[string, Record<string, unknown>]> = [
      ["negative score", { score: -1 }],
      ["float score", { score: 2.5 }],
      ["non-finite score (null)", { score: null }],
      ["huge score", { score: 100_000, elapsed_ticks: 20_000_000 }],
      ["clean_gates > score", { score: 5, clean_gates: 6, elapsed_ticks: 1000 }],
      ["best_streak > score", { score: 5, best_streak: 6, elapsed_ticks: 1000 }],
      ["max_speed > 16.0", { max_speed: 16.01 }],
      ["negative max_speed", { max_speed: -1 }],
      ["negative distance", { distance: -0.1 }],
      ["elapsed_ticks too low", { score: 10, elapsed_ticks: 10 * 120 - 1 }],
      ["oversized replay_b64", { replay_b64: "A".repeat(16_388) }],
      ["invalid base64 replay", { replay_b64: "not!valid!" }],
      ["invalid seed string", { seed: "abc" }],
      ["negative seed", { seed: -5 }],
    ];

    for (const [label, patch] of badPayloads) {
      const res = await worker.fetch(postJson("/runs", makeValidRun(patch)), { DB: db });
      assert.equal(res.status, 400, `expected 400 for ${label}`);
    }

    // Oversized body beyond 32 KiB returns 413.
    const hugeBody = JSON.stringify(makeValidRun({ replay_b64: "A".repeat(35_000) }));
    const tooLargeRes = await worker.fetch(
      new Request("https://kaze.example/runs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "CF-Connecting-IP": "203.0.113.99",
        },
        body: hugeBody,
      }),
      { DB: db },
    );
    assert.equal(tooLargeRes.status, 413);
    assert.equal(db.rows.length, 0);
  });

  it("enforces per-IP sliding-window rate limiting and resets after window", async () => {
    const db = new InMemoryD1();
    let clock = Date.parse("2026-12-23T12:00:00.000Z");
    const worker = createWorker({ now: () => clock });

    for (let i = 0; i < 10; i++) {
      const score = 12 + i;
      const res = await worker.fetch(
        postJson(
          "/runs",
          makeValidRun({ score, elapsed_ticks: score * 180 }),
          { "CF-Connecting-IP": "198.51.100.7" },
        ),
        { DB: db },
      );
      assert.equal(res.status, 201, `request ${i + 1} should succeed`);
      clock += 1_000;
    }

    const blocked = await worker.fetch(
      postJson("/runs", makeValidRun(), { "CF-Connecting-IP": "198.51.100.7" }),
      { DB: db },
    );
    assert.equal(blocked.status, 429);
    assert.ok(Number(blocked.headers.get("Retry-After")) >= 1);

    // Different IP (via X-Forwarded-For fallback) is unaffected.
    const otherIp = await worker.fetch(
      new Request("https://kaze.example/runs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Forwarded-For": "198.51.100.88, 10.0.0.1",
        },
        body: JSON.stringify(makeValidRun()),
      }),
      { DB: db },
    );
    assert.equal(otherIp.status, 201);

    // Advance past 60s window for the first IP's oldest request.
    clock += 51_000;
    const recovered = await worker.fetch(
      postJson("/runs", makeValidRun(), { "CF-Connecting-IP": "198.51.100.7" }),
      { DB: db },
    );
    assert.equal(recovered.status, 201);
  });

  it("orders and caps GET /leaderboard for daily vs all-time top 10", async () => {
    const db = new InMemoryD1();
    let clock = Date.parse("2026-12-23T12:00:00.000Z");
    const worker = createWorker({
      now: () => clock,
      rateLimit: { maxRequests: 50, windowMs: 60_000 },
    });

    // Seed 12 daily runs on 2026-12-23.
    for (let i = 1; i <= 12; i++) {
      clock += 1000;
      const res = await worker.fetch(
        postJson(
          "/runs",
          makeValidRun({
            player_name: `Daily${i}`,
            route_type: "daily",
            route_date: "2026-12-23",
            score: i * 2,
            clean_gates: i,
            best_streak: i,
            elapsed_ticks: i * 2 * 130,
          }),
        ),
        { DB: db },
      );
      assert.equal(res.status, 201);
    }

    // Seed 1 daily run on a different date and 1 higher-scoring endless run.
    clock += 1000;
    await worker.fetch(
      postJson(
        "/runs",
        makeValidRun({
          player_name: "Yesterday",
          route_type: "daily",
          route_date: "2026-12-22",
          score: 99,
          clean_gates: 50,
          best_streak: 20,
          elapsed_ticks: 99 * 130,
        }),
      ),
      { DB: db },
    );

    clock += 1000;
    await worker.fetch(
      postJson(
        "/runs",
        makeValidRun({
          player_name: "EndlessChamp",
          route_type: "endless",
          route_date: null,
          score: 120,
          clean_gates: 60,
          best_streak: 25,
          elapsed_ticks: 120 * 130,
        }),
      ),
      { DB: db },
    );

    const dailyRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=daily&date=2026-12-23"),
      { DB: db },
    );
    assert.equal(dailyRes.status, 200);
    assert.equal(dailyRes.headers.get("Access-Control-Allow-Origin"), "*");
    const dailyBody = (await dailyRes.json()) as {
      ok: boolean;
      mode: string;
      date: string;
      entries: LeaderboardEntryRow[];
    };
    assert.equal(dailyBody.ok, true);
    assert.equal(dailyBody.mode, "daily");
    assert.equal(dailyBody.date, "2026-12-23");
    assert.equal(dailyBody.entries.length, 10);
    assert.equal(dailyBody.entries[0].player_name, "Daily12");
    assert.equal(dailyBody.entries[0].score, 24);
    assert.equal(dailyBody.entries[9].player_name, "Daily3");
    assert.deepEqual(Object.keys(dailyBody.entries[0]).sort(), [
      "best_streak",
      "clean_gates",
      "created_at",
      "distance",
      "player_name",
      "route_date",
      "score",
    ]);

    const allRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=all"),
      { DB: db },
    );
    assert.equal(allRes.status, 200);
    const allBody = (await allRes.json()) as {
      ok: boolean;
      mode: string;
      date: string | null;
      entries: LeaderboardEntryRow[];
    };
    assert.equal(allBody.ok, true);
    assert.equal(allBody.mode, "all");
    assert.equal(allBody.date, null);
    assert.equal(allBody.entries.length, 10);
    assert.equal(allBody.entries[0].player_name, "EndlessChamp");
    assert.equal(allBody.entries[0].score, 120);
    assert.equal(allBody.entries[1].player_name, "Yesterday");
    assert.equal(allBody.entries[2].player_name, "Daily12");

    // Tie-break by clean_gates DESC.
    clock += 1000;
    await worker.fetch(
      postJson(
        "/runs",
        makeValidRun({
          player_name: "CleanTie",
          route_type: "daily",
          route_date: "2026-12-23",
          score: 24,
          clean_gates: 24,
          best_streak: 24,
          elapsed_ticks: 24 * 130,
        }),
      ),
      { DB: db },
    );
    const dailyTieRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=daily&date=2026-12-23"),
      { DB: db },
    );
    const dailyTieBody = (await dailyTieRes.json()) as { entries: LeaderboardEntryRow[] };
    assert.equal(dailyTieBody.entries[0].player_name, "CleanTie");
    assert.equal(dailyTieBody.entries[1].player_name, "Daily12");
  });

  it("keeps only each player's single best score on daily and all-time leaderboards", async () => {
    const db = new InMemoryD1();
    let clock = Date.parse("2026-12-24T10:00:00.000Z");
    const worker = createWorker({
      now: () => clock,
      rateLimit: { maxRequests: 50, windowMs: 60_000 },
    });

    const runs = [
      { player_name: "Papoy", route_type: "daily", route_date: "2026-12-24", score: 1, clean_gates: 0, best_streak: 0 },
      { player_name: "Papoy", route_type: "daily", route_date: "2026-12-24", score: 17, clean_gates: 9, best_streak: 6 },
      { player_name: "papoy", route_type: "daily", route_date: "2026-12-24", score: 13, clean_gates: 5, best_streak: 4 },
      { player_name: "Олена", route_type: "daily", route_date: "2026-12-24", score: 10, clean_gates: 6, best_streak: 5 },
      { player_name: "Papoy", route_type: "endless", route_date: null, score: 21, clean_gates: 12, best_streak: 8 },
    ];

    for (const r of runs) {
      clock += 1000;
      const res = await worker.fetch(
        postJson(
          "/runs",
          makeValidRun({
            ...r,
            elapsed_ticks: Math.max(1, r.score) * 140,
          }),
        ),
        { DB: db },
      );
      assert.equal(res.status, 201);
    }

    const dailyRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=daily&date=2026-12-24"),
      { DB: db },
    );
    const dailyBody = (await dailyRes.json()) as { entries: LeaderboardEntryRow[] };
    assert.equal(dailyBody.entries.length, 2);
    assert.equal(dailyBody.entries[0].player_name, "Papoy");
    assert.equal(dailyBody.entries[0].score, 17);
    assert.equal(dailyBody.entries[1].player_name, "Олена");
    assert.equal(dailyBody.entries[1].score, 10);

    const allRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=all"),
      { DB: db },
    );
    const allBody = (await allRes.json()) as { entries: LeaderboardEntryRow[] };
    assert.equal(allBody.entries.length, 2);
    assert.equal(allBody.entries[0].player_name, "Papoy");
    assert.equal(allBody.entries[0].score, 21);
    assert.equal(allBody.entries[1].player_name, "Олена");
    assert.equal(allBody.entries[1].score, 10);
  });

  it("handles bad routes, methods, malformed JSON, invalid leaderboard params, and DB errors", async () => {
    const db = new InMemoryD1();
    const worker = createWorker();

    assert.equal(
      (await worker.fetch(new Request("https://kaze.example/unknown"), { DB: db })).status,
      404,
    );
    assert.equal(
      (await worker.fetch(new Request("https://kaze.example/runs"), { DB: db })).status,
      405,
    );
    assert.equal(
      (
        await worker.fetch(
          new Request("https://kaze.example/leaderboard", { method: "POST" }),
          { DB: db },
        )
      ).status,
      405,
    );
    assert.equal(
      (
        await worker.fetch(
          new Request("https://kaze.example/leaderboard?mode=bogus"),
          { DB: db },
        )
      ).status,
      400,
    );
    assert.equal(
      (
        await worker.fetch(
          new Request("https://kaze.example/leaderboard?mode=daily&date=2026-02-30"),
          { DB: db },
        )
      ).status,
      400,
    );
    assert.equal(
      (
        await worker.fetch(
          new Request("https://kaze.example/runs", {
            method: "POST",
            headers: { "Content-Type": "application/json", "CF-Connecting-IP": "192.0.2.1" },
            body: "{not valid json",
          }),
          { DB: db },
        )
      ).status,
      400,
    );

    db.failNext = true;
    const errRes = await worker.fetch(
      new Request("https://kaze.example/leaderboard?mode=all"),
      { DB: db },
    );
    assert.equal(errRes.status, 500);
    assert.deepEqual(await errRes.json(), { ok: false, error: "internal_error" });
  });
});
