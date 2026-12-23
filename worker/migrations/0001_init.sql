-- KAZE leaderboard schema (Cloudflare D1 / SQLite)

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  player_name TEXT NOT NULL,
  route_type TEXT NOT NULL CHECK (route_type IN ('daily', 'endless')),
  route_date TEXT,
  seed TEXT NOT NULL,
  score INTEGER NOT NULL CHECK (score >= 0),
  clean_gates INTEGER NOT NULL CHECK (clean_gates >= 0 AND clean_gates <= score),
  best_streak INTEGER NOT NULL CHECK (best_streak >= 0 AND best_streak <= score),
  distance REAL NOT NULL CHECK (distance >= 0),
  max_speed REAL NOT NULL CHECK (max_speed >= 0 AND max_speed <= 16.0),
  elapsed_ticks INTEGER NOT NULL CHECK (elapsed_ticks >= 0),
  replay_b64 TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_daily_top
  ON runs (route_type, route_date, score DESC, clean_gates DESC, created_at ASC)
  WHERE route_type = 'daily';

CREATE INDEX IF NOT EXISTS idx_runs_all_top
  ON runs (score DESC, clean_gates DESC, created_at ASC);
