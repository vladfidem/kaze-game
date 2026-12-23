export const DEFAULT_MAX_REQUESTS = 10;
export const DEFAULT_WINDOW_MS = 60_000;
const MAX_TRACKED_KEYS = 4_096;

export interface RateLimitResult {
  allowed: boolean;
  remaining: number;
  retryAfterMs: number;
}

export interface RateLimiterOptions {
  maxRequests?: number;
  windowMs?: number;
  now?: () => number;
}

/**
 * Best-effort in-memory sliding-window rate limiter (per Worker isolate).
 * Pair with Cloudflare WAF Rate Limiting rules for global enforcement in production.
 */
export class SlidingWindowRateLimiter {
  readonly maxRequests: number;
  readonly windowMs: number;
  private readonly now: () => number;
  private readonly hits: Map<string, number[]>;

  constructor(options: RateLimiterOptions = {}) {
    this.maxRequests = options.maxRequests ?? DEFAULT_MAX_REQUESTS;
    this.windowMs = options.windowMs ?? DEFAULT_WINDOW_MS;
    this.now = options.now ?? Date.now;
    this.hits = new Map();
  }

  check(key: string): RateLimitResult {
    const currentTime = this.now();
    const cutoff = currentTime - this.windowMs;
    const timestamps = (this.hits.get(key) ?? []).filter((t) => t > cutoff);

    if (timestamps.length >= this.maxRequests) {
      this.hits.set(key, timestamps);
      const oldest = timestamps[0];
      const retryAfterMs = Math.max(0, oldest + this.windowMs - currentTime);
      return { allowed: false, remaining: 0, retryAfterMs };
    }

    timestamps.push(currentTime);
    this.hits.set(key, timestamps);

    if (this.hits.size > MAX_TRACKED_KEYS) {
      this.prune(cutoff);
    }

    return {
      allowed: true,
      remaining: Math.max(0, this.maxRequests - timestamps.length),
      retryAfterMs: 0,
    };
  }

  private prune(cutoff: number): void {
    for (const [key, timestamps] of this.hits.entries()) {
      const fresh = timestamps.filter((t) => t > cutoff);
      if (fresh.length === 0) {
        this.hits.delete(key);
      } else {
        this.hits.set(key, fresh);
      }
    }
  }
}

export function extractClientIp(request: Request): string {
  const cfIp = request.headers.get("CF-Connecting-IP");
  if (cfIp && cfIp.trim().length > 0) {
    return cfIp.trim();
  }
  const forwarded = request.headers.get("X-Forwarded-For");
  if (forwarded && forwarded.trim().length > 0) {
    const first = forwarded.split(",")[0]?.trim();
    if (first && first.length > 0) {
      return first;
    }
  }
  return "unknown";
}
