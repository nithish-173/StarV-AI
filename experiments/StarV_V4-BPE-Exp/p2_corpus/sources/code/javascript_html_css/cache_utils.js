export function partitionByPredicate(items, predicate) {
  const matched = [];
  const remaining = [];
  for (const item of items) {
    if (predicate(item)) {
      matched.push(item);
    } else {
      remaining.push(item);
    }
  }
  return { matched, remaining };
}

export function buildRetryBackoffMs(attempt, baseMs = 200, maxMs = 8000) {
  const safeAttempt = Math.max(0, Number(attempt) || 0);
  const raw = baseMs * Math.pow(2, safeAttempt);
  return Math.min(maxMs, Math.round(raw));
}

export class BoundedCache {
  constructor(limit = 32) {
    if (limit <= 0) {
      throw new RangeError("limit must be positive");
    }
    this.limit = limit;
    this.entries = new Map();
  }

  get(key) {
    if (!this.entries.has(key)) {
      return undefined;
    }
    const value = this.entries.get(key);
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  set(key, value) {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    } else if (this.entries.size >= this.limit) {
      const oldestKey = this.entries.keys().next().value;
      this.entries.delete(oldestKey);
    }
    this.entries.set(key, value);
    return this;
  }
}
