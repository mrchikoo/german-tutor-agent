"""Public-demo guard rails: per-visitor data, rate limits, and a gate on the paid model.

Off by default (local use is single-user and unchanged). Switched on with TUTOR_PUBLIC=1.

  * Isolation  – each browser gets its own SQLite file, keyed by a random id the page keeps in
                 localStorage and sends as `X-Session-Id`. Idle files are deleted after a TTL and the
                 number of files is capped.
  * Mock first – the real model is used only when ANTHROPIC_API_KEY *and* TUTOR_ACCESS_CODE are set
                 and the request carries the right `X-Access-Code`. Everyone else gets the offline mock.
  * Limits     – sliding-window rate limits per client, plus a global daily cap on live-model requests,
                 so a leaked code still has a bounded cost.

Limits are in-memory and per process: fine for one small container, not for a scaled-out service.
Client IPs come from X-Forwarded-For (first hop), which a determined client can spoof; the access code
and the daily cap are the real protection for the API key.
"""
import hashlib
import hmac
import os
import re
import threading
import time
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Optional

SID_RE = re.compile(r"^[A-Za-z0-9-]{16,64}$")


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


class RateLimiter:
    """Sliding window: at most `limit` hits per `window` seconds for each key."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.hits, self.lock = clock, defaultdict(deque), threading.Lock()

    def allow(self, key: str, limit: int, window: float) -> bool:
        now = self.clock()
        with self.lock:
            q = self.hits[key]
            while q and q[0] <= now - window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            if len(self.hits) > 5000:  # forget idle keys
                for k in [k for k, v in self.hits.items() if not v or v[-1] <= now - window]:
                    del self.hits[k]
            return True


class DailyBudget:
    """Global cap on live-model requests per UTC day."""

    def __init__(self, limit: int, today=lambda: date.today()):
        self.limit, self.today, self.day, self.used, self.lock = limit, today, None, 0, threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.day != self.today():
                self.day, self.used = self.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


class Sessions:
    """One SQLite file per visitor under `root`, with idle expiry and a size cap."""

    def __init__(self, root: str, ttl_days: int = 3, max_sessions: int = 300, clock=time.time):
        self.root, self.ttl, self.max, self.clock = Path(root), ttl_days * 86400, max_sessions, clock
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_sweep, self.lock = 0.0, threading.Lock()

    def path_for(self, sid: str) -> str:
        # hash the id so a client can never choose a path
        return str(self.root / (hashlib.sha256(sid.encode()).hexdigest()[:32] + ".db"))

    def open(self, sid: str) -> str:
        self.sweep()
        p = Path(self.path_for(sid))
        if not p.exists():
            self._make_room()
        return str(p)

    def sweep(self, every: float = 600.0) -> None:
        now = self.clock()
        with self.lock:
            if now - self.last_sweep < every:
                return
            self.last_sweep = now
            for f in self.root.glob("*.db*"):
                try:
                    if now - f.stat().st_mtime > self.ttl:
                        f.unlink()
                except OSError:
                    pass

    def _make_room(self) -> None:
        with self.lock:
            files = sorted(self.root.glob("*.db"), key=lambda f: f.stat().st_mtime)
            for f in files[: max(0, len(files) - self.max + 1)]:
                for g in (f, Path(str(f) + "-wal"), Path(str(f) + "-shm")):
                    try:
                        g.unlink()
                    except OSError:
                        pass


class AccessGate:
    """Decides, per request, whether the paid model may be used."""

    def __init__(self, code: Optional[str], has_key: bool, daily_limit: int, per_session_hour: int,
                 limiter: Optional[RateLimiter] = None, budget: Optional[DailyBudget] = None):
        self.code, self.has_key = code or "", has_key
        self.per_session_hour = per_session_hour
        self.limiter = limiter or RateLimiter()
        self.budget = budget or DailyBudget(daily_limit)

    @property
    def configured(self) -> bool:
        return bool(self.code) and self.has_key

    def code_ok(self, supplied: Optional[str]) -> bool:
        return self.configured and bool(supplied) and hmac.compare_digest(supplied.encode(), self.code.encode())

    def allow_live(self, supplied: Optional[str], sid: str) -> bool:
        """True if this request may spend API budget. Counts against the limits when it returns True."""
        if not self.code_ok(supplied):
            return False
        if not self.limiter.allow(f"live:{sid}", self.per_session_hour, 3600):
            return False
        return self.budget.take()
