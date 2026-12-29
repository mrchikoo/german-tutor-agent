"""Public-demo mode: isolation, rate limits and the gate on the paid model."""
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.demo import AccessGate, DailyBudget, RateLimiter, Sessions
from app.llm import MockLLM
from app.main import create_app

A, B = "a" * 32, "b" * 32


class SpyLLM(MockLLM):
    """Counts as the 'paid' model: behaves like the mock but is recognisable."""
    name = "spy-live"
    is_mock = False


def make(tmp_path, code="s3cret", has_key=True, **kw):
    gate = AccessGate(code, has_key, daily_limit=kw.pop("daily", 100), per_session_hour=kw.pop("hourly", 20))
    return TestClient(create_app(str(tmp_path / "d"), SpyLLM(), transcriber=None, public=True, gate=gate)), gate


def hdr(sid, code=None):
    return {"X-Session-Id": sid, **({"X-Access-Code": code} if code else {})}


def play(c, h):
    ex = c.post("/api/next", json={}, headers=h).json()
    return c.post("/api/answer", json={"card_id": ex["card_id"], "answer": "falsch"}, headers=h).json()


def test_session_id_required(tmp_path):
    c, _ = make(tmp_path)
    assert c.post("/api/next", json={}).status_code == 400
    assert c.get("/api/dashboard", headers={"X-Session-Id": "../../etc/passwd"}).status_code == 400


def test_visitors_have_separate_data(tmp_path):
    c, _ = make(tmp_path)
    play(c, hdr(A))
    assert c.get("/api/dashboard", headers=hdr(A)).json()["total_reviews"] == 1
    assert c.get("/api/dashboard", headers=hdr(B)).json()["total_reviews"] == 0
    assert len(list((tmp_path / "d").glob("*.db"))) == 2


def test_no_code_means_mock_even_with_key(tmp_path):
    c, _ = make(tmp_path)
    assert c.post("/api/next", json={}, headers=hdr(A)).json()["mode"]["mock"] is True
    assert c.post("/api/next", json={}, headers=hdr(A, "wrong")).json()["mode"]["mock"] is True


def test_correct_code_unlocks_live_model(tmp_path):
    c, _ = make(tmp_path)
    assert c.post("/api/next", json={}, headers=hdr(A, "s3cret")).json()["mode"]["model"] == "spy-live"


def test_no_code_configured_means_never_live(tmp_path):
    c, _ = make(tmp_path, code="")
    assert c.post("/api/next", json={}, headers=hdr(A, "")).json()["mode"]["mock"] is True
    assert c.get("/api/health").json()["can_unlock"] is False


def test_no_key_means_never_live(tmp_path):
    c, _ = make(tmp_path, has_key=False)
    assert c.post("/api/next", json={}, headers=hdr(A, "s3cret")).json()["mode"]["mock"] is True


def test_live_requests_are_capped_then_fall_back_to_mock(tmp_path):
    c, _ = make(tmp_path, hourly=2)
    modes = [c.post("/api/next", json={}, headers=hdr(A, "s3cret")).json()["mode"]["mock"] for _ in range(4)]
    assert modes == [False, False, True, True]


def test_global_daily_cap(tmp_path):
    c, _ = make(tmp_path, daily=1)
    first = c.post("/api/next", json={}, headers=hdr(A, "s3cret")).json()["mode"]["mock"]
    second = c.post("/api/next", json={}, headers=hdr(B, "s3cret")).json()["mode"]["mock"]
    assert (first, second) == (False, True)


def test_health_reports_unlock_state(tmp_path):
    c, _ = make(tmp_path)
    h = c.get("/api/health").json()
    assert h["public"] and h["can_unlock"] and not h["unlocked"] and h["mode"]["mock"]
    h = c.get("/api/health", headers=hdr(A, "s3cret")).json()
    assert h["unlocked"] and not h["mode"]["mock"]


def test_ip_rate_limit_returns_429(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_RATE_PER_MIN", "3")
    c, _ = make(tmp_path)
    codes = [c.get("/api/dashboard", headers=hdr(A)).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert c.get("/api/health").status_code == 200  # health and the page are never throttled


def test_local_mode_is_unchanged(tmp_path):
    c = TestClient(create_app(str(tmp_path / "x.db"), MockLLM(), public=False))
    assert c.post("/api/next", json={}).status_code == 200  # no session header needed
    assert c.get("/api/health").json()["public"] is False


def test_oversized_audio_rejected_in_public_mode(tmp_path):
    class STT:
        size = "fake"
        def transcribe(self, p): return "x"
    gate = AccessGate("c", False, 1, 1)
    c = TestClient(create_app(str(tmp_path / "d"), MockLLM(), transcriber=STT(), public=True, gate=gate))
    r = c.post("/api/pronunciation/check", data={"target": "x"}, files={"audio": ("a.wav", b"0" * (5 * 1024 * 1024))}, headers=hdr(A))
    assert r.status_code == 413


# ---- units
def test_rate_limiter_window():
    t = [0.0]
    rl = RateLimiter(clock=lambda: t[0])
    assert [rl.allow("k", 2, 10) for _ in range(3)] == [True, True, False]
    t[0] = 11
    assert rl.allow("k", 2, 10)
    assert rl.allow("other", 2, 10)


def test_daily_budget_resets():
    d = [date(2026, 1, 1)]
    b = DailyBudget(1, today=lambda: d[0])
    assert (b.take(), b.take()) == (True, False)
    d[0] = date(2026, 1, 2)
    assert b.take()


def test_sessions_expire_and_cap(tmp_path):
    now = [1000.0]
    s = Sessions(str(tmp_path), ttl_days=1, max_sessions=2, clock=lambda: now[0])
    import os
    paths = []
    for i, sid in enumerate(["a" * 16, "b" * 16, "c" * 16]):
        p = s.open(sid)
        open(p, "w").close()
        os.utime(p, (1000 + i, 1000 + i))  # distinct ages
        paths.append(p)
    assert len(list(tmp_path.glob("*.db"))) == 2 and not __import__("os").path.exists(paths[0])  # oldest evicted
    now[0] = 1000 + 2 * 86400 + 1000
    s.open("d" * 16)
    assert list(tmp_path.glob("*.db")) == []  # all idle past TTL


def test_session_path_cannot_escape(tmp_path):
    s = Sessions(str(tmp_path))
    assert str(tmp_path) in s.path_for("../../x" * 5)
