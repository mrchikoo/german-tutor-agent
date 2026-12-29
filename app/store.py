"""SQLite persistence: cards (exercises + SRS state), reviews, errors, skill levels."""
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Callable, Optional

from . import srs
from .schemas import Exercise
from .taxonomy import LEVEL_MAX, LEVEL_MIN, LEVEL_START, SKILLS

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  content_hash TEXT UNIQUE NOT NULL,
  skill TEXT NOT NULL,
  exercise_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'new',       -- new | review | done (writing: never scheduled)
  ease REAL NOT NULL DEFAULT 2.5,
  interval_days INTEGER NOT NULL DEFAULT 0,
  reps INTEGER NOT NULL DEFAULT 0,
  lapses INTEGER NOT NULL DEFAULT 0,
  due TEXT,
  created TEXT NOT NULL,
  last_reviewed TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL, card_id INTEGER NOT NULL, skill TEXT NOT NULL,
  score REAL NOT NULL, quality INTEGER, answer TEXT, hint_used INTEGER DEFAULT 0,
  interval_after INTEGER
);
CREATE TABLE IF NOT EXISTS errors (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL, card_id INTEGER, skill TEXT NOT NULL, error_type TEXT NOT NULL,
  original TEXT, corrected TEXT, explanation_de TEXT, explanation_en TEXT
);
CREATE TABLE IF NOT EXISTS skill_levels (
  skill TEXT PRIMARY KEY, level REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
  avg_score REAL NOT NULL DEFAULT 0
);
"""


def content_hash(ex: Exercise) -> str:
    return hashlib.sha1(f"{ex.skill}|{ex.type}|{ex.text}".encode()).hexdigest()


class Store:
    def __init__(self, path: str = "tutor.db", clock: Callable[[], datetime] = datetime.now):
        self.path, self.clock = path, clock
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for s in SKILLS:
            self.db.execute("INSERT OR IGNORE INTO skill_levels(skill, level) VALUES (?,?)", (s, LEVEL_START))
        self.db.commit()

    # -- helpers ---------------------------------------------------------
    def _now(self) -> str:
        return self.clock().isoformat(timespec="seconds")

    def _card(self, row) -> dict:
        d = dict(row)
        d["exercise"] = Exercise(**json.loads(d.pop("exercise_json")))
        return d

    # -- cards -----------------------------------------------------------
    def add_card(self, ex: Exercise) -> dict:
        """Insert an exercise as a card; identical content returns the existing card."""
        with self._lock:
            h = content_hash(ex)
            row = self.db.execute("SELECT * FROM cards WHERE content_hash=?", (h,)).fetchone()
            if row is None:
                self.db.execute(
                    "INSERT INTO cards(content_hash, skill, exercise_json, created) VALUES (?,?,?,?)",
                    (h, ex.skill, ex.model_dump_json(), self._now()),
                )
                self.db.commit()
                row = self.db.execute("SELECT * FROM cards WHERE content_hash=?", (h,)).fetchone()
            return self._card(row)

    def get_card(self, card_id: int) -> Optional[dict]:
        row = self.db.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
        return self._card(row) if row else None

    def all_cards(self) -> list[dict]:
        return [self._card(r) for r in self.db.execute("SELECT * FROM cards")]

    def due_cards(self, limit: int = 10) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM cards WHERE status='review' AND due<=? ORDER BY due LIMIT ?", (self._now(), limit)
        ).fetchall()
        return [self._card(r) for r in rows]

    def due_count(self) -> int:
        return self.db.execute(
            "SELECT COUNT(*) FROM cards WHERE status='review' AND due<=?", (self._now(),)
        ).fetchone()[0]

    def queued_new(self, limit: int = 10) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM cards WHERE status='new' AND last_reviewed IS NULL ORDER BY id LIMIT ?", (limit,)
        ).fetchall()
        return [self._card(r) for r in rows]

    def apply_review(self, card_id: int, score: float, quality: int, answer: str, hint_used: bool,
                     schedule: bool = True) -> dict:
        """Record a review and (for schedulable cards) advance the SM-2 state."""
        with self._lock:
            card = self.get_card(card_id)
            now = self.clock()
            interval_after, due = None, None
            if schedule:
                state = srs.CardState(card["ease"], card["interval_days"], card["reps"], card["lapses"])
                new, due_dt = srs.review(state, quality, now)
                due = due_dt.isoformat(timespec="seconds")
                interval_after = new.interval_days
                self.db.execute(
                    "UPDATE cards SET status='review', ease=?, interval_days=?, reps=?, lapses=?, due=?, last_reviewed=? WHERE id=?",
                    (new.ease, new.interval_days, new.reps, new.lapses, due, now.isoformat(timespec="seconds"), card_id),
                )
            else:
                self.db.execute(
                    "UPDATE cards SET status='done', last_reviewed=? WHERE id=?",
                    (now.isoformat(timespec="seconds"), card_id),
                )
            self.db.execute(
                "INSERT INTO reviews(ts, card_id, skill, score, quality, answer, hint_used, interval_after) VALUES (?,?,?,?,?,?,?,?)",
                (self._now(), card_id, card["skill"], score, quality, answer, int(hint_used), interval_after),
            )
            self.db.commit()
            return {"due": due, "interval_days": interval_after, "quality": quality, "scheduled": schedule}

    # -- errors ----------------------------------------------------------
    def log_error(self, card_id, skill, error_type, original, corrected, de, en) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO errors(ts, card_id, skill, error_type, original, corrected, explanation_de, explanation_en)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (self._now(), card_id, skill, error_type, original, corrected, de, en),
            )
            self.db.commit()
            return cur.lastrowid

    def error_count(self, error_type: str, days: int = 14) -> int:
        since = (self.clock() - timedelta(days=days)).isoformat(timespec="seconds")
        return self.db.execute(
            "SELECT COUNT(*) FROM errors WHERE error_type=? AND ts>=?", (error_type, since)
        ).fetchone()[0]

    def error_breakdown(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT error_type, COUNT(*) n FROM errors GROUP BY error_type ORDER BY n DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_errors(self, limit: int = 6) -> list[dict]:
        rows = self.db.execute("SELECT * FROM errors ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # -- level model -----------------------------------------------------
    def levels(self) -> dict[str, dict]:
        return {r["skill"]: dict(r) for r in self.db.execute("SELECT * FROM skill_levels")}

    def update_level(self, skill: str, score: float, difficulty: int) -> tuple[float, float]:
        """Elo-style update: moves up when you beat the expected result at this difficulty."""
        import math

        with self._lock:
            row = self.db.execute("SELECT * FROM skill_levels WHERE skill=?", (skill,)).fetchone()
            old = row["level"]
            expected = 1 / (1 + math.exp(-1.2 * (old - difficulty)))
            new = min(LEVEL_MAX, max(LEVEL_MIN, old + 0.35 * (score - expected)))
            n = row["attempts"] + 1
            avg = row["avg_score"] + (score - row["avg_score"]) / n
            self.db.execute(
                "UPDATE skill_levels SET level=?, attempts=?, avg_score=? WHERE skill=?", (new, n, avg, skill)
            )
            self.db.commit()
            return old, new

    # -- dashboard -------------------------------------------------------
    def activity_days(self) -> set:
        rows = self.db.execute("SELECT DISTINCT substr(ts,1,10) d FROM reviews").fetchall()
        return {r["d"] for r in rows}

    def streak(self) -> int:
        days = self.activity_days()
        day = self.clock().date()
        if day.isoformat() not in days:  # streak survives until the day is over
            day -= timedelta(days=1)
        n = 0
        while day.isoformat() in days:
            n += 1
            day -= timedelta(days=1)
        return n

    def dashboard(self) -> dict:
        today = self.clock().date()
        days = self.activity_days()
        strip = [
            {"date": (today - timedelta(days=i)).isoformat(),
             "active": (today - timedelta(days=i)).isoformat() in days}
            for i in range(13, -1, -1)
        ]
        c = self.db
        total = c.execute("SELECT COUNT(*) FROM cards WHERE status='review'").fetchone()[0]
        today_n = c.execute("SELECT COUNT(*) FROM reviews WHERE substr(ts,1,10)=?", (today.isoformat(),)).fetchone()[0]
        mature = c.execute("SELECT COUNT(*) FROM cards WHERE status='review' AND interval_days>=21").fetchone()[0]
        total_reviews = c.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        return {
            "streak": self.streak(), "due": self.due_count(), "cards_in_review": total, "mature_cards": mature,
            "reviews_today": today_n, "total_reviews": total_reviews, "activity": strip,
            "levels": [
                {"skill": s, "label": SKILLS[s], "level": round(v["level"], 2), "attempts": v["attempts"],
                 "avg_score": round(v["avg_score"], 2)}
                for s, v in self.levels().items()
            ],
            "errors": self.error_breakdown(), "recent_errors": self.recent_errors(),
        }
