"""SM-2 spaced repetition (Wozniak, 1990) — pure functions, no I/O.

Quality q is 0-5:  5 perfect · 4 correct after hesitation · 3 correct with
difficulty · 2 wrong but answer felt familiar · 1 wrong · 0 blackout.
q < 3 is a lapse: repetitions reset and the card comes back after a short
relearning step instead of waiting a full day.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

MIN_EF = 1.3
INITIAL_EF = 2.5
RELEARN_MINUTES = 10


@dataclass(frozen=True)
class CardState:
    ease: float = INITIAL_EF
    interval_days: int = 0
    reps: int = 0
    lapses: int = 0


def score_to_quality(score: float, hint_used: bool = False) -> int:
    """Map a 0..1 grading score onto SM-2's 0..5 scale."""
    for threshold, q in ((0.95, 5), (0.8, 4), (0.6, 3), (0.4, 2), (0.2, 1)):
        if score >= threshold:
            return min(q, 3) if hint_used else q
    return 0


def review(state: CardState, quality: int, now: datetime) -> tuple[CardState, datetime]:
    """Apply one review. Returns (new_state, due_datetime)."""
    if not 0 <= quality <= 5:
        raise ValueError("quality must be 0..5")

    # EF update from the SM-2 paper; the interval below uses the EF *before* this review
    # (as in the common reference implementations).
    ease = max(MIN_EF, state.ease + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))

    if quality < 3:
        new = replace(state, ease=ease, reps=0, interval_days=0, lapses=state.lapses + 1)
        return new, now + timedelta(minutes=RELEARN_MINUTES)

    reps = state.reps + 1
    if reps == 1:
        interval = 1
    elif reps == 2:
        interval = 6
    else:
        interval = max(state.interval_days + 1, round(state.interval_days * state.ease))
    new = replace(state, ease=ease, reps=reps, interval_days=interval)
    return new, now + timedelta(days=interval)
