from datetime import datetime, timedelta

import pytest

from app import srs
from app.srs import CardState

NOW = datetime(2026, 1, 1, 9, 0)


def test_first_two_intervals_are_1_and_6_days():
    s, due = srs.review(CardState(), 4, NOW)
    assert (s.reps, s.interval_days, due) == (1, 1, NOW + timedelta(days=1))
    s, due = srs.review(s, 4, NOW)
    assert (s.reps, s.interval_days) == (2, 6)


def test_third_interval_multiplies_by_ease():
    s = CardState(ease=2.5, interval_days=6, reps=2)
    s, _ = srs.review(s, 5, NOW)
    # interval uses the EF before the update (6 * 2.5); ease then rises to 2.6 on q=5
    assert s.interval_days == 15
    assert s.ease == pytest.approx(2.6)


@pytest.mark.parametrize("q,delta", [(5, 0.1), (4, 0.0), (3, -0.14), (2, -0.32), (1, -0.54), (0, -0.8)])
def test_ease_delta_matches_sm2_formula(q, delta):
    s, _ = srs.review(CardState(ease=2.5, interval_days=6, reps=2), q, NOW)
    assert s.ease == pytest.approx(max(1.3, 2.5 + delta))


def test_ease_never_below_1_3():
    s = CardState(ease=1.35)
    for _ in range(5):
        s, _ = srs.review(s, 0, NOW)
    assert s.ease == 1.3


def test_lapse_resets_reps_and_relearns_in_minutes():
    s = CardState(ease=2.5, interval_days=30, reps=5)
    s, due = srs.review(s, 1, NOW)
    assert (s.reps, s.interval_days, s.lapses) == (0, 0, 1)
    assert due == NOW + timedelta(minutes=srs.RELEARN_MINUTES)
    s, _ = srs.review(s, 4, NOW)  # next success starts again at 1 day
    assert s.interval_days == 1


def test_interval_always_grows_with_low_ease():
    s = CardState(ease=1.3, interval_days=1, reps=2)
    s, _ = srs.review(s, 3, NOW)
    assert s.interval_days >= 2


def test_invalid_quality_rejected():
    with pytest.raises(ValueError):
        srs.review(CardState(), 6, NOW)


def test_score_to_quality_and_hint_cap():
    assert [srs.score_to_quality(x) for x in (1.0, 0.85, 0.65, 0.45, 0.25, 0.0)] == [5, 4, 3, 2, 1, 0]
    assert srs.score_to_quality(1.0, hint_used=True) == 3
    assert srs.score_to_quality(0.0, hint_used=True) == 0
