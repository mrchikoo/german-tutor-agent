"""Store/level model + the tool-use loop, including a scripted fake Anthropic client."""
import json
import random
from datetime import timedelta

import pytest

from app.bank import BANK
from app.llm import AnthropicLLM, MockLLM, Reply, Text, ToolUse
from app.tutor import Tutor


def test_level_rises_on_success_and_falls_on_failure(store):
    lv0 = store.levels()["passiv"]["level"]
    for _ in range(5):
        store.update_level("passiv", 1.0, 3)
    lv1 = store.levels()["passiv"]["level"]
    assert lv1 > lv0
    for _ in range(5):
        store.update_level("passiv", 0.0, 3)
    assert store.levels()["passiv"]["level"] < lv1
    for _ in range(50):
        store.update_level("passiv", 0.0, 5)
    assert store.levels()["passiv"]["level"] >= 1.0


def test_card_scheduling_persists_and_becomes_due(tutor, store, clock):
    n = tutor.next_exercise()
    r = tutor.submit_answer(n["card_id"], "xyz")  # lapse: due in 10 min
    assert store.due_count() == 0
    clock.t += timedelta(minutes=11)
    assert store.due_count() == 1
    nxt = tutor.next_exercise()
    assert nxt["card_id"] == n["card_id"] and nxt["source"] == "review"  # due review beats new


def test_correct_answers_space_out(tutor, store, clock):
    ex = next(e for e in BANK if e.answer == "hätte")
    cid = store.add_card(ex)["id"]
    days = []
    for _ in range(3):
        out = tutor.submit_answer(cid, "hätte")
        days.append(out["review"]["interval_days"])
        clock.t += timedelta(days=days[-1])
    assert days == [1, 6, 16]


def test_state_survives_reopening_db(tmp_path, clock):
    from app.store import Store
    p = str(tmp_path / "x.db")
    s1 = Store(p, clock=clock)
    t = Tutor(s1, MockLLM(), rng=random.Random(0))
    t.submit_answer(t.next_exercise()["card_id"], "zzz")
    s2 = Store(p, clock=clock)
    assert s2.dashboard()["total_reviews"] == 1 and len(s2.error_breakdown()) == 1


def test_repeated_error_queues_followup_drill(tutor, store):
    ex = [e for e in BANK if e.skill == "konjunktiv2" and e.type == "gap_fill"]
    last = None
    for e in ex[:3]:
        last = tutor.submit_answer(store.add_card(e)["id"], "wrongwrong")
    assert last["followup_queued"] is True
    assert "generate_exercise" in [t["tool"] for t in last["trace"]]
    assert any(c for c in store.queued_new())  # the drill waits in the queue


def test_streak_counts_consecutive_days(tutor, store, clock):
    for _ in range(3):
        tutor.submit_answer(tutor.next_exercise()["card_id"], "zzz")
        clock.t += timedelta(days=1)
    assert store.streak() == 3  # today (no answers yet) doesn't break it
    clock.t += timedelta(days=1)
    assert store.streak() == 0


def test_writing_is_graded_but_not_scheduled(tutor, store):
    w = next(e for e in BANK if e.type == "writing")
    out = tutor.submit_answer(store.add_card(w)["id"], "Sehr geehrter Herr Müller, die Heizung ist kaputt.")
    assert out["review"]["scheduled"] is False and store.due_count() == 0


# ---- the real-LLM code path, driven by a scripted fake Anthropic client ------
class FakeBlock:
    def __init__(self, type, **kw):
        self.type = type
        self.__dict__.update(kw)


class FakeClient:
    """Plays back scripted responses; records requests."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeBlock("msg", content=item, stop_reason="tool_use" if any(b.type == "tool_use" for b in item) else "end_turn")


def tu(name, **inp):
    return FakeBlock("tool_use", id="toolu_" + name, name=name, input=inp)


def test_llm_tool_loop_end_to_end(store):
    ex = next(e for e in BANK if e.answer == "hätte")
    cid = store.add_card(ex)["id"]
    client = FakeClient([
        [tu("grade_answer", card_id=cid)],
        [FakeBlock("tool_use", id="t2", name="submit_feedback", input={
            "verdict": "incorrect", "score": 0.2, "corrected_text": "Wenn ich mehr Zeit hätte, würde ich öfter ins Kino gehen.",
            "corrections": [{"original": "habe", "corrected": "hätte", "error_type": "konjunktiv_form",
                             "explanation_de": "Konjunktiv II.", "explanation_en": "Subjunctive II."}],
            "summary_de": "Fast.", "summary_en": "Close."})],     # <- the forced grading sub-call
        [tu("log_error", correction_index=0)],
        [tu("update_learner_model")],
        [FakeBlock("text", text="Keep going!")],  # model forgets schedule_review
    ])
    t = Tutor(store, AnthropicLLM("claude-haiku-5-5", client=client), rng=random.Random(0))
    out = t.submit_answer(cid, "habe")
    assert out["feedback"]["graded_by"] == "llm" and out["feedback"]["score"] == 0.2
    tools = [(x["tool"], x.get("server_fallback", False)) for x in out["trace"]]
    assert tools == [("grade_answer", False), ("log_error", False), ("update_learner_model", False), ("schedule_review", True)]
    assert out["coach"] == "Keep going!" and store.due_count() == 0 and store.dashboard()["total_reviews"] == 1
    assert client.calls[0]["model"] == "claude-haiku-5-5"
    # grading sub-call forced the structured tool
    assert client.calls[1]["tool_choice"] == {"type": "tool", "name": "submit_feedback"}


def test_model_cannot_overwrite_learner_answer_or_card(store):
    ex = next(e for e in BANK if e.answer == "wäre")
    cid = store.add_card(ex)["id"]
    client = FakeClient([[tu("grade_answer", card_id=999, answer="wäre")], [FakeBlock("text", text="ok")]])
    t = Tutor(store, AnthropicLLM(client=client))
    out = t.submit_answer(cid, "bin")  # model's injected answer is ignored
    assert out["feedback"]["verdict"] == "incorrect"


def test_invalid_llm_feedback_falls_back_to_rules(store):
    ex = next(e for e in BANK if e.answer == "hätte")
    cid = store.add_card(ex)["id"]
    client = FakeClient([[tu("grade_answer")], [FakeBlock("tool_use", id="x", name="submit_feedback", input={"verdict": "wow", "score": 9})],
                         [FakeBlock("text", text="done")]])
    out = Tutor(store, AnthropicLLM(client=client)).submit_answer(cid, "habe")
    assert out["feedback"]["graded_by"] == "exact" and "unavailable" in out["feedback"]["summary_en"]


def test_api_failure_degrades_to_server_pipeline(store):
    cid = store.add_card(BANK[0])["id"]
    client = FakeClient([RuntimeError("boom")])
    out = Tutor(store, AnthropicLLM(client=client)).submit_answer(cid, "nope")
    assert [t["tool"] for t in out["trace"] if t.get("server_fallback")] == ["grade_answer", "log_error", "update_learner_model", "schedule_review"]
    assert out["notes"]


def test_llm_next_flow_generates_validated_exercise(store):
    gen = {"instruction_de": "Ergänzen Sie.", "instruction_en": "Fill in.", "text": "Das Buch ___ gelesen.",
           "answer": "wird", "explanation_de": "Passiv.", "explanation_en": "Passive."}
    client = FakeClient([
        [tu("generate_exercise", skill="passiv", difficulty=2)],
        [FakeBlock("tool_use", id="g", name="emit_exercise", input=gen)],
        [tu("select_exercise", card_id=1, reason="Passive is weakest.")],
    ])
    out = Tutor(store, AnthropicLLM(client=client), rng=random.Random(0)).next_exercise()
    assert out["exercise"]["text"] == "Das Buch ___ gelesen." and out["reason"] == "Passive is weakest."
    assert "answer" not in out["exercise"]
