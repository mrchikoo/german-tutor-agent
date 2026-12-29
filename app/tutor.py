"""The tutor agent: tool implementations + two tool-use loops.

  * next flow   – model looks at the learner model and the review queue, then
                  picks or generates the next exercise (tools: get_learner_model,
                  get_due_items, generate_exercise, select_exercise).
  * answer flow – model grades the answer and records the consequences (tools:
                  grade_answer, log_error, update_learner_model, schedule_review,
                  generate_exercise).

Safety rails, because a model is in the loop:
  * Arguments that could corrupt state are never taken from the model: the
    learner's answer, card id and hint flag come from the request, scores and
    SM-2 quality are computed by code.
  * After the loop, server-side postconditions run any step the model skipped
    (and the trace marks it "server fallback"), so state is always consistent.
"""
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Optional

from pydantic import ValidationError

from . import grading, srs
from .bank import BANK
from .llm import LLM, Text, to_param
from .schemas import EXERCISE_TOOL_SCHEMA, FEEDBACK_TOOL_SCHEMA, Exercise, Feedback
from .store import Store, content_hash
from .taxonomy import ERROR_TYPES, SKILLS

log = logging.getLogger("tutor")

SKILL_TYPES = {
    "konjunktiv2": ["gap_fill", "transform"], "passiv": ["gap_fill", "transform"],
    "nebensaetze": ["gap_fill", "transform"], "adjektivendungen": ["gap_fill"],
    "praepositionen": ["gap_fill"], "wortschatz": ["vocab"], "schreiben": ["writing"],
}
DIFFICULTY_GUIDE = "1 = early B1, 2 = solid B1, 3 = B1+/B2 entry, 4 = B2, 5 = hard B2."


def _spec(name, description, props=None, required=()):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props or {}, "required": list(required)}}


TOOL_SPECS = {
    "get_learner_model": _spec("get_learner_model", "Per-skill level (1-5), attempts, average score and the most frequent error types."),
    "get_due_items": _spec("get_due_items", "Cards due for spaced-repetition review plus queued new cards.",
                           {"limit": {"type": "integer"}}),
    "generate_exercise": _spec(
        "generate_exercise", "Create a new exercise card for a skill at a difficulty (1-5). Returns its card_id.",
        {"skill": {"type": "string", "enum": list(SKILLS)}, "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
         "type": {"type": "string", "enum": ["gap_fill", "transform", "vocab", "writing"]}}, ["skill", "difficulty"]),
    "select_exercise": _spec("select_exercise", "Present this card to the learner. Ends the planning turn.",
                             {"card_id": {"type": "integer"}, "reason": {"type": "string", "description": "One short sentence for the learner: why this item"}},
                             ["card_id", "reason"]),
    "grade_answer": _spec("grade_answer", "Grade the learner's submitted answer for the current card. Takes no free-text arguments: the answer comes from the request.",
                          {"card_id": {"type": "integer"}}, ["card_id"]),
    "log_error": _spec("log_error", "Record one correction from the graded answer in the error log.",
                       {"correction_index": {"type": "integer"}}, ["correction_index"]),
    "update_learner_model": _spec("update_learner_model", "Update the skill level from the graded answer."),
    "schedule_review": _spec("schedule_review", "Schedule the next spaced-repetition review for the card."),
}
NEXT_TOOLS = ["get_learner_model", "get_due_items", "generate_exercise", "select_exercise"]
ANSWER_TOOLS = ["grade_answer", "log_error", "update_learner_model", "schedule_review", "generate_exercise"]

NEXT_SYSTEM = f"""You are the planning brain of a German tutor for a B1->B2 learner.
Choose the next exercise. Always call get_learner_model and get_due_items first.
Policy: reviews that are due come first; otherwise target the weakest skill at a difficulty close to its level
(difficulty scale: {DIFFICULTY_GUIDE}). Mix in a writing task now and then, not more than one in five.
Finish by calling select_exercise with a one-sentence reason addressed to the learner (English)."""

ANSWER_SYSTEM = """You are the grading brain of a German tutor for a B1->B2 learner.
For the submitted answer: call grade_answer, then log_error once per correction, then update_learner_model, then schedule_review.
If a log_error result shows the same error type 3+ times in 14 days, also call generate_exercise for a slightly easier drill on that skill.
Finish with 1-2 encouraging sentences of English coaching (no German grammar jargon beyond the rule names). Never invent corrections."""

GEN_SYSTEM = """You write exercises for a German learner moving from B1 to B2. Be linguistically exact:
the reference answer must be unambiguous and idiomatic. Gaps are written ___ (three underscores).
Instructions in German (short, B1-level) and English. Explanations: one short sentence each, naming the rule."""

GRADE_SYSTEM = """You are a strict but kind German teacher grading a B1->B2 learner. Compare the learner's answer with the
reference. Accept any grammatically correct alternative that fulfils the task, even if it differs from the reference.
Each correction's `original` must be an exact substring of the learner's answer. Explanations: short German
(B1-level) plus English. score: 1.0 fully correct; deduct for each real error; do not penalise capitalisation of the
first letter or a missing final full stop. For writing tasks also judge task fulfilment, required structures and length."""


@dataclass
class Ctx:
    """Mutable state of one agent run."""
    card: Optional[dict] = None
    answer: str = ""
    hint_used: bool = False
    focus: Optional[str] = None
    feedback: Optional[Feedback] = None
    logged: set = field(default_factory=set)
    level: Optional[dict] = None
    review: Optional[dict] = None
    selected: Optional[dict] = None
    generated: list = field(default_factory=list)
    fallbacks: list = field(default_factory=list)
    repeated_error: Optional[str] = None


def public_exercise(ex: Exercise) -> dict:
    """What the client may see before answering (no answer, no explanations)."""
    d = ex.model_dump(exclude={"answer", "accepted", "explanation_de", "explanation_en"})
    d["skill_label"] = SKILLS[ex.skill]
    return d


class Tutor:
    def __init__(self, store: Store, llm: LLM, rng: Optional[random.Random] = None):
        self.store, self.llm = store, llm
        self.rng = rng or random.Random()

    # ------------------------------------------------------------------ tools
    def _dispatch(self, name: str, args: dict, ctx: Ctx) -> dict:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(ctx, **(args or {}))
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}
        except (KeyError, ValueError, IndexError) as e:
            return {"error": str(e)}

    def tool_get_learner_model(self, ctx: Ctx) -> dict:
        levels = self.store.levels()
        return {
            "skills": [{"skill": s, "label": SKILLS[s], "level": round(v["level"], 2), "attempts": v["attempts"],
                        "avg_score": round(v["avg_score"], 2)} for s, v in levels.items()],
            "top_errors": self.store.error_breakdown()[:5],
        }

    def tool_get_due_items(self, ctx: Ctx, limit: int = 5) -> dict:
        def brief(c):
            return {"card_id": c["id"], "skill": c["skill"], "difficulty": c["exercise"].difficulty, "type": c["exercise"].type}
        return {"due_count": self.store.due_count(),
                "due_reviews": [brief(c) for c in self.store.due_cards(limit)],
                "queued_new": [brief(c) for c in self.store.queued_new(limit)]}

    def tool_generate_exercise(self, ctx: Ctx, skill: str, difficulty: int = 2, type: Optional[str] = None) -> dict:
        if skill not in SKILLS:
            raise ValueError(f"unknown skill {skill}")
        difficulty = max(1, min(5, int(difficulty)))
        ex, source = None, "bank"
        if not self.llm.is_mock:
            try:
                ex, source = self._llm_generate(skill, difficulty, type), "llm"
            except Exception as e:  # network, validation, anything: fall back to the bank
                log.warning("LLM generation failed (%s); using bank", e)
                ctx.fallbacks.append(f"generate_exercise: LLM failed ({type_name(e)}), used bank")
        if ex is None:
            ex = self._bank_pick(skill, difficulty, type)
        card = self.store.add_card(ex)
        ctx.generated.append(card["id"])
        return {"card_id": card["id"], "skill": skill, "skill_label": SKILLS[skill], "difficulty": ex.difficulty,
                "type": ex.type, "source": source}

    def tool_select_exercise(self, ctx: Ctx, card_id: int, reason: str = "") -> dict:
        card = self.store.get_card(int(card_id))
        if card is None:
            raise ValueError(f"no card {card_id}")
        ctx.selected = {"card": card, "reason": reason.strip()}
        return {"ok": True}

    def tool_grade_answer(self, ctx: Ctx, card_id: Optional[int] = None, **_ignored) -> dict:
        # card_id/answer always come from the request, never from the model.
        fb = self._grade(ctx.card["exercise"], ctx.answer)
        ctx.feedback = fb
        ex = ctx.card["exercise"]
        return {**fb.model_dump(), "skill": ex.skill, "difficulty": ex.difficulty}

    def tool_log_error(self, ctx: Ctx, correction_index: int) -> dict:
        if ctx.feedback is None:
            raise ValueError("grade_answer must run first")
        i = int(correction_index)
        corr = ctx.feedback.corrections[i]  # IndexError -> handled as ValueError below
        if i in ctx.logged:
            return {"ok": True, "duplicate": True}
        ex = ctx.card["exercise"]
        self.store.log_error(ctx.card["id"], ex.skill, corr.error_type, corr.original, corr.corrected,
                             corr.explanation_de, corr.explanation_en)
        ctx.logged.add(i)
        n = self.store.error_count(corr.error_type)
        if n >= 3 and ctx.repeated_error is None:
            ctx.repeated_error = corr.error_type
        return {"ok": True, "error_type": corr.error_type, "count_14d": n}

    def tool_update_learner_model(self, ctx: Ctx) -> dict:
        if ctx.feedback is None:
            raise ValueError("grade_answer must run first")
        if ctx.level:
            return {**ctx.level, "duplicate": True}
        ex = ctx.card["exercise"]
        old, new = self.store.update_level(ex.skill, ctx.feedback.score, ex.difficulty)
        ctx.level = {"skill": ex.skill, "label": SKILLS[ex.skill], "old": round(old, 2), "new": round(new, 2)}
        return ctx.level

    def tool_schedule_review(self, ctx: Ctx) -> dict:
        if ctx.feedback is None:
            raise ValueError("grade_answer must run first")
        if ctx.review:
            return {**ctx.review, "duplicate": True}
        q = srs.score_to_quality(ctx.feedback.score, ctx.hint_used)
        ex = ctx.card["exercise"]
        ctx.review = self.store.apply_review(ctx.card["id"], ctx.feedback.score, q, ctx.answer, ctx.hint_used,
                                             schedule=ex.type != "writing")
        return ctx.review

    # -------------------------------------------------------- grading / generation
    def _grade(self, ex: Exercise, answer: str) -> Feedback:
        fb = grading.grade(ex, answer)
        if self.llm.is_mock or fb.verdict == "correct" and ex.type != "writing":
            return fb
        try:
            reply = self.llm.create(
                system=GRADE_SYSTEM, max_tokens=1500,
                tools=[{"name": "submit_feedback", "description": "Return structured feedback", "input_schema": FEEDBACK_TOOL_SCHEMA}],
                tool_choice={"type": "tool", "name": "submit_feedback"},
                messages=[{"role": "user", "content": json.dumps({
                    "exercise_type": ex.type, "instruction": ex.instruction_de, "task": ex.text,
                    "reference_answer": ex.answer, "also_accepted": ex.accepted, "min_words": ex.min_words,
                    "required_features": ex.required_features, "learner_answer": answer}, ensure_ascii=False)}])
            use = next(b for b in reply.content if b.type == "tool_use")
            llm_fb = Feedback(**use.input, graded_by="llm")
            llm_fb.corrections = [c for c in llm_fb.corrections if c.original == "" or c.original in answer]
            return llm_fb
        except Exception as e:
            log.warning("LLM grading failed (%s); using rule-based grade", e)
            fb.summary_en += f" (LLM grading unavailable: {type_name(e)}; rule-based result shown.)"
            return fb

    def _llm_generate(self, skill: str, difficulty: int, typ: Optional[str]) -> Exercise:
        typ = typ if typ in SKILL_TYPES[skill] else self.rng.choice(SKILL_TYPES[skill])
        example = next((e for e in BANK if e.skill == skill and e.type == typ), None)
        seen = [c["exercise"].text for c in self.store.all_cards() if c["skill"] == skill][-15:]
        reply = self.llm.create(
            system=GEN_SYSTEM, max_tokens=1200,
            tools=[{"name": "emit_exercise", "description": "Return the exercise", "input_schema": EXERCISE_TOOL_SCHEMA}],
            tool_choice={"type": "tool", "name": "emit_exercise"},
            messages=[{"role": "user", "content": json.dumps({
                "skill": SKILLS[skill], "format": typ, "difficulty": difficulty, "scale": DIFFICULTY_GUIDE,
                "example": example.model_dump(include={"instruction_de", "text", "answer", "accepted"}) if example else None,
                "do_not_repeat": seen}, ensure_ascii=False)}])
        use = next(b for b in reply.content if b.type == "tool_use")
        data = {k: v for k, v in use.input.items() if k in Exercise.model_fields}
        ex = Exercise(skill=skill, type=typ, difficulty=difficulty, **data)
        if typ != "writing" and (not ex.answer.strip() or ("___" not in ex.text and typ == "gap_fill")):
            raise ValueError("generated exercise failed sanity check")
        if typ == "writing" and not ex.min_words:
            ex.min_words = 60
        return ex

    def _bank_pick(self, skill: str, difficulty: int, typ: Optional[str] = None) -> Exercise:
        pool = [e for e in BANK if e.skill == skill and (typ is None or e.type == typ)] or [e for e in BANK if e.skill == skill]
        seen = {c["content_hash"]: self.store.db.execute("SELECT COUNT(*) FROM reviews WHERE card_id=?", (c["id"],)).fetchone()[0]
                for c in self.store.all_cards()}
        def key(e):
            n = seen.get(content_hash(e), 0)
            return (n > 0, abs(e.difficulty - difficulty), n, self.rng.random())
        return min(pool, key=key)

    # ------------------------------------------------------------- agent loop
    def _run(self, system: str, task: dict, tool_names: list, ctx: Ctx, stop_on=None, max_steps: int = 10):
        tools = [TOOL_SPECS[n] for n in tool_names]
        messages = [{"role": "user", "content": json.dumps(task, ensure_ascii=False)}]
        trace, final = [], ""
        try:
            for _ in range(max_steps):
                reply = self.llm.create(system=system, messages=messages, tools=tools)
                messages.append({"role": "assistant", "content": [to_param(b) for b in reply.content]})
                uses = [b for b in reply.content if b.type == "tool_use"]
                final = " ".join(b.text for b in reply.content if isinstance(b, Text)).strip()
                if not uses:
                    break
                results = []
                for u in uses:
                    out = (self._dispatch(u.name, u.input, ctx) if u.name in tool_names
                           else {"error": f"tool {u.name} not available"})
                    trace.append({"tool": u.name, "input": u.input, "ok": "error" not in out, "result": _brief(out)})
                    r = {"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, ensure_ascii=False, default=str)}
                    if "error" in out:
                        r["is_error"] = True
                    results.append(r)
                messages.append({"role": "user", "content": results})
                if stop_on and stop_on(ctx):
                    break
        except Exception as e:  # the model/API failed: carry on with server-side fallbacks
            log.warning("agent loop failed: %s", e)
            ctx.fallbacks.append(f"agent loop aborted ({type_name(e)})")
            trace.append({"tool": "(agent error)", "input": {}, "ok": False, "result": type_name(e)})
        return final, trace

    def _fallback(self, trace, name, fn):
        out = fn()
        trace.append({"tool": name, "input": {}, "ok": True, "result": _brief(out), "server_fallback": True})
        return out

    # ----------------------------------------------------------------- flows
    def next_exercise(self, focus: Optional[str] = None) -> dict:
        ctx = Ctx(focus=focus if focus in SKILLS else None)
        _, trace = self._run(NEXT_SYSTEM, {"task": "next_exercise", "focus_skill": ctx.focus}, NEXT_TOOLS, ctx,
                             stop_on=lambda c: c.selected is not None)
        if ctx.selected is None:  # postcondition: always hand the learner something
            def pick():
                due = self.store.due_cards(1) or self.store.queued_new(1)
                if due:
                    ctx.selected = {"card": due[0], "reason": "Next item in your queue."}
                else:
                    lv = min(self.store.levels().values(), key=lambda v: v["level"])
                    g = self.tool_generate_exercise(ctx, lv["skill"], max(1, round(lv["level"])))
                    ctx.selected = {"card": self.store.get_card(g["card_id"]), "reason": "Practising your weakest skill."}
                return {"card_id": ctx.selected["card"]["id"]}
            self._fallback(trace, "select_exercise", pick)
        card = ctx.selected["card"]
        return {
            "card_id": card["id"], "exercise": public_exercise(card["exercise"]),
            "source": "review" if card["status"] == "review" else "new",
            "reason": ctx.selected["reason"] or "Next item.", "trace": trace, "mode": self.mode,
            "notes": ctx.fallbacks, "due_count": self.store.due_count(),
        }

    def submit_answer(self, card_id: int, answer: str, hint_used: bool = False) -> dict:
        card = self.store.get_card(card_id)
        if card is None:
            raise KeyError(card_id)
        ctx = Ctx(card=card, answer=answer, hint_used=hint_used)
        coach, trace = self._run(ANSWER_SYSTEM, {"task": "grade", "card_id": card_id, "answer": answer, "hint_used": hint_used},
                                 ANSWER_TOOLS, ctx)
        # postconditions — run whatever the model skipped
        if ctx.feedback is None:
            self._fallback(trace, "grade_answer", lambda: self.tool_grade_answer(ctx))
        for i in range(len(ctx.feedback.corrections)):
            if i not in ctx.logged:
                self._fallback(trace, "log_error", lambda i=i: self.tool_log_error(ctx, i))
        if ctx.level is None:
            self._fallback(trace, "update_learner_model", lambda: self.tool_update_learner_model(ctx))
        if ctx.review is None:
            self._fallback(trace, "schedule_review", lambda: self.tool_schedule_review(ctx))
        ex = card["exercise"]
        return {
            "feedback": ctx.feedback.model_dump(), "coach": coach,
            "reference": {"answer": ex.answer, "explanation_de": ex.explanation_de, "explanation_en": ex.explanation_en},
            "review": ctx.review, "level": ctx.level, "trace": trace, "mode": self.mode, "notes": ctx.fallbacks,
            "followup_queued": bool(ctx.generated), "due_count": self.store.due_count(),
        }

    @property
    def mode(self) -> dict:
        return {"mock": self.llm.is_mock, "model": self.llm.name}


def type_name(e: Exception) -> str:
    return type(e).__name__


def _brief(out) -> str:
    s = json.dumps(out, ensure_ascii=False, default=str)
    return s if len(s) <= 220 else s[:217] + "…"
