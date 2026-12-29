"""LLM backends behind one tiny interface: AnthropicLLM (real) and MockLLM (offline).

Both return `Reply` objects made of Text / ToolUse blocks, so the agent loop in
tutor.py is identical for either. MockLLM is a scripted planner that emits the
same tool calls a sensible model would — it is NOT a language model.
"""
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Optional, Protocol

DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass
class Text:
    text: str
    type: str = "text"


@dataclass
class ToolUse:
    name: str
    input: dict
    id: str = field(default_factory=lambda: "toolu_" + uuid.uuid4().hex[:12])
    type: str = "tool_use"


@dataclass
class Reply:
    content: list
    stop_reason: str = "end_turn"


def to_param(block) -> dict:
    if isinstance(block, Text):
        return {"type": "text", "text": block.text}
    return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}


class LLM(Protocol):
    name: str
    is_mock: bool

    def create(self, *, system: str, messages: list, tools: list, tool_choice: Optional[dict] = None,
               max_tokens: int = 1024) -> Reply: ...


class AnthropicLLM:
    is_mock = False

    def __init__(self, model: Optional[str] = None, client=None):
        self.name = model or os.getenv("TUTOR_MODEL", DEFAULT_MODEL)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.client = client

    def create(self, *, system, messages, tools, tool_choice=None, max_tokens=1024) -> Reply:
        kwargs = dict(model=self.name, system=system, messages=messages, max_tokens=max_tokens)
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        resp = self.client.messages.create(**kwargs)
        blocks = []
        for b in resp.content:
            if b.type == "text":
                blocks.append(Text(b.text))
            elif b.type == "tool_use":
                blocks.append(ToolUse(name=b.name, input=dict(b.input), id=b.id))
        return Reply(blocks, resp.stop_reason)


# --------------------------------------------------------------------------
# Mock: a scripted planner that reads the conversation and decides the next call.
# --------------------------------------------------------------------------
def _history(messages: list):
    """Yield (tool_name, input, parsed_result) for completed tool calls."""
    calls, results = {}, {}
    for m in messages:
        if isinstance(m["content"], str):
            continue
        for b in m["content"]:
            if b.get("type") == "tool_use":
                calls[b["id"]] = (b["name"], b["input"])
            elif b.get("type") == "tool_result":
                try:
                    results[b["tool_use_id"]] = json.loads(b["content"])
                except (ValueError, TypeError):
                    results[b["tool_use_id"]] = b["content"]
    return [(calls[i][0], calls[i][1], results.get(i)) for i in calls]


class MockLLM:
    is_mock = True
    name = "mock-planner"

    def create(self, *, system, messages, tools, tool_choice=None, max_tokens=1024) -> Reply:
        names = {t["name"] for t in tools}
        if tool_choice and tool_choice.get("type") == "tool":
            raise RuntimeError("MockLLM cannot do structured generation; callers must use the offline path")
        task = json.loads(messages[0]["content"])
        hist = _history(messages)
        done = {n for n, _, _ in hist}
        last = lambda n: next((r for name, _, r in reversed(hist) if name == n), None)

        if "select_exercise" in names:
            return self._plan_next(task, names, hist, done, last)
        return self._plan_answer(task, hist, done, last)

    # next-exercise flow ----------------------------------------------------
    def _plan_next(self, task, names, hist, done, last) -> Reply:
        def call(name, **inp):
            return Reply([ToolUse(name, inp)], "tool_use")

        if "get_learner_model" not in done:
            return call("get_learner_model")
        if "get_due_items" not in done:
            return call("get_due_items", limit=5)
        due = last("get_due_items") or {}
        items = (due.get("due_reviews") or []) + (due.get("queued_new") or [])
        focus = task.get("focus_skill")
        if focus:
            items = [i for i in items if i["skill"] == focus]
        if "generate_exercise" not in done:
            if items:
                it = items[0]
                why = ("Due for review." if it in (due.get("due_reviews") or []) else "Queued from an earlier mistake.")
                return call("select_exercise", card_id=it["card_id"], reason=why)
            model = last("get_learner_model") or {}
            skills = model.get("skills", [])
            if focus:
                skills = [s for s in skills if s["skill"] == focus] or skills
            pick = min(skills, key=lambda s: (s["level"], s["attempts"]))
            diff = max(1, min(5, round(pick["level"])))
            return call("generate_exercise", skill=pick["skill"], difficulty=diff)
        gen = last("generate_exercise") or {}
        if "select_exercise" not in done and "card_id" in gen:
            return call("select_exercise", card_id=gen["card_id"],
                        reason=f"Your weakest area right now is {gen.get('skill_label', gen['skill'])}.")
        return Reply([Text("Done.")])

    # answer flow ------------------------------------------------------------
    def _plan_answer(self, task, hist, done, last) -> Reply:
        def call(name, **inp):
            return Reply([ToolUse(name, inp)], "tool_use")

        if "grade_answer" not in done:
            return call("grade_answer", card_id=task["card_id"], answer=task["answer"], hint_used=task.get("hint_used", False))
        graded = last("grade_answer") or {}
        logged = [i.get("correction_index") for n, i, _ in hist if n == "log_error"]
        for idx in range(len(graded.get("corrections", []))):
            if idx not in logged:
                return call("log_error", correction_index=idx)
        if "update_learner_model" not in done:
            return call("update_learner_model")
        if "schedule_review" not in done:
            return call("schedule_review")
        repeated = [r for n, _, r in hist if n == "log_error" and isinstance(r, dict) and r.get("count_14d", 0) >= 3]
        if repeated and "generate_exercise" not in done:
            skill = graded.get("skill")
            return call("generate_exercise", skill=skill, difficulty=max(1, graded.get("difficulty", 2) - 1))
        msg = ""
        if repeated:
            msg += f"You've made this mistake {repeated[-1]['count_14d']} times in two weeks, so I queued an easier drill on it."
        return Reply([Text(msg.strip())])


def make_llm() -> LLM:
    """Real model if TUTOR_MODE != mock and a key is present, else the mock."""
    mode = os.getenv("TUTOR_MODE", "auto").lower()
    if mode == "mock" or (mode == "auto" and not os.getenv("ANTHROPIC_API_KEY")):
        return MockLLM()
    return AnthropicLLM()
