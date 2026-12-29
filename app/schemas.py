"""Pydantic schemas: the contract for LLM output and API payloads."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .taxonomy import ERROR_TYPES, SKILLS

ExerciseType = Literal["gap_fill", "transform", "vocab", "writing"]
Verdict = Literal["correct", "partially_correct", "incorrect"]


class Exercise(BaseModel):
    skill: str
    type: ExerciseType
    difficulty: int = Field(ge=1, le=5)
    instruction_de: str
    instruction_en: str
    text: str
    answer: str = ""
    accepted: list[str] = Field(default_factory=list)
    options: list[str] = Field(default_factory=list)
    hint_en: str = ""
    explanation_de: str = ""
    explanation_en: str = ""
    error_type: str = "sonstiges"
    min_words: int = 0
    required_features: list[str] = Field(default_factory=list)

    @field_validator("skill")
    @classmethod
    def _skill(cls, v):
        if v not in SKILLS:
            raise ValueError(f"unknown skill {v!r}")
        return v

    @field_validator("error_type")
    @classmethod
    def _err(cls, v):
        return v if v in ERROR_TYPES else "sonstiges"


class Correction(BaseModel):
    original: str
    corrected: str
    error_type: str
    explanation_de: str
    explanation_en: str

    @field_validator("error_type")
    @classmethod
    def _err(cls, v):
        return v if v in ERROR_TYPES else "sonstiges"


class Feedback(BaseModel):
    verdict: Verdict
    score: float = Field(ge=0.0, le=1.0)
    corrected_text: str
    corrections: list[Correction] = Field(default_factory=list)
    summary_de: str
    summary_en: str
    graded_by: Literal["exact", "rules", "llm"] = "rules"


# JSON schemas handed to the model as forced tool outputs (kept flat on purpose).
_STR = {"type": "string"}
EXERCISE_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "instruction_de": _STR,
        "instruction_en": _STR,
        "text": {"type": "string", "description": "Sentence with ___ for each gap, source sentence, or writing prompt"},
        "answer": {"type": "string", "description": "Reference answer; empty for writing prompts"},
        "accepted": {"type": "array", "items": _STR, "description": "Other fully correct answers"},
        "options": {"type": "array", "items": _STR},
        "hint_en": _STR,
        "explanation_de": _STR,
        "explanation_en": _STR,
        "error_type": {"type": "string", "enum": list(ERROR_TYPES)},
        "min_words": {"type": "integer"},
        "required_features": {"type": "array", "items": _STR},
    },
    "required": ["instruction_de", "instruction_en", "text", "answer", "explanation_de", "explanation_en"],
}

FEEDBACK_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["correct", "partially_correct", "incorrect"]},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "corrected_text": _STR,
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string", "description": "Exact substring of the learner's answer"},
                    "corrected": _STR,
                    "error_type": {"type": "string", "enum": list(ERROR_TYPES)},
                    "explanation_de": {"type": "string", "description": "One or two short B1-level German sentences"},
                    "explanation_en": _STR,
                },
                "required": ["original", "corrected", "error_type", "explanation_de", "explanation_en"],
            },
        },
        "summary_de": _STR,
        "summary_en": _STR,
    },
    "required": ["verdict", "score", "corrected_text", "corrections", "summary_de", "summary_en"],
}


class AnswerIn(BaseModel):
    card_id: int
    answer: str
    hint_used: bool = False


class NextIn(BaseModel):
    focus_skill: Optional[str] = None


class CompareIn(BaseModel):
    target: str
    transcript: str
