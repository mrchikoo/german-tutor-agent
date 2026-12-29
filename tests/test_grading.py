import pytest
from pydantic import ValidationError

from app import grading
from app.bank import BANK
from app.schemas import FEEDBACK_TOOL_SCHEMA, Correction, Exercise, Feedback
from app.taxonomy import ERROR_TYPES

CLOSED = [e for e in BANK if e.type != "writing"]


@pytest.mark.parametrize("ex", CLOSED, ids=lambda e: e.text[:40])
def test_every_bank_reference_and_alternative_is_graded_correct(ex):
    for ans in [ex.answer, *ex.accepted]:
        assert grading.grade(ex, ans).verdict == "correct", ans


def test_bank_is_well_formed():
    assert len({(e.skill, e.text) for e in BANK}) == len(BANK)  # no duplicates
    for e in CLOSED:
        assert e.answer and e.explanation_de and e.explanation_en and e.error_type in ERROR_TYPES
        if e.type == "gap_fill":
            assert "___" in e.text
        if e.type == "vocab":
            assert e.answer in e.options


def test_normalisation_accepts_ascii_umlauts_and_punctuation():
    ex = next(e for e in BANK if e.answer == "wäre")
    assert grading.grade(ex, "  Waere. ").verdict == "correct"


def test_wrong_gap_answer_gets_structured_feedback():
    ex = next(e for e in BANK if e.answer == "hätte")
    fb = grading.grade(ex, "habe")
    assert fb.verdict == "incorrect" and fb.score == 0
    assert fb.corrected_text == "Wenn ich mehr Zeit hätte, würde ich öfter ins Kino gehen."
    c = fb.corrections[0]
    assert (c.original, c.corrected, c.error_type) == ("habe", "hätte", "konjunktiv_form")
    assert c.explanation_de and c.explanation_en


def test_small_slip_is_a_typo_not_a_grammar_error():
    ex = next(e for e in BANK if e.answer == "Könnten Sie mir helfen?")
    fb = grading.grade(ex, "Könnten Sie mir helfn?")
    assert fb.verdict == "partially_correct" and fb.corrections[0].error_type == "rechtschreibung"


def test_empty_answer_scores_zero():
    assert grading.grade(CLOSED[0], "   ").score == 0


def test_writing_rules_find_real_errors():
    ex = next(e for e in BANK if e.type == "writing" and "konnektoren" in e.required_features)
    fb = grading.grade(ex, "Ich glaube, das er recht hat. Weil ich bin müde, bin ich gegangen. Ich habe gegangen wegen dem Wetter.")
    kinds = {c.error_type for c in fb.corrections}
    assert {"nebensatz_wortstellung", "hilfsverb", "rechtschreibung", "kasus", "fehlende_struktur"} <= kinds
    assert "dass er" in fb.corrected_text and fb.graded_by == "rules"
    assert fb.verdict == "incorrect"  # also far too short


def test_writing_good_text_passes():
    ex = next(e for e in BANK if e.type == "writing" and e.required_features == ["konnektoren"])
    text = ("Einerseits spart man im Homeoffice viel Zeit, weil man nicht pendeln muss. Andererseits fehlt der Kontakt zu den Kollegen, "
            "deshalb fühlen sich manche Menschen allein. Obwohl ich gern zu Hause arbeite, vermisse ich manchmal das Büro. "
            "Außerdem sind die Grenzen zwischen Arbeit und Freizeit weniger klar, was auf Dauer anstrengend sein kann. "
            "Ich glaube deshalb, dass eine gute Mischung aus beidem am besten funktioniert, weil man so flexibel bleibt und trotzdem "
            "den Kontakt zum Team nicht verliert.")
    fb = grading.grade(ex, text)
    assert fb.verdict == "correct" and not fb.corrections


# ---- schema contract -------------------------------------------------------
def test_feedback_schema_validates_llm_shaped_output():
    raw = {"verdict": "partially_correct", "score": 0.6, "corrected_text": "Ich bin gegangen.",
           "corrections": [{"original": "habe gegangen", "corrected": "bin gegangen", "error_type": "hilfsverb",
                            "explanation_de": "…", "explanation_en": "…"}],
           "summary_de": "Fast.", "summary_en": "Almost."}
    fb = Feedback(**raw)
    assert fb.corrections[0].error_type == "hilfsverb"
    assert set(FEEDBACK_TOOL_SCHEMA["required"]) <= set(raw)


@pytest.mark.parametrize("bad", [{"verdict": "great"}, {"score": 1.5}, {"score": -0.1}])
def test_feedback_schema_rejects_bad_values(bad):
    base = dict(verdict="correct", score=1.0, corrected_text="x", summary_de="a", summary_en="b")
    with pytest.raises(ValidationError):
        Feedback(**{**base, **bad})


def test_unknown_error_type_from_model_is_coerced_not_crashing():
    c = Correction(original="a", corrected="b", error_type="made_up", explanation_de="x", explanation_en="y")
    assert c.error_type == "sonstiges"


def test_exercise_schema_rejects_unknown_skill_and_difficulty():
    base = dict(skill="passiv", type="gap_fill", difficulty=2, instruction_de="a", instruction_en="b", text="x ___")
    Exercise(**base)
    with pytest.raises(ValidationError):
        Exercise(**{**base, "skill": "klingonisch"})
    with pytest.raises(ValidationError):
        Exercise(**{**base, "difficulty": 9})
