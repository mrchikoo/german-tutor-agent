"""Deterministic grading: exact-match for closed exercises + rule-based writing checks.

This is the "mock"/offline grader. In LLM mode it still runs first: a correct
closed answer never costs an API call, and it is the fallback when the model's
output fails schema validation.
"""
import difflib
import re

from .schemas import Correction, Exercise, Feedback
from .taxonomy import ERROR_TYPES

_PUNCT = re.compile(r"[.,;:!?„“”\"'()\[\]]")
_ASCII_UMLAUT = (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss"))


def normalize(s: str) -> str:
    """Casefold, drop punctuation, collapse spaces, fold umlauts (so 'fuer' == 'für')."""
    s = _PUNCT.sub(" ", s.casefold())
    for a, b in _ASCII_UMLAUT:
        s = s.replace(a, b)
    return " ".join(s.split())


def _fill(ex: Exercise, answer: str) -> str:
    """Put a gap answer into its sentence (for corrected_text)."""
    if ex.type in ("gap_fill", "vocab"):
        text = re.sub(r"\s*\([^)]*/[^)]*\)\s*$", "", ex.text)  # strip the option list
        return re.sub(r"___(?:\s___)*", lambda _: answer, text, count=1)
    return answer


def _reference_candidates(ex: Exercise) -> list[str]:
    return [ex.answer, *ex.accepted]


def grade_closed(ex: Exercise, answer: str) -> Feedback:
    cands = _reference_candidates(ex)
    given = normalize(answer)
    if not given:
        return Feedback(
            verdict="incorrect", score=0.0, corrected_text=_fill(ex, ex.answer), graded_by="exact",
            corrections=[], summary_de="Keine Antwort eingegeben.", summary_en="No answer entered.",
        )
    if any(given == normalize(c) for c in cands):
        return Feedback(
            verdict="correct", score=1.0, corrected_text=_fill(ex, answer.strip()), graded_by="exact",
            summary_de="Richtig!", summary_en="Correct.",
        )

    best = max(cands, key=lambda c: difflib.SequenceMatcher(None, given, normalize(c)).ratio())
    ratio = difflib.SequenceMatcher(None, given, normalize(best)).ratio()
    corrected = _fill(ex, ex.answer)
    # Close but not exact: one-or-two-letter slip counts as a typo, not a grammar error.
    if ratio >= 0.92 and len(given) > 4:
        corr = Correction(
            original=answer.strip(), corrected=best, error_type="rechtschreibung",
            explanation_de="Fast richtig – achten Sie auf die Schreibweise.",
            explanation_en="Almost right – check the spelling.",
        )
        return Feedback(
            verdict="partially_correct", score=0.8, corrected_text=corrected, corrections=[corr], graded_by="exact",
            summary_de="Fast richtig – ein kleiner Tippfehler.", summary_en="Nearly there – a small slip.",
        )
    etype = ex.error_type if ex.error_type in ERROR_TYPES else "sonstiges"
    partial = 0.3 if ratio >= 0.6 and ex.type == "transform" else 0.0
    corr = Correction(
        original=answer.strip(), corrected=ex.answer, error_type=etype,
        explanation_de=ex.explanation_de or "Vergleichen Sie mit der Musterlösung.",
        explanation_en=ex.explanation_en or "Compare with the model answer.",
    )
    return Feedback(
        verdict="incorrect", score=partial, corrected_text=corrected, corrections=[corr], graded_by="exact",
        summary_de="Noch nicht ganz. Die Musterlösung ist grün markiert.", summary_en="Not quite. The model answer is in green.",
    )


# ---- rule-based checks for free writing (mock mode) ------------------------
SEIN_FORMS = {"habe": "bin", "hast": "bist", "hat": "ist", "haben": "sind", "habt": "seid"}
SEIN_PARTICIPLES = "gegangen|gefahren|gekommen|geblieben|gelaufen|geflogen|gestiegen|gefallen|passiert|gewesen"
SUBJ = "ich|du|er|sie|es|wir|ihr|man"
FINITE = "bin|bist|ist|sind|seid|habe|hast|hat|haben|habt|kann|kannst|können|muss|musst|müssen|will|willst|wollen|soll|sollst|sollen|möchte|darf"

CONNECTORS = ["weil", "obwohl", "deshalb", "deswegen", "trotzdem", "einerseits", "andererseits", "außerdem",
              "dass", "damit", "während", "denn", "jedoch", "allerdings", "nachdem", "bevor", "sodass", "falls", "wenn"]
KONJ2 = re.compile(r"\b(hätte\w*|wäre\w*|würde\w*|könnte\w*|müsste\w*|sollte\w*|möchte\w*|wüsste\w*|dürfte\w*)\b", re.I)
PASSIVE = re.compile(r"\b(wird|werden|wurde|wurden|worden)\b.*\b\w*(?:t|en)\b", re.I)


def _writing_rules(text: str) -> list[Correction]:
    out: list[Correction] = []

    for m in re.finditer(rf"\bweil ({SUBJ}) ({FINITE}) (\w+)([.,!?])", text, re.I):
        subj, verb, comp, punct = m.groups()
        out.append(Correction(
            original=m.group(0).rstrip(".,!?"), corrected=f"{m.group(0)[0]}eil {subj} {comp} {verb}", error_type="nebensatz_wortstellung",
            explanation_de="Nach „weil“ steht das konjugierte Verb am Ende des Nebensatzes.",
            explanation_en="After 'weil' the conjugated verb goes to the end of the clause."))

    for m in re.finditer(rf"\b(habe|hast|hat|haben|habt) (\w+ )?({SEIN_PARTICIPLES})\b", text, re.I):
        aux, mid, part = m.group(1), m.group(2) or "", m.group(3)
        out.append(Correction(
            original=m.group(0), corrected=f"{SEIN_FORMS[aux.lower()]} {mid}{part}", error_type="hilfsverb",
            explanation_de="Verben der Bewegung und Zustandsänderung bilden das Perfekt mit „sein“.",
            explanation_en="Verbs of movement and change of state form the perfect with 'sein'."))

    for m in re.finditer(r"\bwenn (ich|du|er|sie|wir) würde(?:st|n)? (haben|sein)\b", text, re.I):
        subj, inf = m.groups()
        form = ("hätte" if inf.lower() == "haben" else "wäre")
        out.append(Correction(
            original=m.group(0), corrected=f"wenn {subj} {form}", error_type="konjunktiv_form",
            explanation_de="Bei „haben“ und „sein“ benutzt man „hätte“/„wäre“, nicht „würde haben/sein“.",
            explanation_en="With 'haben' and 'sein' use 'hätte'/'wäre', not 'würde haben/sein'."))

    for m in re.finditer(rf"\bdas ({SUBJ})\b", text):
        out.append(Correction(
            original=m.group(0), corrected="dass " + m.group(1), error_type="rechtschreibung",
            explanation_de="Die Konjunktion heißt „dass“ (mit ss); „das“ ist Artikel oder Pronomen.",
            explanation_en="The conjunction is 'dass' (double s); 'das' is an article or pronoun."))

    for m in re.finditer(r"\bwegen (dem|den)\b", text, re.I):
        out.append(Correction(
            original=m.group(0), corrected="wegen " + ("des" if m.group(1).lower() == "dem" else "der"), error_type="kasus",
            explanation_de="„wegen“ steht in der Schriftsprache mit dem Genitiv (das Nomen bekommt -s/-es).",
            explanation_en="'wegen' takes the genitive in written German (the noun gets -s/-es)."))
    return out


def grade_writing(ex: Exercise, text: str) -> Feedback:
    words = re.findall(r"[\wäöüÄÖÜß]+", text)
    n = len(words)
    corrections = _writing_rules(text)
    score = 1.0 - 0.15 * min(len(corrections), 4)
    notes_de, notes_en = [], []

    if n < ex.min_words:
        score -= 0.25
        notes_de.append(f"Zu kurz ({n} von mindestens {ex.min_words} Wörtern).")
        notes_en.append(f"Too short ({n} of at least {ex.min_words} words).")
    feats = ex.required_features
    low = text.lower()
    if "konnektoren" in feats and sum(1 for c in CONNECTORS if re.search(rf"\b{c}\b", low)) < 2:
        score -= 0.15
        corrections.append(Correction(
            original="", corrected="(mindestens zwei Konnektoren)", error_type="fehlende_struktur",
            explanation_de="Verwenden Sie mindestens zwei Konnektoren, z. B. „obwohl“, „deshalb“, „außerdem“.",
            explanation_en="Use at least two connectors, e.g. 'obwohl', 'deshalb', 'außerdem'."))
    if "konjunktiv2" in feats and len(KONJ2.findall(text)) < 3:
        score -= 0.2
        corrections.append(Correction(
            original="", corrected="(mindestens drei Sätze mit Konjunktiv II)", error_type="fehlende_struktur",
            explanation_de="Die Aufgabe verlangt Konjunktiv II (hätte, wäre, würde …).",
            explanation_en="The task requires Konjunktiv II (hätte, wäre, würde …)."))
    if "passiv" in feats and not PASSIVE.search(text):
        score -= 0.15
        corrections.append(Correction(
            original="", corrected="(mindestens ein Passivsatz)", error_type="fehlende_struktur",
            explanation_de="Die Aufgabe verlangt Passiv (wird … gemacht).",
            explanation_en="The task requires the passive (wird … gemacht)."))

    score = max(0.0, round(score, 2))
    verdict = "correct" if score >= 0.85 else "partially_correct" if score >= 0.5 else "incorrect"
    corrected = text
    for c in corrections:
        if c.original:
            corrected = corrected.replace(c.original, c.corrected)
    de = " ".join(notes_de) or ("Gut gemacht." if score >= 0.85 else "Einige Punkte sollten Sie noch überarbeiten.")
    en = " ".join(notes_en) or ("Nice work." if score >= 0.85 else "A few points to revise.")
    en += " (Offline mode: only a small set of rules is checked — not a full review.)"
    return Feedback(verdict=verdict, score=score, corrected_text=corrected, corrections=corrections,
                    summary_de=de, summary_en=en, graded_by="rules")


def grade(ex: Exercise, answer: str) -> Feedback:
    return grade_writing(ex, answer) if ex.type == "writing" else grade_closed(ex, answer)
