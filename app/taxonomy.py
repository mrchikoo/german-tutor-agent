"""Skills and error categories used across the app."""

SKILLS = {
    "konjunktiv2": "Konjunktiv II",
    "passiv": "Passiv",
    "nebensaetze": "Nebensätze",
    "adjektivendungen": "Adjektivendungen",
    "praepositionen": "Präpositionen & Kasus",
    "wortschatz": "Wortschatz im Kontext",
    "schreiben": "Schreiben (B2)",
}

EXERCISE_TYPES = ["gap_fill", "transform", "vocab", "writing"]

ERROR_TYPES = {
    "konjunktiv_form": "Konjunktiv II form",
    "passiv_form": "Passiv form",
    "nebensatz_wortstellung": "Verb position in subordinate clause",
    "wortstellung": "Word order",
    "konnektor": "Connector choice",
    "adjektivendung": "Adjective ending",
    "praeposition": "Preposition",
    "kasus": "Case",
    "hilfsverb": "Auxiliary verb (haben/sein)",
    "wortwahl": "Word choice",
    "rechtschreibung": "Spelling / typo",
    "fehlende_struktur": "Missing required structure",
    "sonstiges": "Other",
}

# Default error category for a wrong answer, per skill.
SKILL_DEFAULT_ERROR = {
    "konjunktiv2": "konjunktiv_form",
    "passiv": "passiv_form",
    "nebensaetze": "nebensatz_wortstellung",
    "adjektivendungen": "adjektivendung",
    "praepositionen": "praeposition",
    "wortschatz": "wortwahl",
    "schreiben": "sonstiges",
}

LEVEL_MIN, LEVEL_MAX, LEVEL_START = 1.0, 5.0, 2.0
