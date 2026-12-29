"""Pronunciation drill = speech-to-text + word alignment. Nothing more.

Whisper tells us which words a recogniser *understood*. We align that transcript
against the target sentence and report word-level mismatches. This is NOT
phoneme-level scoring or accent assessment, and Whisper's language model tends to
"auto-correct" mumbling toward plausible German, so it is lenient.
"""
import difflib
import os
import re
import threading
from typing import Optional

WORD = re.compile(r"[\wäöüÄÖÜß]+(?:-[\wäöüÄÖÜß]+)*")


def tokens(s: str) -> list[str]:
    return WORD.findall(s)


def _norm(w: str) -> str:
    return w.casefold().replace("ß", "ss")


def compare(target: str, transcript: str) -> dict:
    """Word-level alignment of what was heard against the target sentence."""
    t, h = tokens(target), tokens(transcript)
    tn, hn = [_norm(w) for w in t], [_norm(w) for w in h]
    words = [None] * len(t)
    extra: list[str] = []
    sm = difflib.SequenceMatcher(None, tn, hn, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            for k in range(a1 - a0):
                words[a0 + k] = {"word": t[a0 + k], "status": "ok", "heard": h[b0 + k]}
        elif op == "delete":
            for k in range(a0, a1):
                words[k] = {"word": t[k], "status": "missing", "heard": None}
        elif op == "insert":
            extra += h[b0:b1]
        else:  # replace: pair words up in order, leftovers are missing/extra
            n = min(a1 - a0, b1 - b0)
            for k in range(n):
                tw, hw = t[a0 + k], h[b0 + k]
                close = difflib.SequenceMatcher(None, tn[a0 + k], hn[b0 + k]).ratio() >= 0.75
                words[a0 + k] = {"word": tw, "status": "close" if close else "wrong", "heard": hw}
            for k in range(a0 + n, a1):
                words[k] = {"word": t[k], "status": "missing", "heard": None}
            extra += h[b0 + n:b1]
    ok = sum(1 for w in words if w["status"] == "ok")
    score = round(ok / len(t), 2) if t else 0.0
    return {"target": target, "transcript": transcript, "words": words, "extra_words": extra, "score": score,
            "ok": ok, "total": len(t)}


class Transcriber:
    """Lazy faster-whisper wrapper (CPU, int8)."""

    def __init__(self, size: Optional[str] = None):
        self.size = size or os.getenv("WHISPER_MODEL", "small")
        self._model = None
        self._lock = threading.Lock()

    def transcribe(self, path: str) -> str:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(self.size, device="cpu", compute_type="int8")
        segments, _ = self._model.transcribe(
            path, language="de", beam_size=1, vad_filter=True, condition_on_previous_text=False
        )
        return " ".join(s.text.strip() for s in segments).strip()


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False
