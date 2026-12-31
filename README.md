---
title: Übungsheft – German tutor
emoji: 📓
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: B1→B2 German tutor agent with spaced repetition
---

# Übungsheft – a German tutor agent for B1 → B2

A small personal tool I built for myself while working toward B2 German, and a way to practise building an LLM agent with tool use, persistence and tests. It is not a product and not a replacement for a teacher.

It gives me exercises at my current level, checks what I write, tells me *why* something is wrong (in German and English), schedules reviews with spaced repetition, and keeps a per-skill level model so the difficulty follows me. There is an optional speaking drill based on speech-to-text.

| Study session | Feedback in "red pen" | Progress |
|---|---|---|
| ![exercise](docs/desktop-exercise.png) | ![feedback](docs/desktop-feedback.png) | ![dashboard](docs/desktop-dashboard.png) |

| Pronunciation drill | Mobile feedback | Mobile progress |
|---|---|---|
| ![speaking](docs/desktop-pronunciation.png) | ![m-feedback](docs/mobile-feedback.png) | ![m-dash](docs/mobile-dashboard.png) |

*The screenshots are real, taken from the running app in offline (mock) mode by `scripts/screenshots.py`. The data in them comes from a scripted demo session (a few deliberately wrong answers such as "falsch"), not from my actual study history. The speaking screenshot uses macOS text-to-speech audio with "mir" instead of "mich", not a human recording.*

## What it does

- **Exercises** in seven skills: Konjunktiv II, Passiv, Nebensätze, Adjektivendungen, Präpositionen & Kasus, vocabulary in context, and B2 writing prompts. Formats: gap-fill, sentence transformation, multiple-choice vocabulary, free writing.
- **Grading with structured feedback.** Every answer produces a validated `Feedback` object: verdict, score 0–1, corrected text, and a list of corrections, each with an error category plus a short German and English explanation.
- **Real spaced repetition.** SM-2, persisted in SQLite. Wrong answers come back after 10 minutes; correct ones at 1, 6, then ×ease days. Writing tasks are graded but not scheduled (repeating the same prompt is pointless).
- **Level model.** Each skill has a level from 1 (early B1) to 5 (hard B2), updated Elo-style after every answer. The agent picks difficulty near the level. Every logged error feeds the error-type breakdown on the dashboard.
- **Dashboard.** Streak (14-day strip), cards due, per-skill levels, error types, latest corrections.
- **Pronunciation (optional).** Record in the browser or upload audio, transcribe with faster-whisper (default `small`, CPU, int8), align the transcript against the target sentence and mark each word as heard / close / heard differently / not heard.

## Architecture

```
 browser (single HTML file, no build step)
    │  JSON / multipart
 FastAPI  app/main.py
    │
 Tutor  app/tutor.py ── two tool-use loops ──► LLM interface  app/llm.py
    │                                             ├─ AnthropicLLM  (claude-haiku-5-5 by default)
    │                                             └─ MockLLM       (scripted planner, no key needed)
    ├─ tools: get_learner_model · get_due_items · generate_exercise · select_exercise
    │         grade_answer · log_error · update_learner_model · schedule_review
    ├─ grading.py   exact-match + rule checks (also the fallback)
    ├─ srs.py       SM-2 (pure functions)
    └─ store.py     SQLite: cards · reviews · errors · skill_levels
```

**Two agent loops.**
1. *Next item:* the model calls `get_learner_model` and `get_due_items`, then either selects a due card or calls `generate_exercise` for the weakest skill, and finishes with `select_exercise(reason)`. The reason is shown to me ("Your weakest area right now is …").
2. *Answer:* the model calls `grade_answer`, `log_error` per correction, `update_learner_model`, `schedule_review`, and may call `generate_exercise` for an easier drill if the same error type has occurred 3+ times in 14 days. The "What the tutor agent did" panel in the UI shows the actual tool trace.

**Guard rails, since a model is in the loop**
- The learner's answer, card id and hint flag come from the request. Tool arguments from the model cannot change them (tested).
- Scores and SM-2 quality are computed in code, never taken from model output.
- Model output is validated against Pydantic schemas; an invalid grade or exercise falls back to the rule-based grader or the hand-written bank.
- After each loop, server-side postconditions run any step the model skipped (`grade`, `log_error`, `update model`, `schedule`). The trace marks those `[server fallback]`. If the API call fails entirely, the app still works.
- A correct closed answer is accepted by exact match and never costs an API call; the model is only asked when the deterministic check fails or for writing.

**Offline / mock mode.** Without `ANTHROPIC_API_KEY` (or with `TUTOR_MODE=mock`) a scripted `MockLLM` plays the planner role using the *same* tool protocol, and exercises come from a hand-written bank of 67 items. The mock is **not** a language model: closed exercises are checked by string comparison, and free writing by about five regex rules (e.g. `weil ich bin müde`, `habe gegangen`, `das er`) plus length and required-structure checks. The UI labels this mode "Offline demo".

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # app
pip install -r requirements-speech.txt     # optional: pronunciation drill (downloads the Whisper model on first use)
TUTOR_MODE=mock uvicorn app.main:app_factory --factory --port 8000
# open http://localhost:8000
```

With the real model: `export ANTHROPIC_API_KEY=...` and start without `TUTOR_MODE=mock`. Configure with `TUTOR_MODEL` (default `claude-haiku-5-5`), `TUTOR_DB` (default `tutor.db`) and `WHISPER_MODEL`.

Tests (`pip install -r requirements-dev.txt`):

```bash
pytest -q
```

124 tests cover SM-2 (intervals, ease floor, lapses, quality mapping), the grading and feedback schemas (every bank item is checked against its own answers), the API round trip, persistence, the level model, and the tool-use loop. The real-model path is tested against a scripted fake Anthropic client, covering forced structured output, invalid output, API failure and the model skipping steps.

## Hosting

Not deployed anywhere yet. The repo is set up so that a public copy can't spend my API key or mix people's data.

**Shared-demo mode** (`TUTOR_PUBLIC=1`, already the default in the Docker image; `app/demo.py`):

- **Mock model for everyone by default.** The live model is used only if `ANTHROPIC_API_KEY` *and* `TUTOR_ACCESS_CODE` are set on the server and the visitor enters the code (click the badge in the header). Without the code the Space never calls the API, even if the key is present.
- **Bounded cost.** Live requests are capped per visitor per hour (`TUTOR_LIVE_PER_SESSION_HOUR`, 20) and globally per day (`TUTOR_LIVE_DAILY_LIMIT`, 100); over the cap, requests fall back to the mock.
- **Per-visitor data.** The page generates a random id (kept in `localStorage`) and each id gets its own SQLite file, deleted after 3 idle days, at most 300 files. Clearing site data starts a fresh learner.
- **Rate limits.** 90 API requests/min per client, 6 audio checks/min, audio capped at 4 MB. Limits are in memory and per process, and client IPs come from `X-Forwarded-For`, which can be spoofed. The access code and the daily cap are the real protection, not the IP limit.
- Local use is unchanged: without `TUTOR_PUBLIC=1` it is the single-user app with one DB file.

**Docker:**

```bash
docker build -t tutor .
docker run -p 7860:7860 -v tutor-data:/data tutor                      # shared-demo mode, mock only
docker run -p 7860:7860 -v tutor-data:/data -e TUTOR_PUBLIC=0 \
  -e ANTHROPIC_API_KEY=... tutor                                       # private, my own use
```

The image contains faster-whisper (`WHISPER_MODEL=base` by default there); remove `requirements-speech.txt` from the Dockerfile for a smaller image without the speaking drill. The model downloads into `/data/hf` on first use.

**Hugging Face Space (Docker SDK).** The README front-matter above (`sdk: docker`, `app_port: 7860`) is the Space config. One command, which is a dry run until `--yes`:

```bash
pip install huggingface_hub
python scripts/deploy_hf.py USER/german-tutor                # lists what would be uploaded, creates nothing
HF_TOKEN=hf_... python scripts/deploy_hf.py USER/german-tutor --yes   # creates a PRIVATE Space and uploads
```

Add `--public` to make it public, and `--set-live-secrets` to copy `ANTHROPIC_API_KEY` and `TUTOR_ACCESS_CODE` from the environment into the Space secrets (omit it and the Space stays mock-only). Space disk is ephemeral without persistent storage, which is fine for a demo.

**Render / Fly.io:** deploy the Dockerfile as a web service on port 7860 (or `$PORT`). Persistent disk at `/data` is optional. Free tiers have little RAM; use `WHISPER_MODEL=base` or skip the speech extra.

Browser recording needs HTTPS or localhost. "Upload audio" works anywhere. Inside the huggingface.co Space frame, `localStorage` may be partitioned by the browser, in which case the direct `*.hf.space` URL keeps progress between visits.

## Limitations

- **Small content base.** 67 hand-written exercises. They repeat quickly in mock mode; in LLM mode new ones are generated, but I have only unit-tested that path, **not run it against the live API** (no key in the environment where this was built). Expect to tune the prompts.
- **LLM-generated exercises and grades can be wrong.** I check schema and basic sanity (a gap exists, the answer is non-empty), not grammar. For a language learner a confidently wrong correction is the main risk; treat the explanations as hints and verify anything surprising.
- **Mock grading is shallow.** String matching normalises case, punctuation and ä/ö/ü/ß ↔ ae/oe/ue/ss, nothing else. A correct answer that differs from the reference or `accepted` list is marked wrong.
- **Spaced repetition re-shows the same exercise**, so after a few reviews I remember the sentence rather than the rule. Fresh variants would fix that.
- **Level model is simple.** One number per skill, a fixed step size, no uncertainty. It is not a CEFR assessment.
- **Pronunciation is speech-to-text only.** It reports which words Whisper recognised, not phonemes or accent quality, and Whisper tends to correct toward plausible German, so it is lenient. Numbers may return as digits. I verified it end to end only with synthetic text-to-speech audio, not human speech.
- No accounts. Shared-demo mode isolates visitors by a random id, which is not authentication. Times are server-local, no timezone handling.
- Fonts load from Google Fonts; offline the UI falls back to system fonts.

## Layout

```
app/            backend (main, tutor, llm, grading, srs, store, bank, pronunciation, schemas, taxonomy) + static/index.html
tests/          pytest suite
scripts/        screenshots.py (README screenshots)
Dockerfile      requirements*.txt
```

## License

MIT, see [LICENSE](LICENSE).
