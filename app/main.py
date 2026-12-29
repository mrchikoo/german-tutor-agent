"""FastAPI app. `create_app` takes its dependencies so tests can inject a tmp DB and fakes."""
import os
import random
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import pronunciation
from .demo import SID_RE, AccessGate, RateLimiter, Sessions, env_int
from .bank import PRONUNCIATION_SENTENCES
from .llm import DEFAULT_MODEL, LLM, MockLLM, make_llm
from .schemas import AnswerIn, CompareIn, NextIn
from .store import Store
from .taxonomy import ERROR_TYPES, SKILLS
from .tutor import Tutor

STATIC = Path(__file__).parent / "static"
MAX_AUDIO_BYTES = 15 * 1024 * 1024
PUBLIC_MAX_AUDIO_BYTES = 4 * 1024 * 1024


def create_app(db_path: Optional[str] = None, llm: Optional[LLM] = None, transcriber=None,
               public: Optional[bool] = None, gate: Optional[AccessGate] = None) -> FastAPI:
    """public=True (or TUTOR_PUBLIC=1) is the shared-demo mode, see app/demo.py."""
    app = FastAPI(title="German tutor agent", version="0.1.0")
    public = os.getenv("TUTOR_PUBLIC") == "1" if public is None else public
    limiter = RateLimiter()
    if public:
        sessions = Sessions(db_path or os.getenv("TUTOR_DATA_DIR", "demo-data"),
                            ttl_days=env_int("TUTOR_SESSION_TTL_DAYS", 3), max_sessions=env_int("TUTOR_MAX_SESSIONS", 300))
        gate = gate or AccessGate(os.getenv("TUTOR_ACCESS_CODE"), bool(os.getenv("ANTHROPIC_API_KEY")),
                                  env_int("TUTOR_LIVE_DAILY_LIMIT", 100), env_int("TUTOR_LIVE_PER_SESSION_HOUR", 20))
        live_llm: Optional[LLM] = llm  # tests may inject; otherwise built lazily and only when allowed
        mock_llm: LLM = MockLLM()
        store = None
        tutor = None
    else:
        store = Store(db_path or os.getenv("TUTOR_DB", "tutor.db"))
        tutor = Tutor(store, llm or make_llm())
    if transcriber is None and pronunciation.whisper_available():
        transcriber = pronunciation.Transcriber()
    app.state.store, app.state.tutor, app.state.transcriber, app.state.public = store, tutor, transcriber, public

    def ctx(request: Request):
        """(store, tutor) for this request. Public mode: the visitor's own DB, mock model unless unlocked."""
        nonlocal live_llm
        if not public:
            return store, tutor
        sid = request.headers.get("x-session-id", "")
        if not SID_RE.match(sid):
            raise HTTPException(400, "Missing or invalid X-Session-Id")
        st = Store(sessions.open(sid))
        model = mock_llm
        if gate.allow_live(request.headers.get("x-access-code"), sid):
            live_llm = live_llm or make_llm()
            model = live_llm
        return st, Tutor(st, model)

    if public:
        @app.middleware("http")
        async def throttle(request: Request, call_next):
            path = request.url.path
            if path.startswith("/api/") and path != "/api/health":
                ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                      or (request.client.host if request.client else "?"))
                heavy = path == "/api/pronunciation/check"
                ok = limiter.allow(f"ip:{ip}", env_int("TUTOR_RATE_PER_MIN", 90), 60) and \
                    (not heavy or limiter.allow(f"stt:{ip}", env_int("TUTOR_STT_PER_MIN", 6), 60))
                if not ok:
                    return JSONResponse({"detail": "Too many requests. Wait a minute and try again."}, status_code=429,
                                        headers={"Retry-After": "60"})
            return await call_next(request)

    @app.get("/api/health")
    def health(request: Request):
        if public:
            unlocked = gate.code_ok(request.headers.get("x-access-code"))
            mode = {"mock": not unlocked, "model": (live_llm.name if live_llm else os.getenv("TUTOR_MODEL", DEFAULT_MODEL)) if unlocked else MockLLM.name}
            extra = {"public": True, "can_unlock": gate.configured, "unlocked": unlocked}
        else:
            mode, extra = tutor.mode, {"public": False}
        return {"ok": True, "mode": mode, **extra, "whisper": transcriber is not None,
                "whisper_model": getattr(transcriber, "size", None), "skills": SKILLS, "error_types": ERROR_TYPES}

    @app.post("/api/next")
    def next_item(request: Request, body: NextIn = NextIn()):
        return ctx(request)[1].next_exercise(body.focus_skill)

    @app.post("/api/answer")
    def answer(request: Request, body: AnswerIn):
        if not body.answer.strip():
            raise HTTPException(422, "Answer is empty")
        if len(body.answer) > 4000:
            raise HTTPException(422, "Answer is too long (max 4000 characters)")
        try:
            return ctx(request)[1].submit_answer(body.card_id, body.answer, body.hint_used)
        except KeyError:
            raise HTTPException(404, "Unknown card")

    @app.get("/api/dashboard")
    def dashboard(request: Request):
        return ctx(request)[0].dashboard()

    @app.get("/api/pronunciation/sentence")
    def sentence(exclude: str = ""):
        pool = [s for s in PRONUNCIATION_SENTENCES if s != exclude] or PRONUNCIATION_SENTENCES
        return {"sentence": random.choice(pool)}

    @app.post("/api/pronunciation/compare")
    def compare(body: CompareIn):
        return pronunciation.compare(body.target, body.transcript)

    @app.post("/api/pronunciation/check")
    async def check(request: Request, target: str = Form(...), audio: UploadFile = File(...)):
        if public and not SID_RE.match(request.headers.get("x-session-id", "")):
            raise HTTPException(400, "Missing or invalid X-Session-Id")
        if transcriber is None:
            raise HTTPException(503, "Speech recognition is not installed. Run: pip install faster-whisper")
        data = await audio.read()
        if not data:
            raise HTTPException(422, "Empty audio file")
        cap = PUBLIC_MAX_AUDIO_BYTES if public else MAX_AUDIO_BYTES
        if len(data) > cap:
            raise HTTPException(413, f"Audio too large (max {cap // 1024 // 1024} MB)")
        suffix = Path(audio.filename or "rec.webm").suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(data)
        try:
            text = transcriber.transcribe(f.name)
        except Exception as e:
            raise HTTPException(422, f"Could not decode audio ({type(e).__name__})")
        finally:
            os.unlink(f.name)
        return pronunciation.compare(target, text)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def app_factory() -> FastAPI:  # uvicorn app.main:app_factory --factory
    return create_app()
