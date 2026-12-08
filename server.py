"""HTTP surface for Feather.

Phase 0 scope: health, language registry, and a static mount. The turn
pipeline arrives in Phase 2; the endpoints below are deliberately boring so
that a phone can prove the network and micro-phone path works before any AI
code exists.

Run:
    python server.py
    python server.py --port 8001 --reload
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
from services import languages as lang

import json
from fastapi import File, Form, UploadFile
from fastapi.responses import StreamingResponse

from services import pipeline
from services import languages as lang
from fastapi import FastAPI, HTTPException, Request

VERSION = "0.1.0"
WEB_DIR = Path(__file__).resolve().parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = config.get_settings()
    settings.validate()
    audio_dir = config.ensure_dirs(settings)
    app.state.audio_dir = audio_dir
    app.state.started_at = time.time()
    yield


app = FastAPI(title="Feather", version=VERSION, lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Log enough to prove a phone reached us, without logging audio or keys."""
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if request.url.path.startswith("/api"):
        user_agent = request.headers.get("user-agent", "")[:80]
        print(
            f"{request.method} {request.url.path} -> {response.status_code} "
            f"{elapsed_ms:.0f}ms [{user_agent}]",
            flush=True,
        )
    return response

@app.post("/api/translate")
async def translate_audio(
    audio: UploadFile = File(...),
    target: str = Form(...),
    source: str | None = Form(None),
):
    audio_bytes = await audio.read()

    target_language = lang.resolve(target)
    source_language = lang.resolve(source) if source else None

    async def events():
        async for event in pipeline.run_turn(
            audio=audio_bytes,
            filename=audio.filename or "recording.webm",
            source=source_language,
            target=target_language,
        ):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
    )


@app.get("/api/health")
async def health(request: Request) -> dict[str, object]:
    settings = config.get_settings()
    audio_dir: Path = request.app.state.audio_dir
    try:
        probe = audio_dir / ".writable"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        cache_writable = True
    except OSError:
        cache_writable = False

    return {
        "status": "ok",
        "version": VERSION,
        "uptime_s": round(time.time() - request.app.state.started_at, 1),
        "models": {"stt": settings.stt_model, "chat": settings.chat_model},
        "tts": {"primary": settings.tts_primary, "fallback": settings.tts_fallback},
        "languages": len(lang.LANGUAGES),
        "auth_required": settings.auth_enabled,
        "cache_writable": cache_writable,
        "max_upload_mb": round(settings.max_upload_bytes / (1024 * 1024), 1),
    }


@app.get("/api/languages")
async def list_languages() -> dict[str, object]:
    return {"languages": lang.as_payload()}


@app.exception_handler(404)
async def not_found(request: Request, _exc) -> JSONResponse | FileResponse:
    """Unknown /api paths get JSON; anything else falls back to the app shell."""
    if request.url.path.startswith("/api"):
        return JSONResponse(
            {"error": {"code": "not_found", "message": "No such endpoint."}},
            status_code=404,
        )
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return JSONResponse({"error": {"code": "not_found"}}, status_code=404)

@app.get("/audio/{filename}")
async def serve_audio(filename: str, request: Request):
    if Path(filename).name != filename or not filename.endswith(".mp3"):
        raise HTTPException(status_code=404, detail="Audio file not found")

    audio_path = request.app.state.audio_dir / filename

    if not audio_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")

    return FileResponse(audio_path, media_type="audio/mpeg")

app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    import uvicorn

    settings = config.get_settings()
    argv = sys.argv[1:]
    reload = "--reload" in argv
    port = settings.port
    if "--port" in argv:
        port = int(argv[argv.index("--port") + 1])

    uvicorn.run(
        "server:app",
        host=settings.host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
