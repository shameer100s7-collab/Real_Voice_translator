"""Text to speech.

edge-tts is the primary engine: neural voices, ~100 languages, no key, and
noticeably better than gTTS. It is also an unofficial endpoint that has
already returned 503 once in this project and once silently dropped a voice
(de-DE-KatjaNeural), so nothing here may assume it works. gTTS is the
fallback; when neither can speak, the turn fails with a typed error instead
of silence.

Output is cached by text and voice, so replaying a turn is free and a retry
after a failure costs nothing.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import config
from services.cache import AudioCache, digest
from services.languages import Language

__all__ = ["Synthesized", "TTSError", "synthesize", "available_voices"]


class TTSError(RuntimeError):
    pass


@dataclass
class Synthesized:
    path: Path
    backend: str
    cached: bool
    elapsed_ms: int


_voices: dict[str, str] | None = None
_voice_lock = asyncio.Lock()


async def _load_voices() -> dict[str, str]:
    global _voices
    async with _voice_lock:
        if _voices is not None:
            return _voices
        import edge_tts

        listing = await edge_tts.list_voices()
        _voices = {voice["ShortName"]: voice["Locale"] for voice in listing}
        return _voices


def reset_voice_cache() -> None:
    """Test hook: forget the voice list fetched from the live service."""
    global _voices
    _voices = None


async def available_voices() -> dict[str, str]:
    return await _load_voices()


async def _resolve_voice(language: Language) -> str:
    """Return a usable edge voice, degrading to a same-language sibling.

    Voice ids are not stable; if the configured one disappeared, any voice
    for the same locale will do, and only if that fails do we give up.
    If the voice *listing* itself cannot be fetched (DNS to the speech host
    is flaky on some networks), fall back to the configured id and let the
    synthesis attempt be the judge.
    """
    try:
        voices = await _load_voices()
    except Exception:  # noqa: BLE001 - listing is optional, speaking is not
        return language.edge_voice

    if language.edge_voice in voices:
        return language.edge_voice

    locale_prefix = language.edge_voice.rsplit("-", 1)[0]  # de-DE
    base_prefix = locale_prefix.split("-", 1)[0]  # de
    for prefix in (locale_prefix, base_prefix):
        for short_name in voices:
            if short_name.startswith(prefix + "-"):
                return short_name
    raise TTSError(f"No edge voice available for {language.name}.")


async def _retry(operation, attempts: int = 3, base_delay: float = 0.35):
    """Retry a flaky network step. DNS failures are fast, so this is cheap."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return await operation()
        except Exception as exc:  # noqa: BLE001 - engine failover is the caller's job
            last = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(base_delay * (2**attempt))
    assert last is not None
    raise last


async def _edge_bytes(text: str, voice: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    collected = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            collected.extend(chunk["data"])
    return bytes(collected)


def _gtts_bytes(text: str, code: str) -> bytes:
    from gtts import gTTS

    speech = gTTS(text=text, lang=code)
    buffer = BytesIO()
    speech.write_to_fp(buffer)
    return buffer.getvalue()


async def synthesize(text: str, language: Language, cache: AudioCache | None = None) -> Synthesized:
    """Speak ``text`` and return a cached mp3 path."""
    settings = config.get_settings()
    cache = cache or AudioCache()
    started = time.perf_counter()
    text = text.strip()
    if not text:
        raise TTSError("Nothing to speak.")

    # --- primary: edge-tts -------------------------------------------------
    if settings.tts_primary == "edge":
        try:
            voice = await _resolve_voice(language)
        except Exception:
            voice = None
        if voice:
            key = digest("tts-v1", voice, text)
            cached_path = cache.get(key)
            if cached_path:
                return Synthesized(
                    path=cached_path,
                    backend="edge",
                    cached=True,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            try:
                audio = await _retry(lambda: _edge_bytes(text, voice))
                if audio:
                    path = cache.put(key, audio)
                    return Synthesized(
                        path=path,
                        backend="edge",
                        cached=False,
                        elapsed_ms=int((time.perf_counter() - started) * 1000),
                    )
            except Exception:  # noqa: BLE001 - fall through to gTTS
                pass

    # --- fallback: google translate TTS -----------------------------------
    if settings.tts_fallback == "gtts":
        if not language.gtts:
            raise TTSError(f"No fallback voice for {language.name}.")
        key = digest("tts-v1", f"gtts:{language.gtts}", text)
        cached_path = cache.get(key)
        if cached_path:
            return Synthesized(
                path=cached_path,
                backend="gtts",
                cached=True,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        try:
            audio = await _retry(
                lambda: asyncio.to_thread(_gtts_bytes, text, language.gtts), attempts=2
            )
        except Exception as exc:  # noqa: BLE001
            raise TTSError(f"Could not synthesize speech: {type(exc).__name__}: {exc}") from exc
        if not audio:
            raise TTSError("Synthesis returned no audio.")
        path = cache.put(key, audio)
        return Synthesized(
            path=path,
            backend="gtts",
            cached=False,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    raise TTSError("No speech engine is configured.")
