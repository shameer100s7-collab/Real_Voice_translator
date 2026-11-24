"""Speech to text.

Wraps Groq's Whisper endpoint, and -- more importantly -- refuses to pass on
the junk it sometimes returns. Fed half a second of room noise, Whisper will
confidently answer "Thank you for watching"; translated and spoken aloud, that
is the worst-looking failure this product has. Every gate here exists because
of a specific observed failure, not for symmetry.

Note the endpoint choice: ``audio/transcriptions``, never
``audio/translations`` -- the latter only ever produces English, which would
quietly cap the whole app at one target language.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from groq import Groq

import config
from services.languages import Language, from_detected

__all__ = ["Transcription", "STTError", "transcribe", "is_hallucination"]


class STTError(RuntimeError):
    """Transcription could not be attempted or completed."""


# Phrases Whisper emits over silence, music or noise. Matched after the text
# is lowercased and stripped to letters, so punctuation cannot hide them.
_HALLUCINATIONS = (
    "thank you for watching",
    "thanks for watching",
    "thank you so much for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "subtitle by",
    "transcription by",
    "transcribed by",
    "amara org",
    "www mooji org",
    "untertitel der amara org community",
    "字幕由amara org社区提供",
    "ご視聴ありがとうございました",
)

# Bracketed stage directions, which are never real speech in this product.
_SOUND_TAG = re.compile(r"^[\[(（【].*[\])）】]$")

_NO_SPEECH_LIMIT = 0.60
_LOGPROB_FLOOR = -1.0
_COMPRESSION_LIMIT = 2.4
_MIN_SECONDS = 0.4


@dataclass
class Transcription:
    text: str
    language: Language | None = None
    duration_s: float | None = None
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    # Set when the audio was rejected; ``text`` is then empty.
    rejected: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return bool(self.text) and self.rejected is None


def _normalise(text: str) -> str:
    letters = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", letters).strip()


def is_hallucination(text: str) -> bool:
    normalised = _normalise(text)
    if not normalised:
        return True
    if _SOUND_TAG.match(text.strip()):
        return True
    return any(normalised.startswith(phrase) for phrase in _HALLUCINATIONS)


def estimate_seconds(size_bytes: int) -> float:
    """Rough duration for containers we cannot decode server-side.

    Opus in WebM from Chrome lands near 32 kbps, i.e. ~4 kB/s. Only used to
    decide whether audio is implausibly short, so precision is irrelevant.
    """
    return size_bytes / 4000.0


def _build_client() -> Groq:
    settings = config.get_settings()
    settings.validate()
    return Groq(api_key=settings.groq_api_key)


def _call(
    client: Groq,
    model: str,
    audio: bytes,
    filename: str,
    language: str | None,
) -> dict:
    try:
        result = client.audio.transcriptions.create(
            file=(filename, audio),
            model=model,
            response_format="verbose_json",
            temperature=0.0,
            language=language,
        )
    except Exception as exc:  # noqa: BLE001 - normalised into STTError
        raise STTError(f"Transcription request failed: {type(exc).__name__}: {exc}") from exc
    # The SDK returns a pydantic model; keep the dict shape so callers and
    # tests never depend on the SDK's model classes.
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return dict(result)


def _gate(payload: dict, audio: bytes, duration: float | None) -> Transcription:
    segments = payload.get("segments") or []
    no_speech = max((float(s.get("no_speech_prob") or 0.0) for s in segments), default=None)
    logprob_values = [float(s.get("avg_logprob")) for s in segments if s.get("avg_logprob") is not None]
    avg_logprob = min(logprob_values) if logprob_values else None
    compression = max((float(s.get("compression_ratio") or 0.0) for s in segments), default=None)

    text = (payload.get("text") or "").strip()
    language = from_detected(payload.get("language"))
    measured = payload.get("duration") or duration or estimate_seconds(len(audio))

    transcription = Transcription(
        text=text,
        language=language,
        duration_s=float(measured) if measured else None,
        no_speech_prob=no_speech,
        avg_logprob=avg_logprob,
        raw=payload,
    )

    if text and is_hallucination(text):
        transcription.rejected = "hallucination"
    elif transcription.duration_s is not None and transcription.duration_s < _MIN_SECONDS:
        transcription.rejected = "too_short"
    elif no_speech is not None and no_speech > _NO_SPEECH_LIMIT:
        transcription.rejected = "no_speech"
    elif avg_logprob is not None and avg_logprob < _LOGPROB_FLOOR:
        transcription.rejected = "low_confidence"
    elif compression is not None and compression > _COMPRESSION_LIMIT:
        transcription.rejected = "repetition"
    elif not text:
        transcription.rejected = "empty"

    if transcription.rejected:
        transcription.text = ""
    return transcription


async def transcribe(
    audio: bytes,
    filename: str = "recording.webm",
    *,
    language: Language | None = None,
    duration: float | None = None,
    client: Groq | None = None,
) -> Transcription:
    """Transcribe one recorded turn.

    ``language`` pins the source language; pass ``None`` to let Whisper detect
    it (correct for two-way mode, where each speaker switches language).
    """
    if not audio:
        return Transcription(text="", rejected="empty_upload")

    settings = config.get_settings()
    client = client or _build_client()

    payload = await asyncio.to_thread(
        _call,
        client,
        settings.stt_model,
        audio,
        filename,
        language.whisper if language else None,
    )
    return _gate(payload, audio, duration)
