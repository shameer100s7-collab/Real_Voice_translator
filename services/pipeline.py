"""One conversational turn, start to finish, as a stream of events.

The pipeline is a generator of small dicts so that a transport (NDJSON over
HTTP, or a terminal printer in the CLI) can forward them unchanged. That keeps
the latency choreography in one place and out of the routes.

Ordering rule that matters: audio for sentence one is emitted as soon as it is
synthesised, while the model is still writing sentence two. Correctness is
recovered at the end -- if the finished text fails validation, a ``replace``
event supersedes what was shown.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from groq import Groq

from services import stt, translate, tts
from services.cache import AudioCache
from services.languages import Language, matches_script, resolve

__all__ = ["run_turn", "REJECTION_MESSAGES"]


# Copy that the interface can show verbatim (plan: "States, all designed").
REJECTION_MESSAGES = {
    "empty_upload": "Nothing was recorded. Hold the button while you speak.",
    "empty": "Nothing was picked up. Hold the button while you speak.",
    "too_short": "That was too short to translate. Hold a little longer.",
    "no_speech": "Only background noise was picked up. Try again, a bit closer.",
    "low_confidence": "That didn't come through clearly. Could you say it again?",
    "hallucination": "Only background noise was picked up. Try again, a bit closer.",
    "repetition": "That didn't come through clearly. Could you say it again?",
}

_CJK_SCRIPTS = {"han", "kana"}


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


async def run_turn(
    audio: bytes,
    filename: str = "recording.webm",
    *,
    source: Language | None = None,
    target: Language,
    duration: float | None = None,
    client: Groq | None = None,
    cache: AudioCache | None = None,
) -> AsyncIterator[dict[str, Any]]:
    started = time.perf_counter()
    cache = cache or AudioCache()

    # --- 1. hear it -------------------------------------------------------
    try:
        heard = await stt.transcribe(
            audio, filename, language=source, duration=duration, client=client
        )
    except stt.STTError as exc:
        yield {"t": "error", "code": "stt_failed", "message": str(exc)}
        yield {"t": "done", "ok": False, "ms": _ms(started)}
        return

    if heard.rejected:
        yield {
            "t": "stt",
            "text": "",
            "rejected": heard.rejected,
            "ms": _ms(started),
        }
        yield {
            "t": "error",
            "code": heard.rejected,
            "message": REJECTION_MESSAGES.get(heard.rejected, "That didn't come through."),
        }
        yield {"t": "done", "ok": False, "ms": _ms(started)}
        return

    source_language = source or heard.language or resolve(None)
    yield {
        "t": "stt",
        "text": heard.text,
        "lang": source_language.bcp47,
        "detected": heard.language.bcp47 if heard.language else None,
        "ms": _ms(started),
    }

    # --- 2. speak it back unchanged when both sides share a language ------
    if source_language.bcp47 == target.bcp47:
        try:
            synth = await tts.synthesize(heard.text, target, cache)
        except tts.TTSError as exc:
            yield {"t": "error", "code": "tts_failed", "message": str(exc)}
            yield {"t": "done", "ok": False, "ms": _ms(started)}
            return
        yield {"t": "delta", "text": heard.text}
        yield {
            "t": "audio",
            "seq": 1,
            "url": f"/audio/{synth.path.name}",
            "text": heard.text,
            "backend": synth.backend,
            "cached": synth.cached,
            "ms": _ms(started),
        }
        yield {"t": "done", "ok": True, "same_language": True, "ms": _ms(started)}
        return

    # --- 3. translate, synthesising each finished sentence ----------------
    chunker = translate.SentenceChunker(cjk=target.script.value in _CJK_SCRIPTS)
    pending: list[tuple[str, asyncio.Task]] = []
    emitted = 0
    spoken_texts: list[str] = []
    pieces: list[str] = []
    first_delta_ms: int | None = None
    first_audio_ms: int | None = None
    script_rejected = False

    def audio_event(seq: int, sentence: str, synth: tts.Synthesized) -> dict[str, Any]:
        return {
            "t": "audio",
            "seq": seq,
            "url": f"/audio/{synth.path.name}",
            "text": sentence,
            "backend": synth.backend,
            "cached": synth.cached,
            "ms": _ms(started),
        }

    try:
        stream = translate.stream_translation(
            heard.text, source_language, target, client=client
        )
        async for delta in stream:
            if first_delta_ms is None:
                first_delta_ms = _ms(started)
            pieces.append(delta)
            yield {"t": "delta", "text": delta}

            for sentence in chunker.feed(delta):
                # Check the first sentence before trusting anything: the usual
                # failure is the model answering in the source language.
                if not pending and not script_rejected and not matches_script(sentence, target):
                    script_rejected = True
                    break
                spoken_texts.append(sentence)
                pending.append((sentence, asyncio.create_task(tts.synthesize(sentence, target, cache))))

            if script_rejected:
                break

            # Give synthesis a chance to progress before we look for finished
            # clips. One loop turn, no delay; without it a fast backend could
            # finish work we would otherwise only pick up after the stream.
            await asyncio.sleep(0)

            # Emit audio in order, as soon as the head of the queue is ready.
            while emitted < len(pending) and pending[emitted][1].done():
                sentence, task = pending[emitted]
                synth = task.result()
                if first_audio_ms is None:
                    first_audio_ms = _ms(started)
                yield audio_event(emitted + 1, sentence, synth)
                emitted += 1

        if not script_rejected:
            remainder = chunker.flush()
            if remainder:
                spoken_texts.append(remainder)
                pending.append((remainder, asyncio.create_task(tts.synthesize(remainder, target, cache))))

    except (translate.TranslationError, tts.TTSError) as exc:
        for _, task in pending[emitted:]:
            task.cancel()
        yield {"t": "error", "code": getattr(exc, "code", "translation_failed"), "message": str(exc)}
        yield {"t": "done", "ok": False, "ms": _ms(started)}
        return

    # --- 4. repair the rare bad translation ------------------------------
    joined = translate.clean("".join(pieces))
    ok, reason = translate.acceptable(heard.text, joined, target)
    if script_rejected or not ok:
        for _, task in pending[emitted:]:
            task.cancel()
        try:
            repaired = await translate.translate_once(
                heard.text, source_language, target, client=client
            )
        except translate.TranslationError as exc:
            yield {"t": "error", "code": exc.code, "message": str(exc)}
            yield {"t": "done", "ok": False, "ms": _ms(started)}
            return

        yield {"t": "replace", "text": repaired, "reason": "script" if script_rejected else reason}
        repair_chunker = translate.SentenceChunker(
            cjk=target.script.value in _CJK_SCRIPTS
        )
        repaired_sentences = repair_chunker.feed(repaired)
        tail = repair_chunker.flush()
        if tail:
            repaired_sentences.append(tail)

        seq = emitted
        pending = []
        for sentence in repaired_sentences:
            seq += 1
            try:
                synth = await tts.synthesize(sentence, target, cache)
            except tts.TTSError as exc:
                yield {"t": "error", "code": "tts_failed", "message": str(exc)}
                yield {"t": "done", "ok": False, "ms": _ms(started)}
                return
            yield audio_event(seq, sentence, synth)
        spoken_texts = repaired_sentences
        emitted = seq

    # --- 5. drain anything still synthesising ----------------------------
    while emitted < len(pending):
        sentence, task = pending[emitted]
        try:
            synth = await task
        except tts.TTSError as exc:
            yield {"t": "error", "code": "tts_failed", "message": str(exc)}
            yield {"t": "done", "ok": False, "ms": _ms(started)}
            return
        if first_audio_ms is None:
            first_audio_ms = _ms(started)
        yield audio_event(emitted + 1, sentence, synth)
        emitted += 1

    yield {
        "t": "done",
        "ok": True,
        "ms": _ms(started),
        "ttft_ms": first_delta_ms,
        "first_audio_ms": first_audio_ms,
        "sentences": len(spoken_texts),
        "text": joined if ok and not script_rejected else None,
    }
