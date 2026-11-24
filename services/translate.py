"""Translation between languages, with the safeguards that make it shippable.

Three things this module does that a naive prompt-and-print would not:

1. Streams tokens, so the UI can show words as the model writes them.
2. Cuts the stream into speakable sentences, so text-to-speech can start on
   sentence one while the model is still writing sentence three. That
   pipelining, not model speed, is what makes a turn feel fast.
3. Validates the output. Models answer in the source language, add "Here is
   the translation:", or come back empty, and every one of those looks like
   success to a UI that does not check.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass

from groq import Groq

import config
from services.languages import Language, matches_script

__all__ = ["TranslationError", "SentenceChunker", "stream_translation", "translate_once", "clean", "acceptable"]


class TranslationError(RuntimeError):
    def __init__(self, message: str, code: str = "translation_failed") -> None:
        super().__init__(message)
        self.code = code


def _system_prompt(source: Language, target: Language) -> str:
    """Short on purpose: prefill length is paid before the first token.

    Measured on this connection, a ~180-token prompt cost ~1.0s to first
    token; the compressed form below brought the same pairs to ~0.6s with no
    visible quality loss.
    """
    same = source.bcp47 == target.bcp47
    lines = [
        f"You are an interpreter. Translate from {source.name} into {target.name}.",
        f"Reply with the {target.name} translation only: no preamble, labels or quotes.",
        "Keep names, numbers, units, currencies and dates exactly as written.",
        "Match the speaker's register. Render idioms as their target-language equivalent.",
        f"Use {target.name}'s normal writing system; never romanise.",
        "Add nothing that is not in the source, and omit nothing.",
    ]
    if same:
        lines.append(f"The text is already in {target.name}; return it unchanged.")
    return "\n".join(lines)


_STRICT_SUFFIX = (
    "\n\nPrevious attempt failed validation. Reply with JSON only, exactly:"
    ' {"translation": "<the translation, nothing else>"}'
)

_PREAMBLE = re.compile(
    r"^(?:here(?:'s| is) (?:the|your) (?:translation|version)|translation|translated(?:\s+text)?|"
    r"english|output)\s*[:\uff1a-]\s*",
    re.IGNORECASE,
)
_MARKDOWN = re.compile(r"(\*\*|__|`+|^#{1,6}\s+|^\s*[-*]\s+)", re.MULTILINE)


def clean(text: str) -> str:
    """Strip what models add around a translation. Idempotent."""
    value = text.strip()
    value = _MARKDOWN.sub("", value)
    value = _PREAMBLE.sub("", value)
    value = value.strip().strip('"\'“”‘’').strip()
    return value


@dataclass
class _ChunkState:
    emitted: int = 0


class SentenceChunker:
    """Groups a token stream into sentences worth sending to TTS.

    The first chunk is allowed to be short so audio starts sooner; later ones
    are held back to something with enough prosody to sound human. CJK needs
    different thresholds because a whole clause fits in a third of the
    characters.
    """

    _BOUNDARIES = ".!?\u3002\uff01\uff1f\u2026\n"
    _ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "prof", "vs", "etc", "e.g", "i.e", "sr", "jr"}

    def __init__(self, *, cjk: bool = False) -> None:
        self.buffer = ""
        self.cjk = cjk
        self.first_min = 6 if cjk else 12
        self.rest_min = 14 if cjk else 30
        self.state = _ChunkState()

    @property
    def _minimum(self) -> int:
        return self.first_min if self.state.emitted == 0 else self.rest_min

    def feed(self, delta: str) -> list[str]:
        self.buffer += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                return out
            sentence = self.buffer[:cut].strip()
            self.buffer = self.buffer[cut:]
            if sentence:
                out.append(sentence)
                self.state.emitted += 1

    def _find_cut(self) -> int | None:
        minimum = self._minimum
        for index, char in enumerate(self.buffer):
            if char not in self._BOUNDARIES:
                continue
            if index + 1 < minimum:
                continue
            if char == "." and self._is_abbreviation(index):
                continue
            end = index + 1
            # Swallow closing quotes/brackets that belong to the sentence.
            while end < len(self.buffer) and self.buffer[end] in "\"')]}\u201d\u2019\uff09":
                end += 1
            return end
        return None

    def _is_abbreviation(self, index: int) -> bool:
        start = index
        while start > 0 and self.buffer[start - 1].isalpha():
            start -= 1
        word = self.buffer[start:index].lower()
        return word in self._ABBREVIATIONS

    def flush(self) -> str | None:
        remainder = self.buffer.strip()
        self.buffer = ""
        if remainder:
            self.state.emitted += 1
            return remainder
        return None


_DONE = object()


async def _stream_from_thread(producer: Callable[[], Iterable[str]]) -> AsyncIterator[str]:
    """Bridge the SDK's synchronous streaming iterator into async code.

    The Groq client is synchronous; calling it on the event loop would block
    every other request. One worker thread per stream is cheap next to the
    network latency it hides.
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def worker() -> None:
        try:
            for piece in producer():
                loop.call_soon_threadsafe(queue.put_nowait, piece)
        except Exception as exc:  # noqa: BLE001 - forwarded to the consumer
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)

    threading.Thread(target=worker, daemon=True, name="translate-stream").start()

    while True:
        item = await queue.get()
        if item is _DONE:
            return
        if isinstance(item, Exception):
            raise TranslationError(f"Translation stream failed: {type(item).__name__}: {item}")
        yield item


def _build_client() -> Groq:
    settings = config.get_settings()
    settings.validate()
    return Groq(api_key=settings.groq_api_key)


async def stream_translation(
    text: str,
    source: Language,
    target: Language,
    *,
    client: Groq | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    """Yield the translation token by token, cleaned at the end by the caller."""
    settings = config.get_settings()
    client = client or _build_client()
    chosen_model = model or settings.chat_model

    def producer() -> Iterable[str]:
        extra = {}
        if settings.translate_reasoning_effort:
            extra["reasoning_effort"] = settings.translate_reasoning_effort
        stream = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": _system_prompt(source, target)},
                {"role": "user", "content": text},
            ],
            temperature=settings.translate_temperature,
            max_tokens=settings.translate_max_tokens,
            stream=True,
            **extra,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async for piece in _stream_from_thread(producer):
        yield piece


def acceptable(source: str, target_text: str, target: Language) -> tuple[bool, str]:
    if not target_text:
        return False, "empty"
    if not matches_script(target_text, target):
        return False, "script"
    ratio = len(target_text) / max(len(source), 1)
    if ratio < 0.25:
        return False, "too_short"
    if ratio > 4.0:
        return False, "too_long"
    return True, "ok"


def _strict_translate(
    client: Groq,
    model: str,
    text: str,
    source: Language,
    target: Language,
) -> str:
    settings = config.get_settings()
    extra = {}
    if settings.translate_reasoning_effort:
        extra["reasoning_effort"] = settings.translate_reasoning_effort
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _system_prompt(source, target) + _STRICT_SUFFIX},
            {"role": "user", "content": text},
        ],
        temperature=0.0,
        max_tokens=settings.translate_max_tokens,
        response_format={"type": "json_object"},
        **extra,
    )
    raw = response.choices[0].message.content or ""
    try:
        return clean(str(json.loads(raw).get("translation", "")))
    except json.JSONDecodeError:
        return clean(raw)


async def translate_once(
    text: str,
    source: Language,
    target: Language,
    *,
    client: Groq | None = None,
    model: str | None = None,
) -> str:
    """Non-streaming translation with one corrective retry.

    Used by the CLI and tests; the HTTP path streams and then runs the same
    validation, retrying strictly only when the streamed result fails.
    """
    if not text.strip():
        raise TranslationError("Nothing to translate.", code="empty_source")

    settings = config.get_settings()
    client = client or _build_client()
    chosen_model = model or settings.chat_model

    pieces: list[str] = []
    async for piece in stream_translation(text, source, target, client=client, model=chosen_model):
        pieces.append(piece)
    candidate = clean("".join(pieces))

    ok, reason = acceptable(text, candidate, target)
    if ok:
        return candidate

    retried = await asyncio.to_thread(_strict_translate, client, chosen_model, text, source, target)
    ok, reason = acceptable(text, retried, target)
    if not ok:
        raise TranslationError(
            f"The translation failed validation ({reason}).", code=f"invalid_translation:{reason}"
        )
    return retried
