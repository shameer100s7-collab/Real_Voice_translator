"""Pipeline behaviour, with every network call replaced by a fake.

These tests pin down the two properties that cost real money to get wrong:
audio starts before the model finishes, and a translation that comes back in
the wrong language is repaired instead of spoken.
"""

from __future__ import annotations

import asyncio

import pytest

from services import languages as lang
from services import pipeline, stt, translate, tts
from services.cache import AudioCache


async def collect(coroutine) -> list[dict]:
    return [event async for event in coroutine]


def patch_transcription(monkeypatch, transcription: stt.Transcription) -> None:
    async def fake(audio, filename="x", *, language=None, duration=None, client=None):
        return transcription

    monkeypatch.setattr(stt, "transcribe", fake)


def patch_stream(monkeypatch, pieces: list[str]) -> None:
    async def fake(text, source, target, *, client=None, model=None):
        for piece in pieces:
            yield piece

    monkeypatch.setattr(translate, "stream_translation", fake)


def patch_tts(monkeypatch, tmp_path, calls: list[str]) -> None:
    async def fake(text, language, cache=None):
        calls.append(text)
        return tts.Synthesized(
            path=tmp_path / f"clip-{len(calls)}.mp3",
            backend="edge",
            cached=False,
            elapsed_ms=5,
        )

    monkeypatch.setattr(tts, "synthesize", fake)


def heard(text: str = "How far is the station?", code: str = "en") -> stt.Transcription:
    return stt.Transcription(text=text, language=lang.get(code), duration_s=2.4)


def test_happy_path_streams_then_speaks(monkeypatch, tmp_path):
    patch_transcription(monkeypatch, heard())
    patch_stream(
        monkeypatch,
        ["The station is two ", "stops away. It takes about ", "five minutes to walk."],
    )
    calls: list[str] = []
    patch_tts(monkeypatch, tmp_path, calls)

    events = asyncio.run(
        collect(
            pipeline.run_turn(
                b"audio",
                target=lang.get("es"),
                cache=AudioCache(tmp_path),
            )
        )
    )

    kinds = [event["t"] for event in events]
    assert kinds[0] == "stt"
    assert "delta" in kinds
    assert events[-1]["t"] == "done" and events[-1]["ok"] is True

    audio = [event for event in events if event["t"] == "audio"]
    assert [event["seq"] for event in audio] == [1, 2]
    # Order is preserved: what is spoken matches the sentence order.
    assert audio[0]["text"].startswith("The station is two stops away")
    assert audio[1]["text"].startswith("It takes about five minutes")
    assert calls == [event["text"] for event in audio]


def test_audio_is_emitted_before_the_stream_ends(monkeypatch, tmp_path):
    """The pipelining promise: sentence one is spoken while two is written."""
    patch_transcription(monkeypatch, heard())

    seen: list[str] = []

    async def fake_stream(text, source, target, *, client=None, model=None):
        seen.append("sentence one produced")
        yield "The station is two stops away. "
        for piece in ["It takes about ", "five minutes to walk."]:
            yield piece
        seen.append("stream finished")

    monkeypatch.setattr(translate, "stream_translation", fake_stream)

    async def fake_synth(text, language, cache=None):
        return tts.Synthesized(path=tmp_path / "x.mp3", backend="edge", cached=False, elapsed_ms=1)

    monkeypatch.setattr(tts, "synthesize", fake_synth)

    async def scenario():
        first_audio_seen_at = None
        async for event in pipeline.run_turn(
            b"audio", target=lang.get("es"), cache=AudioCache(tmp_path)
        ):
            if event["t"] == "audio" and first_audio_seen_at is None:
                first_audio_seen_at = len(seen)
        return first_audio_seen_at

    position = asyncio.run(scenario())
    assert position == 1, "first audio should arrive after sentence one, before the tail"


def test_silence_is_refused_not_translated(monkeypatch, tmp_path):
    patch_transcription(
        monkeypatch,
        stt.Transcription(text="", language=None, rejected="no_speech"),
    )
    patch_stream(monkeypatch, ["should never be used"])
    calls: list[str] = []
    patch_tts(monkeypatch, tmp_path, calls)

    events = asyncio.run(
        collect(pipeline.run_turn(b"audio", target=lang.get("ja"), cache=AudioCache(tmp_path)))
    )

    kinds = [event["t"] for event in events]
    assert kinds == ["stt", "error", "done"]
    assert events[1]["code"] == "no_speech"
    assert "background noise" in events[1]["message"]
    assert events[-1]["ok"] is False
    assert calls == []


def test_wrong_language_output_is_repaired(monkeypatch, tmp_path):
    patch_transcription(monkeypatch, heard())
    # The model answers in English while translating into Japanese.
    patch_stream(monkeypatch, ["The station is two stops away. "])
    calls: list[str] = []
    patch_tts(monkeypatch, tmp_path, calls)

    async def fake_once(text, source, target, *, client=None, model=None):
        return "駅までは二駅です。"

    monkeypatch.setattr(translate, "translate_once", fake_once)

    events = asyncio.run(
        collect(pipeline.run_turn(b"audio", target=lang.get("ja"), cache=AudioCache(tmp_path)))
    )

    kinds = [event["t"] for event in events]
    assert "replace" in kinds
    assert events[kinds.index("replace")]["reason"] == "script"

    audio = [event for event in events if event["t"] == "audio"]
    assert audio and audio[0]["text"] == "駅までは二駅です。"
    assert events[-1]["ok"] is True


def test_same_language_skips_translation(monkeypatch, tmp_path):
    patch_transcription(monkeypatch, heard("Just repeat me."))
    patch_stream(monkeypatch, ["never called"])
    calls: list[str] = []
    patch_tts(monkeypatch, tmp_path, calls)

    events = asyncio.run(
        collect(pipeline.run_turn(b"audio", target=lang.get("en"), cache=AudioCache(tmp_path)))
    )

    kinds = [event["t"] for event in events]
    assert "delta" in kinds
    assert any(event["t"] == "audio" for event in events)
    assert events[-1]["same_language"] is True
    assert calls == ["Just repeat me."]
