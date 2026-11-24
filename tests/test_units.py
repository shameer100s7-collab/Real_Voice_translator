"""Unit tests for the pieces that fail silently in production: the gates,
the chunker thresholds, and the codes."""

from __future__ import annotations

import asyncio

import pytest

from services import languages as lang
from services import stt, translate, tts
from services.cache import AudioCache, digest


# --- script and code resolution -----------------------------------------

def test_every_language_has_a_voice_and_a_script():
    for language in lang.LANGUAGES:
        assert language.edge_voice.endswith("Neural")
        assert language.native
        # Latin targets cannot be verified by script, everything else must have one.
        assert language.script


@pytest.mark.parametrize(
    "given,expected",
    [
        ("zh", "zh-CN"),
        ("zh-hant", "zh-CN"),
        ("iw", "he-IL"),
        ("no", "nb"),
        ("es-419", "es"),
        ("EN_us", "en"),
        ("fil", "fil"),
    ],
)
def test_aliases_resolve(given, expected):
    assert lang.get(given).bcp47 == expected


def test_unknown_language_falls_back_but_get_raises():
    assert lang.resolve("klingon", default="en").bcp47 == "en"
    with pytest.raises(LookupError):
        lang.get("klingon")


def test_detector_output_may_be_a_name():
    assert lang.from_detected("japanese").bcp47 == "ja"
    assert lang.from_detected("ja").bcp47 == "ja"
    assert lang.from_detected("Klingon") is None
    assert lang.from_detected(None) is None


def test_script_check_catches_wrong_language_output():
    japanese = lang.get("ja")
    arabic = lang.get("ar")
    assert lang.matches_script("駅までどのくらいですか", japanese)
    assert not lang.matches_script("How far is the station?", japanese)
    # Latin proper nouns inside a CJK sentence must not fail the check.
    assert lang.matches_script("Wi-Fiは駅にあります", japanese)
    assert lang.matches_script("كم تبعد المحطة؟", arabic)
    assert not lang.matches_script("How far?", arabic)


# --- Whisper gates ------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Thank you for watching.",
        "Thanks for watching!",
        "Subtitles by the Amara.org community",
        "[Music]",
        "(applause)",
        "",
        "   ",
    ],
)
def test_hallucinations_are_caught(text):
    assert stt.is_hallucination(text)


@pytest.mark.parametrize("text", ["No.", "Yes", "Two stops.", "ありがとう"])
def test_real_short_speech_is_kept(text):
    assert not stt.is_hallucination(text)


def _payload(text="How far is the station?", language="english", duration=3.0, **segment):
    base = {"no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.2}
    base.update(segment)
    return {"text": text, "language": language, "duration": duration, "segments": [base]}


def test_gate_rejects_silence_noise_and_repetition():
    assert stt._gate(_payload(no_speech_prob=0.9), b"x" * 12000, 3.0).rejected == "no_speech"
    assert stt._gate(_payload(avg_logprob=-1.6), b"x" * 12000, 3.0).rejected == "low_confidence"
    assert stt._gate(_payload(compression_ratio=3.0), b"x" * 12000, 3.0).rejected == "repetition"
    # No duration from the API (unlikely) falls back to the client's measurement.
    assert stt._gate(_payload(duration=None), b"x" * 12000, 0.2).rejected == "too_short"


def test_gate_accepts_a_normal_utterance():
    result = stt._gate(_payload(), b"x" * 12000, 3.0)
    assert result.ok
    assert result.language.bcp47 == "en"


def test_rejected_transcription_never_carries_text():
    result = stt._gate(_payload(text="Thank you for watching."), b"x" * 12000, 3.0)
    assert result.text == ""
    assert result.rejected == "hallucination"


# --- sentence chunker ---------------------------------------------------

def test_chunker_first_sentence_is_allowed_to_be_short():
    chunker = translate.SentenceChunker()
    assert chunker.feed("Station's close.") == ["Station's close."]


def test_chunker_waits_for_length_on_later_sentences():
    chunker = translate.SentenceChunker()
    assert chunker.feed("It is close. Yes.") == ["It is close."]
    # "Yes." is a real sentence but too short to be worth its own audio clip:
    # it stays in the buffer until more arrives.
    assert chunker.buffer.strip() == "Yes."
    assert chunker.feed(" It is a short walk of ten minutes.") == [
        "Yes. It is a short walk of ten minutes."
    ]


def test_chunker_does_not_split_on_abbreviations():
    chunker = translate.SentenceChunker()
    assert chunker.feed("The lecture by Prof. Tanaka was quite long today.") == [
        "The lecture by Prof. Tanaka was quite long today."
    ]


def test_chunker_cjk_uses_tighter_thresholds():
    chunker = translate.SentenceChunker(cjk=True)
    assert chunker.feed("駅は近いです。") == ["駅は近いです。"]


def test_chunker_flush_is_idempotent():
    chunker = translate.SentenceChunker()
    chunker.feed("no terminator")
    assert chunker.flush() == "no terminator"
    assert chunker.flush() is None


# --- output cleaning and validation -------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("**Translation:** こんにちは", "こんにちは"),
        ("Here's the translation: こんにちは", "こんにちは"),
        ('"こんにちは"', "こんにちは"),
        ("- こんにちは", "こんにちは"),
    ],
)
def test_clean_strips_model_chatter(raw, expected):
    assert translate.clean(raw) == expected


def test_acceptable_rejects_wrong_script_and_wild_lengths():
    japanese = lang.get("ja")
    assert translate.acceptable("where is it", "どこですか", japanese) == (True, "ok")
    assert translate.acceptable("where is it", "where is it", japanese)[1] == "script"
    assert translate.acceptable("where is it please", "あ", japanese)[1] == "too_short"
    assert translate.acceptable("yes", "はい" * 40, japanese)[1] == "too_long"


# --- cache --------------------------------------------------------------

def test_cache_round_trip_and_atomicity(tmp_path):
    cache = AudioCache(tmp_path)
    key = digest("tts-v1", "en-US-AriaNeural", "hello")
    assert cache.get(key) is None
    path = cache.put(key, b"ID3fake")
    assert path.read_bytes() == b"ID3fake"
    assert cache.get(key) == path
    assert not list(tmp_path.glob("*.part"))
    with pytest.raises(ValueError):
        cache.put(key, b"")


def test_digest_is_stable_and_part_separated():
    assert digest("a", "b") == digest("a", "b")
    assert digest("a", "b") != digest("ab")


# --- tts fallback -------------------------------------------------------

def test_tts_falls_back_to_gtts_and_then_caches(monkeypatch, tmp_path):
    async def fake_voice(language):
        return "en-US-AriaNeural"

    async def broken_edge(text, voice):
        raise RuntimeError("503 Service Unavailable")

    monkeypatch.setattr(tts, "_resolve_voice", fake_voice)
    monkeypatch.setattr(tts, "_edge_bytes", broken_edge)
    monkeypatch.setattr(tts, "_gtts_bytes", lambda text, code: b"ID3gtts")

    cache = AudioCache(tmp_path)
    first = asyncio.run(tts.synthesize("Hello there.", lang.get("en"), cache))
    assert first.backend == "gtts"
    assert first.cached is False

    second = asyncio.run(tts.synthesize("Hello there.", lang.get("en"), cache))
    assert second.cached is True
    assert second.path.read_bytes() == b"ID3gtts"
