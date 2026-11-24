"""Run one conversational turn from the terminal.

    python -m tools.turn recording.webm --to ja
    python -m tools.turn --say "How far is the station?" --to ja --from en

The ``--say`` form synthesises the source audio itself, so the whole pipeline
can be exercised without a phone in hand. It is the fastest way to answer
"does translation actually work for this language pair".
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from services import pipeline, tts
from services.cache import AudioCache
from services.languages import get, resolve


async def _probe_audio(text: str, lang_code: str) -> bytes:
    """Speak ``text`` with edge-tts and return mp3 bytes to feed back in."""
    import edge_tts

    language = resolve(lang_code, default="en")
    last: Exception | None = None
    # The speech host's DNS is intermittent on some networks; a bare attempt
    # here would make this dev tool look broken half the time.
    for attempt in range(3):
        buffer = bytearray()
        try:
            communicate = edge_tts.Communicate(text, language.edge_voice)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    buffer.extend(chunk["data"])
            if buffer:
                return bytes(buffer)
        except Exception as exc:  # noqa: BLE001 - retried, then reported cleanly
            last = exc
            await asyncio.sleep(0.4 * (attempt + 1))
    raise SystemExit(
        f"Could not synthesise the probe line ({type(last).__name__ if last else 'empty audio'}). "
        "Network to the TTS host looks down; try again, or pass a recorded file instead."
    )


async def run(args: argparse.Namespace) -> int:
    target = get(args.to)
    source = None if args.source in (None, "auto") else get(args.source)

    if args.say:
        audio = await _probe_audio(args.say, source.bcp47 if source else "en")
        filename = "probe.mp3"
        duration = max(0.5, len(args.say.split()) / 2.5)
    else:
        path = Path(args.audio)
        if not path.exists():
            raise SystemExit(f"No such file: {path}")
        audio = path.read_bytes()
        filename = path.name
        duration = None

    cache = AudioCache()
    started = time.perf_counter()
    heard = ""
    translated: list[str] = []
    failures = 0

    async for event in pipeline.run_turn(
        audio,
        filename,
        source=source,
        target=target,
        duration=duration,
        cache=cache,
    ):
        kind = event["t"]
        if kind == "stt":
            if event.get("rejected"):
                print(f"  heard: -- nothing usable ({event['rejected']})")
            else:
                detected = event.get("detected") or event.get("lang")
                heard = event["text"]
                print(f"  heard [{detected}] {event['text']}")
                print(f"         {event['ms']}ms")
        elif kind == "delta":
            translated.append(event["text"])
        elif kind == "replace":
            translated = [event["text"]]
            print(f"  corrected translation ({event['reason']})")
        elif kind == "audio":
            arrow = "cached" if event["cached"] else event["backend"]
            print(
                f"  audio {event['seq']}: {event['ms']}ms ({arrow}) "
                f"{Path(event['url']).name}  <- {event['text']}"
            )
        elif kind == "error":
            failures += 1
            print(f"  error [{event['code']}] {event['message']}")
        elif kind == "done":
            total = event["ms"]
            wall = int((time.perf_counter() - started) * 1000)
            print()
            print(f"  translated -> {target.name}:")
            print(f"  {''.join(translated) or '(nothing)'}")
            print()
            print(f"  total {total}ms (wall {wall}ms)")
            if event.get("ttft_ms") is not None:
                print(f"  first text {event['ttft_ms']}ms · first audio {event['first_audio_ms']}ms")
            if event.get("sentences"):
                print(f"  {event['sentences']} spoken sentence(s)")
            if not event.get("ok"):
                failures += 1

    return 1 if failures else 0


def main() -> None:
    # Windows consoles default to cp1252 and throw on Japanese, Arabic or
    # anything outside Latin-1. Translation output is mostly non-Latin, so
    # never let the printer be the thing that fails.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run one translation turn.")
    parser.add_argument("audio", nargs="?", help="recorded audio file (webm, mp3, wav, m4a)")
    parser.add_argument("--say", help="synthesise this text as the source audio instead of reading a file")
    parser.add_argument("--from", dest="source", default="auto", help="source language code, or auto")
    parser.add_argument("--to", required=True, help="target language code")
    args = parser.parse_args()

    if not args.audio and not args.say:
        parser.error("give an audio file or --say \"text\"")

    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
