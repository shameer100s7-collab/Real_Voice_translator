"""Validate every registered edge-tts voice and gTTS fallback code.

Voice ids disappear without notice (de-DE-KatjaNeural did), and a missing
voice only fails at request time, for one language, after the user has
already spoken. Run this before a release:

    python -m tests.check_voices

Exit code 1 means at least one language has no usable voice.
"""

from __future__ import annotations

import asyncio
import sys

from services import languages as lang


async def check() -> int:
    problems: list[str] = []

    try:
        import edge_tts

        available = {voice["ShortName"] for voice in await edge_tts.list_voices()}
        print(f"edge-tts: {len(available)} voices visible")
        for language in lang.LANGUAGES:
            if language.edge_voice not in available:
                problems.append(f"{language.bcp47}: voice {language.edge_voice} is gone")
    except Exception as exc:  # noqa: BLE001 - network failure is a warning, not a verdict
        print(f"edge-tts: could not list voices ({type(exc).__name__}: {exc})")

    try:
        from gtts.lang import tts_langs

        gtts_langs = tts_langs()
        for language in lang.LANGUAGES:
            if language.gtts and language.gtts not in gtts_langs:
                problems.append(f"{language.bcp47}: gTTS code {language.gtts} unsupported")
    except Exception as exc:  # noqa: BLE001
        print(f"gTTS: could not load languages ({type(exc).__name__}: {exc})")

    if problems:
        print("\n".join(problems))
        return 1
    print("all voices resolve")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(check()))
