"""The single source of truth for language identity.

Three code spaces have to agree for a turn to work, and they disagree badly:

* Whisper reports ``zh``, ``he``, ``jw`` -- short, ISO-639-ish, sometimes legacy.
* The UI and TTS voices want BCP-47 -- ``zh-CN``, ``he-IL``, ``fil-PH``.
* Google TTS wants its own codes, a subset of both, with legacy spellings
  (Hebrew as ``iw``).

Mismatching them throws at runtime, silently, and only for some languages.
Every consumer therefore goes through this module -- never a bare string.

Also hosts the script check used to reject translations that came back in the
source language (plan: difficulty A5).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Language",
    "Script",
    "LANGUAGES",
    "AUTO",
    "get",
    "resolve",
    "validate_pair",
    "as_payload",
    "matches_script",
    "script_fraction",
    "from_detected",
]


class Script(str, Enum):
    LATIN = "latin"
    GREEK = "greek"
    CYRILLIC = "cyrillic"
    ARABIC = "arabic"
    HEBREW = "hebrew"
    DEVANAGARI = "devanagari"
    BENGALI = "bengali"
    TAMIL = "tamil"
    THAI = "thai"
    HAN = "han"
    KANA = "kana"
    HANGUL = "hangul"


# Characters that count as "letters of this script". Deliberately generous at
# the edges: this is a sanity check, not a validator.
_SCRIPT_RANGES: dict[Script, str] = {
    Script.LATIN: "\u0041-\u005a\u0061-\u007a\u00c0-\u024f\u1e00-\u1eff",
    Script.GREEK: "\u0370-\u03ff\u1f00-\u1fff",
    Script.CYRILLIC: "\u0400-\u04ff\u0500-\u052f",
    Script.ARABIC: "\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff",
    Script.HEBREW: "\u0590-\u05ff",
    Script.DEVANAGARI: "\u0900-\u097f",
    Script.BENGALI: "\u0980-\u09ff",
    Script.TAMIL: "\u0b80-\u0bff",
    Script.THAI: "\u0e00-\u0e7f",
    Script.HAN: "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff",
    Script.KANA: "\u3040-\u30ff\u31f0-\u31ff",
    Script.HANGUL: "\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7af",
}

_SCRIPT_RE = {
    script: re.compile(f"^[{ranges}]$") for script, ranges in _SCRIPT_RANGES.items()
}


@dataclass(frozen=True)
class Language:
    whisper: str
    bcp47: str
    name: str
    native: str
    script: Script
    # edge-tts voice ids rot: de-DE-KatjaNeural vanished between checks, so
    # tts.py must treat a missing voice as a fallback, not a crash. Validate
    # with `python -m tests.check_voices` before a release.
    edge_voice: str
    gtts: str | None = None
    rtl: bool = False
    # Scripts a translation may legitimately contain. Japanese is Han + Kana,
    # Korean is mostly Hangul but keeps Hanja, so a single script is wrong.
    accepts: tuple[Script, ...] = ()

    def __post_init__(self) -> None:
        if not self.accepts:
            object.__setattr__(self, "accepts", (self.script,))

    @property
    def code(self) -> str:
        return self.bcp47


AUTO = "auto"


def _lang(
    whisper: str,
    bcp47: str,
    name: str,
    native: str,
    script: Script,
    edge_voice: str,
    gtts: str | None = None,
    rtl: bool = False,
    accepts: tuple[Script, ...] = (),
) -> Language:
    return Language(
        whisper=whisper,
        bcp47=bcp47,
        name=name,
        native=native,
        script=script,
        edge_voice=edge_voice,
        gtts=gtts,
        rtl=rtl,
        accepts=accepts,
    )


LANGUAGES: tuple[Language, ...] = (
    _lang("en", "en", "English", "English", Script.LATIN, "en-US-AriaNeural", "en"),
    _lang("es", "es", "Spanish", "Español", Script.LATIN, "es-ES-ElviraNeural", "es"),
    _lang("fr", "fr", "French", "Français", Script.LATIN, "fr-FR-DeniseNeural", "fr"),
    _lang("de", "de", "German", "Deutsch", Script.LATIN, "de-DE-TanjaNeural", "de"),
    _lang("pt", "pt", "Portuguese", "Português", Script.LATIN, "pt-BR-FranciscaNeural", "pt"),
    _lang("it", "it", "Italian", "Italiano", Script.LATIN, "it-IT-ElsaNeural", "it"),
    _lang("nl", "nl", "Dutch", "Nederlands", Script.LATIN, "nl-NL-ColetteNeural", "nl"),
    _lang("pl", "pl", "Polish", "Polski", Script.LATIN, "pl-PL-ZofiaNeural", "pl"),
    _lang("sv", "sv", "Swedish", "Svenska", Script.LATIN, "sv-SE-SofieNeural", "sv"),
    _lang("da", "da", "Danish", "Dansk", Script.LATIN, "da-DK-ChristelNeural", "da"),
    _lang("nb", "nb", "Norwegian", "Norsk", Script.LATIN, "nb-NO-PernilleNeural", "no"),
    _lang("fi", "fi", "Finnish", "Suomi", Script.LATIN, "fi-FI-NooraNeural", "fi"),
    _lang("cs", "cs", "Czech", "Čeština", Script.LATIN, "cs-CZ-VlastaNeural", "cs"),
    _lang("ro", "ro", "Romanian", "Română", Script.LATIN, "ro-RO-AlinaNeural", "ro"),
    _lang("tr", "tr", "Turkish", "Türkçe", Script.LATIN, "tr-TR-EmelNeural", "tr"),
    _lang("vi", "vi", "Vietnamese", "Tiếng Việt", Script.LATIN, "vi-VN-HoaiMyNeural", "vi"),
    _lang("id", "id", "Indonesian", "Bahasa Indonesia", Script.LATIN, "id-ID-GadisNeural", "id"),
    _lang("ms", "ms", "Malay", "Bahasa Melayu", Script.LATIN, "ms-MY-YasminNeural", "ms"),
    _lang(
        "tl",
        "fil",
        "Filipino",
        "Filipino",
        Script.LATIN,
        "fil-PH-BlessicaNeural",
        "tl",
    ),
    _lang("ja", "ja", "Japanese", "日本語", Script.KANA, "ja-JP-NanamiNeural", "ja",
          accepts=(Script.KANA, Script.HAN)),
    _lang("ko", "ko", "Korean", "한국어", Script.HANGUL, "ko-KR-SunHiNeural", "ko"),
    _lang("zh", "zh-CN", "Chinese (Simplified)", "简体中文", Script.HAN, "zh-CN-XiaoxiaoNeural", "zh-CN"),
    _lang("ar", "ar", "Arabic", "العربية", Script.ARABIC, "ar-SA-ZariyahNeural", "ar", rtl=True),
    _lang("hi", "hi", "Hindi", "हिन्दी", Script.DEVANAGARI, "hi-IN-SwaraNeural", "hi"),
    _lang("bn", "bn", "Bengali", "বাংলা", Script.BENGALI, "bn-IN-TanishaaNeural", "bn"),
    _lang("ta", "ta", "Tamil", "தமிழ்", Script.TAMIL, "ta-IN-PallaviNeural", "ta"),
    _lang("th", "th", "Thai", "ไทย", Script.THAI, "th-TH-PremwadeeNeural", "th"),
    _lang("ru", "ru", "Russian", "Русский", Script.CYRILLIC, "ru-RU-SvetlanaNeural", "ru"),
    _lang("uk", "uk", "Ukrainian", "Українська", Script.CYRILLIC, "uk-UA-PolinaNeural", "uk"),
    _lang("el", "el", "Greek", "Ελληνικά", Script.GREEK, "el-GR-AthinaNeural", "el"),
    _lang("he", "he-IL", "Hebrew", "עברית", Script.HEBREW, "he-IL-HilaNeural", "iw", rtl=True),
    _lang("fa", "fa", "Persian", "فارسی", Script.ARABIC, "fa-IR-DilaraNeural", None, rtl=True),
    _lang("ur", "ur", "Urdu", "اردو", Script.ARABIC, "ur-PK-UzmaNeural", "ur", rtl=True),
)

# Whisper historically emitted legacy ISO codes; accept them so a model change
# cannot silently break Hebrew or Javanese-style detection.
_ALIASES: dict[str, str] = {
    "iw": "he",
    "in": "id",
    "no": "nb",
    "nn": "nb",
    "zh-hans": "zh-CN",
    "zh-hant": "zh-CN",
    "zh-tw": "zh-CN",
    "zh-hk": "zh-CN",
    "pt-br": "pt",
    "pt-pt": "pt",
    "en-us": "en",
    "en-gb": "en",
    "es-mx": "es",
    "es-es": "es",
    "ja-jp": "ja",
    "ko-kr": "ko",
    "he-il": "he",
    "fil-ph": "fil",
}

_BY_WHISPER: dict[str, Language] = {}
_BY_BCP47: dict[str, Language] = {}
for _language in LANGUAGES:
    _BY_WHISPER[_language.whisper] = _language
    _BY_BCP47[_language.bcp47.lower()] = _language
    _BY_BCP47[_language.whisper.lower()] = _language


def _normalise(code: str) -> str:
    value = (code or "").strip().replace("_", "-")
    if not value:
        return ""
    lowered = value.lower()
    if lowered in _ALIASES:
        return _ALIASES[lowered]
    return lowered


def get(code: str) -> Language:
    """Look up a language by Whisper code, BCP-47 tag or alias.

    Raises ``LookupError`` -- callers should convert this into a typed API
    error, never a 500.
    """
    key = _normalise(code)
    if not key:
        raise LookupError("A language code is required.")
    language = _BY_BCP47.get(key)
    if language is None:
        # Fall back to the primary subtag: 'es-419' -> 'es'.
        base = key.split("-", 1)[0]
        language = _BY_BCP47.get(base) or _BY_WHISPER.get(base)
    if language is None:
        raise LookupError(f"Unsupported language: {code!r}.")
    return language


def resolve(code: str | None, *, default: str = "en") -> Language:
    """Lenient lookup for request payloads: 'auto' and junk fall back."""
    if not code or (code or "").strip().lower() == AUTO:
        return get(default)
    try:
        return get(code)
    except LookupError:
        return get(default)


def from_detected(value: str | None) -> Language | None:
    """Interpret a detector's answer, which may be a code or a full name.

    Whisper's verbose JSON has reported both ``"ja"`` and ``"japanese"``
    depending on version, so neither can be assumed.
    """
    if not value:
        return None
    try:
        return get(value)
    except LookupError:
        pass
    wanted = value.strip().lower()
    for language in LANGUAGES:
        if wanted in (language.name.lower(), language.native.lower()):
            return language
    return None


def validate_pair(source: str | None, target: str) -> Language:
    """Validate a translation pair and return the target language.

    ``source`` may be ``None``/``auto``; only the target must be resolvable.
    """
    target_language = get(target)
    if source and source.strip().lower() != AUTO:
        get(source)
    return target_language


def as_payload() -> list[dict[str, object]]:
    """Shape consumed by the language picker in the UI."""
    return [
        {
            "code": language.bcp47,
            "whisper": language.whisper,
            "name": language.name,
            "native": language.native,
            "rtl": language.rtl,
            "script": language.script.value,
        }
        for language in LANGUAGES
    ]


def script_fraction(text: str, scripts: tuple[Script, ...]) -> float:
    """Fraction of letter characters in ``text`` belonging to ``scripts``.

    Whitespace, digits and punctuation are ignored, so mixed text such as
    "Wi-Fi 6対応" is judged on its actual letters.
    """
    letters = 0
    matched = 0
    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        letters += 1
        if any(_SCRIPT_RE[script].match(char) for script in scripts):
            matched += 1
    if letters == 0:
        return 0.0
    return matched / letters


def matches_script(text: str, language: Language, *, threshold: float = 0.5) -> bool:
    """True when a translation plausibly came back in the target script.

    Used to catch the model answering in the source language (difficulty A5).
    Threshold is deliberately low: proper nouns and loanwords are Latin even
    inside Japanese or Russian text.
    """
    if not text.strip():
        return False
    if language.script is Script.LATIN:
        # Latin targets are unverifiable this way; the caller needs the
        # length-ratio check instead.
        return True
    return script_fraction(text, language.accepts) >= threshold
