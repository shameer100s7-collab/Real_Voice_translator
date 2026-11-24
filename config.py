"""Single source of configuration for the translator service.

Nothing else in the codebase reads ``os.environ``. Everything tunable --
keys, model ids, voices, cache location, limits -- is declared here so that
tests can substitute a ``Settings`` instance instead of mutating the process
environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)


class ConfigError(RuntimeError):
    """Configuration is missing or unusable; the server cannot start."""


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc


@dataclass(frozen=True)
class Settings:
    # --- credentials -----------------------------------------------------
    groq_api_key: str
    # Optional shared secret. When set, every /api call must send it.
    # Without it the API is open to anyone who has the URL and will spend
    # your Groq quota (see plan: difficulty B5).
    device_token: str

    # --- models ----------------------------------------------------------
    stt_model: str
    chat_model: str
    chat_fallback_model: str
    translate_temperature: float
    translate_max_tokens: int
    # gpt-oss reasoning costs latency before the first token: 'low' measured
    # 427ms stable vs 723ms jittery at the default, with no quality loss on
    # the test pairs. Empty string disables the parameter entirely.
    translate_reasoning_effort: str

    # --- speech ----------------------------------------------------------
    tts_primary: str
    tts_fallback: str

    # --- storage / limits ------------------------------------------------
    cache_dir: Path
    max_upload_bytes: int
    max_audio_seconds: float

    # --- server ----------------------------------------------------------
    host: str
    port: int

    @property
    def auth_enabled(self) -> bool:
        return bool(self.device_token)

    def validate(self) -> None:
        """Fail fast at startup, with a message a human can act on."""
        if not self.groq_api_key:
            raise ConfigError(
                f"GROQ_API_KEY is missing. Add it to {ENV_FILE} and restart."
            )
        if not self.groq_api_key.startswith("gsk_"):
            raise ConfigError(
                "GROQ_API_KEY does not look like a Groq key (expected a 'gsk_' prefix)."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        groq_api_key=_env("GROQ_API_KEY"),
        device_token=_env("DEVICE_TOKEN"),
        stt_model=_env("STT_MODEL", "whisper-large-v3-turbo"),
        chat_model=_env("CHAT_MODEL", "openai/gpt-oss-120b"),
        chat_fallback_model=_env("CHAT_FALLBACK_MODEL", "openai/gpt-oss-20b"),
        translate_temperature=_env_float("TRANSLATE_TEMPERATURE", 0.2),
        translate_max_tokens=_env_int("TRANSLATE_MAX_TOKENS", 512),
        translate_reasoning_effort=_env("TRANSLATE_REASONING_EFFORT", "low"),
        tts_primary=_env("TTS_PRIMARY", "edge"),
        tts_fallback=_env("TTS_FALLBACK", "gtts"),
        cache_dir=Path(_env("CACHE_DIR", str(BASE_DIR / "cache"))),
        max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 25 * 1024 * 1024),
        max_audio_seconds=_env_float("MAX_AUDIO_SECONDS", 60.0),
        host=_env("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8000),
    )


def ensure_dirs(settings: Settings | None = None) -> Path:
    """Create the audio cache directory and return it."""
    settings = settings or get_settings()
    audio_dir = settings.cache_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir
