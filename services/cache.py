"""Content-addressed storage for generated speech.

Every synthesis is keyed by its own text and voice, so replaying a turn costs
nothing and a retry after a failure is free. Writes are atomic: a half-written
mp3 served to a phone is a broken turn, and phones are where this runs.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from config import ensure_dirs


def digest(*parts: str) -> str:
    """Stable, short key. sha1 is fine here: not a security boundary."""
    hasher = hashlib.sha1()
    for part in parts:
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\x1f")
    return hasher.hexdigest()[:20]


class AudioCache:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else ensure_dirs()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str, suffix: str = ".mp3") -> Path:
        return self.root / f"{key}{suffix}"

    def get(self, key: str, suffix: str = ".mp3") -> Path | None:
        path = self.path_for(key, suffix)
        try:
            if path.stat().st_size > 0:
                return path
        except OSError:
            return None
        return None

    def put(self, key: str, data: bytes, suffix: str = ".mp3") -> Path:
        if not data:
            raise ValueError("Refusing to cache an empty audio file.")
        target = self.path_for(key, suffix)
        handle, temp_name = tempfile.mkstemp(dir=self.root, suffix=".part")
        try:
            with os.fdopen(handle, "wb") as writer:
                writer.write(data)
            os.replace(temp_name, target)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
        return target

    def stats(self) -> dict[str, int]:
        files = list(self.root.glob("*.mp3"))
        return {
            "files": len(files),
            "bytes": sum(path.stat().st_size for path in files),
        }
