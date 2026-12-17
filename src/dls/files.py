"""List the supported data files that sit next to the opened file."""
from __future__ import annotations

from pathlib import Path

from .readers import READERS


def siblings(path: Path) -> list[Path]:
    d = path.resolve().parent
    return sorted(
        (p for p in d.iterdir() if p.is_file() and p.suffix.lower() in READERS),
        key=lambda p: p.name.lower(),
    )


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
