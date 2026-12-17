"""List the supported data files that sit next to the opened file."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from rich.text import Text

from .readers import READERS, Node
from .search import walk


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


def metadata(root: Node, path: Path | None) -> Text:
    """File-level facts plus the root group's own info and attributes (nothing below it is read)."""
    out = Text("file metadata\n\n", style="bold")

    def row(key: str, value) -> None:
        out.append(f"{key}: ", style="cyan")
        out.append(f"{value}\n")

    if path is not None:
        st = path.stat()
        row("path", path.resolve())
        row("format", path.suffix.lower().lstrip("."))
        row("size", f"{human(st.st_size)} ({st.st_size:,} bytes)")
        row("modified", f"{datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M:%S}")
    for k, v in root.info.items():
        row(k, v)
    row("top-level entries", len(root.children))
    if root.attrs:
        out.append("\nattributes\n", style="bold")
        for k, v in root.attrs.items():
            row(f"  {k}", v)
    return out


def count_nodes(root: Node) -> tuple[int, int]:
    """(groups, variables) below the root. Walks every group, so run it off the UI thread."""
    nodes = [n for _, n in walk(root)]
    groups = sum(n.is_group for n in nodes)
    return groups, len(nodes) - groups


def summary(root: Node, path: Path | None, counts: tuple[int, int] | None) -> str:
    """Short overview shown for the file itself; the full details live on the metadata screen."""
    lines = [f"file: {root.name}"]
    if path is not None:
        st = path.stat()
        lines += [
            f"  format: {path.suffix.lower().lstrip('.')}",
            f"  size: {human(st.st_size)}",
        ]
        born = getattr(st, "st_birthtime", None)  # not available on most Linux filesystems
        if born:
            lines.append(f"  created: {datetime.fromtimestamp(born):%Y-%m-%d %H:%M}")
        lines.append(f"  modified: {datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M}")
    if "rows" in root.info:
        lines.append(f"  rows: {root.info['rows']:,}")
    if counts is None:
        lines.append("  counting variables...")
    else:
        groups, variables = counts
        noun = "columns" if root.children and root.children[0].kind == "column" else "variables"
        lines.append(f"  {noun}: {variables}")
        if groups:
            lines.append(f"  groups: {groups}")
    lines += ["", "m: full metadata"]
    return "\n".join(lines)
