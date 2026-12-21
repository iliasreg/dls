"""Lazy table view of an array: only the rows and columns on screen are read."""
from __future__ import annotations

import numpy as np
from rich.segment import Segment
from rich.style import Style
from textual.binding import Binding
from textual.geometry import Size
from textual.scroll_view import ScrollView
from textual.strip import Strip

from .filtering import match, resolve_col

CELL = 16  # characters per column: a separator, a space, 13 characters of text, a space
TEXT_W = CELL - 3
BLOCK = 256  # rows fetched around the first visible row
SCAN = 20_000  # rows read per step while filtering
MAX_MATCHES = 1_000_000


def fmt(x) -> str:
    if x is None:
        return "--"
    if isinstance(x, (bytes, np.bytes_)):
        x = x.decode(errors="replace")
    elif isinstance(x, (float, np.floating)):
        x = f"{x:.6g}"
    s = str(x)
    return s if len(s) <= TEXT_W else s[: TEXT_W - 2] + ".."


def is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


class ArrayView(ScrollView, can_focus=True):
    BINDINGS = [
        Binding("up", "scroll_up", show=False),
        Binding("down", "scroll_down", show=False),
        Binding("left", "col_left", show=False),
        Binding("right", "col_right", show=False),
        Binding("pageup", "page_up", show=False),
        Binding("pagedown", "page_down", show=False),
        Binding("home", "scroll_home", show=False),
        Binding("end", "scroll_end", show=False),
    ]

    def __init__(self, array, dims: tuple[str, ...] | None = None):
        super().__init__()
        self.array = array
        self.col_names = getattr(array, "col_names", None)  # header labels, e.g. parquet columns
        self.ndim = len(array.shape)
        shape = tuple(array.shape)
        named = dims and len(dims) == self.ndim
        self.dims = tuple(dims) if named else tuple(f"dim{i}" for i in range(self.ndim))
        self.nrows = shape[-2] if self.ndim >= 2 else (shape[0] if self.ndim == 1 else 1)
        self.ncols = shape[-1] if self.ndim >= 2 else 1
        self.lead_shape = shape[:-2] if self.ndim > 2 else ()
        self.lead = [0] * len(self.lead_shape)
        self.active = 0
        self.rows: np.ndarray | None = None  # source row of each displayed row while a filter is on
        self.filter_text = ""
        self._win: tuple | None = None
        kind = getattr(getattr(array, "dtype", None), "kind", "")
        self._numeric = kind in ("i", "u", "f", "c")  # right-align the headers of numeric data
        self.row_w = max(5, len(str(self.nrows)) + 1)

    @property
    def shown(self) -> int:
        return self.nrows if self.rows is None else len(self.rows)

    def on_mount(self) -> None:
        self._resize()

    def _resize(self) -> None:
        self.virtual_size = Size(self.row_w + self.ncols * CELL, self.shown + 1)  # +1: the header line
        self._win = None
        self.refresh()

    # --- slice selection ---
    def step(self, delta: int) -> None:
        if self.lead:
            n = self.lead_shape[self.active]
            self.lead[self.active] = (self.lead[self.active] + delta) % n
            self.set_rows(None, "")  # a filter belongs to one slice

    def cycle(self) -> None:
        if self.lead:
            self.active = (self.active + 1) % len(self.lead)

    def slice_label(self) -> str:
        shape = "x".join(map(str, self.array.shape)) or "scalar"
        if not self.lead:
            return shape
        parts = [
            ("*" if k == self.active else "") + f"{self.dims[k]}[{i + 1}/{n}]"
            for k, (i, n) in enumerate(zip(self.lead, self.lead_shape))
        ]
        return f"{shape}   rows {self.dims[-2]}, columns {self.dims[-1]}, at " + " ".join(parts)

    # --- filtering and jumping ---
    def column_chunk(self, lead: tuple[int, ...], r0: int, r1: int, c: int):
        """One column, rows r0..r1, as a 1D array."""
        if self.ndim <= 1:
            return np.ma.asarray(self.array[r0:r1])
        if self.ndim == 2 and self.col_names:
            return np.ma.asarray(self.array[slice(r0, r1), slice(c, c + 1)])[:, 0]
        return np.ma.asarray(self.array[(*lead, slice(r0, r1), c)])

    def compute_filter(self, conds, progress, cancelled) -> np.ndarray | None:
        """Source rows matching every condition, at most MAX_MATCHES; None if cancelled.

        Reads the file in steps, so call it off the UI thread."""
        lead = tuple(self.lead)
        found: list[np.ndarray] = []
        total = 0
        for r0 in range(0, self.nrows, SCAN):
            if cancelled():
                return None
            r1 = min(self.nrows, r0 + SCAN)
            ok = np.ones(r1 - r0, dtype=bool)
            for cond in conds:
                ok &= match(self.column_chunk(lead, r0, r1, cond.col), cond)
            idx = np.nonzero(ok)[0] + r0
            found.append(idx)
            total += idx.size
            progress(r1 / self.nrows)
            if total >= MAX_MATCHES:
                break
        return np.concatenate(found) if found else np.array([], dtype=np.int64)

    def set_rows(self, rows: np.ndarray | None, text: str) -> None:
        self.rows, self.filter_text = rows, text
        self._resize()
        self.scroll_to(y=0, animate=False)

    def jump_row(self, n: int) -> int:
        """Scroll so source row n is first; in a filtered view, the first match at or after it."""
        d = n if self.rows is None else int(np.searchsorted(self.rows, n))
        d = max(0, min(d, self.shown - 1))
        self.scroll_to(y=d, animate=False)
        return d if self.rows is None else (int(self.rows[d]) if self.shown else 0)

    def jump_col(self, token: str) -> int:
        c = resolve_col(token, self.col_names, self.ncols)
        self.scroll_to(x=c * CELL, animate=False)
        return c

    # --- data access ---
    def _fetch(self, r0: int, r1: int, c0: int, c1: int):
        if self.ndim == 0:
            return np.ma.atleast_2d(self.array[()])
        if self.ndim == 1:
            return np.ma.asarray(self.array[r0:r1])[:, None]
        return np.ma.asarray(self.array[(*self.lead, slice(r0, r1), slice(c0, c1))])

    def _fetch_rows(self, src: np.ndarray, c0: int, c1: int):
        """Rows `src` (sorted source indices), reading each run of consecutive rows once."""
        parts, i = [], 0
        while i < len(src):
            j = i
            while j + 1 < len(src) and src[j + 1] == src[j] + 1:
                j += 1
            parts.append(self._fetch(int(src[i]), int(src[j]) + 1, c0, c1))
            i = j + 1
        return np.ma.concatenate(parts, axis=0) if parts else np.ma.empty((0, max(c1 - c0, 1)))

    def _window(self, row: int, c0: int, c1: int):
        w = self._win
        if w and w[0] <= row < w[1] and w[2] <= c0 and c1 <= w[3]:
            return w
        d0 = max(0, row - BLOCK // 4)
        d1 = min(self.shown, d0 + BLOCK)
        c1 = min(self.ncols, max(c1, c0 + 1))
        src = np.arange(d0, d1) if self.rows is None else self.rows[d0:d1]
        data = self._fetch_rows(src, c0, c1)
        self._win = (d0, d1, c0, c1, data, np.ma.getmaskarray(data), src)
        return self._win

    # --- drawing ---
    def _styles(self):
        base = self.rich_style
        bg = self.background_colors[1]
        tint = bg.lighten(0.05) if bg.brightness < 0.5 else bg.darken(0.05)
        return base, base + Style(bgcolor=tint.rich_color), base + Style(dim=True)

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        base, band, dim = self._styles()
        sx = self.scroll_offset.x
        vis_w = max(width - self.row_w, 0)
        c0 = sx // CELL
        c1 = min(self.ncols, (sx + vis_w) // CELL + 2)

        def body(texts: list[tuple[str, bool]], bold: bool) -> Strip:
            segs = []
            for k, (text, num) in enumerate(texts):
                style = band if (c0 + k) % 2 else base  # alternate column shading
                if bold:
                    style = style + Style(bold=True)
                inner = (text.rjust(CELL - 2) + " ") if num else (" " + text.ljust(CELL - 2))
                segs += [Segment("│", dim), Segment(inner, style)]
            strip = Strip(segs).crop(sx - c0 * CELL, sx - c0 * CELL + vis_w)
            return strip.adjust_cell_length(vis_w, base)

        if y == 0:
            if self.col_names:
                labels = [fmt(n) for n in self.col_names[c0:c1]]
            else:
                labels = [str(c) for c in range(c0, c1)] if self.ndim >= 2 else ["value"]
            corner = Strip([Segment(" " * self.row_w, dim)])
            return Strip.join([corner, body([(t, self._numeric) for t in labels], True)])
        row = self.scroll_offset.y + y - 1
        if row >= self.shown:
            return Strip([Segment(" " * width, base)])
        try:
            d0, _, wc0, _, data, mask, src = self._window(row, c0, c1)
            line, m = data[row - d0, c0 - wc0 : c1 - wc0], mask[row - d0, c0 - wc0 : c1 - wc0]
            cells = [("--", self._numeric) if mk else (fmt(v), is_number(v)) for v, mk in zip(line, m)]
            label = str(int(src[row - d0]))
        except Exception as e:  # unreadable block: show it instead of crashing the screen
            return Strip([Segment(f"read failed: {e}"[:width].ljust(width), base)])
        index = Strip([Segment(label.rjust(self.row_w - 1) + " ", dim)])
        return Strip.join([index, body(cells, False)])

    # --- scrolling by whole columns ---
    def action_col_left(self) -> None:
        self.scroll_to(x=max(0, self.scroll_offset.x - CELL), animate=False)

    def action_col_right(self) -> None:
        self.scroll_to(x=self.scroll_offset.x + CELL, animate=False)
