"""Lazy table view of an array: only the rows and columns on screen are read."""
from __future__ import annotations

import numpy as np
from rich.segment import Segment
from rich.style import Style
from textual.binding import Binding
from textual.geometry import Size
from textual.scroll_view import ScrollView
from textual.strip import Strip

CELL = 14  # characters per column
BLOCK = 256  # rows fetched around the first visible row


def fmt(x) -> str:
    if x is None:
        return "--"
    if isinstance(x, (bytes, np.bytes_)):
        x = x.decode(errors="replace")
    elif isinstance(x, (float, np.floating)):
        x = f"{x:.6g}"
    s = str(x)
    return s if len(s) < CELL else s[: CELL - 2] + ".."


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
        self._win: tuple | None = None  # (r0, r1, c0, c1, data, mask)
        self.row_w = max(5, len(str(self.nrows)) + 1)

    def on_mount(self) -> None:
        self._resize()

    def _resize(self) -> None:
        self.virtual_size = Size(self.row_w + self.ncols * CELL, self.nrows + 1)  # +1: the header line
        self._win = None
        self.refresh()

    # --- slice selection ---
    def step(self, delta: int) -> None:
        if self.lead:
            n = self.lead_shape[self.active]
            self.lead[self.active] = (self.lead[self.active] + delta) % n
            self._win = None
            self.refresh()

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

    # --- data access ---
    def _fetch(self, r0: int, r1: int, c0: int, c1: int):
        if self.ndim == 0:
            data = np.ma.atleast_2d(self.array[()])
        elif self.ndim == 1:
            data = np.ma.asarray(self.array[r0:r1])[:, None]
        else:
            data = np.ma.asarray(self.array[(*self.lead, slice(r0, r1), slice(c0, c1))])
        return data, np.ma.getmaskarray(data)

    def _window(self, row: int, c0: int, c1: int):
        w = self._win
        if w and w[0] <= row < w[1] and w[2] <= c0 and c1 <= w[3]:
            return w
        r0 = max(0, row - BLOCK // 4)
        r1 = min(self.nrows, r0 + BLOCK)
        c1 = min(self.ncols, max(c1, c0 + 1))
        data, mask = self._fetch(r0, r1, c0, c1)
        self._win = (r0, r1, c0, c1, data, mask)
        return self._win

    # --- drawing ---
    def render_line(self, y: int) -> Strip:
        width = self.size.width
        base = self.rich_style
        head = base + Style(bold=True)
        dim = base + Style(dim=True)
        sx = self.scroll_offset.x
        vis_w = max(width - self.row_w, 0)
        c0 = sx // CELL
        c1 = min(self.ncols, (sx + vis_w) // CELL + 2)
        skip = sx - c0 * CELL

        def cells(texts: list[str]) -> str:
            return "".join(t.rjust(CELL) for t in texts)[skip : skip + vis_w].ljust(vis_w)

        if y == 0:
            if self.col_names:
                labels = [fmt(n) for n in self.col_names[c0:c1]]
            else:
                labels = [str(c) for c in range(c0, c1)] if self.ndim >= 2 else ["value"]
            return Strip([Segment("".rjust(self.row_w), dim), Segment(cells(labels), head)])
        row = self.scroll_offset.y + y - 1
        if row >= self.nrows:
            return Strip([Segment(" " * width, base)])
        try:
            r0, _, wc0, _, data, mask = self._window(row, c0, c1)
            line = data[row - r0, c0 - wc0 : c1 - wc0]
            m = mask[row - r0, c0 - wc0 : c1 - wc0]
            texts = ["--" if mk else fmt(v) for v, mk in zip(line, m)]
        except Exception as e:  # unreadable block: show it instead of crashing the screen
            return Strip([Segment(f"read failed: {e}"[:width].ljust(width), base)])
        return Strip(
            [Segment(str(row).rjust(self.row_w - 1) + " ", dim), Segment(cells(texts), base)]
        )

    # --- scrolling by whole columns ---
    def action_col_left(self) -> None:
        self.scroll_to(x=max(0, self.scroll_offset.x - CELL), animate=False)

    def action_col_right(self) -> None:
        self.scroll_to(x=self.scroll_offset.x + CELL, animate=False)
