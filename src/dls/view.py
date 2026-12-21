"""Lazy table view of an array: only the rows and columns on screen are read."""
from __future__ import annotations

import datetime as _dt

import numpy as np
from rich.segment import Segment
from rich.style import Style
from textual import events
from textual.binding import Binding
from textual.color import Color
from textual.geometry import Size
from textual.message import Message
from textual.scroll_view import ScrollView
from textual.strip import Strip

from .filtering import match, order, resolve_col, sort_key

CELL = 16  # characters per column: a separator, a space, 13 characters of text, a space
CELL_WIDE = 22  # for date columns
BLOCK = 256  # rows fetched around the first visible row
SCAN = 20_000  # rows read per step while filtering or sorting
MAX_MATCHES = 1_000_000
MAX_SORT = 5_000_000
MAX_DETAIL_COLS = 5_000  # columns shown in the single-row view


def fmt(x, width: int = CELL - 3) -> str:
    if x is None:
        return "--"
    if isinstance(x, (bytes, np.bytes_)):
        x = x.decode(errors="replace")
    elif isinstance(x, (float, np.floating)):
        x = f"{x:.6g}"
    elif isinstance(x, np.datetime64):
        x = str(x).replace("T", " ")[:19]
    elif isinstance(x, _dt.datetime):
        x = x.strftime("%Y-%m-%d %H:%M" if x.second == 0 and x.microsecond == 0 else "%Y-%m-%d %H:%M:%S")
    s = str(x)
    return s if len(s) <= width else s[: width - 2] + ".."


def is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


class ArrayView(ScrollView, can_focus=True):
    BINDINGS = [
        Binding("up", "cursor_up", show=False),
        Binding("down", "cursor_down", show=False),
        Binding("left", "col_left", show=False),
        Binding("right", "col_right", show=False),
        Binding("pageup", "page_up", show=False),
        Binding("pagedown", "page_down", show=False),
        Binding("home", "scroll_home", show=False),
        Binding("end", "scroll_end", show=False),
        Binding("enter", "open_row", "Row details"),
    ]

    class RowSelected(Message):
        """The user pressed enter on, or double-clicked, a row."""

        def __init__(self, display_row: int) -> None:
            super().__init__()
            self.display_row = display_row

    class CursorMoved(Message):
        def __init__(self, display_row: int) -> None:
            super().__init__()
            self.display_row = display_row

    def __init__(self, array, dims: tuple[str, ...] | None = None, time=None, wide: bool = False):
        super().__init__()
        self.array = array
        self.time = time  # (units, calendar) when the numbers count time from a date
        self.cell = CELL_WIDE if (wide or time) else CELL
        self.col_names = getattr(array, "col_names", None)  # header labels, e.g. parquet columns
        self.col_dtypes: list[str] | None = None  # set by the screen when known, for the row view
        self.ndim = len(array.shape)
        shape = tuple(array.shape)
        named = dims and len(dims) == self.ndim
        self.dims = tuple(dims) if named else tuple(f"dim{i}" for i in range(self.ndim))
        self.nrows = shape[-2] if self.ndim >= 2 else (shape[0] if self.ndim == 1 else 1)
        self.ncols = shape[-1] if self.ndim >= 2 else 1
        self.lead_shape = shape[:-2] if self.ndim > 2 else ()
        self.lead = [0] * len(self.lead_shape)
        self.active = 0
        self.rows: np.ndarray | None = None  # source row of each displayed row while filtered or sorted
        self.filter_text = ""
        self.sort_text = ""
        self.cursor = 0  # displayed row that is highlighted
        self._win: tuple | None = None
        kind = getattr(getattr(array, "dtype", None), "kind", "")
        self._numeric = kind in ("i", "u", "f", "c") and not time  # right-align the headers of numeric data
        self.row_w = max(5, len(str(self.nrows)) + 1)

    @property
    def shown(self) -> int:
        return self.nrows if self.rows is None else len(self.rows)

    def source_row(self, display: int) -> int:
        return int(display if self.rows is None else self.rows[display])

    def on_mount(self) -> None:
        self._resize()

    def _resize(self) -> None:
        self.virtual_size = Size(self.row_w + self.ncols * self.cell, self.shown + 1)  # +1: the header
        self._win = None
        self.refresh()

    # --- slice selection ---
    def step(self, delta: int) -> None:
        if self.lead:
            n = self.lead_shape[self.active]
            self.lead[self.active] = (self.lead[self.active] + delta) % n
            self.set_rows(None, "", "")  # a filter or sort belongs to one slice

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

    # --- filtering, sorting and jumping ---
    def column_chunk(self, lead: tuple[int, ...], r0: int, r1: int, c: int):
        """One column, rows r0..r1, as a 1D array of the raw stored values."""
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
                ok &= match(self.column_chunk(lead, r0, r1, cond.col), cond, self.time)
            idx = np.nonzero(ok)[0] + r0
            found.append(idx)
            total += idx.size
            progress(r1 / self.nrows)
            if total >= MAX_MATCHES:
                break
        return np.concatenate(found) if found else np.array([], dtype=np.int64)

    def compute_sort(self, col: int, descending: bool, progress, cancelled) -> np.ndarray | None:
        """The displayed rows (all rows, or the filtered ones) ordered by one column; None if cancelled."""
        if self.nrows > MAX_SORT:
            raise ValueError(f"too many rows to sort ({self.nrows:,}; the limit is {MAX_SORT:,})")
        lead = tuple(self.lead)
        keys, nulls, kind = [], [], None
        for r0 in range(0, self.nrows, SCAN):
            if cancelled():
                return None
            r1 = min(self.nrows, r0 + SCAN)
            k, n, kind = sort_key(self.column_chunk(lead, r0, r1, col), kind)
            keys.append(k)
            nulls.append(n)
            progress(r1 / self.nrows)
        key, null = np.concatenate(keys), np.concatenate(nulls)
        base = np.arange(self.nrows) if self.rows is None else self.rows
        return base[order(key[base], null[base], descending)]

    def set_rows(self, rows: np.ndarray | None, filter_text: str, sort_text: str = "") -> None:
        self.rows, self.filter_text, self.sort_text = rows, filter_text, sort_text
        self.cursor = 0
        self._resize()
        self.scroll_to(y=0, animate=False)
        self.post_message(self.CursorMoved(0))

    def jump_row(self, n: int) -> int:
        """Put source row n first and highlight it; in a filtered view, the first match at or after it."""
        if self.sort_text:
            hits = np.flatnonzero(self.rows == n)
            if not len(hits):
                raise ValueError(f"row {n} is not in this view")
            d = int(hits[0])
        else:
            d = n if self.rows is None else int(np.searchsorted(self.rows, n))
        d = max(0, min(d, self.shown - 1))
        self.scroll_to(y=d, animate=False)
        self._set_cursor(d)
        return self.source_row(d) if self.shown else 0

    def jump_col(self, token: str) -> int:
        c = resolve_col(token, self.col_names, self.ncols)
        self.scroll_to(x=c * self.cell, animate=False)
        return c

    def col_label(self, c: int) -> str:
        if self.col_names:
            return str(self.col_names[c])
        return str(c) if self.ndim >= 2 else "value"

    # --- the row cursor ---
    def _visible_rows(self) -> int:
        return max(1, self.size.height - 1)

    def _set_cursor(self, to: int) -> None:
        to = max(0, min(to, self.shown - 1))
        self.cursor = to
        top, h = self.scroll_offset.y, self._visible_rows()
        if to < top:
            self.scroll_to(y=to, animate=False)
        elif to >= top + h:
            self.scroll_to(y=to - h + 1, animate=False)
        self.refresh()
        self.post_message(self.CursorMoved(to))

    def action_cursor_up(self) -> None:
        self._set_cursor(self.cursor - 1)

    def action_cursor_down(self) -> None:
        self._set_cursor(self.cursor + 1)

    def action_page_up(self) -> None:
        self._set_cursor(self.cursor - self._visible_rows())

    def action_page_down(self) -> None:
        self._set_cursor(self.cursor + self._visible_rows())

    def action_scroll_home(self) -> None:
        self._set_cursor(0)

    def action_scroll_end(self) -> None:
        self._set_cursor(self.shown - 1)

    def action_open_row(self) -> None:
        if self.shown:
            self.post_message(self.RowSelected(self.cursor))

    def on_click(self, event: events.Click) -> None:
        row = self.scroll_offset.y + event.y - 1
        if event.y >= 1 and 0 <= row < self.shown:
            self._set_cursor(row)
            if event.chain >= 2:
                self.post_message(self.RowSelected(row))

    def row_values(self, display: int) -> list:
        """All columns of one displayed row (capped at MAX_DETAIL_COLS); None marks a masked value."""
        src = self.source_row(display)
        data = self._fetch(src, src + 1, 0, min(self.ncols, MAX_DETAIL_COLS))
        mask = np.ma.getmaskarray(data)[0]
        return [None if m else v for v, m in zip(np.ma.getdata(data)[0], mask)]

    # --- data access ---
    def _decode(self, data):
        """Numbers counting from a date become 'YYYY-MM-DD HH:MM' text."""
        import netCDF4

        units, calendar = self.time
        raw = np.ma.getdata(data)
        try:
            vals = raw.astype(float)
        except (TypeError, ValueError):
            return data
        bad = np.ma.getmaskarray(data) | ~np.isfinite(vals)
        try:
            flat = np.where(bad, 0.0, vals).ravel()
            dates = netCDF4.num2date(flat, units, calendar or "standard", only_use_cftime_datetimes=False)
        except Exception:  # unknown calendar or units: keep the numbers
            return data
        text = np.array([d.strftime("%Y-%m-%d %H:%M") for d in dates], dtype=object).reshape(raw.shape)
        return np.ma.masked_array(text, mask=bad)

    def _fetch(self, r0: int, r1: int, c0: int, c1: int):
        if self.ndim == 0:
            data = np.ma.atleast_2d(self.array[()])
        elif self.ndim == 1:
            data = np.ma.asarray(self.array[r0:r1])[:, None]
        else:
            data = np.ma.asarray(self.array[(*self.lead, slice(r0, r1), slice(c0, c1))])
        return self._decode(data) if self.time else data

    def _fetch_rows(self, src: np.ndarray, c0: int, c1: int):
        """Rows `src` in the given order. Sorted views jump around, so read in file order, once per run."""
        if not len(src):
            return np.ma.empty((0, max(c1 - c0, 1)))
        asc = np.sort(src)
        parts, i = [], 0
        while i < len(asc):
            j = i
            while j + 1 < len(asc) and asc[j + 1] == asc[j] + 1:
                j += 1
            parts.append(self._fetch(int(asc[i]), int(asc[j]) + 1, c0, c1))
            i = j + 1
        data = np.ma.concatenate(parts, axis=0)
        return data[np.searchsorted(asc, src)]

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
        accent = Color.parse(self.app.theme_variables.get("primary", "#0178d4"))
        pick = bg.blend(accent, 0.4)
        return (
            base,
            base + Style(bgcolor=tint.rich_color),
            base + Style(dim=True),
            base + Style(bgcolor=pick.rich_color),
        )

    def render_line(self, y: int) -> Strip:
        width = self.size.width
        base, band, dim, pick = self._styles()
        cell, text_w = self.cell, self.cell - 3
        sx = self.scroll_offset.x
        vis_w = max(width - self.row_w, 0)
        c0 = sx // cell
        c1 = min(self.ncols, (sx + vis_w) // cell + 2)

        def body(texts: list[tuple[str, bool]], bold: bool, cursor: bool) -> Strip:
            segs = []
            for k, (text, num) in enumerate(texts):
                style = pick if cursor else (band if (c0 + k) % 2 else base)  # alternate column shading
                if bold:
                    style = style + Style(bold=True)
                inner = (text.rjust(cell - 2) + " ") if num else (" " + text.ljust(cell - 2))
                segs += [Segment("│", pick + Style(dim=True) if cursor else dim), Segment(inner, style)]
            strip = Strip(segs).crop(sx - c0 * cell, sx - c0 * cell + vis_w)
            return strip.adjust_cell_length(vis_w, pick if cursor else base)

        if y == 0:
            if self.col_names:
                labels = [fmt(n, text_w) for n in self.col_names[c0:c1]]
            else:
                labels = [str(c) for c in range(c0, c1)] if self.ndim >= 2 else ["value"]
            corner = Strip([Segment(" " * self.row_w, dim)])
            return Strip.join([corner, body([(t, self._numeric) for t in labels], True, False)])
        row = self.scroll_offset.y + y - 1
        if row >= self.shown:
            return Strip([Segment(" " * width, base)])
        on_cursor = row == self.cursor
        try:
            d0, _, wc0, _, data, mask, src = self._window(row, c0, c1)
            line, m = data[row - d0, c0 - wc0 : c1 - wc0], mask[row - d0, c0 - wc0 : c1 - wc0]
            cells = [
                ("--", self._numeric) if mk else (fmt(v, text_w), is_number(v)) for v, mk in zip(line, m)
            ]
            label = str(int(src[row - d0]))
        except Exception as e:  # unreadable block: show it instead of crashing the screen
            return Strip([Segment(f"read failed: {e}"[:width].ljust(width), base)])
        index = Strip([Segment(label.rjust(self.row_w - 1) + " ", pick if on_cursor else dim)])
        return Strip.join([index, body(cells, False, on_cursor)])

    # --- scrolling by whole columns ---
    def action_col_left(self) -> None:
        self.scroll_to(x=max(0, self.scroll_offset.x - self.cell), animate=False)

    def action_col_right(self) -> None:
        self.scroll_to(x=self.scroll_offset.x + self.cell, animate=False)
