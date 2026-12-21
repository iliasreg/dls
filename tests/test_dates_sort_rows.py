import asyncio
import datetime as dt

import netCDF4
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dls.app import DataScreen, DlsApp, RowScreen
from dls.filtering import Cond, match, order, sort_key
from dls.readers import read
from dls.view import ArrayView


def plain(view, y):
    return view.render_line(y).text.replace("│", " ")


# ---- dates -------------------------------------------------------------------------------------


def test_dates_compare_by_period():
    d = np.array(["2020-01-01T00:00", "2020-01-01T15:30", "2020-01-02T00:00", "2020-02-01T00:00", "NaT"],
                 dtype="datetime64[s]")

    def got(op, raw):
        return list(match(d, Cond(0, op, raw, "")))

    assert got(">", "2020-01-01") == [False, False, True, True, False]  # after the whole day
    assert got(">=", "2020-01-01") == [True, True, True, True, False]
    assert got("==", "2020-01-01") == [True, True, False, False, False]
    assert got("<", "2020-01-02") == [True, True, False, False, False]
    assert got("<=", "2020-01-02") == [True, True, True, False, False]
    assert got(">=", "2020-01-01 15:30") == [False, True, True, True, False]
    assert got("==", "2020-02") == [False, False, False, True, False]  # a month
    assert got(">", "2020") == [False] * 5  # after the whole year
    with pytest.raises(ValueError, match="cannot read the date"):
        got(">", "banana")


def test_python_datetimes_and_timezones():
    utc = dt.timezone.utc
    vals = np.array([dt.datetime(2020, 1, 1, 12, tzinfo=utc), None, dt.datetime(2020, 3, 1)], dtype=object)
    assert list(match(vals, Cond(0, "<", "2020-02", ""))) == [True, False, False]
    assert list(match(vals, Cond(0, "isnull", "", ""))) == [False, True, False]


def make_nc(tmp_path, calendar=None):
    p = tmp_path / "t.nc"
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("time", 10)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2020-01-01"
        if calendar:
            t.calendar = calendar
        t[:] = np.arange(10)
        v = ds.createVariable("temp", "f4", ("time",))
        v[:] = [5, 3, 9, 1, 7, 2, 8, 4, 6, 0]
    return p


@pytest.mark.parametrize("calendar", [None, "noleap"])
def test_netcdf_time_is_shown_and_filtered_as_dates(tmp_path, calendar):
    p = make_nc(tmp_path, calendar)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("down", "v")  # the time variable
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            assert "2020-01-01 00:00" in plain(view, 1) and "2020-01-03 00:00" in plain(view, 3)
            await pilot.press("/")
            scr.query_one("#dinput").value = "value >= 2020-01-04 and value < 2020-01-07"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert list(view.rows) == [3, 4, 5]

    asyncio.run(go())


def make_pq(tmp_path, n=48):
    p = tmp_path / "t.parquet"
    start = dt.datetime(2020, 1, 1)
    table = pa.table(
        {
            "ts": pa.array([start + dt.timedelta(hours=i) for i in range(n)], pa.timestamp("us")),
            "name": [f"n{(i * 7) % n:02d}" for i in range(n)],
            "val": [None if i % 8 == 0 else float((i * 5) % 11) for i in range(n)],
        }
    )
    pq.write_table(table, p, row_group_size=16)
    return p


def test_parquet_timestamps_filter(tmp_path):
    p = make_pq(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            assert "2020-01-01 00:00" in plain(view, 1)
            await pilot.press("/")
            scr.query_one("#dinput").value = "ts >= 2020-01-02"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert list(view.rows) == list(range(24, 48))
            await pilot.press("/")
            scr.query_one("#dinput").value = "ts > banana"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert len(view.rows) == 24 and isinstance(app.screen, DataScreen)  # error toast, table unchanged
            assert scr._progress is None

    asyncio.run(go())


# ---- sorting -----------------------------------------------------------------------------------


def test_order_puts_missing_last_and_keeps_ties():
    keys = np.array([3, 1, 2, 1, 9])
    null = np.array([0, 0, 0, 0, 1], bool)
    assert list(order(keys, null, False)) == [1, 3, 2, 0, 4]
    assert list(order(keys, null, True)) == [0, 2, 1, 3, 4]


def test_sort_key_kinds():
    k, n, kind = sort_key(np.array(["b", "a", None], dtype=object))
    assert kind == "text" and list(n) == [False, False, True]
    k, n, kind = sort_key(np.ma.masked_array([2.0, 1.0], mask=[0, 1]))
    assert kind == "num" and list(n) == [False, True]
    k, n, kind = sort_key(np.array(["2020-01-02", "2020-01-01"], dtype="datetime64[s]"))
    assert kind == "date" and k[0] > k[1]


def test_sort_through_the_screen(tmp_path):
    p = make_pq(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            await pilot.press("o")
            scr.query_one("#dinput").value = "val desc"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            vals = [view.array[r : r + 1, 2:3][0, 0] for r in view.rows[:5]]
            assert vals == [10.0] * 5 or vals[0] == 10.0
            tail = [view.array[int(r) : int(r) + 1, 2:3][0, 0] for r in view.rows[-6:]]
            assert all(v is None for v in tail)  # missing values come last
            assert "sorted by val desc" in str(scr.query_one("#dtitle").render())
            first_label = plain(view, 1).split()[0]
            assert int(first_label) == int(view.rows[0])  # row labels are the original rows
            # sorting the filtered rows only, and by a text column ascending
            await pilot.press("x")
            await pilot.press("/")
            scr.query_one("#dinput").value = "ts >= 2020-01-02"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.press("o")
            scr.query_one("#dinput").value = "name"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            names = [view.array[int(r) : int(r) + 1, 1:2][0, 0] for r in view.rows]
            assert len(names) == 24 and names == sorted(names)
            # go to a row inside a sorted view finds where it was moved to
            await pilot.press("g")
            scr.query_one("#dinput").value = "30"
            await pilot.press("enter")
            await pilot.pause()
            assert int(view.rows[view.cursor]) == 30
            await pilot.press("x")
            await pilot.pause()
            assert view.rows is None and view.sort_text == ""

    asyncio.run(go())


def test_sort_numeric_array_column(tmp_path):
    p = make_nc(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("down", "down", "v")  # temp
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            await pilot.press("o")
            scr.query_one("#dinput").value = "value"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert list(view.rows) == [9, 3, 5, 1, 7, 0, 8, 4, 6, 2]

    asyncio.run(go())


# ---- the row cursor and the row page ----------------------------------------------------------


def test_cursor_highlights_and_enter_opens_the_row(tmp_path):
    p = make_pq(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            assert view.cursor == 0

            def bgs(y):
                segs = [seg for seg in view.render_line(y) if seg.text.strip() and seg.text != "│"]
                return {seg.style.bgcolor for seg in segs}

            assert bgs(1) != bgs(2)  # the highlighted row looks different from its neighbour
            await pilot.press("down", "down")
            assert view.cursor == 2 and bgs(3) != bgs(1)
            await pilot.press("enter")
            await pilot.pause()
            scr = app.screen
            assert isinstance(scr, RowScreen)
            text = str(scr.query_one("#rtext").render())
            assert text.splitlines()[0].startswith("ts") and "timestamp" in text.splitlines()[0]
            assert "2020-01-01 02:00:00" in text and "name" in text and "val" in text
            assert "row 2" in str(scr.query_one("#rtitle").render())
            await pilot.press("]")
            await pilot.pause()
            assert "row 3" in str(scr.query_one("#rtitle").render()) and view.cursor == 3
            assert "2020-01-01 03:00:00" in str(scr.query_one("#rtext").render())
            await pilot.press("[", "[", "[", "[")  # stops at the first row
            assert view.cursor == 0
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, DataScreen)
            shown = [k for k, b in app.active_bindings.items() if b.binding.show]
            assert "enter" in shown and "escape" in shown

    asyncio.run(go())


def test_cursor_paging_and_row_view_of_an_nd_array(tmp_path):
    p = tmp_path / "c.nc"
    with netCDF4.Dataset(p, "w") as ds:
        for n, k in (("t", 2), ("y", 60), ("x", 3)):
            ds.createDimension(n, k)
        ds.createVariable("v", "f4", ("t", "y", "x"))[:] = np.arange(360, dtype="f4").reshape(2, 60, 3)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.press("down", "v")
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            await pilot.press("pagedown")
            assert view.cursor == view._visible_rows() > 5
            assert view.scroll_offset.y > 0  # the view follows the cursor
            await pilot.press("ctrl+end")
            assert view.cursor == 59
            await pilot.press("]", "ctrl+home", "enter")  # next slice, first row
            await pilot.pause()
            text = str(app.screen.query_one("#rtext").render())
            assert [ln.split()[-1] for ln in text.splitlines()] == ["180.0", "181.0", "182.0"]

    asyncio.run(go())


def test_highlighted_row_has_no_gaps(tmp_path):
    p = make_pq(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            bgs = {seg.style.bgcolor for seg in view.render_line(1)}  # the cursor row, separators included
            assert len(bgs) == 1

    asyncio.run(go())


def test_row_text_uses_two_cyans():
    import datetime

    from dls.app import row_text

    vals = [1.5, "abc", None, datetime.datetime(2020, 1, 2, 3, 4, 5), np.datetime64("2020-01-02T03:04")]
    t = row_text(["a", "b", "c", "d", "e"], ["double", "string", "string", "timestamp", "ts"], vals)
    assert t.plain.splitlines()[0].split() == ["a", "double", "1.5"]
    assert "--" in t.plain and "2020-01-02 03:04:05" in t.plain and "2020-01-02 03:04\n" in t.plain
    assert {str(sp.style) for sp in t.spans} == {"cyan", "dark_cyan"}


def test_row_page_shows_all_columns(tmp_path):
    p = make_pq(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v", "enter")
            await pilot.pause()
            assert isinstance(app.screen, RowScreen)
            content = app.screen.query_one("#rtext").render()
            assert "2020-01-01 00:00:00" in str(content) and len(content.spans) == 6

    asyncio.run(go())
