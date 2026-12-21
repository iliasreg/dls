import asyncio

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dls.app import DataScreen, DlsApp
from dls.filtering import Cond, match, parse
from dls.readers import read
from dls.view import CELL, ArrayView


def test_parse_and_errors():
    names = ["id", "name", "x"]
    conds = parse("x >= 2.5 and Name contains ab and id isnull", names, 3)
    got = [(c.col, c.op, c.raw) for c in conds]
    assert got == [(2, ">=", "2.5"), (1, "contains", "ab"), (0, "isnull", "")]
    assert parse("name = bob", names, 3)[0].op == "=="
    assert parse("1 < 5", None, 3)[0].col == 1
    for bad in ("nope > 1", "x >", "x ?? 3"):
        with pytest.raises(ValueError):
            parse(bad, names, 3)


def test_match_numbers_text_nulls():
    nums = np.ma.masked_array([1.0, 5.0, 9.0, 7.0], mask=[0, 0, 0, 1])
    assert list(match(nums, Cond(0, ">", "4", ""))) == [False, True, True, False]  # masked is never a match
    assert list(match(nums, Cond(0, "isnull", "", ""))) == [False, False, False, True]
    obj = np.array(["apple", None, "Banana", "apricot"], dtype=object)
    assert list(match(obj, Cond(0, "contains", "AP", ""))) == [True, False, False, True]
    assert list(match(obj, Cond(0, "==", "apple", ""))) == [True, False, False, False]
    assert list(match(obj, Cond(0, "notnull", "", ""))) == [True, False, True, True]
    mixed = np.array([None, 3, 10], dtype=object)
    assert list(match(mixed, Cond(0, ">", "5", ""))) == [False, False, True]


def make_table(tmp_path, n=1000):
    p = tmp_path / "t.parquet"
    table = pa.table(
        {
            "id": np.arange(n),
            "name": [f"r{i}" for i in range(n)],
            "x": [None if i % 10 == 0 else i / 2 for i in range(n)],
        }
    )
    pq.write_table(table, p, row_group_size=300)
    return p


def text(view, y):
    return view.render_line(y).text.replace("│", " ")


def test_filter_through_the_screen(tmp_path):
    p = make_table(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            scr = app.screen
            assert isinstance(scr, DataScreen)
            view = scr.query_one(ArrayView)
            await pilot.press("/")
            await pilot.pause()
            assert [k for k, b in app.active_bindings.items() if b.binding.show] == ["escape"]
            box = scr.query_one("#dinput")
            box.value = "id >= 100 and id < 120 and x notnull"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert view.rows is not None and list(view.rows) == [i for i in range(100, 120) if i % 10]
            assert text(view, 1).split()[:3] == ["101", "101", "r101"]  # row label is the source row
            shown = [k for k, b in app.active_bindings.items() if b.binding.show]
            assert "x" in shown
            await pilot.press("x")  # clear
            await pilot.pause()
            shown = [k for k, b in app.active_bindings.items() if b.binding.show]
            assert view.rows is None and "x" not in shown

    asyncio.run(go())


def test_bad_filter_keeps_view_and_empty_result(tmp_path):
    p = make_table(tmp_path, 50)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            await pilot.press("/")
            scr.query_one("#dinput").value = "nope > 1"
            await pilot.press("enter")
            await pilot.pause()
            assert view.rows is None and isinstance(app.screen, DataScreen)  # error toast, no crash
            await pilot.press("/")
            scr.query_one("#dinput").value = "id > 9999"
            await pilot.press("enter")
            await scr.workers.wait_for_complete()
            await pilot.pause()
            assert view.shown == 0 and "0 of 50" in str(scr.query_one("#dtitle").render())

    asyncio.run(go())


def test_goto_row_and_column(tmp_path):
    p = make_table(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(40, 20)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            scr = app.screen
            view = scr.query_one(ArrayView)
            await pilot.press("g")
            scr.query_one("#dinput").value = "500"
            await pilot.press("enter")
            await pilot.pause()
            assert view.scroll_offset.y == 500 and text(view, 1).split()[0] == "500"
            await pilot.press("c")
            scr.query_one("#dinput").value = "x"
            await pilot.press("enter")
            await pilot.pause()
            assert view.scroll_offset.x == min(2 * CELL, view.max_scroll_x) > 0
            await pilot.press("g")
            scr.query_one("#dinput").value = "abc"
            await pilot.press("enter")  # not a number: toast, still here
            await pilot.pause()
            assert isinstance(app.screen, DataScreen)
            await pilot.press("g", "escape")  # esc closes the box first, then the screen
            assert isinstance(app.screen, DataScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, DataScreen)

    asyncio.run(go())


def test_columns_are_banded_and_numbers_right_aligned(tmp_path):
    p = make_table(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.press("v")
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            strip = view.render_line(2)
            seps = [seg for seg in strip if seg.text == "│"]
            assert len(seps) >= 3  # a separator before every column
            bgs = {seg.style.bgcolor for seg in strip if seg.text.strip() and seg.text != "│"}
            assert len({b for b in bgs if b is not None}) >= 2  # alternate columns have different backgrounds
            assert text(view, 3).split()[:2] == ["2", "2"]  # row 2

    asyncio.run(go())
