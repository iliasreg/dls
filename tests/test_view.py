import asyncio

import netCDF4
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dls.app import DataScreen, DlsApp
from dls.readers import read
from dls.view import ArrayView


def cube(tmp_path):
    p = tmp_path / "c.nc"
    with netCDF4.Dataset(p, "w") as ds:
        for n, k in (("t", 3), ("y", 4), ("x", 5)):
            ds.createDimension(n, k)
        v = ds.createVariable("sst", "f8", ("t", "y", "x"), fill_value=-999.0)
        data = np.arange(60, dtype="f8").reshape(3, 4, 5)
        data[0, 0, 0] = -999.0
        v[:] = data
    return p


def line(view, y):
    return view.render_line(y).text.replace("│", " ")


def test_cube_slices_and_masks(tmp_path):
    p = cube(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("down")
            assert "v" in [k for k, b in app.active_bindings.items() if b.binding.show]
            await pilot.press("v")
            await pilot.pause()
            assert isinstance(app.screen, DataScreen)
            view = app.screen.query_one(ArrayView)
            assert "t[1/3]" in view.slice_label() and "rows y, columns x" in view.slice_label()
            assert "--" in line(view, 1)  # row 0 starts with the masked fill value
            assert line(view, 2).split()[:3] == ["1", "5", "6"]
            await pilot.press("]")
            await pilot.pause()
            assert view.lead == [1]
            assert line(view, 1).split()[:3] == ["0", "20", "21"]  # t=1, y=0 starts at 20
            await pilot.press("[", "[")
            assert view.lead == [2]  # wraps
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, DataScreen)

    asyncio.run(go())


def test_one_d_parquet_is_lazy(tmp_path):
    p = tmp_path / "a.parquet"
    table = pa.table({"a": np.arange(1000), "s": [f"r{i}" for i in range(1000)]})
    pq.write_table(table, p, row_group_size=300)
    root = read(p)
    arr = root.children[0].array_fn()
    assert list(arr[295:305]) == list(range(295, 305))  # spans two row groups
    assert list(root.children[1].array_fn()[998:1000]) == ["r998", "r999"]

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("down", "v")
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            assert view.nrows == 1000 and not view.lead
            await pilot.press("ctrl+end")
            await pilot.pause()
            assert view.scroll_offset.y > 900
            assert line(view, view.size.height - 1).split()[:2] == ["999", "999"]

    asyncio.run(go())


def test_view_hidden_on_group(tmp_path):
    p = cube(tmp_path)

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test() as pilot:
            assert "v" not in [k for k, b in app.active_bindings.items() if b.binding.show]
            await pilot.press("v")  # no-op on the file itself
            assert not isinstance(app.screen, DataScreen)

    asyncio.run(go())


def test_parquet_root_is_a_full_table(tmp_path):
    p = tmp_path / "t.parquet"
    n = 1000
    table = pa.table({"id": np.arange(n), "name": [f"r{i}" for i in range(n)],
                      "x": [None if i == 1 else i / 2 for i in range(n)]})
    pq.write_table(table, p, row_group_size=300)
    root = read(p)
    arr = root.array_fn()
    assert arr.shape == (1000, 3)
    block = arr[298:302, 1:3]  # spans a row-group boundary, drops the first column
    assert block.shape == (4, 2) and list(block[:, 0]) == ["r298", "r299", "r300", "r301"]

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 30)) as pilot:
            assert "v" in [k for k, b in app.active_bindings.items() if b.binding.show]
            await pilot.press("v")  # on the file name
            await pilot.pause()
            view = app.screen.query_one(ArrayView)
            assert line(view, 0).split() == ["id", "name", "x"]
            assert line(view, 2).split() == ["1", "1", "r1", "--"]  # row 1, null shown as --
            await pilot.press("ctrl+end")
            await pilot.pause()
            assert line(view, view.size.height - 1).split()[:3] == ["999", "999", "r999"]

    asyncio.run(go())


def test_netcdf_root_has_no_table_view(tmp_path):
    p = cube(tmp_path)
    assert read(p).array_fn is None
