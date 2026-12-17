import asyncio

import h5py
import netCDF4
import numpy as np

from dls.app import DlsApp, FolderScreen
from dls.files import siblings
from dls.readers import read
from dls.search import find


def make(tmp_path):
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("temp_sea", data=np.arange(3.0))
        g = f.create_group("deep/er")
        g.create_dataset("temp_air", data=np.arange(3.0))
        g.create_dataset("wind", data=np.arange(3.0))
    return p


def test_find_walks_lazy_groups(tmp_path):
    root = read(make(tmp_path))
    assert [p[-1].name for p in find(root, "TEMP")] == ["temp_air", "temp_sea"]
    assert [p[-1].name for p in find(root, "er", variables_only=True)] == []
    assert find(root, "") == []


def test_find_key(tmp_path):
    async def go():
        p = make(tmp_path)
        app = DlsApp(read(p), p)
        async with app.run_test() as pilot:
            tree = app.query_one("Tree")
            await pilot.press("f", *"temp_air")
            await pilot.pause()
            assert tree.cursor_node.data.name == "temp_air"
            assert app.sub_title == "match 1/1"
            app.query_one("#query").value = "temp"
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert tree.cursor_node.data.name == "temp_sea"  # second of two
            app.query_one("#query").value = ""
            await pilot.press("enter")  # empty enter closes
            await pilot.pause()
            assert not app._finding
            shown = lambda: [k for k, b in app.active_bindings.items() if b.binding.show]  # noqa: E731
            assert "escape" not in shown() and "ctrl+s" in shown()
            await pilot.press("f")
            await pilot.pause()
            assert shown() == ["escape"]
            await pilot.press("escape")
            assert not app._finding and "ctrl+s" in shown()

    asyncio.run(go())


def test_siblings_only_supported(tmp_path):
    make(tmp_path)
    (tmp_path / "b.parquet").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in siblings(tmp_path / "a.h5")] == ["a.h5", "b.parquet"]


def test_folder_screen_opens_other_file(tmp_path):
    a = make(tmp_path)
    b = tmp_path / "b.nc"
    with netCDF4.Dataset(b, "w") as ds:
        ds.createDimension("x", 2)
        ds.createVariable("zz", "f4", ("x",))[:] = [1, 2]

    async def go():
        app = DlsApp(read(a), a)
        async with app.run_test() as pilot:
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert isinstance(app.screen, FolderScreen)
            await pilot.press("down", "enter")
            await pilot.pause()
            assert app.path == b
            assert [str(n.label).split()[0] for n in app.query_one("Tree").root.children] == ["zz"]
            await pilot.press("ctrl+s", "ctrl+s")  # open and close again
            await pilot.pause()
            assert not isinstance(app.screen, FolderScreen)
            await pilot.press("ctrl+s", "escape")
            await pilot.pause()
            assert not isinstance(app.screen, FolderScreen)


    asyncio.run(go())


def test_palette_commands(tmp_path):
    async def go():
        app = DlsApp(read(make(tmp_path)))
        async with app.run_test():
            names = [c.title for c in app.get_system_commands(app.screen)]
            assert "Folder files" in names and "Find variable" in names

    asyncio.run(go())
