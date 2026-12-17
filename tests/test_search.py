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


def test_metadata_screen(tmp_path):
    from dls.app import MetadataScreen

    async def go():
        p = make(tmp_path)
        app = DlsApp(read(p), p)
        async with app.run_test() as pilot:
            await pilot.press("m")
            await pilot.pause()
            assert isinstance(app.screen, MetadataScreen)
            shown = [k for k, b in app.active_bindings.items() if b.binding.show]
            assert "ctrl+f" in shown and "escape" in shown and "ctrl+s" not in shown
            scr = app.screen
            assert "file metadata" in scr.base.plain and "format: h5" in scr.base.plain
            assert scr.base.spans  # coloured
            await pilot.press("ctrl+f", *"FORMAT")
            await pilot.pause()
            assert len(scr._matches) == 1 and scr.sub_title == "match 1/1"
            await pilot.press("escape")  # closes the search box only
            assert isinstance(app.screen, MetadataScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, MetadataScreen)
            assert "File metadata" in [c.title for c in app.get_system_commands(app.screen)]

    asyncio.run(go())


def test_metadata_scrolls(tmp_path):
    p = tmp_path / "big.h5"
    with h5py.File(p, "w") as f:
        for i in range(80):
            f.attrs[f"attr{i:02d}"] = i

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.press("m")
            await pilot.pause()
            sc = app.screen.query_one("#mscroll")
            assert sc.max_scroll_y > 0 and sc.scroll_y == 0
            await pilot.press("pagedown", "down")
            await pilot.pause()
            assert sc.scroll_y > 0
            await pilot.press("ctrl+f", *"attr70")
            await pilot.pause()
            assert sc.scroll_y > 20  # jumped to the match

    asyncio.run(go())


def test_detail_pane_scrolls(tmp_path):
    p = tmp_path / "big.h5"
    with h5py.File(p, "w") as f:
        d = f.create_dataset("v", data=np.arange(3.0))
        for i in range(80):
            d.attrs[f"attr{i:02d}"] = i

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.press("down")
            await pilot.pause()
            box = app.query_one("#detailbox")
            assert box.max_scroll_y > 0
            await pilot.press("enter")  # enter on a variable focuses the detail pane
            await pilot.pause()
            assert box.has_focus
            shown = [k for k, b in app.active_bindings.items() if b.binding.show]
            assert "escape" in shown
            await pilot.press("pagedown")
            await pilot.pause()
            assert box.scroll_y > 0
            await pilot.press("escape")  # back to the tree
            await pilot.pause()
            assert app.query_one("Tree").has_focus
            await pilot.press("up")  # new selection resets the scroll
            await pilot.pause()
            assert box.scroll_y == 0

    asyncio.run(go())


def test_file_name_stays_open_and_focuses_detail(tmp_path):
    async def go():
        p = make(tmp_path)
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 30)) as pilot:
            tree = app.query_one("Tree")
            assert tree.cursor_node.is_root
            await pilot.press("enter")
            await pilot.pause()
            assert app.query_one("#detailbox").has_focus
            assert tree.root.is_expanded and len(tree.root.children) == 2
            await pilot.press("escape")
            await pilot.press("left")  # collapse is refused on the root
            await pilot.pause()
            assert tree.root.is_expanded
            await pilot.click("Tree", offset=(2, 0))  # click on the file name
            await pilot.pause()
            assert tree.root.is_expanded and app.query_one("#detailbox").has_focus
            await pilot.press("escape", "down", "enter")  # subgroup "deep" toggles
            await pilot.pause()
            assert tree.cursor_node.data.name == "deep" and tree.cursor_node.is_expanded

    asyncio.run(go())


def test_nano_style_navigation(tmp_path):
    p = tmp_path / "big.h5"
    with h5py.File(p, "w") as f:
        for i in range(60):
            f.create_dataset(f"v{i:02d}", data=[1])
        f["v00"].attrs.update({f"a{i:02d}": i for i in range(80)})
        f.attrs.update({f"attr{i:02d}": i for i in range(80)})

    async def go():
        app = DlsApp(read(p), p)
        async with app.run_test(size=(100, 20)) as pilot:
            tree = app.query_one("Tree")
            await pilot.press("ctrl+v")
            await pilot.pause()
            assert tree.cursor_line > 5
            await pilot.press("ctrl+end")
            assert tree.cursor_line == tree.last_line
            await pilot.press("ctrl+y")
            await pilot.pause()
            assert tree.cursor_line < tree.last_line
            await pilot.press("ctrl+home")
            assert tree.cursor_line == 0
            await pilot.press("ctrl+down")
            assert tree.cursor_line > 5
            # detail pane (select v00, which has many attributes, and enter it)
            await pilot.press("ctrl+home", "down", "enter", "ctrl+v")
            await pilot.pause()
            box = app.query_one("#detailbox")
            assert box.has_focus and box.scroll_y > 0
            await pilot.press("ctrl+home")
            await pilot.pause()
            assert box.scroll_y == 0
            # metadata screen
            await pilot.press("escape", "m", "ctrl+v")
            await pilot.pause()
            sc = app.screen.query_one("#mscroll")
            assert sc.scroll_y > 0
            await pilot.press("ctrl+end")
            await pilot.pause()
            assert sc.scroll_y == sc.max_scroll_y

    asyncio.run(go())


def test_root_shows_summary(tmp_path):
    async def go():
        p = make(tmp_path)
        app = DlsApp(read(p), p)
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            text = str(app.query_one("#detail").render())
            assert "file: a.h5" in text and "size:" in text and "modified:" in text
            assert "variables: 3" in text and "groups: 2" in text  # deep, deep/er
            assert "attributes" not in text and "path:" not in text

    asyncio.run(go())
