import asyncio

import netCDF4
import numpy as np

from dls.app import DlsApp
from dls.readers import read


def test_app_runs(tmp_path):
    p = tmp_path / "a.nc"
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("x", 3)
        ds.createVariable("v", "f4", ("x",))[:] = np.arange(3)

    async def go():
        app = DlsApp(read(p))
        async with app.run_test() as pilot:
            await pilot.press("down")
            await pilot.pause()
            assert "variable: v" in str(app.query_one("#detail").render())

    asyncio.run(go())


def test_table_key(tmp_path):
    p = tmp_path / "a.nc"
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("x", 3)
        ds.createVariable("v", "f4", ("x",))[:] = np.arange(3)

    async def go():
        app = DlsApp(read(p))
        async with app.run_test() as pilot:
            await pilot.press("down", "t")
            await app.workers.wait_for_complete()
            await pilot.pause()
            text = str(app.query_one("#detail").render())
            assert "mean" in text and "p50" in text

    asyncio.run(go())
