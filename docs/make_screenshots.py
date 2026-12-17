"""Rebuild the README screenshots from synthetic data (no real measurements are used).

Writes docs/stats.svg and docs/table.svg. The committed PNGs are those SVGs rendered
in a browser at 1360x782, device scale factor 1.5.
Run from the repo root: python docs/make_screenshots.py
"""
import asyncio
import tempfile
from pathlib import Path

import netCDF4
import numpy as np

from dls.app import DlsApp
from dls.readers import read

OUT = Path(__file__).parent


def make_demo(path: Path) -> None:
    rng = np.random.default_rng(0)
    nt, ny, nx = 12, 36, 72
    lat = np.linspace(-87.5, 87.5, ny)
    lon = np.linspace(2.5, 357.5, nx)
    season = np.sin(2 * np.pi * np.arange(nt) / nt)[:, None, None]
    sst = 28 - 0.35 * np.abs(lat)[None, :, None] + 2 * season * np.sign(lat)[None, :, None]
    sst = sst + rng.normal(0, 0.3, (nt, ny, nx))
    wind = 6 + 3 * np.cos(np.radians(lat))[None, :, None] + rng.normal(0, 1, (nt, ny, nx))
    land = (np.hypot(lat[:, None] - 20, lon[None, :] - 100) < 25) | (
        np.hypot(lat[:, None] + 10, lon[None, :] - 300) < 20
    )
    with netCDF4.Dataset(path, "w") as ds:
        ds.title = "Synthetic ocean demo"
        ds.institution = "Example Institute"
        ds.source = "generated with numpy, not real data"
        ds.createDimension("time", nt)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2020-01-01"
        t[:] = np.arange(nt) * 30.0
        v = ds.createVariable("lat", "f4", ("lat",))
        v.units = "degrees_north"
        v[:] = lat
        v = ds.createVariable("lon", "f4", ("lon",))
        v.units = "degrees_east"
        v[:] = lon
        v = ds.createVariable("sst", "f4", ("time", "lat", "lon"), fill_value=-999.0)
        v.long_name = "sea surface temperature"
        v.units = "degree_C"
        v[:] = np.where(land[None], -999.0, sst)
        v = ds.createVariable("wind_speed", "f4", ("time", "lat", "lon"))
        v.long_name = "wind speed at 10 m"
        v.units = "m s-1"
        v[:] = wind
        v = ds.createVariable("quality_flag", "i1", ("time",))
        v.long_name = "monthly quality flag"
        v[:] = rng.integers(0, 3, nt)


def save(app: DlsApp, name: str) -> None:
    for icon in app.screen.query("HeaderIcon"):  # the default glyph is missing from the SVG font
        icon.icon = " "
    svg = app.export_screenshot(title="dls")
    (OUT / f"{name}.svg").write_text(svg)


async def main() -> None:
    path = Path(tempfile.mkdtemp()) / "ocean_demo.nc"
    make_demo(path)
    app = DlsApp(read(path), path)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.press("down", "down", "down", "down", "s")  # sst, the fourth entry
        await app.workers.wait_for_complete()
        await pilot.pause()
        save(app, "stats")
        await pilot.press("v")
        await pilot.pause()
        await pilot.press("]", "]", *["right"] * 12, *["down"] * 6)  # land mask is at columns 15-24
        await pilot.pause()
        save(app, "table")


asyncio.run(main())
