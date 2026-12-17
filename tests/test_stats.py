import numpy as np
import netCDF4
import pytest

from dls import readers, stats
from dls.readers import read


def test_stats_exact_and_chunked(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "CHUNK", 7)  # force many chunks
    p = tmp_path / "a.nc"
    data = np.arange(100, dtype="f8")
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("x", 100)
        ds.createVariable("v", "f8", ("x",))[:] = data
    s = stats.compute(read(p).children[0])
    assert (s["min"], s["max"], s["count"]) == (0, 99, 100)
    assert s["mean"] == pytest.approx(49.5)
    assert s["p50"] == pytest.approx(np.percentile(data, 50))
    assert not s["_approx"]


def test_stats_approx_when_large(monkeypatch):
    monkeypatch.setattr(stats, "SAMPLE", 50)
    n = readers.Node("v", "variable", chunks_fn=lambda: iter([np.arange(1000.0)] * 3))
    s = stats.compute(n)
    assert s["count"] == 3000 and s["_approx"] and s["_sample"] <= 50
    assert s["min"] == 0 and s["max"] == 999


def test_stats_nonnumeric(tmp_path):
    n = readers.Node("v", "variable", chunks_fn=lambda: iter([np.array(["a"])]))
    with pytest.raises(ValueError):
        stats.compute(n)


def test_groups_are_lazy(tmp_path):
    import h5py

    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f.create_group("g").create_dataset("d", data=[1])
    root = read(p)
    assert root._children is None
    root.children
    assert root.children[0]._children is None
