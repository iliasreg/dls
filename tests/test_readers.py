import h5py
import netCDF4
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dls.readers import read


def names(n):
    return [c.name for c in n.children]


def test_netcdf(tmp_path):
    p = tmp_path / "a.nc"
    with netCDF4.Dataset(p, "w") as ds:
        ds.title = "t"
        ds.createDimension("x", 5)
        ds.createVariable("v", "f4", ("x",))[:] = np.arange(5)
    root = read(p)
    assert names(root) == ["v"] and root.attrs["title"] == "t"
    assert root.children[0].info["shape"] == (5,)
    assert "4." in root.children[0].get_preview()


def test_hdf5(tmp_path):
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f.create_group("g").create_dataset("d", data=np.arange(3))
    root = read(p)
    assert root.children[0].children[0].info["dtype"] == "int64"


def test_parquet(tmp_path):
    p = tmp_path / "a.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), p)
    root = read(p)
    assert names(root) == ["a", "b"] and root.info["rows"] == 2
    assert root.children[1].get_preview() == "x\ny"


def test_unsupported(tmp_path):
    with pytest.raises(ValueError):
        read(tmp_path / "a.txt")


def test_cli_version(capsys):
    import sys

    from dls import __version__
    from dls.cli import main

    sys.argv = ["dls", "--version"]
    try:
        main()
    except SystemExit as e:
        assert e.code == 0
    assert capsys.readouterr().out.strip() == f"dls {__version__}"


def test_both_commands_point_to_the_same_entry():
    from importlib.metadata import entry_points

    scripts = {e.name: e.value for e in entry_points(group="console_scripts") if e.name in {"dls", "datals"}}
    assert scripts == {"dls": "dls.cli:main", "datals": "dls.cli:main"}
