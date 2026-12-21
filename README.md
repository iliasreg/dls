# dls

[![CI](https://github.com/iliasreg/dls/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/iliasreg/dls/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/datals)](https://pypi.org/project/datals/)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/github/license/iliasreg/dls)](LICENSE)

A terminal browser for scientific data files. Open a NetCDF, HDF5 or Parquet file, walk its groups and variables, read attributes, get statistics and page through the values, without writing a script. Files are read-only and read lazily, so large ones open fast.

![Variable statistics](docs/stats.png)

## Install

```
pip install datals
```

The project is called `datals` on PyPI; the command it installs is `dls`. To keep it out of your environments, use `pipx install datals` or `uv tool install datals`.

## Use

```
dls file.nc
```

Supported extensions: `.nc` `.nc4` `.cdf` (NetCDF), `.h5` `.hdf5` `.hdf` `.he5` (HDF5, not HDF4), `.parquet` `.pq`.

The tree on the left lists groups, variables and columns with their dtype and shape. The pane on the right shows the selected item's attributes and its first values. The footer lists the keys that apply, and `ctrl+p` opens the command palette.

![Table view of a variable](docs/table.png)

In the table view, the arrows move a highlighted row and `enter` opens a page with every column of that row. `/` filters rows (`id > 100 and name contains ab`, or by date: `time >= 2020-03 and time < 2020-04`), `o` sorts by a column (`sst desc`), `g` jumps to a row and `c` to a column. NetCDF time variables are shown and filtered as dates.

## Development

```
git clone https://github.com/iliasreg/dls
cd dls
pip install -e ".[dev]"
pytest
pre-commit run --all-files
```

`docs/make_screenshots.py` rebuilds the screenshots from synthetic data.

## License

MIT, see [LICENSE](LICENSE).
