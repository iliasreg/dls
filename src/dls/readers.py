"""Format readers. Trees load lazily: groups list children on first access,
attributes and previews are read only when asked for."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

PREVIEW = 20
CHUNK = 1_000_000  # elements per read when scanning a variable


@dataclass
class Node:
    name: str
    kind: str  # "group" | "variable" | "column"
    info: dict = field(default_factory=dict)
    attrs_fn: Callable[[], dict] | None = None
    children_fn: Callable[[], list["Node"]] | None = None
    preview_fn: Callable[[], str] | None = None
    chunks_fn: Callable[[], Iterator[np.ndarray]] | None = None
    array_fn: Callable[[], object] | None = None  # array-like: .shape and numpy-style slicing
    time_fn: Callable[[], tuple[str, str | None] | None] | None = None  # (units, calendar) of NetCDF time
    _children: list["Node"] | None = None
    _attrs: dict | None = None

    @property
    def is_group(self) -> bool:
        return self.children_fn is not None

    @property
    def children(self) -> list["Node"]:
        if self._children is None:
            self._children = self.children_fn() if self.children_fn else []
        return self._children

    @property
    def attrs(self) -> dict:
        if self._attrs is None:
            self._attrs = self.attrs_fn() if self.attrs_fn else {}
        return self._attrs

    def get_preview(self) -> str:
        return self.preview_fn() if self.preview_fn else ""


def _fmt(arr) -> str:
    return np.array2string(np.asarray(arr), threshold=PREVIEW, edgeitems=5)


def _head(var):
    """First PREVIEW items along the first axis, without loading the rest."""
    if var.ndim == 0:
        return var[()]
    return var[: min(PREVIEW, var.shape[0])]


def _slab_chunks(var) -> Iterator[np.ndarray]:
    """Yield slabs along axis 0, each at most ~CHUNK elements."""
    if var.ndim == 0:
        yield np.atleast_1d(var[()])
        return
    row = int(np.prod(var.shape[1:], dtype=np.int64)) or 1
    step = max(1, CHUNK // row)
    for i in range(0, var.shape[0], step):
        yield var[i : i + step]


def _time_units(v) -> tuple[str, str | None] | None:
    """('days since 2020-01-01', calendar) for a NetCDF variable that counts time from a date."""
    units = getattr(v, "units", None)
    if isinstance(units, str) and " since " in units:
        cal = getattr(v, "calendar", None)
        return units, cal if isinstance(cal, str) else None
    return None


def read_netcdf(path: Path) -> Node:
    import netCDF4

    ds = netCDF4.Dataset(path)

    def group(g, name) -> Node:
        def children():
            out = []
            for vname, v in g.variables.items():
                out.append(
                    Node(
                        vname,
                        "variable",
                        {"shape": v.shape, "dtype": str(v.dtype), "dims": v.dimensions},
                        attrs_fn=lambda v=v: {k: v.getncattr(k) for k in v.ncattrs()},
                        preview_fn=lambda v=v: _fmt(_head(v)),
                        chunks_fn=lambda v=v: _slab_chunks(v),
                        array_fn=lambda v=v: v,
                        time_fn=lambda v=v: _time_units(v),
                    )
                )
            out += [group(sub, n) for n, sub in g.groups.items()]
            return out

        return Node(
            name,
            "group",
            {"dims": {k: len(d) for k, d in g.dimensions.items()}},
            attrs_fn=lambda: {k: g.getncattr(k) for k in g.ncattrs()},
            children_fn=children,
        )

    return group(ds, path.name)


def read_hdf5(path: Path) -> Node:
    import h5py

    f = h5py.File(path, "r")

    def build(obj, name) -> Node:
        if isinstance(obj, h5py.Dataset):
            return Node(
                name,
                "variable",
                {"shape": obj.shape, "dtype": str(obj.dtype)},
                attrs_fn=lambda: dict(obj.attrs),
                preview_fn=lambda: _fmt(_head(obj)),
                chunks_fn=lambda: _slab_chunks(obj),
                array_fn=lambda: obj,
            )
        return Node(
            name,
            "group",
            attrs_fn=lambda: dict(obj.attrs),
            children_fn=lambda: [build(v, k) for k, v in obj.items()],
        )

    return build(f, path.name)


class ColumnArray:
    """A parquet column with numpy-style slicing; reads only the row groups a slice touches."""

    def __init__(self, pf, name: str):
        self.pf, self.name = pf, name
        md = pf.metadata
        self.shape = (md.num_rows,)
        self.ndim = 1
        self.col_names = [name]
        self._starts = np.cumsum([0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)])
        self._cache: tuple[int, np.ndarray] | None = None

    def _group(self, i: int) -> np.ndarray:
        if self._cache is None or self._cache[0] != i:
            col = self.pf.read_row_group(i, columns=[self.name]).column(0)
            self._cache = (i, col.to_numpy())
        return self._cache[1]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            (key,) = key
        if not isinstance(key, slice):
            key = slice(int(key), int(key) + 1)
        start, stop, _ = key.indices(self.shape[0])
        parts = []
        for i in range(len(self._starts) - 1):
            lo, hi = self._starts[i], self._starts[i + 1]
            if hi <= start or lo >= stop:
                continue
            parts.append(self._group(i)[max(start, lo) - lo : min(stop, hi) - lo])
        return np.concatenate(parts) if parts else np.array([])


class ParquetTable:
    """The whole parquet file as rows x columns; reads only the row groups and columns a slice touches."""

    def __init__(self, pf):
        self.pf = pf
        md = pf.metadata
        self.col_names = [f.name for f in pf.schema_arrow]
        self.shape = (md.num_rows, len(self.col_names))
        self.ndim = 2
        self._starts = np.cumsum([0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)])
        self._cache: tuple | None = None

    def _group(self, i: int, names: tuple[str, ...]):
        if self._cache is None or self._cache[:2] != (i, names):
            self._cache = (i, names, self.pf.read_row_group(i, columns=list(names)))
        return self._cache[2]

    def __getitem__(self, key):
        rows, cols = key
        r0, r1, _ = rows.indices(self.shape[0])
        c0, c1, _ = cols.indices(self.shape[1])
        names = tuple(self.col_names[c0:c1])
        out = np.empty((max(r1 - r0, 0), len(names)), dtype=object)
        for i in range(len(self._starts) - 1):
            lo, hi = self._starts[i], self._starts[i + 1]
            if hi <= r0 or lo >= r1:
                continue
            a, b = max(r0, lo), min(r1, hi)
            tbl = self._group(i, names)
            for j in range(len(names)):
                # to_pylist keeps nulls as None; to_numpy would turn them into NaN
                vals = tbl.column(j).slice(a - lo, b - a).to_pylist()
                for k, v in enumerate(vals):
                    out[a - r0 + k, j] = v
        return out


def read_parquet(path: Path) -> Node:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    md = pf.metadata

    def batches(name):
        for b in pf.iter_batches(batch_size=CHUNK, columns=[name]):
            yield b.column(0).to_numpy(zero_copy_only=False)

    def children():
        return [
            Node(
                f.name,
                "column",
                {"shape": (md.num_rows,), "dtype": str(f.type)},
                preview_fn=lambda n=f.name: "\n".join(
                    map(str, next(pf.iter_batches(batch_size=PREVIEW, columns=[n])).column(0).to_pylist())
                ),
                chunks_fn=lambda n=f.name: batches(n),
                array_fn=lambda n=f.name: ColumnArray(pf, n),
            )
            for f in pf.schema_arrow
        ]

    return Node(
        path.name,
        "group",
        {"rows": md.num_rows, "row_groups": md.num_row_groups},
        attrs_fn=lambda: {
            k.decode(): v.decode(errors="replace")[:200] for k, v in (md.metadata or {}).items()
        },
        children_fn=children,
        array_fn=lambda: ParquetTable(pf),
    )


READERS = {
    ".nc": read_netcdf, ".nc4": read_netcdf, ".cdf": read_netcdf,
    ".h5": read_hdf5, ".hdf5": read_hdf5, ".hdf": read_hdf5, ".he5": read_hdf5,
    ".parquet": read_parquet, ".pq": read_parquet,
}


def read(path: str | Path) -> Node:
    path = Path(path)
    try:
        reader = READERS[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"unsupported format: {path.suffix or path.name}") from None
    return reader(path)
