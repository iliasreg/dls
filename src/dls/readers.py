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
            )
        return Node(
            name,
            "group",
            attrs_fn=lambda: dict(obj.attrs),
            children_fn=lambda: [build(v, k) for k, v in obj.items()],
        )

    return build(f, path.name)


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
