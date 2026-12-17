"""Format readers. Each returns a Node tree; nothing is loaded beyond small previews."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PREVIEW = 20


@dataclass
class Node:
    name: str
    kind: str  # "group" | "variable" | "column"
    info: dict = field(default_factory=dict)  # shape, dtype, dims...
    attrs: dict = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)
    preview: object = None  # callable returning text

    def get_preview(self) -> str:
        return self.preview() if self.preview else ""


def _fmt(arr) -> str:
    return np.array2string(np.asarray(arr), threshold=PREVIEW, edgeitems=5)


def _head(var):
    """First PREVIEW items along the first axis, without loading the rest."""
    if var.ndim == 0:
        return var[()]
    return var[: min(PREVIEW, var.shape[0])]


def read_netcdf(path: Path) -> Node:
    import netCDF4

    ds = netCDF4.Dataset(path)

    def build(g, name) -> Node:
        node = Node(name, "group", attrs={k: g.getncattr(k) for k in g.ncattrs()})
        node.info = {"dims": {k: len(d) for k, d in g.dimensions.items()}}
        for vname, v in g.variables.items():
            node.children.append(
                Node(
                    vname,
                    "variable",
                    {"shape": v.shape, "dtype": str(v.dtype), "dims": v.dimensions},
                    {k: v.getncattr(k) for k in v.ncattrs()},
                    preview=lambda v=v: _fmt(_head(v)),
                )
            )
        for gname, sub in g.groups.items():
            node.children.append(build(sub, gname))
        return node

    return build(ds, path.name)


def read_hdf5(path: Path) -> Node:
    import h5py

    f = h5py.File(path, "r")

    def build(obj, name) -> Node:
        if isinstance(obj, h5py.Dataset):
            return Node(
                name,
                "variable",
                {"shape": obj.shape, "dtype": str(obj.dtype)},
                dict(obj.attrs),
                preview=lambda: _fmt(_head(obj)),
            )
        node = Node(name, "group", attrs=dict(obj.attrs))
        node.children = [build(v, k) for k, v in obj.items()]
        return node

    return build(f, path.name)


def read_parquet(path: Path) -> Node:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    md = pf.metadata
    root = Node(
        path.name,
        "group",
        {"rows": md.num_rows, "row_groups": md.num_row_groups},
        {k.decode(): v.decode(errors="replace")[:200] for k, v in (md.metadata or {}).items()},
    )
    for field_ in pf.schema_arrow:
        name = field_.name
        root.children.append(
            Node(
                name,
                "column",
                {"shape": (md.num_rows,), "dtype": str(field_.type)},
                preview=lambda n=name: "\n".join(
                    map(str, next(pf.iter_batches(batch_size=PREVIEW, columns=[n])).column(0).to_pylist())
                ),
            )
        )
    return root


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
