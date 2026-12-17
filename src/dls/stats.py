"""Streaming summary statistics for a variable."""
from __future__ import annotations

import numpy as np

from .readers import Node

SAMPLE = 1_000_000  # max values kept for percentiles
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def compute(node: Node) -> dict:
    """Scan the variable chunk by chunk. min/max/mean/std are exact;
    percentiles are exact when count <= SAMPLE, else from an even subsample."""
    if node.chunks_fn is None:
        raise ValueError("no data to summarise")
    count = nans = 0
    vmin, vmax = np.inf, -np.inf
    total = total_sq = 0.0
    kept: list[np.ndarray] = []
    kept_n = 0
    seen = 0
    stride = 1
    for chunk in node.chunks_fn():
        a = np.ma.filled(np.ma.asarray(chunk).astype("float64", copy=False), np.nan) if _numeric(chunk) else None
        if a is None:
            raise ValueError(f"non-numeric data ({chunk.dtype})")
        a = a.ravel()
        good = a[np.isfinite(a)]
        nans += a.size - good.size
        if good.size:
            count += good.size
            vmin, vmax = min(vmin, good.min()), max(vmax, good.max())
            total += good.sum()
            total_sq += np.square(good).sum()
            # keep every `stride`-th value; thin out when over budget
            kept.append(good[::stride])
            kept_n += kept[-1].size
            while kept_n > SAMPLE:
                stride *= 2
                kept = [k[::2] for k in kept]
                kept_n = sum(k.size for k in kept)
        seen += a.size
    if count == 0:
        raise ValueError("no finite values")
    mean = total / count
    sample = np.concatenate(kept)
    return {
        "count": count,
        "nan/masked": nans,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "std": float(np.sqrt(max(total_sq / count - mean**2, 0.0))),
        **{f"p{p}": float(np.percentile(sample, p)) for p in PERCENTILES},
        "_approx": count > sample.size,
        "_sample": sample.size,
    }


def _numeric(a) -> bool:
    return a.dtype.kind in "biuf"


def format_table(s: dict) -> str:
    rows = [(k, v) for k, v in s.items() if not k.startswith("_")]
    w = max(len(k) for k, _ in rows)
    lines = [f"{k:<{w}}  {v:>16,}" if isinstance(v, int) else f"{k:<{w}}  {v:>16.6g}" for k, v in rows]
    if s["_approx"]:
        lines.append(f"\npercentiles approximate (sample of {s['_sample']:,} values)")
    return "\n".join(lines)
