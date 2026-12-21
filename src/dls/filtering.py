"""Row filters for the table view: `column op value`, joined with `and`."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_COND = re.compile(
    r"^\s*(?P<col>.+?)\s*(?P<op>==|!=|>=|<=|>|<|=|~)\s*(?P<val>.*?)\s*$"
    r"|^\s*(?P<col2>.+?)\s+(?P<op2>contains|isnull|notnull)\s*(?P<val2>.*?)\s*$",
    re.IGNORECASE,
)


@dataclass
class Cond:
    col: int
    op: str  # == != > >= < <= contains isnull notnull
    raw: str
    text: str  # as typed, for display


def resolve_col(token: str, names: list[str] | None, ncols: int) -> int:
    token = token.strip()
    if names:
        low = [n.lower() for n in names]
        if token.lower() in low:
            return low.index(token.lower())
    elif token.lower() == "value" and ncols == 1:
        return 0
    if token.isdigit() and int(token) < ncols:
        return int(token)
    if names:
        known = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
    else:
        known = f"0-{ncols - 1}"
    raise ValueError(f"unknown column '{token}' (columns: {known})")


def parse(text: str, names: list[str] | None, ncols: int) -> list[Cond]:
    conds = []
    for part in re.split(r"\s+and\s+", text.strip(), flags=re.IGNORECASE):
        m = _COND.match(part)
        if not m:
            raise ValueError(f"cannot read '{part}'; use: column > 5, name contains abc, x isnull")
        if m.group("op"):
            col, op, raw = m.group("col"), m.group("op"), m.group("val")
        else:
            col, op, raw = m.group("col2"), m.group("op2").lower(), m.group("val2")
        op = {"=": "==", "~": "contains"}.get(op, op)
        if op not in ("isnull", "notnull") and raw == "":
            raise ValueError(f"missing value in '{part}'")
        conds.append(Cond(resolve_col(col, names, ncols), op, raw, part.strip()))
    return conds


def _null_mask(values) -> np.ndarray:
    a = np.ma.asarray(values)
    mask = np.ma.getmaskarray(a).copy()
    data = np.ma.getdata(a)
    if data.dtype == object:
        mask |= np.array([v is None or (isinstance(v, float) and v != v) for v in data], dtype=bool)
    elif data.dtype.kind == "f":
        mask |= np.isnan(data)
    return mask


def _to_float(values):
    data = np.ma.getdata(np.ma.asarray(values))
    try:
        return data.astype(float)
    except (TypeError, ValueError):
        return None


def _text(v) -> str:
    return v.decode(errors="replace") if isinstance(v, bytes) else str(v)


def match(values, cond: Cond) -> np.ndarray:
    """Boolean mask over `values` (a 1D array, possibly masked or holding None)."""
    null = _null_mask(values)
    if cond.op == "isnull":
        return null
    if cond.op == "notnull":
        return ~null
    f = None
    try:
        rhs = float(cond.raw)
        if cond.op != "contains":
            f = _to_float(values)
    except ValueError:
        rhs = None
    if f is not None:
        with np.errstate(invalid="ignore"):
            res = {
                "==": f == rhs, "!=": f != rhs, ">": f > rhs, ">=": f >= rhs, "<": f < rhs, "<=": f <= rhs,
            }[cond.op]
        return res & ~null
    data = np.ma.getdata(np.ma.asarray(values))
    text = [_text(v) for v in data]
    low = cond.raw.lower()
    if cond.op == "contains":
        res = [low in t.lower() for t in text]
    else:
        ops = {
            "==": lambda t: t == cond.raw, "!=": lambda t: t != cond.raw, ">": lambda t: t > cond.raw,
            ">=": lambda t: t >= cond.raw, "<": lambda t: t < cond.raw, "<=": lambda t: t <= cond.raw,
        }
        res = [ops[cond.op](t) for t in text]
    return np.array(res, dtype=bool) & ~null
