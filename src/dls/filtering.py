"""Row filters for the table view: `column op value`, joined with `and`."""
from __future__ import annotations

import datetime as _dt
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


_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2}([ T]\d{2}(:\d{2}(:\d{2}(\.\d+)?)?)?)?)?)?$")


def parse_date(raw: str):
    """(start, end) of the period a typed date stands for, or None: 2020 is a year, 2020-03 a month,
    2020-03-05 a day, 2020-03-05 12:30 a minute."""
    raw = raw.strip()
    if not _DATE.match(raw):
        return None
    try:
        lo = np.datetime64(raw.replace(" ", "T"))
    except ValueError:
        return None
    unit = np.datetime_data(lo.dtype)[0]
    return lo, lo + np.timedelta64(1, unit)


def is_datetime_like(values) -> bool:
    data = np.ma.getdata(np.ma.asarray(values))
    if data.dtype.kind == "M":
        return True
    if data.dtype == object:
        for v in data:
            if v is not None:
                return isinstance(v, _dt.date)
    return False


def as_datetime64(values) -> np.ndarray:
    """Dates as datetime64[us]; masked, missing and unreadable entries become NaT."""
    a = np.ma.asarray(values)
    data = np.ma.getdata(a)
    if data.dtype.kind == "M":
        out = data.astype("datetime64[us]")
    else:
        def one(v):
            if v is None:
                return np.datetime64("NaT", "us")
            if getattr(v, "tzinfo", None) is not None:
                v = v.astimezone(_dt.timezone.utc).replace(tzinfo=None)
            return np.datetime64(v, "us")

        out = np.array([one(v) for v in data], dtype="datetime64[us]")
    out = out.copy()
    out[np.ma.getmaskarray(a)] = np.datetime64("NaT", "us")
    return out


def _null_mask(values) -> np.ndarray:
    a = np.ma.asarray(values)
    mask = np.ma.getmaskarray(a).copy()
    data = np.ma.getdata(a)
    if data.dtype == object:
        mask |= np.array([v is None or (isinstance(v, float) and v != v) for v in data], dtype=bool)
    elif data.dtype.kind == "f":
        mask |= np.isnan(data)
    elif data.dtype.kind == "M":
        mask |= np.isnat(data)
    return mask


def _to_float(values):
    data = np.ma.getdata(np.ma.asarray(values))
    try:
        return data.astype(float)
    except (TypeError, ValueError):
        return None


def _text(v) -> str:
    return v.decode(errors="replace") if isinstance(v, bytes) else str(v)


def _period(v, op: str, lo, hi) -> np.ndarray:
    """Compare v with the period [lo, hi). `> d` means after the whole period, `<= d` up to its end."""
    with np.errstate(invalid="ignore"):
        return {
            "==": (v >= lo) & (v < hi), "!=": ~((v >= lo) & (v < hi)),
            ">": v >= hi, ">=": v >= lo, "<": v < lo, "<=": v < hi,
        }[op]


def _time_bounds(lo, hi, time):
    """The period as numbers in the units of a NetCDF time variable."""
    import netCDF4

    units, calendar = time
    conv = lambda d: netCDF4.date2num(d.astype("datetime64[us]").item(), units, calendar or "standard")  # noqa: E731
    return float(conv(lo)), float(conv(hi))


def match(values, cond: Cond, time=None) -> np.ndarray:
    """Boolean mask over `values` (a 1D array, possibly masked or holding None).

    `time` is (units, calendar) when the values are numbers counting from a date, as in NetCDF."""
    null = _null_mask(values)
    if cond.op == "isnull":
        return null
    if cond.op == "notnull":
        return ~null
    dated = time is not None or is_datetime_like(values)
    if dated and cond.op != "contains":
        period = parse_date(cond.raw)
        if period is None:
            raise ValueError(
                f"cannot read the date '{cond.raw}'; use 2020, 2020-03, 2020-03-05 or 2020-03-05 12:30"
            )
        lo, hi = period
        if time is not None:
            f = _to_float(values)
            if f is None:
                raise ValueError("this column is not numeric time")
            nlo, nhi = _time_bounds(lo, hi, time)
            return _period(f, cond.op, nlo, nhi) & ~null
        return _period(as_datetime64(values), cond.op, lo, hi) & ~null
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


def sort_key(values, kind: str | None = None):
    """(key array, null mask, kind) for ordering. `kind` fixes the key type chosen on the first chunk."""
    null = _null_mask(values)
    if kind in (None, "date") and is_datetime_like(values):
        return as_datetime64(values).astype("int64"), null, "date"
    if kind in (None, "num"):
        f = _to_float(values)
        if f is not None:
            return np.where(null, 0.0, f), null, "num"
    data = np.ma.getdata(np.ma.asarray(values))
    return np.array(["" if n else _text(v) for v, n in zip(data, null)], dtype=object), null, "text"


def order(keys: np.ndarray, null: np.ndarray, descending: bool) -> np.ndarray:
    """Positions that sort the keys, missing values always last, ties in original order."""
    good = np.flatnonzero(~null)
    if descending:
        rev = good[::-1]
        idx = rev[np.argsort(keys[rev], kind="stable")][::-1]
    else:
        idx = good[np.argsort(keys[good], kind="stable")]
    return np.concatenate([idx, np.flatnonzero(null)])
