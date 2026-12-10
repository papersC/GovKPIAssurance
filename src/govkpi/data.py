"""Loading and preparation of the NYC 311 extract (Section 7 of the paper).

* five agencies, requests created in 2023 (download: scripts/fetch_data.py)
* drop requests with unknown borough, drop units with < 150 requests
* unit = agency x borough x month of creation
* synthetic service-level targets derived from January-June
* scope rule: out of scope if status 'Unspecified' or closure precedes creation
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AGENCIES = ("DEP", "DOHMH", "DOT", "DPR", "DSNY")
BOROUGHS = ("BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND")
# The ten committed fields, in commitment order.
FIELDS = (
    "unique_key", "agency", "complaint_type", "descriptor", "incident_zip",
    "borough", "status", "created_date", "closed_date",
    "resolution_action_updated_date",
)
# Fields revealed in a selective-disclosure spot-check opening.
REVEAL_FIELDS = ("complaint_type", "status", "created_date", "closed_date")
TARGET_GRID_H = (4, 8, 12, 24, 48, 72, 120, 168, 240, 336, 504, 720, 1080, 1440, 2160)  # 4 h ... 90 days
TARGET_QUANTILE = 0.60
TARGET_MIN_N = 50
MIN_UNIT = 150
EPOCH = np.datetime64("2023-01-01T00:00:00")
TS_FMT = "%Y-%m-%dT%H:%M:%S.000"

DEFAULT_RAW = Path("data/raw/nyc311_2023_5agencies.csv")


def hours_since_epoch(s: pd.Series) -> np.ndarray:
    t = pd.to_datetime(s, format="ISO8601", errors="coerce")
    return ((t - pd.Timestamp("2023-01-01")) / pd.Timedelta(hours=1)).to_numpy(dtype=float)


def fmt_ts(hours: float) -> str:
    """Format hours-since-epoch as the Socrata floating timestamp string."""
    if not np.isfinite(hours):
        return ""
    t = pd.Timestamp("2023-01-01") + pd.Timedelta(seconds=round(hours * 3600.0))
    return t.strftime(TS_FMT)


def snap_target(q: float) -> int:
    for g in TARGET_GRID_H:
        if g >= q:
            return g
    return TARGET_GRID_H[-1]


def scope_reason(status: np.ndarray, created_h: np.ndarray, closed_h: np.ndarray) -> np.ndarray:
    """sigma(r): '' (in scope) or the exclusion reason."""
    reason = np.full(len(status), "", dtype=object)
    neg = np.isfinite(closed_h) & (closed_h < created_h)
    reason[neg] = "closed_before_created"
    reason[status == "Unspecified"] = "status_unspecified"
    return reason


@dataclass
class Prepared:
    df: pd.DataFrame            # cleaned records, with derived columns
    units: pd.DataFrame         # one row per unit
    targets: dict               # (agency, complaint_type) -> T hours; (agency, None) -> agency T
    raw_bytes: int
    n_raw: int


def derive_targets(df: pd.DataFrame) -> dict:
    h1 = df[(df.month <= 6) & (df.reason == "") & np.isfinite(df.closed_h)]
    h1 = h1[h1.dur_h >= 0]
    targets: dict = {}
    for ag, g in h1.groupby("agency"):
        targets[(ag, None)] = snap_target(float(np.quantile(g.dur_h, TARGET_QUANTILE)))
    counts = h1.groupby(["agency", "complaint_type"]).size()   # >= 50 valid durations
    for (ag, ct), n in counts.items():
        if n >= TARGET_MIN_N:
            g = h1[(h1.agency == ag) & (h1.complaint_type == ct)]
            if len(g):
                targets[(ag, ct)] = snap_target(float(np.quantile(g.dur_h, TARGET_QUANTILE)))
    return targets


def target_for(targets: dict, agency: np.ndarray, ctype: np.ndarray) -> np.ndarray:
    return np.array([targets.get((a, c), targets[(a, None)]) for a, c in zip(agency, ctype)], dtype=float)


def load(raw: Path = DEFAULT_RAW) -> Prepared:
    raw = Path(raw)
    df = pd.read_csv(raw, dtype=str, keep_default_na=False)
    n_raw = len(df)
    df = df[df.agency.isin(AGENCIES)]
    df = df[df.borough.isin(BOROUGHS)].copy()          # unknown borough removed
    df["created_h"] = hours_since_epoch(df.created_date)
    df["closed_h"] = hours_since_epoch(df.closed_date.replace("", None))
    df["month"] = pd.to_datetime(df.created_date, format="ISO8601").dt.month.astype(int)
    df["unit"] = df.agency + "|" + df.borough + "|" + df.month.map("{:02d}".format)
    sizes = df.groupby("unit").size()
    df = df[df.unit.map(sizes) >= MIN_UNIT].copy()
    df["dur_h"] = df.closed_h - df.created_h
    df["reason"] = scope_reason(df.status.to_numpy(), df.created_h.to_numpy(), df.closed_h.to_numpy())
    targets = derive_targets(df)
    df["T"] = target_for(targets, df.agency.to_numpy(), df.complaint_type.to_numpy())
    df["in_scope"] = df.reason == ""
    df["compliant"] = df.in_scope & np.isfinite(df.closed_h) & (df.dur_h <= df["T"])
    df = df.sort_values(["unit", "created_h", "unique_key"]).reset_index(drop=True)
    u = df.groupby("unit").agg(agency=("agency", "first"), borough=("borough", "first"),
                               month=("month", "first"), n=("unique_key", "size"),
                               n_in=("in_scope", "sum"), c=("compliant", "sum")).reset_index()
    u["kpi"] = u.c / u.n_in
    raw_bytes = int(df[list(FIELDS)].to_csv(index=False).encode().__len__())
    return Prepared(df=df, units=u, targets=targets, raw_bytes=raw_bytes, n_raw=n_raw)


def near_duplicate_flags(ctype, desc, zipc, created_h, window_h: float = 0.5) -> np.ndarray:
    """1 if a record shares category, descriptor and postcode with a record
    created at most 30 minutes earlier (in the same unit)."""
    n = len(ctype)
    if n == 0:
        return np.zeros(0, dtype=bool)
    key = pd.Series(ctype).astype(str) + "\x1f" + pd.Series(desc).astype(str) + "\x1f" + pd.Series(zipc).astype(str)
    codes, _ = pd.factorize(key)
    order = np.lexsort((created_h, codes))
    c, t = codes[order], np.asarray(created_h)[order]
    same = np.zeros(n, dtype=bool)
    same[1:] = (c[1:] == c[:-1]) & ((t[1:] - t[:-1]) <= window_h)
    out = np.zeros(n, dtype=bool)
    out[order] = same
    return out


def H_unit(unit: str) -> int:
    """Stable 31-bit integer for a unit name (used to seed per-unit RNG streams)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(unit.encode()).digest()[:4], "big") >> 1
