"""Statistical agents with calibration, conventional baselines and metrics."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .data import near_duplicate_flags
from .pipeline import Records

BENFORD = np.log10(1 + 1 / np.arange(1, 10))
CALIB_MONTHS = (2, 3, 4, 5, 6)
TRAIN_MONTHS = (1, 2, 3, 4, 5, 6)
REF_MONTHS = 3
B1_HISTORY = 6
STATS = ("bunch", "excl", "dup")


# ---------------------------------------------------------------------------
# per-unit statistics on committed records
# ---------------------------------------------------------------------------
def stat_counts(recs: Records) -> dict:
    ins = recs.in_scope()
    r = recs.ratio()
    with np.errstate(invalid="ignore"):
        win = ins & np.isfinite(r) & (r > 0.85) & (r <= 1.15)
        below = win & (r <= 1.0)
    ct = [v[2] for v in recs.vals]
    de = [v[3] for v in recs.vals]
    zp = [v[4] for v in recs.vals]
    dup = near_duplicate_flags(ct, de, zp, recs.created_h)
    n = len(recs)
    return {"bunch_x": int(below.sum()), "bunch_n": int(win.sum()),
            "excl_x": int((~ins).sum()), "excl_n": n,
            "dup_x": int(dup.sum()), "dup_n": n}


def benford_mad(recs: Records) -> float:
    d = np.round((recs.closed_h - recs.created_h) * 3600.0)     # durations in seconds
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return math.nan
    fd = np.floor(d / 10 ** np.floor(np.log10(d))).astype(int)
    fd = np.clip(fd, 1, 9)
    obs = np.bincount(fd, minlength=10)[1:] / len(fd)
    return float(np.mean(np.abs(obs - BENFORD)))


def _z(x, n, p, phi=1.0):
    p = np.clip(p, 0.5 / np.maximum(n, 1), 1 - 1e-9)
    var = phi * n * p * (1 - p)
    return (x - n * p) / np.sqrt(np.maximum(var, 1e-12))


@dataclass
class Calibration:
    units: pd.DataFrame          # clean per-unit table incl. refs
    phi: dict                    # (agency, stat) -> dispersion
    stat_thr: float
    b1_thr: float
    b2_ref: dict                 # agency -> (median, scale)
    b2_thr: float
    b2_thr_ag: dict = None

    # --- statistical layer ---------------------------------------------------
    def stat_scores(self, unit: str, counts: dict) -> dict:
        row = self.units.loc[unit]
        out = {}
        for s in STATS:
            p = row[f"{s}_p"]
            out[s] = float(_z(counts[f"{s}_x"], counts[f"{s}_n"], p, self.phi[(row.agency, s)]))
        out["max"] = max(out[s] for s in STATS)
        return out

    # --- B1 analytical review --------------------------------------------------
    def b1_score(self, unit: str, V: float) -> float:
        row = self.units.loc[unit]
        prev = row["kpi_hist"]
        if len(prev) < 2:
            return math.nan
        sd = max(float(np.std(prev, ddof=1)), 1e-3)
        return (V - float(np.mean(prev))) / sd

    # --- B2 Benford -------------------------------------------------------------
    def b2_score(self, unit: str, mad: float) -> float:
        med, sc = self.b2_ref[self.units.loc[unit].agency]
        return (mad - med) / sc

    def b2_flag(self, unit: str, score: float) -> bool:
        return bool(score > self.b2_thr_ag[self.units.loc[unit].agency])

    def volume_score(self, unit: str, n: int) -> float:
        prev = self.units.loc[unit]["n_hist"]
        if len(prev) < 2:
            return math.nan
        return (n - float(np.mean(prev))) / max(float(np.std(prev, ddof=1)), 1.0)


def calibrate(unit_tab: pd.DataFrame) -> Calibration:
    """unit_tab: index=unit, columns agency, borough, month, kpi, n, *_x, *_n, mad."""
    u = unit_tab.copy()
    for s in STATS:
        ps = []
        for unit, row in u.iterrows():
            prev = u[(u.agency == row.agency) & (u.borough == row.borough) &
                     (u.month < row.month) & (u.month >= row.month - REF_MONTHS)]
            if len(prev) == 0:
                ps.append(math.nan)
            else:
                ps.append(prev[f"{s}_x"].sum() / max(prev[f"{s}_n"].sum(), 1))
        u[f"{s}_p"] = ps
    hist, nhist = [], []
    for unit, row in u.iterrows():
        prev = u[(u.agency == row.agency) & (u.borough == row.borough) &
                 (u.month < row.month) & (u.month >= row.month - B1_HISTORY)].sort_values("month")
        hist.append(prev.kpi.to_numpy())
        nhist.append(prev.n.to_numpy())
    u["kpi_hist"] = hist
    u["n_hist"] = nhist
    cal = u[u.month.isin(CALIB_MONTHS)]
    phi = {}
    for ag, g in cal.groupby("agency"):
        for s in STATS:
            r = _z(g[f"{s}_x"].to_numpy(float), g[f"{s}_n"].to_numpy(float), g[f"{s}_p"].to_numpy(float))
            # robust Pearson dispersion: median of squared Pearson residuals,
            # scaled by the median of chi-square(1) so that phi=1 under the binomial
            phi[(ag, s)] = max(1.0, float(np.median(r ** 2)) / stats.chi2.ppf(0.5, 1))
    c = Calibration(u, phi, 0.0, 0.0, {}, 0.0, {})
    zmax = [c.stat_scores(unit, row) ["max"] for unit, row in cal.iterrows()]
    c.stat_thr = float(np.quantile(zmax, 0.95))
    b1 = [c.b1_score(unit, row.kpi) for unit, row in cal.iterrows()]
    b1 = np.array([x for x in b1 if np.isfinite(x)])
    c.b1_thr = float(np.quantile(b1, 0.95))
    h1 = u[u.month.isin(TRAIN_MONTHS)]
    for ag, g in h1.groupby("agency"):
        med = float(np.median(g.mad))
        sc = 1.4826 * float(np.median(np.abs(g.mad - med)))
        c.b2_ref[ag] = (med, max(sc, 1e-6))
    # robust z relative to the agency's January-June units; threshold = 95th
    # percentile of those January-June robust z-scores
    zb2 = [c.b2_score(unit, row.mad) for unit, row in h1.iterrows()]
    c.b2_thr = float(np.quantile(zb2, 0.95))
    c.b2_thr_ag = {ag: c.b2_thr for ag in h1.agency.unique()}
    return c


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def auc(pos, neg) -> float:
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return math.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
