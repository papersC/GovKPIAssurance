"""Summaries of the raw result files (shared by build_tables and build_figures)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .evaluation import auc, holm, mcnemar_exact
from .pipeline import P_SCENARIOS, S_SCENARIOS, SCENARIOS

METHODS = ("full", "lineage", "stat", "B1", "B2", "B3")
MACRO_METHOD = {"full": "FWfull", "lineage": "FWcrypto", "stat": "FWstat", "B1": "Bone", "B2": "Btwo", "B3": "Bthree"}
MAGS = (0.25, 0.5, 1, 2, 3, 5, 8)
DIAG_TYPES = S_SCENARIOS
RF_SEED = 0
BOOT = 2000


def load(res: Path) -> dict:
    res = Path(res)
    R = {}
    for f in res.glob("*.csv"):
        R[f.stem] = pd.read_csv(f)
    for f in res.glob("*.json"):
        R[f.stem] = json.loads(f.read_text())
    return R


def recall_table(det: pd.DataFrame) -> pd.DataFrame:
    """mean and s.d. over seeds of the per-seed recall."""
    g = det.groupby(["scenario", "m", "seed"])[list(METHODS)].mean().reset_index()
    mean = g.groupby(["scenario", "m"])[list(METHODS)].mean()
    sd = g.groupby(["scenario", "m"])[list(METHODS)].std(ddof=1)
    out = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).reset_index()
    return out


def fpr(clean: pd.DataFrame) -> dict:
    return {m: float(clean[m].mean()) for m in METHODS}


def mdm(rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SCENARIOS[:-1]:
        r = {"scenario": s}
        for m in METHODS:
            sub = rec[(rec.scenario == s) & (rec[f"{m}_mean"] >= 0.8)]
            r[m] = float(sub.m.min()) if len(sub) else math.inf
        rows.append(r)
    return pd.DataFrame(rows)


def precision_1pp(det: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    flags = clean.set_index("unit")
    d1 = det[det.m == 1]
    rows = []
    for s in SCENARIOS[:-1]:
        r = {"scenario": s}
        sub = d1[d1.scenario == s]
        for m in METHODS:
            tp = fp = 0
            for seed, g in sub.groupby("seed"):
                tp += int(g[m].sum())
                others = flags.drop(index=g.unit)
                fp += int(others[m].sum())
            r[m] = tp / (tp + fp) if tp + fp > 0 and tp > 0 else math.nan
        rows.append(r)
    return pd.DataFrame(rows)


def mcnemar(det: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SCENARIOS[:-1]:
        sub = det[det.scenario == s]
        best = max(("B1", "B2", "B3"), key=lambda b: (sub[b].mean(), -("B1", "B2", "B3").index(b)))
        b = int((sub.full & ~sub[best]).sum())
        c = int((~sub.full & sub[best]).sum())
        rows.append(dict(scenario=s, baseline=best, fw_recall=sub.full.mean(), base_recall=sub[best].mean(),
                         b=b, c=c, p=mcnemar_exact(b, c)))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def auc_table(det: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SCENARIOS[:-1]:
        r = {"scenario": s}
        for m in (1, 3):
            sub = det[(det.scenario == s) & (det.m == m)]
            for col, name in (("z_max", "stat"), ("s_B1", "B1"), ("s_B2", "B2")):
                r[f"{name}_{m}"] = auc(sub[col], clean[col])
        rows.append(r)
    return pd.DataFrame(rows)


def explain_table(det: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in P_SCENARIOS:
        sub = det[(det.scenario == s) & det.lineage]
        rows.append(dict(scenario=s, n=len(sub), top_acc=sub.top_correct.astype(float).mean(),
                         share=sub.share.mean(), resid_max=float(np.abs(sub.resid).max() * 100),
                         version_rate=sub.version_finding.mean()))
    return pd.DataFrame(rows)


def mix_summary(mix: pd.DataFrame) -> dict:
    return dict(cases=len(mix), flagged=mix.flagged.mean(), both=mix.both.mean(),
                spurious=mix.spurious.mean(), rank=mix.rank_ok.mean(),
                mae_pp=100 * mix.mae.mean(), interaction_pp=100 * mix.interaction.mean(),
                resid_max_pp=100 * float(np.nanmax(np.abs(mix.resid))))


FEATURES = ["z_bunch", "z_excl", "z_dup", "s_B2", "s_B1", "vol"]


def diagnosis(diag: pd.DataFrame) -> dict:
    tr = diag[diag.split == "train"]
    te = diag[diag.split == "test"]
    X = lambda d: d[FEATURES].fillna(0.0).to_numpy()
    rf = RandomForestClassifier(n_estimators=500, random_state=RF_SEED, n_jobs=1)
    rf.fit(X(tr), tr.scenario)
    te = te.copy()
    te["rf"] = rf.predict(X(te))
    zz = te[["z_bunch", "z_excl", "z_dup"]].to_numpy()
    te["rule"] = np.array(["thresholdS", "denominatorS", "doubleS"])[np.argmax(zz, axis=1)]
    fl = te[te.stat]
    out = dict(n_train=len(tr), n_test=len(te), n_flagged=len(fl))
    for nm, d in (("flag", fl), ("all", te)):
        for mth in ("rule", "rf"):
            out[f"{mth}_acc_{nm}"] = float((d[mth] == d.scenario).mean())
            out[f"{mth}_f1_{nm}"] = float(f1_score(d.scenario, d[mth], average="macro"))
        rng = np.random.default_rng(0)
        a = (d.rf == d.scenario).to_numpy(float) - (d.rule == d.scenario).to_numpy(float)
        bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(BOOT)]
        out[f"ci_lo_{nm}"], out[f"ci_hi_{nm}"] = (100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975)))
    for s in DIAG_TYPES:
        out[f"stage1_{s}"] = float(te[te.scenario == s].stat.mean())
    conf = {}
    for mth in ("rule", "rf"):
        cm = pd.crosstab(fl.scenario, fl[mth]).reindex(index=DIAG_TYPES, columns=DIAG_TYPES, fill_value=0)
        conf[mth] = (cm.div(cm.sum(axis=1), axis=0)).round(4).values.tolist()
    out["confusion"] = conf
    mag = []
    for m, g in fl.groupby("m"):
        mag.append(dict(m=m, n=len(g), rule=float((g.rule == g.scenario).mean()), rf=float((g.rf == g.scenario).mean())))
    out["by_magnitude"] = mag
    return out


def spot_summary(spot: pd.DataFrame) -> dict:
    big = spot[spot.N == spot.N.max()]
    g = lambda r, s: float(big[(big.rate_pp == r) & (big.s == s)].empirical.iloc[0])
    return dict(max_abs_err=float((spot.empirical - spot.theory).abs().max()), N_big=int(big.N.iloc[0]),
                p_1pp_300=g(1, 300), p_halfpp_500=g(0.5, 500))
