#!/usr/bin/env python3
"""Run every experiment of the paper on the raw NYC 311 extract and write the
raw result files to results/. Tables and figures are built from these files by
scripts/build_tables.py and scripts/build_figures.py.

Usage: python scripts/run_experiments.py [--only stage[,stage...]] [--raw PATH]
Stages: data, clean, detection, mix, diagnosis, costs, proofs, spot, lag, latency
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from govkpi import data as D  # noqa: E402
from govkpi import experiments as E  # noqa: E402

RES = ROOT / "results"
STAGES = ("data", "clean", "detection", "mix", "diagnosis", "costs", "proofs", "spot", "lag", "latency")


def dump(obj, name):
    p = RES / name
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False, float_format="%.6g")
    else:
        p.write_text(json.dumps(obj, indent=2, default=float) + "\n")
    print(f"  wrote {p.relative_to(ROOT)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(STAGES))
    ap.add_argument("--raw", default=str(ROOT / D.DEFAULT_RAW))
    args = ap.parse_args()
    stages = args.only.split(",")
    RES.mkdir(exist_ok=True)
    np.random.seed(0)
    t0 = time.time()
    ctx = E.build_context(args.raw)
    prep = ctx.prep
    meta_p = Path(args.raw).with_suffix(".meta.json")

    if "data" in stages:
        df, u = prep.df, prep.units
        rows = []
        for ag, g in df.groupby("agency"):
            uu = u[u.agency == ag]
            nd = []
            for unit in uu.unit:
                nd.append(ctx.cal.units.loc[unit, "dup_x"])
            rows.append(dict(agency=ag, requests=len(g), units=len(uu),
                             targets=sum(1 for k in prep.targets if k[0] == ag and k[1] is not None),
                             sla_mean=uu.kpi.mean(), sla_sd=uu.kpi.std(ddof=1),
                             excl_pct=100 * (~g.in_scope).mean(), neardup_pct=100 * sum(nd) / len(g)))
        dump(pd.DataFrame(rows), "dataset_summary.csv")
        late_h2 = int(((df.month >= 7) & df.in_scope & np.isfinite(df.closed_h) & (df.dur_h > df["T"])).sum())
        dump(dict(n_downloaded=prep.n_raw, n_records=len(df), n_units=len(u),
                  n_units_h2=len(ctx.held_out), unit_median_n=float(u.n.median()),
                  unit_min_n=int(u.n.min()), unit_max_n=int(u.n.max()),
                  n_targets_type=sum(1 for k in prep.targets if k[1] is not None),
                  sla_mean=float(u.kpi.mean()), late_records_h2=late_h2,
                  retrieval=json.loads(meta_p.read_text()) if meta_p.exists() else None),
             "data_stats.json")
        tg = pd.DataFrame([dict(agency=a, complaint_type=c or "*agency default*", target_h=t)
                           for (a, c), t in sorted(prep.targets.items(), key=lambda x: (x[0][0], x[0][1] or ""))])
        dump(tg, "targets.csv")
        cal = ctx.cal
        dump(dict(stat_threshold=cal.stat_thr, b1_threshold=cal.b1_thr, b2_threshold=cal.b2_thr,
                  phi={f"{a}|{s}": v for (a, s), v in cal.phi.items()}), "calibration.json")

    if "clean" in stages:
        dump(E.run_clean(ctx), "clean_heldout.csv")

    if "detection" in stages:
        t = time.time()
        det = E.run_detection(ctx)
        det = det.sort_values(["scenario", "m", "seed", "unit"]).reset_index(drop=True)
        dump(det, "detection_trials.csv")
        print(f"  detection: {len(det)} trials in {time.time()-t:.0f}s", flush=True)

    if "mix" in stages:
        mix = E.run_mix(ctx).sort_values(["a", "b", "seed", "unit"]).reset_index(drop=True)
        dump(mix, "mix_trials.csv")

    if "diagnosis" in stages:
        u = ctx.cal.units
        train_units = sorted(u.index[u.month.isin((2, 3, 4, 5, 6))])
        tr = E.run_diag_trials(ctx, train_units).assign(split="train")
        te = E.run_diag_trials(ctx, ctx.held_out).assign(split="test")
        d = pd.concat([tr, te]).sort_values(["split", "scenario", "m", "seed", "unit"]).reset_index(drop=True)
        keep = ["split", "unit", "scenario", "m", "seed", "stat", "z_bunch", "z_excl", "z_dup",
                "z_max", "s_B1", "s_B2", "vol", "achieved_pp"]
        dump(d[keep], "diagnosis_trials.csv")

    if "costs" in stages:
        dump(E.capture_costs(ctx), "capture_costs.json")

    if "proofs" in stages:
        dump(E.proofs(ctx), "proofs.csv")

    if "spot" in stages:
        dump(E.spot_check(ctx), "spotcheck.csv")

    if "lag" in stages:
        lag, n_late = E.capture_lag(ctx)
        dump(lag, "capture_lag.csv")

    if "latency" in stages:
        dump(E.agent_latency(ctx), "agent_latency.csv")

    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
