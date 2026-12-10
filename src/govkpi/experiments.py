"""Experiment drivers for Section 7/8. Each function returns plain tables;
scripts/run_experiments.py writes them to results/."""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as D
from .crypto import Committer, new_entity_key
from .evaluation import STATS, Calibration, benford_mad, calibrate, stat_counts
from .pipeline import (INJECTED_CLASS, P_SCENARIOS, S_SCENARIOS, SCENARIOS, Assurance,
                       Definition, Explainer, LeafCache, Records, UnitWorld, apply_injection,
                       inject, publish, targets_hash)

MAGNITUDES = (0.25, 0.5, 1, 2, 3, 5, 8)
SEEDS = 10
N_MANIP = 15
H2_MONTHS = tuple(range(7, 13))


@dataclass
class Ctx:
    prep: D.Prepared
    committer: Committer
    leaf: LeafCache
    active: Definition
    recs: dict            # unit -> clean Records
    worlds: dict          # unit -> clean UnitWorld
    cal: Calibration
    held_out: list
    T_of: object


CTX: Ctx | None = None


def make_T_of(targets):
    def T_of(v):
        t = targets.get((v[1], v[2]))
        return float(t if t is not None else targets[(v[1], None)])
    return T_of


def build_context(raw=D.DEFAULT_RAW, verbose=True) -> Ctx:
    t0 = time.time()
    prep = D.load(raw)
    if verbose:
        print(f"loaded {len(prep.df):,} records in {len(prep.units)} units ({time.time()-t0:.0f}s)", flush=True)
    committer = Committer(new_entity_key(), D.FIELDS)
    leaf = LeafCache(committer)
    active = Definition(targets_hash(prep.targets))
    T_of = make_T_of(prep.targets)
    recs, worlds, rows = {}, {}, []
    for unit, g in prep.df.groupby("unit", sort=True):
        r = Records.from_frame(g)
        recs[unit] = r
        w = UnitWorld(unit, g.agency.iloc[0], leaf)
        w.capture(r)
        worlds[unit] = w
        sc = stat_counts(r)
        rows.append(dict(unit=unit, agency=g.agency.iloc[0], borough=g.borough.iloc[0],
                         month=int(g.month.iloc[0]), n=len(r), kpi=r.kpi(), mad=benford_mad(r), **sc))
    tab = pd.DataFrame(rows).set_index("unit")
    cal = calibrate(tab)
    held = sorted(tab.index[tab.month.isin(H2_MONTHS)])
    if verbose:
        print(f"context ready ({time.time()-t0:.0f}s); stat thr {cal.stat_thr:.2f}, "
              f"B1 thr {cal.b1_thr:.2f}, B2 thr {cal.b2_thr:.2f}", flush=True)
    return Ctx(prep, committer, leaf, active, recs, worlds, cal, held, T_of)


# ---------------------------------------------------------------------------
# one trial
# ---------------------------------------------------------------------------
def evaluate_publication(ctx: Ctx, unit: str, world: UnitWorld, pub, committed_changed: bool,
                         explain: bool = True) -> dict:
    cal = ctx.cal
    f = Assurance(world, ctx.active, ctx.T_of).run(pub)
    if committed_changed:
        counts = stat_counts(world.committed(ctx.T_of))
    else:
        counts = cal.units.loc[unit, [f"{s}_{k}" for s in STATS for k in "xn"]].to_dict()
    z = cal.stat_scores(unit, counts)
    b1 = cal.b1_score(unit, pub.V)
    b2 = cal.b2_score(unit, benford_mad(pub.extract))
    ext = pub.extract
    ids = ext.ids
    b3 = (len(set(ids)) != len(ids)) or abs(ext.kpi(1.0) - pub.V) > 1e-12
    row = dict(lineage=f.lineage_flag, stat=z["max"] > cal.stat_thr,
               B1=bool(np.isfinite(b1) and b1 > cal.b1_thr), B2=cal.b2_flag(unit, b2), B3=bool(b3),
               z_bunch=z["bunch"], z_excl=z["excl"], z_dup=z["dup"], z_max=z["max"],
               s_B1=b1, s_B2=b2, V=pub.V, R0=f.R0, delta=f.delta,
               classes="+".join(f.classes), version_finding=f.version, mu_hat=f.mu_hat,
               vol=cal.volume_score(unit, len(world.lam)))
    row["full"] = row["lineage"] or row["stat"]
    if explain and f.classes:
        phi, resid = Explainer(world, ctx.T_of).shapley(pub, f)
        row["phi"] = ";".join(f"{k}={v:.6g}" for k, v in phi.items())
        row["top"] = max(phi, key=lambda k: phi[k])
        row["resid"] = resid
        tot = sum(abs(v) for v in phi.values())
        row["_phi"] = phi
        row["_tot"] = tot
    return row


def run_trial(ctx: Ctx, unit: str, scenario: str, m: float, rng) -> dict:
    clean = ctx.recs[unit]
    inj = inject(scenario, clean, m, rng, ctx.T_of)
    w, pub = apply_injection(ctx.worlds[unit], inj, ctx.active, ctx.T_of, clean)
    row = evaluate_publication(ctx, unit, w, pub, inj.committed is not None or inj.corrected is not None)
    row.update(unit=unit, scenario=scenario, m=m, k=inj.k, feasible=inj.feasible,
               clean_kpi=clean.kpi(), achieved_pp=100 * (pub.V - clean.kpi()), applied_mu=inj.applied_mu)
    if scenario in INJECTED_CLASS and "_phi" in row:
        inj_c = INJECTED_CLASS[scenario]
        row["share"] = abs(row["_phi"].get(inj_c, 0.0)) / row["_tot"] if row["_tot"] > 0 else math.nan
        row["top_correct"] = row["top"] == inj_c
    row.pop("_phi", None)
    row.pop("_tot", None)
    return row


def _det_job(args):
    scenario, mi, seed = args
    ctx = CTX
    m = MAGNITUDES[mi]
    si = SCENARIOS.index(scenario)
    rng = np.random.default_rng([seed, si, mi])
    units = list(rng.choice(ctx.held_out, size=N_MANIP, replace=False))
    out = []
    for ui, unit in enumerate(units):
        r = run_trial(ctx, unit, scenario, m, np.random.default_rng([seed, si, mi, ui, 7]))
        r["seed"] = seed
        out.append(r)
    return out


def _pool(n=None):
    import os
    n = n or int(os.environ.get("GOVKPI_WORKERS", min(8, mp.cpu_count())))
    return mp.get_context("fork").Pool(n)


def run_detection(ctx: Ctx, seeds=SEEDS) -> pd.DataFrame:
    global CTX
    CTX = ctx
    jobs = [(s, mi, seed) for s in SCENARIOS for mi in range(len(MAGNITUDES)) for seed in range(seeds)]
    rows = []
    with _pool() as pool:
        for i, res in enumerate(pool.imap_unordered(_det_job, jobs, chunksize=2)):
            rows += res
            if (i + 1) % 70 == 0:
                print(f"  detection jobs {i+1}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows)


def run_clean(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for unit in ctx.held_out:
        w = ctx.worlds[unit].copy()
        pub = publish(w, ctx.recs[unit], ctx.active, 1.0)
        r = evaluate_publication(ctx, unit, w, pub, False)
        r["unit"] = unit
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# compound alterations (RQ3)
# ---------------------------------------------------------------------------
MIX_TYPES = ("cherryP", "doubleP", "driftP", "thresholdP", "denominatorP")


def _compose(ctx, unit, a, b, rng_a, rng_b):
    """Apply a (1 pp) then b (3 pp) on the entity view; returns publication + world."""
    clean = ctx.recs[unit]
    T_of = ctx.T_of
    ia = inject(a, clean, 1.0, rng_a, T_of)
    base = ia.ops
    mu = ia.applied_mu
    # b is sized on the state after a (its own +3 pp)
    ib = inject(b, base, 3.0, rng_b, T_of)
    if b == "driftP":
        mu = ib.applied_mu if mu == 1.0 else mu * ib.applied_mu
    elif a == "driftP":
        mu = ia.applied_mu
    w = ctx.worlds[unit].copy()
    pub = publish(w, ib.ops, ctx.active, mu)
    return w, pub


def _mix_job(args):
    a, b, seed = args
    ctx = CTX
    ia_, ib_ = MIX_TYPES.index(a), MIX_TYPES.index(b)
    rng = np.random.default_rng([seed, ia_, ib_, 99])
    units = list(rng.choice(ctx.held_out, size=10, replace=False))
    out = []
    for ui, unit in enumerate(units):
        sa, sb = [seed, ia_, ib_, ui, 1], [seed, ia_, ib_, ui, 2]
        w, pub = _compose(ctx, unit, a, b, np.random.default_rng(sa), np.random.default_rng(sb))
        f = Assurance(w, ctx.active, ctx.T_of).run(pub)
        phi, resid = Explainer(w, ctx.T_of).shapley(pub, f) if f.classes else ({}, math.nan)
        # isolated effect of a class: the inflation that remains when only that
        # class is left uncorrected, iso_c = v(C minus {c}) - v(C)
        ex = Explainer(w, ctx.T_of)
        C = frozenset(f.classes)
        vC = ex.value(pub, f, C) if f.classes else pub.V
        iso = {c: ex.value(pub, f, C - {c}) - vC for c in f.classes}
        v0 = ex.value(pub, f, frozenset()) if f.classes else pub.V
        ca, cb = INJECTED_CLASS[a], INJECTED_CLASS[b]
        found = set(f.classes)
        out.append(dict(a=a, b=b, seed=seed, unit=unit, flagged=f.lineage_flag,
                        both=ca in found and cb in found, spurious=len(found - {ca, cb}) > 0,
                        rank_ok=phi.get(cb, -1e9) > phi.get(ca, -1e9),
                        mae=(abs(phi.get(ca, 0) - iso.get(ca, 0)) + abs(phi.get(cb, 0) - iso.get(cb, 0))) / 2,
                        interaction=abs((v0 - vC) - iso.get(ca, 0) - iso.get(cb, 0)),
                        resid=resid,
                        delta=f.delta, phi=";".join(f"{k}={v:.6g}" for k, v in phi.items())))
    return out


def run_mix(ctx: Ctx, seeds=5) -> pd.DataFrame:
    global CTX
    CTX = ctx
    jobs = [(a, b, s) for a in MIX_TYPES for b in MIX_TYPES if a != b for s in range(seeds)]
    rows = []
    with _pool() as pool:
        for res in pool.imap_unordered(_mix_job, jobs):
            rows += res
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# diagnosis (RQ3, at-source)
# ---------------------------------------------------------------------------
DIAG_MAGS = (0.5, 1, 2, 3, 5)


def _diag_job(args):
    unit, seed = args
    ctx = CTX
    out = []
    for si, s in enumerate(S_SCENARIOS):
        for mi, m in enumerate(DIAG_MAGS):
            rng = np.random.default_rng([seed, si, mi, int(D.H_unit(unit)), 5])
            r = run_trial(ctx, unit, s, m, rng)
            r.update(seed=seed)
            out.append(r)
    return out


def run_diag_trials(ctx: Ctx, units, seeds=2) -> pd.DataFrame:
    global CTX
    CTX = ctx
    jobs = [(u, s) for u in units for s in range(seeds)]
    rows = []
    with _pool() as pool:
        for res in pool.imap_unordered(_diag_job, jobs, chunksize=4):
            rows += res
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RQ4: capture costs, ledger bytes, sum trees
# ---------------------------------------------------------------------------
def capture_costs(ctx: Ctx) -> dict:
    from .crypto import SumTree, merkle_root
    from .ledger import Ledger

    df = ctx.prep.df
    com = ctx.committer
    vals_final = list(df[list(D.FIELDS)].itertuples(index=False, name=None))
    created_h = df.created_h.to_numpy()
    closed_h = df.closed_h.to_numpy()
    agency = df.agency.to_numpy()
    # creation states and closure states
    events = []
    for i, v in enumerate(vals_final):
        v0 = list(v)
        v0[6], v0[8], v0[9] = "Open", "", ""
        events.append((agency[i], int(math.floor(created_h[i])), tuple(v0)))
        if np.isfinite(closed_h[i]):
            events.append((agency[i], int(math.floor(max(created_h[i], closed_h[i]))), v))
    t0 = time.perf_counter()
    leaves = [com.leaf(v[0], v) for _, _, v in events]
    t_hash = time.perf_counter() - t0
    batches: dict = {}
    for (ag, hr, _), l in zip(events, leaves):
        batches.setdefault((hr, ag), []).append(l)
    L = Ledger(block_size=200)
    L.submit({"type": "DEF_REGISTER", "def": ctx.active.hash(), "ver": 1,
              "submitter": "central-performance-unit", "ts": "2023-01-01T00:00:00"})
    for (hr, ag) in sorted(batches):
        ls = batches[(hr, ag)]
        # typed transaction: batch root, leaf count, agency, capture hour, submission time
        L.submit({"type": "CAPTURE_BATCH", "agency": ag, "hour": D.fmt_ts(float(hr))[:19],
                  "n": len(ls), "root": merkle_root(ls).hex(), "ts": D.fmt_ts(float(hr + 1))[:19]})
    L.cut()
    n_capture_blocks = len(L.blocks)
    cap_bytes = L.tx_bytes("CAPTURE_BATCH")
    # publications (one per unit) with Merkle-sum roots; time the sum-tree build
    build_ms = []
    for unit, recs in ctx.recs.items():
        ins = recs.in_scope().astype(int)
        comp = recs.compliant().astype(int)
        ls = [ctx.leaf(v) for v in recs.vals]
        t1 = time.perf_counter()
        tree = SumTree.build(ls, ins, comp)
        build_ms.append(1000 * (time.perf_counter() - t1))
        h, N, c = tree.root
        L.submit({"type": "PUBLISH", "unit": unit, "ver": 1, "V": round(c / N, 6), "N": N, "c": c,
                  "h_d": ctx.active.hash(), "rho": h.hex(), "submitter": f"entity:{recs.vals[0][1]}"})
    L.cut()
    assert L.verify_chain()
    n_rec = len(df)
    return dict(
        n_records=n_rec, capture_events=len(events), hash_us=1e6 * t_hash / len(events),
        capture_batches=len(batches), blocks=n_capture_blocks, batch_mean=len(events) / len(batches),
        ledger_capture_bytes=cap_bytes, ledger_total_bytes=L.total_bytes(),
        ledger_mb=cap_bytes / 1e6, ledger_total_mb=L.total_bytes() / 1e6,
        bytes_per_record=cap_bytes / n_rec, raw_mb=ctx.prep.raw_bytes / 1e6,
        onchain_pct=100 * cap_bytes / ctx.prep.raw_bytes,
        sum_build_ms_median=float(np.median(build_ms)), sum_build_ms_max=float(np.max(build_ms)),
        tx_bytes_mean=cap_bytes / len(batches),
    )


# ---------------------------------------------------------------------------
# RQ4: proofs and spot checks
# ---------------------------------------------------------------------------
def _labeller(ctx, agency):
    T_of = ctx.T_of

    def label(vals):
        from .pipeline import _parse_h
        st = vals["status"]
        c = _parse_h(vals["created_date"])
        d = _parse_h(vals["closed_date"])
        if st == "Unspecified" or (np.isfinite(d) and d < c):
            return 0, 0
        T = T_of(("", agency, vals["complaint_type"]))
        return 1, int(np.isfinite(d) and (d - c) <= T)
    return label


def proof_units(ctx: Ctx) -> list:
    sizes = sorted((len(r), u) for u, r in ctx.recs.items())
    return [sizes[0][1], sizes[len(sizes) // 2][1], sizes[-1][1]]


def proofs(ctx: Ctx, n_leaves=300, seed=0) -> pd.DataFrame:
    from .crypto import SumTree, make_opening, verify_opening
    rows = []
    reveal_min = [D.FIELDS.index(f) for f in D.REVEAL_FIELDS]
    for unit in proof_units(ctx):
        recs = ctx.recs[unit]
        ins = recs.in_scope().astype(int)
        comp = recs.compliant().astype(int)
        ls = [ctx.leaf(v) for v in recs.vals]
        tree = SumTree.build(ls, ins, comp)
        label = _labeller(ctx, recs.vals[0][1])
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(recs), size=min(n_leaves, len(recs)), replace=False)
        for mode, reveal in (("full", list(range(len(D.FIELDS)))), ("minimal", reveal_min)):
            sizes, us = [], []
            for i in idx:
                op = make_opening(ctx.committer, recs.vals[i][0], recs.vals[i], reveal,
                                  ins[i], comp[i], tree.path(int(i)))
                sizes.append(op.size_bytes())
                t0 = time.perf_counter()
                ok = verify_opening(op, D.FIELDS, tree.root, label)
                us.append(1e6 * (time.perf_counter() - t0))
                assert ok
            rows.append(dict(unit=unit, N=len(recs), depth=tree.depth, mode=mode,
                             bytes_mean=float(np.mean(sizes)), verify_us_median=float(np.median(us))))
    return pd.DataFrame(rows)


SPOT_S = (10, 30, 50, 100, 200, 300, 500)
SPOT_RATES = (0.25, 0.5, 1, 2)


def _spot_job(args):
    unit, rate, s, reps = args
    from .crypto import SumTree, make_opening, verify_opening
    from math import comb
    ctx = CTX
    recs = ctx.recs[unit]
    N = len(recs)
    ins = recs.in_scope().astype(int)
    comp = recs.compliant().astype(int)
    rng = np.random.default_rng([D.H_unit(unit), int(rate * 100), s])
    cand = np.flatnonzero((ins == 1) & (comp == 0))
    k = int(round(rate / 100 * N))
    false = rng.choice(cand, size=min(k, len(cand)), replace=False)
    lab = comp.copy()
    lab[false] = 1
    ls = [ctx.leaf(v) for v in recs.vals]
    tree = SumTree.build(ls, ins, lab)
    label = _labeller(ctx, recs.vals[0][1])
    reveal = [D.FIELDS.index(f) for f in D.REVEAL_FIELDS]
    det = 0
    for _ in range(reps):
        sample = rng.choice(N, size=s, replace=False)
        for i in sample:
            op = make_opening(ctx.committer, recs.vals[i][0], recs.vals[i], reveal,
                              ins[i], lab[i], tree.path(int(i)))
            if not verify_opening(op, D.FIELDS, tree.root, label):
                det += 1
                break
    kk = len(false)
    theory = 1 - comb(N - kk, s) / comb(N, s)
    return dict(unit=unit, N=N, rate_pp=rate, s=s, k=kk, reps=reps, empirical=det / reps, theory=theory)


def spot_check(ctx: Ctx, reps=400) -> pd.DataFrame:
    global CTX
    CTX = ctx
    pu = proof_units(ctx)
    units = [pu[2], pu[1]]
    jobs = [(u, r, s, reps) for u in units for r in SPOT_RATES for s in SPOT_S]
    with _pool() as pool:
        rows = pool.map(_spot_job, jobs)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# capture interval vs edit delay
# ---------------------------------------------------------------------------
LAG_INTERVALS_H = {"5 min": 5 / 60, "1 h": 1.0, "1 day": 24.0, "1 week": 168.0, "30 days": 720.0}
LAG_DELAYS_H = (1, 6, 24, 72)


def capture_lag(ctx: Ctx, seeds=10) -> tuple[pd.DataFrame, int]:
    df = ctx.prep.df
    # late (in-scope, closed after target) requests of the held-out months
    late = df[(df.month >= 7) & df.in_scope & np.isfinite(df.closed_h) & (df.dur_h > df["T"])]
    closed = late.closed_h.to_numpy()
    rows = []
    for name, I in LAG_INTERVALS_H.items():
        cap = np.ceil(closed / I) * I
        for mdel in LAG_DELAYS_H:
            vals = []
            for s in range(seeds):
                rng = np.random.default_rng([s, int(I * 60), mdel])
                edit = closed + rng.exponential(mdel, size=len(closed))
                vals.append(float(np.mean(edit > cap)))
            rows.append(dict(interval=name, interval_h=I, mean_delay_h=mdel, share_after_capture=np.mean(vals)))
    return pd.DataFrame(rows), len(late)


# ---------------------------------------------------------------------------
# agent latency (no leaf memo: every manifest leaf is recomputed)
# ---------------------------------------------------------------------------
def agent_latency(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for unit in ctx.held_out:
        fresh = LeafCache(ctx.committer)
        w = ctx.worlds[unit].copy()
        w.leaf = fresh
        pub = publish(w, ctx.recs[unit], ctx.active, 1.0)
        t0 = time.perf_counter()
        f = Assurance(w, ctx.active, ctx.T_of).run(pub)
        counts = stat_counts(w.committed(ctx.T_of))
        ctx.cal.stat_scores(unit, counts)
        if f.classes:
            Explainer(w, ctx.T_of).shapley(pub, f)
        rows.append(dict(unit=unit, n=len(ctx.recs[unit]), seconds=time.perf_counter() - t0))
    return pd.DataFrame(rows)
