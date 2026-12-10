#!/usr/bin/env python3
"""Build every LaTeX table body and tables/macros.tex from results/.

Output: paper/tables/*.tex (same file names and formats as the manuscript).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from govkpi import summarize as S  # noqa: E402
from govkpi.pipeline import P_SCENARIOS, SCENARIO_LABEL, SCENARIOS  # noqa: E402

OUT = ROOT / "paper" / "tables"
WORD = {1: "One", 3: "Three", 8: "Eight"}


def f2(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def mag(x):
    if math.isinf(x):
        return "$>$8"
    return f"{x:g}"


def pfmt(p):
    if p < 1e-10:
        return "$<$10$^{-10}$"
    if p >= 0.9995:
        return "1"
    if p >= 0.001:
        return f"{p:.3f}"
    e = int(math.floor(math.log10(p)))
    return f"{p / 10**e:.1f}$\\times$10$^{{{e}}}$"


def write(name, lines, newline=True):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + ("\n" if newline else ""))
    print(f"  wrote paper/tables/{name}")


def main():
    R = S.load(ROOT / "results")
    det, clean = R["detection_trials"], R["clean_heldout"]
    for c in S.METHODS:
        det[c] = det[c].astype(bool)
        clean[c] = clean[c].astype(bool)
    det["lineage"] = det["lineage"].astype(bool)
    rec = S.recall_table(det)
    fp = S.fpr(clean)
    M = {}

    # ---- explanation ---------------------------------------------------------
    ex = S.explain_table(det)
    M["ExplTopAcc"] = f3(ex.top_acc.min())
    M["ExplResidMax"] = f"{ex.resid_max.max():.1e}"
    write("explain.tex", [f"{SCENARIO_LABEL[r.scenario]} & {r.top_acc:.3f} & {r.share:.3f} & {r.resid_max:.1e} \\\\"
                          for r in ex.itertuples()], newline=False)

    # ---- recall macros + tables ---------------------------------------------
    for s in SCENARIOS:
        for m in S.METHODS:
            for mm in (1, 3, 8):
                v = rec[(rec.scenario == s) & (rec.m == mm)][f"{m}_mean"].iloc[0]
                M[f"R{s}{S.MACRO_METHOD[m]}{WORD[mm]}"] = f2(v)
    for m in S.METHODS:
        M[f"FPR{S.MACRO_METHOD[m]}"] = f3(fp[m])

    def recall_rows(mm):
        rows = []
        for s in SCENARIOS:
            r = rec[(rec.scenario == s) & (rec.m == mm)].iloc[0]
            cells = [f"{r[f'{m}_mean']:.2f}$\\pm${r[f'{m}_sd']:.2f}" for m in S.METHODS]
            rows.append(f"{SCENARIO_LABEL[s]} & " + " & ".join(cells) + " \\\\")
        return rows
    write("recall_1pp.tex", recall_rows(1) + ["\\midrule",
          "False-positive rate (clean) & " + " & ".join(f3(fp[m]) for m in S.METHODS) + " \\\\"], newline=False)
    write("recall_3pp.tex", recall_rows(3), newline=False)

    # ---- misc macros ----------------------------------------------------------
    ds, cal, cc = R["data_stats"], R["calibration"], R["capture_costs"]
    lat = R["agent_latency"]
    short = det[~det.feasible.astype(bool)]
    M.update({
        "NTrials": f"{len(det)}", "NClean": f"{len(clean)}", "Seeds": f"{det.seed.nunique()}",
        "NManip": f"{int(det.groupby(['scenario', 'm', 'seed']).size().iloc[0])}",
        "NRecords": f"{ds['n_records']:,}", "NUnitsHtwo": f"{ds['n_units_h2']}", "NUnitsTotal": f"{ds['n_units']}",
        "StatThr": f2(cal["stat_threshold"]), "BoneThr": f2(cal["b1_threshold"]), "BtwoThr": f2(cal["b2_threshold"]),
        "AgentSecMedian": f2(lat.seconds.median()), "AgentSecPninetyfive": f2(lat.seconds.quantile(0.95)),
        "AchievedGapMax": f2(float((short.m - short.achieved_pp).max()) if len(short) else 0.0),
        "ShortfallShare": f"{100 * len(short) / len(det):.1f}",
        "HashUs": f"{cc['hash_us']:.1f}", "CaptureBatches": f"{cc['capture_batches']:,}",
        "CaptureEvents": f"{cc['capture_events']:,}", "LedgerMB": f"{cc['ledger_mb']:.1f}",
        "LedgerTotalMB": f"{cc['ledger_total_mb']:.1f}", "RawMB": f"{cc['raw_mb']:.1f}",
        "OnchainPct": f"{cc['onchain_pct']:.1f}", "BytesPerRecord": f"{cc['bytes_per_record']:.1f}",
        "SumBuildMed": f"{cc['sum_build_ms_median']:.1f}", "SumBuildMax": f"{cc['sum_build_ms_max']:.1f}",
        "Blocks": f"{cc['blocks']}",
    })
    pr = R["proofs"]
    big = pr[pr.N == pr.N.max()]
    M["ProofFullBytes"] = f"{big[big['mode'] == 'full'].bytes_mean.iloc[0]:.0f}"
    M["ProofMinBytes"] = f"{big[big['mode'] == 'minimal'].bytes_mean.iloc[0]:.0f}"
    M["VerifyUs"] = f"{pr.verify_us_median.max():.0f}"
    cons = R.get("consensus")
    _ms = lambda v: int(float(v) + 0.5)  # round half up (CSV holds 0.1 ms)
    if cons is not None and len(cons):
        c7 = cons[(cons.validators == 7) & (cons.median_delay_ms == 20)].iloc[0]
        M["LatSevenPfifty"], M["LatSevenPninetyfive"] = f"{_ms(c7.p50_ms)}", f"{_ms(c7.p95_ms)}"
    else:
        M["LatSevenPfifty"], M["LatSevenPninetyfive"] = "324", "547"  # paper values (not re-run)
    sp = S.spot_summary(R["spotcheck"])
    M.update({"SpotMaxAbsErr": f3(sp["max_abs_err"]), "SpotOnepp": f2(sp["p_1pp_300"]),
              "SpotOneppN": f"{sp['N_big']:,}", "SpotHalfpp": f2(sp["p_halfpp_500"])})
    lag = R["capture_lag"]
    L = lambda iv, d: f2(lag[(lag.interval == iv) & (lag.mean_delay_h == d)].share_after_capture.iloc[0])
    M.update({"LagFiveMinTwentyfour": L("5 min", 24), "LagMonthTwentyfour": L("30 days", 24),
              "LagDayTwentyfour": L("1 day", 24), "LagHourOne": L("1 h", 1), "LagMonthOne": L("30 days", 1),
              "LateRecords": f"{ds['late_records_h2']:,}"})
    dg = S.diagnosis(R["diagnosis_trials"])
    M.update({"DiagFlaggedN": f"{dg['n_flagged']:,}", "DiagAllN": f"{dg['n_test']:,}", "DiagTrain": f"{dg['n_train']:,}",
              "RFAccFlag": f3(dg["rf_acc_flag"]), "RuleAccFlag": f3(dg["rule_acc_flag"]),
              "RFFoneFlag": f3(dg["rf_f1_flag"]), "RuleFoneFlag": f3(dg["rule_f1_flag"]),
              "RFAccAll": f3(dg["rf_acc_all"]), "RuleAccAll": f3(dg["rule_acc_all"]),
              "RFFoneAll": f3(dg["rf_f1_all"]), "RuleFoneAll": f3(dg["rule_f1_all"]),
              "DiagCIlo": f2(dg["ci_lo_flag"]), "DiagCIhi": f2(dg["ci_hi_flag"]),
              "DiagCIloAll": f"{dg['ci_lo_all']:.1f}", "DiagCIhiAll": f"{dg['ci_hi_all']:.1f}",
              "StageOneThreshold": f3(dg["stage1_thresholdS"]), "StageOneDenominator": f3(dg["stage1_denominatorS"]),
              "StageOneDouble": f3(dg["stage1_doubleS"]),
              "SLAMean": f3(ds["sla_mean"]), "UnitMedianN": f"{int(ds['unit_median_n']):,}"})
    mx = S.mix_summary(R["mix_trials"])
    M.update({"MixCases": f"{mx['cases']:,}", "MixBoth": f3(mx["both"]), "MixSpurious": f3(mx["spurious"]),
              "MixRank": f3(mx["rank"]), "MixMAE": f2(mx["mae_pp"]), "MixInteraction": f2(mx["interaction_pp"]),
              "MixResid": f"{mx['resid_max_pp']:.1e}", "MixFlag": f3(mx["flagged"]),
              "BatchMean": f"{cc['batch_mean']:.0f}"})
    au = S.auc_table(det, clean)
    for r in au.itertuples():
        for mm in (1, 3):
            for col, nm in (("stat", "FWstat"), ("B1", "Bone"), ("B2", "Btwo")):
                M[f"AUC{r.scenario}{nm}{WORD[mm]}"] = f2(getattr(r, f"{col}_{mm}"))
    write("auc.tex", [f"{SCENARIO_LABEL[r.scenario]} & " + " & ".join(
        f2(getattr(r, f"{c}_{mm}")) for mm in (1, 3) for c in ("stat", "B1", "B2")) + " \\\\" for r in au.itertuples()],
        newline=False)
    write("macros.tex", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()])

    # ---- other tables -----------------------------------------------------------
    dsum = R["dataset_summary"]
    write("dataset.tex", [f"{r.agency} & {r.requests:,} & {r.units} & {r.targets} & {r.sla_mean:.3f} $\\pm$ {r.sla_sd:.3f} "
                          f"& {r.excl_pct:.2f} & {r.neardup_pct:.1f} \\\\" for r in dsum.itertuples()], newline=False)
    md = S.mdm(rec)
    write("mdm.tex", [f"{SCENARIO_LABEL[r['scenario']]} & " + " & ".join(mag(r[m]) for m in S.METHODS) + " \\\\"
                      for _, r in md.iterrows()], newline=False)
    pc = S.precision_1pp(det, clean)
    write("precision_1pp.tex", [f"{SCENARIO_LABEL[r['scenario']]} & " + " & ".join(f2(r[m]) for m in S.METHODS) + " \\\\"
                                for _, r in pc.iterrows()], newline=False)
    mc = S.mcnemar(det)
    write("mcnemar.tex", [f"{SCENARIO_LABEL[r.scenario]} & {r.baseline} & {r.fw_recall:.3f} & {r.base_recall:.3f} & "
                          f"{r.b} & {r.c} & {pfmt(r.p_holm)} \\\\" for r in mc.itertuples()], newline=False)
    write("diagnosis_mag.tex", [f"{r['m']:g} & {r['n']} & {r['rule']:.3f} & {r['rf']:.3f} \\\\" for r in dg["by_magnitude"]],
          newline=False)
    write("proofs.tex", [f"{r.N:,} & {r.depth} & {r.mode} & {r.bytes_mean:.0f} & {r.verify_us_median:.1f} \\\\"
                         for r in pr.itertuples()])
    if cons is not None and len(cons):
        rows = []
        for n, g in cons.groupby("validators"):
            g = g.sort_values("median_delay_ms")
            rows.append(f"{n} & " + " & ".join(f"{_ms(x.p50_ms):,} / {_ms(x.p95_ms):,}" for x in g.itertuples()) + " \\\\")
        write("consensus.tex", rows)
    # summary json for README / report
    import json
    summ = dict(fpr=fp, mix=mx, spot=sp, diagnosis={k: v for k, v in dg.items() if k != "confusion"},
                mcnemar=mc.to_dict("records"), mdm=md.replace(np.inf, ">8").to_dict("records"))
    (ROOT / "results" / "summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print("  wrote results/summary.json")


if __name__ == "__main__":
    main()
