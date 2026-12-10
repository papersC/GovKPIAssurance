#!/usr/bin/env python3
"""Build every data figure from results/.

* paper/figures/fig_{recall,spot,diag,lag}.tex : TikZ bodies used by sa_*.tex
* paper/figures/tikz_{recall,spot,diag,lag}.pdf: compiled standalone figures
  (needs pdflatex; the manuscript includes these PDFs)
* paper/figures/{recall_vs_magnitude,spotcheck,diagnosis_confusion,
  commit_lag,agent_latency}.pdf : matplotlib versions of the same data
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from govkpi import summarize as S  # noqa: E402
from govkpi.pipeline import SCENARIOS  # noqa: E402

FIG = ROOT / "paper" / "figures"


def r2(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ---------------------------------------------------------------------------
# Figure: detection rate vs inflation (fig_recall.tex)
# ---------------------------------------------------------------------------
PANEL_TITLES = {
    "cherryP": "Selective\\\\omission (P)", "doubleP": "Double counting\\\\(P)", "driftP": "Definition drift\\\\(P)",
    "restateP": "Late restatement\\\\(P)", "thresholdP": "Threshold shifting\\\\(P)",
    "denominatorP": "Denominator\\\\adjustment (P)", "thresholdS": "Threshold\\\\shifting (S)",
    "denominatorS": "Denominator\\\\adjustment (S)", "doubleS": "Double\\\\counting (S)",
    "correctionctrl": "Disclosed\\\\correction",
}
SERIES = [("B3", "cP", "pentagon*", ""), ("B2", "cG", "diamond*", ""), ("B1", "cR", "triangle*", ""),
          ("full", "cB", "*", ""), ("stat", "cS", "square*", ",densely dashed,mark options={solid,fill=white}")]
BANDS = [("B2", "cG"), ("B1", "cR"), ("full", "cB")]
RECALL_TRAILER = r"""\node[font=\footnotesize,rotate=90] at (-0.75,0.95) {Detection rate};
\node[font=\footnotesize,rotate=90] at (-0.75,-2) {Detection rate};
\node[font=\footnotesize] at (6.34,-3.57) {Injected KPI inflation (pp)};
\draw[cB,line width=0.8pt,mark=*,mark size=1.1pt] plot coordinates {(0.4,3.35) (1,3.35)};
\node[font=\scriptsize,anchor=west] at (1.08,3.35) {Framework (full)};
\draw[cS,line width=0.8pt,mark=square*,mark size=1.1pt,densely dashed,mark options={solid,fill=white}] plot coordinates {(3.9,3.35) (4.5,3.35)};
\node[font=\scriptsize,anchor=west] at (4.58,3.35) {Framework (statistical agents)};
\draw[cR,line width=0.8pt,mark=triangle*,mark size=1.1pt] plot coordinates {(9.15,3.35) (9.75,3.35)};
\node[font=\scriptsize,anchor=west] at (9.83,3.35) {B1 analytical review};
\draw[cG,line width=0.8pt,mark=diamond*,mark size=1.1pt] plot coordinates {(0.4,2.99) (1,2.99)};
\node[font=\scriptsize,anchor=west] at (1.08,2.99) {B2 Benford test};
\draw[cP,line width=0.8pt,mark=pentagon*,mark size=1.1pt] plot coordinates {(3.9,2.99) (4.5,2.99)};
\node[font=\scriptsize,anchor=west] at (4.58,2.99) {B3 recompute without lineage};
\end{tikzpicture}"""


def fig_recall(rec: pd.DataFrame) -> str:
    L = ["\\begin{tikzpicture}[line join=round]"]
    W, Hh, DX = 2.2, 1.9, 2.62
    lm = np.log(np.array(S.MAGS))
    for k, s in enumerate(SCENARIOS):
        row, col = divmod(k, 5)
        x0 = col * DX
        y0 = 0.0 if row == 0 else -2.95
        y1 = y0 + Hh
        X = lambda m: x0 + 0.13 + (np.log(m) - lm[0]) / (lm[-1] - lm[0]) * 1.97
        Y = lambda v: y0 + 0.07 + float(np.clip(v, 0, 1)) * 1.73
        xs = [X(m) for m in S.MAGS]
        for m in (0.25, 1, 3, 8):
            L.append(f"\\draw[gray!20,line width=0.3pt] ({r2(X(m))},{r2(y0)}) -- ({r2(X(m))},{r2(y1)});")
        for v in (0, 0.5, 1):
            L.append(f"\\draw[gray!20,line width=0.3pt] ({r2(x0)},{r2(Y(v))}) -- ({r2(x0 + W)},{r2(Y(v))});")
        L.append(f"\\draw[gray!70,line width=0.4pt] ({r2(x0)},{r2(y0)}) rectangle ({r2(x0 + W)},{r2(y1)});")
        if row == 1:
            for m, lab in ((0.25, "0.25"), (1, "1"), (3, "3"), (8, "8")):
                L.append(f"\\draw[gray!70] ({r2(X(m))},{r2(y0)}) -- ++(0,-0.06) node[below,font=\\scriptsize,text=black,inner sep=1.5pt] {{{lab}}};")
        if col == 0:
            for v, lab in ((0, "0"), (0.5, "0.5"), (1, "1")):
                L.append(f"\\draw[gray!70] ({r2(x0)},{r2(Y(v))}) -- ++(-0.06,0) node[left,font=\\scriptsize,text=black,inner sep=1.5pt] {{{lab}}};")
        L.append(f"\\node[font=\\scriptsize,align=center,anchor=south,inner sep=1pt] at ({r2(x0 + 1.1)},{r2(y1 + 0.03)}) {{{PANEL_TITLES[s]}}};")
        L.append("\\begin{scope}")
        sub = rec[rec.scenario == s].sort_values("m")
        for meth, colr in BANDS:
            mu, sd = sub[f"{meth}_mean"].to_numpy(), sub[f"{meth}_sd"].fillna(0).to_numpy()
            if np.max(sd) <= 0:
                continue
            up = [f"({r2(x)},{r2(Y(a + b))})" for x, a, b in zip(xs, mu, sd)]
            lo = [f"({r2(x)},{r2(Y(a - b))})" for x, a, b in zip(xs, mu, sd)][::-1]
            L.append(f"\\fill[{colr},opacity=0.15] " + " -- ".join(up + lo) + " -- cycle;")
        for meth, colr, mark, extra in SERIES:
            pts = " ".join(f"({r2(x)},{r2(Y(v))})" for x, v in zip(xs, sub[f"{meth}_mean"]))
            L.append(f"\\draw[{colr},line width=0.8pt,mark={mark},mark size=1.1pt{extra}] plot coordinates {{{pts}}};")
        L.append("\\end{scope}")
    return "\n".join(L) + "\n" + RECALL_TRAILER + "\n"


# ---------------------------------------------------------------------------
# Figure: spot checks (fig_spot.tex)
# ---------------------------------------------------------------------------
SPOT_TRAILER = r"""\node[font=\footnotesize,rotate=90] at (-0.75,1.5) {P(detect incorrect labels)};
\draw[cS,line width=0.8pt,mark=square*,mark size=1.3pt] plot coordinates {(1.2,4.2) (1.8,4.2)};
\node[font=\scriptsize,anchor=west] at (1.88,4.2) {0.25 pp incorrect};
\draw[cR,line width=0.8pt,mark=triangle*,mark size=1.3pt] plot coordinates {(4.6,4.2) (5.2,4.2)};
\node[font=\scriptsize,anchor=west] at (5.28,4.2) {0.5 pp incorrect};
\draw[cG,line width=0.8pt,mark=diamond*,mark size=1.3pt] plot coordinates {(8,4.2) (8.6,4.2)};
\node[font=\scriptsize,anchor=west] at (8.68,4.2) {1 pp incorrect};
\draw[cP,line width=0.8pt,mark=pentagon*,mark size=1.3pt] plot coordinates {(1.2,3.84) (1.8,3.84)};
\node[font=\scriptsize,anchor=west] at (1.88,3.84) {2 pp incorrect};
\draw[gray,line width=0.8pt] plot coordinates {(4.6,3.84) (5.2,3.84)};
\node[font=\scriptsize,anchor=west] at (5.28,3.84) {Empirical};
\draw[gray,line width=0.8pt,densely dotted,line width=1pt] plot coordinates {(8,3.84) (8.6,3.84)};
\node[font=\scriptsize,anchor=west] at (8.68,3.84) {Hypergeometric theory};
\end{tikzpicture}"""
SPOT_STYLE = {0.25: ("cS", "square*"), 0.5: ("cR", "triangle*"), 1: ("cG", "diamond*"), 2: ("cP", "pentagon*")}


def fig_spot(spot: pd.DataFrame) -> str:
    L = ["\\begin{tikzpicture}[line join=round]"]
    Ns = sorted(spot.N.unique(), reverse=True)
    svals = sorted(spot.s.unique())
    ls = np.log(np.array(svals, float))
    for p, N in enumerate(Ns):
        x0 = p * 5.92
        X = lambda s: x0 + 0.28 + (np.log(s) - ls[0]) / (ls[-1] - ls[0]) * 4.95
        Y = lambda v: 0.08 + float(np.clip(v, 0, 1)) * 2.81
        for s in (10, 30, 100, 300):
            L.append(f"\\draw[gray!20,line width=0.3pt] ({r2(X(s))},0) -- ({r2(X(s))},3);")
        for v in (0, 0.5, 1):
            L.append(f"\\draw[gray!20,line width=0.3pt] ({r2(x0)},{r2(Y(v))}) -- ({r2(x0 + 5.5)},{r2(Y(v))});")
        L.append(f"\\draw[gray!70,line width=0.4pt] ({r2(x0)},0) rectangle ({r2(x0 + 5.5)},3);")
        for s in (10, 30, 100, 300):
            L.append(f"\\draw[gray!70] ({r2(X(s))},0) -- ++(0,-0.06) node[below,font=\\scriptsize,text=black,inner sep=1.5pt] {{{s}}};")
        if p == 0:
            for v, lab in ((0, "0"), (0.5, "0.5"), (1, "1")):
                L.append(f"\\draw[gray!70] (0,{r2(Y(v))}) -- ++(-0.06,0) node[left,font=\\scriptsize,text=black,inner sep=1.5pt] {{{lab}}};")
        Ntex = f"{N:,}".replace(",", "{,}")
        L.append(f"\\node[font=\\footnotesize,anchor=south] at ({r2(x0 + 2.75)},3.05) {{Unit with $N={Ntex}$ records}};")
        L.append(f"\\node[font=\\footnotesize] at ({r2(x0 + 2.75)},-0.62) {{Spot-check sample size $s$}};")
        for rate, (colr, mark) in SPOT_STYLE.items():
            sub = spot[(spot.N == N) & (spot.rate_pp == rate)].sort_values("s")
            th = " ".join(f"({r2(X(s))},{r2(Y(v))})" for s, v in zip(sub.s, sub.theory))
            em = " ".join(f"({r2(X(s))},{r2(Y(v))})" for s, v in zip(sub.s, sub.empirical))
            L.append(f"\\draw[{colr},densely dotted,line width=1pt] plot coordinates {{{th}}};")
            L.append(f"\\draw[{colr},line width=0.8pt,mark={mark},mark size=1.3pt] plot coordinates {{{em}}};")
    return "\n".join(L) + "\n" + SPOT_TRAILER + "\n"


# ---------------------------------------------------------------------------
# Heat maps: diagnosis confusion (fig_diag.tex) and capture lag (fig_lag.tex)
# ---------------------------------------------------------------------------
def _cells(x0, mat, h):
    nr = len(mat)
    items = []
    for i, row in enumerate(mat):
        r = nr - 1 - i
        for c, v in enumerate(row):
            items.append(f"{c}/{r}/{v:.2f}")
    return (f"\\foreach \\c/\\r/\\v in {{{','.join(items)}}}{{\\pgfmathtruncatemacro\\p{{100*\\v}}\\pgfmathsetmacro\\tc{{\\v>0.6?\"white\":\"black\"}}\n"
            f"\\fill[hm!\\p!white] ({r2(x0)}+\\c*1.6,\\r*{h}) rectangle +(1.6,{h}); \\node[font=\\footnotesize,text=\\tc] at ({r2(x0)}+\\c*1.6+0.8,\\r*{h}+{h / 2:g}) {{\\v}};}}")


def fig_diag(conf: dict) -> str:
    L = ["\\begin{tikzpicture}", _cells(0, conf["rule"], 0.8)]
    L += [r"\node[font=\scriptsize,align=center,anchor=north] at (0.8,-0.05) {Threshold};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (2.4,-0.05) {Denominator};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (4.0,-0.05) {Double};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,2.0) {Threshold\\shifting};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,1.2) {Denominator\\adjustment};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,0.4) {Double\\counting};",
          r"\node[font=\footnotesize,anchor=base] at (2.4,2.52) {Rule-based (argmax $z$)};",
          _cells(5.3, conf["rf"], 0.8),
          r"\node[font=\scriptsize,align=center,anchor=north] at (6.1,-0.05) {Threshold};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (7.7,-0.05) {Denominator};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (9.3,-0.05) {Double};",
          r"\node[font=\footnotesize,anchor=base] at (7.7,2.52) {Random forest};",
          r"\node[font=\footnotesize,rotate=90,anchor=south] at (-1.95,1.2) {True type};",
          r"\node[font=\footnotesize] at (2.4,-0.62) {Predicted type};",
          r"\node[font=\footnotesize] at (7.7,-0.62) {Predicted type};",
          r"\shade[bottom color=white,top color=hm] (10.3,0) rectangle (10.48,2.4);",
          r"\node[font=\scriptsize,anchor=west] at (10.5,0.0) {0};",
          r"\node[font=\scriptsize,anchor=west] at (10.5,1.2) {0.5};",
          r"\node[font=\scriptsize,anchor=west] at (10.5,2.4) {1};",
          r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


def fig_lag(lag: pd.DataFrame) -> str:
    order = ["5 min", "1 h", "1 day", "1 week", "30 days"]
    mat = [[float(lag[(lag.interval == iv) & (lag.mean_delay_h == d)].share_after_capture.iloc[0])
            for d in (1, 6, 24, 72)] for iv in order]
    L = ["\\begin{tikzpicture}", _cells(0, mat, 0.6)]
    L += [r"\node[font=\scriptsize,align=center,anchor=north] at (0.8,-0.05) {1 h};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (2.4,-0.05) {6 h};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (4.0,-0.05) {24 h};",
          r"\node[font=\scriptsize,align=center,anchor=north] at (5.6,-0.05) {72 h};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,2.7) {5 min};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,2.1) {1 h};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,1.5) {1 day};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,0.9) {1 week};",
          r"\node[font=\scriptsize,align=right,anchor=east] at (-0.05,0.3) {30 days};",
          r"\node[font=\footnotesize] at (3.2,-0.72) {Mean delay of post-closure edit};",
          r"\node[font=\footnotesize,rotate=90,anchor=south] at (-1.3,1.5) {Capture interval $I$};",
          r"\shade[bottom color=white,top color=hm] (6.6,0) rectangle (6.78,3.0);",
          r"\node[font=\scriptsize,anchor=west] at (6.8,0.0) {0};",
          r"\node[font=\scriptsize,anchor=west] at (6.8,1.5) {0.5};",
          r"\node[font=\scriptsize,anchor=west] at (6.8,3.0) {1};",
          r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# matplotlib versions
# ---------------------------------------------------------------------------
def mpl_figures(rec, spot, conf, lag, lat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    cols = {"full": "k", "stat": "#0072B2", "B1": "#D55E00", "B2": "#009E73", "B3": "#CC79A7"}
    names = {"full": "Framework (full)", "stat": "Framework (statistical agents)", "B1": "B1 analytical review",
             "B2": "B2 Benford test", "B3": "B3 recompute without lineage"}
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.4), sharex=True, sharey=True)
    for ax, s in zip(axs.flat, SCENARIOS):
        sub = rec[rec.scenario == s].sort_values("m")
        for m in ("full", "stat", "B1", "B2", "B3"):
            ax.errorbar(sub.m, sub[f"{m}_mean"], yerr=sub[f"{m}_sd"], color=cols[m], marker="o", ms=2, lw=0.8,
                        capsize=1.5, label=names[m], ls="--" if m == "stat" else "-")
        ax.set_xscale("log")
        ax.set_xticks([0.25, 1, 3, 8], ["0.25", "1", "3", "8"])
        ax.set_title(PANEL_TITLES[s].replace("\\\\", " "), fontsize=6)
        ax.set_ylim(-0.05, 1.05)
    axs[0, 0].legend(fontsize=5, loc="center left")
    fig.supxlabel("Injected KPI inflation (pp)")
    fig.supylabel("Detection rate")
    fig.tight_layout()
    fig.savefig(FIG / "recall_vs_magnitude.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, N in zip(axs, sorted(spot.N.unique(), reverse=True)):
        for rate, c in zip((0.25, 0.5, 1, 2), ("#0072B2", "#D55E00", "#009E73", "#CC79A7")):
            sub = spot[(spot.N == N) & (spot.rate_pp == rate)].sort_values("s")
            k = int(sub.k.iloc[0])
            ax.plot(sub.s, sub.empirical, marker="s", ms=2.5, color=c, lw=0.8, label=f"{rate:g} pp (k={k})")
            ax.plot(sub.s, sub.theory, ls=":", color=c, lw=1)
        ax.set_xscale("log")
        ax.set_title(f"Unit with N={N:,} records")
        ax.set_xlabel("Spot-check sample size")
        ax.legend(fontsize=5)
    axs[0].set_ylabel("P(detect incorrect labels)")
    fig.tight_layout()
    fig.savefig(FIG / "spotcheck.pdf")
    plt.close(fig)

    labs = ["Threshold", "Denominator", "Double"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, key, title in zip(axs, ("rule", "rf"), ("Rule-based (argmax z)", "Random forest diagnosis")):
        m = np.array(conf[key])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), labs)
        ax.set_yticks(range(3), labs)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(FIG / "diagnosis_confusion.pdf")
    plt.close(fig)

    order = ["5 min", "1 h", "1 day", "1 week", "30 days"]
    m = np.array([[float(lag[(lag.interval == iv) & (lag.mean_delay_h == d)].share_after_capture.iloc[0])
                   for d in (1, 6, 24, 72)] for iv in order])
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    im = ax.imshow(m, cmap="Greys", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), ["1 h", "6 h", "24 h", "72 h"])
    ax.set_yticks(range(5), order)
    ax.set_xlabel("Mean delay of post-closure edit")
    ax.set_ylabel("Capture interval")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIG / "commit_lag.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.scatter(lat.n, lat.seconds, s=4, color="k", alpha=0.6)
    ax.set_xlabel("Records in reporting unit")
    ax.set_ylabel("Agent pipeline time (s)")
    fig.tight_layout()
    fig.savefig(FIG / "agent_latency.pdf")
    plt.close(fig)


def compile_tikz(paper_dir: Path):
    """Compile sa_<name>.tex -> tikz_<name>.pdf from the paper root (needs pdflatex)."""
    if shutil.which("pdflatex") is None:
        print("  pdflatex not found: skipped tikz_*.pdf (fig_*.tex were written)")
        return
    for name in ("recall", "spot", "diag", "lag"):
        sa = paper_dir / "figures" / f"sa_{name}.tex"
        if not sa.exists():
            continue
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname=tikz_{name}",
                        f"-output-directory=figures", f"figures/sa_{name}.tex"], cwd=paper_dir, check=True,
                       stdout=subprocess.DEVNULL)
        for ext in (".aux", ".log"):
            (paper_dir / "figures" / f"tikz_{name}{ext}").unlink(missing_ok=True)
        print(f"  compiled {paper_dir.name}/figures/tikz_{name}.pdf")


def main():
    R = S.load(ROOT / "results")
    det = R["detection_trials"]
    for c in S.METHODS:
        det[c] = det[c].astype(bool)
    rec = S.recall_table(det)
    dg = S.diagnosis(R["diagnosis_trials"])
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "fig_recall.tex").write_text(fig_recall(rec))
    (FIG / "fig_spot.tex").write_text(fig_spot(R["spotcheck"]))
    (FIG / "fig_diag.tex").write_text(fig_diag(dg["confusion"]))
    (FIG / "fig_lag.tex").write_text(fig_lag(R["capture_lag"]))
    print("  wrote paper/figures/fig_{recall,spot,diag,lag}.tex")
    mpl_figures(rec, R["spotcheck"], dg["confusion"], R["capture_lag"], R["agent_latency"])
    print("  wrote paper/figures/*.pdf (matplotlib)")
    compile_tikz(ROOT / "paper")


if __name__ == "__main__":
    main()
