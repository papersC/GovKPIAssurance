# GovKPIAssurance

Reference implementation, experiment code and result files for the paper

> M. Al Suwaidi, N. Almutawa, M. Almehrizi, O. Alqaryouti and K. Almi'ani,
> **"Tamper-Evident Audit Trails for Government Performance Reporting: Software
> Agents and Blockchain for Performance Indicator Assurance"**, *Information*
> (MDPI), 2026 (submitted). Volume, article number and DOI: *to be added*.

The prototype binds every reported KPI to committed source records, a
registered KPI definition and an append-only version history. Software agents
trace each figure to its source records, recompute it under the registered
definition and attribute any discrepancy to its causes with exact Shapley
values. External verifiers check a figure with Merkle-sum proofs and a few
selective-disclosure openings, without bulk access to the records.

Everything here is a deterministic Python 3 program (NumPy, pandas, SciPy,
scikit-learn). None of the agents uses a large language model.

## Repository layout

```
src/govkpi/
  crypto.py       SHA-256 field commitments with HMAC-derived salts, Merkle trees
                  (domain-separated), Merkle-sum trees, selective-disclosure openings
  ledger.py       hash-chained block store with typed transactions and chain verification
  data.py         NYC 311 preparation: cleaning, units, synthetic targets, scope rule
  pipeline.py     reporting entity, lineage manifest, scenario injectors, assurance
                  agents (coverage/lineage, recompute/definition, version), Shapley explainer
  evaluation.py   statistical agents (bunching, exclusion rate, near-duplicates) with
                  calibration; baselines B1 (analytical review), B2 (Benford), B3 (recompute);
                  McNemar/Holm, ROC AUC
  experiments.py  experiment drivers (detection, compound alterations, diagnosis,
                  capture costs, proofs, spot checks, capture interval, agent latency)
  summarize.py    summaries shared by the table and figure builders
scripts/
  fetch_data.py       download the extract from the NYC Open Data Socrata API
  run_experiments.py  run every experiment -> results/*.csv|json
  build_tables.py     results -> paper/tables/*.tex (incl. macros.tex)
  build_figures.py    results -> paper/figures/fig_*.tex, tikz_*.pdf, matplotlib PDFs
consensus/
  bench.py, delay_proxy.py, fetch_cometbft.sh   CometBFT 0.38.17 commit-latency benchmark
tests/            unit tests: commitments, Merkle / Merkle-sum proofs, openings,
                  ledger, tamper detection by the agents
results/          all generated result files (small; committed)
paper/            generated LaTeX table bodies, macros and figures (same names as the manuscript)
```

## Data

The extract is not redistributed. `scripts/fetch_data.py` downloads it from
[NYC Open Data, *311 Service Requests from 2010 to Present*](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9)
(dataset `erm2-nwe9`, NYC Open Data Terms of Use) through the Socrata API:

* filter: `created_date` in calendar year 2023 and `agency` in DSNY, DOT, DEP, DPR, DOHMH
* fields: `unique_key, agency, complaint_type, descriptor, incident_zip, borough,
  status, created_date, closed_date, resolution_action_updated_date`
  (the ten fields committed by the capture agent)
* output: `data/raw/nyc311_2023_5agencies.csv` (~126 MB, git-ignored) and a
  `.meta.json` with the row count and retrieval time

An optional `SOCRATA_APP_TOKEN` environment variable raises the API rate limit.
The dataset is live and records can still be updated by the city, so a later
download may differ slightly from the one used for `results/`
(879,233 rows downloaded on 10 December 2026; 876,479 after cleaning).
The derived service-level targets are in `results/targets.csv`.

## Reproducing the paper

Requirements: Linux, Python 3.11+ (tested with 3.13), `make`; for the figures
`pdflatex` (TeX Live with `tikz`, `mathpazo`); for the consensus benchmark
`taskset` (util-linux) and internet access to download the CometBFT binary.

```bash
make all                    # venv, download, experiments, CometBFT benchmark, tables, figures, tests
make all SKIP_CONSENSUS=1   # same without re-running the CometBFT benchmark
make paper PAPER_DIR=/path/to/manuscript   # copy generated tables and figures into the LaTeX project
```

Individual steps: `make data`, `make experiments`, `make consensus`,
`make tables`, `make figures`, `make test`. `./reproduce.sh` is equivalent to
`make all`.

Runtime on an 8-core VM: download ~10 min, experiments ~5 min, CometBFT
benchmark ~15 min. Random seeds are fixed (NumPy `default_rng` seeded per
scenario, magnitude, seed and unit; random forest `random_state=0`), so all
detection, attribution, diagnosis and spot-check results are reproduced
exactly from the same extract. The entity key *K* is generated in memory at
start-up and never persisted; results do not depend on its value. Wall-clock
measurements (hashing, proof verification, agent latency, consensus latency)
vary with the machine.

## Paper item -> script -> output

| Paper item | Produced by | Output file(s) |
|---|---|---|
| Section 7 data statistics (records, units, median unit size, targets, SLA mean) | `run_experiments.py` (stage `data`) | `results/data_stats.json`, `results/targets.csv` |
| Table "Data summary by agency" | `run_experiments.py` -> `build_tables.py` | `results/dataset_summary.csv` -> `paper/tables/dataset.tex` |
| Calibration thresholds (statistical layer, B1, B2) | stage `data` | `results/calibration.json` |
| Table "Detection rate at 1 pp" (+ false-positive rates) | stages `detection`, `clean` | `results/detection_trials.csv`, `results/clean_heldout.csv` -> `paper/tables/recall_1pp.tex` |
| Detection rate at 3 pp | same | `paper/tables/recall_3pp.tex` |
| Figure "Detection rate versus KPI inflation" | `build_figures.py` | `paper/figures/fig_recall.tex`, `tikz_recall.pdf`, `recall_vs_magnitude.pdf` |
| Minimal detectable magnitude | `build_tables.py` | `paper/tables/mdm.tex` |
| Table "Paired exact McNemar tests" | `build_tables.py` | `paper/tables/mcnemar.tex` |
| Precision at 1 pp | `build_tables.py` | `paper/tables/precision_1pp.tex` |
| Table "ROC AUC of continuous scores" | `build_tables.py` | `paper/tables/auc.tex` |
| Explanation accuracy, share of abs(phi), efficiency residual | `build_tables.py` | `paper/tables/explain.tex` |
| Compound alterations (RQ3) | stage `mix` | `results/mix_trials.csv` |
| Diagnosis: rule vs random forest, CI, by magnitude | stage `diagnosis` -> `build_tables.py` | `results/diagnosis_trials.csv` -> `paper/tables/diagnosis_mag.tex` |
| Figure "Confusion matrices for diagnosis" | `build_figures.py` | `fig_diag.tex`, `tikz_diag.pdf`, `diagnosis_confusion.pdf` |
| Capture cost, ledger bytes, bytes/record, Merkle-sum build time | stage `costs` | `results/capture_costs.json` |
| Proof sizes and verification times | stage `proofs` | `results/proofs.csv` -> `paper/tables/proofs.tex` |
| Figure "External spot-check detection" | stage `spot` -> `build_figures.py` | `results/spotcheck.csv` -> `fig_spot.tex`, `tikz_spot.pdf`, `spotcheck.pdf` |
| Table "Measured CometBFT commit latency" | `consensus/bench.py` | `results/consensus.csv` -> `paper/tables/consensus.tex` |
| Agent pipeline time per publication | stage `latency` | `results/agent_latency.csv`, `agent_latency.pdf` |
| Figure "Effect of the capture interval" | stage `lag` -> `build_figures.py` | `results/capture_lag.csv` -> `fig_lag.tex`, `tikz_lag.pdf`, `commit_lag.pdf` |
| Every number quoted in the text | `build_tables.py` | `paper/tables/macros.tex`, `results/summary.json` |

The `tikz_*.pdf` figures are compiled from the standalone wrappers
`paper/figures/sa_*.tex` (from the manuscript) with the generated `fig_*.tex`
bodies and `paper/tables/macros.tex`.

## Tests

```bash
make test        # or: .venv/bin/python -m pytest -q tests
```

The tests cover salted commitments and leaves, Merkle and Merkle-sum proofs
(including rejection of flipped labels and tampered totals), selective-disclosure
openings, ledger chain verification, detection and attribution of every
post-capture scenario, no flag on clean publications and disclosed corrections,
and no lineage flag on at-source alterations (which need the statistical agents).

## Implementation notes

* Unit = agency x borough x month of creation; units with fewer than 150 requests are dropped.
* Targets: for each agency and complaint type with at least 50 valid durations
  (January-June), *T* is the smallest value on the grid 4, 8, 12 h, 1, 2, 3, 5, 7, 10,
  14, 21, 30, 45, 60, 90 days that is at least the 60th percentile; other types use the
  agency-level target.
* Scope rule: status `Unspecified` or closure before creation is out of scope.
* Statistical agents: over-dispersed binomial z-scores against the same agency and
  borough over the previous three months; dispersion = median squared Pearson residual
  over the calibration months (February-June) divided by the median of chi-square(1);
  flag when the maximum z exceeds the 95th percentile of the calibration maxima.
* B1 compares the reported KPI with up to six previous months; B2 uses the MAD of first
  digits of resolution durations (seconds) as a robust z-score against the agency's
  January-June units; B3 recomputes from the supplied extract and checks duplicate identifiers.
* Ledger transactions are canonical compact JSON; blocks hold up to 200 transactions.
* The CometBFT benchmark uses the built-in `kvstore` application, a local network of
  4-16 validators pinned to two CPU cores, and an asyncio delay proxy on every peer link.

## License

MIT (see `LICENSE`). The NYC 311 data are subject to the NYC Open Data Terms of Use.
