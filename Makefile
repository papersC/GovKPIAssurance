# Reproduce every number, table and figure of the paper from the raw data.
#   make all          venv + data + experiments + consensus + tables + figures + tests
#   make all SKIP_CONSENSUS=1   (skip the CometBFT benchmark; keeps results/consensus.csv)
#   make paper PAPER_DIR=/path/to/overleaf   copy generated tables/figures into the manuscript
PY      ?= .venv/bin/python
RAW     := data/raw/nyc311_2023_5agencies.csv
PAPER_DIR ?=

.PHONY: all setup data experiments consensus tables figures test paper clean-results

all: setup data experiments $(if $(SKIP_CONSENSUS),,consensus) tables figures test

setup: .venv/.done
.venv/.done: requirements.txt
	python3 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt
	touch $@

data: $(RAW)
$(RAW):
	$(PY) scripts/fetch_data.py

experiments: setup $(RAW)
	$(PY) scripts/run_experiments.py

consensus: setup
	bash consensus/fetch_cometbft.sh
	$(PY) consensus/bench.py --cores 0,1

tables: setup
	$(PY) scripts/build_tables.py

figures: setup tables
	$(PY) scripts/build_figures.py

test: setup
	$(PY) -m pytest -q tests

paper: tables figures
	@test -n "$(PAPER_DIR)" || (echo "set PAPER_DIR=..." && exit 1)
	cp paper/tables/*.tex $(PAPER_DIR)/tables/
	cp paper/figures/fig_recall.tex paper/figures/fig_spot.tex paper/figures/fig_diag.tex paper/figures/fig_lag.tex \
	   paper/figures/tikz_recall.pdf paper/figures/tikz_spot.pdf paper/figures/tikz_diag.pdf paper/figures/tikz_lag.pdf \
	   paper/figures/recall_vs_magnitude.pdf paper/figures/spotcheck.pdf paper/figures/diagnosis_confusion.pdf \
	   paper/figures/commit_lag.pdf paper/figures/agent_latency.pdf $(PAPER_DIR)/figures/
