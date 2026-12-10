"""Tamper-detection tests for the assurance agents on a synthetic unit."""
import numpy as np
import pytest

from govkpi.crypto import Committer
from govkpi.data import FIELDS, fmt_ts
from govkpi.pipeline import (INJECTED_CLASS, P_SCENARIOS, Assurance, Definition, Explainer,
                             LeafCache, UnitWorld, apply_injection, inject, publish,
                             records_from_vals)

TARGETS = {("DSNY", None): 24.0}


def T_of(v):
    return 24.0


@pytest.fixture(scope="module")
def unit():
    rng = np.random.default_rng(0)
    vals = []
    for i in range(400):
        c = float(rng.uniform(0, 600))
        d = c + float(rng.exponential(30))
        st = "Unspecified" if i % 97 == 0 else "Closed"
        vals.append((str(58000000 + i), "DSNY", f"T{i%5}", "D", f"1{i%20:04d}", "BRONX", st,
                     fmt_ts(c), fmt_ts(d), fmt_ts(d)))
    recs = records_from_vals(vals, T_of)
    leaf = LeafCache(Committer(bytes(32), FIELDS))
    w = UnitWorld("DSNY|BRONX|07", "DSNY", leaf)
    w.capture(recs)
    return recs, w, Definition("t")


def test_clean_publication_passes(unit):
    recs, w, d = unit
    ww = w.copy()
    pub = publish(ww, recs, d, 1.0)
    f = Assurance(ww, d, T_of).run(pub)
    assert not f.lineage_flag and abs(f.delta) < 1e-12


@pytest.mark.parametrize("scen", P_SCENARIOS)
@pytest.mark.parametrize("m", [0.25, 1, 3])
def test_post_capture_detected_and_attributed(unit, scen, m):
    recs, w, d = unit
    inj = inject(scen, recs, m, np.random.default_rng(1), T_of)
    ww, pub = apply_injection(w, inj, d, T_of, recs)
    f = Assurance(ww, d, T_of).run(pub)
    assert f.lineage_flag
    assert pub.V - recs.kpi() >= m / 100 - 1e-9 or not inj.feasible
    phi, resid = Explainer(ww, T_of).shapley(pub, f)
    assert max(phi, key=phi.get) == INJECTED_CLASS[scen]
    assert abs(resid) < 0.01
    if scen == "restateP":
        assert f.version


def test_disclosed_correction_not_flagged(unit):
    recs, w, d = unit
    inj = inject("correctionctrl", recs, 3, np.random.default_rng(2), T_of)
    ww, pub = apply_injection(w, inj, d, T_of, recs)
    f = Assurance(ww, d, T_of).run(pub)
    assert not f.lineage_flag


@pytest.mark.parametrize("scen", ["thresholdS", "denominatorS", "doubleS"])
def test_at_source_passes_lineage(unit, scen):
    recs, w, d = unit
    inj = inject(scen, recs, 3, np.random.default_rng(3), T_of)
    ww, pub = apply_injection(w, inj, d, T_of, recs)
    assert not Assurance(ww, d, T_of).run(pub).lineage_flag
