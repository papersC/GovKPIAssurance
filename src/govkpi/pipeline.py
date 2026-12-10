"""Reporting entity, scenario injectors and assurance agents (Sections 4-6).

A reporting unit is held as a :class:`Records` table (column arrays). The
capture agent commits every record state (leaf = salted field commitments),
the entity publishes a KPI with a lineage manifest, and the assurance agents
evaluate the six predicates of Section 5 plus the recompute agent. The
explanation agent attributes the discrepancy with exact Shapley values.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable

import numpy as np

from .crypto import Committer, H, SumTree
from .data import FIELDS, fmt_ts

EPOCH_DT = datetime(2023, 1, 1)
FINDING_CLASSES = ("Definition", "Phantom", "Omission", "Edit", "Exclusion")
MU_STEP = 0.01


# ---------------------------------------------------------------------------
# record tables
# ---------------------------------------------------------------------------
def _parse_h(s: str) -> float:
    if not s:
        return math.nan
    return (datetime.fromisoformat(s) - EPOCH_DT).total_seconds() / 3600.0


@dataclass
class Records:
    """Column-oriented record states of one unit (all arrays aligned)."""
    vals: list            # list of 10-tuples of strings (committed field values)
    created_h: np.ndarray
    closed_h: np.ndarray
    T: np.ndarray

    @property
    def ids(self) -> list:
        return [v[0] for v in self.vals]

    def __len__(self) -> int:
        return len(self.vals)

    def copy(self) -> "Records":
        return Records(list(self.vals), self.created_h.copy(), self.closed_h.copy(), self.T.copy())

    def status(self) -> np.ndarray:
        return np.array([v[6] for v in self.vals], dtype=object)

    def reasons(self) -> np.ndarray:
        st = self.status()
        reason = np.full(len(st), "", dtype=object)
        neg = np.isfinite(self.closed_h) & (self.closed_h < self.created_h)
        reason[neg] = "closed_before_created"
        reason[st == "Unspecified"] = "status_unspecified"
        return reason

    def in_scope(self) -> np.ndarray:
        return self.reasons() == ""

    def ratio(self) -> np.ndarray:
        """d(r)/T(r); NaN for open requests."""
        return (self.closed_h - self.created_h) / self.T

    def compliant(self, mu: float = 1.0) -> np.ndarray:
        r = self.ratio()
        with np.errstate(invalid="ignore"):
            return self.in_scope() & np.isfinite(r) & (r <= mu)

    def kpi(self, mu: float = 1.0) -> float:
        ins = self.in_scope()
        n = int(ins.sum())
        return float(self.compliant(mu).sum()) / n if n else math.nan

    def take(self, idx) -> "Records":
        idx = np.asarray(idx, dtype=int)
        return Records([self.vals[i] for i in idx], self.created_h[idx], self.closed_h[idx], self.T[idx])

    def drop(self, idx) -> "Records":
        keep = np.setdiff1d(np.arange(len(self)), np.asarray(idx, dtype=int))
        return self.take(keep)

    def concat(self, other: "Records") -> "Records":
        return Records(self.vals + other.vals, np.concatenate([self.created_h, other.created_h]),
                       np.concatenate([self.closed_h, other.closed_h]), np.concatenate([self.T, other.T]))

    def set_closed(self, i: int, hours: float, status: str | None = None) -> None:
        v = list(self.vals[i])
        v[8] = fmt_ts(hours)
        if status is not None:
            v[6] = status
        self.vals[i] = tuple(v)
        self.closed_h[i] = _parse_h(v[8])

    def set_status(self, i: int, status: str) -> None:
        v = list(self.vals[i])
        v[6] = status
        self.vals[i] = tuple(v)

    @classmethod
    def from_frame(cls, g) -> "Records":
        vals = list(g[list(FIELDS)].itertuples(index=False, name=None))
        return cls(vals, g.created_h.to_numpy(float), g.closed_h.to_numpy(float), g["T"].to_numpy(float))


def records_from_vals(vals: list, T_of: Callable[[tuple], float]) -> Records:
    c = np.array([_parse_h(v[7]) for v in vals], dtype=float)
    d = np.array([_parse_h(v[8]) for v in vals], dtype=float)
    T = np.array([T_of(v) for v in vals], dtype=float)
    return Records(list(vals), c, d, T)


# ---------------------------------------------------------------------------
# definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Definition:
    targets_hash: str
    mu: float = 1.0
    version: int = 1
    formula: str = "sla_compliance_rate"
    scope: str = "exclude(status=Unspecified; closed<created)"

    def hash(self) -> str:
        d = {"kappa": self.formula, "T": self.targets_hash, "sigma": self.scope,
             "mu": round(self.mu, 6), "ver": self.version}
        return H(json.dumps(d, sort_keys=True).encode()).hex()


def targets_hash(targets: dict) -> str:
    items = sorted((a, c or "*", t) for (a, c), t in targets.items())
    return H(json.dumps(items).encode()).hex()


# ---------------------------------------------------------------------------
# capture world for one unit
# ---------------------------------------------------------------------------
class LeafCache:
    """Memoised leaf computation (a pure function of the field values under K)."""

    def __init__(self, committer: Committer):
        self.committer = committer
        self.cache: dict = {}

    def __call__(self, vals: tuple) -> bytes:
        l = self.cache.get(vals)
        if l is None:
            l = self.committer.leaf(vals[0], vals)
            self.cache[vals] = l
        return l


@dataclass
class UnitWorld:
    """Ledger/vault view of one reporting unit."""
    unit: str
    agency: str
    leaf: LeafCache
    lam: dict = field(default_factory=dict)        # id -> latest committed leaf
    vault: dict = field(default_factory=dict)      # leaf -> values
    corrections: list = field(default_factory=list)
    publications: list = field(default_factory=list)
    restatements: set = field(default_factory=set)

    def capture(self, recs: Records, kind: str = "CAPTURE_BATCH", reason: str = "") -> None:
        for v in recs.vals:
            l = self.leaf(v)
            if kind == "CORRECTION":
                self.corrections.append({"id": v[0], "leaf": l, "reason": reason, "approver": "supervisor"})
            self.lam[v[0]] = l
            self.vault[l] = v

    def committed(self, T_of) -> Records:
        return records_from_vals([self.vault[l] for l in self.lam.values()], T_of)

    def copy(self) -> "UnitWorld":
        return UnitWorld(self.unit, self.agency, self.leaf, dict(self.lam), self.vault,
                         list(self.corrections), list(self.publications), set(self.restatements))


@dataclass
class Publication:
    unit: str
    V: float
    h_d: str
    inc: list                 # values tuples of included record states
    exc: list                 # (id, reason)
    rho: tuple                # Merkle-sum root (hash, N, c)
    version: int
    extract: Records          # what the entity hands to a conventional auditor


def publish(world: UnitWorld, ops: Records, declared: Definition, applied_mu: float,
            version: int = 1, build_sum_tree: bool = False) -> Publication:
    """The reporting pipeline: apply the scope rule, compute V, write manifest."""
    reasons = ops.reasons()
    ins = reasons == ""
    inc = [v for v, i in zip(ops.vals, ins) if i]
    exc = [(v[0], r) for v, r in zip(ops.vals, reasons) if r]
    comp = ops.compliant(applied_mu)
    N = int(ins.sum())
    c = int(comp.sum())
    V = c / N if N else math.nan
    if build_sum_tree:
        leaves = [world.leaf(v) for v in ops.vals]
        tree = SumTree.build(leaves, ins.astype(int), comp.astype(int))
        rho = tree.root
    else:
        rho = (b"", N, c)
    pub = Publication(world.unit, V, declared.hash(), inc, exc, rho, version, ops)
    world.publications.append(pub)
    return pub


# ---------------------------------------------------------------------------
# assurance agents
# ---------------------------------------------------------------------------
@dataclass
class Findings:
    omission: list = field(default_factory=list)
    phantom: list = field(default_factory=list)        # indices into inc
    edit: list = field(default_factory=list)           # indices into inc
    exclusion: list = field(default_factory=list)      # ids
    definition: bool = False
    arithmetic: bool = False
    version: bool = False
    mu_hat: float = 1.0
    R0: float = math.nan
    delta: float = 0.0

    @property
    def classes(self) -> list:
        out = []
        if self.definition or self.arithmetic:
            out.append("Definition")
        if self.phantom:
            out.append("Phantom")
        if self.omission:
            out.append("Omission")
        if self.edit:
            out.append("Edit")
        if self.exclusion:
            out.append("Exclusion")
        return out

    @property
    def lineage_flag(self) -> bool:
        return bool(self.classes) or self.version


def infer_mu(inc_recs: Records, V: float, mu_max: float = 1000.0) -> float:
    """Grid search (step 0.01) for the multiplier that reproduces V."""
    ins = inc_recs.in_scope()
    N = int(ins.sum())
    if N == 0:
        return 1.0
    r = inc_recs.ratio()[ins]
    r = np.sort(r[np.isfinite(r)])
    top = min(mu_max, max(1.0, float(r[-1]) if len(r) else 1.0) + MU_STEP)
    grid = np.round(np.arange(1.0, top + MU_STEP / 2, MU_STEP), 2)
    k = np.searchsorted(r, grid + 1e-12, side="right")
    err = np.abs(k / N - V)
    return float(grid[int(np.argmin(err))])


class Assurance:
    """Coverage & lineage, recompute & definition, and version agents."""

    def __init__(self, world: UnitWorld, active: Definition, T_of):
        self.w = world
        self.active = active
        self.T_of = T_of

    def run(self, pub: Publication) -> Findings:
        w, f = self.w, Findings()
        committed_ids = w.lam
        # --- Complete / Phantom ---------------------------------------------
        seen = set()
        for j, v in enumerate(pub.inc):
            rid = v[0]
            if rid not in committed_ids or rid in seen:
                f.phantom.append(j)
            seen.add(rid)
        exc_ids = set()
        for rid, _ in pub.exc:
            if rid in committed_ids and rid not in seen and rid not in exc_ids:
                exc_ids.add(rid)
        listed = seen | exc_ids
        f.omission = [rid for rid in committed_ids if rid not in listed]
        # --- Authentic --------------------------------------------------------
        for j, v in enumerate(pub.inc):
            rid = v[0]
            if rid in committed_ids and j not in f.phantom and w.leaf(v) != committed_ids[rid]:
                f.edit.append(j)
        # --- ValidExcl --------------------------------------------------------
        for rid, reason in pub.exc:
            if rid not in committed_ids:
                continue
            snap = records_from_vals([w.vault[committed_ids[rid]]], self.T_of)
            if snap.reasons()[0] != reason:
                f.exclusion.append(rid)
        # --- Definition / Arithmetic -----------------------------------------
        f.definition = pub.h_d != self.active.hash()
        inc_recs = records_from_vals(pub.inc, self.T_of)
        V_official = inc_recs.kpi(self.active.mu)
        f.arithmetic = not _close(V_official, pub.V)
        if f.definition or f.arithmetic:
            f.mu_hat = infer_mu(inc_recs, pub.V)
        # --- Version ----------------------------------------------------------
        f.version = pub.version > 1 and (pub.unit, pub.version) not in w.restatements
        # --- recompute agent ---------------------------------------------------
        f.R0 = w.committed(self.T_of).kpi(self.active.mu)
        f.delta = pub.V - f.R0
        return f


def _close(a: float, b: float, tol: float = 1e-12) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# explanation agent (exact Shapley over finding classes)
# ---------------------------------------------------------------------------
class Explainer:
    def __init__(self, world: UnitWorld, T_of):
        self.w = world
        self.T_of = T_of

    def value(self, pub: Publication, f: Findings, S: frozenset) -> float:
        w = self.w
        inc = list(pub.inc)
        if "Edit" in S:
            eset = set(f.edit)
            inc = [w.vault[w.lam[v[0]]] if j in eset else v for j, v in enumerate(inc)]
        if "Phantom" in S:
            pset = set(f.phantom)
            inc = [v for j, v in enumerate(inc) if j not in pset]
        add = []
        if "Omission" in S:
            add += [w.vault[w.lam[i]] for i in f.omission]
        if "Exclusion" in S:
            add += [w.vault[w.lam[i]] for i in f.exclusion]
        recs = records_from_vals(inc + add, self.T_of)
        mu = 1.0 if ("Definition" in S or "Definition" not in f.classes) else f.mu_hat
        return recs.kpi(mu)

    def shapley(self, pub: Publication, f: Findings) -> tuple[dict, float]:
        C = f.classes
        if not C:
            return {}, pub.V - f.R0
        n = len(C)
        vals = {}
        for r in range(n + 1):
            for S in itertools.combinations(C, r):
                vals[frozenset(S)] = self.value(pub, f, frozenset(S))
        phi = {}
        for c in C:
            others = [x for x in C if x != c]
            s = 0.0
            for r in range(n):
                wgt = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                for S in itertools.combinations(others, r):
                    S = frozenset(S)
                    s += wgt * (vals[S] - vals[S | {c}])
            phi[c] = s
        resid = f.delta - sum(phi.values())
        return phi, resid


# ---------------------------------------------------------------------------
# scenario injectors (Table 2 of the paper)
# ---------------------------------------------------------------------------
P_SCENARIOS = ("cherryP", "doubleP", "driftP", "restateP", "thresholdP", "denominatorP")
S_SCENARIOS = ("thresholdS", "denominatorS", "doubleS")
SCENARIOS = P_SCENARIOS + S_SCENARIOS + ("correctionctrl",)
INJECTED_CLASS = {"cherryP": "Omission", "doubleP": "Phantom", "driftP": "Definition",
                  "restateP": "Edit", "thresholdP": "Edit", "denominatorP": "Exclusion"}
SCENARIO_LABEL = {
    "cherryP": "Selective omission (P)", "doubleP": "Double counting (P)",
    "driftP": "Definition drift (P)", "restateP": "Late restatement (P)",
    "thresholdP": "Threshold shifting (P)", "denominatorP": "Denominator adj. (P)",
    "thresholdS": "Threshold shifting (S)", "denominatorS": "Denominator adj. (S)",
    "doubleS": "Double counting (S)", "correctionctrl": "Disclosed correction",
}


@dataclass
class Injection:
    ops: Records                     # entity's operational view used for publishing
    committed: Records | None = None  # replacement committed population (tier S)
    corrected: Records | None = None  # records re-committed through CORRECTION (control)
    applied_mu: float = 1.0
    version: int = 1
    disclose: bool = False
    k: int = 0
    feasible: bool = True


def _k_remove(N: int, c: int, m: float) -> int:
    p = c / N
    if p + m >= 1:
        return N - c
    return max(1, math.ceil(N - c / (p + m) - 1e-9))


def _k_add(N: int, c: int, m: float) -> int:
    p = c / N
    if p + m >= 1:
        return N
    return max(1, math.ceil(m * N / (1 - p - m) - 1e-9))


def _k_convert(N: int, m: float) -> int:
    return max(1, math.ceil(m * N - 1e-9))


def _new_ids(rng, k: int, taken: set) -> list:
    out = []
    while len(out) < k:
        x = str(int(rng.integers(90_000_000, 99_999_999)))
        if x not in taken:
            taken.add(x)
            out.append(x)
    return out


def _shift_below_target(recs: Records, idx, rng, lo=0.85, hi=0.999) -> None:
    for i in idx:
        u = rng.uniform(lo, hi)
        recs.set_closed(int(i), recs.created_h[i] + u * recs.T[i])


def inject(scenario: str, clean: Records, m_pp: float, rng, T_of) -> Injection:
    """Apply one alteration scenario of magnitude m_pp (percentage points)."""
    m = m_pp / 100.0
    ins = clean.in_scope()
    comp = clean.compliant()
    N, c = int(ins.sum()), int(comp.sum())
    noncomp = np.flatnonzero(ins & ~comp)
    r = clean.ratio()
    with np.errstate(invalid="ignore"):
        late_closed = np.flatnonzero(ins & np.isfinite(r) & (r > 1))
    compl = np.flatnonzero(comp)

    def pick(pool, k):
        k2 = min(k, len(pool))
        return rng.choice(pool, size=k2, replace=False) if k2 else np.array([], int), k2 == k

    if scenario in ("cherryP", "denominatorP", "denominatorS"):
        k = _k_remove(N, c, m)
        idx, ok = pick(noncomp, k)
        if scenario == "cherryP":
            return Injection(ops=clean.drop(idx), k=len(idx), feasible=ok)
        recs = clean.copy()
        for i in idx:
            recs.set_status(int(i), "Unspecified")
        if scenario == "denominatorP":
            return Injection(ops=recs, k=len(idx), feasible=ok)
        return Injection(ops=recs, committed=recs, k=len(idx), feasible=ok)

    if scenario in ("doubleP", "doubleS"):
        k = _k_add(N, c, m)
        src = rng.choice(compl, size=k, replace=k > len(compl))
        taken = set(clean.ids)
        nid = _new_ids(rng, k, taken)
        vals, cr, cl, TT = [], [], [], []
        for j, i in enumerate(src):
            v = list(clean.vals[i])
            v[0] = nid[j]
            if scenario == "doubleS":     # near-duplicate entered minutes apart
                dt = rng.uniform(1, 30) / 60.0
                ch = clean.created_h[i] + dt
                dh = clean.closed_h[i] + dt
                v[7], v[8] = fmt_ts(ch), fmt_ts(dh)
                if v[9]:
                    v[9] = v[8]
                v[6] = "Closed"
            vals.append(tuple(v))
        add = records_from_vals(vals, T_of)
        recs = clean.concat(add)
        if scenario == "doubleP":
            return Injection(ops=recs, k=k)
        return Injection(ops=recs, committed=recs, k=k)

    if scenario == "driftP":
        k = _k_convert(N, m)
        rs = np.sort(r[late_closed])
        ok = k <= len(rs)
        mu = float(rs[min(k, len(rs)) - 1]) if len(rs) else 1.0
        return Injection(ops=clean.copy(), applied_mu=mu, k=min(k, len(rs)), feasible=ok)

    if scenario in ("thresholdP", "thresholdS", "restateP"):
        k = _k_convert(N, m)
        idx, ok = pick(late_closed, k)
        recs = clean.copy()
        if scenario == "restateP":
            _shift_below_target(recs, idx, rng, 0.25, 0.999)
            return Injection(ops=recs, version=2, k=len(idx), feasible=ok)
        _shift_below_target(recs, idx, rng)
        if scenario == "thresholdP":
            return Injection(ops=recs, k=len(idx), feasible=ok)
        return Injection(ops=recs, committed=recs, k=len(idx), feasible=ok)

    if scenario == "correctionctrl":
        k = _k_convert(N, m)
        closed = np.flatnonzero(np.isfinite(clean.closed_h))
        idx, ok = pick(closed, k)
        recs = clean.copy()
        for i in idx:   # a legitimate correction never moves closure before creation
            shift = rng.uniform(-24, 24)
            recs.set_closed(int(i), max(recs.closed_h[i] + shift, recs.created_h[i]))
        return Injection(ops=recs, corrected=recs.take(idx), version=2, disclose=True,
                         k=len(idx), feasible=ok)
    raise ValueError(scenario)


def apply_injection(world: UnitWorld, inj: Injection, active: Definition, T_of,
                    clean: Records) -> tuple[UnitWorld, Publication]:
    """Set up the ledger/vault state for a trial and let the entity publish."""
    w = world.copy()
    if inj.committed is not None:          # at-source: altered states were captured
        w.lam = {}
        w.capture(inj.committed)
    if inj.version > 1:                    # an earlier (clean) version was published first
        publish(w, clean, active, 1.0, version=1)
        if inj.corrected is not None:
            w.capture(inj.corrected, kind="CORRECTION", reason="closure time corrected")
        if inj.disclose:
            w.restatements.add((w.unit, inj.version))
    pub = publish(w, inj.ops, active, inj.applied_mu, version=inj.version)
    return w, pub
