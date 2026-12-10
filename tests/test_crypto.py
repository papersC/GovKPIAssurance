"""Tests for commitments, Merkle and Merkle-sum proofs, openings and the ledger."""
import os

import numpy as np
import pytest

from govkpi.crypto import (Committer, SumTree, make_opening, merkle_proof, merkle_root,
                           merkle_verify, sum_verify, verify_opening, leaf_from_commitments)
from govkpi.data import FIELDS
from govkpi.ledger import Ledger

KEY = bytes(range(32))


def rec(i, status="Closed", closed="2023-03-01T10:00:00.000"):
    return (str(58000000 + i), "DSNY", "Dirty Condition", "Trash", "10001", "MANHATTAN",
            status, "2023-03-01T08:00:00.000", closed, closed)


@pytest.fixture
def com():
    return Committer(KEY, FIELDS)


def test_leaf_deterministic_and_binding(com):
    r = rec(1)
    assert com.leaf(r[0], r) == com.leaf(r[0], r)
    r2 = list(r); r2[8] = "2023-03-01T10:00:01.000"
    assert com.leaf(r[0], r) != com.leaf(r[0], tuple(r2))


def test_leaf_matches_commitments(com):
    r = rec(2)
    assert leaf_from_commitments(com.commitments(r[0], r)) == com.leaf(r[0], r)


def test_salt_depends_on_key_record_and_field(com):
    other = Committer(os.urandom(32), FIELDS)
    assert com.salt("1", 0) != other.salt("1", 0)
    assert com.salt("1", 0) != com.salt("2", 0)
    assert com.salt("1", 0) != com.salt("1", 1)


def test_low_entropy_field_hidden(com):
    # same status value in two records yields unrelated commitments (salted)
    assert com.field_commitment("1", 6, "Closed") != com.field_commitment("2", 6, "Closed")


@pytest.mark.parametrize("n", [1, 2, 3, 7, 64, 101])
def test_merkle_proofs(n):
    leaves = [os.urandom(32) for _ in range(n)]
    root = merkle_root(leaves)
    for i in range(n):
        assert merkle_verify(leaves[i], merkle_proof(leaves, i), root)
    bad = os.urandom(32)
    assert not merkle_verify(bad, merkle_proof(leaves, 0), root)


def test_merkle_domain_separation():
    a, b = os.urandom(32), os.urandom(32)
    # an inner node cannot be presented as a leaf
    root = merkle_root([a, b])
    assert merkle_root([a + b]) != root


@pytest.mark.parametrize("n", [1, 5, 16, 159])
def test_sum_tree_root_and_paths(n):
    rng = np.random.default_rng(n)
    leaves = [os.urandom(32) for _ in range(n)]
    a = rng.integers(0, 2, n)
    b = a * rng.integers(0, 2, n)
    t = SumTree.build(leaves, a, b)
    h, N, c = t.root
    assert N == a.sum() and c == b.sum()
    for i in range(n):
        assert sum_verify(leaves[i], int(a[i]), int(b[i]), t.path(i), t.root)


def test_sum_tree_rejects_label_flip():
    leaves = [os.urandom(32) for _ in range(8)]
    a = [1] * 8
    b = [0, 1, 0, 1, 0, 1, 0, 1]
    t = SumTree.build(leaves, a, b)
    assert not sum_verify(leaves[0], 1, 1, t.path(0), t.root)
    # a tampered root total is rejected
    h, N, c = t.root
    assert not sum_verify(leaves[1], 1, 1, t.path(1), (h, N, c + 1))


def _labels(vals):
    from datetime import datetime
    if vals["status"] == "Unspecified":
        return 0, 0
    c = datetime.fromisoformat(vals["created_date"])
    d = datetime.fromisoformat(vals["closed_date"])
    return 1, int((d - c).total_seconds() / 3600 <= 4)


def test_selective_disclosure_opening(com):
    rs = [rec(i) for i in range(10)]
    leaves = [com.leaf(r[0], r) for r in rs]
    lab = [_labels(dict(zip(FIELDS, r))) for r in rs]
    t = SumTree.build(leaves, [x[0] for x in lab], [x[1] for x in lab])
    reveal = [FIELDS.index(f) for f in ("complaint_type", "status", "created_date", "closed_date")]
    op = make_opening(com, rs[3][0], rs[3], reveal, *lab[3], t.path(3))
    assert verify_opening(op, FIELDS, t.root, _labels)
    assert set(op.revealed) == set(reveal) and len(op.hidden) == 6
    full = make_opening(com, rs[3][0], rs[3], range(10), *lab[3], t.path(3))
    assert verify_opening(full, FIELDS, t.root, _labels)


def test_opening_detects_false_label(com):
    rs = [rec(i, closed="2023-03-02T10:00:00.000") for i in range(4)]   # 26 h: non-compliant
    leaves = [com.leaf(r[0], r) for r in rs]
    a, b = [1] * 4, [1, 0, 0, 0]                                         # leaf 0 falsely compliant
    t = SumTree.build(leaves, a, b)
    reveal = [FIELDS.index(f) for f in ("complaint_type", "status", "created_date", "closed_date")]
    op = make_opening(com, rs[0][0], rs[0], reveal, 1, 1, t.path(0))
    assert not verify_opening(op, FIELDS, t.root, _labels)
    op1 = make_opening(com, rs[1][0], rs[1], reveal, 1, 0, t.path(1))
    assert verify_opening(op1, FIELDS, t.root, _labels)


def test_opening_detects_altered_value(com):
    rs = [rec(i) for i in range(4)]
    leaves = [com.leaf(r[0], r) for r in rs]
    t = SumTree.build(leaves, [1] * 4, [1] * 4)
    reveal = [FIELDS.index(f) for f in ("complaint_type", "status", "created_date", "closed_date")]
    op = make_opening(com, rs[2][0], rs[2], reveal, 1, 1, t.path(2))
    f = FIELDS.index("closed_date")
    v, s = op.revealed[f]
    op.revealed[f] = ("2023-03-01T09:00:00.000", s)
    assert not verify_opening(op, FIELDS, t.root, _labels)


def test_ledger_chain_verification():
    L = Ledger(block_size=3)
    for i in range(10):
        L.submit({"type": "CAPTURE_BATCH", "agency": "DSNY", "hour": str(i), "n": i, "root": "00" * 32})
    L.cut()
    assert len(L.blocks) == 4 and L.verify_chain()
    L.blocks[1].txs[0] = L.blocks[1].txs[0].replace(b'"n":3', b'"n":4')
    assert not L.verify_chain()


def test_ledger_rejects_unknown_type():
    with pytest.raises(ValueError):
        Ledger().submit({"type": "DELETE"})
