"""Cryptographic primitives of the capture agent and the external verifier.

* SHA-256 field commitments with HMAC-derived salts (Eq. leaf in the paper)
      salt_{r,f} = HMAC_K(id(r) || f)            (truncated to SALT_LEN bytes)
      c_{r,f}    = H(salt_{r,f} || f || v_f)
      leaf(r)    = H(c_{r,1} || ... || c_{r,F})
* Merkle trees with domain-separated hashing (0x00 leaf, 0x01 node)
* Merkle-sum trees whose nodes carry (in-scope count, compliant count)
* Selective-disclosure openings of a leaf plus its sum-path
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import dataclass, field
from typing import Sequence

SALT_LEN = 16           # bytes of the HMAC output used as salt
HASH_LEN = 32
_LEAF = b"\x00"
_NODE = b"\x01"
_SUM_LEAF = b"\x02"
_SUM_NODE = b"\x03"
_sha = hashlib.sha256


def H(data: bytes) -> bytes:
    return _sha(data).digest()


def new_entity_key() -> bytes:
    """The entity key K is generated in memory at start-up and never persisted."""
    return os.urandom(32)


# --------------------------------------------------------------------------
# field commitments
# --------------------------------------------------------------------------
class Committer:
    """Computes salted field commitments and record leaves under key K."""

    def __init__(self, key: bytes, fields: Sequence[str]):
        self.key = key
        self.fields = tuple(fields)
        self._fb = tuple(f.encode() for f in self.fields)

    def salt(self, rid: str, f: int) -> bytes:
        return hmac.new(self.key, rid.encode() + b"|" + self._fb[f], _sha).digest()[:SALT_LEN]

    def field_commitment(self, rid: str, f: int, value: str, salt: bytes | None = None) -> bytes:
        s = self.salt(rid, f) if salt is None else salt
        return commit_field(s, self._fb[f], value)

    def commitments(self, rid: str, values: Sequence[str]) -> list[bytes]:
        return [self.field_commitment(rid, f, v) for f, v in enumerate(values)]

    def leaf(self, rid: str, values: Sequence[str]) -> bytes:
        """leaf(r) = H(c_1 || ... || c_F); rid must equal values[0] in the prototype."""
        key, fb = self.key, self._fb
        rb = rid.encode() + b"|"
        h = hashlib.sha256()
        for f, v in enumerate(values):
            s = hmac.new(key, rb + fb[f], _sha).digest()[:SALT_LEN]
            h.update(_sha(s + fb[f] + v.encode()).digest())
        return h.digest()


def commit_field(salt: bytes, fname: bytes, value: str) -> bytes:
    return H(salt + fname + value.encode())


def leaf_from_commitments(cs: Sequence[bytes]) -> bytes:
    return H(b"".join(cs))


# --------------------------------------------------------------------------
# plain Merkle tree (capture batches)
# --------------------------------------------------------------------------
def merkle_root(leaves: Sequence[bytes]) -> bytes:
    if not leaves:
        return H(b"")
    level = [H(_LEAF + x) for x in leaves]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [H(_NODE + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: Sequence[bytes], index: int) -> list[tuple[bytes, bool]]:
    """Sibling path; bool = sibling is on the right."""
    level = [H(_LEAF + x) for x in leaves]
    path = []
    i = index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = i ^ 1
        path.append((level[sib], sib > i))
        level = [H(_NODE + level[j] + level[j + 1]) for j in range(0, len(level), 2)]
        i //= 2
    return path


def merkle_verify(leaf: bytes, path: Sequence[tuple[bytes, bool]], root: bytes) -> bool:
    h = H(_LEAF + leaf)
    for sib, right in path:
        h = H(_NODE + h + sib) if right else H(_NODE + sib + h)
    return hmac.compare_digest(h, root)


# --------------------------------------------------------------------------
# Merkle-sum tree (publications)
# --------------------------------------------------------------------------
_PACK = struct.Struct(">II")


def _sum_leaf(leaf: bytes, a: int, b: int) -> bytes:
    return H(_SUM_LEAF + leaf + _PACK.pack(a, b))


def _sum_node(hl: bytes, al: int, bl: int, hr: bytes, ar: int, br: int) -> bytes:
    return H(_SUM_NODE + hl + _PACK.pack(al, bl) + hr + _PACK.pack(ar, br))


@dataclass
class SumTree:
    """Merkle-sum tree over leaves (leaf hash, in-scope label, compliant label)."""
    levels: list = field(default_factory=list)   # list of (hashes, a, b)

    @classmethod
    def build(cls, leaves: Sequence[bytes], in_scope: Sequence[int], compliant: Sequence[int]) -> "SumTree":
        hs = [_sum_leaf(l, int(a), int(b)) for l, a, b in zip(leaves, in_scope, compliant)]
        A = [int(a) for a in in_scope]
        B = [int(b) for b in compliant]
        levels = [(hs, A, B)]
        while len(hs) > 1:
            if len(hs) % 2:  # pad with a zero-sum empty node
                hs = hs + [H(b"empty")]
                A = A + [0]
                B = B + [0]
                levels[-1] = (hs, A, B)
            nh, na, nb = [], [], []
            for i in range(0, len(hs), 2):
                nh.append(_sum_node(hs[i], A[i], B[i], hs[i + 1], A[i + 1], B[i + 1]))
                na.append(A[i] + A[i + 1])
                nb.append(B[i] + B[i + 1])
            hs, A, B = nh, na, nb
            levels.append((hs, A, B))
        return cls(levels)

    @property
    def root(self) -> tuple[bytes, int, int]:
        h, a, b = self.levels[-1]
        return h[0], a[0], b[0]

    @property
    def depth(self) -> int:
        return len(self.levels) - 1

    def path(self, index: int) -> list[tuple[bytes, int, int, bool]]:
        out = []
        i = index
        for hs, A, B in self.levels[:-1]:
            sib = i ^ 1
            out.append((hs[sib], A[sib], B[sib], sib > i))
            i //= 2
        return out


def sum_verify(leaf: bytes, a: int, b: int, path, root: tuple[bytes, int, int]) -> bool:
    h, sa, sb = _sum_leaf(leaf, a, b), a, b
    for sh, xa, xb, right in path:
        if right:
            h = _sum_node(h, sa, sb, sh, xa, xb)
        else:
            h = _sum_node(sh, xa, xb, h, sa, sb)
        sa += xa
        sb += xb
    return hmac.compare_digest(h, root[0]) and sa == root[1] and sb == root[2]


# --------------------------------------------------------------------------
# selective-disclosure opening
# --------------------------------------------------------------------------
@dataclass
class Opening:
    rid: str
    revealed: dict            # field index -> (value, salt)
    hidden: dict              # field index -> commitment
    in_label: int
    comp_label: int
    path: list

    def size_bytes(self) -> int:
        n = len(self.rid.encode())
        n += sum(1 + len(v.encode()) + len(s) for v, s in self.revealed.values())
        n += sum(1 + len(c) for c in self.hidden.values())
        n += 8                                   # two 32-bit labels
        n += sum(HASH_LEN + 8 + 1 for _ in self.path)
        return n


def make_opening(committer: Committer, rid: str, values: Sequence[str], reveal: Sequence[int],
                 in_label: int, comp_label: int, path) -> Opening:
    rev, hid = {}, {}
    for f, v in enumerate(values):
        s = committer.salt(rid, f)
        if f in reveal:
            rev[f] = (v, s)
        else:
            hid[f] = commit_field(s, committer._fb[f], v)
    return Opening(rid, rev, hid, int(in_label), int(comp_label), path)


def verify_opening(op: Opening, fields: Sequence[str], root, label_fn) -> bool:
    """Recompute leaf from the opening, check the sum path, and check the labels.

    label_fn(revealed_values: dict[name, value]) -> (in_scope, compliant)
    Returns True if the opening is consistent (labels truthful)."""
    cs = []
    for f in range(len(fields)):
        if f in op.revealed:
            v, s = op.revealed[f]
            cs.append(commit_field(s, fields[f].encode(), v))
        else:
            cs.append(op.hidden[f])
    leaf = leaf_from_commitments(cs)
    if not sum_verify(leaf, op.in_label, op.comp_label, op.path, root):
        return False
    vals = {fields[f]: op.revealed[f][0] for f in op.revealed}
    a, b = label_fn(vals)
    return (int(a), int(b)) == (op.in_label, op.comp_label)
