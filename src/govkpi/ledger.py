"""Hash-chained block store with typed transactions and full chain verification.

This is the in-process stand-in for the permissioned ledger. Ordering of
transactions across validators was benchmarked separately on CometBFT
(see consensus/)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .crypto import H, merkle_root

TX_TYPES = {"CAPTURE_BATCH", "CORRECTION", "DEF_REGISTER", "PUBLISH", "RESTATEMENT", "FINDING"}


def encode_tx(tx: dict) -> bytes:
    """Canonical compact JSON encoding (sorted keys, no whitespace)."""
    if tx.get("type") not in TX_TYPES:
        raise ValueError(f"unknown tx type {tx.get('type')}")
    return json.dumps(tx, sort_keys=True, separators=(",", ":")).encode()


@dataclass
class Block:
    height: int
    prev: bytes
    txs: list
    tx_root: bytes = b""
    hash: bytes = b""

    def header_bytes(self) -> bytes:
        return self.height.to_bytes(8, "big") + self.prev + self.tx_root

    def seal(self) -> None:
        self.tx_root = merkle_root(self.txs)
        self.hash = H(self.header_bytes())


@dataclass
class Ledger:
    block_size: int = 200
    blocks: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    index: dict = field(default_factory=dict)      # (type, key) -> list of tx dicts

    def submit(self, tx: dict, key=None) -> None:
        self.pending.append(encode_tx(tx))
        if key is not None:
            self.index.setdefault((tx["type"], key), []).append(tx)
        if len(self.pending) >= self.block_size:
            self.cut()

    def cut(self) -> None:
        if not self.pending:
            return
        prev = self.blocks[-1].hash if self.blocks else b"\x00" * 32
        b = Block(len(self.blocks), prev, self.pending)
        b.seal()
        self.blocks.append(b)
        self.pending = []

    def lookup(self, ttype: str, key) -> list:
        return self.index.get((ttype, key), [])

    # --- accounting -------------------------------------------------------
    def tx_bytes(self, ttype: str | None = None) -> int:
        n = 0
        for b in self.blocks:
            for t in b.txs:
                if ttype is None or json.loads(t)["type"] == ttype:
                    n += len(t)
        n += sum(len(t) for t in self.pending if ttype is None or json.loads(t)["type"] == ttype)
        return n

    def total_bytes(self) -> int:
        hdr = sum(len(b.header_bytes()) + len(b.hash) for b in self.blocks)
        return hdr + self.tx_bytes()

    def verify_chain(self) -> bool:
        prev = b"\x00" * 32
        for i, b in enumerate(self.blocks):
            if b.height != i or b.prev != prev:
                return False
            if merkle_root(b.txs) != b.tx_root or H(b.header_bytes()) != b.hash:
                return False
            prev = b.hash
        return True
