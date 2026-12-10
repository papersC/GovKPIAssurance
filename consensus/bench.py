#!/usr/bin/env python3
"""CometBFT commit-latency benchmark for CAPTURE_BATCH transactions (Table: consensus).

For each validator count n and median one-way link delay d, a local n-validator
CometBFT network (built-in kvstore app) is created; every peer link passes
through delay_proxy.py (log-normal delays, sigma 0.5). 120 CAPTURE_BATCH
transactions with a 92-byte payload are submitted at 4 tx/s to rotating
validators with broadcast_tx_commit; the latency from submission to commit of
the last 100 transactions is reported (median / 95th percentile, ms).

Requires the cometbft binary (v0.38.17) on PATH or in consensus/bin/.
All processes are pinned to two CPU cores (taskset) to mirror the 2-core VM
used in the paper. Results: results/consensus.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / "work"
# below the Linux ephemeral port range (32768+) to avoid bind collisions
BASE_P2P, BASE_RPC, BASE_PROXY = 18000, 19000, 20000


def comet() -> str:
    b = HERE / "bin" / "cometbft"
    return str(b) if b.exists() else (shutil.which("cometbft") or sys.exit("cometbft not found"))


def sh(*a, **k):
    return subprocess.run(list(a), check=True, capture_output=True, text=True, **k).stdout


def set_toml(path: Path, section: str, key: str, value: str) -> None:
    lines = path.read_text().splitlines()
    sec = ""
    for i, l in enumerate(lines):
        m = re.match(r"^\[(.+)\]\s*$", l)
        if m:
            sec = m.group(1)
            continue
        if sec == section and re.match(rf"^{re.escape(key)}\s*=", l):
            lines[i] = f"{key} = {value}"
            path.write_text("\n".join(lines) + "\n")
            return
    raise KeyError(f"{section}.{key}")


def _free(port: int) -> bool:
    import socket
    with socket.socket() as so:
        so.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # TIME_WAIT is fine
        try:
            so.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def setup(n: int, d_ms: int, cores: str):
    ports = [BASE_P2P + i for i in range(n)] + [BASE_RPC + i for i in range(n)] + \
            [BASE_PROXY + i * 100 + j for i in range(n) for j in range(n) if i != j]
    busy = [p for p in ports if not _free(p)]
    if busy:
        raise RuntimeError(f"ports in use: {busy[:5]}...; change BASE_* in bench.py")
    WORK.mkdir(exist_ok=True)
    out = WORK / f"n{n}_d{d_ms}"
    if out.exists():
        shutil.rmtree(out)
    sh(comet(), "testnet", "--v", str(n), "--o", str(out), "--populate-persistent-peers=false")
    ids = [sh(comet(), "show-node-id", "--home", str(out / f"node{i}")).strip() for i in range(n)]
    links = []
    for i in range(n):
        cfg = out / f"node{i}" / "config" / "config.toml"
        peers = []
        for j in range(n):
            if j == i:
                continue
            lp = BASE_PROXY + i * 100 + j
            links.append([lp, BASE_P2P + j])
            peers.append(f"{ids[j]}@127.0.0.1:{lp}")
        set_toml(cfg, "", "proxy_app", '"kvstore"')
        set_toml(cfg, "", "moniker", f'"v{i}"')
        set_toml(cfg, "rpc", "laddr", f'"tcp://127.0.0.1:{BASE_RPC + i}"')
        set_toml(cfg, "p2p", "laddr", f'"tcp://127.0.0.1:{BASE_P2P + i}"')
        set_toml(cfg, "p2p", "persistent_peers", f'"{",".join(peers)}"')
        set_toml(cfg, "p2p", "addr_book_strict", "false")
        set_toml(cfg, "p2p", "allow_duplicate_ip", "true")
        set_toml(cfg, "p2p", "pex", "false")
        set_toml(cfg, "consensus", "timeout_commit", '"500ms"')
        set_toml(cfg, "rpc", "max_subscription_clients", "500")
        set_toml(cfg, "rpc", "max_subscriptions_per_client", "50")
        set_toml(cfg, "rpc", "timeout_broadcast_tx_commit", '"30s"')
    spec = out / "proxy.json"
    spec.write_text(json.dumps({"median_ms": d_ms, "sigma": 0.5, "links": links, "seed": n * 1000 + d_ms}))
    procs = [subprocess.Popen(["taskset", "-c", cores, sys.executable, str(HERE / "delay_proxy.py"), str(spec)],
                              stdout=open(out / "proxy.log", "w"), stderr=subprocess.STDOUT)]
    time.sleep(1.0)
    for i in range(n):
        procs.append(subprocess.Popen(["taskset", "-c", cores, comet(), "start", "--home", str(out / f"node{i}")],
                                      stdout=open(out / f"node{i}.log", "w"), stderr=subprocess.STDOUT))
    return out, procs


def rpc(i: int, path: str, timeout=40):
    with urllib.request.urlopen(f"http://127.0.0.1:{BASE_RPC + i}/{path}", timeout=timeout) as r:
        return json.loads(r.read())


def height(i: int) -> int:
    try:
        return int(rpc(i, "status", 5)["result"]["sync_info"]["latest_block_height"])
    except Exception:
        return -1


def payload(k: int) -> str:
    """92-byte CAPTURE_BATCH payload: batch root (hex) = leaf count|agency|capture hour|seq."""
    root = os.urandom(32).hex()
    body = f"{root}=35|DSNY|2023-07-01T{k % 24:02d}|{k:05d}"
    assert len(body) == 92, len(body)
    return body


def run_one(n: int, d_ms: int, n_tx: int, rate: float, cores: str) -> dict:
    out, procs = setup(n, d_ms, cores)
    try:
        t0 = time.time()
        while min(height(i) for i in range(n)) < 3:
            if time.time() - t0 > 180:
                raise RuntimeError("network did not start")
            time.sleep(0.5)
        lat = [None] * n_tx
        ths = []

        def submit(k):
            tx = payload(k)
            node = k % n
            t = time.time()
            try:
                r = rpc(node, "broadcast_tx_commit?tx=" + urllib.parse.quote(f'"{tx}"'), timeout=60)
                ok = "result" in r and int(r["result"]["height"]) > 0
            except Exception:
                ok = False
            lat[k] = (time.time() - t) * 1000 if ok else None

        start = time.time()
        for k in range(n_tx):
            target = start + k / rate
            now = time.time()
            if target > now:
                time.sleep(target - now)
            th = threading.Thread(target=submit, args=(k,))
            th.start()
            ths.append(th)
        for th in ths:
            th.join()
        h_end = height(0)
        # block interval over the measurement window
        times = []
        for h in range(max(2, h_end - 40), h_end + 1):
            try:
                tt = rpc(0, f"block?height={h}")["result"]["block"]["header"]["time"]
                times.append(np.datetime64(tt[:26]))
            except Exception:
                pass
        bi = np.diff(np.array(times)).astype("timedelta64[us]").astype(float) / 1000 if len(times) > 2 else [np.nan]
        last = [x for x in lat[n_tx - 100:]]
        okv = [x for x in last if x is not None]
        return dict(validators=n, median_delay_ms=d_ms, submitted=n_tx, measured=len(last),
                    committed=len(okv), p50_ms=float(np.median(okv)) if okv else np.nan,
                    p95_ms=float(np.percentile(okv, 95)) if okv else np.nan,
                    block_interval_ms=float(np.median(bi)))
    finally:
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validators", default="4,7,10,16")
    ap.add_argument("--delays", default="5,20,50")
    ap.add_argument("--tx", type=int, default=120)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--cores", default="0,1")
    ap.add_argument("--out", default=str(ROOT / "results" / "consensus.csv"))
    a = ap.parse_args()
    rows = []
    import pandas as pd
    ver = sh(comet(), "version").strip()
    for n in map(int, a.validators.split(",")):
        for d in map(int, a.delays.split(",")):
            r = run_one(n, d, a.tx, a.rate, a.cores)
            r["cometbft"] = ver
            print(r, flush=True)
            rows.append(r)
            pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.1f")


if __name__ == "__main__":
    main()
