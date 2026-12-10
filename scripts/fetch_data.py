#!/usr/bin/env python3
"""Download the NYC 311 extract used in the paper from the NYC Open Data Socrata API.

Dataset: 311 Service Requests from 2010 to Present (erm2-nwe9).
Filter : created_date in calendar year 2023 and agency in {DSNY, DOT, DEP, DPR, DOHMH}.
Fields : the ten fields committed by the capture agent.

Keyset pagination on unique_key (a text column) is used so the download is restartable.
Output : data/raw/nyc311_2023_5agencies.csv  (not committed; see .gitignore)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
AGENCIES = ("DSNY", "DOT", "DEP", "DPR", "DOHMH")
FIELDS = (
    "unique_key", "agency", "complaint_type", "descriptor", "incident_zip",
    "borough", "status", "created_date", "closed_date",
    "resolution_action_updated_date",
)
WHERE = (
    "created_date >= '2023-01-01T00:00:00' AND created_date < '2024-01-01T00:00:00' "
    "AND agency in (" + ",".join(f"'{a}'" for a in AGENCIES) + ")"
)


def fetch_page(after: str, limit: int, token: str | None) -> list[dict]:
    params = {
        "$select": ",".join(FIELDS),
        "$where": f"({WHERE}) AND unique_key > '{after}'",
        "$order": "unique_key",
        "$limit": str(limit),
    }
    url = BASE + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url)
    if token:
        req.add_header("X-App-Token", token)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                text = r.read().decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))
        except Exception as e:  # network hiccups / 5xx
            wait = 10 * (attempt + 1)
            print(f"  retry {attempt+1} after error: {e}; sleeping {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("download failed repeatedly")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/nyc311_2023_5agencies.csv")
    ap.add_argument("--page", type=int, default=50000)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("SOCRATA_APP_TOKEN")  # optional, raises rate limits
    part = out.with_suffix(".part")
    after, n = "", 0
    mode = "w"
    if part.exists():  # resume
        with part.open() as f:
            rows = list(csv.DictReader(f))
        if rows:
            after, n, mode = rows[-1]["unique_key"], len(rows), "a"
    with part.open(mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if mode == "w":
            w.writeheader()
        while True:
            rows = fetch_page(after, args.page, token)
            if not rows:
                break
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
            f.flush()
            n += len(rows)
            after = rows[-1]["unique_key"]
            print(f"  {n:,} rows (last unique_key {after})", flush=True)
            if len(rows) < args.page:
                break
    part.replace(out)
    meta = {"rows": n, "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "where": WHERE, "fields": FIELDS, "source": BASE}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {n:,} rows to {out}")


if __name__ == "__main__":
    main()
