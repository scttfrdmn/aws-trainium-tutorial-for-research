# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Instance prices fetched now, for runs whose manifests could not record them (#75).

    python -m harness.prices fetch --instance g7e.2xlarge@us-east-2 \
        --instance trn2.3xlarge@sa-east-1 --out results/prices.json

Per instance type and region, each fetched live and never hard-coded:
* on_demand:      Price List API (Linux, shared tenancy), $/h;
* spot:           the time-weighted median Linux/UNIX spot price over the last 7 days in each
                  AZ, and the lowest of those (with its AZ). A single reading can be an
                  outlier: on 2026-11-30 g7e.2xlarge was $0.53/h in us-west-2b against
                  $1.57-2.15/h in the other zones. The lowest latest reading is kept beside it
                  under "latest";
* capacity_block: the cheapest 24 h Capacity Block offering, as an effective $/h (upfront fee /
                  hours; assumes the whole block is used).
A price that is not offered (trn2.3xlarge has no on-demand or spot) is null with the reason
under "errors". `harness.cost_table --prices` uses this file where a run manifest has no price,
and records which source each row used.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from harness.manifest import _try, capacity_block_price, on_demand_price

PRICES_SCHEMA = (
    "sp-prices/1.1"  # 1.1: spot is a 7-day median (was the lowest latest reading)
)
SPOT_WINDOW = dt.timedelta(days=7)


def _spot_history(
    ec2: Any, instance_type: str, start: dt.datetime, end: dt.datetime
) -> list[dict[str, Any]]:
    """Every Linux/UNIX spot price record in [start, end], all pages."""
    recs: list[dict[str, Any]] = []
    token = None
    while True:
        kw: dict[str, Any] = {
            "InstanceTypes": [instance_type],
            "ProductDescriptions": ["Linux/UNIX"],
            "StartTime": start,
            "EndTime": end,
            "MaxResults": 1000,
        }
        if token:
            kw["NextToken"] = token
        resp = ec2.describe_spot_price_history(**kw)
        recs += resp.get("SpotPriceHistory", [])
        token = resp.get("NextToken")
        if not token:
            return recs


def _as_dt(t: Any) -> dt.datetime:
    return t if isinstance(t, dt.datetime) else dt.datetime.fromisoformat(str(t))


def weighted_median(segments: Sequence[tuple[float, float]]) -> float:
    """Median of (value, weight) pairs: the lowest value with at least half the weight at or below it."""
    total = sum(w for _, w in segments)
    acc = 0.0
    ordered = sorted(segments)
    for v, w in ordered:
        acc += w
        if acc >= total / 2:
            return v
    return ordered[-1][0]


def spot_median(
    ec2: Any, instance_type: str, now: dt.datetime, window: dt.timedelta = SPOT_WINDOW
) -> dict[str, Any]:
    """Time-weighted median spot price per AZ over `window`; the lowest AZ's, plus the latest.

    Each record holds from its timestamp until the next record in the same AZ (or now), clipped
    to the window.
    """
    start = now - window
    by_az: dict[str, list[tuple[dt.datetime, float]]] = defaultdict(list)
    for rec in _spot_history(ec2, instance_type, start, now):
        by_az[rec["AvailabilityZone"]].append(
            (_as_dt(rec["Timestamp"]), float(rec["SpotPrice"]))
        )
    medians: dict[str, float] = {}
    latest: dict[str, tuple[dt.datetime, float]] = {}
    for az, recs in by_az.items():
        recs.sort()
        segs = []
        for k, (t, price) in enumerate(recs):
            a = max(t, start)
            b = min(recs[k + 1][0] if k + 1 < len(recs) else now, now)
            if b > a:
                segs.append((price, (b - a).total_seconds()))
        if segs:
            medians[az] = weighted_median(segs)
        latest[az] = recs[-1]
    if not medians:
        raise ValueError(f"no spot price history for {instance_type}")
    az = min(medians, key=lambda z: medians[z])
    lo = min(latest, key=lambda z: latest[z][1])
    return {
        "usd_per_hour": medians[az],
        "availability_zone": az,
        "basis": f"{window.days}-day time-weighted median, lowest AZ",
        "window_days": window.days,
        "window_start": start.isoformat(),
        "per_az_median": dict(sorted(medians.items())),
        "latest": {
            "usd_per_hour": latest[lo][1],
            "availability_zone": lo,
            "timestamp": latest[lo][0].isoformat(),
        },
        "source": "ec2:DescribeSpotPriceHistory",
    }


def _one(
    pricing: Any, ec2: Any, itype: str, region: str, t: dt.datetime
) -> dict[str, Any]:
    errors: dict[str, str] = {}
    return {
        "instance_type": itype,
        "region": region,
        "on_demand": _try(
            errors, "on_demand", lambda: on_demand_price(pricing, itype, region)
        ),
        "spot": _try(errors, "spot", lambda: spot_median(ec2, itype, t)),
        "capacity_block": _try(
            errors, "capacity_block", lambda: capacity_block_price(ec2, itype)
        ),
        "errors": errors,
    }


def fetch(
    instances: Sequence[str],
    *,
    pricing: Any = None,
    ec2_for: Callable[[str], Any] | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
) -> dict[str, Any]:
    """Prices for each 'type@region'."""
    if pricing is None or ec2_for is None:
        import boto3

        pricing = pricing or boto3.client("pricing", region_name="us-east-1")
        ec2_for = ec2_for or (lambda r: boto3.client("ec2", region_name=r))
    t = now()
    out: dict[str, Any] = {
        "schema": PRICES_SCHEMA,
        "fetched_at": t.isoformat(),
        "prices": {},
    }
    for spec in instances:
        itype, _, region = spec.partition("@")
        if not region:
            raise ValueError(f"expected TYPE@REGION, got {spec!r}")
        out["prices"][spec] = _one(pricing, ec2_for(region), itype, region, t)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="harness.prices")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("fetch")
    pf.add_argument("--instance", action="append", required=True, metavar="TYPE@REGION")
    pf.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args(argv)
    doc = fetch(ns.instance)
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(doc, indent=2) + "\n")
    for spec, p in doc["prices"].items():
        cols = [
            f"{k} {p[k]['usd_per_hour']:.4f}" if p[k] else f"{k} —"
            for k in ("on_demand", "spot", "capacity_block")
        ]
        lat = (p["spot"] or {}).get("latest")
        if lat:
            cols.append(
                f"spot latest {lat['usd_per_hour']:.4f} ({lat['availability_zone']})"
            )
        print(spec, "|", ", ".join(cols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
