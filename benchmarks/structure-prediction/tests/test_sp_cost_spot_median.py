# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
import json

from test_sp_profile_cost import TARGETS, write_result

import harness.cost_table as ct


def test_median_spot_from_prices_file_replaces_the_run_time_reading(tmp_path):
    """One spot basis for every platform: the prices file's 7-day median, not the run's reading."""
    for s in (0, 1):
        write_result(tmp_path, "T1", s, model_s=20.0, od=4.0, spot=0.53)
    for p in tmp_path.rglob("manifest.json"):
        m = json.loads(p.read_text())
        m["instance"]["region"] = "us-west-2"
        p.write_text(json.dumps(m))
    one = {"spot": {"usd_per_hour": 1.60}}
    med = {"spot": {"usd_per_hour": 1.60, "window_days": 7}}

    def fb(e):
        return {
            "fetched_at": "2026-12-01T00:00:00+00:00",
            "prices": {"trn2.3xlarge@us-west-2": e},
        }

    r = next(
        x
        for x in ct.build_rows(tmp_path, TARGETS, {}, {}, prices=fb(one))
        if x["target_id"] == "T1"
    )
    assert (
        r["price_spot_usd_per_h"] == 0.53 and r["price_source"] == "manifest"
    )  # 1.0 file: fill only
    r = next(
        x
        for x in ct.build_rows(tmp_path, TARGETS, {}, {}, prices=fb(med))
        if x["target_id"] == "T1"
    )
    assert r["price_spot_usd_per_h"] == 1.60 and r["price_od_usd_per_h"] == 4.0
    assert (
        r["price_source"]
        == "manifest + prices.json fetched 2026-12-01 (spot: 7-day median)"
    )
