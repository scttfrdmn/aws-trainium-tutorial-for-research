# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
import datetime as dt
import json

import pytest
from sp_testutil import FakeEC2, FakePricing

from harness import manifest, prices


def test_capacity_block_effective_rate():
    cb = manifest.capacity_block_price(FakeEC2(), "trn2.3xlarge")
    assert cb["usd_per_hour"] == pytest.approx(2.0) and cb["upfront_usd"] == 48.0
    assert cb["hours"] == 24 and cb["availability_zone"] == "sa-east-1a"

    class Empty:
        def describe_capacity_block_offerings(self, **k):
            return {"CapacityBlockOfferings": []}

    with pytest.raises(ValueError, match="no 24 h Capacity Block"):
        manifest.capacity_block_price(Empty(), "g7e.2xlarge")


def test_new_regions_have_price_list_locations():
    for r in ("sa-east-1", "ap-southeast-4"):
        assert r in manifest.REGION_LOCATION


class _SpotEC2(FakeEC2):
    def describe_spot_price_history(self, **kw):
        t0 = dt.datetime(2026, 11, 25, 12, tzinfo=dt.UTC)
        return {"SpotPriceHistory": [
            {"AvailabilityZone": "us-east-2a", "SpotPrice": "2.30", "Timestamp": t0},
            {"AvailabilityZone": "us-east-2a", "SpotPrice": "2.10", "Timestamp": t0 + dt.timedelta(hours=1)},
            {"AvailabilityZone": "us-east-2c", "SpotPrice": "2.17", "Timestamp": t0},
        ]}  # fmt: skip


def test_fetch_records_each_basis_and_why_one_is_missing(tmp_path):
    now = dt.datetime(2026, 11, 25, 14, tzinfo=dt.UTC)
    doc = prices.fetch(["g7e.2xlarge@us-east-2", "trn2.3xlarge@mars-1"], pricing=FakePricing(),
                       ec2_for=lambda r: _SpotEC2(), now=lambda: now)  # fmt: skip
    g = doc["prices"]["g7e.2xlarge@us-east-2"]
    assert (
        g["spot"]["usd_per_hour"] == 2.10
        and g["spot"]["availability_zone"] == "us-east-2a"
    )
    assert (
        g["on_demand"]["usd_per_hour"] > 0
        and g["capacity_block"]["usd_per_hour"] == 2.0
    )
    t = doc["prices"]["trn2.3xlarge@mars-1"]
    assert (
        t["on_demand"] is None and "no Price List location" in t["errors"]["on_demand"]
    )
    assert doc["fetched_at"] == now.isoformat()
    json.dumps(doc)  # serialisable
    with pytest.raises(ValueError):
        prices.fetch(
            ["g7e.2xlarge"], pricing=FakePricing(), ec2_for=lambda r: _SpotEC2()
        )


class _WeekEC2(FakeEC2):
    """Two AZs over a week, two pages. 2b is mostly dear but reads cheap right now."""

    def __init__(self, now):
        super().__init__()
        self.now, self.calls = now, []

    def describe_spot_price_history(self, **kw):
        self.calls.append(kw)
        n = self.now
        h = dt.timedelta(hours=1)
        if "NextToken" not in kw:
            return {"NextToken": "p2", "SpotPriceHistory": [
                {"AvailabilityZone": "x-1a", "SpotPrice": "9.99", "Timestamp": n - dt.timedelta(days=9)},
                {"AvailabilityZone": "x-1a", "SpotPrice": "1.60", "Timestamp": n - dt.timedelta(days=6)},
            ]}  # fmt: skip
        return {"SpotPriceHistory": [
            {"AvailabilityZone": "x-1b", "SpotPrice": "1.90", "Timestamp": n - dt.timedelta(days=7)},
            {"AvailabilityZone": "x-1b", "SpotPrice": "0.53", "Timestamp": n - h},
        ]}  # fmt: skip


def test_spot_is_the_lowest_az_seven_day_median_not_one_reading():
    now = dt.datetime(2026, 11, 30, 6, tzinfo=dt.UTC)
    ec2 = _WeekEC2(now)
    sp = prices.spot_median(ec2, "g7e.2xlarge", now)
    # x-1a: 9.99 for its first day inside the window, then 1.60 for 6 days -> median 1.60
    # x-1b: 1.90 for 7 days less an hour, then 0.53 for the last hour -> median 1.90
    assert sp["per_az_median"] == {"x-1a": 1.60, "x-1b": 1.90}
    assert sp["usd_per_hour"] == 1.60 and sp["availability_zone"] == "x-1a"
    assert sp["latest"] == {"usd_per_hour": 0.53, "availability_zone": "x-1b",
                            "timestamp": (now - dt.timedelta(hours=1)).isoformat()}  # fmt: skip
    assert sp["window_days"] == 7 and len(ec2.calls) == 2  # paginated
    assert ec2.calls[0]["StartTime"] == now - dt.timedelta(days=7)


def test_weighted_median():
    assert prices.weighted_median([(3.0, 1), (1.0, 1), (2.0, 1)]) == 2.0
    assert prices.weighted_median([(1.0, 1), (5.0, 3)]) == 5.0
