# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
import json

from test_sp_profile_cost import TARGETS, write_result

import harness.cost_table as ct


def _set_captured(root, iso):
    for m in root.rglob("manifest.json"):
        d = json.loads(m.read_text())
        d["captured_at"] = iso
        m.write_text(json.dumps(d))


def test_superseded_did_not_run_is_ignored(tmp_path):
    """A shard that ran out of memory, then re-run: the measured re-run is the result."""
    write_result(tmp_path / "oom", "T1", 0, status="did-not-run")
    _set_captured(tmp_path / "oom", "2026-11-30T03:40:00+00:00")
    for s in (0, 1):
        write_result(tmp_path / "rerun", "T1", s, model_s=20.0)
    _set_captured(tmp_path / "rerun", "2026-11-30T04:41:00+00:00")
    row = next(
        r for r in ct.build_rows(tmp_path, TARGETS, {}, {}) if r["target_id"] == "T1"
    )
    assert row["ran"] is True and row["seeds"] == "0,1"
    assert row["dl_s_per_structure"] == 5.0
    assert "1 superseded run(s) not used" in row["note"]


def test_latest_measured_run_wins(tmp_path):
    write_result(tmp_path / "old", "T1", 0, model_s=40.0)
    write_result(tmp_path / "old", "T1", 1, model_s=40.0)
    _set_captured(tmp_path / "old", "2026-11-29T05:00:00+00:00")
    write_result(tmp_path / "new", "T1", 1, model_s=20.0)
    _set_captured(tmp_path / "new", "2026-12-01T02:05:00+00:00")
    row = next(
        r for r in ct.build_rows(tmp_path, TARGETS, {}, {}) if r["target_id"] == "T1"
    )
    assert row["ran"] is True and row["seeds"] == "0,1"
    assert row["dl_s_per_structure"] == (40.0 + 20.0) / 2 / 4
