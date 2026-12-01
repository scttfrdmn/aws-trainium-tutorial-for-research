# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Obtainable price basis (sp-cost/1.3): on-demand where offered, else Capacity Block; never spot."""

import json

import pytest
from test_sp_profile_cost import TARGETS, write_result

import harness.cost_table as ct


def _rows(tmp_path):
    for s in (0, 1):
        # g7e: on-demand 3.6 $/h, spot 2.0; 4 workers, 8 s per prediction -> 2 s/structure
        write_result(tmp_path / "g", "T1", s, backend="gpu", lnc=None, model_s=8.0,
                     inst="g7e.2xlarge", od=3.6, spot=2.0)  # fmt: skip
        write_result(tmp_path / "g", "T2", s, backend="gpu", lnc=None, model_s=8.0,
                     tokens=200, inst="g7e.2xlarge", od=3.6, spot=2.0)  # fmt: skip
        # trn2: Capacity Blocks only (no on-demand), a nominal spot price in the manifest
        write_result(tmp_path / "t", "T1", s, model_s=10.0, od=None, spot=1.5)
        write_result(
            tmp_path / "t", "T2", s, model_s=10.0, tokens=200, od=None, spot=1.5
        )
    for p in (tmp_path / "t").rglob("manifest.json"):
        m = json.loads(p.read_text())
        m["prices"]["capacity_block"] = {"usd_per_hour": 2.4}
        p.write_text(json.dumps(m))
    return ct.apply_obtainable(ct.build_rows(tmp_path, TARGETS, {}, {}))


def test_obtainable_basis_and_no_spot_for_capacity_block_only(tmp_path):
    rows = _rows(tmp_path)
    g = next(r for r in rows if r["target_id"] == "T1" and r["backend"] == "gpu")
    t = next(r for r in rows if r["target_id"] == "T1" and r["backend"] == "neuron")
    assert g["obtainable_basis"] == "on_demand"
    assert g["dl_usd_per_structure_obtainable"] == pytest.approx(2.0 * 3.6 / 3600)
    assert (
        g["dl_usd_per_structure_spot"] is not None
    )  # g7e keeps its (secondary) spot column
    assert t["obtainable_basis"] == "capacity_block"
    assert t["dl_usd_per_structure_obtainable"] == pytest.approx(2.5 * 2.4 / 3600)
    assert t["dl_usd_per_structure_spot"] is None and t["price_spot_usd_per_h"] is None
    assert ct.CB_ONLY_NOTE in t["note"]
    tm = next(
        r for r in rows if r["target_id"] == "__mean__" and r["backend"] == "neuron"
    )
    assert (
        tm["obtainable_basis"] == "capacity_block"
        and tm["dl_usd_per_structure_spot"] is None
    )


def test_comparison_against_cheapest_gpu_with_breakeven_utilisation(tmp_path):
    comp = ct.comparison(_rows(tmp_path))
    assert len(comp) == 1
    c = comp[0]
    assert c["reference"].startswith("g7e.2xlarge gpu") and c["targets"] == 2
    ratio = (2.5 * 2.4) / (2.0 * 3.6)  # 0.83: cheaper above 83 % use
    assert c["cost_ratio"] == pytest.approx(ratio)
    assert c["breakeven_utilisation"] == pytest.approx(ratio)
    md = ct.comparison_markdown(comp)
    assert (
        "Matched-target comparison" in md and "never" not in md and f"{ratio:.0%}" in md
    )
