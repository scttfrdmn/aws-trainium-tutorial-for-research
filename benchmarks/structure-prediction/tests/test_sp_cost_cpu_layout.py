# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
import json

from test_sp_profile_cost import TARGETS, write_result

import harness.cost_table as ct


def test_uneven_spread_cpu_sets_are_a_separate_labelled_platform(tmp_path):
    """#114: spread differs from floor only when the vCPUs don't divide evenly."""
    groups = {
        "floor8": ("floor", [f"{i}-{i}" for i in range(8)]),
        "spread8": (
            "spread",
            ["0-1", "2-3", "4-5", "6-7", "8-8", "9-9", "10-10", "11-11"],
        ),
        "spread4": ("spread", ["0-2", "3-5", "6-8", "9-11"]),  # same sets as floor
    }
    for name, (layout, cpus) in groups.items():
        w = len(cpus)
        for s in (0, 1):
            write_result(tmp_path / name, "T1", s, lnc=1 if w == 8 else 2, workers=w)
        for grp in {p.parent.parent for p in (tmp_path / name).rglob("result.json")}:
            (grp / "group.json").write_text(
                json.dumps({"cpu_layout": layout, "cpu_sets": cpus})
            )
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    plats = sorted({r["platform"] for r in rows if r["target_id"] == "T1"})
    assert plats == ["trn2.3xlarge neuron LNC=1 x8", "trn2.3xlarge neuron LNC=1 x8 cpus=spread",
                     "trn2.3xlarge neuron LNC=2 x4"]  # fmt: skip
