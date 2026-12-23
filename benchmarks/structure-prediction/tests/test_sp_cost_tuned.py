# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Tuned rows (sp-cost/1.4, #138): tuning flags and the port commit separate platforms."""

import json

import pytest
from test_sp_profile_cost import TARGETS, write_result

import harness.cost_table as ct
from harness.schema import COST_COLUMNS, COST_SCHEMA


def _patch_manifests(root, env=None, rev=None, **extra):
    for p in root.rglob("manifest.json"):
        m = json.loads(p.read_text())
        if env is not None:
            m["env"] = env
        if rev is not None:
            m["git_commits"] = {"boltz-neuron": rev, "this-repo": "f" * 40}
        m.update(extra)
        p.write_text(json.dumps(m))


def _trn2(root, env=None, rev="a" * 40, model_s=10.0):
    for s in (0, 1):
        write_result(root, "T1", s, model_s=model_s)
        write_result(root, "T2", s, model_s=model_s, tokens=200)
    _patch_manifests(root, env=env, rev=rev)


def _g7e(root, env=None, model_s=8.0):
    for s in (0, 1):
        for tid, tok in (("T1", 100), ("T2", 200)):
            write_result(root, tid, s, backend="gpu", lnc=None, workers=1, tokens=tok,
                         model_s=model_s, inst="g7e.2xlarge", od=3.6, spot=2.0)  # fmt: skip
    _patch_manifests(root, env=env)


def _means(rows):
    return {r["platform"]: r for r in rows if r["target_id"] == "__mean__"}


def test_tuning_flags_canonical_and_off_values():
    env = {
        "BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1",
        "BOLTZ_NEURON_FUSED_STEP": " fp32 ",
        "BOLTZ_NEURON_K24_TILE": "128",
        "BOLTZ_NEURON_CAST_ONCE": "off",
        "BOLTZ_NEURON_TRIMUL_LAYOUT": "0",
        "BOLTZ_FIX_SKIP_NULL_GUIDANCE": "false",
        # the port's own settings and diagnostics are not tuning
        "BOLTZ_NEURON_ATOM_GRAPH_BREAK": "1",
        "BOLTZ_FIX_MAX_PARALLEL_SAMPLES": "1",
        "BOLTZ_NEURON_PROFILE": "1",
        "NEURON_RT_VISIBLE_CORES": "0",
        "NEURON_CC_FLAGS": "--auto-cast none",
        "TORCH_NEURONX_NEFF_CACHE_DIR": "/c",
        "BOLTZ_NEURON_FUSED_STEPX": "1",  # an exact name is not a prefix
    }
    t = ct.tuning_of(env)
    assert t == (
        "BOLTZ_NEURON_FUSED_STEP=fp32 BOLTZ_NEURON_K24_TILE=128 "
        "BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1"
    )
    assert (
        ct.tuning_label(t) == " tuned[FUSED_STEP=fp32,K24_TILE=128,SKIP_NULL_GUIDANCE]"
    )
    assert ct.tuning_of({}) == "" and ct.tuning_label("") == ""
    # the port's flags never tune a GPU row (the port is not loaded on stock Boltz)
    gpu_env = {
        "BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1",
        "BOLTZ_FIX_SKIP_NULL_GUIDANCE": "1",
    }
    assert ct.tuning_of(gpu_env, "gpu") == "BOLTZ_FIX_SKIP_NULL_GUIDANCE=1"


def test_port_defaults_tune_only_at_another_value():
    base = {"BOLTZ_NEURON_TRIMUL_NKI": "fused"}
    # the port's own default (K62 on, the stock trimul MSA / tail paths) is as published
    k62 = {**base, "BOLTZ_NEURON_K62": "1", "BOLTZ_NEURON_K62_MAX_N": "512",
           "BOLTZ_NEURON_TRIMUL_NKI_MSA": "stock", "BOLTZ_NEURON_TRIMUL_NKI_TAIL": "Stock"}  # fmt: skip
    assert ct.tuning_of(k62) == "BOLTZ_NEURON_TRIMUL_NKI=fused"
    # turning a default off, or another value, is tuning: K62=0 is labelled, not dropped
    w11 = {**base, "BOLTZ_NEURON_K62": "0", "BOLTZ_NEURON_TRIMUL_NKI_MSA": "nki",
           "BOLTZ_NEURON_K62_MAX_N": "0"}  # fmt: skip
    t = ct.tuning_of(w11)
    assert t == (
        "BOLTZ_NEURON_K62=0 BOLTZ_NEURON_K62_MAX_N=0 BOLTZ_NEURON_TRIMUL_NKI=fused "
        "BOLTZ_NEURON_TRIMUL_NKI_MSA=nki"
    )
    assert (
        ct.tuning_label(t)
        == " tuned[K62=0,K62_MAX_N=0,TRIMUL_NKI=fused,TRIMUL_NKI_MSA=nki]"
    )
    # a gate spec reads the same way, so it matches its row
    assert ct._gate_tuning(
        {"tuning": "BOLTZ_NEURON_K62=1 BOLTZ_NEURON_TRIMUL_NKI=fused"}
    ) == (ct.tuning_of(k62))
    spec = "BOLTZ_NEURON_K62=0,BOLTZ_NEURON_K62_MAX_N=0,BOLTZ_NEURON_TRIMUL_NKI=fused,BOLTZ_NEURON_TRIMUL_NKI_MSA=nki"  # noqa: E501
    assert ct._gate_tuning({"tuning": spec}) == t


def test_transition_nki_and_rstd_are_tuning():
    # window 13: the glue row (fused NKI pair transition, GpSimd rstd) must not be labelled as
    # the plain K-62 row; the rstd module default (act) is as published
    base = {"BOLTZ_NEURON_TRIMUL_NKI": "fused", "BOLTZ_NEURON_K62": "1"}
    assert ct.tuning_of({**base, "BOLTZ_NEURON_TRIMUL_NKI_RSTD": "act"}) == (
        "BOLTZ_NEURON_TRIMUL_NKI=fused"
    )
    glue = {
        **base,
        "BOLTZ_NEURON_TRANSITION_NKI": "1",
        "BOLTZ_NEURON_TRIMUL_NKI_RSTD": "gps",
    }
    t = ct.tuning_of(glue)
    assert t == (
        "BOLTZ_NEURON_TRANSITION_NKI=1 BOLTZ_NEURON_TRIMUL_NKI=fused "
        "BOLTZ_NEURON_TRIMUL_NKI_RSTD=gps"
    )
    assert (
        ct.tuning_label(t)
        == " tuned[TRANSITION_NKI,TRIMUL_NKI=fused,TRIMUL_NKI_RSTD=gps]"
    )
    assert ct.tuning_of({**base, "BOLTZ_NEURON_TRANSITION_NKI": "0"}) == (
        "BOLTZ_NEURON_TRIMUL_NKI=fused"
    )


def test_runs_differing_only_in_port_defaults_are_separate_platforms(tmp_path):
    # window 12: the K-62 rows ran before the window-11 rows (K62=0, NKI MSA trimul); the
    # later runs must not supersede the earlier ones as the same platform
    base = {"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1", "BOLTZ_NEURON_TRIMUL_NKI": "fused"}
    _trn2(tmp_path / "k62", model_s=9.0, env={**base, "BOLTZ_NEURON_K62": "1"})
    _trn2(tmp_path / "w11", env={**base, "BOLTZ_NEURON_K62": "0",
                                  "BOLTZ_NEURON_TRIMUL_NKI_MSA": "nki"})  # fmt: skip
    means = _means(ct.build_rows(tmp_path, TARGETS, {}, {}))
    k62 = "trn2.3xlarge neuron LNC=2 x4 tuned[SKIP_NULL_GUIDANCE,TRIMUL_NKI=fused]"
    w11 = (
        "trn2.3xlarge neuron LNC=2 x4 "
        "tuned[K62=0,SKIP_NULL_GUIDANCE,TRIMUL_NKI=fused,TRIMUL_NKI_MSA=nki]"
    )
    assert sorted(means) == sorted([k62, w11])
    assert means[k62]["dl_s_per_structure"] == pytest.approx(9.0 / 4)
    assert means[w11]["dl_s_per_structure"] == pytest.approx(10.0 / 4)


def test_tuned_rows_are_separate_labelled_primary_platforms(tmp_path):
    _trn2(tmp_path / "plain")
    _trn2(tmp_path / "tuned", model_s=8.0, env={
        "BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1", "BOLTZ_NEURON_FUSED_STEP": "fp32",
        "NEURON_LOGICAL_NC_CONFIG": "2"})  # fmt: skip
    _trn2(tmp_path / "off", env={"BOLTZ_NEURON_CAST_ONCE": "0"})  # off = as published
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    plain, tuned = (
        "trn2.3xlarge neuron LNC=2 x4",
        "trn2.3xlarge neuron LNC=2 x4 tuned[FUSED_STEP=fp32,SKIP_NULL_GUIDANCE]",
    )
    assert sorted({r["platform"] for r in rows}) == [plain, tuned]
    means = _means(rows)
    assert means[tuned]["dl_s_per_structure"] == pytest.approx(8.0 / 4)  # never merged
    assert means[tuned]["ran"] is True  # a tuned row is a primary row: it gets a mean
    t1 = next(r for r in rows if r["platform"] == tuned and r["target_id"] == "T1")
    assert t1["tuning"] == (
        "BOLTZ_NEURON_FUSED_STEP=fp32 BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1"
    )
    assert t1["port_rev"] == "aaaaaaa" and means[tuned]["tuning"] == t1["tuning"]
    p1 = next(r for r in rows if r["platform"] == plain and r["target_id"] == "T1")
    assert p1["tuning"] is None and p1["port_rev"] == "aaaaaaa"
    # the off-valued run is the same platform as the plain one (one result per seed kept)
    assert p1["seeds"] == "0,1" and "2 superseded run(s) not used" in p1["note"]
    assert set(t1) == set(COST_COLUMNS) and t1["schema"] == COST_SCHEMA == "sp-cost/1.5"
    out = tmp_path / "c.csv"
    ct.write_csv(rows, out)
    assert out.read_text().splitlines()[0].endswith(",port_rev,tuning,price_share")


def test_shared_gpu_tuned_label_and_tuning_from_the_result_env(tmp_path):
    for s in (0, 1):
        write_result(tmp_path, "T1", s, backend="gpu", lnc=None, workers=2,
                     inst="g7e.2xlarge")  # fmt: skip
    for res in tmp_path.rglob("result.json"):  # set by the harness for the child only
        d = json.loads(res.read_text())
        d["env"] = {"CUDA_VISIBLE_DEVICES": "0", "BOLTZ_FIX_SKIP_NULL_GUIDANCE": "1"}
        res.write_text(json.dumps(d))
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    assert {r["platform"] for r in rows} == {
        "g7e.2xlarge gpu x2 (shared GPU) tuned[SKIP_NULL_GUIDANCE]"
    }
    assert {r["port_rev"] for r in rows} == {None}  # no port on a GPU row


def test_port_commit_separates_rows_and_is_named_only_when_needed(tmp_path):
    _trn2(tmp_path / "w3", rev="7cf0121" + "0" * 33, model_s=20.0)
    _trn2(tmp_path / "w9", rev="07d5e7f" + "0" * 33)
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    means = _means(rows)
    assert sorted(means) == [
        "trn2.3xlarge neuron LNC=2 x4 port=07d5e7f",
        "trn2.3xlarge neuron LNC=2 x4 port=7cf0121",
    ]
    assert means["trn2.3xlarge neuron LNC=2 x4 port=07d5e7f"][
        "dl_s_per_structure"
    ] == pytest.approx(2.5)
    # one commit per platform (the usual table): the label is unchanged
    only = ct.build_rows(tmp_path / "w9", TARGETS, {}, {})
    assert {r["platform"] for r in only} == {"trn2.3xlarge neuron LNC=2 x4"}


def test_gate_matches_tuning(tmp_path):
    _trn2(tmp_path / "plain")
    _trn2(tmp_path / "tuned", env={"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1"})
    g = {"method": "calibrated/3", "phase_pass": True, "reasons": [], "cap_exceeded": [], "incomplete": [],
         "acc": {"variant": "", "backend": "neuron", "diffusion_samples": "1", "lnc": "2"}}  # fmt: skip
    plain, tuned = (
        "trn2.3xlarge neuron LNC=2 x4",
        "trn2.3xlarge neuron LNC=2 x4 tuned[SKIP_NULL_GUIDANCE]",
    )
    # an untuned gate never labels the tuned row
    m = _means(ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[g]))
    assert m[plain]["accuracy_gate"] == "calibrated/3 PASS"
    assert m[tuned]["accuracy_gate"] is None
    # a gate naming the tuning covers that row only; the spec forms are equivalent
    fail = {**g, "phase_pass": False, "reasons": ["incomplete: T2"]}
    for spec in (
        {"tuning": ["BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1"]},
        {"tuning": "BOLTZ_NEURON_SKIP_NULL_GUIDANCE"},
        {"tuning": {"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1"}},
        {"acc": {**g["acc"], "tuning": "BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1"}},
    ):
        m = _means(ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[{**fail, **spec}]))
        assert m[tuned]["accuracy_gate"].startswith("calibrated/3 FAIL: incomplete")
        assert m[plain]["accuracy_gate"] is None
    # a different tuning does not match
    other = {
        **g,
        "tuning": ["BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1", "BOLTZ_NEURON_CAST_ONCE=1"],
    }
    m = _means(ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[other]))
    assert m[tuned]["accuracy_gate"] is None and m[plain]["accuracy_gate"] is None


def test_gate_naming_an_instance_type_covers_that_type_only(tmp_path):
    _g7e(tmp_path / "g7e")
    for s in (0, 1):  # a second GPU type with the same settings
        for tid, tok in (("T1", 100), ("T2", 200)):
            write_result(tmp_path / "p5", tid, s, backend="gpu", lnc=None, workers=1, tokens=tok,
                         model_s=7.0, inst="p5.4xlarge", od=6.9, spot=None)  # fmt: skip
    g = {"method": "calibrated/3", "phase_pass": True, "reasons": [], "cap_exceeded": [], "incomplete": [],
         "acc": {"variant": "", "backend": "gpu", "diffusion_samples": "1"}}  # fmt: skip
    g7e, p5 = "g7e.2xlarge gpu", "p5.4xlarge gpu"
    # without an instance type a gate covers both GPUs (older gate files still attach)
    m = _means(ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[g]))
    assert m[g7e]["accuracy_gate"] == m[p5]["accuracy_gate"] == "calibrated/3 PASS"
    # naming one covers that type only, at the top level or in the accuracy filter
    for named in ({**g, "instance_type": "p5.4xlarge"},
                  {**g, "acc": {**g["acc"], "instance_type": "p5.4xlarge"}}):  # fmt: skip
        m = _means(ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[named]))
        assert m[p5]["accuracy_gate"] == "calibrated/3 PASS"
        assert m[g7e]["accuracy_gate"] is None
    # each type then takes its own verdict
    fail = {
        **g,
        "instance_type": "g7e.2xlarge",
        "phase_pass": False,
        "reasons": ["incomplete: T2"],
    }
    m = _means(ct.build_rows(tmp_path, TARGETS, {}, {},
                             gates=[{**g, "instance_type": "p5.4xlarge"}, fail]))  # fmt: skip
    assert m[p5]["accuracy_gate"] == "calibrated/3 PASS"
    assert m[g7e]["accuracy_gate"].startswith("calibrated/3 FAIL")


def test_comparison_reference_stays_stock_gpu(tmp_path):
    _g7e(tmp_path / "g")
    _g7e(tmp_path / "gt", env={"BOLTZ_FIX_SKIP_NULL_GUIDANCE": "1"}, model_s=6.0)
    _trn2(tmp_path / "t")
    _trn2(tmp_path / "tt", env={"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1"}, model_s=8.0)
    rows = ct.apply_obtainable(ct.build_rows(tmp_path, TARGETS, {}, {}))
    comp = {c["platform"]: c for c in ct.comparison(rows)}
    assert {c["reference"] for c in comp.values()} == {"g7e.2xlarge gpu"}
    assert sorted(comp) == [
        "g7e.2xlarge gpu tuned[SKIP_NULL_GUIDANCE]",
        "trn2.3xlarge neuron LNC=2 x4",
        "trn2.3xlarge neuron LNC=2 x4 tuned[SKIP_NULL_GUIDANCE]",
    ]
    assert comp["g7e.2xlarge gpu tuned[SKIP_NULL_GUIDANCE]"][
        "cost_ratio"
    ] == pytest.approx(6.0 / 8.0)
    # tuned against tuned when asked for
    ref = "g7e.2xlarge gpu tuned[SKIP_NULL_GUIDANCE]"
    c = next(
        c
        for c in ct.comparison(rows, ref)
        if c["platform"] == "trn2.3xlarge neuron LNC=2 x4 tuned[SKIP_NULL_GUIDANCE]"
    )
    assert c["reference"] == ref and c["s_per_structure"] == pytest.approx(2.0)


def test_batch_columns_use_directory_runs_with_the_same_tuning(tmp_path):
    _trn2(tmp_path / "plain")
    _trn2(tmp_path / "tuned", env={"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1"})
    for s in (0, 1):
        d = tmp_path / "dir" / f"s{s}"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "instance": {"instance_type": "trn2.3xlarge"},
            "prices": {"on_demand": {"usd_per_hour": 4.0}, "spot": {"usd_per_hour": 1.0}},
            "env": {"BOLTZ_NEURON_SKIP_NULL_GUIDANCE": "1"}}))  # fmt: skip
        (d / "directory.json").write_text(json.dumps({
            "backend": "neuron", "lnc": 2, "workers": 4, "diffusion_samples": 1, "seed": s,
            "atom_graph_break": None, "max_parallel_samples": None, "status": "measured",
            "group_wall_s": 100.0, "n_targets": 2, "manifest_path": "manifest.json"}))  # fmt: skip
    stages = [{"instance_type": "trn2.3xlarge", "stages": {}},
              {"instance_type": "r7a.48xlarge", "stages": {}}]  # fmt: skip
    msa_cpu = {"host_instance_type": "r7a.48xlarge"}
    m = _means(ct.build_rows(tmp_path, TARGETS, {}, msa_cpu, stages))
    assert (
        m["trn2.3xlarge neuron LNC=2 x4 tuned[SKIP_NULL_GUIDANCE]"]["batch_targets"]
        == 2
    )
    assert m["trn2.3xlarge neuron LNC=2 x4"]["batch_targets"] is None


def _p5en(root, visible, model_s=6.0, vcpus=192, pinned=24):
    for s in (0, 1):
        for tid, tok in (("T1", 100), ("T2", 200)):
            write_result(root, tid, s, backend="gpu", lnc=None, workers=4, tokens=tok,
                         model_s=model_s, inst="p5en.48xlarge", od=80.0, spot=40.0)  # fmt: skip
    gpus = [{"name": "NVIDIA H200", "memory": "143771 MiB", "driver": "580", "bus": str(i)}
            for i in range(8)]  # fmt: skip
    _patch_manifests(
        root,
        accelerator={
            "kind": "gpu",
            "gpus": gpus,
            "device_count": 8,
            "visible_devices": visible,
        },
        host={"vcpus": vcpus, "cpu_affinity": pinned, "ram_gib": 2000.0},
    )


def test_one_gpu_of_a_multi_gpu_box_is_priced_at_its_share(tmp_path):
    """#162: one row per H200 of a p5en.48xlarge is 1/8 of its price, as a p5.4xlarge is 1 H100."""
    _p5en(tmp_path / "g3", "3")
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    t1 = next(r for r in rows if r["target_id"] == "T1")
    assert t1["platform"] == "p5en.48xlarge gpu x4 (shared GPU) share=0.125"
    assert t1["price_share"] == 0.125
    assert t1["price_od_usd_per_h"] == pytest.approx(10.0)
    assert t1["price_spot_usd_per_h"] == pytest.approx(5.0)
    assert t1["dl_usd_per_structure_od"] == pytest.approx(
        t1["dl_s_per_structure"] * 10.0 / 3600
    )
    assert "priced at 1/8 of the instance (1 of 8 GPUs, 24 of 192 vCPUs)" in t1["note"]
    mean = _means(rows)["p5en.48xlarge gpu x4 (shared GPU) share=0.125"]
    assert mean["price_share"] == 0.125


@pytest.mark.parametrize("visible", [None, "0,1,2,3,4,5,6,7"])
def test_all_gpus_visible_is_the_whole_instance(tmp_path, visible):
    _p5en(tmp_path, visible)
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    t1 = next(r for r in rows if r["target_id"] == "T1")
    assert t1["platform"] == "p5en.48xlarge gpu x4 (shared GPU)"
    assert t1["price_share"] == 1.0 and t1["price_od_usd_per_h"] == pytest.approx(80.0)
    assert "priced at" not in (t1["note"] or "")


def test_share_rows_and_whole_instance_rows_are_separate_platforms(tmp_path):
    _p5en(tmp_path / "lane", "2")
    _p5en(tmp_path / "whole", None)
    assert sorted(_means(ct.build_rows(tmp_path, TARGETS, {}, {}))) == [
        "p5en.48xlarge gpu x4 (shared GPU)",
        "p5en.48xlarge gpu x4 (shared GPU) share=0.125",
    ]
