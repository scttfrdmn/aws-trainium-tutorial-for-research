# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from harness import cost_table as ct
from harness import profile_classify as pc
from harness.schema import COST_COLUMNS

FIX = Path(__file__).parent / "fixtures"


def by_class(res):
    return {r["class"]: r for r in res["classes"]}


def test_gpu_trace_classification():
    res = pc.classify_gpu_trace(
        json.loads((FIX / "synthetic_torch_trace.json").read_text())
    )
    c = by_class(res)
    assert res["unit"] == "us"
    expect = {
        "triangle_attention": 80,
        "triangle_multiplication": 60,
        "pairformer_transition": 20,
        "pairformer_other": 10,
        "msa_module": 10,
        "windowed_atom_attention": 25,
        "diffusion_token_transformer": 100,
        "dma_transfer": 15,
        "other": 5,
        "host_glue": 635,
    }
    assert {k: v["time"] for k, v in c.items()} == expect
    assert all(v["attribution"] == "certain" for v in c.values())
    assert sum(v["fraction"] for v in c.values()) == pytest.approx(1.0)


def test_neuron_profile_classification_and_engines():
    res = pc.classify_neuron_profile(
        json.loads((FIX / "synthetic_neuron_profile.json").read_text())
    )
    c = by_class(res)
    ta = c["triangle_attention"]
    assert ta["time"] == 400 and ta["attribution"] == "certain"
    eng = ta["engine_busy_fraction"]
    assert (eng["tensor"], eng["scalar"], eng["vector"]) == (0.25, 0.75, 0.625)
    assert c["triangle_multiplication"]["engine_busy_fraction"]["tensor"] == 1.0
    assert c["pairformer_transition"]["time"] == 50
    assert c["diffusion_token_transformer"]["time"] == 100
    assert c["windowed_atom_attention"]["attribution"] == "heuristic"
    assert c["dma_transfer"]["time"] == 40
    assert c["host_glue"]["time"] == 160
    assert c["other"]["time"] == 10


def test_neuron_field_adapter():
    doc = [{"q": "Tensor", "t0": 0, "dt": 10, "name": "TriangleMultiplicationIncoming"}]
    res = pc.classify_neuron_profile(
        doc,
        {"list": "x", "engine": "q", "start": "t0", "duration": "dt", "label": "name"},
    )
    assert (
        by_class(res)["triangle_multiplication"]["engine_busy_fraction"]["tensor"]
        == 1.0
    )


@pytest.mark.parametrize(
    "stack, cls",
    [
        (
            [
                "Boltz2",
                "PairformerModule",
                "PairformerLayer",
                "TriangleAttentionEndingNode",
            ],
            "triangle_attention",
        ),
        (
            [
                "Boltz2",
                "TemplateV2Module",
                "PairformerNoSeqModule",
                "TriangleMultiplicationIncoming",
            ],
            "triangle_multiplication",
        ),
        (["Boltz2", "MSAModule", "MSALayer", "Transition"], "msa_module"),
        (
            [
                "Boltz2",
                "DiffusionModule",
                "AtomAttentionDecoder",
                "AtomTransformer",
                "DiffusionTransformer",
            ],
            "windowed_atom_attention",
        ),
        (
            [
                "Boltz2",
                "DiffusionModule",
                "DiffusionTransformer",
                "DiffusionTransformerLayer",
            ],
            "diffusion_token_transformer",
        ),
        (["Boltz2", "InputEmbedder"], "other"),
    ],
)
def test_classify_stack_rules(stack, cls):
    assert pc.classify_stack(stack) == cls


def test_profile_cli(tmp_path):
    out = tmp_path / "c.json"
    assert (
        pc.main(
            [
                "neuron",
                "--profile",
                str(FIX / "synthetic_neuron_profile.json"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["unit"] == "ns"


# ---------------------------------------------------------------- cost table
def write_result(
    root,
    tid,
    seed,
    *,
    backend="neuron",
    lnc=2,
    workers=4,
    ds=1,
    status="measured",
    model_s=10.0,
    tokens=100,
    inst="trn2.3xlarge",
    od=4.0,
    spot=1.0,
    variant=None,
):
    d = root / f"{backend}-{lnc}-{ds}-{variant}" / tid / f"s{seed}"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "instance": {"instance_type": inst},
                "prices": {
                    "on_demand": {"usd_per_hour": od},
                    "spot": {"usd_per_hour": spot},
                },
            }
        )
    )
    measured = status == "measured"
    (d / "result.json").write_text(json.dumps({
        "target_id": tid, "seed": seed, "backend": backend, "lnc": lnc, "workers": workers,
        "diffusion_samples": ds, "status": status, "model_s": model_s if measured else None,
        "tokens": tokens, "manifest_path": "manifest.json", "variant": variant,
        "max_msa_seqs": 2048 if variant else None,
    }))  # fmt: skip


TARGETS = {"targets": [
    {"id": "T1", "tokens": 100, "gated": True, "set": "casp14"},
    {"id": "T2", "tokens": 200, "gated": True, "set": "casp14"},
    {"id": "CEIL", "tokens": 1600, "gated": False, "set": "ceiling"},
]}  # fmt: skip


def test_cost_rows_trn2_with_separate_msa_host(tmp_path):
    for s in (0, 1):
        write_result(tmp_path, "T1", s, model_s=10.0 + s * 2)
        write_result(tmp_path, "T2", s, model_s=40.0, tokens=200)
        write_result(tmp_path, "CEIL", s, status="did-not-run", tokens=1600)
    msa_cpu = {
        "host_instance_type": "r7a.48xlarge",
        "per_target_s": {"T1": 60.0, "T2": 120.0},
        "price_od_usd_per_h": 12.0,
        "price_spot_usd_per_h": 3.0,
    }
    rows = ct.build_rows(tmp_path, TARGETS, {}, msa_cpu)
    r1 = next(r for r in rows if r["target_id"] == "T1")
    assert r1["dl_s_per_structure"] == pytest.approx(
        11.0 / 4
    )  # mean of seeds / 4 workers
    assert r1["dl_usd_per_structure_od"] == pytest.approx(11.0 / 4 * 4.0 / 3600)
    assert r1["e2e_usd_per_structure_od"] == pytest.approx(
        11.0 / 4 * 4.0 / 3600 + 60 * 12.0 / 3600
    )
    assert r1["msa_host"] == "r7a.48xlarge"
    assert r1["ceiling_tokens"] == 200
    ceil = next(r for r in rows if r["target_id"] == "CEIL")
    assert ceil["ran"] is False and ceil["dl_s_per_structure"] is None
    mean = next(r for r in rows if r["target_id"] == "__mean__")
    assert mean["dl_s_per_structure"] == pytest.approx((11.0 / 4 + 10.0) / 2)
    assert set(rows[0]) == set(COST_COLUMNS)


def test_cost_row_needs_both_seeds(tmp_path):
    write_result(tmp_path, "T1", 0)
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    r = rows[0]
    assert (
        r["ran"] is False
        and r["dl_usd_per_structure_od"] is None
        and "both seeds" in r["note"]
    )


def test_gpu_msa_billed_on_same_host(tmp_path):
    for s in (0, 1):
        write_result(
            tmp_path,
            "T1",
            s,
            backend="gpu",
            lnc=None,
            workers=None,
            inst="g7e.2xlarge",
            od=3.0,
            spot=1.5,
        )
    rows = ct.build_rows(
        tmp_path,
        TARGETS,
        {"host_instance_type": "g7e.2xlarge", "per_target_s": {"T1": 10.0}},
        {},
    )
    r = rows[0]
    assert r["platform"] == "g7e.2xlarge gpu"
    assert r["e2e_usd_per_structure_spot"] == pytest.approx(
        10.0 * 1.5 / 3600 + 10.0 * 1.5 / 3600
    )


def test_cost_cli_writes_csv_and_markdown(tmp_path):
    for s in (0, 1):
        write_result(tmp_path / "r", "T1", s)
    tj = tmp_path / "t.json"
    tj.write_text(json.dumps(TARGETS))
    assert (
        ct.main(
            [
                "--results",
                str(tmp_path / "r"),
                "--targets",
                str(tj),
                "--out",
                str(tmp_path / "a.csv"),
                "--markdown",
                str(tmp_path / "a.md"),
            ]
        )
        == 0
    )
    head = (tmp_path / "a.csv").read_text().splitlines()[0].split(",")
    assert tuple(head) == COST_COLUMNS
    assert "| **mean** |" in (tmp_path / "a.md").read_text()


def write_directory(
    root,
    seed,
    *,
    backend="neuron",
    lnc=2,
    workers=4,
    ds=1,
    wall=1000.0,
    n=20,
    inst="trn2.3xlarge",
    od=4.0,
    spot=1.0,
):
    d = root / "dir" / f"{backend}-{lnc}-{ds}-s{seed}"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "instance": {"instance_type": inst},
                "prices": {
                    "on_demand": {"usd_per_hour": od},
                    "spot": {"usd_per_hour": spot},
                },
            }
        )
    )
    (d / "directory.json").write_text(
        json.dumps(
            {
                "backend": backend,
                "lnc": lnc,
                "workers": workers,
                "diffusion_samples": ds,
                "seed": seed,
                "n_targets": n,
                "status": "measured",
                "group_wall_s": wall,
                "manifest_path": "manifest.json",
            }
        )
    )


def stages(inst, **st):
    return {
        "instance_type": inst,
        "stages": {k: {"wall_s": v, "rc": 0} for k, v in st.items()},
    }


def test_per_sample_timing_only_and_variant_rows(tmp_path):
    targets = {
        "targets": [
            *TARGETS["targets"],
            {
                "id": "T1047s1",
                "tokens": 232,
                "gated": False,
                "timing_only": True,
                "set": "casp14",
            },
        ]
    }
    for s in (0, 1):
        write_result(tmp_path, "T1", s, ds=5, model_s=50.0, workers=1)
        write_result(tmp_path, "T1047s1", s, ds=5, model_s=30.0, workers=1)
        write_result(
            tmp_path, "T1", s, ds=5, model_s=70.0, workers=1, variant="msa2048"
        )
    rows = ct.build_rows(tmp_path, targets, {}, {})
    t1 = next(r for r in rows if r["target_id"] == "T1" and not r["variant"])
    assert t1["dl_s_per_sample"] == pytest.approx(10.0) and t1[
        "dl_usd_per_sample_od"
    ] == pytest.approx(10.0 * 4.0 / 3600)
    to = next(r for r in rows if r["target_id"] == "T1047s1")
    assert (
        to["timing_only"]
        and "timing only" in to["note"]
        and to["dl_s_per_structure"] == 30.0
    )
    var = next(r for r in rows if r["variant"] == "msa2048")
    assert var["max_msa_seqs"] == 2048 and "secondary" in var["note"]
    means = [r for r in rows if r["target_id"] == "__mean__"]
    assert len(means) == 1  # no mean row for the secondary variant
    assert means[0]["dl_s_per_structure"] == pytest.approx(
        40.0
    )  # T1 and T1047s1, not the variant


def test_batch_columns_bill_stages_and_directory_run(tmp_path):
    for s in (0, 1):
        write_result(tmp_path, "T1", s)
        write_directory(tmp_path, s, wall=1000.0 + 200 * s)
    st = [
        stages("trn2.3xlarge", boot=60.0, cache_restore=120.0, setup=900.0),
        stages(
            "r7a.48xlarge", boot=50.0, db_preload=600.0, msa=1200.0, db_build=7200.0
        ),
    ]
    msa_cpu = {
        "host_instance_type": "r7a.48xlarge",
        "price_od_usd_per_h": 12.0,
        "price_spot_usd_per_h": 3.0,
        "per_target_s": {},
    }
    mean = next(
        r
        for r in ct.build_rows(tmp_path, TARGETS, {}, msa_cpu, st)
        if r["target_id"] == "__mean__"
    )
    billed = (
        60 + 120 + 1100.0
    )  # boot + cache_restore + mean directory wall; setup not billed
    assert (
        mean["batch_billed_s"] == pytest.approx(billed) and mean["batch_targets"] == 20
    )
    expect_od = (
        billed * 4.0 / 3600 + (50 + 600 + 1200) * 12.0 / 3600
    ) / 20  # db_build not billed
    assert mean["batch_e2e_usd_per_structure_od"] == pytest.approx(expect_od)
    with_setup = next(
        r
        for r in ct.build_rows(tmp_path, TARGETS, {}, msa_cpu, st, bill_setup=True)
        if r["target_id"] == "__mean__"
    )
    assert with_setup["batch_billed_s"] == pytest.approx(billed + 900)


def test_batch_columns_name_what_is_missing(tmp_path):
    for s in (0, 1):
        write_result(tmp_path, "T1", s)
    write_directory(tmp_path, 0)
    mean = next(
        r
        for r in ct.build_rows(tmp_path, TARGETS, {}, {}, [])
        if r["target_id"] == "__mean__"
    )
    assert mean["batch_e2e_usd_per_structure_od"] is None
    assert "seeds 0 and 1" in mean["note"] and "stages.json" in mean["note"]


def test_prices_fallback_capacity_block_and_gate_column(tmp_path):
    # #75: the run manifests had no prices (lookup failed on the host); trn2.3xlarge is
    # Capacity-Block-only, so its cost basis is the CB effective $/h.
    for s in (0, 1):
        write_result(tmp_path, "T1", s, model_s=20.0, od=None, spot=None)
        write_result(tmp_path, "T2", s, model_s=40.0, tokens=200, od=None, spot=None)
    for p in tmp_path.rglob("manifest.json"):
        m = json.loads(p.read_text())
        m["instance"]["region"] = "sa-east-1"
        p.write_text(json.dumps(m))
    prices = {"fetched_at": "2026-11-25T12:00:00+00:00", "prices": {
        "trn2.3xlarge@sa-east-1": {"on_demand": None, "spot": None,
                                   "capacity_block": {"usd_per_hour": 2.235}}}}  # fmt: skip
    gate = {"method": "calibrated/3", "phase_pass": False, "reasons": ["per-target cap exceeded: T2"],
            "acc": {"variant": "", "backend": "neuron", "diffusion_samples": "1", "lnc": "2"},
            "cap_exceeded": ["T2"], "incomplete": [], "timing_only": []}  # fmt: skip
    other = {
        **gate,
        "acc": {**gate["acc"], "lnc": "1"},
        "phase_pass": True,
        "reasons": [],
    }
    rows = ct.build_rows(tmp_path, TARGETS, {}, {}, prices=prices, gates=[other, gate])
    r1 = next(r for r in rows if r["target_id"] == "T1")
    assert r1["price_cb_usd_per_h"] == 2.235 and r1["dl_usd_per_structure_od"] is None
    assert r1["dl_usd_per_structure_cb"] == pytest.approx(20.0 / 4 * 2.235 / 3600)
    assert r1["price_source"] == "prices.json fetched 2026-11-25"
    assert r1["accuracy_gate"] == "ok"
    assert (
        next(r for r in rows if r["target_id"] == "T2")["accuracy_gate"]
        == "over per-target cap"
    )
    mean = next(r for r in rows if r["target_id"] == "__mean__")
    assert mean["accuracy_gate"].startswith("calibrated/3 FAIL: per-target cap")
    assert mean["dl_usd_per_structure_cb"] == pytest.approx(
        (5.0 + 10.0) / 2 * 2.235 / 3600
    )
    md = ct.to_markdown(rows)
    assert "DL warm $/structure CB" in md and "calibrated/3 FAIL" in md
    # without a fallback the CB basis is simply absent, never invented
    bare = ct.build_rows(tmp_path, TARGETS, {}, {})
    assert next(r for r in bare if r["target_id"] == "T1")["price_cb_usd_per_h"] is None


def test_warmbatch_group_manifest_is_found_one_level_up(tmp_path):
    for s in (0, 1):
        write_result(tmp_path, "T1", s, model_s=20.0)
    for res in tmp_path.rglob("result.json"):
        grp = res.parent.parent  # .../T1/s{seed} -> move the manifest up to T1/
        (res.parent / "manifest.json").rename(grp / "manifest.json")
        d = json.loads(res.read_text())
        d["manifest_path"] = (
            "results/raw/somewhere/manifest.json"  # recorded on the host
        )
        res.write_text(json.dumps(d))
        break
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    assert next(r for r in rows if r["target_id"] == "T1")["price_od_usd_per_h"] == 4.0


def test_shared_gpu_rows_are_labelled_by_worker_count(tmp_path):
    for w in (1, 2):
        for s in (0, 1):
            write_result(
                tmp_path / f"w{w}",
                "T1",
                s,
                backend="gpu",
                lnc=None,
                workers=w,
                inst="g7e.2xlarge",
            )
    rows = ct.build_rows(tmp_path, TARGETS, {}, {})
    plats = {r["platform"] for r in rows}
    assert plats == {"g7e.2xlarge gpu", "g7e.2xlarge gpu x2 (shared GPU)"}


def test_gate_verdict_needs_matching_worker_count_on_gpu(tmp_path):
    for w in (1, 2):
        for s in (0, 1):
            write_result(
                tmp_path / f"w{w}",
                "T1",
                s,
                backend="gpu",
                lnc=None,
                workers=w,
                inst="g7e.2xlarge",
            )
    g1 = {"method": "calibrated/3", "phase_pass": True, "reasons": [], "cap_exceeded": [], "incomplete": [],
          "acc": {"variant": "", "backend": "gpu", "diffusion_samples": "1"}}  # fmt: skip
    rows = ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[g1])
    mean = {
        r["platform"]: r["accuracy_gate"] for r in rows if r["target_id"] == "__mean__"
    }
    assert mean["g7e.2xlarge gpu"] == "calibrated/3 PASS"
    assert mean["g7e.2xlarge gpu x2 (shared GPU)"] is None  # not inherited
    rows = ct.build_rows(tmp_path, TARGETS, {}, {}, gates=[g1, {**g1, "workers": 2}])
    mean = {
        r["platform"]: r["accuracy_gate"] for r in rows if r["target_id"] == "__mean__"
    }
    assert mean["g7e.2xlarge gpu x2 (shared GPU)"] == "calibrated/3 PASS"


def test_nondefault_port_settings_are_separate_labelled_platforms(tmp_path):
    for s in (0, 1):
        write_result(tmp_path / "plain", "T1", s, ds=5)
        write_result(tmp_path / "chunk", "T1", s, ds=5)
    for res in (tmp_path / "chunk").rglob("result.json"):
        d = json.loads(res.read_text())
        d["max_parallel_samples"] = 1
        res.write_text(json.dumps(d))
    g = {"method": "calibrated/3", "phase_pass": True, "reasons": [], "cap_exceeded": [], "incomplete": [],
         "acc": {"variant": "", "backend": "neuron", "diffusion_samples": "5", "lnc": "2"}}  # fmt: skip
    rows = ct.build_rows(
        tmp_path, TARGETS, {}, {}, gates=[{**g, "max_parallel_samples": 1}]
    )
    mean = {
        r["platform"]: r["accuracy_gate"] for r in rows if r["target_id"] == "__mean__"
    }
    assert mean == {"trn2.3xlarge neuron LNC=2 x4": None,
                    "trn2.3xlarge neuron LNC=2 x4 chunks<=1": "calibrated/3 PASS"}  # fmt: skip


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
