# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""GPU-tuned row (#139): the null-guidance skip on stock Boltz, the entry hook and the CLI flag.

The predicate/sampler tests are the fork's (scttfrdmn/boltz-neuron sp-integration,
tests/test_null_guidance.py); they need torch / stock Boltz and are skipped without them.
"""

import functools
import json
import sys
import types

import pytest
from test_sp_warmbatch import TARGETS, fake_exec, inputs

from harness import backends, entry, run, schema, warmbatch
from harness import cost_table as ct
from harness import null_guidance as N
from harness.manifest import relevant_env


def _steering(contact=True, fk=False, physical=False):
    return {"fk_steering": fk, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
            "physical_guidance_update": physical, "contact_guidance_update": contact, "num_gd_steps": 20}  # fmt: skip


# ---------------------------------------------------------------- without torch
class _Idx:
    """contact_pair_index stand-in, shape [1, 2, P]."""

    def __init__(self, p):
        self.shape = (1, 2, p)

    def dim(self):
        return 3


def test_wrapper_decision_without_torch():
    seen = []

    def fake(self, *a, **kw):
        seen.append(kw["steering_args"])
        return "out"

    w = N.make_null_guidance_skip(fake)
    sa = _steering(True)
    null = {"contact_pair_index": _Idx(0)}
    assert w(None, steering_args=sa, feats=null) == "out"
    assert seen[-1]["contact_guidance_update"] is False
    assert (
        sa["contact_guidance_update"] is True
    )  # a copy; the caller's dict is not mutated
    for kw in (
        {"steering_args": _steering(True), "feats": {"contact_pair_index": _Idx(2)}},
        {"steering_args": _steering(True, physical=True), "feats": null},
        {
            "steering_args": _steering(True),
            "feats": {},
        },  # no contact feats: leave alone
        {"steering_args": None, "feats": null},
    ):
        w(None, **kw)
        assert seen[-1] is kw["steering_args"]
    assert w.skipped == 1 and w.__wrapped__ is fake


def test_flag_values():
    assert not N.enabled({}) and not N.enabled({N.FLAG: "0"})
    assert not N.enabled({N.FLAG: " off "}) and N.enabled({N.FLAG: "1"})


# ---------------------------------------------------------------- the fork's tests (torch)
def _null_feats(torch, n_atoms=24):
    return {"contact_pair_index": torch.empty((1, 2, 0), dtype=torch.long),
            "contact_union_index": torch.empty((1, 0), dtype=torch.long),
            "contact_negation_mask": torch.empty((1, 0), dtype=torch.bool),
            "contact_thresholds": torch.empty((1, 0)),
            "atom_pad_mask": torch.ones(1, n_atoms)}  # fmt: skip


def _diffusion(torch, diffusionv2):
    """Stock AtomDiffusion sampler (Boltz-2 predict defaults) with a fixed nonlinear stand-in score model."""
    AD = diffusionv2.AtomDiffusion
    m = AD.__new__(AD)
    torch.nn.Module.__init__(m)
    m.score_model = torch.nn.Linear(1, 1)  # only supplies .device
    params = {
        "sigma_min": 0.0001, "sigma_max": 160.0, "sigma_data": 16.0, "rho": 7, "P_mean": -1.2,
        "P_std": 1.5, "num_sampling_steps": 20, "gamma_0": 0.8, "gamma_min": 1.0,
        "noise_scale": 1.003, "step_scale": 1.5, "step_scale_random": None,
        "coordinate_augmentation": True, "coordinate_augmentation_inference": True,
        "alignment_reverse_diff": True, "synchronize_sigmas": True, "token_s": 8,
    }  # fmt: skip
    for k, v in params.items():
        setattr(m, k, v)
    m.preconditioned_network_forward = lambda x, sigma, network_condition_kwargs: (
        0.6 * x + 3.0 * torch.tanh(x / (1.0 + sigma))
    )
    return m.eval()


def _run(torch, sample_fn, m, steering, feats, seed=7):
    torch.manual_seed(seed)
    out = sample_fn(m, atom_mask=torch.ones(1, feats["atom_pad_mask"].shape[1]), num_sampling_steps=20,
                    multiplicity=2, steering_args=steering, feats=feats)  # fmt: skip
    return out["sample_atom_coords"]


def test_predicate():
    torch = pytest.importorskip("torch")
    f = _null_feats(torch)
    assert N.contact_guidance_is_null(f)
    assert not N.contact_guidance_is_null({**f, "contact_pair_index": torch.zeros((1, 2, 1), dtype=torch.long)})  # fmt: skip
    tmpl = {"template_mask_cb": torch.ones(1, 2, 24, dtype=torch.bool)}
    assert N.contact_guidance_is_null({**f, **tmpl, "template_force": torch.zeros(1, 2, dtype=torch.bool)})  # fmt: skip
    assert not N.contact_guidance_is_null({**f, **tmpl, "template_force": torch.tensor([[False, True]])})  # fmt: skip
    assert not N.contact_guidance_is_null({**f, **tmpl, "template_force": torch.zeros(1, 2, dtype=torch.long)})  # fmt: skip
    assert not N.contact_guidance_is_null(
        {"atom_pad_mask": torch.ones(1, 4)}
    )  # no contact feats: leave alone
    assert not N.contact_guidance_is_null(None)


def test_stock_sampler_guidance_on_off_bitwise_equal():
    """The premise: with null feats, stock Boltz's guidance loop adds exactly 0 and draws no random numbers."""
    torch = pytest.importorskip("torch")
    diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")
    m, f = _diffusion(torch, diffusionv2), _null_feats(torch)
    stock = diffusionv2.AtomDiffusion.sample
    on = _run(torch, stock, m, _steering(True), f)
    off = _run(torch, stock, m, _steering(False), f)
    assert torch.isfinite(on).all() and on.abs().max() > 0
    assert torch.equal(on, off)


def test_wrapper_skips_only_null_unsteered_inputs():
    torch = pytest.importorskip("torch")
    seen = []

    def fake(self, *a, **kw):
        seen.append(kw["steering_args"])
        return None

    w = N.make_null_guidance_skip(fake)
    sa = _steering(True)
    w(None, steering_args=sa, feats=_null_feats(torch))
    assert seen[-1]["contact_guidance_update"] is False and sa["contact_guidance_update"] is True  # fmt: skip
    assert w.skipped == 1
    for kw in ({"steering_args": _steering(True, fk=True), "feats": _null_feats(torch)},
               {"steering_args": _steering(True, physical=True), "feats": _null_feats(torch)},
               {"steering_args": _steering(True), "feats": {**_null_feats(torch),
                "contact_pair_index": torch.zeros((1, 2, 3), dtype=torch.long)}},
               {"steering_args": _steering(False), "feats": _null_feats(torch)}):  # fmt: skip
        w(None, **kw)
        assert seen[-1] is kw["steering_args"]
    assert w.skipped == 1


def test_wrapped_stock_sampler_matches_unwrapped():
    torch = pytest.importorskip("torch")
    diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")
    m, f = _diffusion(torch, diffusionv2), _null_feats(torch)
    stock = diffusionv2.AtomDiffusion.sample
    w = N.make_null_guidance_skip(stock)
    assert torch.equal(
        _run(torch, w, m, _steering(True), f), _run(torch, stock, m, _steering(True), f)
    )
    assert w.skipped == 1


def test_install_wraps_stock_sample_once(monkeypatch):
    diffusionv2 = pytest.importorskip("boltz.model.modules.diffusionv2")
    AD = diffusionv2.AtomDiffusion
    stock = AD.sample
    monkeypatch.setattr(AD, "sample", stock)  # restored after the test
    N.install()
    assert AD.sample.__wrapped__ is stock
    assert "already installed" in N.install() and AD.sample.__wrapped__ is stock


# ---------------------------------------------------------------- the entry hook
def test_entry_installs_the_hook_only_with_the_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(N, "install", lambda: calls.append(1) or "installed")
    monkeypatch.delenv(N.FLAG, raising=False)
    assert entry.install_tuning("boltz") == [] and calls == []
    monkeypatch.setenv(N.FLAG, "0")
    assert entry.install_tuning("boltz") == [] and calls == []
    monkeypatch.setenv(N.FLAG, "1")
    assert entry.install_tuning("boltz") == ["installed"] and calls == [1]
    for target in (
        "boltz_fp32",
        "boltz_neuron",
    ):  # the oracle stays stock; the port has its own
        with pytest.raises(SystemExit, match="BOLTZ_NEURON_SKIP_NULL_GUIDANCE"):
            entry.install_tuning(target)
    assert calls == [1]


def test_entry_main_installs_between_trainer_wrapper_and_cli(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(entry, "install", lambda *a, **k: order.append("install"))
    monkeypatch.setattr(N, "install", lambda: order.append("null_guidance") or "x")
    fake = types.ModuleType("boltz.main")
    fake.cli = lambda standalone_mode: order.append(("cli", list(sys.argv)))
    monkeypatch.setitem(sys.modules, "boltz", types.ModuleType("boltz"))
    monkeypatch.setitem(sys.modules, "boltz.main", fake)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    argv = [
        "--target",
        "boltz",
        "--timing-out",
        str(tmp_path / "t.json"),
        "--",
        "predict",
        "x",
    ]
    monkeypatch.delenv(N.FLAG, raising=False)
    entry.main(argv)
    assert order == ["install", ("cli", ["boltz", "predict", "x"])]
    order.clear()
    monkeypatch.setenv(N.FLAG, "1")
    entry.main(argv)
    assert order == ["install", "null_guidance", ("cli", ["boltz", "predict", "x"])]


# ---------------------------------------------------------------- the CLI flag
def _cfg(tmp_path, **kw):
    base = {"backend": "gpu", "target_id": "T1", "input_path": tmp_path / "T1.yaml",
            "out_dir": tmp_path / "o", "seed": 0}  # fmt: skip
    base.update(kw)
    return backends.RunConfig(**base)


def test_backends_set_each_backends_flag(tmp_path):
    g = backends.build(_cfg(tmp_path, skip_null_guidance=True))
    assert g.env == {"CUDA_VISIBLE_DEVICES": "0", "BOLTZ_FIX_SKIP_NULL_GUIDANCE": "1"}
    assert g.profile_env == g.env  # the profiled run is the same configuration
    n = backends.build(
        _cfg(tmp_path, backend="neuron", lnc=2, visible_core=0, skip_null_guidance=True)
    )
    assert n.env["BOLTZ_NEURON_SKIP_NULL_GUIDANCE"] == "1"
    assert "BOLTZ_FIX_SKIP_NULL_GUIDANCE" not in n.env
    assert n.profile_env["BOLTZ_NEURON_SKIP_NULL_GUIDANCE"] == "1"
    # off by default: as published
    assert backends.build(_cfg(tmp_path)).env == {"CUDA_VISIBLE_DEVICES": "0"}
    plain_n = backends.build(_cfg(tmp_path, backend="neuron", lnc=2, visible_core=0))
    assert not any("SKIP_NULL" in k for k in plain_n.env)
    with pytest.raises(backends.ConfigError, match="CPU oracle"):
        backends.build(_cfg(tmp_path, backend="cpu", skip_null_guidance=True))


def _recording_manifest(seen):
    def fn(**kw):
        seen.append(kw)
        return {"env": relevant_env(kw.get("environ") or {}), "prices": {}}

    return fn


@pytest.mark.parametrize(
    "backend, extra, flag",
    [
        ("gpu", [], "BOLTZ_FIX_SKIP_NULL_GUIDANCE"),
        ("neuron", ["--lnc", "2", "--core", "0"], "BOLTZ_NEURON_SKIP_NULL_GUIDANCE"),
    ],
)
def test_cli_predict_flag_reaches_result_and_manifest(
    tmp_path, monkeypatch, backend, extra, flag
):
    seen = []
    for f in ("BOLTZ_FIX_SKIP_NULL_GUIDANCE", "BOLTZ_NEURON_SKIP_NULL_GUIDANCE"):
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setattr(
        run,
        "predict",
        functools.partial(run.predict, manifest_fn=_recording_manifest(seen)),
    )
    (tmp_path / "T1.yaml").write_text("version: 1\n")
    argv = ["predict", "--backend", backend, *extra, "--seed", "0", "--target-id", "T1",
            "--input", str(tmp_path / "T1.yaml"), "--out-dir", str(tmp_path / "o"), "--dry-run"]  # fmt: skip
    assert run.main([*argv, "--skip-null-guidance"]) == 0
    doc = json.loads((tmp_path / "o" / "result.json").read_text())
    schema.validate_result(doc)
    assert doc["env"][flag] == "1"
    other = (
        {"BOLTZ_FIX_SKIP_NULL_GUIDANCE", "BOLTZ_NEURON_SKIP_NULL_GUIDANCE"} - {flag}
    ).pop()
    assert other not in doc["env"]
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert m["env"][flag] == "1" and other not in m["env"]
    assert run.main(argv) == 0  # without the flag nothing is set
    assert flag not in json.loads((tmp_path / "o" / "result.json").read_text())["env"]
    assert flag not in relevant_env(seen[-1]["environ"])


def test_cli_warmbatch_and_directory_flag(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(run, "capture_manifest", _recording_manifest(seen))
    for f in ("BOLTZ_FIX_SKIP_NULL_GUIDANCE", "BOLTZ_NEURON_SKIP_NULL_GUIDANCE"):
        monkeypatch.delenv(f, raising=False)
    tj = tmp_path / "t.json"
    tj.write_text(json.dumps(TARGETS))
    argv = ["warmbatch", "--backend", "gpu", "--inputs", str(inputs(tmp_path)), "--targets-json", str(tj),
            "--out-root", str(tmp_path / "w"), "--seed", "0", "--dry-run", "--skip-null-guidance"]  # fmt: skip
    assert run.main(argv) == 0
    g = next((tmp_path / "w").iterdir())
    assert g.name.startswith("gpu-lnc") and "-nullg-" in g.name
    assert json.loads((g / "group.json").read_text())["skip_null_guidance"] is True
    menv = json.loads((g / "manifest.json").read_text())["env"]
    assert menv["BOLTZ_FIX_SKIP_NULL_GUIDANCE"] == "1"
    assert "BOLTZ_NEURON_SKIP_NULL_GUIDANCE" not in menv
    d = json.loads((g / "A" / "result.json").read_text())
    assert d["env"]["BOLTZ_FIX_SKIP_NULL_GUIDANCE"] == "1"
    argv = ["directory", "--backend", "neuron", "--lnc", "2", "--workers", "2", "--inputs", str(inputs(tmp_path)),
            "--out-dir", str(tmp_path / "d"), "--seed", "0", "--dry-run", "--skip-null-guidance"]  # fmt: skip
    assert run.main(argv) == 0
    d = json.loads((tmp_path / "d" / "directory.json").read_text())
    assert d["skip_null_guidance"] is True
    menv = json.loads((tmp_path / "d" / "manifest.json").read_text())["env"]
    assert menv["BOLTZ_NEURON_SKIP_NULL_GUIDANCE"] == "1"


def test_gpu_tuned_warmbatch_is_a_tuned_cost_row(tmp_path):
    """End to end: --skip-null-guidance on the GPU gives its own, labelled platform."""

    def manifest(**kw):
        return {"env": relevant_env(kw["environ"]), "instance": {"instance_type": "g7e.2xlarge"},
                "prices": {"on_demand": {"usd_per_hour": 3.6}}}  # fmt: skip

    common = {"backend": "gpu", "inputs": inputs(tmp_path), "targets": TARGETS, "lnc": None,
              "ds": 1, "workers": 1, "executor": fake_exec(), "manifest_fn": manifest}  # fmt: skip
    for s in (0, 1):
        warmbatch.run_warmbatch(**common, out_root=tmp_path / "r", seed=s)
        warmbatch.run_warmbatch(
            **common, out_root=tmp_path / "r", seed=s, skip_null_guidance=True
        )
    rows = ct.build_rows(tmp_path / "r", TARGETS, {}, {})
    assert {r["platform"] for r in rows} == {
        "g7e.2xlarge gpu",
        "g7e.2xlarge gpu tuned[SKIP_NULL_GUIDANCE]",
    }
    t = next(r for r in rows if r["platform"].endswith("]") and r["target_id"] == "A")
    assert t["ran"] is True and t["tuning"] == "BOLTZ_FIX_SKIP_NULL_GUIDANCE=1"


def test_gpu_runs_on_the_callers_visible_gpu(tmp_path, monkeypatch):
    """A campaign track's CUDA_VISIBLE_DEVICES reaches Boltz (#162); unset, GPU 0 as before."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert backends.build(_cfg(tmp_path)).env["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    g = backends.build(_cfg(tmp_path, skip_null_guidance=True))
    assert (
        g.env["CUDA_VISIBLE_DEVICES"] == "5"
        and g.profile_env["CUDA_VISIBLE_DEVICES"] == "5"
    )
