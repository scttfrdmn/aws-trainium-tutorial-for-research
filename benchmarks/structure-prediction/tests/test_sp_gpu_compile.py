# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""GPU-tuned row, platform level (#137): stock Boltz's torch.compile switches via the entry hook.

The hook and the CLI are tested on fakes; the torch / Lightning / Boltz tests skip without them
and never load real weights.
"""

import functools
import inspect
import json
from collections import OrderedDict
from pathlib import Path

import pytest
import yaml
from test_sp_null_guidance import _recording_manifest
from test_sp_warmbatch import TARGETS, fake_exec, inputs

from harness import backends, entry, gpu_tuning, run, schema, warmbatch
from harness import cost_table as ct
from harness import null_guidance as N
from harness.manifest import relevant_env

G = gpu_tuning
FLAGS = (G.FLAG, N.FLAG, "BOLTZ_NEURON_SKIP_NULL_GUIDANCE")


@pytest.fixture(autouse=True)
def _no_shell_flags(monkeypatch):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)


# ---------------------------------------------------------------- names
def test_names_canonical_and_refused():
    assert G.parse("structure") == ("structure",)
    assert G.parse(" Confidence , structure,structure ") == ("structure", "confidence")
    assert G.canonical("confidence,structure") == "structure,confidence"
    for inert in ("pairformer", "msa", "template", "structure,pairformer"):
        with pytest.raises(ValueError, match="does nothing at predict.*_orig_mod"):
            G.parse(inert)
    for bad in ("affinity", "score", "structure,1", "trunk"):
        with pytest.raises(ValueError, match="unknown compile switch"):
            G.parse(bad)
    for empty in ("", " , "):
        with pytest.raises(ValueError, match="at least one"):
            G.parse(empty)


def test_flag_values():
    assert G.requested({}) == () and G.requested({G.FLAG: " off "}) == ()
    assert not G.enabled({G.FLAG: "0"}) and G.enabled({G.FLAG: "structure"})
    assert G.requested({G.FLAG: "confidence,structure"}) == ("structure", "confidence")
    with pytest.raises(ValueError):
        G.requested({G.FLAG: "1"})  # a switch list, not a boolean
    assert G.compile_kwargs(["structure"]) == {"compile_structure": True}


# ---------------------------------------------------------------- the hook, on a fake Boltz2
class _RestrictedClassmethod:
    """Lightning 2.x's `_restricted_classmethod_impl`: no `__func__`, the function is `.method`."""

    def __init__(self, method):
        self.method = method

    def __get__(self, instance, cls):
        return lambda *a, **k: self.method(cls, *a, **k)


class _Module:
    """The two nn.Module methods the hook's strict load uses."""

    def named_modules(self):
        return iter([("", self)])

    def load_state_dict(self, state_dict, strict=True):
        self.loaded = (dict(state_dict), strict)


def _fake_boltz2(restricted=False):
    calls = []

    def load_from_checkpoint(cls, checkpoint_path, **kwargs):
        calls.append((checkpoint_path, dict(kwargs)))
        m = cls(**kwargs)
        m.load_state_dict({"w": 1}, strict=True)  # Lightning's _load_state
        return m

    class Fake(_Module):
        def __init__(self, compile_structure=False, compile_confidence=False,
                     compile_pairformer=False, **kwargs):  # fmt: skip
            self.kw = {"compile_structure": compile_structure,
                       "compile_confidence": compile_confidence, **kwargs}  # fmt: skip

    Fake.load_from_checkpoint = (
        _RestrictedClassmethod(load_from_checkpoint)
        if restricted
        else classmethod(load_from_checkpoint)
    )
    Fake.calls = calls
    return Fake


@pytest.mark.parametrize("restricted", [False, True])
def test_hook_injects_exactly_the_requested_switches(restricted):
    Fake = _fake_boltz2(restricted)
    stock = {"strict": True, "map_location": "cpu", "use_kernels": True,
             "steering_args": {"fk_steering": False}}  # fmt: skip
    msg = G.install(["structure"], cls=Fake)
    assert "compile_structure=True" in msg and "compile_confidence" not in msg
    m = Fake.load_from_checkpoint("conf.ckpt", **stock)
    assert Fake.calls[-1] == ("conf.ckpt", {**stock, "compile_structure": True})
    assert m.kw["compile_structure"] is True and m.kw["compile_confidence"] is False
    # no compiled module here: nothing remapped, still strict
    assert m.loaded == ({"w": 1}, True)
    # the affinity model (boltz/main.py passes affinity_mw_correction) stays stock
    Fake.load_from_checkpoint("aff.ckpt", strict=True, affinity_mw_correction=True)
    assert Fake.calls[-1] == (
        "aff.ckpt",
        {"strict": True, "affinity_mw_correction": True},
    )
    hook = inspect.getattr_static(Fake, "load_from_checkpoint").__func__
    assert hook.calls == 1 and hook.switches == {"compile_structure": True}
    # once only; the class's load_state_dict is not left patched
    assert "already installed" in G.install(["structure", "confidence"], cls=Fake)
    assert "load_state_dict" not in Fake.__dict__


def test_hook_with_both_switches_and_refusals():
    Fake = _fake_boltz2()
    G.install(["confidence", "structure"], cls=Fake)
    Fake.load_from_checkpoint("c")
    assert Fake.calls[-1] == (
        "c",
        {"compile_structure": True, "compile_confidence": True},
    )
    with pytest.raises(ValueError, match="does nothing at predict"):
        G.install(["pairformer"], cls=_fake_boltz2())

    class Old:  # a Boltz without the switch
        def __init__(self, compile_structure=False):
            pass

        @classmethod
        def load_from_checkpoint(cls, *a, **k):
            return cls()

    with pytest.raises(RuntimeError, match="no compile_confidence"):
        G.install(["confidence"], cls=Old)


def test_remap_moves_only_keys_under_compiled_modules():
    prefixes = ["structure_module.score_model", "confidence_module"]
    sd = OrderedDict(
        [
            ("s_init.weight", 1),
            ("structure_module.score_model.a.weight", 2),
            ("structure_module.score_model_extra.weight", 3),  # not under the prefix
            ("confidence_module.b.bias", 4),
            ("confidence_module._orig_mod.c.bias", 5),  # already on the wrapper's path
        ]
    )
    sd._metadata = OrderedDict(
        [("", {"version": 1}), ("structure_module.score_model", {"version": 1}),
         ("structure_module.score_model.a", {"version": 1})]
    )  # fmt: skip
    out = G.remap_state_dict(sd, prefixes)
    assert list(out.items()) == [
        ("s_init.weight", 1),
        ("structure_module.score_model._orig_mod.a.weight", 2),
        ("structure_module.score_model_extra.weight", 3),
        ("confidence_module._orig_mod.b.bias", 4),
        ("confidence_module._orig_mod.c.bias", 5),
    ]
    assert list(out._metadata) == [
        "",
        "structure_module.score_model._orig_mod",
        "structure_module.score_model._orig_mod.a",
    ]
    assert G.remap_state_dict(sd, []) is sd


# ---------------------------------------------------------------- the entry hook
def test_entry_installs_compile_only_for_stock_boltz(monkeypatch):
    calls = []
    monkeypatch.setattr(G, "install", lambda names: calls.append(names) or "compiled")
    monkeypatch.setattr(N, "install", lambda: calls.append("nullg") or "skipped")
    assert entry.install_tuning("boltz") == [] and calls == []
    monkeypatch.setenv(G.FLAG, "structure")
    assert entry.install_tuning("boltz") == ["compiled"] and calls == [("structure",)]
    monkeypatch.setenv(N.FLAG, "1")
    assert entry.install_tuning("boltz") == ["skipped", "compiled"]
    monkeypatch.delenv(N.FLAG)
    for target in ("boltz_fp32", "boltz_neuron"):
        with pytest.raises(SystemExit, match="BOLTZ_FIX_COMPILE.*BOLTZ_NEURON_COMPILE"):
            entry.install_tuning(target)
    monkeypatch.setenv(G.FLAG, "pairformer")
    with pytest.raises(SystemExit, match="does nothing at predict"):
        entry.install_tuning("boltz")
    assert calls == [("structure",), "nullg", ("structure",)]


# ---------------------------------------------------------------- the CLI flag
@pytest.fixture
def recorded(monkeypatch):
    """Hermetic manifests for every CLI command (predict binds its default at import)."""
    seen = []
    monkeypatch.setattr(run, "capture_manifest", _recording_manifest(seen))
    monkeypatch.setattr(
        run,
        "predict",
        functools.partial(run.predict, manifest_fn=_recording_manifest(seen)),
    )
    return seen


def _predict(tmp_path, backend, *flags):
    (tmp_path / "T1.yaml").write_text("version: 1\n")
    extra = {"gpu": [], "neuron": ["--lnc", "2", "--core", "0"], "cpu": []}[backend]
    argv = ["predict", "--backend", backend, *extra, "--seed", "0", "--target-id", "T1",
            "--input", str(tmp_path / "T1.yaml"), "--out-dir", str(tmp_path / "o"),
            "--dry-run", *flags]  # fmt: skip
    return run.main(argv)


def test_cli_predict_env_per_backend(tmp_path, recorded, capsys):
    flags = ("--gpu-compile", "confidence,structure", "--skip-null-guidance")
    assert _predict(tmp_path, "gpu", *flags) == 0
    doc = json.loads((tmp_path / "o" / "result.json").read_text())
    schema.validate_result(doc)
    assert doc["env"] == {"CUDA_VISIBLE_DEVICES": "0", G.FLAG: "structure,confidence",
                          N.FLAG: "1"}  # fmt: skip
    menv = json.loads((tmp_path / "o" / "manifest.json").read_text())["env"]
    assert menv[G.FLAG] == "structure,confidence"
    assert _predict(tmp_path, "gpu") == 0  # without the flag: stock
    assert G.FLAG not in json.loads((tmp_path / "o" / "result.json").read_text())["env"]
    capsys.readouterr()
    for backend in ("neuron", "cpu"):
        assert _predict(tmp_path, backend, "--gpu-compile", "structure") == 2
        assert "--gpu-compile is for the gpu backend" in capsys.readouterr().err
    assert _predict(tmp_path, "gpu", "--gpu-compile", "pairformer") == 2
    assert "does nothing at predict" in capsys.readouterr().err


def test_backends_profile_env_carries_the_flag(tmp_path):
    cfg = backends.RunConfig(backend="gpu", target_id="T1", input_path=tmp_path / "T1.yaml",
                             out_dir=tmp_path / "o", seed=0, gpu_compile="structure")  # fmt: skip
    inv = backends.build(cfg)
    assert inv.env[G.FLAG] == "structure" and inv.profile_env == inv.env
    assert backends.gpu_compile_value("gpu", None) is None
    with pytest.raises(backends.ConfigError, match="at least one"):
        backends.gpu_compile_value("gpu", "")


def test_cli_warmbatch_and_directory_flag(tmp_path, recorded, capsys):
    tj = tmp_path / "t.json"
    tj.write_text(json.dumps(TARGETS))
    argv = ["warmbatch", "--backend", "gpu", "--workers", "2", "--gpu-share", "--inputs",
            str(inputs(tmp_path)), "--targets-json", str(tj), "--out-root", str(tmp_path / "w"),
            "--seed", "0", "--dry-run", "--skip-null-guidance", "--gpu-compile", "structure"]  # fmt: skip
    assert run.main(argv) == 0
    g = next((tmp_path / "w").iterdir())
    assert g.name.startswith("gpu-lncNone-w2-ds1-s0-nullg-compile-structure-")
    gj = json.loads((g / "group.json").read_text())
    assert gj["gpu_compile"] == "structure" and gj["skip_null_guidance"] is True
    menv = json.loads((g / "manifest.json").read_text())["env"]
    assert menv[G.FLAG] == "structure" and menv[N.FLAG] == "1"
    assert (
        json.loads((g / "A" / "result.json").read_text())["env"][G.FLAG] == "structure"
    )
    neuron = ["warmbatch", "--backend", "neuron", "--lnc", "2", "--inputs", str(inputs(tmp_path)),
              "--targets-json", str(tj), "--out-root", str(tmp_path / "n"), "--seed", "0",
              "--dry-run", "--gpu-compile", "structure"]  # fmt: skip
    assert run.main(neuron) == 2 and not (tmp_path / "n").exists()
    assert "--gpu-compile is for the gpu backend" in capsys.readouterr().err
    argv = ["directory", "--backend", "gpu", "--inputs", str(inputs(tmp_path)),
            "--out-dir", str(tmp_path / "d"), "--seed", "0", "--dry-run",
            "--gpu-compile", "structure,confidence"]  # fmt: skip
    assert run.main(argv) == 0
    d = json.loads((tmp_path / "d" / "directory.json").read_text())
    assert d["gpu_compile"] == "structure,confidence"
    menv = json.loads((tmp_path / "d" / "manifest.json").read_text())["env"]
    assert menv[G.FLAG] == "structure,confidence"
    argv[2] = "neuron"
    assert run.main([*argv, "--lnc", "2"]) == 2


# ---------------------------------------------------------------- the cost table
def test_compiled_gpu_rows_are_their_own_labelled_platform(tmp_path):
    def manifest(**kw):
        return {"env": relevant_env(kw["environ"]), "instance": {"instance_type": "g7e.2xlarge"},
                "prices": {"on_demand": {"usd_per_hour": 3.6}}}  # fmt: skip

    common = {"backend": "gpu", "inputs": inputs(tmp_path), "targets": TARGETS, "lnc": None,
              "ds": 1, "workers": 4, "gpu_share": True, "executor": fake_exec(),
              "manifest_fn": manifest, "out_root": tmp_path / "r"}  # fmt: skip
    for s in (0, 1):
        warmbatch.run_warmbatch(**common, seed=s, skip_null_guidance=True)
        warmbatch.run_warmbatch(
            **common, seed=s, skip_null_guidance=True, gpu_compile="structure"
        )
    rows = ct.build_rows(tmp_path / "r", TARGETS, {}, {})
    skip = "g7e.2xlarge gpu x4 (shared GPU) tuned[SKIP_NULL_GUIDANCE]"
    both = "g7e.2xlarge gpu x4 (shared GPU) tuned[COMPILE=structure,SKIP_NULL_GUIDANCE]"
    assert {r["platform"] for r in rows} == {skip, both}
    t = next(r for r in rows if r["platform"] == both and r["target_id"] == "A")
    assert t["tuning"] == "BOLTZ_FIX_COMPILE=structure BOLTZ_FIX_SKIP_NULL_GUIDANCE=1"
    assert t["ran"] is True


def test_tuning_value_canonical_and_gate_specs_keep_the_list():
    env = {G.FLAG: "confidence, structure", N.FLAG: "1"}
    t = ct.tuning_of(env, "gpu")
    assert t == "BOLTZ_FIX_COMPILE=structure,confidence BOLTZ_FIX_SKIP_NULL_GUIDANCE=1"
    assert (
        ct.tuning_label(t) == " tuned[COMPILE=structure,confidence,SKIP_NULL_GUIDANCE]"
    )
    for spec in (
        "BOLTZ_FIX_COMPILE=structure,confidence BOLTZ_FIX_SKIP_NULL_GUIDANCE",
        "BOLTZ_FIX_COMPILE=confidence,structure,BOLTZ_FIX_SKIP_NULL_GUIDANCE=1",
        "BOLTZ_FIX_SKIP_NULL_GUIDANCE; BOLTZ_FIX_COMPILE=structure,confidence",
        ["BOLTZ_FIX_COMPILE=structure,confidence", "BOLTZ_FIX_SKIP_NULL_GUIDANCE"],
        {
            "BOLTZ_FIX_COMPILE": "structure,confidence",
            "BOLTZ_FIX_SKIP_NULL_GUIDANCE": "1",
        },
    ):
        assert ct._gate_tuning({"tuning": spec}) == t, spec
    # commas between flags still separate them
    assert ct._gate_tuning({"tuning": "BOLTZ_NEURON_FUSED_STEP=fp32,BOLTZ_NEURON_CAST_ONCE"}) == (
        "BOLTZ_NEURON_CAST_ONCE=1 BOLTZ_NEURON_FUSED_STEP=fp32"
    )  # fmt: skip


# ---------------------------------------------------------------- torch / Lightning / Boltz
def _tiny_lightning_model():
    torch = pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")

    class Tiny(pl.LightningModule):
        """Boltz2's pattern: a constructor switch wraps a submodule with torch.compile."""

        def __init__(
            self, compile_structure: bool = False, compile_confidence: bool = False
        ):
            super().__init__()
            self.save_hyperparameters()
            self.trunk = torch.nn.Linear(3, 3)
            self.score = torch.nn.Sequential(
                torch.nn.Linear(3, 4), torch.nn.LayerNorm(4)
            )
            if compile_structure:
                self.score = torch.compile(self.score, dynamic=False, fullgraph=False)

    return torch, pl, Tiny


def test_strict_checkpoint_load_into_compiled_modules(tmp_path):
    torch, pl, Tiny = _tiny_lightning_model()
    stock = Tiny()
    ck = tmp_path / "tiny.ckpt"
    torch.save({"state_dict": stock.state_dict(), "hyper_parameters": dict(stock.hparams),
                "pytorch-lightning_version": pl.__version__}, ck)  # fmt: skip
    # the premise: the switch alone cannot load released (uncompiled) weights strictly
    with pytest.raises(RuntimeError, match="_orig_mod"):
        Tiny.load_from_checkpoint(ck, strict=True, compile_structure=True)
    G.install(["structure"], cls=Tiny)
    m = Tiny.load_from_checkpoint(ck, strict=True, map_location="cpu")
    assert m.hparams.compile_structure is True and m.hparams.compile_confidence is False
    assert G.compiled_prefixes(m) == ["score"]
    for k, v in stock.state_dict().items():  # every weight loaded, unchanged
        assert torch.equal(m.state_dict()[G.remap_key(k, ["score"])], v)
    assert "load_state_dict" not in Tiny.__dict__


def test_boltz_switches_and_their_effect_at_predict():
    """Pins the reading of Boltz 2.2.1 the hook relies on."""
    b2 = pytest.importorskip("boltz.model.models.boltz2")
    params = inspect.signature(b2.Boltz2.__init__).parameters
    for kw in (*G.SWITCHES.values(), *G.INERT_AT_PREDICT.values()):
        assert kw in params and params[kw].default is False
    init = inspect.getsource(b2.Boltz2.__init__)
    fwd = inspect.getsource(b2.Boltz2.forward)
    assert (
        "compile_score=compile_structure" in init and "if compile_confidence:" in init
    )
    for name in ("pairformer", "msa", "template"):  # bypassed outside training
        assert f"self.is_{name}_compiled and not self.training" in fwd
    assert (
        "confidence_module._orig_mod" not in fwd and "score_model._orig_mod" not in fwd
    )


def test_real_score_model_loads_strictly_after_remap():
    torch = pytest.importorskip("torch")
    d2 = pytest.importorskip("boltz.model.modules.diffusionv2")
    args = {"token_s": 8, "atom_s": 8, "atoms_per_window_queries": 32,
            "atoms_per_window_keys": 128, "dim_fourier": 8, "atom_encoder_depth": 1,
            "atom_encoder_heads": 1, "token_transformer_depth": 1, "token_transformer_heads": 1,
            "atom_decoder_depth": 1, "atom_decoder_heads": 1,
            "conditioning_transition_layers": 1}  # fmt: skip
    stock = d2.AtomDiffusion(score_model_args=args).state_dict()
    compiled = d2.AtomDiffusion(score_model_args=args, compile_score=True)
    assert G.compiled_prefixes(compiled) == ["score_model"]
    with pytest.raises(RuntimeError, match="_orig_mod"):
        compiled.load_state_dict(stock, strict=True)
    mapped = G.remap_state_dict(stock, G.compiled_prefixes(compiled))
    assert not compiled.load_state_dict(mapped, strict=True).missing_keys
    k = next(iter(stock))
    assert torch.equal(compiled.state_dict()[G.remap_key(k, ["score_model"])], stock[k])


def test_install_on_stock_boltz2_unwraps_lightnings_classmethod():
    b2 = pytest.importorskip("boltz.model.models.boltz2")
    cls = b2.Boltz2
    assert "load_from_checkpoint" not in cls.__dict__
    orig = G._classmethod_function(cls, "load_from_checkpoint")
    try:
        G.install(["structure"], cls=cls)
        hook = inspect.getattr_static(cls, "load_from_checkpoint").__func__
        assert hook.__wrapped__ is orig and hook.switches == {"compile_structure": True}
    finally:
        del cls.load_from_checkpoint


def test_stock_score_model_traces_once_per_shape():
    """Dynamo on stock Boltz's DiffusionModule: one graph per shape, no recompile on a target's
    second prediction (new conditioning objects, same shapes), no graph breaks. Tiny dims,
    random weights; the eager backend, so no C++ compiler is needed (numerics are not tested).
    """
    torch = pytest.importorskip("torch")
    d2 = pytest.importorskip("boltz.model.modules.diffusionv2")
    dc = pytest.importorskip("boltz.model.modules.diffusion_conditioning")
    from torch._dynamo.utils import counters

    torch.manual_seed(0)
    ts, tz, e = 16, 8, 12
    depth = {"atom_encoder_depth": 1, "atom_encoder_heads": 2, "token_transformer_depth": 2,
             "token_transformer_heads": 2, "atom_decoder_depth": 1, "atom_decoder_heads": 2,
             "conditioning_transition_layers": 1}  # fmt: skip
    m = d2.AtomDiffusion(score_model_args={"token_s": ts, "atom_s": ts, "dim_fourier": 16,
                                           **depth}).eval()  # fmt: skip
    m.score_model = torch.compile(m.score_model, backend="eager", dynamic=False)
    cond = dc.DiffusionConditioning(token_s=ts, token_z=tz, atom_s=ts, atom_z=tz,
                                    atom_feature_dim=4 + e, use_no_atom_char=True,
                                    **depth).eval()  # fmt: skip

    def network_kwargs(n, atoms):
        a2t = torch.zeros(1, atoms, n)
        a2t[0, torch.arange(atoms), torch.arange(atoms) % n] = 1
        feats = {"ref_pos": torch.randn(1, atoms, 3), "atom_pad_mask": torch.ones(1, atoms),
                 "ref_space_uid": (torch.arange(atoms) // 4)[None],
                 "ref_charge": torch.zeros(1, atoms),
                 "ref_element": torch.nn.functional.one_hot(torch.arange(atoms) % e, e).float()[None],
                 "atom_to_token": a2t, "token_pad_mask": torch.ones(1, n)}  # fmt: skip
        s, z = torch.randn(1, n, ts), torch.randn(1, n, n, tz)
        q, c, to_keys, eb, db, tb = cond(s, z, torch.randn(1, n, n, tz), feats)
        return {"s_inputs": torch.randn(1, n, ts), "s_trunk": s, "feats": feats, "multiplicity": 1,
                "diffusion_conditioning": {"q": q, "c": c, "to_keys": to_keys, "atom_enc_bias": eb,
                                           "atom_dec_bias": db, "token_trans_bias": tb}}  # fmt: skip

    torch._dynamo.reset()
    counters.clear()
    graphs = []
    with torch.inference_mode():
        for n, atoms in ((24, 64), (40, 128)):  # two targets in one worker process
            for _ in (1, 2):  # <id>, then <id>_w2: conditioning rebuilt
                kw = network_kwargs(n, atoms)
                for sigma in (80.0, 0.5):
                    m.preconditioned_network_forward(
                        torch.randn(1, atoms, 3), sigma, kw
                    )
                graphs.append(counters["stats"]["unique_graphs"])
    assert graphs == [1, 1, 2, 2]
    assert not counters["graph_break"]


# ---------------------------------------------------------------- the g7e campaign (#137)
CAMPAIGN = Path(__file__).resolve().parents[1] / "infra" / "campaign"
# lagotto's accepted spawn-config keys (lagotto README, spawn-config-keys block)
LAGOTTO_KEYS = {
    "name", "instance_type", "region", "ami", "spot", "ttl", "idle_timeout", "on_complete",
    "pre_stop", "pre_stop_timeout", "completion_file", "command", "user_data", "user_data_file",
    "iam_policy", "iam_role", "iam_policy_file", "iam_policy_document", "volume_size",
    "reservation_id", "capacity_block", "spot_max_price", "cost_limit", "key_name",
    "session_timeout", "tags",
}  # fmt: skip


def test_g7e_tuned_block_matches_the_trn2_rows():
    from harness import campaign

    c = campaign.load(CAMPAIGN / "blocks" / "g7e-tuned.yaml", {"deadline": "+6h"})
    assert c.platform == "gpu" and c.mode == "exclusive" and not c.placeholders
    st = {s.name: s for s in c.stages}
    order = list(st)
    # the same-box stock baseline first, then the tuned rows
    assert order[:2] == ["bootstrap", "rows_gpu_stock"]
    assert order.index("rows_gpu_skip") < order.index("rows_gpu_skip_compile")
    rows = ("rows_gpu_stock", "rows_gpu_skip", "compile_warm", "rows_gpu_skip_compile",
            "acc_gpu_skip_compile")  # fmt: skip
    for name in rows:  # x4 under MPS, ds=1, the 20 CASP14 targets in one group
        s = st[name]
        assert s.kind == "warmbatch" and s.workers == 4 and s.ds == [1]
        assert "--gpu-share" in s.args and [len(g) for g in s.groups] == [20]
        if "--gpu-compile" in s.args:
            assert G.parse(s.args[s.args.index("--gpu-compile") + 1]) == ("structure",)
    for name in ("rows_gpu_skip", "rows_gpu_skip_compile", "rows_gpu_stock"):
        assert st[name].seeds == [0, 1] and "--accuracy-only" not in st[name].args
    assert "--skip-null-guidance" in st["rows_gpu_skip_compile"].args
    assert "--accuracy-only" in st["compile_warm"].args  # never a cost-table row
    # the published-row compare is informational: never stops the campaign
    d = st["rows_gpu_stock"]
    assert d.on_fail == "continue" and d.args == ["--gpu-share"]
    assert "--tol 0.10 --expect T1041=6.433 T1037=14.650" in d.check
    assert d.check.rstrip().endswith("|| true")
    assert c.stages[0].env["TORCHINDUCTOR_CACHE_DIR"] == "{work}/inductor_gpu"


def test_g7e_tuned_spawn_config_renders(capsys):
    from harness import campaign

    path = CAMPAIGN / "spawn" / "g7e-tuned.yaml"
    body = "\n".join(ln.split("#", 1)[0] for ln in path.read_text().splitlines())
    names = set(campaign.PLACEHOLDER_TOKEN.findall(body))
    assert names == {"REGION", "GPU_DLAMI_AMI_ID", "RENDERED_USERDATA"}
    sets = [
        "REGION=us-east-2",
        "GPU_DLAMI_AMI_ID=ami-0123",
        "RENDERED_USERDATA=/x/ud.sh",
    ]
    assert campaign.main(["render", "--template", str(path), "--set", *sets]) == 0
    doc = yaml.safe_load(capsys.readouterr().out)
    assert set(doc) <= LAGOTTO_KEYS, set(doc) - LAGOTTO_KEYS
    assert (doc["on_complete"], doc["ttl"]) == ("terminate", "6h")
    assert doc["completion_file"] == "/var/tmp/sp-campaign.done"
    assert (doc["region"], doc["ami"], doc["volume_size"]) == (
        "us-east-2",
        "ami-0123",
        200,
    )
    pol = json.loads(doc["iam_policy_document"])
    res = set()
    for statement in pol["Statement"]:
        r = statement["Resource"]
        res |= {r} if isinstance(r, str) else set(r)
    bucket = "arn:aws:s3:::sp-structure-prediction-uw2-a4269e"
    assert {bucket, f"{bucket}/sp/*"} <= res and "arn:aws:s3:::*" not in res


# ---------------------------------------------------------------- matched-vintage GPUs (#162)
def _stage_view(c):
    return [(s.name, s.kind, s.workers, s.seeds, s.ds, s.args, s.groups, s.budget_s, s.timeout_s, s.run)
            for s in c.stages]  # fmt: skip


@pytest.mark.parametrize("role", ["p5-h100", "g6e-l40s"])
def test_gpu_tuned_block_is_the_g7e_protocol_under_its_own_name(role, monkeypatch):
    from harness import campaign

    monkeypatch.setenv("SP_ROLE", role)
    c = campaign.load(CAMPAIGN / "blocks" / "gpu-tuned.yaml", {"deadline": "+5h"})
    g = campaign.load(CAMPAIGN / "blocks" / "g7e-tuned.yaml", {"deadline": "+5h"})
    # its own campaign name (results prefix), never g7e-tuned's
    assert (c.name, c.role) == (f"{role}-tuned", role)
    assert c.platform == "gpu" and c.mode == "exclusive" and not c.placeholders
    # the same stages, args, seeds and env as the published g7e rows; only the g7e-specific
    # published-row compare is gone
    assert _stage_view(c) == _stage_view(g)
    assert [s.env for s in c.stages] == [s.env for s in g.stages]
    st = {s.name: s for s in c.stages}
    assert not st["rows_gpu_stock"].check and st["rows_gpu_stock"].args == [
        "--gpu-share"
    ]


def test_gpu_tuned_block_default_role(monkeypatch):
    from harness import campaign

    monkeypatch.delenv("SP_ROLE", raising=False)
    c = campaign.load(CAMPAIGN / "blocks" / "gpu-tuned.yaml", {"deadline": "+5h"})
    assert (c.name, c.role) == ("gpu-tuned", "gpu")


def test_gpu_tuned_spawn_config_renders(capsys):
    from harness import campaign

    path = CAMPAIGN / "spawn" / "gpu-tuned.yaml"
    body = "\n".join(ln.split("#", 1)[0] for ln in path.read_text().splitlines())
    names = set(campaign.PLACEHOLDER_TOKEN.findall(body))
    assert names == {"ROLE", "REGION", "GPU_DLAMI_AMI_ID", "RENDERED_USERDATA"}
    sets = [
        "ROLE=p5-h100",
        "REGION=us-east-2",
        "GPU_DLAMI_AMI_ID=ami-0123",
        "RENDERED_USERDATA=/x/ud.sh",
    ]
    assert campaign.main(["render", "--template", str(path), "--set", *sets]) == 0
    doc = yaml.safe_load(capsys.readouterr().out)
    assert set(doc) <= LAGOTTO_KEYS, set(doc) - LAGOTTO_KEYS
    assert (doc["name"], doc["tags"]["Role"]) == ("sp-p5-h100-tuned", "p5-h100-tuned")
    assert (doc["on_complete"], doc["ttl"]) == ("terminate", "5h")
    assert doc["completion_file"] == "/var/tmp/sp-campaign.done"
    g = yaml.safe_load(
        campaign.render(
            (CAMPAIGN / "spawn" / "g7e-tuned.yaml").read_text(),
            {
                "REGION": "us-east-2",
                "GPU_DLAMI_AMI_ID": "ami-0123",
                "RENDERED_USERDATA": "/x/ud.sh",
            },
        )
    )
    assert (
        doc["iam_policy_document"] == g["iam_policy_document"]
    )  # the same scoped bucket policy
