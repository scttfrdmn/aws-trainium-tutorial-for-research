"""Unit tests for the TorchNeuron-default registry and backend-aware harness (issue #121).

The default examples run on TorchNeuron; ``<key>_xla`` entries are the optional PyTorch/XLA path.
Pre-#121 artifacts map onto today's keys, and a full run that reports the wrong backend fails.
No AWS, Neuron, or torch needed.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from validation import registry, render_status
from validation import run_on_hardware as roh
from validation.provenance import ValidationResult

pytestmark = pytest.mark.unit


def test_defaults_are_torchneuron_on_trn2():
    """Every default entry runs explicitly on TorchNeuron (never relies on device="auto")."""
    assert [e.key for e in registry.EXAMPLES] == [
        "ner_biomedical",
        "satellite_landcover",
        "cv_utilization_spike",
        "distill_ner_slm",
        "antibody_affinity_slm",
        "crystal_cif_slm",
        "serve_ner",
    ]
    for ex in (*registry.EXAMPLES, *registry.TORCHNEURON_EXTRAS):
        assert ex.backend == "neuron" and ex.full_config["device"] == "neuron"
        assert ex.instances == ("trn2.3xlarge",)
        assert ex.smoke_config["device"] == "cpu"
    assert registry.get("cv_utilization_spike").full_config["compile"] is True
    assert registry.get("antibody_affinity_slm").full_config["autocast_bf16"] is False


@pytest.mark.parametrize(
    "ex", [e for e in registry.EXAMPLES if e.xla_twin], ids=lambda e: e.key
)
def test_xla_entry_derived_from_default(ex):
    """Each default has a ``<key>_xla`` twin: same module, gates, smoke and seeds; XLA device."""
    xla = registry.get(f"{ex.key}_xla")
    assert xla in registry.XLA_EXAMPLES and xla.backend == "xla"
    assert (xla.module, xla.thresholds, xla.smoke_config) == (
        ex.module,
        ex.thresholds,
        ex.smoke_config,
    )
    assert (xla.default_seeds, xla.gate) == (ex.default_seeds, ex.gate)
    assert xla.full_config["device"] == "xla"
    assert not {"compile", "autocast_bf16"} & set(xla.full_config)  # TorchNeuron-only
    assert xla.instances == ("trn1.2xlarge",)


def test_xla_full_configs_match_the_pre_121_entries():
    """Deriving the XLA entries must not change what an XLA validation run executes."""
    assert {e.key: e.full_config for e in registry.XLA_EXAMPLES} == {
        "ner_biomedical_xla": {
            "epochs": 3,
            "device": "xla",
            "train_batch_size": 32,
            "eval_batch_size": 32,
            "max_length": 64,
        },
        "satellite_landcover_xla": {
            "device": "xla",
            "epochs": 5,
            "scenes": ("32/U/PU/2021/7/S2A_32UPU_20210705_0_L2A",),
            "patches_per_side": 16,
        },
        "cv_utilization_spike_xla": {"device": "xla"},
        "distill_ner_slm_xla": {
            "device": "xla",
            "teacher_epochs": 2,
            "distill_epochs": 3,
            "max_train_samples": 2000,
            "max_eval_samples": 600,
        },
        "antibody_affinity_slm_xla": {"device": "xla", "epochs": 8},
        "crystal_cif_slm_xla": {
            "device": "xla",
            "epochs": 1,
            "max_train_samples": 8000,
            "max_eval_samples": 1000,
            "validity_samples": 20,
        },
    }


def test_get_and_for_backend():
    """get() searches every set (incl. torchrun); for_backend picks the --all set."""
    for key in (
        "ner_biomedical",
        "ner_biomedical_compile",
        "ner_biomedical_xla",
        "ddp_ner",
    ):
        assert registry.get(key) is not None
    assert (
        registry.get("ner_biomedical_torchneuron") is None
    )  # legacy keys aren't entries
    assert registry.for_backend("neuron") == registry.EXAMPLES
    assert registry.for_backend("xla") == registry.XLA_EXAMPLES
    with pytest.raises(ValueError):
        registry.for_backend("cuda")
    with pytest.raises(ValueError):
        registry.Example(key="x", module="m", backend="cpu")


@pytest.mark.parametrize(
    ("artifact", "key"),
    [
        # pre-#121 default (XLA) runs carried no variant
        ({"example": "examples.use_cases.biomedical_ner"}, "ner_biomedical_xla"),
        (
            {"example": "examples.use_cases.antibody_affinity_slm"},
            "antibody_affinity_slm_xla",
        ),
        # pre-#121 TorchNeuron variants
        ({"variant": "ner_biomedical_torchneuron"}, "ner_biomedical"),
        ({"variant": "ner_biomedical_torchneuron_compile"}, "ner_biomedical_compile"),
        ({"variant": "cv_utilization_spike_torchneuron"}, "cv_utilization_spike_eager"),
        (
            {"variant": "cv_utilization_spike_torchneuron_compile"},
            "cv_utilization_spike",
        ),
        (
            {"variant": "antibody_affinity_slm_torchneuron"},
            "antibody_affinity_slm_bf16",
        ),
        # new artifacts record today's key
        ({"variant": "crystal_cif_slm_xla"}, "crystal_cif_slm_xla"),
        ({"variant": "ner_biomedical"}, "ner_biomedical"),
        # not an example (probe artifacts)
        ({"example": "validation.torchneuron_smoke"}, None),
    ],
)
def test_canonical_key(artifact, key):
    assert registry.canonical_key(artifact) == key


def test_legacy_artifacts_render_into_todays_rows(tmp_path: Path, monkeypatch):
    """Artifacts written before #121 land in the matching TorchNeuron / XLA rows."""
    ner = "examples.use_cases.biomedical_ner"
    for variant, inst, f1 in (
        (None, "trn1.2xlarge", 0.848),  # old default = XLA
        ("ner_biomedical_torchneuron", "trn2.3xlarge", 0.849),
    ):
        ValidationResult(
            example=ner,
            status="passed",
            instance_type=inst,
            variant=variant,
            metrics={"eval_f1": f1},
        ).write(tmp_path)
    monkeypatch.setattr(render_status, "RESULTS_DIR", tmp_path)
    out = render_status.render()
    assert "| `ner_biomedical` | ✅ passed | trn2.3xlarge" in out and "0.8490" in out
    assert (
        "| `ner_biomedical_xla` | ✅ passed | trn1.2xlarge" in out and "0.8480" in out
    )
    assert "**Coverage: 1/7" in out and "**XLA coverage: 1/6" in out
    assert out.index("## TorchNeuron") < out.index("## PyTorch/XLA")


def _fake_example(monkeypatch, metrics: dict) -> None:
    mod = types.SimpleNamespace(run=lambda config: dict(metrics))
    monkeypatch.setattr(roh.importlib, "import_module", lambda name: mod)
    monkeypatch.setattr(roh, "capture_environment", lambda r, clock=None: r)


@pytest.mark.parametrize(
    ("reported", "status", "error"),
    [
        ("neuron", "passed", None),
        ("cpu", "failed", "ran on backend 'cpu', expected 'neuron'"),
        (None, "failed", "ran on backend None, expected 'neuron'"),
    ],
)
def test_full_run_must_use_entry_backend(monkeypatch, reported, status, error):
    """A full run that fell back (or didn't say) fails, even with passing metrics."""
    metrics = {"eval_f1": 0.9}
    if reported:
        metrics["backend"] = reported
    _fake_example(monkeypatch, metrics)
    r = roh._run_one(registry.get("ner_biomedical"), smoke=False, clock=None)
    assert (r.status, r.backend, r.variant) == (status, reported, "ner_biomedical")
    assert r.metrics == {"eval_f1": 0.9}  # the backend string isn't a metric
    if error:
        assert error in r.error


def test_xla_entry_expects_xla_and_smoke_is_exempt(monkeypatch):
    """An XLA entry needs backend xla; a CPU smoke run of any entry is fine."""
    _fake_example(monkeypatch, {"eval_f1": 0.9, "backend": "xla"})
    assert (
        roh._run_one(registry.get("ner_biomedical_xla"), smoke=False, clock=None).status
        == "passed"
    )
    _fake_example(monkeypatch, {"eval_f1": 0.0, "backend": "cpu"})
    assert (
        roh._run_one(registry.get("ner_biomedical"), smoke=True, clock=None).status
        == "passed"
    )


def test_run_local_backend_selects_set_dlami_and_guard(monkeypatch, capsys):
    """--backend picks the --all set, the DLAMI family, and the venv guard of the launch."""
    from validation import launcher

    families = []

    def fake_resolve(
        region, pytorch_version="2.9", os_version="ubuntu-24.04", family=None
    ):
        families.append(family)
        return "ami-0resolved"

    monkeypatch.setattr(launcher, "resolve_neuron_dlami", fake_resolve)
    base = ["--launcher", "awscli", "--bootstrap"]
    assert roh.main(base) == 0
    out = capsys.readouterr().out
    assert "--all --backend neuron" in out and "TorchNeuron stack OK" in out
    assert "trn2.3xlarge" in out and "ap-southeast-4" in out
    assert roh.main([*base, "--backend", "xla", "--instance", "trn1.2xlarge"]) == 0
    out = capsys.readouterr().out
    assert "--all --backend xla" in out and "XLA stack OK" in out
    assert families == ["multi-framework", "pytorch-2.9"]


def test_run_local_rejects_cross_backend_keys(capsys):
    """One launch = one venv: an XLA key under --backend neuron (or vice versa) is an error."""
    assert roh.main(["--example", "ner_biomedical_xla", "--launcher", "awscli"]) == 2
    assert "not on --backend neuron" in capsys.readouterr().err
    assert roh.main(["--example", "ner_biomedical", "--backend", "xla"]) == 2
    assert roh.main(["--example", "nope"]) == 2


def test_backend_is_recorded_in_artifact(tmp_path: Path):
    """``backend`` serializes, and artifacts predating it load with None."""
    r = ValidationResult(example="m", status="passed", backend="neuron")
    data = json.loads(r.write(tmp_path).read_text())
    assert data["backend"] == "neuron"
    del data["backend"]
    assert ValidationResult.from_dict(data).backend is None


def test_cache_url_maps_to_the_backend_cache(capsys):
    """--cache-url sets TorchNeuron's local NEFF cache on neuron and NEURON_COMPILE_CACHE_URL on xla."""
    base = ["--launcher", "awscli", "--image-id", "ami-0x"]
    assert roh.main([*base, "--cache-url", "/data/neff"]) == 0
    out = capsys.readouterr().out
    assert "TORCH_NEURONX_NEFF_CACHE_DIR=/data/neff" in out
    assert "NEURON_COMPILE_CACHE_URL" not in out
    assert (
        roh.main([*base, "--cache-url", "s3://b/c"]) == 2
    )  # TorchNeuron has no S3 cache
    assert "applies to --backend xla only" in capsys.readouterr().err
    xla = [
        *base,
        "--backend",
        "xla",
        "--instance",
        "trn1.2xlarge",
        "--cache-url",
        "s3://b/c",
    ]
    assert roh.main(xla) == 0
    assert "NEURON_COMPILE_CACHE_URL=s3://b/c" in capsys.readouterr().out


def test_serving_entry_is_torchneuron_only():
    """serve_ner (#25) is a TorchNeuron default with no XLA twin: XLA inference ended on Trn2/Trn3."""
    ex = registry.get("serve_ner")
    assert ex in registry.EXAMPLES and not ex.xla_twin
    assert registry.get("serve_ner_xla") is None
    assert ex.thresholds == {"logit_fidelity": 0.99}
    assert ex.full_config == {"device": "neuron"}
