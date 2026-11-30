"""Unit tests for the TorchNeuron-first example defaults (issue #121). CPU only, no downloads.

Every example defaults to ``device="auto"`` (TorchNeuron -> PyTorch/XLA -> CPU), with a few measured
per-example defaults. These tests read config dataclasses and the small pure helpers; nothing here
trains a model or touches the network.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

pytestmark = pytest.mark.unit

# (module, config dataclass) for every example that resolves a device.
EXAMPLE_CONFIGS = [
    ("examples.use_cases.biomedical_ner", "NerConfig"),
    ("examples.use_cases.antibody_affinity_slm", "AntibodyConfig"),
    ("examples.use_cases.crystal_cif_slm", "CrystalConfig"),
    ("examples.use_cases.distill_ner_slm", "DistillConfig"),
    ("examples.use_cases.satellite_landcover", "CVConfig"),
    ("examples.use_cases.cv_utilization_spike", "SpikeConfig"),
    ("examples.distributed.data_parallel_ner", "DDPConfig"),
]


def _config(module: str, name: str):
    return getattr(importlib.import_module(module), name)()


@pytest.mark.parametrize(("module", "name"), EXAMPLE_CONFIGS, ids=lambda v: v)
def test_every_example_defaults_to_auto(module, name):
    assert _config(module, name).device == "auto"


def test_cv_spike_compiles_by_default():
    """Utilization is measured on compiled code (TorchNeuron eager ratio 0.80 vs 2.33 compiled)."""
    cfg = _config("examples.use_cases.cv_utilization_spike", "SpikeConfig")
    assert cfg.compile is True


def test_antibody_defaults_to_fp32():
    """bf16 autocast on TorchNeuron missed the 0.40 spearman gate over 5 seeds (#24)."""
    cfg = _config("examples.use_cases.antibody_affinity_slm", "AntibodyConfig")
    assert cfg.autocast_bf16 is False


def _fake_find_spec(present: set[str]):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        top = name.split(".")[0]
        if top in {"optimum", "torch_neuronx", "torch_xla"}:
            return object() if top in present else None
        return real(name, *args, **kwargs)

    return find_spec


# --- satellite_landcover: torchrun path is XLA-only ---------------------------------------------
def test_satellite_auto_under_torchrun_uses_xla_when_importable(monkeypatch):
    from examples.use_cases.satellite_landcover import _requested_device

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec({"torch_xla"}))
    assert _requested_device("auto") == "xla"


def test_satellite_auto_under_torchrun_without_xla_raises(monkeypatch):
    from examples.use_cases.satellite_landcover import _requested_device

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec(set()))
    with pytest.raises(RuntimeError) as exc:
        _requested_device("auto")
    msg = str(exc.value)
    assert "PyTorch/XLA" in msg
    assert "examples/distributed/data_parallel_ner.py" in msg


def test_satellite_neuron_under_torchrun_still_raises(monkeypatch):
    from examples.use_cases.satellite_landcover import _requested_device

    monkeypatch.setenv("RANK", "0")
    with pytest.raises(RuntimeError, match="single-process only"):
        _requested_device("neuron")


def test_satellite_outside_torchrun_passes_device_through(monkeypatch):
    from examples.use_cases.satellite_landcover import _requested_device

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec(set()))
    for device in ("auto", "neuron", "xla", "cpu"):
        assert _requested_device(device) == device
    monkeypatch.setenv("RANK", "0")
    for device in (
        "xla",
        "cpu",
    ):  # explicit non-neuron requests are unchanged under torchrun
        assert _requested_device(device) == device


# --- biomedical_ner: NER_SMOKE no longer drops NER_DEVICE / NER_COMPILE ---------------------------
def _ner_main_cfg(monkeypatch, **env):
    m = importlib.import_module("examples.use_cases.biomedical_ner")
    for var in ("NER_SMOKE", "NER_DEVICE", "NER_COMPILE"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    seen: dict = {}
    monkeypatch.setattr(m, "run", lambda cfg: seen.update(cfg) or {})
    m.main()
    return seen


def test_ner_smoke_honours_device_and_compile(monkeypatch):
    cfg = _ner_main_cfg(
        monkeypatch, NER_SMOKE="1", NER_DEVICE="neuron", NER_COMPILE="1"
    )
    assert cfg["device"] == "neuron"
    assert cfg["compile"] is True
    assert (
        cfg["epochs"] == 1 and cfg["max_train_samples"] == 64
    )  # still the smoke config


def test_ner_smoke_alone_is_cpu(monkeypatch):
    cfg = _ner_main_cfg(monkeypatch, NER_SMOKE="1")
    assert cfg["device"] == "cpu"
    assert "compile" not in cfg


def test_ner_without_env_uses_auto_default(monkeypatch):
    m = importlib.import_module("examples.use_cases.biomedical_ner")
    cfg = _ner_main_cfg(monkeypatch)
    assert cfg == {}
    assert m.NerConfig.from_dict(cfg).device == "auto"


def test_ner_uses_shared_device_helper():
    """The private _resolve_device copy is gone; NER resolves through _device like the others."""
    m = importlib.import_module("examples.use_cases.biomedical_ner")
    assert not hasattr(m, "_resolve_device")


# --- qwen3 / tensor-parallel: optimum-neuron needs the XLA stack ----------------------------------
def test_qwen3_not_available_without_torch_xla(monkeypatch):
    from examples.use_cases.qwen3_lora_finetune import _neuron_available

    # A TorchNeuron venv: torch_neuronx present (2.13+), optimum maybe, but no torch_xla.
    monkeypatch.setattr(
        importlib.util, "find_spec", _fake_find_spec({"optimum", "torch_neuronx"})
    )
    assert _neuron_available() is False
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        _fake_find_spec({"optimum", "torch_neuronx", "torch_xla"}),
    )
    assert _neuron_available() is True


def test_qwen3_and_tp_explain_the_xla_requirement(monkeypatch, capsys):
    qwen3 = importlib.import_module("examples.use_cases.qwen3_lora_finetune")
    tp = importlib.import_module("examples.distributed.tensor_parallel_full_finetune")
    monkeypatch.setattr(
        importlib.util, "find_spec", _fake_find_spec({"optimum", "torch_neuronx"})
    )
    assert qwen3.run({}) == {}
    assert tp.run({}) == {}
    out = capsys.readouterr().out
    assert out.count("does not run in the TorchNeuron venv") == 2
    assert "PyTorch/XLA" in out


# --- _progress: the compile heads-up covers TorchNeuron too ---------------------------------------
@pytest.mark.parametrize(
    ("backend", "needle"),
    [("xla", "compiles the graph"), ("neuron", "compiles each new op/shape")],
)
def test_progress_announces_first_step_compile(capsys, backend, needle):
    from examples.use_cases._progress import StepProgress

    StepProgress("train", 10, 5, backend).announce()
    out = capsys.readouterr().out
    assert needle in out and "NOT a hang" in out


def test_progress_silent_on_cpu(capsys):
    from examples.use_cases._progress import StepProgress

    StepProgress("train", 10, 5, "cpu").announce()
    assert capsys.readouterr().out == ""


# --- one real (tiny, CPU) run: the returned dict says which backend ran ---------------------------
def test_cv_spike_run_reports_backend(capsys):
    """The harness reads ``backend`` to catch silent CPU fallbacks; auto on a laptop -> cpu."""
    pytest.importorskip("torch")
    from examples.use_cases._device import auto_backend
    from examples.use_cases.cv_utilization_spike import run

    if auto_backend() != "cpu":
        pytest.skip(
            "a Neuron backend is installed; this checks the laptop (cpu) resolution"
        )
    metrics = run(
        {"warmup_steps": 1, "timed_steps": 1, "batch_size": 2, "depth": 1}
    )  # device="auto", compile=True (ignored off TorchNeuron)
    assert metrics["backend"] == "cpu"
    assert metrics["torch_compile"] == 0.0
    assert "[device] device=auto -> cpu" in capsys.readouterr().out
