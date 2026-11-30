"""Unit tests for examples/use_cases/_device.py (CPU only).

The ``device="auto"`` tests swap in a fake ``torch`` (and fake ``torch_xla``) via ``sys.modules`` so
the neuron -> xla -> cpu order is exercised without torch or Neuron hardware installed.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

pytestmark = pytest.mark.unit

_XLA_MODULES = ("torch_xla", "torch_xla.core", "torch_xla.core.xla_model")


def test_helper_imports_without_torch_side_effects():
    mod = importlib.import_module("examples.use_cases._device")
    for name in (
        "torchneuron_available",
        "auto_backend",
        "resolve_device",
        "wrap_model",
        "device_loader",
        "to_device",
        "optimizer_step",
        "sync",
    ):
        assert callable(getattr(mod, name))


def _fake_torch(monkeypatch, neuron_available: bool | None):
    """Install a fake ``torch``: ``neuron_available=None`` means no ``torch.neuron`` at all."""
    fake = types.ModuleType("torch")
    fake.device = lambda kind: f"device:{kind}"
    fake.cuda = types.SimpleNamespace(is_available=lambda: False)
    if neuron_available is not None:
        fake.neuron = types.SimpleNamespace(is_available=lambda: neuron_available)
    monkeypatch.setitem(sys.modules, "torch", fake)


def _fake_torch_xla(monkeypatch, importable: bool):
    """Make ``import torch_xla.core.xla_model`` succeed (returning a fake) or raise ImportError."""
    if not importable:
        for name in _XLA_MODULES:
            monkeypatch.setitem(
                sys.modules, name, None
            )  # None => ImportError on import
        return
    mods = {name: types.ModuleType(name) for name in _XLA_MODULES}
    mods["torch_xla.core.xla_model"].xla_device = lambda: "xla:0"
    mods["torch_xla"].core = mods["torch_xla.core"]
    mods["torch_xla.core"].xla_model = mods["torch_xla.core.xla_model"]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize(
    ("neuron", "xla", "expected"),
    [
        (
            True,
            True,
            ("device:neuron", "neuron"),
        ),  # TorchNeuron wins even if torch_xla exists
        (True, False, ("device:neuron", "neuron")),
        (None, True, ("xla:0", "xla")),  # no torch.neuron -> PyTorch/XLA
        (False, True, ("xla:0", "xla")),  # torch.neuron sees no device -> PyTorch/XLA
        (None, False, ("device:cpu", "cpu")),
        (False, False, ("device:cpu", "cpu")),
    ],
)
def test_resolve_device_auto_order(monkeypatch, capsys, neuron, xla, expected):
    from examples.use_cases._device import auto_backend, resolve_device

    _fake_torch(monkeypatch, neuron)
    _fake_torch_xla(monkeypatch, xla)
    assert auto_backend() == expected[1]
    assert resolve_device("auto") == expected
    out = capsys.readouterr().out
    assert f"[device] device=auto -> {expected[1]}" in out
    assert (
        "falling back" not in out
    )  # auto reports its choice; it isn't a failed request


def test_resolve_device_auto_cpu_says_not_a_hardware_run(monkeypatch, capsys):
    from examples.use_cases._device import resolve_device

    _fake_torch(monkeypatch, None)
    _fake_torch_xla(monkeypatch, False)
    resolve_device("auto")
    assert "device=auto -> cpu (no TorchNeuron or torch_xla" in capsys.readouterr().out


def test_explicit_neuron_does_not_fall_through_to_xla(monkeypatch, capsys):
    """An explicit request keeps today's behaviour: CPU fallback + warning, never another backend."""
    from examples.use_cases._device import resolve_device

    _fake_torch(monkeypatch, False)
    _fake_torch_xla(monkeypatch, True)
    assert resolve_device("neuron") == ("device:cpu", "cpu")
    assert "TorchNeuron not available; falling back to CPU" in capsys.readouterr().out


def test_explicit_xla_does_not_fall_through_to_neuron(monkeypatch, capsys):
    from examples.use_cases._device import resolve_device

    _fake_torch(monkeypatch, True)
    _fake_torch_xla(monkeypatch, False)
    assert resolve_device("xla") == ("device:cpu", "cpu")
    assert "torch_xla not available; falling back to CPU" in capsys.readouterr().out


def test_explicit_requests_print_no_auto_line(monkeypatch, capsys):
    from examples.use_cases._device import resolve_device

    _fake_torch(monkeypatch, True)
    _fake_torch_xla(monkeypatch, True)
    assert resolve_device("neuron") == ("device:neuron", "neuron")
    assert resolve_device("xla") == ("xla:0", "xla")
    assert resolve_device("cuda") == ("device:cpu", "cpu")  # no CUDA -> CPU, silently
    assert "device=auto" not in capsys.readouterr().out


def test_resolve_device_neuron_falls_back_to_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from examples.use_cases._device import resolve_device

    monkeypatch.delattr(torch, "neuron", raising=False)
    device, backend = resolve_device("neuron")
    assert backend == "cpu"
    assert device == torch.device("cpu")


def test_resolve_device_cpu():
    torch = pytest.importorskip("torch")
    from examples.use_cases._device import resolve_device

    assert resolve_device("cpu") == (torch.device("cpu"), "cpu")


def test_wrap_model_non_neuron_is_identity():
    torch = pytest.importorskip("torch")
    import contextlib

    from examples.use_cases._device import wrap_model

    model = torch.nn.Linear(4, 2)
    fwd, amp = wrap_model(model, "xla", compile=True)
    assert fwd is model
    assert amp is contextlib.nullcontext


@pytest.mark.parametrize("backend", ["xla", "cpu", "cuda"])
def test_wrap_model_ignores_compile_and_autocast_off_neuron(monkeypatch, backend):
    """compile/autocast_bf16 are TorchNeuron-only, so example defaults can't change XLA/CPU runs."""
    import contextlib

    from examples.use_cases._device import wrap_model

    _fake_torch(
        monkeypatch, None
    )  # no torch needed: the non-neuron branch never touches it
    model = object()
    fwd, amp = wrap_model(model, backend, compile=True, autocast_bf16=True)
    assert fwd is model
    assert amp is contextlib.nullcontext


def test_wrap_model_neuron_branch_on_cpu_matches_model():
    torch = pytest.importorskip("torch")
    from examples.use_cases._device import wrap_model

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU()).eval()
    x = torch.randn(3, 8)
    fwd, amp = wrap_model(
        model,
        "neuron",
        compile=True,
        autocast_bf16=False,
        amp_device="cpu",
        compile_backend="eager",
    )
    assert fwd is not model  # compiled wrapper
    with torch.no_grad(), amp():
        assert torch.allclose(fwd(x), model(x))

    # With bf16 autocast the output is bf16 and close to the fp32 reference.
    fwd, amp = wrap_model(
        model,
        "neuron",
        compile=True,
        autocast_bf16=True,
        amp_device="cpu",
        compile_backend="eager",
    )
    with torch.no_grad(), amp():
        out = fwd(x)
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), model(x), atol=5e-2, rtol=5e-2)


def test_optimizer_step_on_cpu_calls_step():
    from examples.use_cases._device import optimizer_step

    calls = []

    class FakeOpt:
        def step(self):
            calls.append(1)

    optimizer_step(FakeOpt(), "cpu")
    optimizer_step(FakeOpt(), "neuron")
    assert calls == [1, 1]


def test_to_device_and_loader_passthrough_on_cpu():
    torch = pytest.importorskip("torch")
    from examples.use_cases._device import device_loader, to_device

    loader = [1, 2]
    assert device_loader(loader, torch.device("cpu"), "cpu") is loader
    batch = {"a": torch.zeros(2), "b": (torch.ones(1), torch.ones(1))}
    out = to_device(batch, torch.device("cpu"), "cpu")
    assert set(out) == {"a", "b"} and isinstance(out["b"], tuple)
    sentinel = object()
    assert (
        to_device(sentinel, None, "xla") is sentinel
    )  # MpDeviceLoader already placed it


def test_sync_forces_tensor_on_eager_backends():
    from examples.use_cases._device import sync

    forced = []

    class FakeTensor:
        def item(self):
            forced.append(1)
            return 0.0

    sync("cpu", FakeTensor())
    sync("neuron", FakeTensor())
    sync("cpu")  # no tensor: no-op
    assert forced == [1, 1]
