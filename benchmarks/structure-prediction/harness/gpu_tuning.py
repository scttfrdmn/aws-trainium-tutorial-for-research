# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""GPU-tuned row, platform level (#137): stock Boltz-2's own torch.compile switches, at run time.

Opt-in: `BOLTZ_FIX_COMPILE=structure[,confidence]` (set by `harness.run ... --backend gpu
--gpu-compile structure`); `harness.entry` installs it beside the null-guidance skip, between
its Trainer wrapper and the Boltz CLI. Boltz itself is not modified.

Boltz-2 2.2.1's `Boltz2.__init__` has torch.compile switches: compile_pairformer,
compile_structure (passed on as `AtomDiffusion(compile_score=...)`), compile_confidence,
compile_msa and compile_templates. They are hyperparameters of the released checkpoint (all
False), not CLI flags. The hook wraps `Boltz2.load_from_checkpoint` and passes the requested
switches as True, so Boltz builds its model through its own code:
`torch.compile(module, dynamic=False, fullgraph=False)`, i.e. inductor, default mode.

Which switches act on `boltz predict` (eval mode):

* structure: the diffusion score model (`structure_module.score_model`), run once per sampling
  step (200 per structure). It holds no cuEquivariance kernels.
* confidence: the confidence module, run once per prediction. Its pairformer's cuEquivariance
  triangle kernels are `@torch.compiler.disable` in Boltz, so they stay eager graph breaks.
* pairformer, msa, template are refused. Outside training `Boltz2.forward` calls the
  uncompiled `<module>._orig_mod` (boltz2.py: "Revert to uncompiled version for validation"),
  so at predict they compile nothing and would only mislabel the row.

Loading. The released checkpoint was saved from uncompiled modules, and torch.compile's wrapper
holds its module as `_orig_mod`, so Boltz's strict load fails (`<prefix>._orig_mod.*` missing,
`<prefix>.*` unexpected). During the hooked load only, `Boltz2.load_state_dict` moves the
checkpoint keys under a compiled module onto the wrapper's `_orig_mod.` path. The load stays
strict, so every weight is still checked.

Numerics. Weights, inputs and the sampler, its random draws included, are unchanged. Only the
compiled modules' arithmetic is inductor's, which may reorder floating point: Boltz runs the
sampler with CUDA autocast off (fp32, matmul precision "highest"), and inductor's fused Triton
kernels reorder its reductions (layer norms, softmax); the confidence module runs under
bf16-mixed autocast, where a fused kernel also skips the bf16 rounding between ops. So results
are not bit-identical to stock, and a compiled row is accuracy-gated like any tuned row.
`dynamic=False` compiles once per input shape, at a target's first prediction in the process;
warmbatch times the second, so compile time stays out of `model_s` (it shows in `wall_cold_s`).
On torch 2.15 the score model is one graph per shape, and a target's second prediction (new
conditioning tensors, same shapes) reuses it without recompiling (CPU check, tiny dims).

The affinity model (boltz/main.py loads it with `affinity_mw_correction=`) is left stock.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

FLAG = "BOLTZ_FIX_COMPILE"
OFF = ("", "0", "false", "no", "off")
# --gpu-compile name -> Boltz2.__init__ switch, for the switches that act at predict, in order
SWITCHES = {"structure": "compile_structure", "confidence": "compile_confidence"}
# switches Boltz 2.2.1 has but bypasses outside training (forward runs `_orig_mod`)
INERT_AT_PREDICT = {
    "pairformer": "compile_pairformer",
    "msa": "compile_msa",
    "template": "compile_templates",
}
_MARK = "_sp_gpu_compile"
# where torch.compile's OptimizedModule keeps the original module
_WRAPPED = "_orig_mod"


def parse(value: str) -> tuple[str, ...]:
    """Switch names from a comma list, canonical (SWITCHES order, no repeats).

    Raises ValueError for an empty list, a switch that does nothing at predict, or an unknown
    name.
    """
    names = [n.strip().lower() for n in str(value).split(",") if n.strip()]
    choose = ", ".join(SWITCHES)
    if not names:
        raise ValueError(f"{FLAG}: name at least one compile switch ({choose})")
    for n in names:
        if n in INERT_AT_PREDICT:
            raise ValueError(
                f"{FLAG}: {n!r} ({INERT_AT_PREDICT[n]}) does nothing at predict: Boltz-2 "
                f"runs that module's uncompiled _orig_mod outside training (choose from {choose})"
            )
        if n not in SWITCHES:
            raise ValueError(
                f"{FLAG}: unknown compile switch {n!r} (choose from {choose})"
            )
    return tuple(n for n in SWITCHES if n in names)


def canonical(value: str) -> str:
    """The canonical FLAG value for a comma list, e.g. "structure,confidence"."""
    return ",".join(parse(value))


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True when FLAG is set to anything but an off value."""
    env = os.environ if environ is None else environ
    return env.get(FLAG, "").strip().lower() not in OFF


def requested(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The switches FLAG asks for (empty when unset or off); ValueError for a bad name."""
    env = os.environ if environ is None else environ
    return parse(env[FLAG]) if enabled(env) else ()


def compile_kwargs(names: Sequence[str]) -> dict[str, bool]:
    """Boltz2 constructor keyword arguments for the switch names."""
    return {SWITCHES[n]: True for n in parse(",".join(names))}


# ------------------------------------------------------------------------- the strict load


def compiled_prefixes(module: Any) -> list[str]:
    """Names of the submodules torch.compile wrapped (each holds its original as `_orig_mod`)."""
    names = [
        n
        for n, m in module.named_modules()
        if n and _WRAPPED in (getattr(m, "_modules", None) or {})
    ]
    return sorted(names, key=len, reverse=True)


def remap_key(key: str, prefixes: Sequence[str]) -> str:
    """`key` moved onto the wrapper's `_orig_mod` path of the first compiled prefix it is under."""
    for p in prefixes:
        if key == p or key.startswith(p + "."):
            rest = key[len(p) :]
            if rest == f".{_WRAPPED}" or rest.startswith(f".{_WRAPPED}."):
                return key
            return f"{p}.{_WRAPPED}{rest}"
    return key


def remap_state_dict(state_dict: Mapping[str, Any], prefixes: Sequence[str]) -> Any:
    """A copy of `state_dict` (and its `_metadata`) with keys under compiled modules remapped.

    Only names change: the same tensor objects, in the same order.
    """
    if not prefixes:
        return state_dict
    out: Any = OrderedDict((remap_key(k, prefixes), v) for k, v in state_dict.items())
    meta = getattr(state_dict, "_metadata", None)
    if meta is not None:
        out._metadata = OrderedDict(
            (remap_key(k, prefixes), v) for k, v in meta.items()
        )
    return out


@contextlib.contextmanager
def _load_through_compile_wrappers(cls: Any) -> Iterator[None]:
    """While active, `cls.load_state_dict` remaps checkpoint keys onto compiled modules."""
    own = "load_state_dict" in cls.__dict__
    saved = cls.__dict__.get("load_state_dict")
    base = cls.load_state_dict

    def load_state_dict(self: Any, state_dict: Any, *args: Any, **kwargs: Any) -> Any:
        mapped = remap_state_dict(state_dict, compiled_prefixes(self))
        return base(self, mapped, *args, **kwargs)

    cls.load_state_dict = load_state_dict
    try:
        yield
    finally:
        if own:
            cls.load_state_dict = saved
        else:
            del cls.load_state_dict


# ------------------------------------------------------------------------- the hook


def _classmethod_function(cls: Any, name: str) -> Callable[..., Any]:
    """The function under a classmethod.

    That is `classmethod.__func__`, or the `.method` of Lightning 2.x's
    `_restricted_classmethod_impl` (LightningModule.load_from_checkpoint).
    """
    raw = inspect.getattr_static(cls, name)
    for attr in ("__func__", "method"):
        fn = getattr(raw, attr, None)
        if callable(fn):
            return fn
    raise TypeError(f"{cls.__name__}.{name} is not a classmethod")


def make_load_hook(
    orig_load: Callable[..., Any], switches: Mapping[str, bool]
) -> Callable[..., Any]:
    """Wrap the function under `load_from_checkpoint`: build the model with `switches` set.

    The affinity model (loaded with `affinity_mw_correction=`) passes through unchanged.
    """

    def _load(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if "affinity_mw_correction" in kwargs:
            return orig_load(cls, *args, **kwargs)
        kwargs.update(switches)
        if not hook.calls:
            on = ", ".join(f"{k}=True" for k in switches)
            print(f"[harness] Boltz2 built with {on} ({FLAG})", flush=True)
        hook.calls += 1
        with _load_through_compile_wrappers(cls):
            return orig_load(cls, *args, **kwargs)

    hook: Any = _load
    hook.calls = 0
    hook.switches = dict(switches)
    hook.__wrapped__ = orig_load
    setattr(hook, _MARK, True)
    return hook


def install(names: Sequence[str], cls: Any = None) -> str:
    """Wrap `Boltz2.load_from_checkpoint` (once) to compile `names`; return a log summary."""
    if cls is None:
        from boltz.model.models.boltz2 import Boltz2 as cls
    switches = compile_kwargs(names)
    params = inspect.signature(cls.__init__).parameters
    missing = [k for k in switches if k not in params]
    if missing:
        raise RuntimeError(f"{cls.__name__}.__init__ has no {', '.join(missing)}")
    fn = _classmethod_function(cls, "load_from_checkpoint")
    if getattr(fn, _MARK, False):
        return f"{cls.__name__}.load_from_checkpoint: compile hook already installed"
    cls.load_from_checkpoint = classmethod(make_load_hook(fn, switches))
    on = ", ".join(f"{k}=True" for k in switches)
    return (
        f"{cls.__name__}.load_from_checkpoint -> {on} (Boltz's own torch.compile, inductor; "
        f"{FLAG}={','.join(n for n in SWITCHES if SWITCHES[n] in switches)})"
    )
