# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""GPU-tuned row (#139): the port's exact null-guidance skip, on stock Boltz-2 at run time.

Opt-in: `BOLTZ_FIX_SKIP_NULL_GUIDANCE=1` (set by `harness.run ... --backend gpu
--skip-null-guidance`); `harness.entry` installs it between its Trainer wrapper and the Boltz
CLI. Boltz itself is not modified.

Boltz-2's predict defaults turn contact guidance on (boltz/main.py BoltzSteeringParams:
contact_guidance_update=True, num_gd_steps=20); without --use_potentials, predict turns off
only fk_steering and physical_guidance_update. Without contact/pocket constraints and forced
templates, ContactPotentital and TemplateReferencePotential have no terms
(Potential.compute_gradient: index.shape[1] == 0 -> zeros), so the 20-step guidance loop of
every diffusion step adds exactly 0 to the denoised coordinates: small kernel launches for
nothing. With the flag, AtomDiffusion.sample runs with contact_guidance_update=False for such
inputs only, and only while fk_steering and physical_guidance_update are both off. Exact: the
skipped update is identically zero and draws no random numbers (on trn2, window 9: 20/20 CIFs
byte-identical).

The predicate and the wrapper are copied from scttfrdmn/boltz-neuron, branch sp-integration,
`boltz_neuron/sp_null_guidance.py` (commit e4ef33a; MIT License), where the port enables the
same skip with its own flag, BOLTZ_NEURON_SKIP_NULL_GUIDANCE. Changes: the flag name and log
prefix, torch imported only where a dtype is compared, and an idempotent `install()`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

FLAG = "BOLTZ_FIX_SKIP_NULL_GUIDANCE"
OFF = ("", "0", "false", "no", "off")
_MARK = "_sp_null_guidance"


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True when FLAG is set to an on value."""
    env = os.environ if environ is None else environ
    return env.get(FLAG, "").strip().lower() not in OFF


def contact_guidance_is_null(feats: Any) -> bool:
    """True when the contact-guidance potentials have no terms for `feats`.

    That is, stock compute_args returns empty: no contact pairs (ContactPotentital's index is
    feats["contact_pair_index"][0], shape [2, P]) and no forced template
    (TemplateReferencePotential).
    """
    if not isinstance(feats, dict):
        return False
    cpi = feats.get("contact_pair_index")
    if cpi is None or cpi.dim() != 3 or cpi.shape[-1] != 0:
        return False
    if "template_mask_cb" in feats and "template_force" in feats:
        import torch

        tf = feats["template_force"]
        if tf.dtype != torch.bool or bool(tf.any()):
            return False
    return True


def make_null_guidance_skip(orig_sample: Callable[..., Any]) -> Any:
    """Wrap AtomDiffusion.sample: contact guidance off when it would add exactly zero."""

    def _sample(self: Any, *a: Any, **kw: Any) -> Any:
        sa = kw.get("steering_args")
        if (
            isinstance(sa, dict)
            and sa.get("contact_guidance_update")
            and not sa.get("fk_steering")
            and not sa.get("physical_guidance_update")
            and contact_guidance_is_null(kw.get("feats"))
        ):
            kw["steering_args"] = {**sa, "contact_guidance_update": False}
            if not wrapper.skipped:
                print(
                    "[harness] contact guidance skipped: no contacts or forced templates "
                    f"({FLAG}=1)",
                    flush=True,
                )
            wrapper.skipped += 1
        return orig_sample(self, *a, **kw)

    wrapper: Any = _sample
    wrapper.skipped = 0
    wrapper.__wrapped__ = orig_sample
    setattr(wrapper, _MARK, True)
    return wrapper


def install() -> str:
    """Wrap stock `AtomDiffusion.sample` (once); return a summary for the log."""
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    if getattr(AtomDiffusion.sample, _MARK, False):
        return "AtomDiffusion.sample: null-guidance skip already installed"
    AtomDiffusion.sample = make_null_guidance_skip(AtomDiffusion.sample)  # type: ignore[method-assign]
    return (
        "AtomDiffusion.sample -> contact guidance off without contacts/forced templates "
        f"(exact; {FLAG}=1)"
    )
