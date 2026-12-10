"""Catalog of validatable tutorial examples.

Each entry declares how to run an example under the harness and what "passing" means. Keeping this
as typed Python (not YAML) avoids a parser dependency and lets the thresholds be reviewed in code.

An example is *validatable* iff it exposes a module-level callable:

    def run(config: dict) -> dict[str, float]: ...

returning a flat dict of metric_name -> value (plus ``"backend"``: the device backend that actually
ran). The harness imports the module, calls run(), times it, checks that it ran on the entry's
``backend``, and checks the returned metrics against `thresholds` (metric >= min).

Three sets (issue #121): ``EXAMPLES`` -- the default path, TorchNeuron (native backend, Trn2/Trn3);
this is what ``--all`` runs and what VALIDATED.md's coverage line counts. ``TORCHNEURON_EXTRAS`` --
other TorchNeuron configurations of the same examples, listed but not counted. ``XLA_EXAMPLES`` --
the optional PyTorch/XLA path (``<key>_xla``; the only path on Trn1), with its own coverage line.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Example:
    """A validatable example and its pass criteria."""

    key: str  # short id, e.g. "ner_biomedical"
    module: str  # importable module path, e.g. "examples.use_cases.biomedical_ner"
    entrypoint: str = "run"  # callable name inside the module
    instances: tuple[str, ...] = ("trn2.3xlarge",)  # validated baselines
    thresholds: dict[str, float] = field(default_factory=dict)  # metric -> minimum
    smoke_config: dict = field(default_factory=dict)  # tiny config for CPU smoke test
    full_config: dict = field(default_factory=dict)  # real config for hardware run
    est_runtime_min: float = 0.0  # rough wall-clock estimate for planning
    description: str = ""
    validated_note: str = (
        ""  # for TORCHRUN_EXAMPLES: the observed hardware result (manual launch)
    )
    # Seeds a full (non-smoke) hardware run uses when `--seeds` isn't given; () = one unseeded run.
    default_seeds: tuple[int, ...] = ()
    # How a seed sweep is judged in VALIDATED.md / --check: "each" = every seed must pass on its
    # own; "mean" = the MEAN of each gated metric over >= len(default_seeds) seeds must meet its
    # threshold (per-seed artifacts still record their own pass/fail).
    gate: str = "each"
    # Device backend a full run must actually use ("neuron" = TorchNeuron, "xla" = PyTorch/XLA). The
    # harness fails a run whose example reports a different backend (e.g. a silent CPU fallback).
    backend: str = "neuron"
    # Whether XLA_EXAMPLES derives a `<key>_xla` twin. False for TorchNeuron-only examples (e.g.
    # serving on Trn2/Trn3, where PyTorch/XLA inference ended in Neuron 2.34).
    xla_twin: bool = True

    def __post_init__(self) -> None:
        """Reject an unknown gate kind or backend at registry-definition time."""
        if self.gate not in ("each", "mean"):
            raise ValueError(
                f"{self.key}: gate must be 'each' or 'mean', not {self.gate!r}"
            )
        if self.backend not in ("neuron", "xla"):
            raise ValueError(
                f"{self.key}: backend must be 'neuron' or 'xla', not {self.backend!r}"
            )


# The default path: TorchNeuron on Trn2 (``device="neuron"`` set explicitly, so a harness run never
# depends on what ``device="auto"`` finds). Counted in VALIDATED.md's coverage line.
EXAMPLES: tuple[Example, ...] = (
    Example(
        key="ner_biomedical",
        module="examples.use_cases.biomedical_ner",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # seqeval F1 on the validation split. A real fine-tuned token classifier on BC5CDR/NCBI
        # clears ~0.80 F1 comfortably; we gate at 0.75 to catch a broken training loop without
        # being flaky on small epoch counts.
        thresholds={"eval_f1": 0.75},
        smoke_config={
            "epochs": 1,
            "max_train_samples": 64,
            "max_eval_samples": 64,
            "device": "cpu",
        },
        # Tuned for efficient hardware validation: a larger batch (fewer steps/epoch on a single
        # NeuronCore) and 3 epochs reach F1>=0.75 on NCBI-disease without a long run. eager
        # attention (the example default) is required on the XLA path, where sdpa produces nan in
        # bf16; TorchNeuron's bf16 SDPA stays finite, but the example keeps one setting for both.
        full_config={
            "epochs": 3,
            "device": "neuron",
            "train_batch_size": 32,
            "eval_batch_size": 32,
            # NCBI-disease sentences are short; max_length=64 covers the vast majority and ~halves
            # per-step compute vs 128 (single-NeuronCore eager BERT is throughput-bound, not
            # compile-bound, once shapes are fixed). Keeps the validation run to ~15 min.
            "max_length": 64,
        },
        est_runtime_min=18.0,
        description="Token-classification NER fine-tune on a real biomedical corpus (TorchNeuron).",
    ),
    Example(
        key="satellite_landcover",
        module="examples.use_cases.satellite_landcover",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # RODA Sentinel-2 + WorldCover land-cover. Patches are labeled by MAJORITY WorldCover class
        # (mixed-class patches → inherent label noise), so this is harder than the pre-tiled EuroSAT
        # benchmark; gate at 0.60 (the 1-epoch CPU smoke already hits ~0.77) to catch a broken
        # pipeline without being flaky. Needs `rasterio` on the instance to read COGs from S3.
        thresholds={"eval_acc": 0.60},
        smoke_config={
            "device": "cpu",
            "epochs": 1,
            "scenes": ("32/U/PU/2021/7/S2A_32UPU_20210705_0_L2A",),
            "patches_per_side": 16,
            "train_batch_size": 16,
            "eval_batch_size": 16,
        },
        # One scene's patches (484) at 16 patches/side, 5 epochs — enough to clear the 0.60 gate on a
        # single NeuronCore in a reasonable wall-clock (the small CNN is slow per-step on 1 core; more
        # scenes/epochs raise accuracy but cost time). Eval runs on CPU (see _evaluate note).
        full_config={
            "device": "neuron",
            "epochs": 5,
            "scenes": ("32/U/PU/2021/7/S2A_32UPU_20210705_0_L2A",),
            "patches_per_side": 16,
        },
        est_runtime_min=20.0,
        description="Satellite land-cover CNN: RODA Sentinel-2 + WorldCover (vision; TorchNeuron).",
    ),
    Example(
        key="cv_utilization_spike",
        module="examples.use_cases.cv_utilization_spike",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # The spike's thesis: a ViT-shaped model fills the 128x128 systolic array far better than a
        # small CNN. Measured 2.33x on trn2.3xlarge (TorchNeuron, compiled) and 5.1x on trn1.2xlarge
        # (XLA); gate at 2.0x so a regression that inverts the
        # relationship fails, without being flaky on step-time noise. (On CPU the ratio flips < 1,
        # which is why this gates only the hardware run.)
        thresholds={"vit_over_cnn_tflops": 2.0},
        smoke_config={
            "device": "cpu",
            "warmup_steps": 1,
            "timed_steps": 2,
            "batch_size": 8,
            "depth": 2,
        },
        # Compiled (the example default): eager TorchNeuron under-fills the array (ratio 0.80 on
        # trn2.3xlarge), torch.compile(backend="neuron") reaches 2.33. See cv_utilization_spike_eager.
        full_config={"device": "neuron", "compile": True},
        est_runtime_min=12.0,
        description="Measures Trainium under-utilization: CNN vs ViT achieved TFLOP/s (TorchNeuron).",
    ),
    Example(
        key="distill_ner_slm",
        module="examples.use_cases.distill_ner_slm",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # Distill the NER teacher into a small student. Gate on student_f1: a 4-layer student on
        # NCBI-disease clears ~0.55 comfortably while staying well below the ~0.80 teacher, so the
        # gate catches a broken distillation loop without being flaky. (Also checks the student
        # actually learned something, vs. the smoke run's near-zero F1.)
        thresholds={"student_f1": 0.55},
        smoke_config={
            "device": "cpu",
            "teacher_epochs": 1,
            "distill_epochs": 1,
            "max_train_samples": 64,
            "max_eval_samples": 64,
            # From-scratch tiny student for a fast offline CPU smoke (no pretrained download).
            "student_from_pretrained": None,
            "student_layers": 2,
            "student_hidden": 128,
            "student_heads": 2,
            "student_intermediate": 256,
        },
        # Cap train/eval so the inline teacher fine-tune + distillation finish in a watchable time on
        # a single NeuronCore (the full NCBI set × 5 total epochs is hours on 1 core). 2000 sentences
        # is ample for a distilled 4-layer student to clear the 0.55 F1 gate.
        full_config={
            "device": "neuron",
            "teacher_epochs": 2,
            "distill_epochs": 3,
            "max_train_samples": 2000,
            "max_eval_samples": 600,
        },
        est_runtime_min=30.0,
        description="Knowledge distillation: NER teacher → small student SLM (TorchNeuron).",
    ),
    Example(
        key="antibody_affinity_slm",
        module="examples.use_cases.antibody_affinity_slm",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # ESM-2 fine-tuned to predict antibody binding affinity. Gate on Spearman rank correlation:
        # a fine-tuned small protein LM on a single AbBibench complex should clear ~0.40 comfortably;
        # gate there so a broken regressor (correlation ~0) fails without being flaky on a hard task.
        thresholds={"spearman": 0.40},
        # Gated on a 5-seed MEAN, not a single run: at the old learning rate (3e-4) Spearman across
        # seeds varied widely (trn2, 2026-10-29: 0.41±0.12, one seed 0.21). The example now trains at
        # 3e-5 (#155): CPU fp32 seeds 1-10 0.678±0.069, lowest seed 0.539.
        # The _xla and _bf16 entries inherit both fields via replace().
        default_seeds=(1, 2, 3, 4, 5),
        gate="mean",
        smoke_config={
            "device": "cpu",
            "epochs": 1,
            "max_train_samples": 48,
            "max_eval_samples": 32,
        },
        # fp32 (the example default): bf16 autocast hurts this regression on TorchNeuron -- 5-seed
        # spearman 0.354±0.023 with it vs 0.430±0.091 without (trn2.3xlarge, 2026-10-29 / 11-01).
        full_config={"device": "neuron", "epochs": 8, "autocast_bf16": False},
        est_runtime_min=15.0,
        description="Antibody binding-affinity regression with ESM-2 protein LM (TorchNeuron).",
    ),
    Example(
        key="crystal_cif_slm",
        module="examples.use_cases.crystal_cif_slm",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # CrystaLLM-style char GPT generating crystal CIFs. Gated metric is inv_val_perplexity
        # (= 1/perplexity, in (0,1], higher is better). A trained char-LM on structured CIF text
        # reaches low single-digit perplexity (inv >= 0.1, i.e. perplexity <= 10); gate there so a
        # broken/untrained model (smoke perplexity ~79 → inv ~0.013) fails. The example ALSO reports
        # a pymatgen-based `validity_rate` (fraction of generated CIFs that parse to a real
        # structure) — reported, NOT gated, since validity on a short run is noisy.
        thresholds={"inv_val_perplexity": 0.1},
        smoke_config={
            "device": "cpu",
            "epochs": 1,
            "max_train_samples": 64,
            "max_eval_samples": 32,
            "n_layer": 2,
            "n_head": 2,
            "n_embd": 64,
            "block_size": 128,
            "sample_tokens": 64,
            "validity_samples": 4,
        },
        # Cap to 8000 CIFs for the validation run so a single-core pass is watchable (the full 36k
        # corpus is a much longer run — scale up for a stronger model). 8k structured CIFs is plenty
        # for the char-LM to clear the perplexity gate.
        full_config={
            "device": "neuron",
            "epochs": 1,
            "max_train_samples": 8000,
            "max_eval_samples": 1000,
            "validity_samples": 20,
        },
        est_runtime_min=40.0,
        description="CrystaLLM-style char GPT: composition → crystal-structure CIF (TorchNeuron).",
    ),
    Example(
        key="serve_ner",
        module="examples.use_cases.serve_ner",
        entrypoint="run",
        instances=("trn2.3xlarge",),
        # Serving the NER token classifier with TorchNeuron (#25): eager and torch.compile, fp32.
        # Gated on fidelity to a CPU fp32 reference (1 - relative L2 error of the logits): fp32 on
        # the device should be ~1e-5 off, so 0.99 catches a broken serving path without being
        # flaky. Latency and first-call (compile) cost are reported, not gated.
        thresholds={"logit_fidelity": 0.99},
        smoke_config={
            "device": "cpu",
            "model_name": "hf-internal-testing/tiny-random-bert",
            "batch_sizes": (1, 2),
            "warmup_iters": 1,
            "timed_iters": 3,
        },
        full_config={"device": "neuron"},
        est_runtime_min=6.0,
        description="Serving the NER token classifier on Trn2/Trn3: TorchNeuron eager + torch.compile (TorchNeuron).",
        # PyTorch/XLA inference ended on Trn2/Trn3 in Neuron 2.34; Inf2 serving is complete_workflow.
        xla_twin=False,
    ),
)

# Examples that are NOT in the single-process auto-registry above because they require a multi-process
# torchrun launch (one process per NeuronCore), which `run_on_hardware.py` does not yet orchestrate.
# They are built to the same standards and validated by launching torchrun manually. Listed here so
# they're discoverable and so VALIDATED.md isn't polluted with misleading "failed" rows.
TORCHRUN_EXAMPLES: tuple[Example, ...] = (
    Example(
        key="qwen3_lora",
        module="examples.use_cases.qwen3_lora_finetune",
        entrypoint="run",
        instances=("trn1.32xlarge", "trn2.3xlarge"),
        thresholds={},  # validated by inspecting train_loss from a manual torchrun launch
        est_runtime_min=30.0,
        description="Qwen3 LoRA SFT via optimum-neuron (torchrun; hardware-only; XLA-only: optimum-neuron needs the PyTorch/XLA stack).",
        validated_note=(
            "Qwen3-8B, full epoch on 32 cores: loss 1.93→1.43, ~5s/step, MFU ~29% (trn1.32xlarge); "
            "trn2.3xlarge, Qwen3-1.7B TP=2: 597 steps in 34 min, final loss 1.40 (optimum-neuron "
            "0.4.5 on its pinned torch-neuronx 2.8 / Python 3.11 stack)"
        ),
    ),
    Example(
        key="ddp_ner",
        module="examples.distributed.data_parallel_ner",
        entrypoint="run",
        instances=("trn1.2xlarge", "trn2.3xlarge"),
        thresholds={"eval_f1": 0.75},
        est_runtime_min=20.0,
        description="Data-parallel NER across NeuronCores (torchrun; native DDP on TorchNeuron by default, XLA DDP optional).",
        validated_note=(
            "2-core data-parallel: eval_f1 0.826, gradient all-reduce verified (trn1.2xlarge); "
            "trn2.3xlarge / Neuron 2.33, 2 logical cores: eval_f1 0.826, 11.6 samples/s; "
            "native PyTorch DDP on TorchNeuron (DDP_DEVICE=neuron, backend 'neuron'): eval_f1 0.833, "
            "117 samples/s, replicas in sync"
        ),
    ),
    Example(
        key="tp_full_finetune",
        module="examples.distributed.tensor_parallel_full_finetune",
        entrypoint="run",
        instances=("trn1.2xlarge", "trn2.3xlarge"),
        thresholds={},  # torchrun example — validated by manual launch, not auto-gated
        est_runtime_min=25.0,
        description="Tensor-parallel FULL fine-tune: 1 core OOMs; TP=2 shards but stays tight (optimum-neuron; torchrun; hardware-only; XLA-only).",
        validated_note=(
            "Full FT, 16.00 GB/core HBM ceiling: 1 core OOMs (Qwen3-1.7B 17.87 GB compile; "
            "Llama-3.2-1B runtime). TP=2 shards the model + trains steps (Llama), but full FT is "
            "marginal — Qwen3-1.7B 19.59 GB/core, Llama-3.2-1B 15.958 GB (32 MB over). TP necessary, "
            "not sufficient on 2 cores → LoRA here, full FT on trn1.32xlarge. "
            "trn2.3xlarge (Neuron 2.33, optimum-neuron 0.4.5): TP=4 fits and trains (20/20 steps, "
            "final loss 1.72, ~11.4 GiB/core, 29 min of which ~28 min compile); TP=2 OOMs after 2 "
            "steps (NRT_RESOURCE loading collectives, reproduced twice)."
        ),
    ),
)


def _default(key: str) -> Example:
    """The default (TorchNeuron) entry for ``key``."""
    return next(ex for ex in EXAMPLES if ex.key == key)


# Other TorchNeuron configurations of the default examples: listed in VALIDATED.md, not counted.
TORCHNEURON_EXTRAS: tuple[Example, ...] = (
    replace(
        _default("ner_biomedical"),
        key="ner_biomedical_compile",
        full_config={**_default("ner_biomedical").full_config, "compile": True},
        description="NER fine-tune on TorchNeuron with torch.compile(backend='neuron').",
    ),
    # Eager TorchNeuron: the ViT/CNN ratio is 0.80 (trn2.3xlarge), below the 2.0 gate by design --
    # it shows why utilization has to be measured on compiled code (the default entry compiles).
    replace(
        _default("cv_utilization_spike"),
        key="cv_utilization_spike_eager",
        full_config={"device": "neuron", "compile": False},
        description="CNN vs ViT utilization spike on TorchNeuron, eager (no torch.compile).",
    ),
    # The retired bf16-autocast configuration (every pre-#121 antibody TorchNeuron artifact).
    replace(
        _default("antibody_affinity_slm"),
        key="antibody_affinity_slm_bf16",
        full_config={"device": "neuron", "epochs": 8, "autocast_bf16": True},
        description="ESM-2 antibody-affinity regression on TorchNeuron with bf16 autocast.",
    ),
)

# Keys only TorchNeuron understands; dropped from the derived XLA configs (no-ops there).
_NEURON_ONLY_KEYS = ("compile", "autocast_bf16")


def _xla_variant(ex: Example) -> Example:
    """Derive the optional PyTorch/XLA entry ``<key>_xla`` (same module, gates, smoke, seeds)."""
    full = {k: v for k, v in ex.full_config.items() if k not in _NEURON_ONLY_KEYS}
    return replace(
        ex,
        key=f"{ex.key}_xla",
        backend="xla",
        instances=("trn1.2xlarge",),
        thresholds=dict(ex.thresholds),
        smoke_config=dict(ex.smoke_config),
        full_config={**full, "device": "xla"},
        description=ex.description.replace("(TorchNeuron)", "(PyTorch/XLA)").replace(
            "; TorchNeuron)", "; PyTorch/XLA)"
        ),
    )


# The optional PyTorch/XLA path (torch-neuronx 2.9): the only path on Trn1. Own coverage line.
XLA_EXAMPLES: tuple[Example, ...] = tuple(
    _xla_variant(ex) for ex in EXAMPLES if ex.xla_twin
)

# Registry keys of artifacts written before #121 re-keyed the registry, mapped to today's keys.
# (Artifacts with no variant at all were the then-default XLA runs; see canonical_key.)
LEGACY_KEYS: dict[str, str] = {
    "ner_biomedical_torchneuron": "ner_biomedical",
    "ner_biomedical_torchneuron_compile": "ner_biomedical_compile",
    "satellite_landcover_torchneuron": "satellite_landcover",
    "cv_utilization_spike_torchneuron": "cv_utilization_spike_eager",
    "cv_utilization_spike_torchneuron_compile": "cv_utilization_spike",
    "distill_ner_slm_torchneuron": "distill_ner_slm",
    # Every artifact under this key predates the switch to fp32 (#24), so it was a bf16 run.
    "antibody_affinity_slm_torchneuron": "antibody_affinity_slm_bf16",
    "crystal_cif_slm_torchneuron": "crystal_cif_slm",
}


def canonical_key(artifact: dict) -> str | None:
    """Registry key a result artifact belongs to (None if it matches no entry).

    New artifacts record their key as ``variant``. Older ones used ``_torchneuron`` keys (mapped via
    ``LEGACY_KEYS``) or, for the then-default XLA runs, no variant at all (mapped by module).
    """
    variant = artifact.get("variant")
    if variant:
        return LEGACY_KEYS.get(variant, variant)
    module = artifact.get("example")
    return next((ex.key for ex in XLA_EXAMPLES if ex.module == module), None)


def for_backend(backend: str) -> tuple[Example, ...]:
    """The set ``--all`` runs for ``backend``: the defaults (neuron) or the XLA entries (xla)."""
    if backend == "xla":
        return XLA_EXAMPLES
    if backend == "neuron":
        return EXAMPLES
    raise ValueError(f"backend must be 'neuron' or 'xla', not {backend!r}")


def get(key: str) -> Example | None:
    """Return the registry entry for ``key`` from any set, or None if absent."""
    for ex in (*EXAMPLES, *TORCHNEURON_EXTRAS, *XLA_EXAMPLES, *TORCHRUN_EXAMPLES):
        if ex.key == key:
            return ex
    return None
