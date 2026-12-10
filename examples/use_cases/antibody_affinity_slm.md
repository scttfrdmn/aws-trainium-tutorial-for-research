# Antibody binding-affinity prediction with a small protein LM

> **Assumed knowledge:** you've run the [biomedical NER example](biomedical_ner.py) (so the two
> backends — TorchNeuron by default, PyTorch/XLA optional — and the `eager`-attention lesson are
> familiar). No protein-biology background needed — a sequence is just a string over a ~25-letter
> amino-acid alphabet.
> **What you'll get:** a real antibody-engineering workflow on Trainium — fine-tune a small **ESM-2**
> protein language model to predict **binding affinity from sequence**, scored by rank correlation —
> and the recognition that protein LMs are "just transformers" that fit Trainium like any NLP model.

Therapeutic-antibody labs screen candidate designs *in silico* before committing to wet-lab assays.
A core primitive of that screening: given an antibody's amino-acid sequence, predict how strongly it
binds its target antigen. This example fine-tunes **`facebook/esm2_t6_8M_UR50D`** (an 8M-param
protein SLM) with a regression head on the public **AbBibench Antibody Binding Benchmark** and reports
**Spearman correlation** — because in screening, *ranking* candidates correctly matters more than
absolute error.

## Why it fits Trainium well

| Property | This example |
|---|---|
| Dense transformer matmul | ESM-2 is an ordinary encoder; affinity head is mean-pool + linear |
| Static shapes | fixed `max_length=160` (antibody variable domains are ~110–130 aa) + `drop_last` → compiles once |
| Precision | **fp32 by default on TorchNeuron** (`autocast_bf16=False`: bf16 autocast cost accuracy here, see Status). On XLA the compiler casts to bf16 and `attn_implementation="eager"` keeps it finite — same HF-v5-SDPA-→-`nan` fix as the NER example |
| Small + amortizable | 8M params, many epochs over a few thousand sequences → compile cost amortizes immediately |

## The task, concretely

- **Input:** `heavy_chain_seq` (the dominant binding determinant) from one antigen complex's
  benchmark file (e.g. `2fjg_benchmarking_data.csv`, ~2,200 sequence variants).
- **Target:** the continuous `binding_score`, **z-standardized using train statistics only** (no
  test-set scale leakage).
- **Model:** ESM-2 encoder → mean-pool over real residues → linear head → scalar affinity.
- **Metric:** Spearman (rank) + Pearson correlation and MSE on a held-out 20% split.

## Run it

```bash
# Laptop smoke test (CPU, tiny subset — proves the code path):
ANTIBODY_SMOKE=1 python examples/use_cases/antibody_affinity_slm.py

# On a Trainium instance (real run). device=auto picks TorchNeuron on Trn2/Trn3 (fp32 by default)
# and PyTorch/XLA on Trn1, and prints which:
python examples/use_cases/antibody_affinity_slm.py

# Optional: force the PyTorch/XLA path (XLA venv):
ANTIBODY_DEVICE=xla python examples/use_cases/antibody_affinity_slm.py
```

`ANTIBODY_COMPILE=1` adds `torch.compile(backend="neuron")` on TorchNeuron. On Neuron 2.34 that
requires `dynamic=False`, so each new shape recompiles; the fixed `max_length=160` and `drop_last`
keep the shape constant. bf16 autocast is the `autocast_bf16` config key (off by default; the
harness's `antibody_affinity_slm_bf16` entry turns it on). Score this example on several seeds, not
one run (see Status).

> **Data source — why Hugging Face, not RODA?** The AWS Registry of Open Data has no antibody /
> protein-binding benchmark; AbBibench lives on Hugging Face. (The
> [satellite example](satellite_landcover.py) uses RODA — that's where open geospatial data lives.)

## Prerequisites

- **Default path:** a Trn2 instance (`trn2.3xlarge`) with the DLAMI's TorchNeuron venv. Trn2 usually
  needs an EC2 Capacity Block; see [Using Trn2](../../docs/quick-start.md#using-trn2).
- **Optional XLA path:** a `trn1.2xlarge` with the PyTorch 2.9 / XLA venv.
- Or any CPU box for the smoke run.
- `pip install transformers datasets pandas huggingface_hub` (the Neuron stack comes from the DLAMI).

## Now try this with your own data

- Swap `data_file` for a different antigen complex (17 are shipped), or `seq_column` to model the
  **light chain** or a concatenated heavy+light input.
- Bump `model_name` to `facebook/esm2_t12_35M_UR50D` for a stronger (still small) protein LM.
- Set `freeze_encoder=True` to train only the head — a fast baseline (probing the frozen embeddings).
- Point it at your own CSV of `sequence,label` pairs for any sequence→property regression task
  (developability, expression, thermostability, …).

## Status

This example is gated on the **mean Spearman over 5 seeds** (`default_seeds` 1–5, `gate="mean"`,
threshold 0.40), not a single run. Spearman on this small, hard split swings a lot with the random
seed: on trn2.3xlarge (XLA, 2026-10-29) seeds 1–5 gave 0.41 ± 0.12, with one seed at 0.21, so whether
a single run clears the gate is mostly luck. The harness runs seeds 1–5 by default (overridable with
`--seeds`); each seed's artifact still records its own pass/fail, and a lone run shows in
`VALIDATED.md` as "insufficient seeds". The harness's exit code follows the mean gate too (#144): a
sweep whose mean passes exits 0 even when single seeds miss.

### The learning-rate fix (December 2026)

The example now trains at **`learning_rate=3e-5`** (it was 3e-4). At 3e-4, full fine-tuning of the
ESM-2 encoder was unstable, and the example scored about 0.38 everywhere, below its own gate:

| Setting | Seeds | Spearman (mean ± std) |
|---|---|---:|
| 3e-4, CPU fp32 | 1–10 | 0.383 ± 0.104 |
| 3e-4, Neuron 2.34 (`trn2.3xlarge`) | 1–10 | 0.383 ± 0.040 |
| 3e-5, CPU fp32, tuning | 101–105 | 0.742 ± 0.024 |
| **3e-5, CPU fp32, confirmed** | **1–10** | **0.678 ± 0.069** (lowest seed 0.539) |

The learning rate was tuned on seeds 101–105 only (3e-4, 1e-4, 5e-5, 3e-5, 2e-5), then confirmed once
on seeds 1–10 ([#155](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/155)). The CPU run used the same code, packages and seeds as the hardware runs,
and the same seed gives the same data split, initial weights and batch order on CPU and on
Trainium. So the 3e-4 result was a property of the config, not of Neuron 2.34.

✅ **Hardware-validated at 3e-5.** On `trn2.3xlarge`, Neuron 2.34 (torch-neuronx 2.14.3.1, fp32,
commit 9144233, 2026-12-10), seeds 1–5 gave Spearman 0.582, 0.754, 0.719, 0.710 and 0.682. That's a
mean of **0.689 ± 0.065**, passing the 0.40 gate, and every seed clears 0.40 on its own. Pearson is
0.77–0.85, and training takes about 85 s per seed. Device and CPU (0.678 over seeds 1–10) agree.
[`/VALIDATED.md`](../../VALIDATED.md) keeps the old 3e-4 rows as history: they're the ones from
before commit 9144233. The results below are also at 3e-4.

### TorchNeuron (default path)

❌ **At the old learning rate (3e-4), on Neuron 2.34, it misses the mean gate.** On `trn2.3xlarge` (torch-neuronx 2.14.3.1, fp32,
2026-12-09), seeds 1–10 gave a mean Spearman of **0.383 ± 0.040**, below 0.40:

| Seeds | Spearman | Mean |
|---|---|---:|
| 1–5 | 0.333, 0.387, 0.419, 0.396, 0.372 | 0.381 |
| 6–10 | 0.339, 0.343, 0.402, 0.379, 0.463 | 0.385 |

The 10-seed mean was set as the 2.34 verdict before seeds 6–10 ran
([#155](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/155)). The two halves
agree, so this isn't one unlucky draw: on 2.34 this example sits at about 0.38. Rerunning seeds 1–5
with `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0` (2.33's eager-indexing behaviour) reproduced every seed
exactly, so 2.34's dynamic NKI kernels aren't the cause. Whether 2.34 really scores lower, or 2.33's
5-seed 0.430 (± 0.091, so a standard error of about 0.04) was a high draw, isn't settled. The gate
stays at 0.40.

✅ **At 3e-4, on Neuron 2.33, it passed on a 5-seed mean** (`trn2.3xlarge`, torch-neuronx 2.14.3, fp32):
**Spearman 0.430 ± 0.091**, passing the 0.40 mean gate (seeds 1–5: 0.297,
0.479, 0.487, 0.375, 0.513; two seeds miss 0.40 on their own, which is why the gate is a mean). The
harness sweep on 2026-12-01 reproduced the earlier manual run (issue #24) seed for seed. See
[`/VALIDATED.md`](../../VALIDATED.md). To rerun on a Trn2 instance, in the TorchNeuron venv:
`python -m validation.run_on_hardware --in-instance --example antibody_affinity_slm` (seeds 1–5).

**Seeds aren't comparable across SDKs.** TorchNeuron's RNG streams on Neuron 2.34 differ from 2.33's,
so a 2.34 sweep won't reproduce the per-seed values above bit for bit. Compare the 5-seed mean.

Why fp32: with bf16 autocast, the harness 5-seed sweep on the same instance type **failed**, at
Spearman **0.354 ± 0.023** (`antibody_affinity_slm_bf16`, issue #24). The gap was consistent across
seeds, so the TorchNeuron default turns autocast off. (On XLA the setting is a no-op: bf16 comes from
the compiler.)

### Optional: PyTorch/XLA

> **Unsupported by AWS for training since Neuron 2.30.** This path still works (validated on
> Neuron 2.33) but gets no fixes, and Trn1 has no AWS-supported training path on current Neuron.

✅ **Validated on a 5-seed mean** on `trn2.3xlarge` (Neuron 2.33, torch-neuronx 2.9): **Spearman
0.41 ± 0.12**, passing the 0.40 mean gate. Single-seed runs on Neuron 2.33 gave 0.474 (`trn1.2xlarge`) and
0.387 (`trn2.3xlarge`), which is the seed variance above.

Earlier single-seed runs on `trn1.2xlarge` (Neuron 2.30 and 2.31.15, torch 2.9.1, ESM-2 t6 8M, 8
epochs on the `2fjg` complex) reached **Spearman = 0.542**, Pearson = 0.638 on the held-out split — a real ranking
signal for candidate triage on a genuinely hard task, but one seed.
