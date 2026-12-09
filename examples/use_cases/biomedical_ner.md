# Biomedical NER on Trainium — fine-tuning a disease tagger

**Status:** ✅ **hardware-validated on TorchNeuron** (the default path) on `trn2.3xlarge`: on Neuron
2.34 (torch-neuronx 2.14.3.1, 2026-12-09) `eval_f1 = 0.850` in 141 s, and on Neuron 2.33
(torch-neuronx 2.14.3) `eval_f1 = 0.850 ± 0.005` over 4 seeds. Also ✅
on the optional PyTorch/XLA path (torch-neuronx 2.9) on `trn1.2xlarge` and `trn2.3xlarge`,
`eval_f1 ≈ 0.85`. See [`/VALIDATED.md`](../../VALIDATED.md) for the captured provenance records.

## What you'll build

A transformer that reads biomedical text and tags **disease mentions** — the kind of
information-extraction model used in literature mining, cohort discovery, and pharmacovigilance.
You fine-tune `bert-base-cased` on the **NCBI-disease** corpus (a standard, peer-reviewed NER
benchmark) on a single Trainium NeuronCore, and evaluate it with **entity-level** precision/recall/F1.

This is deliberately a *real* task on *real* data — not a synthetic demo. If you swap in your own
IOB2-tagged corpus, the same script trains your model.

## Before you start / what you'll be able to do

**Assumed knowledge:** basic PyTorch + Hugging Face `transformers`; what NER is. **No** prior
Trainium/Neuron experience needed.

**After this example you can:**

1. Run a genuine PyTorch fine-tune on Trainium with one script on both PyTorch backends:
   **TorchNeuron** (the default; Trainium is an ordinary `"neuron"` device, a plain
   `optimizer.step()`, bf16 from `torch.autocast`; Trn2/Trn3, still public beta in Neuron 2.34) and,
   optionally, **PyTorch/XLA** (`xm.xla_device()`, `xm.optimizer_step`, `xm.mark_step`; the only
   path on Trn1). `device="auto"` picks the first one that's installed and prints which.
2. Handle the one genuinely tricky part of NER: **subword↔label alignment** (why `-100` labels
   exist and where they come from).
3. Evaluate honestly with **entity-level** precision/recall/F1 — computed in-module from IOB2 spans
   (no `seqeval` dependency; its sdist fails to build on Python 3.12) — not token accuracy, which
   lies on NER.
4. Recognize the Trainium gotchas this example surfaces: the **first-step compile cost** (reported
   as `first_step_compile_s`, on both backends) and, on the XLA path, the **bf16 SDPA → `nan`** trap
   (fixed with `attn_implementation="eager"`; it doesn't reproduce on TorchNeuron, but the example
   keeps eager attention so one setting works on both). See the
   [best-practices chapter](../../docs/trainium_development_best_practices.md).

> **Data source — why Hugging Face, not RODA?** The AWS Registry of Open Data is geospatial/genomics/
> climate-heavy and has **no biomedical NER text corpus**. NCBI-disease lives on Hugging Face, which
> is the right home for it. (The [satellite example](satellite_landcover.py) *does* use RODA — that's
> where open geospatial data lives.)

## Prerequisites

- **Default path:** a Trn2 instance (`trn2.3xlarge` is plenty) with the DLAMI's TorchNeuron venv
  active. Trn2 capacity is scarce: spot and on-demand never got us an instance, and EC2 Capacity
  Blocks did; see [Using Trn2](../../docs/quick-start.md#using-trn2).
- **Optional XLA path:** a `trn1.2xlarge` (usually available, cheaper) with the PyTorch 2.9 / XLA
  venv.
- Or any CPU box for a smoke run.
- `pip install transformers datasets` (the Neuron stack comes from the DLAMI). Entity-level F1 is
  computed in-module — no `seqeval`/`evaluate` needed.

## Run it

```bash
# On a Trainium instance (real run). device=auto prints e.g. "[device] device=auto -> neuron":
python examples/use_cases/biomedical_ner.py

# TorchNeuron with torch.compile(backend="neuron") instead of eager (slower here; see below):
NER_COMPILE=1 python examples/use_cases/biomedical_ner.py

# Optional: force the PyTorch/XLA path (XLA venv; the only path on Trn1):
NER_DEVICE=xla python examples/use_cases/biomedical_ner.py

# Laptop smoke test (CPU, tiny subset — proves the code path, not accuracy):
NER_SMOKE=1 python examples/use_cases/biomedical_ner.py
```

Or through the validation harness (captures provenance + checks the F1 threshold):

```bash
# From your workstation — dry run shows the launch plan, no cost. The defaults are the TorchNeuron
# entry on trn2.3xlarge in ap-southeast-4; Trn2 usually needs a Capacity Block:
python -m validation.run_on_hardware --example ner_biomedical \
    --az <block-az> --capacity-reservation-id cr-... --launcher awscli --bootstrap

# Optional PyTorch/XLA entry on a trn1.2xlarge:
python -m validation.run_on_hardware --backend xla --example ner_biomedical_xla \
    --instance trn1.2xlarge --region us-east-2
# Add --yes to actually launch (auto-terminate + cost ceiling).
```

## What to observe

- **`first_step_compile_s` ≫ later steps, on both backends, for different reasons.** On TorchNeuron
  eager there's no whole-graph compile: each op compiles the first time it sees a shape, so the first
  step pays those per-op compiles and later steps reuse them. On PyTorch/XLA the first batch triggers
  an ahead-of-time compile of the whole step graph. Either way, fixed shapes (padding to
  `max_length`) mean the compile happens once instead of once per new shape.
- **Entity-level F1, not accuracy.** Most tokens are `O` (outside any entity), so token accuracy is
  misleadingly high; the in-module **entity-span** F1 is the metric that matters.
- **eval vs test F1.** We tune nothing on test; it's reported once as an unbiased estimate.

## Which backend is faster? (measured, trn2.3xlarge)

Same `trn2.3xlarge`, one logical NeuronCore per run, Neuron 2.33, 3 epochs, batch 32, seq 64:

| Path | eval_f1 | Steady-state samples/s (warm) | First cold run: train wall |
|---|---|---|---|
| TorchNeuron, eager (the default) | 0.850 ± 0.005 (n=4) | 199.5 ± 0.1 | 196 s |
| TorchNeuron, `torch.compile(backend="neuron")` | 0.860 (n=1) | 31.0 | ~49 min |
| PyTorch/XLA (optional) | 0.853 ± 0.005 (n=4) | **228.5 ± 1.3** | 889 s |

- **Warm steady state:** XLA was about 15–20% faster than eager TorchNeuron at the same accuracy, and
  `torch.compile` was several times slower than eager on this model.
- **First cold run:** XLA spent most of its first run compiling; eager TorchNeuron starts training
  almost immediately.
- **Compile cache:** a persistent S3 cache (`NEURON_COMPILE_CACHE_URL`) removes XLA's cold start on
  later boxes. TorchNeuron ignores that variable, which is why it had **no effect** in our runs (no
  files written). Its NEFF cache is the local directory `TORCH_NEURONX_NEFF_CACHE_DIR` (default
  `/tmp/neff_cache`), with no S3 option, so the S3 lesson is XLA-only.
- **`torch.compile` on Neuron 2.34** requires `dynamic=False`: each new input shape recompiles. In
  its default `shape_mode="stable"` this example pads to a fixed `max_length` and drops the short
  last batch, so its batch shape doesn't change.

Details and caveats are in
[Running on TorchNeuron](../../docs/main_tutorial_doc.md#running-on-torchneuron). This is one model;
measure your own workload, warm.

## Now try this with your own data

Replace the dataset with any IOB2 token-classification corpus exposing `tokens` and `ner_tags`
(e.g. your own annotations loaded via `datasets`). The label set is read from the dataset schema,
so multi-entity corpora (genes, chemicals, drugs) work without code changes.

## Hardware verification log

### TorchNeuron (default path; trn2.3xlarge, Neuron 2.33 / torch-neuronx 2.14.3)

On Neuron 2.34 (torch-neuronx 2.14.3.1) the harness run gave `eval_f1 = 0.8502` in 141 s
(2026-12-09). The runs below are from 2.33.

| Run | Result |
|---|---|
| `ner_biomedical` (eager), 4 seeds | ✅ `eval_f1` **0.8502 ± 0.0052** (gate: ≥ 0.75), ~106 s wall per run |
| `ner_biomedical_compile` (`torch.compile`), 1 run | ✅ `eval_f1` 0.8605, 3035 s wall (cold compile cache) |

The harness writes each run to
`validation/results/examples.use_cases.biomedical_ner+ner_biomedical@trn2.3xlarge.json` (seed-sweep
runs append `#s<seed>`), rendered into [`/VALIDATED.md`](../../VALIDATED.md).

### Optional: PyTorch/XLA (trn1.2xlarge, Neuron 2.30.10 / torch-neuronx 2.9 / transformers 5.12.1)

> **Unsupported by AWS for training since Neuron 2.30.** This path still works (validated on
> Neuron 2.33) but gets no fixes, and Trn1 has no AWS-supported training path on current Neuron.

> **Re-confirmed on Neuron 2.31 and 2.33** (`neuron-ls` tools 2.31.13 and 2.33.38). On 2.31
> (torch-neuronx 2.9.0.2.15, neuronx-cc 2.26.6360, transformers 5.13.0, 2026-07-09) it reached
> **eval_f1 0.8467**, statistically identical to the 2.30 run below, and on 2.33 (trn1.2xlarge)
> 0.8480. The XLA stack carries over unchanged,
> and Neuron 2.34 ships no new XLA build (torch-neuronx 2.9.0.2.15.32035, the same since 2.31.1).
> The detailed bf16/compile findings below were first captured on 2.30.10 and remain valid for the
> XLA path.

**Validated.** A full run on real hardware passed the gate:

| Metric | Value |
|---|---|
| `eval_f1` (validation split) | **0.846** (gate: ≥ 0.75) |
| `test_f1` | 0.840 |
| `first_step_compile_s` | ~285 s (the AOT compile cost) |
| `train_wall_s` | ~1150 s (3 epochs, single NeuronCore) |

The findings that got it there, each reproduced on hardware:

| Question | Result | Evidence |
|---|---|---|
| Does HF-default SDPA attention work on the Neuron bf16 path? | **No — `nan` loss at step 0** | diagnostic matrix |
| Does `attn_implementation="eager"` fix it (keeping bf16)? | **Yes — loss 1.13** (matches CPU fp32 ~1.21) | diagnostic matrix |
| Do fixed batch shapes (`drop_last`) tame compilation? | **Yes — ~2 graphs** vs **7+** for ragged | run logs |

XLA runs write `validation/results/examples.use_cases.biomedical_ner+ner_biomedical_xla@<instance>.json`
(e.g. `@trn1.2xlarge`), rendered into the PyTorch/XLA section of [`/VALIDATED.md`](../../VALIDATED.md).

## Honesty note

Every number above is from a captured provenance artifact or a recorded run on the listed instance +
SDK — not typed by hand. TorchNeuron is still AWS public beta in Neuron 2.34; the TorchNeuron numbers
above name the SDK they ran on (2.34 or 2.33). Re-run the harness after an SDK bump to refresh them.
