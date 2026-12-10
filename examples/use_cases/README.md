# Real-World Use Cases

Research-domain examples for AWS Trainium. These favor **real datasets and real tasks** over
synthetic demos. Earlier synthetic-data examples (a `np.random` "genomics" demo and a synthetic
"computer vision" demo) were **removed** — they taught the wrong thing on real hardware. Each
remaining example is meant to be runnable and honest about what it does.

## Which backend runs

Every single-device example defaults to `device="auto"`: **TorchNeuron** (AWS's native PyTorch
backend) if it's available, else **PyTorch/XLA**, else CPU. It prints one line saying which, e.g.
`[device] device=auto -> neuron`, and each `run()` returns `"backend"` (what actually ran).

- **TorchNeuron is the default path.** It runs on **Trn2/Trn3 only** and is still AWS **public beta**
  in Neuron SDK 2.34 (torch-neuronx 2.14.3.1 / 2.13.3.1). On a Trn2 instance, activate the DLAMI's
  TorchNeuron venv (`/opt/aws_neuronx_venv_torch_neuronx_*`, `_2_14_3_1` on 2.34) and run the
  scripts as-is.
- **PyTorch/XLA is optional.** It's the only path on Trn1, and the stack optimum-neuron needs, so the
  [Qwen3 LoRA](qwen3_lora_finetune.md) and tensor-parallel examples are **XLA-only**. AWS hasn't
  supported PyTorch/XLA for training on Trainium since Neuron 2.30, so Trn1 has no AWS-supported
  training path on current Neuron. It still works (validated on Neuron 2.33) but gets no fixes. To take
  the XLA path on a box that has both, set the example's device variable to `xla`.

| Example | Device override | `torch.compile` on TorchNeuron |
|---|---|---|
| Biomedical NER | `NER_DEVICE` | `NER_COMPILE=1` |
| Satellite land-cover | `SATELLITE_DEVICE` | `SATELLITE_COMPILE=1` |
| CV utilization spike | `CV_DEVICE` | on by default; `CV_COMPILE=0` for eager |
| Distill NER → SLM | `DISTILL_DEVICE` | `DISTILL_COMPILE=1` |
| Antibody affinity SLM | `ANTIBODY_DEVICE` | `ANTIBODY_COMPILE=1` |
| Crystal-CIF SLM | `CRYSTAL_DEVICE` | `CRYSTAL_COMPILE=1` |
| Distributed NER | `DDP_DEVICE` (+ `DDP_PG_BACKEND`) | `DDP_COMPILE=1` |

Each device variable takes `auto` (default), `neuron`, `xla`, `cpu` or `cuda` (`DDP_DEVICE` has no
`cuda`). In the single-device examples, asking for a backend that isn't installed falls back to CPU
with a warning, which is not a hardware run; the distributed example raises an error instead. See
[Running on TorchNeuron](../../docs/main_tutorial_doc.md#running-on-torchneuron) and the
[version matrix](../../VERSION_MATRIX.md#-the-pytorch-path-torchneuron-by-default-xla-optional) for
the two stacks.

## Suggested order

Work through these roughly in order — each builds on the concepts of the last. Statuses come from
[`VALIDATED.md`](../../VALIDATED.md): TorchNeuron runs on `trn2.3xlarge` first, PyTorch/XLA runs second.
The TorchNeuron statuses are from Neuron 2.34 (run 2026-12-09) unless noted; PyTorch/XLA from 2.33.

| # | Example | Domain | Teaches | Status |
|---|---|---|---|---|
| 1 | [Biomedical NER](biomedical_ner.py) | Biomedical NLP | the reference workflow: real corpus, one script on both backends, fixed shapes + `drop_last`, the bf16/SDPA→`nan` fix (XLA) | ⭐ validated: TorchNeuron (trn2.3xlarge, eval_f1 0.850, 4 seeds); XLA (trn1.2xlarge, trn2.3xlarge) |
| 2 | [Satellite land-cover](satellite_landcover.py) | Geospatial / vision | a CNN on Trainium; static-shape image tiles; "runs well" vs "uses the chip well" | ✅ validated: TorchNeuron (trn2.3xlarge); XLA (trn1.2xlarge, trn2.3xlarge) |
| 3 | [CV utilization spike](cv_utilization_spike.py) | (concept) | *measuring* under-utilization — CNN vs ViT achieved TFLOP/s; "build in the form the hardware wants" | ✅ validated: TorchNeuron compiled (trn2.3xlarge, ViT/CNN 2.33); XLA (trn1.2xlarge) |
| 4 | [Distributed NER](../distributed/) | scaling | data-parallel across NeuronCores with torchrun: native PyTorch DDP on TorchNeuron, XLA DDP optional | ✅ validated (manual launch): TorchNeuron (trn2.3xlarge); XLA (trn1.2xlarge, trn2.3xlarge) |
| 5 | [Qwen3 LoRA fine-tune](qwen3_lora_finetune.py) | LLM fine-tuning | **XLA-only** (optimum-neuron): tensor parallelism, LoRA, the compile-cache lesson | ✅ validated (manual launch): trn1.32xlarge full epoch; trn2.3xlarge TP=2 |

### Building small / specialized models (SLM track)

A second thread: *making* a small, domain-specific model — distillation and from-scratch SLM
pretraining. These are excellent Trainium workloads (dense transformer matmul, fixed shapes) and
show off "the shape the hardware wants" from the [utilization spike](cv_utilization_spike.py).

| # | Example | Domain | Teaches | Status |
|---|---|---|---|---|
| 6 | [Distill NER → SLM](distill_ner_slm.py) | NLP / distillation | knowledge distillation (KL+CE, temperature); student F1 vs teacher at N× compression | ✅ validated: TorchNeuron (trn2.3xlarge, student F1 0.588); XLA (student F1 0.573 on trn1.2xlarge and trn2.3xlarge) |
| 7 | [Antibody affinity SLM](antibody_affinity_slm.py) | Protein / drug discovery | ESM-2 protein LM → binding-affinity regression on real antibody sequences (Spearman) | ⏳ re-validation pending after a learning-rate fix (3e-5: CPU 10-seed mean 0.678, #155). At the old 3e-4: ❌ TorchNeuron on 2.34 (fp32): 10-seed mean Spearman 0.383, below the 0.40 gate ([#155](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/155)); ✅ on 2.33 (0.43; bf16 failed the gate). ✅ XLA: 5-seed mean Spearman 0.41 (trn2.3xlarge, 2.33) |
| 8 | [Crystal-CIF SLM](crystal_cif_slm.py) | Materials science | CrystaLLM-style char GPT generating crystal structures from a composition (perplexity + pymatgen validity) | ✅ validated: TorchNeuron (trn2.3xlarge, gated `inv_val_perplexity` 0.577); XLA (0.576 on trn1.2xlarge and trn2.3xlarge) |

### Serving on Trn2/Trn3

| # | Example | Domain | Teaches | Status |
|---|---|---|---|---|
| 9 | [Serve the NER classifier](serve_ner.md) | Inference | serving a fine-tuned token classifier on TorchNeuron (eager vs `torch.compile`): fidelity vs CPU, first-call compile cost, p50/p95 latency, fixed-shape batch buckets, a minimal HTTP endpoint | ✅ validated: TorchNeuron (trn2.3xlarge, Neuron 2.34): fidelity 0.999999; compiled p50 2.8 ms at batch 1 vs 14.9 ms eager |

Each has a companion `.md` with prerequisites, "what you'll learn," run instructions, and an honest
validation record. Most expose a CPU **smoke path** (e.g. `NER_SMOKE=1` / `CV_SMOKE=1`) so you can
prove the code runs before paying for hardware:

```bash
# Laptop smoke test (CPU, tiny subset — proves the code path; near-zero accuracy is expected):
NER_SMOKE=1 python examples/use_cases/biomedical_ner.py

# On a Trainium instance (the real run that reaches the validated metric). device=auto picks
# TorchNeuron on Trn2/Trn3 and PyTorch/XLA on Trn1:
python examples/use_cases/biomedical_ner.py

# Optional: force the PyTorch/XLA path (needs the XLA venv):
NER_DEVICE=xla python examples/use_cases/biomedical_ner.py
```

> **Note — these examples use one NeuronCore.** A `trn2.3xlarge` has **4 logical NeuronCores** and a
> `trn1.2xlarge` has **2**, but the examples here run single-process on one core on purpose
> (simplest, most reproducible; the validation harness runs each example in its own process). So a
> default run leaves the other cores idle. To put them to work, see the
> [distributed training examples](../distributed/) — **data parallel**
> (`torchrun --nproc_per_node=2`), which **measures** the payoff (~1.33× throughput on 2 cores of a
> trn1.2xlarge for this NER job, not a clean 2× — the write-up explains why), and **tensor
> parallel** (XLA-only), for the case a single core *can't* hold the model (a full fine-tune that
> OOMs on one core; TP=2 shards it and gets further, and on Trn2 TP=4 fits). Leaving silicon idle is
> itself worth noticing: it's the same "use what the hardware gives you" theme as the
> [utilization spike](cv_utilization_spike.py).

> The Qwen3 LoRA example is **hardware-only** (no CPU smoke path) and **XLA-only** — it needs the
> Neuron runtime and optimum-neuron's PyTorch/XLA stack. Its companion `.md` explains how to launch
> it with `torchrun`.

See also: the [train → serve pipeline](../complete_workflow/) (illustrative end-to-end template on
the XLA path, Trn1 → Inf2) and [enterprise security patterns](../enterprise/) (reference boto3
snippets — read, don't run blindly).

## 🎯 Common patterns

- **FinOps:** auto-termination + cost tracking (see `scripts/` and the
  [validation harness](../../validation/README.md)). Trn2 spot and on-demand requests never got
  capacity in our tests; EC2 Capacity Blocks did (see
  [Using Trn2](../../docs/quick-start.md#using-trn2)).
- **Real data:** prefer real public datasets (RODA, Hugging Face) over synthetic.
- **Trainium-native:** static shapes and bf16-stable models on both backends. On TorchNeuron, keep
  shapes fixed inside `torch.compile` regions: on Neuron 2.34 it requires `dynamic=False`, so each
  new shape recompiles; pad or bucket variable lengths. Eager mode also compiles each op per new
  shape. On PyTorch/XLA, `xm.mark_step()` cuts the graph. See the
  [Trainium development best practices](../../docs/trainium_development_best_practices.md).

## ✅ Validation

Performance and cost claims in this repo are only "validated" when backed by a provenance artifact
the [harness](../../validation/README.md) captured on real hardware (or, for the torchrun examples,
a recorded manual launch). [`VALIDATED.md`](../../VALIDATED.md) lists the TorchNeuron runs (the
default path, which its coverage line counts) first and the PyTorch/XLA runs in their own section.
No hand-typed benchmark tables.

## 🤝 Contributing new use cases

See [CONTRIBUTING.md](../../CONTRIBUTING.md). A new use case should bring: a real-world problem, a
real (or clearly-labeled) dataset, a Trainium-friendly model (static shapes, bf16-stable), a
`device="auto"` default, a `run(config) -> dict` entrypoint (numeric metrics plus `"backend"`) so
the harness can validate it, and honest metrics.
