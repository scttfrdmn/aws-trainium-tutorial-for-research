# Hardware Validation Status

This file is **generated** by `validation/render_status.py` from the provenance artifacts in `validation/results/`. Do not edit by hand. Each row reflects a real run on real Neuron hardware (or marks the example as not-yet-validated).

_Last rendered: 2026-12-10_

## TorchNeuron (default path; Trn2/Trn3)

The tutorial's default path: AWS's native PyTorch backend (`torch-neuronx` 2.13+, `device="neuron"`; public beta as of Neuron SDK 2.34). These are the runs the coverage line counts.

**Coverage: 7/7 examples validated on hardware.**

On the latest Neuron release run (tools 2.34.29): 7/7 pass.

| Example | Status | Instance | Neuron tools | torch-neuronx | Key metric | Wall clock | Commit | When |
|---------|--------|----------|-----------|---------------|-----------|-----------|--------|------|
| `ner_biomedical` | ✅ passed | trn2.3xlarge | — | 2.14.3.0.1+b1b6c66 | eval_f1=0.8491 | 245.01s | 504209b | 2026-10-26 |
| `ner_biomedical` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | eval_f1=0.8491 | 174.99s | 722bc2d | 2026-12-01 |
| `ner_biomedical` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | eval_f1=0.8502±0.0052 (n=4) | 106.48s | 88b7edc | 2026-10-27 |
| `ner_biomedical` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | eval_f1=0.8502 | 140.54s | ab4a6a5 | 2026-12-09 |
| `satellite_landcover` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | eval_acc=0.7500 | 82.01s | 722bc2d | 2026-12-01 |
| `satellite_landcover` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | eval_acc=0.7500 | 108.31s | 88b7edc | 2026-10-27 |
| `satellite_landcover` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | eval_acc=0.7500 | 57.99s | ab4a6a5 | 2026-12-09 |
| `cv_utilization_spike` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | vit_over_cnn_tflops=2.4900 | 235.62s | 722bc2d | 2026-12-01 |
| `cv_utilization_spike` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | vit_over_cnn_tflops=2.3280 | 229.61s | 4417206 | 2026-10-29 |
| `cv_utilization_spike` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | vit_over_cnn_tflops=2.9710 | 218.24s | ab4a6a5 | 2026-12-09 |
| `distill_ner_slm` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | student_f1=0.5875 | 188.01s | 722bc2d | 2026-12-01 |
| `distill_ner_slm` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | student_f1=0.5875 | 198.16s | 88b7edc | 2026-10-27 |
| `distill_ner_slm` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | student_f1=0.5890 | 131.23s | ab4a6a5 | 2026-12-09 |
| `antibody_affinity_slm` | ✅ passed (mean) | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | spearman=0.4302±0.0912 (n=5, gate: mean) | 117.72s | 722bc2d | 2026-12-01 |
| `antibody_affinity_slm` | ❌ failed (mean) | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | spearman=0.3833±0.0400 (n=10, gate: mean) | 106.12s | ab4a6a5 | 2026-12-09 |
| `antibody_affinity_slm` | ✅ passed (mean) | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | spearman=0.6892±0.0650 (n=5, gate: mean) | 103.09s | 9144233 | 2026-12-10 |
| `crystal_cif_slm` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | inv_val_perplexity=0.5766 | 168.13s | 722bc2d | 2026-12-01 |
| `crystal_cif_slm` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | inv_val_perplexity=0.5766 | 255.84s | 88b7edc | 2026-10-27 |
| `crystal_cif_slm` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | inv_val_perplexity=0.5766 | 130.81s | ab4a6a5 | 2026-12-09 |
| `serve_ner` | ✅ passed | trn2.3xlarge | 2.34.29 | 2.14.3.1.4+c2c6277 | logit_fidelity=1.0000 | 71.13s | ab4a6a5 | 2026-12-09 |

### More TorchNeuron configurations

Other settings of the same examples (e.g. eager vs `torch.compile`, bf16 vs fp32), kept for comparison. Not counted in the coverage line.

| Example | Status | Instance | Neuron tools | torch-neuronx | Key metric | Wall clock | Commit | When |
|---------|--------|----------|-----------|---------------|-----------|-----------|--------|------|
| `ner_biomedical_compile` | ✅ passed | trn2.3xlarge | — | 2.14.3.0.1+b1b6c66 | eval_f1=0.8373 | 845.94s | e8f1c90 | 2026-10-26 |
| `ner_biomedical_compile` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | eval_f1=0.8605 | 3034.99s | 4417206 | 2026-10-29 |
| `cv_utilization_spike_eager` | ❌ failed | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | vit_over_cnn_tflops=0.8010 | 95.84s | 4417206 | 2026-10-29 |
| `antibody_affinity_slm_bf16` | ⚠️ insufficient seeds (1/5) | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | spearman=0.3332 (n=1, gate: mean) | 257.04s | 88b7edc | 2026-10-27 |
| `antibody_affinity_slm_bf16` | ❌ failed (mean) | trn2.3xlarge | 2.33.38 | 2.14.3.0.1+b1b6c66 | spearman=0.3540±0.0227 (n=5, gate: mean) | 133.8s | 4417206 | 2026-10-29 |

## PyTorch/XLA (optional; the path on Trn1)

The same examples on the PyTorch/XLA path (`torch-neuronx` 2.9, `device="xla"`): the only path on Trn1, and the stack AWS's optimum-neuron libraries still need.

**XLA coverage: 6/6 examples validated on hardware.** (6 validated on more than one instance — one row each below.)

| Example | Status | Instance | Neuron tools | torch-neuronx | Key metric | Wall clock | Commit | When |
|---------|--------|----------|-----------|---------------|-----------|-----------|--------|------|
| `ner_biomedical_xla` | ✅ passed | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | eval_f1=0.8480 | 1019.17s | 5351772 | 2026-10-21 |
| `ner_biomedical_xla` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | eval_f1=0.8465 | 962.6s | 9da6b94 | 2026-10-26 |
| `ner_biomedical_xla` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | eval_f1=0.8526±0.0048 (n=4) | 116.45s | 88b7edc | 2026-10-27 |
| `satellite_landcover_xla` | ✅ passed | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | eval_acc=0.7500 | 2054.31s | 5351772 | 2026-10-21 |
| `satellite_landcover_xla` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | eval_acc=0.7500 | 636.46s | 9da6b94 | 2026-10-26 |
| `cv_utilization_spike_xla` | ✅ passed | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | vit_over_cnn_tflops=4.6480 | 450.66s | 5351772 | 2026-10-21 |
| `cv_utilization_spike_xla` | ❌ failed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | — | 375.85s | 4417206 | 2026-10-29 |
| `distill_ner_slm_xla` | ✅ passed | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | student_f1=0.5732 | 1027.26s | f6e9475 | 2026-10-21 |
| `distill_ner_slm_xla` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | student_f1=0.5732 | 1272.6s | 9da6b94 | 2026-10-26 |
| `antibody_affinity_slm_xla` | ⚠️ insufficient seeds (1/5) | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | spearman=0.4738 (n=1, gate: mean) | 643.46s | f6e9475 | 2026-10-21 |
| `antibody_affinity_slm_xla` | ⚠️ insufficient seeds (1/5) | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | spearman=0.3867 (n=1, gate: mean) | 599.1s | 9da6b94 | 2026-10-26 |
| `antibody_affinity_slm_xla` | ✅ passed (mean) | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | spearman=0.4096±0.1233 (n=5, gate: mean) | 193.25s | 4417206 | 2026-10-29 |
| `crystal_cif_slm_xla` | ✅ passed | trn1.2xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | inv_val_perplexity=0.5764 | 502.98s | f6e9475 | 2026-10-21 |
| `crystal_cif_slm_xla` | ✅ passed | trn2.3xlarge | 2.33.38 | 2.9.0.2.15.32035+de43f57c | inv_val_perplexity=0.5764 | 635.11s | 9da6b94 | 2026-10-26 |

## Multi-process examples (torchrun — validated by manual launch)

These need one process per NeuronCore (`torchrun`), which the single-device auto-harness doesn't orchestrate, so they're validated by a manual launch and recorded here rather than in the auto-table above.

| Example | Status | Instance | Observed | Notes |
|---------|--------|----------|----------|-------|
| `qwen3_lora` | ✅ validated (manual) | trn1.32xlarge, trn2.3xlarge | Qwen3-8B, full epoch on 32 cores: loss 1.93→1.43, ~5s/step, MFU ~29% (trn1.32xlarge); trn2.3xlarge, Qwen3-1.7B TP=2: 597 steps in 34 min, final loss 1.40 (optimum-neuron 0.4.5 on its pinned torch-neuronx 2.8 / Python 3.11 stack) | Qwen3 LoRA SFT via optimum-neuron (torchrun; hardware-only; XLA-only: optimum-neuron needs the PyTorch/XLA stack). |
| `ddp_ner` | ✅ validated (manual) | trn1.2xlarge, trn2.3xlarge | 2-core data-parallel: eval_f1 0.826, gradient all-reduce verified (trn1.2xlarge); trn2.3xlarge / Neuron 2.33, 2 logical cores: eval_f1 0.826, 11.6 samples/s; native PyTorch DDP on TorchNeuron (DDP_DEVICE=neuron, backend 'neuron'): eval_f1 0.833, 117 samples/s, replicas in sync | Data-parallel NER across NeuronCores (torchrun; native DDP on TorchNeuron by default, XLA DDP optional). |
| `tp_full_finetune` | ✅ validated (manual) | trn1.2xlarge, trn2.3xlarge | Full FT, 16.00 GB/core HBM ceiling: 1 core OOMs (Qwen3-1.7B 17.87 GB compile; Llama-3.2-1B runtime). TP=2 shards the model + trains steps (Llama), but full FT is marginal — Qwen3-1.7B 19.59 GB/core, Llama-3.2-1B 15.958 GB (32 MB over). TP necessary, not sufficient on 2 cores → LoRA here, full FT on trn1.32xlarge. trn2.3xlarge (Neuron 2.33, optimum-neuron 0.4.5): TP=4 fits and trains (20/20 steps, final loss 1.72, ~11.4 GiB/core, 29 min of which ~28 min compile); TP=2 OOMs after 2 steps (NRT_RESOURCE loading collectives, reproduced twice). | Tensor-parallel FULL fine-tune: 1 core OOMs; TP=2 shards but stays tight (optimum-neuron; torchrun; hardware-only; XLA-only). |

### Legend
- ✅ **passed** — ran on the listed instance and met its registry thresholds.
- ❌ **failed** — ran but missed a threshold or errored (see the artifact's `error`).
- ⚠️ **unvalidated** — no provenance artifact yet; not proven on hardware.
- A full run that reports a different backend than its entry's (e.g. a silent CPU fallback) is recorded as ❌ failed.
- **(mean)** / ⚠️ **insufficient seeds** — the example is gated on the mean of its metric over a multi-seed sweep (`gate: mean`); a run with fewer seeds than its registry `default_seeds` is not counted as validated.

- **Neuron tools** is the `neuron-ls` (aws-neuronx-tools) version the run recorded, not the SDK release number: 2.33.38 is from a Neuron 2.33 DLAMI, 2.34.29 ships in Neuron SDK 2.34.0.

Artifacts: `validation/results/**/*.json` (one subdirectory per hardware run) · Logs: `validation/logs/`
