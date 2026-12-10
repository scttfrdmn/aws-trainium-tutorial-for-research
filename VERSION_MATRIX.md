# Version Compatibility Matrix

This document tracks software versions, dependencies, and the current platform direction for the AWS Trainium & Inferentia tutorial components.

**Last Updated**: 2026-12-06
**Reference**: [AWS Neuron release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/index.html)
**Legend**: ✅ Current/recommended | ⚠️ Legacy/maintenance | ❌ Archived/EOL | 🔬 Preview

> **How to read version claims here.** The versions below reflect the AWS Neuron release notes
> as of December 2026 (SDK 2.34.0, released 2026-11-30). They are documented compatibility targets, not
> the result of a fresh end-to-end hardware run on every cell — re-validate against the live release
> notes before pinning a production environment. (The exact SDK each example's hardware result was
> captured on is recorded per row in [`VALIDATED.md`](VALIDATED.md): TorchNeuron on Neuron 2.34 and
> 2.33, PyTorch/XLA on 2.33. The XLA `torch-neuronx` build is identical from 2.31.1 through 2.34 — only
> the compiler changed.)

## 🧠 Core Neuron Stack (Neuron SDK 2.34.0 — November 30, 2026)

| Component | Version | Status | Notes |
|-----------|---------|--------|-------|
| **AWS Neuron SDK** | 2.34.0 | ✅ | Latest release (2026-11-30) |
| **TorchNeuron** (`torch-neuronx` 2.13 / 2.14) | `2.13.3.1` / `2.14.3.1` | ✅ 🔬 | Native PyTorch backend (`neuron` device, eager + `torch.compile`) and **this tutorial's default path** (2.14). **Public beta in 2.34; Trn2/Trn3 only.** PyTorch 2.13/2.14, Python 3.12–3.14. 2.13.3.0 / 2.14.3.0.1 in 2.33. See [TorchNeuron vs XLA](#-the-pytorch-path-torchneuron-by-default-xla-optional) |
| **torch-neuronx 2.9** (PyTorch/XLA) | `2.9.0.2.15` | ⚠️ | PyTorch 2.9, the **last XLA version**; **optional** here, the only path on Trn1/Inf2. Same build (`2.9.0.2.15.32035`) since 2.31.1; no new build in 2.34. **AWS no longer supports it for training (since 2.30)**: it still runs but gets no fixes. Inference ended on Trn2/Trn3 in 2.34 and is in maintenance mode on Inf2/Trn1 (since 2.31). Runs on Trn1, Trn2, Trn3, Inf2 |
| **Neuron Compiler** (`neuronx-cc`) | 2.29.16866.0 | ✅ | 2.28.7631 in 2.33; 2.27.5334 in 2.32; 2.26.6360 in 2.31. 2.34 removed `neuronxcc.nki` (NKI is the standalone `nki` package) |
| **Neuron runtime / driver / tools** | 2.36.8 / 2.32.6 / 2.34.29 | ✅ | Versions in 2.34 |
| **NxD Training** (NeuronX Distributed) | 1.x | ⚠️ | XLA-based; AWS lists it under *legacy training frameworks* |
| **NxD Inference** (NeuronX Distributed) | 0.10.x (2.33) | ❌ | Trn2+ only since 2.29 (Inf2/Trn1 → pin 2.28); maintenance mode since 2.32; **APIs ended on Trn2/Trn3 in 2.34** |
| **vLLM Neuron plugin** | `0.32.0.1.3.0` | ✅ | vLLM 0.32.0. **GA in 2.34**, and AWS's recommended path for serving LLMs on Trn2/Trn3. Its pooling support is `embed` only (no `classify` / `token_classify`), so it can't serve this tutorial's BERT token classifier. Default LNC is now 1. `0.29.0.1.2.0` (vLLM 0.29.0) in 2.33 |
| **optimum-neuron** | 0.4.5 | ⚠️ | Hugging Face integration. Still pins its own older stack (`torch-neuronx` 2.8, `neuronx-cc` 2.21), so `qwen3_lora` and `tp_full_finetune` stay XLA-only on that stack |
| **NKI (Neuron Kernel Interface)** | 0.8.0 | ✅ | Current in 2.34: `import nki`, `import nki.language as nl`, `import nki.isa as nisa` (`neuronxcc.nki` is gone); simulation is `nki.simulate`; the custom NKI frontend and `nl.dynamic_range` were removed. 0.7.0 in 2.33 (0.6.0 added `nisa.topk`, variable-length collectives, `fori_loop`/`while_loop`); FP8 matmul, Trn3 support. [NKI docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) |
| **jax-neuronx** | 0.11.2 (`0.11.2.1.0.15910`) | ⚠️ | Beta; research focus. 2.34 supports JAX 0.11.2 and drops JAX < 0.10 |
| **tensorflow-neuronx** | — | ❌ | **Archived** — TensorFlow Neuron is no longer developed |
| **transformers-neuronx** | — | ⚠️ | Being folded into NxD Inference; install via Neuron pip index |

> **Verify before pinning:** exact patch versions for NxD Training/Inference, the vLLM plugin, and
> optimum-neuron move with each SDK release. Check the
> [component release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/index.html)
> for the precise version bundled with your SDK.

## 🔀 The PyTorch path: TorchNeuron by default, XLA optional

This tutorial's default path is **TorchNeuron** (`torch-neuronx` 2.14, PyTorch 2.14). Trainium is a
regular PyTorch device named `"neuron"`: ops run eagerly after `.to("neuron")`, or you wrap a model in
`torch.compile(backend="neuron")`. Every example defaults to `device="auto"`. That picks TorchNeuron if
it's available, else PyTorch/XLA, else CPU, and prints one line saying which ran
(`[device] device=auto -> neuron`). TorchNeuron is AWS **public beta** as of Neuron 2.34 and runs on
**Trn2/Trn3 only**.

**PyTorch/XLA** (`torch-neuronx` 2.9) is optional: select an XLA device (`xm.xla_device()`), build a lazy
graph, and materialize it with `xm.mark_step()`. Pick it with `device="xla"`, or an example's env
override such as `NER_DEVICE=xla`. It is the **only** PyTorch path on Trn1, and these still need it:
- the optimum-neuron examples (`qwen3_lora`, `tp_full_finetune`), which don't run in the TorchNeuron venv;
- the Inf2 serving step of the train→serve pipeline (`torch_neuronx.trace`);
- the satellite example's `torchrun` path.

> ⚠️ **AWS no longer supports PyTorch/XLA for training.** In AWS's words: *"Starting with Neuron
> Release 2.30.0, PyTorch/XLA is no longer supported for training workloads on Trainium. PyTorch 2.9
> was the last version based on the PyTorch/XLA backend for training."*
> ([announcement](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-no-support-pytorch-xla-training.html))
> This tutorial keeps XLA as the optional path, and `trn1.2xlarge` as the cheaper option, because it
> still works: all 6 single-device examples are validated on it in [`VALIDATED.md`](VALIDATED.md), on
> Neuron 2.33. But it gets no fixes, and since TorchNeuron is Trn2/Trn3 only, **Trn1 has no
> AWS-supported training path on current Neuron.** XLA *inference* ended on Trn2/Trn3 in 2.34, and on
> Inf2/Trn1 it has been in maintenance mode since 2.31: critical security and bug fixes only
> ([announcement](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-maintenance-pytorch-xla-inference.html)).

As of **Neuron 2.34 (November 2026)** AWS ships both backends under the same `torch-neuronx` package
name:

| | TorchNeuron (default here) | PyTorch/XLA (optional) |
|---|---|---|
| Package | `torch-neuronx` 2.13.3.1 / 2.14.3.1 | `torch-neuronx` 2.9.0.2.15 (no new build since 2.31.1) |
| PyTorch | 2.13 / 2.14 | 2.9 (the last XLA version) |
| Programming model | eager `.to("neuron")`, or `torch.compile(backend="neuron")` | lazy graph + `xm.mark_step()` |
| When it compiles | eager: each op, and each new shape, on first use; `torch.compile` (with `dynamic=False` in 2.34): a graph on first call, again for each new shape | the whole recorded graph, ahead of time, the first time each graph is seen |
| Persistent compile cache | the local directory `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`); no S3 cache, and `NEURON_COMPILE_CACHE_URL` is ignored | `NEURON_COMPILE_CACHE_URL`; an S3 URL makes a compile one-time across instances |
| Hardware | **Trn2, Trn3 only** | Trn1, Trn2, Trn3, Inf2 |
| Status | **Public beta**; AWS's docs present it as the future path | AWS calls it *legacy*; **training unsupported since 2.30** (still runs, no fixes) |
| Inference on Trn2/Trn3 | AWS's recommendation for non-LLM models (eager or `torch.compile(backend="neuron")`) | **Ended in Neuron 2.34** (maintenance mode on Inf2/Trn1 since 2.31) |

**Why default to a beta backend?**
- AWS's docs present TorchNeuron as the future path and call PyTorch/XLA *legacy*.
- PyTorch 2.9 is the last XLA release, and AWS stopped supporting PyTorch/XLA for training in 2.30,
  so the XLA path gets neither newer PyTorch nor fixes.
- In Neuron 2.34, PyTorch/XLA inference and the NxD Inference APIs ended on Trn2/Trn3.
- Eager `.to("neuron")` is the closest thing to CUDA-style PyTorch: no lazy graph, no `mark_step()`,
  and a plain `optimizer.step()`.

**What it costs, measured** (`trn2.3xlarge`, Neuron 2.33, one logical NeuronCore per run; details in
[Running on TorchNeuron](docs/main_tutorial_doc.md#running-on-torchneuron)):
- **Throughput:** warm NER steady state was 228.5 samples/s on PyTorch/XLA, 199.5 on eager TorchNeuron
  and 31 with `torch.compile`, at about the same F1 (0.853, 0.850 and 0.860).
- **Compiles:** eager TorchNeuron compiles each op, and each new shape, on first use. A cold NER run
  with `torch.compile` took 49 min (eval_f1 0.860).
- **Compile cache:** `NEURON_COMPILE_CACHE_URL` had no effect on TorchNeuron. That's expected:
  TorchNeuron ignores it and keeps its NEFF cache in the local directory `TORCH_NEURONX_NEFF_CACHE_DIR`
  (default `/tmp/neff_cache`), with no S3 cache. So the S3 compile-cache lesson applies to PyTorch/XLA
  only. The harness's `--cache-url` sets `TORCH_NEURONX_NEFF_CACHE_DIR` on `--backend neuron` (a local
  path; `s3://` is rejected) and `NEURON_COMPILE_CACHE_URL` on `--backend xla`.
- **Coverage:** on Neuron 2.34 (2026-12-09, trn2.3xlarge), 6 of the 7 TorchNeuron examples pass,
  including the serving example `serve_ner`. `antibody_affinity_slm` missed its gate on 2.34 at its
  old learning rate (0.383 over 10 seeds, the same as a CPU fp32 run, so not a Neuron regression;
  [#155](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/155)). It now trains
  at 3e-5 (CPU 10-seed mean 0.678), and its hardware re-run is pending. All 6 pass on PyTorch/XLA,
  on Neuron 2.33 (antibody at the old learning rate). See [`VALIDATED.md`](VALIDATED.md).

**What changed in TorchNeuron 2.34** (from AWS's release notes; not yet re-measured here):
- Dynamic NKI kernels are on by default for eager scatter/gather/indexing, `AdamW(fused=True)` and
  `torch._grouped_mm`. `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0` restores the 2.33 behaviour.
- An op that stalls for 600 s now raises an error (`TORCH_NEURONX_STALL_TIMEOUT`).
- Random streams differ from 2.33 for the default seed and for seeds ≥ 2^24, so seeded results
  aren't bit-comparable with 2.33 runs.
- `torch.compile` needs `dynamic=False`: each new shape recompiles, so pad or bucket inputs.
- Compiled graphs are no longer slow on the first call after a cache hit, and no longer recompile
  across venvs.

**Which should you use?**
- **New work on Trn2/Trn3:** TorchNeuron, the default. Validate it on your workload, and compare
  **warm** steady state, not first runs.
- **Trn1:** PyTorch/XLA is the only option; `device="auto"` picks it there. AWS no longer supports it
  for training, so on Trn1 you're on a path that works but gets no fixes.
- **optimum-neuron, Inf2 serving, satellite's `torchrun` path:** PyTorch/XLA, on any instance.
- **Existing XLA code on Trn2/Trn3:** training still runs, but AWS stopped supporting XLA training in
  2.30 and XLA serving ended in 2.34, so plan a migration to TorchNeuron.

The concepts this tutorial teaches (compile cost, static shapes, bf16, filling the 128×128 array)
apply to both backends: eager TorchNeuron compiles again for each new shape, and `torch.compile`
recompiles when shapes change.

## 🎯 When to use Inferentia2 vs Trainium2 for inference

AWS has **not announced an Inferentia3**, and all recent accelerator announcements (Trn2, Trn3,
UltraServers) are Trainium. The modern serving library **NxD Inference dropped Inf2/Trn1 support in
Neuron 2.29** (NKI 0.3.0 kernels are no longer supported on that hardware; *"NxD Inference models are
now only supported on Trn2 and newer hardware"*) — to use it on Inf2 you must **pin to Neuron 2.28**.
PyTorch/XLA inference on Inf2/Trn1 has also been in maintenance mode since Neuron 2.31 (critical
security and bug fixes only). Inferentia2 is therefore best understood as a **GA, cost-optimized
inference option in maintenance mode**, not the forward-looking platform.

**Use Inferentia2 (Inf2) when:**
- Serving small-to-mid models (roughly ≤ ~20B params) that fit comfortably in Inf2 memory.
- Latency-sensitive, low-/moderate-throughput single-stream inference.
- You want the lowest absolute $/hour at modest scale for a short-lived research deployment.
- You don't need the newest NxD Inference / vLLM features (or are content pinning to Neuron 2.28).

**Use Trainium2 (Trn2) for inference when:**
- Serving large models or running high-throughput / batch inference.
- You want to stay on the **actively developed** software path: vLLM Neuron (GA in 2.34) for LLMs,
  and TorchNeuron eager or `torch.compile(backend="neuron")` for other models. The NxD Inference APIs
  and PyTorch/XLA inference ended on Trn2/Trn3 in 2.34. vLLM Neuron's pooling support is `embed` only,
  so a token classifier like this tutorial's BERT NER model needs the TorchNeuron route
  ([`serve_ner.py`](examples/use_cases/serve_ner.md) is the tutorial's Trn2 serve path; hardware
  validation pending,
  [#25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)).
- You're standing up a **new production service** intended to last.
- You want training and inference on one chip family.

> **Strategic note:** Inferentia2 appears to be the last of its line. Don't architect *new* work
> around an Inf2-only assumption; prefer Trn2 unless a specific cost/latency reason favors Inf2.
> Verify the current Inf2-vs-Trn2 price/latency crossover against live pricing before committing.

## 🐍 Python Environment

> **This repo pins Python 3.12 + uv** (`.python-version`); that's what every tutorial command and the
> CI assume. The table below is the broader range *Neuron itself* supports, for reference.

| Component | Version | Status | Notes |
|-----------|---------|--------|-------|
| **Python** | 3.12 | ✅ | **This tutorial's pinned version** (uv-managed) |
| **Python** | 3.13 / 3.14 | ✅ | TorchNeuron 2.34 supports 3.12–3.14; 3.13 is in recent DLAMIs (e.g. JAX SF) |
| **Python** | 3.10 / 3.11 | ✅ | Supported by Neuron, but not what this repo targets |
| **Python** | 3.9 | ⚠️ | Neuron minimum; nearing end of upstream support |
| **Python** | 3.8 | ❌ | EOL (Oct 2024) — do not use |

## 🔥 ML Frameworks

### PyTorch Stack (Neuron 2.34.0)
| Component | Version | Status | Neuron Compatible |
|-----------|---------|--------|-------------------|
| **PyTorch** | 2.13 / 2.14 | ✅ 🔬 | TorchNeuron (native backend): **this tutorial's default** (2.14). Public beta, Trn2/Trn3 only |
| **PyTorch** | 2.9 | ⚠️ | Last PyTorch/XLA version; optional here, required on Trn1. AWS no longer supports it for training (since 2.30) |
| **PyTorch** | 2.7 / 2.8 | ⚠️ | EOL in 2.29; pin to Neuron 2.28 if required (optimum-neuron 0.4.5 still pins `torch-neuronx` 2.8) |
| **torch-neuronx** | 2.14.3.1 | ✅ 🔬 | TorchNeuron; the default path (Trn2/Trn3). 2.14.3.0.1 in 2.33 |
| **torch-neuronx** | 2.9.0.2.15 | ⚠️ | XLA path; required on Trn1. Same build (`2.9.0.2.15.32035`) from 2.31.1 through 2.34; training unsupported since 2.30 |
| **torch-xla** | 2.9 | ⚠️ | Underpins the XLA `torch-neuronx`; TorchNeuron doesn't use it. The newer `torch-xla` builds on the Neuron index (2.11–2.13) are vLLM's |
| **libneuronxla** | 3.0.12874.0 | ⚠️ | XLA path; the version on the Neuron index in 2.34 |
| **transformers** | recent | ✅ | Use version paired with current `optimum-neuron` |

### TensorFlow Stack — ❌ Archived
TensorFlow Neuron (`tensorflow-neuronx` / `tensorflow-neuron`) is **archived** and no longer
developed. New work should use the PyTorch path. Existing TF deployments can continue on older
SDKs but will not receive new features or hardware support.

### JAX Stack (Neuron 2.34.0)
| Component | Version | Status | Neuron Compatible |
|-----------|---------|--------|-------------------|
| **JAX-NeuronX** | 0.11.2 (`jax_neuronx` 0.11.2.1.0.15910) | ⚠️ | Beta; research focus, not GA. 2.34 supports JAX 0.11.2 and drops JAX < 0.10 |
| **JAX** | 0.11.2 | ⚠️ | Paired with the 0.11.2 plugin; the 2.34 multi-framework DLAMI ships `/opt/aws_neuronx_venv_jax_0_11_2`. Follow the JAX-NeuronX release notes for the exact pin |

## 🏗️ Infrastructure Components

### AWS Instance Types

> Hourly costs are approximate on-demand list prices and vary by region; **confirm against the
> [EC2 pricing pages](https://aws.amazon.com/ec2/pricing/on-demand/) before budgeting.** Spot is
> typically much cheaper but interruptible.

| Instance | Chip | Status | Use Case |
|----------|------|--------|----------|
| **trn2.48xlarge** | Trainium2 (16 chips, 1,536 GiB device mem) | ✅ | Current flagship — large-scale training **and inference** |
| **trn2.3xlarge** | Trainium2 (1 chip, 96 GB HBM, 4 logical NeuronCores at LNC=2, 12 vCPU) | ✅ | Single-chip Trn2 and **this tutorial's default instance** (TorchNeuron). Few regions; spot/on-demand capacity scarce, EC2 Capacity Blocks worked (see [Using Trn2](docs/quick-start.md#using-trn2)) |
| **trn1.32xlarge** | Trainium1 (16 chips) | ⚠️ | Large-scale training (PyTorch/XLA only, which AWS no longer supports for training since 2.30) |
| **trn1.2xlarge** | Trainium1 (1 chip) | ⚠️ | Cheapest Trainium for training / experimentation, and this tutorial's cheaper option; usually available on spot. PyTorch/XLA only (no TorchNeuron on Trn1), so no AWS-supported training path on current Neuron: it still runs, with no fixes |
| **Trn3 UltraServer** | Trainium3 | 🔬 | Announced re:Invent 2025; private preview, UltraServer-scale |
| **inf2.xlarge → inf2.48xlarge** | Inferentia2 | ⚠️ | GA but maintenance mode; cost-optimized inference for smaller models (see decision guide above) |
| **inf1.\*** | Inferentia1 | ❌ | Legacy; `torch-neuron` path is archived |

Per-chip Trainium2 (from the trn2.48xlarge spec / 16 chips): ~96 GiB HBM, ~2.9 TB/s memory
bandwidth, ~1.3 PFLOPS FP8 per chip. Confirm exact figures on the
[Trn2 architecture page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trn2-arch.html).

### AWS Services
| Service | Version/API | Status | Last Tested | Notes |
|---------|-------------|--------|-------------|-------|
| **SageMaker** | 2024.12.1 | ✅ | 2024-12-19 | Neuron container support |
| **S3** | v4 API | ✅ | 2024-12-19 | Data storage |
| **CloudWatch** | v2 API | ✅ | 2024-12-19 | Monitoring integration |
| **Lambda** | Python 3.11 | ✅ | 2024-12-18 | Pipeline orchestration |
| **EKS** | 1.28 | ✅ | 2024-12-17 | Kubernetes deployment |

## 📊 Data Sources (AWS Open Data)

| Dataset | Version/Date | Status | Last Tested | Size | Format |
|---------|--------------|--------|-------------|------|--------|
| **NASA Global Climate** | 2024.12 | ✅ | 2024-12-19 | 2.3GB | NetCDF |
| **NOAA GFS** | 2024.12.01 | ✅ | 2024-12-18 | 15.7GB | GRIB2 |
| **1000 Genomes** | Phase 3 | ✅ | 2024-12-17 | 847GB | VCF |
| **TCGA** | 2024.11 | ✅ | 2024-12-16 | 456GB | Various |
| **Landsat 8** | 2024.12 | ✅ | 2024-12-15 | 1.2TB | GeoTIFF |
| **Common Crawl** | 2024.12 | ⚠️ | 2024-12-10 | 3.6TB | WARC |

## 🧪 Testing Status by Component

### Examples Status

> **Validation honesty:** "✅ Runs" below means the example executes as written in a dev
> environment. It does **not** imply a full run on live Trainium/Inferentia hardware unless the
> "Notes" column says so. Several examples use mock data or mocked deployment steps for
> illustration — treat their performance/cost outputs as estimates, not measurements.

| Example | Runs | On real hardware? | Notes |
|---------|------|-------------------|-------|
| **Basic Hello Trainium** | ✅ | not verified here | Smoke test |
| **Climate Prediction** | ✅ | not verified here | Illustrative |
| **Genomics Analysis** | ✅ | not verified here | **Mock data** |
| **Financial Monte Carlo** | ✅ | not verified here | Illustrative |
| **Matrix Operations** | ✅ | not verified here | JAX path experimental |
| **Precision Emulation** | ✅ | not verified here | Illustrative |
| **End-to-End Pipeline** | ⚠️ | no | **Deployment mocked**; training loop pattern corrected (see code) |

### Framework Integration Status
| Framework | Training | Inference | Compilation | Mixed Precision | Issues |
|-----------|----------|-----------|-------------|-----------------|--------|
| **PyTorch + Neuronx** | ✅ | ✅ | ✅ | ✅ | The supported path. TorchNeuron is beta (Trn2/Trn3); PyTorch/XLA training is unsupported since 2.30 |
| **TensorFlow + Neuronx** | ❌ | ❌ | ❌ | ❌ | **Archived** — no longer developed (see above) |
| **JAX + Neuronx** | ⚠️ | ✅ | ✅ | ⚠️ | Experimental features |
| **Transformers + Optimum** | ✅ | ✅ | ✅ | ✅ | None |
| **XGBoost + Neuronx** | ⚠️ | ⚠️ | ⚠️ | ❌ | Beta quality |

## 🐛 Known Issues and Workarounds

### Critical Issues
| Issue | Severity | Affected Versions | Workaround | ETA Fix |
|-------|----------|------------------|------------|---------|
| None currently | - | - | - | - |

### Minor Issues
| Issue | Affected Components | Workaround | Status |
|-------|-------------------|------------|--------|
| NxD Inference dropped Inf2/Trn1 | NxD Inference ≥ 2.29 | Pin to Neuron 2.28, or move to Trn2+ | Expected (hardware focus shift) |
| NxD Inference now in maintenance mode | NxD Inference (2.32) | Feature work is slowing; track the release notes | As of Neuron 2.32 |
| NumPy 2.1 dropped | Neuron 2.32 | Use NumPy 2.2 or 2.3 | As of Neuron 2.32 |
| PyTorch/XLA no longer supported for training | `torch-neuronx` 2.9, Neuron ≥ 2.30 | It still runs (validated here on Neuron 2.33) but gets no fixes. On Trn2/Trn3, use TorchNeuron; Trn1 has no AWS-supported training path | [Announced by AWS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-no-support-pytorch-xla-training.html) |
| PyTorch/XLA inference on Inf2/Trn1 in maintenance mode | Neuron ≥ 2.31 | Critical security and bug fixes only; put new serving on Trn2/Trn3 | [Announced by AWS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-maintenance-pytorch-xla-inference.html) |
| NxD Inference APIs + PyTorch/XLA inference ended on Trn2/Trn3 | Neuron 2.34 | LLMs: vLLM Neuron (GA in 2.34). Other models: TorchNeuron eager or `torch.compile(backend="neuron")` (beta) | As of Neuron 2.34 |
| vLLM Neuron can't serve classifiers | vLLM Neuron `0.32.0.1.3.0` | Pooling is `embed` only (no `classify` / `token_classify`); serve BERT-style classifiers on TorchNeuron ([#25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)) | As of Neuron 2.34 |
| TorchNeuron is Trn2/Trn3-only | `torch-neuronx` 2.13/2.14 | Stay on XLA `torch-neuronx` 2.9 on Trn1 (`device="auto"` picks it there), which AWS no longer supports for training | Beta scope |
| `neuronxcc.nki` removed | `neuronx-cc` 2.29 (Neuron 2.34) | `import nki`, `import nki.language as nl`, `import nki.isa as nisa`; simulate with `nki.simulate` (not `nki.simulate_kernel`) | NKI 0.8.0 |
| NKI trace cache reuses a factory kernel's trace | NKI with `import torch_neuronx` | The cache assumes a kernel is a pure function of its declared arguments: set `NKI_ENABLE_TRACE_CACHE=0`, or pass values as kernel arguments | Working as designed ([aws-neuron-sdk#1454](https://github.com/aws-neuron/aws-neuron-sdk/issues/1454), closed) |
| `cv_utilization_spike_xla` segfaults the compiler on Trn2 | `neuronx-cc` 2.28, `--target=trn2` | Run the XLA variant on Trn1, or the TorchNeuron default on Trn2; not yet re-tested on `neuronx-cc` 2.29 | Open ([aws-neuron-sdk#1444](https://github.com/aws-neuron/aws-neuron-sdk/issues/1444), [#23](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/23)) |
| Amazon Linux 2 dropped | Neuron 2.33 | Use Ubuntu 24.04/26.04 or AL2023 | As of Neuron 2.33 |
| JAX path is beta | jax-neuronx 0.11.2 | Use PyTorch path for production | Upstream beta |

## 🔄 Testing

The repo ships a `pytest` suite (`tests/`) that runs in CI on every push and PR. These tests
exercise the cost/budget/ephemeral-instance logic and example imports with **mocked AWS calls** —
they do **not** run workloads on live Neuron hardware. Coverage numbers should be read from the CI
run, not from a static table here.

Recommended OS baseline matches the current Neuron DLAMI: **Ubuntu 24.04** (the 2.34 multi-framework
DLAMI is also published on Ubuntu 26.04), or Amazon Linux 2023, with Python 3.10–3.13 (TorchNeuron
2.34: 3.12–3.14). As of 2.34 the standalone TorchNeuron wheels install on Ubuntu 22.04, 24.04 and
26.04 (2.33's were 26.04 only), though Neuron no longer publishes Ubuntu 22.04 DLAMIs or containers.
On a multi-framework DLAMI, use its bundled TorchNeuron venv.

## 📦 Installation Requirements

### Minimum System Requirements
```bash
# System Requirements
CPU: x86_64 (for development)
Memory: 8GB RAM minimum, 16GB recommended
Storage: 50GB free space
OS: any for laptop development; on the Neuron instance, Ubuntu 24.04/26.04 or AL2023
    (Amazon Linux 2 was dropped in Neuron 2.33)

# AWS Requirements
AWS CLI: v2.15.0+
Boto3: v1.34.0+
Valid AWS credentials with Neuron permissions
```

### Installation (Neuron SDK 2.34.0)

> The fastest, most reliable way to get a known-good stack is the **AWS Neuron DLAMI** (Deep
> Learning AMI) or a Neuron Deep Learning Container — they bundle matched driver + runtime +
> framework versions. The pip recipes below are for custom environments. Always confirm exact
> versions against AWS's
> [TorchNeuron quickstart](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/get-started/quickstart-torch-neuron.html)
> and, for XLA, the
> [PyTorch Neuron setup guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/frameworks/torch/torch-neuronx/setup/pytorch-install.html).
> The two stacks pin different `torch` versions, so give each its own venv.

**TorchNeuron (default; Trn2/Trn3).** `make install-neuron` installs the same pins.

```bash
# On the multi-framework Neuron DLAMI, activate the bundled venv (nothing to install). Its name is
# SDK-versioned, /opt/aws_neuronx_venv_torch_neuronx_* (_2_14_3_1 on 2.34; _2_14_0 on 2.33):
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate

# Custom environment: install the Neuron driver/runtime first (per the TorchNeuron quickstart);
# 2.34 wheels install on Ubuntu 22.04/24.04/26.04. The CPU torch index avoids pulling CUDA wheels.
python -m pip install --upgrade pip
pip install "torch-neuronx==2.14.*" "neuronx-cc==2.*" nki \
    --extra-index-url https://pip.repos.neuron.amazonaws.com \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Check:
python -c 'import torch; print(torch.neuron.is_available())'
```

**Optional: PyTorch/XLA (Trn1, and libraries that need it).** AWS no longer supports PyTorch/XLA for
training (since Neuron 2.30); it still runs, with no fixes. `make install-neuron-xla` installs the
same `torch-neuronx` pins. On a DLAMI, the PyTorch 2.9 DLAMI's `/opt/aws_neuronx_venv_pytorch_2_9*` venv
has this preinstalled. AWS stopped publishing that DLAMI after 2.32 (its SSM parameter is frozen at a
20260813 build with the unchanged `torch-neuronx` 2.9.0.2.15 stack), and the 2.34 multi-framework
DLAMI has no XLA venv.

```bash
# Core Neuron installation (PyTorch/XLA path; the same torch-neuronx 2.9.0.2.15 build through
# Neuron 2.34.0). Pin 2.9: TorchNeuron ships under the same package name with higher versions
# (2.13/2.14). It pulls a matched torch / torch-xla.
python -m pip install --upgrade pip
pip install "torch-neuronx==2.9.*" "neuronx-cc==2.*" \
    --extra-index-url https://pip.repos.neuron.amazonaws.com \
    --extra-index-url https://download.pytorch.org/whl/cpu
pip install transformers "optimum[neuron]"

# Distributed training / inference (XLA-based libraries). The NxD Inference APIs ended on
# Trn2/Trn3 in Neuron 2.34, and NxD Inference dropped Inf2/Trn1 in 2.29.
pip install neuronx-distributed neuronx-distributed-inference \
    --extra-index-url https://pip.repos.neuron.amazonaws.com
```

**Other stacks and the tutorial's own dependencies.**

```bash
# JAX (beta, research only). The 2.34 multi-framework DLAMI ships /opt/aws_neuronx_venv_jax_0_11_2.
# pip install jax-neuronx --extra-index-url https://pip.repos.neuron.amazonaws.com

# NOTE: TensorFlow Neuron is archived — no install recipe is provided.

# Tutorial dependencies (scripts, examples, tests): uv + Python 3.12, from the repo root
uv pip install -e ".[dev,science]"    # or `make install-dev`
```

### Docker Images
The Neuron container lineup changed: AWS discontinued the `pytorch-training-neuronx` image in 2.31.0
and `pytorch-inference-neuronx` in 2.32.0. As of 2.33, DLCs were published on **Ubuntu 26.04 only**,
and the new torch-neuronx images ship PyTorch 2.14 with TorchTitan: the TorchNeuron backend this
tutorial defaults to. Look up the current image for your region in the
[AWS Deep Learning Containers reference](https://github.com/aws/deep-learning-containers/blob/master/available_images.md#neuron-containers)
rather than hardcoding a tag. For the optional XLA path, use a DLAMI (below).
TensorFlow Neuron containers are no longer produced.

**DLAMI note (verified December 2026):** the *multi-framework* Neuron DLAMI
(`/aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id`) tracks the latest SDK. It
now resolves to "Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203" (in `ap-southeast-4`,
`ami-0574f84ec46def748`), and 2.34 is also published on Ubuntu 26.04. Its venvs:
- TorchNeuron: `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1` (it was `_2_14_0` on 2.33, so the
  scripts glob `/opt/aws_neuronx_venv_torch_neuronx_*`);
- JAX: `/opt/aws_neuronx_venv_jax_0_11_2`;
- vLLM: `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0`;
- no PyTorch 2.9/XLA venv.

For XLA, use the single-framework `pytorch-2.9` DLAMI
(`/aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id`). AWS stopped publishing it
after 2.32, so that parameter is frozen at a 20260813 build, which still has the unchanged
`torch-neuronx` 2.9.0.2.15 stack. Or let the validation harness build an XLA venv with
`--create-venv`. `scripts/ephemeral_instance.py` resolves the right one from SSM (multi-framework for
Trn2/Trn3, PyTorch 2.9 for Trn1/Inf2).

## 🔬 Performance & Cost (illustrative)

> ⚠️ **These are illustrative planning figures, not verified measurements from a controlled run
> on the current SDK.** Throughput and compile times depend heavily on SDK version, batch size,
> sequence length, and compiler flags; costs depend on region and spot pricing. Reproduce on your
> own instance with your own workload before relying on any number here. Earlier versions of this
> file labeled these "Validated/Verified" — that overstated the evidence and has been corrected.

### Performance (order-of-magnitude, trn1.2xlarge class)
| Model Type | Rough throughput | Notes |
|------------|------------------|-------|
| **BERT-Base** | hundreds of samples/sec | Compile once, then steady-state |
| **GPT-2** | ~hundreds of tokens/sec | Depends on seq length |
| **ResNet-50** | ~1k+ images/sec | Vision baseline |

One measured point on `trn2.3xlarge` (not illustrative): the NER example (`bert-base-cased`, batch 32,
seq 64, one logical NeuronCore, Neuron 2.33) ran at a warm steady state of 199.5 samples/s on eager
TorchNeuron, 228.5 on PyTorch/XLA and 31 with `torch.compile`. See
[Running on TorchNeuron](docs/main_tutorial_doc.md#running-on-torchneuron).

### Cost (estimate from published pricing)
Estimate cost as `instance $/hr × hours`. Use current spot/on-demand prices from the
[EC2 pricing pages](https://aws.amazon.com/ec2/pricing/) — do not rely on the static figures that
previously appeared here.

## 📈 Platform Direction (2026)

| Area | Now (December 2026) | Next |
|------|-----------------|------|
| **Neuron SDK** | 2.34.0 | Rolling ~monthly releases |
| **PyTorch backend** | TorchNeuron 2.13/2.14, public beta (Trn2/Trn3; this tutorial's default) + PyTorch/XLA 2.9 (all Trainium; optional here, the only path on Trn1; unsupported by AWS for training since 2.30; inference ended on Trn2/Trn3 in 2.34) | TorchNeuron GA: no date announced |
| **Inference serving** | vLLM Neuron 0.32 (GA in 2.34; LLMs, pooling `embed` only); TorchNeuron eager / `torch.compile` for other models; NxD Inference APIs ended on Trn2/Trn3 in 2.34 | This tutorial's Trn2 serve path ([#25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)) |
| **Hardware** | Trn2 GA, Trn3 preview | Trn3 broader availability |

### Legacy / archived
| Component | Status | Migration Path |
|-----------|--------|----------------|
| **Python 3.8** | EOL | Use 3.10–3.13 |
| **TensorFlow Neuron** | Archived | Move to PyTorch path |
| **`torch-neuron` (Inf1)** | Archived | Use `torch-neuronx` on Trn/Inf2 |
| **NxD Inference on Inf2/Trn1** | Dropped in 2.29 | Pin Neuron 2.28, or move to Trn2+ |
| **NxD Inference APIs / PyTorch/XLA inference on Trn2/Trn3** | Ended in 2.34 | vLLM Neuron for LLMs (GA in 2.34), or TorchNeuron eager / `torch.compile` (beta) |
| **PyTorch/XLA training** | Unsupported since 2.30 (still runs, no fixes) | TorchNeuron on Trn2/Trn3; no AWS-supported path on Trn1 |
| **PyTorch/XLA inference on Inf2/Trn1** | Maintenance mode since 2.31 | Critical security/bug fixes only; new serving on Trn2/Trn3 |
| **`neuronxcc.nki`** | Removed in 2.34 | The standalone `nki` package (NKI 0.8.0) |
| **JAX < 0.10** | Dropped in 2.34 | JAX 0.11.2 |
| **Amazon Linux 2** | Dropped in 2.33 | Ubuntu 24.04/26.04 or AL2023 |

## 🛠️ Development Environment Setup

### Recommended Development Stack
```bash
# uv + Python 3.12 (pinned in .python-version), from the repo root
uv python install 3.12
uv venv
uv pip install -e ".[dev,science]"    # or `make install-dev`

# On a Neuron instance, add a Neuron stack (TorchNeuron by default; see Installation above)
make install-neuron                   # or: make install-neuron-xla (PyTorch/XLA, Trn1)

# Verify installation
python -c "import torch_neuronx; print('Neuron version:', torch_neuronx.__version__)"
```

### VS Code Configuration
```json
{
    "python.defaultInterpreterPath": "./.venv/bin/python",
    "python.testing.pytestEnabled": true,
    "[python]": { "editor.defaultFormatter": "charliermarsh.ruff" }
}
```

## 📞 Support and Troubleshooting

### Getting Help
1. Check the [Neuron release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/index.html) for the exact versions in your SDK.
2. Prefer a Neuron DLAMI/DLC so driver + runtime + framework are matched for you.
3. Report issues with exact version information (`pip list | grep -i neuron`).
4. Include environment details from `neuron-ls` and `python -m torch_neuronx.analyze`.

---

**Sourcing**: Versions and platform direction in this file reflect the AWS Neuron release notes,
announcements, the Neuron pip index and the DLAMI SSM parameters as of **December 2026** (Neuron
2.34.0). TorchNeuron hardware results are on Neuron 2.34 (run 2026-12-09) and 2.33; PyTorch/XLA
results are on 2.33. The switch to TorchNeuron
as this tutorial's default path dates from **2026-11-29**
([#121](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/121)). Treat
performance/cost tables as planning estimates, not measured benchmarks. Re-check the live release
notes before pinning a production environment.
