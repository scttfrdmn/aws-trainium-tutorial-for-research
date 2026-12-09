# AWS Trainium & Inferentia: A FinOps-First Tutorial for Academic Researchers

## Table of Contents
1. [Introduction & Prerequisites](#introduction)
2. [FinOps First: Cost Control from Day One](#finops-first)
3. [AWS Fundamentals for ML Researchers](#aws-fundamentals)
4. [Understanding AWS ML Chips vs NVIDIA GPUs](#chip-comparison)
5. [Migrating from CUDA to Neuron](#cuda-migration)
6. [Complete Trainium → Inferentia Workflow](#complete-workflow)
7. [Advanced Patterns: NKI & Modern Architectures](#advanced-patterns)
8. [Compilation: Why Your First Step Takes Forever](#compilation)
9. [The Neuron Simulator: What It Can & Can't Do](#simulator)

For debugging, ephemeral setup, cost monitoring, and domain examples, see the companion chapters
and scripts linked below — those topics live in dedicated, maintained files rather than inline here.

### Companion chapters (standalone)
- [Choose Your Path — does Trainium fit your problem?](choose_your_path.md) — start here if you're unsure.
- [Trainium Development Best Practices](trainium_development_best_practices.md) — the compile / bf16 / static-shape rules.
- [Neuron Tools, Debugging, Tracing & the Simulator](neuron_tools_and_debugging.md) — the toolbox + symptom→tool map.
- [Developing Novel Kernels on Trainium](novel_kernels_on_trainium.md) — the architecture and the accuracy-via-FP32-fusion angle.
- Runnable: [validated NER example](../examples/use_cases/biomedical_ner.py) · [debugging walkthrough](../examples/debugging/diagnose_common_failures.py)

---

<a id="introduction"></a>

## 1. Introduction & Prerequisites

### Who This Tutorial Is For
This tutorial is designed for academic researchers who:
- Are new to AWS but familiar with deep learning concepts
- Currently use NVIDIA GPUs (local or HPC clusters)
- Want to minimize cloud costs while maximizing research output
- Need to run experiments without breaking the budget

### Knowledge Prerequisites

| Topic | Required Level | If You Need to Learn More |
|-------|---------------|--------------------------|
| Python | Intermediate | [Python for Data Science - AWS ML University](https://aws.amazon.com/machine-learning/mlu/) |
| Deep Learning | Basic understanding | [Deep Learning Fundamentals - AWS ML University](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuWfAq8Pt6PBYlck4OprHXsw) |
| PyTorch/TensorFlow | Basic usage | [PyTorch Tutorials](https://pytorch.org/tutorials/) |
| Linux/Bash | Basic commands | [Linux Basics for AWS](https://aws.amazon.com/getting-started/hands-on/run-command-linux/) |
| Git | Basic usage | [Git Handbook](https://guides.github.com/introduction/git-handbook/) |
| Docker | Helpful but not required | [Docker 101 Tutorial](https://www.docker.com/101-tutorial/) |

### Why AWS ML Chips for Academic Research?

**The Cost Reality Check:**
- NVIDIA A100 (p4d.24xlarge): $32.77/hour
- NVIDIA H100 (p5.48xlarge): $98.32/hour
- AWS Trainium2 (trn2.48xlarge): ~$40/hour (est.)
- AWS Inferentia2 (inf2.48xlarge): $12.98/hour

**For a typical 2-week experiment:**
- H100: $98.32 × 24 × 14 = **$33,035**
- Trainium2: $40 × 24 × 14 = **$13,440** (59% savings)
- With spot instances: ~$4,032 (88% savings)

### What you'll be able to do by the end

Concrete, checkable outcomes — by the end of this tutorial you can:

1. **Set up cost guardrails** so a forgotten instance can't run up a bill (budgets, ephemeral
   auto-terminating instances, emergency shutdown).
2. **Launch a Trainium instance and run a real fine-tune** on TorchNeuron, the default path (or on
   the optional PyTorch/XLA path, the only one on Trn1), and read the first-step compile cost and
   throughput honestly.
3. **Apply the Trainium-native rules** that separate "it works" from "it crawls": static shapes to
   avoid recompilation, bf16-stable model choices (e.g. eager attention), and keeping device syncs
   out of the hot loop (`torch.neuron.synchronize()` only where you time; `xm.mark_step()` placement on
   XLA). (See the [best-practices chapter](trainium_development_best_practices.md).)
4. **Decide whether Trainium fits your problem** at all, using the
   [domain decision guide](choose_your_path.md).
5. **Use the Neuron tools** to diagnose `nan`s, slow training, and compile problems
   ([tools & debugging chapter](neuron_tools_and_debugging.md)).
6. **Reason about custom kernels** — what Trainium's architecture does that's genuinely different,
   and how to tell if your problem maps ([novel kernels chapter](novel_kernels_on_trainium.md)).
7. **Validate your own work on real hardware** with the
   [validation harness](../validation/README.md) — provenance, not hand-typed numbers.

> **How this tutorial sets expectations:** every chapter and example opens with a short
> *"assumed knowledge / what you'll be able to do"* block. We don't assume you "just know" Neuron —
> if a concept matters, it's introduced before it's used.

> ⚠️ The cost figures above are **illustrative** list/spot estimates for planning, not quotes —
> confirm current [EC2 pricing](https://aws.amazon.com/ec2/pricing/) before budgeting.

---

<a id="finops-first"></a>

## 2. FinOps First: Cost Control from Day One

### The #1 Rule: Nothing Runs Permanently

Before we write any ML code, let's set up safeguards to prevent runaway costs.

#### Step 1: Set Up Budget Alerts (5 minutes)

```bash
# Install AWS CLI v2 if you haven't (NOT `pip install awscli`, which is the deprecated v1):
# see the local setup guide — docs/local_setup_guide.md — for per-OS instructions.

# Preferred: short-lived credentials via IAM Identity Center (SSO), if your institution offers it
aws configure sso            # one-time profile setup
aws sso login --profile research
export AWS_PROFILE=research
# Fallback: long-lived access keys (keep them out of code, notebooks and browsers)
# aws configure
```

#### Step 2: Auto-Termination Scripts

**Never manually manage instances.** Always use scripts that auto-terminate. See `scripts/ephemeral_instance.py` for the complete implementation.

#### Step 3: Cost Dashboard

Generate a local cost report and view it in the static dashboard; see [`monitoring/README.md`](../monitoring/README.md).
Run `AWS_PROFILE=your-profile python scripts/cost_monitor.py --json monitoring/cost_report.json`, then
open `monitoring/cost_monitoring_dashboard.html` and load the file. The dashboard never asks for AWS
credentials.

---

<a id="aws-fundamentals"></a>

## 3. AWS Fundamentals for ML Researchers

### Essential AWS Concepts (15-minute crash course)

| AWS Concept | What It Means for ML Research | Academic Analogy |
|-------------|------------------------------|------------------|
| **EC2 Instance** | Virtual computer for training/inference | Like reserving a GPU node on HPC cluster |
| **S3 Bucket** | Cloud storage for datasets/models | Shared network drive, but accessible anywhere |
| **IAM Role** | Permissions for resources | Like your university login credentials |
| **VPC** | Private network for your resources | Your lab's private network |
| **AMI** | Pre-configured OS image | Like a Docker image for entire OS |
| **Spot Instance** | Discounted compute (can be interrupted) | Like standby queue on HPC |

---

<a id="chip-comparison"></a>

## 4. Understanding AWS ML Chips vs NVIDIA GPUs

### Comprehensive Performance Comparison

> Figures below are approximate, drawn from vendor specs and public benchmarks for planning only;
> verify against the [Trn2 architecture page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trn2-arch.html)
> and current [EC2 pricing](https://aws.amazon.com/ec2/pricing/) before relying on them. **Trainium3
> (Trn3)** was announced at re:Invent 2025 and is in private preview at UltraServer scale.

| Metric | V100 (16GB) | A100 (40GB) | H100 (80GB) | Trainium1 | Trainium2 | Inferentia2 |
|--------|-------------|-------------|-------------|-----------|-----------|-------------|
| **Performance** |  |  |  |  |  |  |
| FP32 TFLOPS | 15.7 | 19.5 | 60 | 190 | 275 | 190 |
| FP16 TFLOPS | 125 | 312 | 1,000 | 210 | 550 | 190 |
| BF16 TFLOPS | - | 312 | 1,000 | 210 | 550 | 190 |
| FP8 TFLOPS | - | - | 2,000 | - | 1,300 | - |
| **Memory** |  |  |  |  |  |  |
| Capacity | 16/32 GB | 40/80 GB | 80 GB | 32 GB | 96 GB | 32 GB |
| Bandwidth | 900 GB/s | 1.6 TB/s | 3.35 TB/s | 820 GB/s | 2.9 TB/s | 820 GB/s |
| **AWS Instance** |  |  |  |  |  |  |
| Type | p3.2xlarge | p4d.24xlarge | p5.48xlarge | trn1.2xlarge | trn2.48xlarge | inf2.xlarge |
| GPUs/Chips | 1 | 8 | 8 | 1 | 16 | 1 |
| On-Demand $/hr | $3.06 | $32.77 | $98.32 | $1.34 | ~$40 | $0.758 |
| Spot $/hr (avg) | $0.918 | $9.83 | ~$29.50 | $0.40 | ~$12 | $0.227 |

> `trn2.3xlarge` (1 Trainium2 chip), the instance this tutorial starts on, isn't in the table because
> we have no hourly price we actually paid. Its spot price was *observed* at about $6–8/hr when listed,
> but we never got the capacity; we rented it as an EC2 Capacity Block instead (a ~14 h block in
> `ap-southeast-4` cost $32.07 prepaid). See [Using Trn2](quick-start.md#using-trn2).

### Which Trainium instance to start on

**Start on `trn2.3xlarge`, on an EC2 Capacity Block.** It has 1 Trainium2 chip (4 logical
NeuronCores at LNC=2, 96 GB HBM, 12 vCPU) and runs **TorchNeuron**, the tutorial's default path. All six
single-device examples pass on it under TorchNeuron (antibody on its 5-seed mean in fp32, Spearman
0.430 ± 0.091). See [`VALIDATED.md`](../VALIDATED.md). `trn2.48xlarge` has 16 chips. Two
cautions: Trn2 is offered in few regions, and in Sept–Oct 2026 our spot and on-demand requests never
got capacity. EC2 Capacity Blocks for ML did work, and `scripts/ephemeral_instance.py` (which
defaults to `trn2.3xlarge`) launches into one with `--capacity-reservation-id`. See
[Using Trn2](quick-start.md#using-trn2) for the regions we saw, the prices we paid, and how to
point the validation harness at a block.

**`trn1.2xlarge` is the cheaper option, on PyTorch/XLA.** It's the cheapest Trainium instance and
it's usually available. TorchNeuron doesn't run on Trn1, so there you use the optional
[PyTorch/XLA path](#optional-pytorchxla-trn1-and-libraries-that-need-it); the examples' default
`device="auto"` picks it on its own. The XLA path is validated 6/6, on trn1.2xlarge and
trn2.3xlarge, on Neuron 2.33 ([`VALIDATED.md`](../VALIDATED.md) lists which instance each
example passed on). Know what you're choosing: AWS hasn't supported PyTorch/XLA for training since
Neuron 2.30. It still works but gets no fixes, and Trn1 has no AWS-supported training path on
current Neuron. Launch one with `--instance-type trn1.2xlarge`; the script then picks the PyTorch
2.9 DLAMI.

---

<a id="cuda-migration"></a>

## 5. Migrating from CUDA to Neuron

> **Note (December 2026):** this chapter teaches **TorchNeuron**, AWS's native PyTorch backend
> (`torch-neuronx` 2.13 / 2.14, PyTorch 2.13 / 2.14; builds 2.13.3.1 / 2.14.3.1 in Neuron SDK 2.34).
> Trainium shows up as an ordinary `"neuron"` device, ops run eagerly, and
> `torch.compile(backend="neuron")` is optional. TorchNeuron is still an AWS **public beta** in
> Neuron SDK 2.34 (November 30, 2026), and it runs on **Trn2/Trn3 only**. The tutorial defaults to
> it anyway, for four reasons: AWS presents it as the future PyTorch path and hasn't supported
> PyTorch/XLA for training since Neuron 2.30; PyTorch 2.9 is the last XLA release; Neuron 2.34 ended
> PyTorch/XLA inference and NxD Inference on Trn2/Trn3; and eager mode is the closest Trainium gets
> to CUDA-style PyTorch. It has a cost: on the one model we measured both ways, XLA was faster at
> warm steady state ([Running on TorchNeuron](#running-on-torchneuron) has the numbers).
>
> **PyTorch/XLA** (`torch-neuronx` 2.9) stays as an optional path. It's the only one on Trn1, and the
> optimum-neuron examples, Inf2 serving (`torch_neuronx.trace`) and satellite's multi-core `torchrun`
> path still need it; see [Optional: PyTorch/XLA](#optional-pytorchxla-trn1-and-libraries-that-need-it).
> Every example defaults to `device="auto"`: TorchNeuron if it's available, else PyTorch/XLA, else
> CPU, and it prints which one ran. See also
> [TorchNeuron vs XLA](../VERSION_MATRIX.md#-the-pytorch-path-torchneuron-by-default-xla-optional).

### Understanding the Differences

| CUDA Concept | TorchNeuron Equivalent | Key Differences |
|--------------|------------------------|-----------------|
| `torch.cuda.is_available()` | `torch.neuron.is_available()` | The backend autoloads on `import torch`; nothing extra to import |
| `.cuda()` / `.to("cuda")` | `.to("neuron")` | Same device-placement API |
| AMP: `torch.autocast("cuda", dtype=torch.bfloat16)` | `torch.autocast(device_type="neuron", dtype=torch.bfloat16)` | bf16 is what the hardware is fast at; check accuracy against fp32 ([best-practices §4](trainium_development_best_practices.md)) |
| `torch.cuda.synchronize()` | `torch.neuron.synchronize()` | The timing fence: work is queued, so a timer without it measures almost nothing |
| `torch.compile(model)` (Inductor) | `torch.compile(model, backend="neuron")` | Optional, and not automatically faster (measured below); drop CUDA-only options |
| NCCL (`init_process_group("nccl")`) | `init_process_group(backend="neuron")` | `gloo` and `nccl` fail on TorchNeuron |
| CUDA kernels | Neuron Kernel Interface (NKI) | Different syntax |
| cuDNN | Neuron optimized ops | Automatic in most cases |

### The biggest mental shift: everything compiles the first time it sees a shape

This is the difference that surprises CUDA users most, so it's worth stating plainly:

- **On a GPU, eager PyTorch dispatches each op to a precompiled cuDNN/cuBLAS kernel.** There's no
  compile step for a brand-new model, so the first step is about as fast as the hundredth. (GPUs *do*
  have a compile path — `torch.compile` / TorchInductor, and NVCC for custom kernels — but you opt
  into it, and it's incremental.)
- **On Trainium, nothing runs until the Neuron compiler (`neuronx-cc`) has compiled it** into a
  **NEFF** (Neuron Executable File Format — the compiled binary the chip runs). TorchNeuron's eager
  mode looks like GPU eager, but it **compiles per op and per shape on first use**. On a
  `trn2.3xlarge`, the first call of a matmul took 55 s, the repeat 0.0008 s, and the same op at a new
  shape 1.3 s. Under `torch.compile(backend="neuron")` the unit is a whole graph: it compiles on the
  first call and recompiles when input shapes change. Either way, the first time the device sees a
  shape is slow, and a program that keeps presenting new shapes keeps compiling.

So the contrast isn't really "GPU eager vs Neuron graphs". It's **precompiled kernels vs
compile-on-first-sight**. The practical consequences are the whole point of
[best-practices §1](trainium_development_best_practices.md#1-the-1-issue-compilation-and-why-iteration-feels-slow):
keep shapes static so you compile once and reuse, watch for recompiles (`TORCH_LOGS=recompiles`),
and discard the compile-bound first steps when you measure. (PyTorch/XLA works differently again: it
traces a whole training step into a lazy graph; see
[the XLA execution model](#the-xla-execution-model-trace-the-whole-step-then-compile) below.)

For the deeper migration lessons (static shapes, sync points, bf16 gotchas), see the
[Trainium development best practices](trainium_development_best_practices.md) chapter and the
[validated NER example](../examples/use_cases/biomedical_ner.py): a real CUDA-style training loop
that runs on both backends from one script.

<!-- "trying-torchneuron" is this section's old anchor; kept so existing links still resolve. -->
<a id="trying-torchneuron"></a>
### Running on TorchNeuron

> **Validated on Trn2.** The smoke check below (eager and `torch.compile`) passed on a real
> `trn2.3xlarge` on Neuron 2.34 (`torch-neuronx` 2.14.3.1) and 2.33 (`torch-neuronx` 2.14.3.0.1).
> On 2.34, 6 of the 7 TorchNeuron examples pass, including the serving example; antibody misses
> its mean gate there (#155). See [`VALIDATED.md`](../VALIDATED.md). Most measurements below were
> taken on 2.33 and name the SDK they ran on; [best practices](trainium_development_best_practices.md#what-changed-in-neuron-234)
> lists what 2.34 changes. The setup commands come from AWS's
> [TorchNeuron quickstart](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/get-started/quickstart-torch-neuron.html)
> as of 2.34, so check it for changes. TorchNeuron is an AWS **public beta** and runs on **Trn2/Trn3
> only**; on Trn1, use the [optional PyTorch/XLA path](#optional-pytorchxla-trn1-and-libraries-that-need-it).

TorchNeuron (`torch-neuronx` 2.13 / 2.14, PyTorch 2.13 / 2.14) is AWS's **native** PyTorch backend:
Trainium shows up as a regular PyTorch device instead of an XLA device. The
[table above](#understanding-the-differences) maps the CUDA calls. (`import torch_neuronx` is only
needed for its own APIs, such as running NKI kernels. When moving CUDA code, drop CUDA-only
`torch.compile` options like `mode="max-autotune-no-cudagraphs"`.)

**Setup** (from the quickstart):
```bash
# On the Neuron multi-framework DLAMI, activate the bundled TorchNeuron venv
# (scripts/ephemeral_instance.py does this for you on trn2/trn3). Its name carries the
# version (_2_14_3_1 on 2.34, _2_14_0 on 2.33), so match it with a glob:
source /opt/aws_neuronx_venv_torch_neuronx_*/bin/activate

# Or, on a plain Ubuntu AMI (after installing the Neuron driver/runtime per the quickstart,
# which lists the Ubuntu releases the standalone wheels support):
python -m pip install "torch-neuronx==2.14.*" "neuronx-cc==2.*" nki \
    --extra-index-url https://pip.repos.neuron.amazonaws.com \
    --extra-index-url https://download.pytorch.org/whl/cpu
# (`make install-neuron` installs this repo's TorchNeuron pins.)
```

**Smoke check** (adapted from the quickstart's verification script; `python -m
validation.torchneuron_smoke` runs the same check on hardware and records a provenance artifact):
```python
import torch  # autoloads TorchNeuron

assert torch.neuron.is_available()
x = torch.randn(2, 3)
expected = x @ x.T
xn = x.to("neuron")
torch.testing.assert_close((xn @ xn.T).cpu(), expected, rtol=1e-4, atol=1e-5)
```

**What carries over, and what's different.** The hardware is the same on both backends, so static
shapes, bf16 and filling the 128×128 array still matter. What we measured on a `trn2.3xlarge`
(TorchNeuron 2.14.3, Neuron 2.33) with `python -m validation.torchneuron_facts`:
- **Eager compiles per op and per shape** (the 55 s / 0.0008 s / 1.3 s figures above), so the
  static-shape lessons apply in eager mode too, not only inside `torch.compile`.
- **`NEURON_COMPILE_CACHE_URL` had no effect**: no NEFFs were written there. That's expected:
  TorchNeuron's NEFF cache is a local directory, `TORCH_NEURONX_NEFF_CACHE_DIR` (default
  `/tmp/neff_cache`), and AWS documents no S3 cache for it. The XLA path's S3 compile-cache trick
  doesn't carry over.
- **There's no `Compilation Successfully Completed` log line.** Watch recompiles with
  `TORCH_LOGS=recompiles` instead ([tools & debugging §7](neuron_tools_and_debugging.md)).
- **Ops it can't lower raise an error.** There's no silent CPU fallback.
- **The bf16 SDPA `nan` from the XLA path doesn't reproduce.** SDPA and plain attention both stayed
  finite under `torch.autocast(device_type="neuron", dtype=torch.bfloat16)`.
- **`torch.neuron.synchronize()` blocks** until queued work finishes; use it as the timing fence.

**Run the examples.** On Trn2 with the TorchNeuron venv active, every example's default
`device="auto"` picks TorchNeuron and prints `[device] device=auto -> neuron`. For the NER exemplar,
`python examples/use_cases/biomedical_ner.py` runs eager; add `NER_COMPILE=1` for `torch.compile`, and
use `NER_DEVICE` to force a backend (`neuron`, `xla` or `cpu`). bf16 comes from
`torch.autocast(device_type="neuron")`, and the optimizer step is a plain `optimizer.step()`. Two
examples change a default on TorchNeuron because of a measurement:
- **`cv_utilization_spike` compiles by default.** Its ViT/CNN throughput ratio was 0.80 in eager mode,
  below its 2.0 gate, and 2.33 under `torch.compile`.
- **`antibody_affinity_slm` runs fp32.** Over 5 seeds each, Spearman was 0.354 ± 0.023 with bf16
  autocast and 0.430 ± 0.091 in fp32.

For more than one NeuronCore, native PyTorch DDP works with process-group backend `"neuron"`: `ddp_ner`
reached eval_f1 0.833 at 117 samples/s on a `trn2.3xlarge`
([Advanced Distributed Training Patterns](#advanced-distributed-training-patterns) has the shape of it).

**Measured on the same `trn2.3xlarge`, one logical NeuronCore per run** (Neuron 2.33; NER with 3
epochs, batch 32, seq 64). There are two kinds of number, and they tell different stories:

| Path | eval_f1 (n=4 seeds) | Steady-state samples/s (warm cache) | First cold run: train wall |
|---|---|---|---|
| PyTorch/XLA (`torch-neuronx` 2.9) | 0.853 ± 0.005 | **228.5 ± 1.3** (240.2 alone on the chip) | 889 s |
| TorchNeuron, eager | 0.850 ± 0.005 | 199.5 ± 0.1 (199.3 alone) | 196 s |
| TorchNeuron, `torch.compile(backend="neuron")` | 0.860 (n=1) | 31.0 | ~49 min* |

- **Steady state, warm compile cache:** XLA was about **15–20% faster** than eager TorchNeuron at the
  same accuracy. `torch.compile` was several times *slower* than eager on this model. These are
  post-warmup samples/s with device syncs at both ends of the timing window. Most seeds ran with other
  jobs sharing the chip; the solo runs (in parentheses) show that cost XLA about 5% and didn't affect
  TorchNeuron.
- **First cold run:** XLA spent most of its first run compiling, while eager TorchNeuron starts training
  almost immediately. That cold-start gap is what made an earlier single run look like "TorchNeuron
  4.5× faster". It was compile time, not compute. For XLA, a persistent compile cache (S3) removes it;
  see [best-practices §1](trainium_development_best_practices.md).

\* Measured on a cold cache ([#27](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/27)):
49 min of training wall time against ~13 min warm, 3035 s for the whole run, steady state 31.9
samples/s, eval_f1 0.860.

This is one model. On it, XLA's warm steady-state throughput was about 15–20% higher than the default
path's at the same accuracy, and `torch.compile` didn't pay off. The tutorial defaults to TorchNeuron for
the reasons in the chapter note, not because it was faster here. XLA training still runs on Trn2, but
AWS hasn't supported it since Neuron 2.30, so it gets no fixes. If steady-state throughput is what
matters for your job and you can accept that, measure both, and compare **warm** steady state, not
first runs.

Further reading: [build your first model](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/get-started/quickstart-build-first-model.html)
(eager + `torch.compile`), [troubleshooting](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/troubleshooting.html),
and AWS's [training paths](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/index.html)
page (AWS's own positioning of the two paths).

### Optional: PyTorch/XLA (Trn1, and libraries that need it)

> **Not supported by AWS for training.** AWS
> [no longer supports PyTorch/XLA for training](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-no-support-pytorch-xla-training.html),
> starting with Neuron 2.30. It still works (validated here on Neuron 2.33) but gets no fixes.
> TorchNeuron is Trn2/Trn3 only, so Trn1 has no AWS-supported training path on current Neuron.

PyTorch/XLA (`torch-neuronx` 2.9 on PyTorch 2.9, the last XLA release; the same 2.9.0.2.15 build
from Neuron 2.31.1 through 2.34) runs on every Trainium generation and on Inf2. You need it for:
- **Trn1**, where it's the only PyTorch path;
- the **optimum-neuron** examples (Qwen3 LoRA, the tensor-parallel full fine-tune), which pin their own
  XLA-era stack (`torch-neuronx` 2.8) in a separate venv and don't run in the TorchNeuron venv;
- **Inf2 serving** through `torch_neuronx.trace()` ([§6](#complete-workflow));
- satellite's multi-core **`torchrun`** path, which is XLA-only.

PyTorch/XLA inference ended on Trn2/Trn3 in Neuron 2.34. On Inf2/Trn1 it has been in maintenance
mode (critical fixes only) since 2.31.

**Setup.** Use the PyTorch 2.9 DLAMI's venv (`/opt/aws_neuronx_venv_pytorch_2_9*`; the
multi-framework DLAMI has no XLA venv), or `make install-neuron-xla`. AWS hasn't published a PyTorch
2.9 DLAMI for 2.32 or later: its SSM parameter still resolves to a 20260813 build.
`scripts/ephemeral_instance.py --instance-type trn1.2xlarge` (or `--neuron-stack xla`) picks that
DLAMI and activates the venv. Under `device="auto"` the examples pick XLA when TorchNeuron isn't
available; force it with `device="xla"` (`NER_DEVICE=xla` for the NER exemplar).

**CUDA → PyTorch/XLA:**

| CUDA Concept | PyTorch/XLA Equivalent | Key Differences |
|--------------|-------------------|-----------------|
| `torch.cuda.is_available()` | `torch_xla.core.xla_model.xla_device()` | XLA device abstraction |
| `.cuda()` | `.to(xla_device)` | Explicit device placement |
| CUDA kernels | Neuron Kernel Interface (NKI) | Different syntax |
| cuDNN | Neuron optimized ops | Automatic in most cases |
| Mixed precision (AMP) | Native BF16 support | Built into hardware |
| NCCL | Neuron Collective Comm | Different but similar API |

**Porting existing XLA code to TorchNeuron:**

| PyTorch/XLA | TorchNeuron |
|---|---|
| `import torch_xla.core.xla_model as xm`; `xm.xla_device()` | nothing to import: PyTorch autoloads the backend on `import torch`; use `.to("neuron")` |
| `xm.mark_step()` to compile and run the recorded graph | eager: ops run as you call them. Or `torch.compile(model, backend="neuron")` |
| bf16 via the compiler's auto-cast | `torch.autocast(device_type="neuron")` |
| `xm.optimizer_step(opt)` | the plain `opt.step()` |
| `xm.wait_device_ops()` before stopping a timer | `torch.neuron.synchronize()` |

#### The XLA execution model: trace the whole step, then compile

On PyTorch/XLA the default is *trace-the-whole-graph, then compile it ahead of time*. Your ops
aren't run as you write them — they're *recorded* into a graph, and `xm.mark_step()` is the call that
says "compile and run everything recorded since the last one." The *first* time the compiler sees a
graph it lowers the entire thing to a NEFF before anything executes. That up-front compile is real —
seconds for small models, **many minutes for a heavy graph** (the NER table above: most of XLA's 889 s
first cold run was compiling) — and it's the single biggest "why is my first step taking forever?!"
shock when porting from CUDA to XLA.

The XLA fixes are in
[best-practices §1](trainium_development_best_practices.md#1-the-1-issue-compilation-and-why-iteration-feels-slow):
persist the compile cache (S3), pre-compile with `neuron_parallel_compile` (on a cheap CPU box —
compilation doesn't need a NeuronCore), and keep shapes static so you compile once and reuse.

---

<a id="complete-workflow"></a>

## 6. Complete Trainium → Inferentia Workflow

> **📌 2026 framing: "train on Trainium, serve on Inferentia" is now one option, not the default.**
> AWS has not announced an Inferentia3, and NxD Inference **dropped Inf2/Trn1 support in Neuron
> 2.29** (pin to 2.28 to keep using it on Inf2). AWS now positions **Trainium2 for both training and
> inference**. Inferentia2 is still GA and is a fine, cost-optimized target for **smaller,
> latency-sensitive models**. In **Neuron 2.34 the NxD Inference APIs and PyTorch/XLA inference
> ended on Trn2/Trn3**. For LLMs there, **vLLM Neuron** (0.32.0.1.3.0, on vLLM 0.32.0) went GA in
> 2.34 and is AWS's recommended serving path on Trn2 and Trn3. Its pooling support is `embed` only
> (no `classify` or `token_classify`), so it can't serve this tutorial's BERT token classifier. For
> non-LLM models on Trn2/Trn3, AWS recommends TorchNeuron eager or
> `torch.compile(backend="neuron")`, still public beta. The `torch_neuronx.trace()` flow below is the
> [PyTorch/XLA](#optional-pytorchxla-trn1-and-libraries-that-need-it) inference path, not the
> TorchNeuron default. It still runs on **Inf2/Trn1**, which is where this example serves, but it has
> been in maintenance mode there (critical fixes only) since Neuron 2.31. For Trn2/Trn3, serve the
> same kind of model on TorchNeuron with
> [`serve_ner.py`](../examples/use_cases/serve_ner.md) (eager or `torch.compile`, fixed shapes;
> hardware validation pending,
> [#25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)). See the
> [Inferentia vs Trainium decision guide](../VERSION_MATRIX.md#-when-to-use-inferentia2-vs-trainium2-for-inference).

### End-to-End Example: Climate Model Training and Deployment

This example shows a complete workflow of training a model on Trainium and deploying it on
Inferentia for cost-effective inference. The same pattern works with Trn2 as the inference target.

**Key Features:**
- Training on Trainium2 with automatic cost tracking
- Model compilation for both training and inference
- Deployment on Inferentia2 with Flask API
- Real-time cost monitoring throughout
- 60-70% cost savings vs traditional GPU approaches

See `examples/complete_workflow/` for the full implementation.

**Cost Breakdown:**
- Training Phase: $144 for Llama 2 7B (vs $295 on H100)
- Inference Phase: $0.227/hour (vs $3.06/hour on GPU)
- Total Monthly Savings: $2,000+ for typical research workload

---

<a id="advanced-patterns"></a>

## 7. Advanced Patterns: NKI & Modern Architectures

> **Skip this section on a first read.** It previews advanced topics — custom NKI kernels (with
> SBUF/PSUM and the systolic array, all defined in [novel kernels](novel_kernels_on_trainium.md)) and
> distributed-training concepts (tensor/data parallel, ZeRO/FSDP, covered in
> [the distributed example](../examples/distributed/)). The code blocks here are illustrative; it's
> fine not to follow every term yet.

### Neuron Kernel Interface (NKI) Development

For advanced users who want hardware-level optimization.

> **Note:** The kernel below is **illustrative pseudocode** showing the *shape* of an NKI kernel
> and the NeuronCore memory hierarchy — it will not run verbatim. The real `nki.language` API works
> on tiles with explicit partition/free-axis reductions, masking, and accumulation. Use the
> [official NKI guide and sample kernels](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
> as your starting point for production kernels.
>
> **NKI 0.8.0 (Neuron 2.34) imports.** Neuron 2.34
> [removed the `neuronxcc.nki` namespace](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/announcements/neuron2.x/announce-removal-neuronxcc-nki-2-34.html)
> from `neuronx-cc`, so import the standalone package: `import nki`, `import nki.language as nl`,
> `import nki.isa as nisa`. A kernel written for `neuronxcc.nki` may need more than new imports; see
> AWS's [NKI Kernel Migration Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/migration/index.html).

```python
import nki
import nki.language as nl


@nki.jit
def flash_attention_kernel(q_tensor, k_tensor, v_tensor, scale):
    """Illustrative Flash Attention sketch for Trainium (NOT runnable as-is)"""
    # NeuronCore has 24MB SBUF and 2MB PSUM
    # Tile computations to fit in on-chip memory

    batch, seq_len, d_head = q_tensor.shape
    assert seq_len <= nl.tile_size.pmax  # 128 max

    # Load Q, K, V tiles to SBUF (on-chip memory)
    q_tile = nl.load(q_tensor)
    k_tile = nl.load(k_tensor)
    v_tile = nl.load(v_tensor)

    # Compute attention scores in PSUM buffer
    scores = nl.matmul(q_tile, k_tile.transpose(), dtype=nl.float32)
    scores = nl.multiply(scores, scale)

    # Softmax (custom implementation for NeuronCore)
    scores_max = nl.max(scores, axis=-1, keepdim=True)
    scores_exp = nl.exp(nl.subtract(scores, scores_max))
    scores_sum = nl.sum(scores_exp, axis=-1, keepdim=True)
    # NKI has no float tile divide: multiply by the (approximate) reciprocal
    attn_weights = nl.multiply(scores_exp, nl.reciprocal(scores_sum))

    # Apply attention to values
    output = nl.matmul(attn_weights, v_tile)

    # Store result back to HBM
    output_tensor = nl.ndarray(output.shape, dtype=q_tensor.dtype)
    nl.store(output_tensor, output)

    return output_tensor
```

### Modern RAG Implementation on AWS ML Chips

Complete RAG pipeline optimized for Trainium/Inferentia:

```python
class NeuronRAGPipeline:
    """Complete RAG pipeline optimized for AWS ML chips"""

    def __init__(self, embedding_model_path, llm_model_path):
        # Load embedding model on Inferentia2
        self.embedder = self._load_embedding_model(embedding_model_path)

        # Load LLM on Trainium/Inferentia2
        self.llm = self._load_llm(llm_model_path)

        # Initialize vector store (FAISS on CPU)
        self.index = None
        self.documents = []

    def generate(self, query, max_length=512):
        """Complete RAG pipeline with cost tracking"""

        # Retrieve relevant documents
        docs, scores = self.retrieve(query, k=3)

        # Build context
        context = "\n\n".join(
            [f"Document {i + 1}: {doc}" for i, doc in enumerate(docs)]
        )

        # Create prompt
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""

        # Generate response on Trainium/Inferentia
        response = self.llm.sample(
            prompt, max_length=max_length, top_k=50, top_p=0.95, temperature=0.7
        )

        return {
            "answer": response,
            "sources": docs,
            "scores": scores.tolist(),
            "inference_cost": self._calculate_inference_cost(),
        }
```

> A RAG pipeline example was moved to [`examples/_legacy/rag_pipeline/`](../examples/_legacy/) —
> it relies on a pre-compiled model and legacy `transformers_neuronx` APIs and is **not validated**.
> For a real, runnable starting point, use the [validated NER example](../examples/use_cases/biomedical_ner.py).

### Advanced Distributed Training Patterns

On TorchNeuron, data parallelism is **stock PyTorch DDP** with process-group backend `"neuron"`
(`gloo` and `nccl` fail there), one process per NeuronCore under `torchrun`. The runnable version is
[`examples/distributed/data_parallel_ner.py`](../examples/distributed/data_parallel_ner.py), which
reached eval_f1 0.833 at 117 samples/s on a `trn2.3xlarge` with the replicas in sync. Its shape,
illustrative and trimmed:

```python
# Illustrative: native DDP on TorchNeuron. Launch: torchrun --nproc_per_node=2 train.py
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

local_rank = int(os.environ["LOCAL_RANK"])
dist.init_process_group(backend="neuron")  # the Neuron process-group backend
device = torch.device("neuron", local_rank)  # one NeuronCore per process

model = DDP(model_fn().to(device))  # gradients all-reduce during backward()
opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
# loader: DistributedSampler + drop_last=True -> disjoint shards, fixed shapes
for batch in loader:
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device_type="neuron", dtype=torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    opt.step()  # the plain optimizer step
    opt.zero_grad()
```

One Neuron 2.34 change matters here (the run above was on 2.33): an op that stalls for 600 s now
raises a `RuntimeError`, with the limit set by `TORCH_NEURONX_STALL_TIMEOUT`. Keep it in mind for
multi-rank runs where one rank is still compiling on a cold cache while the others wait.

Tensor parallelism in this repo goes through optimum-neuron, which needs the XLA stack
([`tensor_parallel_full_finetune.py`](../examples/distributed/tensor_parallel_full_finetune.py) and
the [Qwen3 LoRA example](../examples/use_cases/qwen3_lora_finetune.py)).

#### Optional: the PyTorch/XLA version (Trn1, and libraries that need it)

AWS hasn't supported PyTorch/XLA for training since Neuron 2.30: it still works (validated here on
Neuron 2.33) but gets no fixes. The XLA-era sketch below is **illustrative and not validated**: check
each `NEURON_CC_FLAGS` flag against `neuronx-cc --help` on your DLAMI before using it. The validated
XLA DDP path is `DDP_DEVICE=xla` in the same `data_parallel_ner.py` (eval_f1 0.826).

```python
class TrainiumDistributedTrainer:
    """Advanced distributed training utilizing Trainium2 features"""

    @staticmethod
    def train_with_neuron_features(model_fn, dataset, config):
        """Utilize Trainium2-specific optimizations"""

        def _mp_fn(rank, flags):
            # Trainium2 specific features:
            # - 4x sparsity support (16:4)
            # - Stochastic rounding for better accuracy
            # - Dedicated collective engines

            # Enable Trainium2 optimizations
            import os

            os.environ["NEURON_CC_FLAGS"] = " ".join(
                [
                    "--model-type=transformer",
                    "--enable-saturate-infinity",
                    "--enable-stochastic-rounding",  # Trainium2 feature
                    "--enable-sparse-compute",  # 4x sparsity
                    "--collective-engine-mode=dedicated",  # Use dedicated engines
                ]
            )

            device = xm.xla_device()

            # Model with FSDP
            model = model_fn()
            model = FSDP(
                model,
                compute_dtype=torch.bfloat16,
                # Trainium2 optimizations
                forward_prefetch=True,
                backward_prefetch=True,
                sharding_strategy=ShardingStrategy.HYBRID_SHARD,
                use_orig_params=True,
            )
```

---

<a id="compilation"></a>

## 8. Compilation: why your first step takes forever (and how to tame it)

The single biggest surprise for people coming from CUDA is **compilation time**. Whichever PyTorch
path you use, the Neuron compiler (`neuronx-cc`) turns work into a NEFF (Neuron Executable File
Format) binary before it can run. What gets compiled differs:
- **TorchNeuron eager** (the default) compiles **per op and per shape** on first use. The first call
  of a matmul took 55 s on a `trn2.3xlarge`, the repeat 0.0008 s, the same op at a new shape 1.3 s.
- **TorchNeuron + `torch.compile(backend="neuron")`** compiles a **graph** on its first call and
  recompiles when input shapes change.
- **PyTorch/XLA** (optional) compiles each **lazy graph** cut by `xm.mark_step()`, usually a whole
  training step at once.

This is very different from eager CUDA execution, where every op already has a precompiled kernel.

### Why compiles can take *hours*

- **Every distinct shape triggers a compile.** A new input shape, batch size, or sequence length is a
  new set of op compiles in eager mode, a recompile under `torch.compile`, and a new graph under
  PyTorch/XLA. Dynamic shapes (variable sequence lengths, `if`-on-tensor control flow, padding that
  changes per batch) can cause **recompilation on almost every step** — this is the classic "my
  training loop never makes progress" symptom.
- **Large models = large graphs.** Multi-billion-parameter models, big fused attention graphs, and
  aggressive optimization levels expand compiler search/scheduling time substantially. Hours-long
  compiles for large LLMs are not unusual on a first run. Measured here: the NER exemplar under
  `torch.compile` trained for 49 min on a cold cache against ~13 min warm, and the Qwen3-1.7B
  tensor-parallel full fine-tune (XLA, via optimum-neuron) spent ~28 of its 29 min compiling.
- **First-run cost is paid once — if it's cached.** Without caching, you re-pay on every job.

### How to tame it on TorchNeuron

1. **Keep shapes static.** Pad to fixed sequence lengths and use fixed batch sizes (`drop_last=True`)
   so the same ops and graphs are reused. Bucketing (a small set of fixed shapes) beats fully
   dynamic shapes. This matters in eager mode too, because eager compiles per shape. From Neuron
   2.34, `torch.compile` on TorchNeuron requires `dynamic=False`, so every new shape is a recompile
   there.
2. **Watch for recompiles** with `TORCH_LOGS=recompiles` (and `TORCH_LOGS=graph_breaks` under
   `torch.compile`). The XLA log line `Compilation Successfully Completed` never appears on
   TorchNeuron, so don't count on grepping for it.
3. **Choose eager or `torch.compile` by measurement.** On NER, `torch.compile` ran at 31 samples/s
   against 199.5 for eager; on the cv spike, compiling raised the ViT/CNN ratio from 0.80 to 2.33.
   Neither is the right default for every model.
4. **Know which cache TorchNeuron uses.** It isn't `NEURON_COMPILE_CACHE_URL`, which had no effect
   in our Neuron 2.33 test (no NEFFs written there). TorchNeuron's NEFF cache is the local directory
   `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`), and AWS documents no S3 cache for
   it, so compiles don't follow you to a fresh instance the way an S3 cache does on XLA. The
   validation harness's `--cache-url` sets this directory on `--backend neuron` (a local path;
   `s3://` is rejected). Budget the cold compile on each new instance, and discard compile-bound
   steps when you measure. Two Neuron 2.34 fixes help reruns: a compiled graph is no longer slow on
   its first call after a cache hit, and graphs no longer recompile across venvs.

### How to tame it on PyTorch/XLA (optional path)

AWS hasn't supported PyTorch/XLA for training since Neuron 2.30; it still works (validated here on
Neuron 2.33) but gets no fixes.

1. **Use the persistent compile cache.** Point `NEURON_COMPILE_CACHE_URL` at a local dir or an S3
   bucket so compiled NEFFs are reused across runs and across nodes:
   ```bash
   export NEURON_COMPILE_CACHE_URL="s3://my-bucket/neuron-cache"   # or a local path
   ```
   A warm cache turns an hours-long startup into seconds. Share the cache across a cluster. One
   caveat from Trn2: an S3 cache hung a multi-process (`torchrun`) TP=4 optimum-neuron run for 52 min
   on a compile lock, where the local cache worked; see the
   [distributed README](../examples/distributed/README.md).

2. **Pre-compile ahead of the run with `neuron_parallel_compile`.** Instead of compiling lazily
   during the first (very slow) training epoch, do a trial run that *collects* all graphs and
   compiles them in parallel, populating the cache:
   ```bash
   neuron_parallel_compile python train.py     # collects graphs, compiles in parallel → cache
   python train.py                             # real run, now uses the warm cache
   ```
   The first command runs your script with execution stubbed so it only captures graphs.

3. **Keep shapes static**, as on TorchNeuron, so the same graph is reused. Watch for accidental
   recompiles with `NEURON_RT_LOG_LEVEL=INFO` (count `Compilation Successfully Completed` lines) or the
   profiler.

4. **Right-size the optimization level.** The compiler accepts flags via `NEURON_CC_FLAGS`
   (e.g. `--optlevel`/`-O`); lower levels compile faster for debugging, higher levels run faster.
   Iterate at a low level, then compile once at the high level for the production run.

> **Rule of thumb (both paths):** if "training" seems stuck with high host CPU and no step
> progress, you are almost certainly recompiling every step. Fix the shapes first; on XLA, then
> warm the cache.

<a id="simulator"></a>

## 9. The Neuron simulator / NKI simulation: what it can and can't do

You do **not** need a Trainium/Inferentia instance to start developing — especially for custom
**NKI** kernels. NKI provides a **simulation mode** that runs a kernel on CPU using NumPy semantics
so you can develop and validate numerically before paying for hardware.

In NKI 0.8.0 (Neuron 2.34) the entry point is
[`nki.simulate`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.simulate.html):
it wraps a kernel and returns a callable, and outputs come back in the same format as the inputs
(NumPy in, NumPy out). AWS marks it experimental. It replaces `nki.simulate_kernel`, whose doc
page now redirects.

```python
import nki
import numpy as np

# Run an NKI kernel on CPU via simulation (no Trainium required).
# NumPy inputs give NumPy results.
out = nki.simulate(my_kernel)(a_tensor, b_tensor)
np.testing.assert_allclose(out, reference, rtol=1e-2)
```

### What the simulator **can** do
- **Validate numerical correctness** of an NKI kernel against a NumPy/PyTorch reference.
- **Develop without hardware** — iterate on tiling, indexing, and math on a laptop or CI runner.
- **Catch logic bugs early** (wrong reductions, indexing, accumulation) before a real compile.
- **Run in CI** — kernel correctness tests don't need a Neuron instance.

### What the simulator **cannot** do
- **It does not give you real performance numbers.** It models semantics, not the hardware's
  timing, memory bandwidth, or engine scheduling — no throughput/latency you can trust.
- **It is not cycle-accurate** and won't surface real-hardware bottlenecks (SBUF/PSUM pressure,
  DMA stalls, engine occupancy). For those, profile on a real instance with the Neuron profiler.
- **It doesn't replace end-to-end model compilation.** It's for NKI kernels, not a substitute for
  compiling and running your full model on Trainium/Inferentia.
- **Coverage can lag the hardware.** Newer instructions/intrinsics may not be fully modeled.

> **Workflow:** develop and unit-test NKI kernels in simulation (cheap, fast, CI-friendly) → then
> compile and **profile on real hardware** for performance. Simulation answers "is it correct?";
> only hardware answers "is it fast?".

---

## Performance Benchmarks (illustrative)

> ⚠️ The table below contains **illustrative estimates** for planning, not measurements from a
> single controlled run on the current SDK. Times, costs, and quality vary with SDK version, batch
> size, hyperparameters, and region/spot pricing. Reproduce with your own workload before relying
> on any figure.

### Estimated Benchmark Results

| Model | Platform | Time (hours) | Cost ($) | Quality Score |
|-------|----------|--------------|----------|---------------|
| **BERT-Large Fine-tuning** |
| | H100 | 0.6 | 17.70 | F1: 91.3 |
| | Trainium2 | 0.9 | 10.80 | F1: 91.2 |
| | Trainium1 (PyTorch/XLA) | 2.4 | 0.96 | F1: 91.1 |
| **Llama 2 7B Training** |
| | H100 | 10 | 295.00 | PPL: 5.2 |
| | Trainium2 | 12 | 144.00 | PPL: 5.3 |
| **Stable Diffusion XL** |
| | H100 | 36 | 1062.00 | FID: 12.2 |
| | Trainium2 | 42 | 504.00 | FID: 12.3 |

**Key Insights:**
- Trainium2 offers 30-60% cost savings with comparable quality
- Training times are competitive, especially considering cost
- Quality metrics (F1, perplexity, FID) are within acceptable ranges

---

## Getting Started Checklist

Before starting your research on AWS:

- [ ] Set up AWS account with billing alerts (`scripts/setup_budget.py --limit 500 --email you@uni.edu`)
- [ ] Complete IAM setup with minimal permissions
- [ ] Install and configure AWS CLI (v2 — see [local setup guide](local_setup_guide.md))
- [ ] Create S3 bucket for data/models
- [ ] Set up auto-termination scripts (`scripts/ephemeral_instance.py`)
- [ ] Test with the CPU smoke run first (`NER_SMOKE=1 python examples/use_cases/biomedical_ner.py`)
- [ ] Generate a cost report and open the dashboard (`python scripts/cost_monitor.py --json monitoring/cost_report.json`, then `monitoring/cost_monitoring_dashboard.html`)
- [ ] Join Neuron community channels
- [ ] Have emergency shutdown script ready (`scripts/emergency_shutdown.py`)

---

## Conclusion

This tutorial provides everything needed to start using AWS Trainium and Inferentia for academic research while maintaining strict cost control. The combination of advanced optimization techniques, real-world examples, and comprehensive monitoring makes it possible to achieve significant cost savings (30-88%) while maintaining research quality.

**Key Takeaways:**
1. Always use ephemeral resources with auto-termination
2. Start small and scale gradually
3. Monitor costs in real-time
4. Leverage advanced patterns for maximum efficiency
5. Join the community for support

The future of academic ML research is cost-efficient, and AWS ML chips provide the path forward.

---

*Last Updated: December 6, 2026*
*Tutorial Version: 0.1.0 — targets Neuron SDK 2.34.0 (hardware results are from Neuron 2.34 and 2.33): TorchNeuron (`torch-neuronx` 2.14, PyTorch 2.14) by default; PyTorch/XLA (PyTorch 2.9) optional*
