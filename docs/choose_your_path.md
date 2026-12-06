# Choose Your Path: does Trainium fit *your* problem, and where do you start?

> **Assumed knowledge:** you know your own workload (what you train/run and roughly how big). No
> Neuron experience needed.
> **What you'll get:** an honest verdict on whether Trainium suits your problem, and a concrete
> first example to follow.

Most "should I use Trainium?" guides only say "yes, it's cheaper." That's not useful when your
workload is a bad fit — you'll fight the hardware and lose. This guide routes you by **problem
shape**, tells you when the answer is *"use a GPU instead,"* and points you at the right starting
example.

---

## Step 1 — What shape is your workload?

Trainium is a **compiled, bf16-native, static-shape, matmul-optimized** accelerator
(see [best practices](trainium_development_best_practices.md) and
[novel kernels](novel_kernels_on_trainium.md) for *why*). That shape determines fit. In plain terms,
those four adjectives mean:
- **compiled** — your model runs as compiled Neuron binaries, so the first steps pay for compilation
  and later ones are fast. That's unlike eager GPU PyTorch, where each op dispatches to a precompiled
  kernel. When the compile happens depends on the path. On the default **TorchNeuron** path, eager mode
  compiles each op, and each new input shape, the first time it sees it; `torch.compile` compiles a
  whole graph on first call. On the optional **PyTorch/XLA** path, the whole recorded graph is compiled
  ahead of time, before it runs;
- **bf16-native** — the math runs in 16-bit `bfloat16` (with FP32 accumulation), not fp32;
- **static-shape** — tensor shapes must be fixed; a *new* shape triggers a fresh (slow) compile, on
  either path;
- **matmul-optimized** — built around large matrix multiplies (the systolic array below).

> **Two terms used below, in plain language:**
> - **128×128 systolic array** — Trainium's matmul engine is a fixed 128×128 grid of multiply-add
>   units. It's happiest multiplying large matrices that fill all 128 rows/columns; a model whose
>   matrices are much smaller than 128 leaves most of the grid idle (low utilization), even though it
>   still runs correctly.
> - **MFU (Model FLOPs Utilization)** — the fraction of the chip's *peak* matmul throughput your
>   model actually achieves (achieved FLOP/s ÷ hardware peak). High MFU = you're feeding the array
>   work in the shape it wants; low MFU = the hardware is mostly waiting. It's the number that tells
>   you "is this slow because the chip is slow, or because my model under-fills it?"

| Your workload is mostly… | Fit | Why |
|---|---|---|
| **Transformer training / fine-tuning** (LLM, BERT-family, ViT) | ✅ Strong | Dense matmul + attention; static shapes; the mainstream Neuron path. |
| **Large-batch / high-throughput inference** | ✅ Strong | Throughput-oriented. For LLMs, vLLM Neuron (GA in Neuron 2.34) is AWS's recommended path on Trn2/Trn3; it can't serve classifiers (pooling is `embed` only), so other models go through TorchNeuron. The NxD Inference APIs and PyTorch/XLA inference ended on Trn2/Trn3 in 2.34. |
| **CNN / dense vision** training | ✅ Runs / 🟡 utilization | It runs cleanly (static shapes, bf16), but a *small* CNN under-fills the 128×128 array. We [measured a ViT's TFLOP/s against a CNN's](../examples/use_cases/cv_utilization_spike.md): 4.6× on `trn1.2xlarge` (PyTorch/XLA), and 2.33× on `trn2.3xlarge` with TorchNeuron `torch.compile`. Eager TorchNeuron gave 0.80×, so measure utilization on compiled code. Wider/ViT-shaped vision uses the chip far better. |
| **Classic dense ML** (MLPs, matrix factorization, big linear algebra) | ✅ Good | Matmul-heavy, regular. |
| **Scientific compute that's matmul/FFT-heavy with regular tiling** | 🟡 Promising | Possible via NKI; see the novel-kernels chapter — but expect real kernel work. |
| **Heavy dynamic shapes** (wildly varying seq lengths, ragged batches) | 🟡 Caution | Each new shape recompiles. Workable with bucketing/padding, but it's effort. |
| **Data-dependent control flow / pointer-chasing / graph traversal** | 🔴 Poor | The compiled, tiled model dislikes irregular branching and random access. |
| **Tiny models / tiny data, latency-trivial** | 🔴 Overkill | Compile overhead and instance cost aren't worth it; use CPU/GPU. |
| **Single-GPU-fits, you need it *today*, one-off** | ⚪ Maybe not | If a GPU already works and the run is short, the porting effort may not pay back. |

If you're in a 🔴 row, **stop here** — use a GPU. Being honest about this is the whole point.

---

## Step 2 — The five questions that decide it

Score your workload. The more "yes", the better the fit (details + the *why* in
[novel kernels: does your problem map?](novel_kernels_on_trainium.md#does-your-problem-map)):

1. **Matmul-dominated?** Is most of the FLOPs in dense matrix multiply / attention / convolution?
2. **Static shapes?** Are tensor shapes fixed (or a small bucketed set) across steps?
3. **Regular data access?** Bulk, predictable reads — not random scatter/gather or pointer chasing?
4. **bf16-tolerant?** Can the math live in bf16 (with fp32 accumulation) without falling apart?
5. **Reused enough to amortize compilation?** You'll run it many times (training loop, served model)
   — not a single 30-second job?

- **4–5 yes →** strong fit. Proceed.
- **2–3 yes →** workable with effort (bucketing, NKI, precision care). Read best-practices first.
- **0–1 yes →** likely the wrong tool. Use a GPU and move on.

---

## Step 3 — Pick your starting point

| If you're doing… | Start with | Then |
|---|---|---|
| **Any first run / NLP fine-tune** | [Biomedical NER](../examples/use_cases/biomedical_ner.py) (validated) | best-practices → tools & debugging |
| **An LLM fine-tune (LoRA*)** | [Qwen3 LoRA fine-tune](../examples/use_cases/qwen3_lora_finetune.py) (optimum-neuron; PyTorch/XLA only, which AWS no longer supports for training) | best-practices + sizing for your instance |
| **Train then serve** | [Trainium → Inferentia pipeline](../examples/complete_workflow/) (illustrative template; PyTorch/XLA, for Inf2 serving: AWS no longer supports XLA training, and XLA inference on Inf2 is in maintenance mode) | [Inferentia vs Trn2 decision guide](../VERSION_MATRIX.md#-when-to-use-inferentia2-vs-trainium2-for-inference) |
| **Satellite / image classification (CNN)** | [Satellite land-cover](../examples/use_cases/satellite_landcover.py) | keep tiles fixed-size → then the [utilization spike](../examples/use_cases/cv_utilization_spike.py) |
| **"Is my model the *shape* the hardware wants?"** | [CV utilization spike](../examples/use_cases/cv_utilization_spike.py) (measures achieved TFLOP/s) | profiler MFU in [tools & debugging](neuron_tools_and_debugging.md) |
| **Quant finance / time series** | a *sequence model* over your series — adapt the [NER example](../examples/use_cases/biomedical_ner.py) (swap dataset + head) | static-shape + bf16 review (Monte-Carlo / tick-event sims stay on CPU — see domain notes below) |
| **A custom kernel / new operator** | [Novel kernels on Trainium](novel_kernels_on_trainium.md) | NKI simulation → hardware |
| **Multi-NeuronCore / bigger models** | [Distributed training](../examples/distributed/) (torchrun: data-parallel, native DDP on TorchNeuron; tensor-parallel, PyTorch/XLA only, which AWS no longer supports for training) | the [tensor-parallel full fine-tune](../examples/distributed/tensor_parallel_full_finetune.py) (why full FT needs more than 2 cores) → [Qwen3 LoRA](../examples/use_cases/qwen3_lora_finetune.py) |
| **"It's slow / it `nan`s / it won't compile"** | [Neuron tools & debugging](neuron_tools_and_debugging.md) | the symptom→tool table |
| **Using Claude Code / Kiro; want an AI accelerator** | [Agentic Neuron development side-quest](agentic_development_sidequest.md) | AWS's official NKI / autoport / profiling agents |

\* **LoRA** = Low-Rank Adaptation: instead of updating all of a large model's weights, you train a
few small added matrices — far cheaper, and the standard way to fine-tune an LLM on one instance.

---

## Step 4 — Domain notes (honest fit by field)

- **NLP / LLMs** — the strongest, best-trodden fit. Start at the NER example; scale to LoRA.
- **Genomics / bioinformatics** — *sequence-model* tasks (NER over literature, protein/DNA
  transformers) fit well; *alignment/assembly/variant-calling* algorithms (pointer-heavy, irregular)
  generally do **not** — keep those on CPU and use Trainium only for the ML stages.
- **Climate / geospatial** — gridded tensor models (CNN/transformer over fixed grids) fit; irregular
  mesh / adaptive-resolution solvers map poorly without serious kernel work.
- **Quant finance** — Monte Carlo and dense linear algebra fit; tick-by-tick event simulation does not.
- **Physics / chemistry** — dense methods (DFT-style matmul, MP2-type contractions) are promising via
  NKI; irregular n-body / sparse solvers are hard.
- **Computer vision** — fixed-size image pipelines fit; variable-resolution / heavy dynamic
  preprocessing needs bucketing.

> When a domain says "poor fit," that's not a failure of the tutorial — it's the honest answer.
> Trainium is a specialized tool, not a universal GPU replacement.

---

## Still unsure?

Run the cheapest possible probe: take the [NER example](../examples/use_cases/biomedical_ner.py),
swap in a small slice of *your* data and *your* model, and run the CPU smoke path
(`NER_SMOKE=1 …`). If it adapts cleanly with static shapes, you're likely a good fit — validate on
real hardware next. Start on `trn2.3xlarge` in an EC2 Capacity Block (the default TorchNeuron path), or
on `trn1.2xlarge` on spot, the cheaper PyTorch/XLA option; see [Using Trn2](quick-start.md#using-trn2).
AWS no longer supports PyTorch/XLA for training (since Neuron 2.30), so Trn1 has no AWS-supported
training path on current Neuron: it still works, but gets no fixes.
If you find yourself fighting dynamic shapes or control flow at every turn, that's your answer too.

---

> **Where this fits:** you're at the **start**. Next: run the
> [NER example](../examples/use_cases/biomedical_ner.py), then read
> [Trainium development best practices](trainium_development_best_practices.md) before you scale.
> Hit a problem → [Neuron tools & debugging](neuron_tools_and_debugging.md). Need a custom op →
> [novel kernels](novel_kernels_on_trainium.md).
