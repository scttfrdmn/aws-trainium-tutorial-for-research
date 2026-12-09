# Trainium Development Best Practices

> **The one mindset that matters: build models in the form the hardware *wants*.**
>
> The most common way people fail on Trainium is assuming they're smarter than the hardware —
> taking a model shaped for GPU eager execution, throwing it at Trainium, and then fighting the
> compiler when it misbehaves. **The hardware is the hardware.** It is an ahead-of-time-compiled,
> bf16-native, static-shape accelerator. Work *with* those properties and it flies; work against
> them and you'll spend your day waiting on recompiles and chasing `nan`s. Every practice in this
> chapter is a specific instance of "fit the hardware's grain instead of forcing your habits onto
> it."

> **Field notes, not folklore.** Most of this was learned building the
> [biomedical NER example](../examples/use_cases/biomedical_ner.py) on a real `trn1.2xlarge` under
> PyTorch/XLA, then rechecked on a `trn2.3xlarge` under TorchNeuron. Where we say "we saw X," it
> literally happened during validation — including the mistakes — and we say which backend it was
> on. Official AWS Neuron, PyTorch-XLA and PyTorch docs are linked throughout.

This tutorial's default PyTorch path is **TorchNeuron** (`torch-neuronx` 2.13 / 2.14, Trn2/Trn3;
still an AWS public beta in Neuron SDK 2.34): Trainium is an ordinary `"neuron"` device, ops run
eagerly, and `torch.compile(backend="neuron")` is optional. **PyTorch/XLA** (`torch-neuronx` 2.9) is
optional: it's the only path on Trn1, and some libraries still need it (see the
[CUDA→Neuron chapter](main_tutorial_doc.md#cuda-migration)). AWS hasn't supported it for training
since Neuron 2.30. Either way, the Neuron compiler
(`neuronx-cc`) compiles your work **ahead of time** into a hardware binary before it executes: per op
and per shape in TorchNeuron's eager mode, per graph under `torch.compile` or XLA. The hardware is
**bf16-native** and wants **static shapes**. This is fundamentally different from eager CUDA, and
almost every Trainium surprise traces back to ignoring one of those three properties (AOT, bf16,
static). Rules that only apply to XLA sit under **"Optional: PyTorch/XLA"** labels.

<a id="what-changed-in-neuron-234"></a>

> **What changed in Neuron 2.34 (TorchNeuron 2.14.3.1).** This chapter's TorchNeuron measurements
> are from Neuron 2.33 and haven't been rerun on 2.34 yet. AWS's 2.34 release changes several
> things they touch:
> - **Dynamic NKI kernels are on by default** for eager scatter/gather/indexing,
>   `AdamW(fused=True)` and `torch._grouped_mm`. `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`
>   restores the 2.33 behavior, which is how to A/B the two.
> - **A stalled op now times out.** An op stalled for 600 s raises a `RuntimeError` (the limit is
>   `TORCH_NEURONX_STALL_TIMEOUT`). Watch for it in multi-rank runs where one rank is still
>   compiling.
> - **Random streams changed** (for the default seed and for seeds ≥ 2^24), so seeded results
>   aren't bit-comparable with 2.33.
> - **`torch.compile` requires `dynamic=False`.** Each new shape is a recompile, so pad or bucket
>   (§1a). `fullgraph=True` can now raise `Unsupported` in cases where its results differed from
>   eager.
> - **Compiled graphs** are no longer slow on the first call after a cache hit, and don't recompile
>   across venvs. The NEFF cache is the local `TORCH_NEURONX_NEFF_CACHE_DIR` (§1b).
> - **Precision:** bf16 `layer_norm` and reductions now accumulate in fp32 (§4). A compiler note:
>   an fp32 matmul can run at bf16 precision when one of its inputs is cast from bf16 inside the
>   graph.

## A cautionary tale: the day we tried to outsmart the hardware

This happened on PyTorch/XLA on a `trn1.2xlarge`. Our first NER exemplar was a stock Hugging Face
`bert-base-cased` training loop — the exact code you'd run on a GPU. On Trainium it produced **`nan`
loss from step 0**, before a single weight update. The instinct is to "fix" it with training tricks
(lower LR, warmup, gradient clipping). We tried. **None of it worked**, because none of it addressed
the cause.

What the hardware was telling us:
- The **same model and data on CPU in fp32 gave a clean loss of 1.21.** So the model wasn't wrong.
- On Trainium the failure was in the **forward pass, in bf16**, in Hugging Face's default **SDPA**
  attention — the canonical "ported GPU model meets bf16" trap (§4 has what we measured).
- The tempting "fix" — `NEURON_CC_FLAGS=--auto-cast=none` to force fp32 — is *defeating the entire
  point of the chip.* It's the smartest-guy-in-the-room move, and it's wrong: you bought a
  bf16-native accelerator and then turned bf16 off.

The right lesson isn't a flag. It's: **choose and build models that are bf16-stable and
static-shaped by design** — the form the hardware wants — instead of porting a GPU model and
patching symptoms. (The example carries both paths: the degenerate "fight the hardware" version,
clearly labeled, and the native version, so you can see the contrast.)

That particular `nan` doesn't reproduce on TorchNeuron, but the lesson carries over: diagnose
against a CPU/fp32 reference, and decide precision by measurement, not by reflex (§4).

This is the whole chapter in one story. The rest is the specifics.

---

## 1. The #1 issue: compilation, and why iteration feels slow

**First, the execution model.** On TorchNeuron, ops run **eagerly**, as you call them, like PyTorch
on a GPU. There's no lazy graph and no `mark_step`. Graphs only exist where you wrap code in
`torch.compile(backend="neuron")`. But eager isn't free: measured on a `trn2.3xlarge` (TorchNeuron
2.14.3, Neuron 2.33) with `python -m validation.torchneuron_facts`, eager mode **compiles per op and
per shape**. The first call of a matmul took 55 s, the repeat 0.0008 s, and the same op at a new shape
1.3 s. Under `torch.compile`, a "new graph per new shape" is a **recompile**
(`TORCH_LOGS=recompiles`), and a data-dependent op splits the graph with a **graph break**
(`TORCH_LOGS=graph_breaks`, `torch._dynamo.explain`).

> **Optional: PyTorch/XLA (Trn1, and libraries that need it).** AWS hasn't supported PyTorch/XLA
> for training since Neuron 2.30: it still works (validated here on Neuron 2.33) but gets no fixes, and
> Trn1 has no AWS-supported training path on current Neuron. PyTorch/XLA does **not** run your ops
> the moment you write them. It *records* them lazily into a graph, and nothing actually executes
> until something forces it — that something is `xm.mark_step()` (or reading a tensor's value).
> `mark_step()` means "compile and run everything I've recorded since the last one." This is why the
> XLA terms below (`mark_step`, "the graph") keep appearing: on XLA you're really programming a graph
> that gets compiled, not eager ops.

Something is compiled **every time the compiler sees a shape (or computation) it hasn't seen
before**: a new op/shape pair in eager mode, a new graph under `torch.compile` or XLA. Compilation is
expensive — seconds to *minutes* per graph for big models. If your program keeps presenting new
shapes, you recompile constantly and never make progress.

### The degenerate path (we triggered this for real)

Our first NER training run on `trn1.2xlarge` (PyTorch/XLA) looked reasonable but behaved terribly:

- **7+ separate compilations in a single short run**, because the last batch of each epoch had a
  different batch size (5433 samples ÷ 16 ≠ integer → a ragged final batch → a *new shape* → a new
  graph).
- It also printed `loss.item()` **every step**, forcing a host↔device sync each iteration and
  stalling the pipeline.
- Net result: ~30+ minutes mostly spent compiling, plus `avg_loss=nan` (see §4).

That run is preserved as a teaching artifact. You can reproduce it with `shape_mode="ragged"` in the
example and watch the recompiles pile up. A ragged batch is a new shape on any backend, so the same
mistake costs compiles on TorchNeuron too.

### The fixes (in priority order)

**a) Make shapes static.** This is the single highest-leverage fix, on both backends.
- Pad sequences to a fixed `max_length` (we pad to 128).
- Use `drop_last=True` in your `DataLoader` so the final short batch never creates a new shape.
- For genuinely variable-length data, **bucket** into a small set of fixed lengths, or pad to a
  fixed max — trading a little memory for *vastly* fewer compiles.
- Avoid data-dependent control flow (`if tensor.sum() > k:`); it changes the graph (on XLA) or
  breaks it (under `torch.compile`).
  Source: [PyTorch/XLA — source of recompilation](https://docs.pytorch.org/xla/master/notes/source_of_recompilation.html).

**b) Persist the compile cache** so you only pay compilation *once*, ever.

On **TorchNeuron**, the measured answer (Neuron 2.33) is that `NEURON_COMPILE_CACHE_URL` had **no
effect**: no NEFFs were written there. That's expected, because TorchNeuron doesn't read it. Its
NEFF cache is a local directory, `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`), and
AWS documents no S3 cache for it. So the S3 recipe below doesn't carry TorchNeuron compiles to a
fresh instance; budget a cold compile on each new box. Warm re-runs do get faster: the NER exemplar
under `torch.compile` trained for 49 min on a cold cache against ~13 min warm. The validation
harness's `--cache-url` sets `TORCH_NEURONX_NEFF_CACHE_DIR` on `--backend neuron` (a local path;
`s3://` is rejected) and `NEURON_COMPILE_CACHE_URL` on `--backend xla`.

> **Optional: PyTorch/XLA — persist the cache, and in the cloud point it at S3.**
> ```bash
> export NEURON_COMPILE_CACHE_URL=/home/ubuntu/neuron_cache   # local dir (survives only on THIS box)
> ```
> A warm cache turned our repeated runs from minutes-of-compiling into seconds.
>
> **In the cloud, point the cache at S3 — not local disk.** This is the single biggest iteration-speed
> win for cloud Trainium on XLA, and it's easy to miss. Every time you provision a fresh `trn1`/`trn2`
> instance you get an *empty* local cache, so a local `NEURON_COMPILE_CACHE_URL` recompiles from
> scratch on every new box — exactly the tax you're trying to avoid. An **S3** cache URL persists
> across instance churn and is shared by every node:
> ```bash
> export NEURON_COMPILE_CACHE_URL=s3://my-bucket/neuron-cache   # survives reprovision; shared cluster-wide
> ```
> The Neuron runtime keys cache entries on a hash of the graph + compiler version + flags, so a hit is
> only reused when it's genuinely the same compile — safe to share broadly. **Measured cost of *not*
> doing this:** our CV utilization spike spent ~**10 min** compiling on a cold box (CNN ~5 min, ViT
> ~2 min) and seconds actually running; a warm S3 cache drops that startup to the S3 fetch (seconds).
> Pin the compiler so the cache key is stable across instances:
> ```bash
> export NEURON_CC_FLAGS="--model-type transformer"   # keep flags identical run-to-run, or you miss the cache
> pip show neuronx-cc | grep Version                   # cache is keyed on this; a version bump = cold cache
> ```
> Caveat: changing *any* of {graph shape, compiler version, `NEURON_CC_FLAGS`} produces a new key and a
> fresh compile — that's correct (the old artifact wouldn't be valid), just budget for it after an SDK
> upgrade. Give the bucket lifecycle rules / the instance role `s3:GetObject`+`PutObject` on the prefix.
> One more, from Trn2: for a multi-process `torchrun` job, an S3 cache hung a TP=4 optimum-neuron run
> for 52 min on a compile lock while the local cache worked; see the
> [distributed README](../examples/distributed/README.md).

**c) Pre-compile instead of compiling lazily during training** (PyTorch/XLA only:
`neuron_parallel_compile` collects XLA graphs, and this tutorial hasn't tested a TorchNeuron
equivalent):

> **Optional: PyTorch/XLA — `neuron_parallel_compile`.**
> ```bash
> neuron_parallel_compile python train.py   # trace + compile ALL graphs up front, in parallel
> python train.py                           # real run hits a warm cache
> ```
> `neuron_parallel_compile` runs your script with execution stubbed, collects every graph, and
> compiles them in parallel — so epoch 1 isn't where you discover a 20-minute compile.
>
> **Compilation is a CPU job — it does NOT need a NeuronCore.** `neuronx-cc` lowers HLO → NEFF
> entirely on the host CPU; the accelerator sits idle during compile. Two consequences worth
> internalizing:
> - **Don't reach for a bigger Trainium instance just to compile faster.** A `trn1.32xlarge` compiles
>   quicker than a `trn1.2xlarge` only because it has more *vCPUs* — you'd be renting 16 Trainium chips
>   to do a CPU job. That's wasteful and pushes the tutorial off the cheap single-device box.
> - **Compile on a cheap CPU instance, then run warm on Trainium.** The supported pattern: run
>   `neuron_parallel_compile` on a compute-optimized box (e.g. a `c7g`/`c6i` with many vCPUs), point
>   `NEURON_COMPILE_CACHE_URL` at S3, and let the `trn1.2xlarge` *consume* the warm cache. This
>   decouples compile horsepower from accelerator cost and keeps your actual Trainium time spent on
>   training, not compiling. If a model is so compile-heavy that even this is painful, that's a signal
>   to reshape it toward the form the array wants (see §1's "build in the form the hardware wants").

**d) On TorchNeuron, choose eager or `torch.compile` by measurement.** Compiling isn't automatically
faster. On NER, `torch.compile` ran at 31 samples/s against 199.5 for eager at warm steady state; on
the cv utilization spike, compiling raised the ViT/CNN ratio from 0.80 to 2.33, so that example
compiles by default. Measure your own model both ways.

**Expect a slow first step (or first few), then a cliff.** Because compilation happens the first time
each shape is seen, the opening steps are dominated by the *compiler*, not compute. On NER, XLA's
first cold run spent most of its 889 s of training compiling, while eager TorchNeuron started
training almost immediately (196 s of training); at warm steady state the order flipped (XLA 228.5 vs
eager 199.5 samples/s). When you benchmark, **always discard the compile-bound warmup steps** and
measure steady state.

> **Optional: PyTorch/XLA — the first-step cliff, measured.** On a cold trn1.32xlarge (Qwen3-8B LoRA,
> 32 cores):
>
> | Step | Per-step time | |
> |---|---:|---|
> | 1 | ~119 s | compiling |
> | 2–3 | ~200 s | compiling new shapes |
> | **4+** | **~5 s** | **warm — steady state** |
>
> That's a **~20-40× drop** once graphs are cached. So don't read a crawling first step as "Trainium
> is slow" — it's the one-time compile, and with a **persistent (S3) cache** a *re-run* skips it
> entirely (the same job, cache warm, hit ~5 s/step almost immediately with no multi-minute compiles).

### Clever ways to keep compiles small and fast

This is the heart of "big unrolls vs. small pieces":

- **Don't unroll loops into the graph.** A Python `for t in range(seq_len): step(t)` that builds one
  giant graph compiles slowly and can blow up compiler memory. Prefer a single batched/vectorized op,
  or a bounded loop with a *fixed* trip count so the graph is small and reused.
- **Keep train vs. eval shapes consistent.** Different batch sizes for training and eval are two
  graph families. We use `drop_last` on both so each compiles once.
- **Gradient accumulation** lets you keep a small fixed micro-batch shape (cheap to compile) while
  reaching a large effective batch — instead of one huge batch that compiles slowly.
- **Warm up tiny.** When iterating on code, run 1 epoch on a few hundred samples with the same
  shapes as the full run, so the full run can reuse those compiles. (On XLA, use a *persistent
  cache* so they also survive a new instance.)

> **Optional: PyTorch/XLA — cut the graph at natural seams with `xm.mark_step()`.** Each
> `mark_step()` ends the current graph and executes it. One `mark_step` per training step gives the
> compiler many *small, identical* graphs (compile once, reuse) instead of one enormous one. Too few
> mark_steps → giant graphs, slow compiles, high memory; too many → execution overhead. One per step
> is the default sweet spot.

---

## 2. Never sync the device every step

Calling `.item()`, `.cpu()`, `print(loss)`, or `loss.cpu().numpy()` **inside** the training loop
forces the device to finish its queued work and hand a value back to Python — destroying the overlap
between the host preparing the next step and the device executing the current one. This holds on both
backends: TorchNeuron queues work asynchronously too (that's why timing needs a sync; §6).

**Anti-pattern (what we did first):**
```python
for batch in loader:
    ...
    running += loss.item()  # ❌ host sync EVERY step
```

**Better — accumulate on device, fetch once:**
```python
running = torch.zeros((), device=device)
for batch in loader:
    ...
    running += loss.detach()  # ✅ stays on device
avg = (running / n).item()  # ✅ one sync per epoch
```

> **Optional: PyTorch/XLA.** For periodic logging without a hard sync, use
> [`xm.add_step_closure`](https://docs.pytorch.org/xla/master/learn/pytorch-on-xla-devices.html).

---

## 3. The recommended single-device training skeleton

On TorchNeuron (the default path), this is ordinary PyTorch with a `"neuron"` device. It mirrors the
TorchNeuron path of the [NER example](../examples/use_cases/biomedical_ner.py):

```python
import torch  # autoloads TorchNeuron on Trn2/Trn3

device = torch.device("neuron")
model = Model().to(device)
# Optional: model = torch.compile(model, backend="neuron")  # measure first; see §1d
opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
# drop_last=True keeps every batch the same shape (§1a)
loader = torch.utils.data.DataLoader(ds, batch_size=16, drop_last=True)

for epoch in range(epochs):
    model.train()
    running = torch.zeros((), device=device)  # on-device accumulator (§2)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad()
        with torch.autocast(device_type="neuron", dtype=torch.bfloat16):  # bf16; see §4
            out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # see §4
        opt.step()  # the plain optimizer step
        running += out.loss.detach()
    torch.neuron.synchronize()  # the timing fence, if you're timing the epoch (§6)
    mean = (running / len(loader)).item()  # one host sync per epoch
    print(f"epoch {epoch}: mean loss {mean:.4f}")
```
Source: AWS's [build your first model](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/get-started/quickstart-build-first-model.html)
(TorchNeuron eager + `torch.compile`).

### Optional: the PyTorch/XLA skeleton (Trn1, and libraries that need it)

AWS hasn't supported PyTorch/XLA for training since Neuron 2.30. This skeleton still works (the XLA
path is validated here on Neuron 2.33), but it gets no fixes.

```python
import torch
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl

device = xm.xla_device()
model = Model().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5)

# MpDeviceLoader overlaps host->device copy with compute and issues mark_step per batch.
loader = pl.MpDeviceLoader(
    torch.utils.data.DataLoader(ds, batch_size=16, drop_last=True), device
)

for epoch in range(epochs):
    model.train()
    for batch in loader:  # tensors already on device
        opt.zero_grad()
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # see §4
        xm.optimizer_step(opt)  # applies grads
        xm.mark_step()  # end + execute this step's graph
```
Source: [PyTorch on XLA devices](https://docs.pytorch.org/xla/master/learn/pytorch-on-xla-devices.html).

---

## 4. BF16 is the target, not a hazard — design for it

BF16 is what the hardware is fast at. How you get it depends on the path: on **TorchNeuron** you opt
in with `torch.autocast(device_type="neuron", dtype=torch.bfloat16)`; on **PyTorch/XLA**, `neuronx-cc`
casts matmuls to BF16 by default. BF16 has the same exponent range as fp32 but far fewer mantissa
bits. The mistake is treating bf16 as a problem to be worked around; the right move is to **build
models that are numerically happy in bf16.**

**Important reassurance:** the matmul *inputs* are bf16, but the systolic array **accumulates the
running sum in FP32** (in a dedicated FP32 register bank). So you keep fp32-range dynamics on the
accumulation — the precision risk is in *representing* individual values, not in summing them.
That's why bf16 on Trainium is far less lossy than "everything is 16-bit" would suggest, and why
the fix below is never "turn bf16 off" by reflex.

### On TorchNeuron: check accuracy with autocast on and off

- **The XLA SDPA `nan` below doesn't reproduce.** Measured on a `trn2.3xlarge` (TorchNeuron 2.14.3,
  Neuron 2.33): SDPA and plain attention both stay finite under
  `torch.autocast(device_type="neuron", dtype=torch.bfloat16)`. The examples still default to
  `attn_implementation="eager"`, which is right on both backends.
- **bf16 can still cost accuracy without any `nan`.** On the antibody example, bf16 autocast gave a
  5-seed Spearman of **0.354 ± 0.023**, against **0.430 ± 0.091** in fp32, so
  `antibody_affinity_slm` runs fp32 on TorchNeuron. The other examples keep bf16. That's a measured
  accuracy trade on one small model, decided by comparing both, not a flag reached for to hide a
  symptom. It was measured on Neuron 2.33. Neuron 2.34 makes bf16 `layer_norm` and reductions
  accumulate in fp32, so the comparison is worth repeating after an upgrade.

### Optional: PyTorch/XLA — the bf16 SDPA `nan` lesson

**What actually bites you (and what doesn't):**
- ❌ **Wrong diagnosis (ours, at first):** "loss is `nan`, so training is diverging — add LR warmup
  and gradient clipping." We added both. **It didn't help**, because the `nan` appeared at *step 0,
  in the forward pass*, before any gradient step. Warmup/clipping treat training dynamics; this
  wasn't a training-dynamics problem.
- ✅ **Right diagnosis:** it's the **attention implementation in the forward pass**, not training
  dynamics. Hugging Face Transformers v5 defaults to **SDPA** (the fused
  `scaled_dot_product_attention` kernel). On the Neuron bf16 compile path that produced `nan` at step 0,
  while the same model on CPU/fp32 gave a normal loss (~1.21). We didn't pin down the exact numerical
  mechanism inside the compiled SDPA graph; what we measured is which implementation works.
- ✅ **Right fix:** `attn_implementation="eager"` (plain matmul + softmax). That gave a stable loss of
  **1.13 on Trainium with bf16 still on**. It's the default in the
  [NER example](../examples/use_cases/biomedical_ner.py), and
  [the debugging walkthrough](../examples/debugging/diagnose_common_failures.py) reproduces both outcomes.
  **Don't reach for `--auto-cast=none`.** Forcing fp32 "fixes" the symptom by switching off the
  accelerator's whole reason for existing.

**Still good practice once the model is bf16-sane (both paths):** LR warmup and gradient clipping
help *training stability* generally, and **stochastic rounding** improves bf16 accuracy. They're just
not a cure for a forward-pass overflow — fix the model's form first.

See the [Neuron compiler data-types guidance](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/index.html).

---

## 5. Pitfalls checklist

| Pitfall | What we observed / it causes | Fix | Path |
|--------|------------------------------|-----|------|
| Ragged final batch | 7+ recompiles in one run | `drop_last=True`, fixed `max_length` | both |
| `.item()`/print every step | host sync, stalled device | accumulate on device; fetch per epoch | both |
| Timing without sync | you measure queueing (a 4096 matmul "took" 0.1 ms, not ~4 ms) | warm-up run + `torch.neuron.synchronize()` before stopping the clock | TorchNeuron |
| Assuming `torch.compile` is faster | NER: 31 samples/s compiled vs 199.5 eager | measure both; compile where it wins (cv spike: 0.80 → 2.33) | TorchNeuron |
| Assuming bf16 autocast is free | antibody Spearman 0.354 bf16 vs 0.430 fp32 | compare against fp32; keep bf16 unless fp32 measurably wins | TorchNeuron |
| Expecting `NEURON_COMPILE_CACHE_URL` to help | no files written (TorchNeuron's cache is the local `TORCH_NEURONX_NEFF_CACHE_DIR`) | budget a cold compile per new instance | TorchNeuron |
| Op with no device lowering | an error (no silent CPU fallback) | rewrite to a lowered op ([tools §8](neuron_tools_and_debugging.md)) | TorchNeuron |
| Ported GPU model `nan` in bf16 | `nan` at step 0 in HF's default SDPA attention | `attn_implementation="eager"` — **not** `--auto-cast=none` | XLA |
| "Fix" bf16 by forcing fp32 | throws away the accelerator's speed | redesign the model for bf16; keep auto-cast on | XLA |
| Cold compile cache | minutes of compiling every run | `NEURON_COMPILE_CACHE_URL` (+ S3 to share) | XLA |
| Lazy first-epoch compile | epoch 1 mysteriously takes forever | `neuron_parallel_compile` up front | XLA |
| Giant unrolled graph | slow compile, high memory | vectorize; grad-accum; smaller graphs via `mark_step` on XLA | both |
| Plain DataLoader | no data/compute overlap | `pl.MpDeviceLoader` | XLA |
| Timing without sync | you measure tracing, not compute | warm-up run + `xm.wait_device_ops()` before timing | XLA |

---

## 6. How to debug compilation

On **TorchNeuron**, recompiles are tracked the stock `torch.compile` way:
```bash
TORCH_LOGS=recompiles python train.py      # log every recompile and the guard that triggered it
TORCH_LOGS=graph_breaks python train.py    # log where Dynamo split the graph
```
In code, `torch._dynamo.utils.counters["stats"]["unique_graphs"]` counts compiled graphs. If that
count keeps climbing in a fixed-shape loop, you have a shape-stability problem — go back to §1. The
XLA log line `Compilation Successfully Completed` **never appears** under TorchNeuron, so the `grep`
count below doesn't apply there.

Timing works differently too. `torch.neuron.synchronize()` (or `torch.accelerator.synchronize()`)
blocks until queued work finishes; without one, a 4096 matmul "took" 0.1 ms instead of about 4 ms.
(Measured on a `trn2.3xlarge` (TorchNeuron 2.14.3, Neuron 2.33) with
`python -m validation.torchneuron_facts`.)

You can see the same lesson on a laptop. `python examples/debugging/diagnose_common_failures.py
--only recompile` runs `torch.compile(backend="eager")` on CPU and counts graphs: fixed shapes give 1,
ragged shapes with `dynamic=False` give 4 (by default Dynamo switches to dynamic shapes after the
2nd shape, giving 2). These are torch.compile counts, not Neuron compiles. On TorchNeuron 2.34,
`torch.compile` requires `dynamic=False`, so the per-shape count is the one that applies there.

### Optional: PyTorch/XLA — count compiles in the log

```bash
export NEURON_RT_LOG_LEVEL=INFO        # see runtime / compile activity
grep -c "Compilation Successfully Completed" run.log   # count how many graphs you compiled
```
If that count is more than "a handful," you have a shape-stability problem — go back to §1. Under XLA,
call `xm.wait_device_ops()` before stopping the clock.

For CPU-side kernel development without burning Trainium time, use NKI's simulation mode (see the
[Simulator chapter](main_tutorial_doc.md#simulator)).

---

> **Where this fits:** read this **after your first NER run, before you scale**. Came from
> [choose your path](choose_your_path.md). Next: [Neuron tools & debugging](neuron_tools_and_debugging.md)
> for the symptom→tool map and the profiler; [novel kernels](novel_kernels_on_trainium.md) if you need
> a custom operator.
