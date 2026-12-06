# Distributed training across NeuronCores

> **Assumed knowledge:** you've run the single-core [NER example](../use_cases/biomedical_ner.py) and
> read the [best-practices chapter](../../docs/trainium_development_best_practices.md).
> **What you'll get:** a real **data-parallel** fine-tune sharded across the NeuronCores of one
> instance — the thing single-core training leaves on the table.

A `trn2.3xlarge` has **4 logical NeuronCores**; a `trn1.2xlarge` has **2** and a `trn1.32xlarge`
**32**. Training on one core wastes the rest. There are two ways to use the others, and this
directory has an example of each:

- **Data parallel** — [`data_parallel_ner.py`](data_parallel_ner.py): *replicate* the model on every
  core, split the data, all-reduce gradients. Speeds up training when the model already fits on one
  core. Native PyTorch DDP on **TorchNeuron** by default; **PyTorch/XLA** DDP optional (the only
  option on Trn1). (First half of this README.)
- **Tensor parallel** — [`tensor_parallel_full_finetune.py`](tensor_parallel_full_finetune.py),
  **XLA-only** (optimum-neuron): *split* one model across cores — the only single-instance option when
  the model is **too big for one core** (and an honest, measured look at how far that gets you on 2
  cores, and on Trn2 at TP=4).
  (["Tensor parallelism"](#tensor-parallelism-when-the-model-doesnt-fit-on-one-core) section below.)

The data-parallel example replicates the model per core and averages gradients each step, using the
same task and Trainium-native rules as the validated single-core NER example. `DDP_DEVICE` picks the
path:

| `DDP_DEVICE` | Path | Process-group backend |
|---|---|---|
| `auto` (default) | native DDP on TorchNeuron if it's available, else PyTorch/XLA DDP, else native DDP on CPU. Rank 0 prints `[device] device=auto -> <backend>` | as for the path it picks |
| `neuron` | native PyTorch DDP on TorchNeuron (Trn2/Trn3; still AWS public beta in Neuron 2.34) | `neuron` (override with `DDP_PG_BACKEND`) |
| `xla` | PyTorch/XLA DDP (Trn1, Trn2) | always `xla` |
| `cpu` | native DDP on CPU — a laptop proof of the code path | `gloo` (override with `DDP_PG_BACKEND`) |

Rank 0's metrics include `backend`, the path that actually ran.

## Run it

```bash
neuron-ls                                  # how many cores do I have?

# Trn2/Trn3, TorchNeuron venv: auto -> native DDP on TorchNeuron, process-group backend "neuron"
torchrun --nproc_per_node=2  examples/distributed/data_parallel_ner.py

# Trn1, XLA venv: auto -> PyTorch/XLA DDP (on a box with both stacks, force it with DDP_DEVICE=xla)
torchrun --nproc_per_node=2  examples/distributed/data_parallel_ner.py   # trn1.2xlarge
torchrun --nproc_per_node=32 examples/distributed/data_parallel_ner.py   # trn1.32xlarge

# Laptop: 2 CPU processes over gloo (proves the DDP code path end to end)
DDP_DEVICE=cpu DDP_PG_BACKEND=gloo DDP_SMOKE=1 \
    torchrun --nproc_per_node=2 examples/distributed/data_parallel_ner.py
```

`--nproc_per_node` is the number of NeuronCores (one process per core). Outside torchrun the script
prints how to launch and returns no metrics. `DDP_SMOKE=1` means 1 epoch on 64 train/eval samples and
defaults the device to `cpu`; any other `DDP_*` knob you set still applies (`DDP_EPOCHS`,
`DDP_PER_CORE_BATCH`, `DDP_MAX_TRAIN`, `DDP_MAX_EVAL`, `DDP_MAX_LENGTH`).

## Native PyTorch DDP on TorchNeuron (the default)

This is plain PyTorch distributed, with Trainium as the `"neuron"` device:

| Concept | How |
|---|---|
| **Collective backend** | `dist.init_process_group(backend="neuron")` — TorchNeuron's backend (`gloo` and `nccl` fail there). `DDP_PG_BACKEND` overrides it |
| **Data sharding** | `DistributedSampler(num_replicas, rank, drop_last=True)` — disjoint shard per core, fixed shapes |
| **Gradient all-reduce** | `torch.nn.parallel.DistributedDataParallel` all-reduces gradients during `backward()`; then a plain `optimizer.step()` |
| **Precision / compile** | bf16 `torch.autocast`; `DDP_COMPILE=1` adds `torch.compile(backend="neuron")` |
| **Per-process device** | `neuron:<LOCAL_RANK>`, or the bare `neuron` device when `NEURON_RT_VISIBLE_CORES` limits a process to one core |
| **Replicas in sync** | each rank prints a parameter checksum after training; matching checksums mean the all-reduce kept the replicas identical |
| **Checkpointing** | rank 0 only: a CPU copy of the `state_dict` → `torch.save` |

**Verified on a `trn2.3xlarge`** (Neuron 2.33, TorchNeuron, manual torchrun launch; 2.34 re-run
pending): backend `neuron`, **eval_f1 0.833**, **117 samples/s**, replicas in sync. The
process-group backend name came from a facts probe on the same instance type
(`validation/torchneuron_facts.py`): `neuron` is available, a 2-rank `all_reduce` on `neuron`
tensors returned the right result, and `gloo` and `nccl` failed. The `NEURON_RT_VISIBLE_CORES` variant of per-process device selection hasn't been
checked separately.

**Stall timeout (Neuron 2.34).** TorchNeuron 2.34 adds a 600 s stall timeout, set by
`TORCH_NEURONX_STALL_TIMEOUT`. In DDP one rank can sit compiling while the others wait for it, so a
cold first step that compiles for longer than that may trip the timeout. If it does, raise the
timeout rather than treating it as a hang. This example hasn't been run on 2.34 yet.

On a laptop, the `DDP_DEVICE=cpu` command above runs the same native code over gloo. The ranks see
different data shards, so matching checksums show the gradient all-reduce worked; rank 0 then
reports `eval_f1`.

## Optional: PyTorch/XLA DDP

> **Unsupported by AWS for training since Neuron 2.30.** This path still works (validated on
> 2.33) but gets no fixes, and Trn1 has no AWS-supported training path on current Neuron.

`DDP_DEVICE=xla` (or `auto` in an XLA venv, e.g. on Trn1) runs PyTorch/XLA's distributed data
parallel, the launcher AWS documents for torch-neuronx/XLA training:

| Concept | How |
|---|---|
| **XLA collective backend** | `dist.init_process_group(backend="xla")` |
| **Data sharding** | `DistributedSampler(num_replicas, rank, drop_last=True)` — disjoint shard per core, fixed shapes |
| **Gradient all-reduce** | `xm.optimizer_step(optimizer)` applies grads *and* averages them across cores in one call |
| **Overlap + mark_step** | `pl.MpDeviceLoader` |
| **Neuron-correct checkpointing** | rank 0 only: `xm._maybe_convert_to_cpu(state_dict)` → `torch.save` (don't `torch.save` raw XLA tensors) |

```bash
DDP_DEVICE=xla torchrun --nproc_per_node=2 examples/distributed/data_parallel_ner.py
```

### Does the second core pay off? (measured, PyTorch/XLA on trn1.2xlarge)

The point of DDP is throughput: two cores should train faster than one. Here's the **same job**
(NCBI-disease, `bert-base-cased`, 1600 train samples, batch 16/core, 2 epochs, `max_length=64`) run
single-core (`NEURON_RT_NUM_CORES=1`) vs. 2-core (`torchrun --nproc_per_node=2`) on one
**trn1.2xlarge**, sharing one S3 compile cache:

| Run | Cores | Train throughput | `eval_f1` |
|---|---|---|---|
| Single-core | 1 | **90.1 samples/s** | 0.809 |
| Data-parallel (DDP) | 2 | **119.8 samples/s** | 0.774 |

**~1.33× faster on 2 cores — not 2×, and that's the honest lesson.** Two things eat the ideal
speedup at this scale: (1) each core now sees only 800 samples/epoch, so per-step fixed overhead and
the extra **gradient all-reduce** are a larger slice of a shorter run; (2) rank-0 eval is serial. DDP
scaling improves as the per-core batch and step count grow (it pays off far more on `trn1.32xlarge`
with 32 cores and a real dataset). The small `eval_f1` dip is expected too: sharding halves each
core's data per epoch while gradient averaging acts like a larger effective batch with fewer updates
per shard — tune epochs/LR if you need to close it. This single-vs-2-core comparison hasn't been
repeated on TorchNeuron.

> **Measure warm, not cold.** These are **warm-cache** numbers — the *first* run of each pays an
> ahead-of-time compile (the single-core cold run above spent **201 s of its 844 s** wall-clock on
> the first-step compile alone). Comparing cold wall-clocks would measure the compiler, not the
> cores. With the [S3 compile cache](../../docs/trainium_development_best_practices.md) warm, the
> single-core run drops from **844 s → 36 s**. Always benchmark the second run. (The S3 cache is an
> XLA lesson. `NEURON_COMPILE_CACHE_URL` had no effect on TorchNeuron in our measurements because
> TorchNeuron ignores it; its NEFF cache is the local directory `TORCH_NEURONX_NEFF_CACHE_DIR`,
> default `/tmp/neff_cache`.)

### ✅ Hardware-validated (PyTorch/XLA)

Run on a real **trn1.2xlarge** (2 NeuronCores, Neuron 2.30 / torch-neuronx 2.9) via
`torchrun --nproc_per_node=2` on the **full** NCBI-disease train set (the throughput table above
instead caps to 1600 samples for a fair single-vs-2-core A/B, so its `eval_f1` is lower):

| Metric | Value |
|---|---|
| `world_size` | 2 cores (gradient all-reduce working) |
| epoch 1 → 2 loss | 0.179 → 0.032 (clean convergence, no nan) |
| `eval_f1` | **0.826** (P 0.793 / R 0.862) |
| checkpoint | saved via `xm._maybe_convert_to_cpu` + `torch.save` (rank 0) |

Also run on a **trn2.3xlarge** (Neuron 2.33, 2 logical cores): `eval_f1` 0.826, 11.6 samples/s.
That throughput and the TorchNeuron run's 117 samples/s come from separate validation runs, not a
controlled speed comparison; for a like-for-like comparison of the two backends, see the warm
single-core numbers in the [NER example](../use_cases/biomedical_ner.md).

One API fix was needed and made along the way: torch-xla 2.x replaced
`xm.get_ordinal()`/`xm.xrt_world_size()` with `torch_xla.runtime.global_ordinal()`/`world_size()`.

## Notes

- **Fixed shapes still matter** on both paths. `drop_last=True` on the sampler *and* loaders keeps
  every core's batch shape identical, so the graph compiles ~once (see best-practices §1).
- **Eager attention.** On the XLA path, bf16 + HF-default SDPA still `nan`s here; the example keeps
  `attn_implementation="eager"` on both paths.
- **Validated by manual launch.** Both DDP paths are validated by a **manual torchrun launch**, not
  the single-process harness (which doesn't orchestrate multi-process runs yet), so they appear in
  `VALIDATED.md`'s manual table rather than the auto-table.

---

# Tensor parallelism: when the model doesn't fit on one core

> **XLA-only.** Like the [Qwen3 LoRA example](../use_cases/qwen3_lora_finetune.md), this uses
> optimum-neuron, which runs on **PyTorch/XLA**, not TorchNeuron. It needs an XLA venv (on Trn2, the
> separate optimum-neuron venv described in the Qwen3 example, pinned to torch-neuronx 2.8); in the
> TorchNeuron venv it prints the launch commands and exits. Its training runs on a stack AWS no
> longer supports (PyTorch/XLA training, since Neuron 2.30): the runs below worked, but the stack
> gets no fixes.

> **Assumed knowledge:** you've run the data-parallel example above and the
> [Qwen3 LoRA fine-tune](../use_cases/qwen3_lora_finetune.py).
> **What you'll get:** the case data parallelism *can't* solve — a **full** fine-tune that
> **out-of-memories on one NeuronCore** — and an honest, measured picture of how far tensor
> parallelism gets you on the smallest box (further, but not all the way).

[`tensor_parallel_full_finetune.py`](tensor_parallel_full_finetune.py) fine-tunes **all** of a ~1–2B
LLM (no LoRA) on one `trn1.2xlarge`. It's the sharpest demonstration of the difference between the two
kinds of parallelism — and, validated on real hardware, a more honest lesson than "TP makes it fit":
**TP is *necessary but, on 2 cores, not sufficient* for a full fine-tune.**

## Why TP, not DP?

Data parallelism *replicates* the whole model on each core — so it only helps if the model already
fits on one core. When it doesn't, DP can't help: there's nowhere to put the copy. Tensor parallelism
*splits* every large matmul across cores, so each core holds only a **slice** of the model. That's
the only way to attempt a model bigger than one core on a single instance.

The [Qwen3 LoRA example](../use_cases/qwen3_lora_finetune.py) already passes `tensor_parallel_size=2`,
but LoRA's trainable footprint is tiny — the model fits on one core anyway, so TP looks optional.
Full fine-tuning the *same* model makes TP **mandatory**. That contrast is the lesson.

## The memory arithmetic

Full fine-tune with AdamW, bf16 weights:

| Per parameter | Bytes |
|---|---|
| bf16 weight | 2 |
| fp32 master weight | 4 |
| Adam `m` | 4 |
| Adam `v` | 4 |
| **Total** | **14 B/param** (before gradients + activations) |

A 1.2–1.7B model → **~17–24 GiB** of weights + optimizer state. Each NeuronCore of a `trn1.2xlarge`
has a hard **16.00 GB** HBM ceiling (reported verbatim by `neuronx-cc`). One core can't hold it. TP=2
shards the *weights* across both cores — but activations plus the fp32-master + Adam-moment optimizer
state in the weight-update step keep the peak near, and for these models over, that 16 GB ceiling.

## Run it BOTH ways (the contrast is the lesson)

```bash
export NEURON_CC_FLAGS="--model-type transformer --retry_failed_compilation"
export NEURON_FUSE_SOFTMAX=1

# 1 core — EXPECTED TO OOM (this is the lesson, not a bug):
NEURON_RT_NUM_CORES=1 torchrun --nproc_per_node=1 \
    examples/distributed/tensor_parallel_full_finetune.py --tensor_parallel_size 1

# TP=2 — shards the model across both cores (gets further; still tight on this box):
torchrun --nproc_per_node=2 \
    examples/distributed/tensor_parallel_full_finetune.py --tensor_parallel_size 2
```

Both runs catch the Neuron out-of-memory error and print the lesson (they do **not** crash with a raw
stack trace) — with a message tailored to the single-core vs. TP=2 case.

## What it demonstrates (beyond data parallel)

| Concept | How |
|---|---|
| **Model *sharding* (not replication)** | `NeuronModelForCausalLM.from_pretrained(model_id, training_args.trn_config)` splits each big matmul across cores |
| **TP is the knob** | `NeuronTrainingArguments(tensor_parallel_size=…)` — `1` vs `2` cores |
| **Full FT is the load-bearing footprint** | `NeuronSFTTrainer(..., peft_config=None)` — the whole model is trainable (LoRA would hide the OOM) |
| **The 16 GB/core ceiling is real** | both a compile-time (`NCC_EOOM001`) and a runtime (`NRT_RESOURCE`) OOM are caught and explained |
| **TP ≠ unlimited memory** | 2 cores shard weights but not enough to fit full-FT optimizer state — the honest nuance |

## ✅ Hardware-validated (manual torchrun launch)

Measured on a real **trn1.2xlarge** (2 NeuronCores, Neuron 2.30 / torch-neuronx 2.9 / optimum-neuron
0.4.3). Each core has a hard **16.00 GB** HBM ceiling. The circle-closing comparison — **same model,
same 2 cores, only `peft_config` differs:**

| Qwen3-1.7B, TP=2 on trn1.2xlarge | Trainable params | Result |
|---|---|---|
| **Full fine-tune** (this example, `peft_config=None`) | 1,720,574,976 (100%) | ❌ OOM — **19.59 GB/core** > 16 GB ceiling |
| **LoRA** ([`qwen3_lora_finetune.py`](../use_cases/qwen3_lora_finetune.py), `peft_config=LoraConfig(...)`) | 66,060,288 (~3.8%) | ✅ **fits and trains** on the same 2 cores |

And the full fine-tune across two models and both core counts (this example, `max_length` 512, AdamW):

| Full FT | 1 core (`tp=1`) | TP=2 (`--nproc_per_node=2`) |
|---|---|---|
| **Qwen3-1.7B** | ❌ OOM — **17.87 GB** needed at compile (`NCC_EOOM001`) | ❌ OOM — **19.59 GB/core** at compile (too big to lay out) |
| **Llama-3.2-1B** | ❌ OOM — exhausts HBM at runtime (`NRT_RESOURCE`) | ⚠️ **trains steps 1–2**, then OOMs on step 3 at **15.958 GB** (32 MB over) |

**Reading of the result.** One core never fits a full 1–2B fine-tune. TP=2 is real progress — it
shards the model far enough that Llama-3.2-1B actually *runs training steps* — but full fine-tuning is
genuinely marginal on 2 cores: the weight-update step's fp32-master + Adam moments tip it over the
ceiling. With only 2 cores there's no data-parallel dimension for ZeRO-1 to shard optimizer state.

**Squaring the circle — full FT vs LoRA on the *same* model and box.** The top table is the punchline:
on one `trn1.2xlarge`, TP=2, Qwen3-1.7B, the only thing that changes is `peft_config`. Full FT trains
all 1.72B params and OOMs; LoRA trains a **66M-param adapter (~3.8%)** and fits comfortably — same
model, same 2 cores. That's *why* the [Qwen3 example](../use_cases/qwen3_lora_finetune.py) uses LoRA
here, and why **full** fine-tuning belongs on `trn1.32xlarge` / Trn2 (32 cores → far more aggregate
HBM *and* a data-parallel dimension for optimizer-state sharding). This example makes the "just use
LoRA / get a bigger box" advice concrete with numbers.

### On Trn2: full fine-tune fits at TP=4

Measured on a real **`trn2.3xlarge`** (1 Trainium2 chip, 4 logical NeuronCores; Neuron 2.33 DLAMI;
optimum-neuron 0.4.5 on its pinned torch-neuronx 2.8 / neuronx-cc 2.21 stack, Python 3.11), 2026-11-01.
Default model (Qwen3-1.7B), 20 steps:

| Full FT on trn2.3xlarge | Result | Wall time |
|---|---|---|
| **TP=4** (`--nproc_per_node=4`) | ✅ **fits and trains**: 20/20 steps, final loss 1.72, ~11.4 GiB/core HBM | 29 min (1,738 s) |
| **TP=2** (`--nproc_per_node=2`) | ❌ trains 2 steps, then OOMs loading collectives (`NRT_RESOURCE`: 593.5 MB at 1 GB alignment). Reproduced on two runs | 35 min (2,127 s) |

**Where the 29 minutes go: almost all compilation.**

| TP=4 milestone | Elapsed |
|---|---|
| step 1 (first graph compiled) | 18 min 58 s |
| step 2 (second graph) | 24 min 28 s |
| step 3 (third graph) | 27 min 47 s |
| steps 4–20 | ~15 s total (**~1 s/step**) |

About 28 of the 29 minutes are one-time compilation, and the training itself is seconds. That's the
tutorial's central lesson at full scale: on a fresh box, **budget for the compile, not the steps**. The
optimum-neuron environment took a further 149 s to build.

> ⚠️ **Don't point `NEURON_COMPILE_CACHE_URL` at S3 for this multi-process run.** With the cache in S3,
> TP=4 hung for 52 minutes: one rank logged "Another process must be compiling …" every minute while
> no compiler was running (load average ~0.1), apparently waiting on a lock nobody held. On the
> default local cache (`/var/tmp/neuron-compile-cache`) the same run completed. Observed with
> optimum-neuron 0.4.5 / neuronx-cc 2.21; the single-process examples on the XLA path use the S3
> cache without trouble.

## Notes

- **bf16 + eager rules still apply** — same Trainium-native constraints as the other examples.
- **Margin knobs (and their limits).** `--max_length` shrinks *activations*, but the full-FT peak here
  is driven by *optimizer state* in the update step, so shorter sequences don't rescue it.
  `--gradient_checkpointing` is exposed but trips an optimum-neuron API incompatibility on this stack
  (`Unexpected keyword arguments: use_cache,reduction`) — left off by default. The honest fix is more
  cores, not a knob.
- **ZeRO-1 is orthogonal to TP.** TP shards the *model*; ZeRO-1 shards the *optimizer state* across
  data-parallel replicas — of which there are none at TP=2 on a 2-core box. This is the crux of why
  TP alone doesn't close the gap here.
- Like the DDP and Qwen3 examples, this is validated by a **manual torchrun launch**, not the
  single-process auto-harness, so it appears in `VALIDATED.md`'s manual table rather than the auto one.
