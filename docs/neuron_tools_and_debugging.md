# Neuron Tools, Debugging, Tracing & the Simulator

> **Assumed knowledge:** you can run a PyTorch training script on Trainium, on TorchNeuron (the
> default path) or PyTorch/XLA (optional; see the [NER example](../examples/use_cases/biomedical_ner.py)).
> No prior Neuron-tooling experience.
> **What you'll be able to do:** name each Neuron tool, know what it inspects, and — given a symptom
> (`nan`, slow training, won't compile, OOM) — reach for the right one.

The Neuron docs tend to assume you already know this toolbox. You don't, and that's fine. This
chapter is the map. Every tool here is from the **public** AWS Neuron documentation; where the
public docs are thin, this chapter says so rather than inventing behavior.

> **Sourcing & honesty:** exact metric schemas, some flags, and some UI details are **not fully
> published** by AWS. Treat command names and purposes as reliable; treat exact field lists as
> "check `--help` on your DLAMI." Primary sources:
> [Neuron tools docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/index.html),
> [dev-tools release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/components/dev-tools.html),
> [TorchNeuron troubleshooting](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/troubleshooting.html),
> [PyTorch/XLA](https://github.com/pytorch/xla).
>
> **Two PyTorch paths.** The system tools (`neuron-ls`, `neuron-top`, `neuron-monitor`) and NKI
> simulation don't depend on which path you use, and Neuron Explorer profiles the device rather than
> the framework (this tutorial hasn't profiled a TorchNeuron run with it yet). The framework-level
> tools differ: TorchNeuron uses stock PyTorch's `TORCH_LOGS` and `torch._dynamo`
> counters; PyTorch/XLA has its own profiler and `metrics_report()`. XLA-only material sits under
> **"Optional: PyTorch/XLA"** labels. AWS hasn't supported PyTorch/XLA for training since Neuron
> 2.30: it still works (validated here on Neuron 2.33) but gets no fixes, so its tools are for Trn1 and
> the libraries that still need XLA.

---

## The toolbox at a glance

| Tool | Layer | One-liner |
|------|-------|-----------|
| `neuron-ls` | system | What Neuron devices/cores exist, and who's using them. |
| `neuron-top` | system | Live, `top`-style per-core utilization. |
| `neuron-monitor` | system | Machine-readable metrics stream (JSON → CloudWatch/dashboards). |
| **Neuron Explorer** | profiling | The profiler/visualizer (timeline, memory, tensors). Supersedes `neuron-profile` in SDK 2.30. |
| `TORCH_LOGS`, `torch._dynamo` counters | framework (TorchNeuron) | Recompiles and graph breaks under `torch.compile`. |
| `torch_xla` profiler, `metrics_report()` | framework (XLA only) | Op-level trace of your PyTorch/XLA graph; CPU-fallback counters. |
| **NKI simulation** | kernel dev | Run an NKI kernel on CPU to check *correctness* (not speed). |
| compile cache + flags | compiler | Avoid recompiles; dump artifacts when compilation fails. |

---

## 1. See your hardware: `neuron-ls`

The first command to run on any Neuron instance.

```bash
neuron-ls
```
Shows the Neuron devices, NeuronCores per device, device memory, and which **PID** currently owns a
core. Use it to: confirm the hardware is present, see how many cores you have to parallelize across,
and find out *what process is holding a core* when a launch fails with "device busy."

## 2. Watch it live: `neuron-top`

```bash
neuron-top
```
A `top`-like live view of per-NeuronCore utilization, plus host CPU/memory and device-memory use.
Use it to answer "is the device actually busy, or am I bottlenecked on the host / data loading?"
If cores sit near-idle during "training," you're likely host-bound (data pipeline) or stuck
compiling — not computing.

## 3. Export metrics: `neuron-monitor`

```bash
neuron-monitor                       # emits JSON metrics to stdout
```
The programmatic sibling of `neuron-top`: a JSON metric stream you can pipe into CloudWatch or a
dashboard for long runs. Reach for it when you need *history* (a 6-hour training run) rather than a
live glance. (The exact metric schema isn't fully published — inspect the JSON on your instance.)

---

## 4. Profile a run: Neuron Explorer

For "it runs but it's slow," you need a profile — *where* time and memory actually go.

As of **SDK 2.30, Neuron Explorer is the profiler** (it supersedes the older `neuron-profile` and
"neuron-profiler 2.0"). It offers a CLI and a UI (VS Code extension / standalone) with, per the
public release notes, a **timeline** view (op execution + latencies), a **memory** view, and a
**tensor** view (shapes/dtypes/layout).

Use it to find: the ops eating wall-clock, memory/SBUF pressure (SBUF = the small on-chip SRAM
workspace each NeuronCore computes from; see [novel kernels](novel_kernels_on_trainium.md)), and
recompilation. This is the primary "why is it slow?" tool. (The detailed user guide is thin publicly — explore the UI and the
[dev-tools release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/components/dev-tools.html).)

> If you're on an older SDK, you may still have `neuron-profile`; the concepts (capture a profile,
> read a timeline) carry over.

## 5. Profile the framework graph: `torch_xla` profiler

> **Optional: PyTorch/XLA only.** There's no `torch_xla` under TorchNeuron. There, the
> framework-level signals are Dynamo's recompile and graph-break logs (§7, §8), and
> `torch.neuron.synchronize()` brackets any timer you write yourself.

A complementary, PyTorch-side view — what *your XLA graph* looks like and which ops are expensive,
independent of the hardware profile:

```python
from torch_xla.debug import profiler as xp

# Wrap a few steps; writes a trace you can open in a profiler/timeline viewer.
with xp.trace("./xla_profile"):
    for batch in a_few_batches:
        train_step(batch)
```
Use it to spot **recompilation** (new graphs appearing for new shapes) and to see op timings at the
framework level. **Caveat:** this reflects XLA's *view*, not cycle-accurate hardware timing — for
real device timing use Neuron Explorer. (`xp.trace` is from the public PyTorch/XLA project; the
exact API can shift between torch-xla versions — check the version on your DLAMI.)

---

## 6. Develop kernels on CPU first: NKI simulation

If you're writing a custom **NKI** kernel (see [novel kernels](novel_kernels_on_trainium.md)), you
don't need to burn Trainium time to check correctness. NKI can run a kernel on CPU (NumPy-backed)
so you can validate numerics before compiling for hardware.

- ✅ **Verifies:** numerical correctness, shapes/dtypes, indexing/tiling logic.
- ❌ **Does NOT tell you:** real performance, timing, or hardware bottlenecks (CPU timing is
  meaningless here).

The entry point in NKI 0.8.0 (Neuron 2.34) is
[`nki.simulate`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.simulate.html),
with `import nki` (Neuron 2.34 removed the old `neuronxcc.nki` namespace). It wraps a kernel and
returns a callable: `nki.simulate(my_kernel)(a, b)`, NumPy in, NumPy out. AWS marks it
experimental. It replaces `nki.simulate_kernel`, whose doc page now redirects. The
[Simulator chapter](main_tutorial_doc.md#simulator) has a fuller snippet.

Workflow: develop + unit-test in simulation (cheap, CI-friendly) → then compile and **profile on
real hardware** for speed. Simulation answers *"is it correct?"*; only hardware answers *"is it
fast?"* (See the public [NKI docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
and [nki-samples](https://github.com/aws-neuron/nki-samples).)

---

## 7. Compilation: cache it, and dump artifacts when it breaks

Compilation is the #1 source of Trainium surprises (see the
[Compilation chapter](main_tutorial_doc.md#compilation)).

**On TorchNeuron (the default path), count recompiles the stock `torch.compile` way.** There's no
`mark_step`. Eager mode compiles per op and per shape; under `torch.compile(backend="neuron")`, each
new shape is a recompile:
```bash
TORCH_LOGS=recompiles python train.py      # every recompile, with the guard that failed
TORCH_LOGS=graph_breaks python train.py    # where Dynamo split the graph (see §8)
```
Or count graphs in code with `torch._dynamo.utils.counters["stats"]["unique_graphs"]`. More than a
handful for a fixed-shape training loop ⇒ you have a shape-stability problem (go fix shapes; see
best-practices §1). The walkthrough's CPU mode demonstrates this with `backend="eager"`: fixed shapes
give 1 graph, ragged shapes with `dynamic=False` give 4.

Measured on a `trn2.3xlarge` (TorchNeuron 2.14.3, Neuron 2.33) with
`python -m validation.torchneuron_facts`:
- Eager TorchNeuron **compiles per op and per shape**: first matmul call 55 s, repeat 0.0008 s, new
  shape 1.3 s.
- The `Compilation Successfully Completed` line **never appears**, so the XLA `grep` count below
  doesn't apply.
- `NEURON_COMPILE_CACHE_URL` had **no effect** (no NEFFs written there), so the XLA cache recipes
  below don't carry over. TorchNeuron doesn't read that variable: its NEFF cache is the local
  directory `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`), and AWS documents no S3
  cache for it.

Neuron 2.34 (not yet rerun here) changes a few things worth knowing when you debug. `torch.compile`
requires `dynamic=False`, so every new shape is a recompile, and `fullgraph=True` can now raise
`Unsupported` where results differed from eager. An op stalled for 600 s raises a `RuntimeError`
(the limit is `TORCH_NEURONX_STALL_TIMEOUT`), which a multi-rank run can hit while one rank
compiles. See [best practices](trainium_development_best_practices.md#what-changed-in-neuron-234)
for the full list.

**When compilation *fails*, capture artifacts for a bug report** (these env vars are documented in
public AWS Neuron repos for `neuronx-cc`; this tutorial hasn't checked them under TorchNeuron):
```bash
export NEURONX_DUMP_TO=./compiler_debug    # dumps IR/logs/artifacts the Neuron team asks for
```

> **Optional: PyTorch/XLA (Trn1, and libraries that need it).** Not supported by AWS for training
> since Neuron 2.30 (see the note at the top of this chapter).
>
> **Make repeat runs fast — persistent cache:**
> ```bash
> export NEURON_COMPILE_CACHE_URL=/home/ubuntu/neuron_cache   # or an s3:// path to share
> ```
>
> **Pre-compile instead of compiling lazily during epoch 1:**
> ```bash
> neuron_parallel_compile python train.py   # collect graphs, compile in parallel → warm cache
> python train.py                           # real run hits the cache
> ```
>
> **Count your recompiles** — the fastest slow-training diagnosis on XLA:
> ```bash
> grep -c "Compilation Successfully Completed" run.log
> ```
> More than a handful for a fixed-shape training loop ⇒ a shape-stability problem, as above.
>
> Some additional XLA-side flags (`XLA_IR_DEBUG`, `XLA_HLO_DEBUG`) exist; their exact accepted values
> aren't all in the public docs.

> Some compiler and runtime flags (`NEURON_CC_FLAGS` verbosity, `NEURON_RT_LOG_LEVEL`) exist; their
> exact accepted values aren't all in the public docs. Check `neuronx-cc --help` on your DLAMI before
> relying on a specific flag.

---

## Symptom → tool

| Symptom | Reach for | What you're looking for |
|---------|-----------|-------------------------|
| **`nan`/`inf` loss** | print/inspect on CPU first; Neuron Explorer tensor view | Is it forward (step 0) or training divergence? (bf16 SDPA on XLA → see best-practices §4) |
| **Accuracy lower than you expect, no `nan`** | the same run with bf16 autocast off (fp32) | Is bf16 costing accuracy? (antibody on TorchNeuron → best-practices §4) |
| **Training is slow** | recompile count (`TORCH_LOGS=recompiles` on TorchNeuron; `grep` on XLA), `neuron-top`, Neuron Explorer; on XLA also **`metrics_report()` for `aten::`** | Recompiling every step? Ops falling back to CPU (XLA)? Host-bound? Or genuinely compute-bound? |
| **Slow, no error, device underused (XLA)** | `torch_xla.debug.metrics.metrics_report()` | **Any `aten::<op>` counter = that op ran on CPU (a fallback).** See §8. |
| **`RuntimeError` / `NotImplementedError` on an op (TorchNeuron)** | the error message | The op has no device lowering and CPU fallback is off. Rewrite it; see §8. |
| **"Stuck" with no progress** | `neuron-top`, recompile count | Almost always recompilation from changing shapes. |
| **`RuntimeError` after a 600 s stall (TorchNeuron, Neuron 2.34)** | `TORCH_NEURONX_STALL_TIMEOUT`, recompile count | An op stalled past the limit; in a multi-rank run, check whether one rank is still compiling. |
| **Timings look impossibly fast** | `torch.neuron.synchronize()` (TorchNeuron) / `xm.wait_device_ops()` (XLA) before stopping the clock | You timed the queueing, not the work. |
| **Device busy / won't launch** | `neuron-ls` | Which PID owns the core; kill the stale process. |
| **Out of memory / SBUF pressure** | Neuron Explorer memory view | Batch/seq too large; tile/layout pressure. |
| **Kernel won't compile** | `NEURONX_DUMP_TO`, compiler error | Capture artifacts; file an issue with the dump. |
| **Correct but slow custom kernel** | NKI simulation (correctness) → Neuron Explorer (speed) | Validate math on CPU, then profile on hardware. |

---

## 8. Ops the device can't run: an error on TorchNeuron, a silent CPU fallback on XLA

Some operators have no device lowering: data-dependent sizes (`.nonzero()`, `x[mask]`), host reads
(`.item()`), and ops the compiler doesn't support. What happens next depends on the path, and on XLA
it's easy to chase the wrong thing (batch size, learning rate) for hours.

**On TorchNeuron (the default path), you get an error, not a hidden slowdown.** On a real
`trn2.3xlarge`, TorchNeuron **raised instead of silently falling back**: complex FFT failed with a
RuntimeError saying CPU fallback is disabled (`TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1`),
and a sparse op raised `NotImplementedError`. (`linalg.eig` ran on device.) Under `torch.compile`, a
data-dependent op also shows up as a **graph break**: Dynamo stops the compiled graph at
`.nonzero()`, `x[mask]` or `.item()` and runs that part eagerly. Find breaks with
`TORCH_LOGS=graph_breaks` or `torch._dynamo.explain(fn)(*args)` (`graph_count`, `graph_break_count`,
`break_reasons`). On CPU, `--only fallback` in the walkthrough shows the `.nonzero()` mask at 2
graphs / 1 break and `torch.where` at 1 graph / 0 breaks.

**Fix it (both paths).** Rewrite the op to a **fixed-shape, lowered** form:
- `x[x > 0]` / `.nonzero()` → `torch.where(cond, a, b)` or boolean-mask multiply (keeps shape static).
- Drop `.item()` in the loop — it forces a host sync (and on XLA it's a fallback trigger). Accumulate
  on device.
- Pad dynamic shapes to a fixed size.

**Or know when you can't.** If you genuinely need a data-dependent size (`nonzero` whose output
length depends on the data), that cost is **inherent** — there's no flag that makes a dynamic-size
op fast on a static-shape accelerator. The decision rule: if it runs **once at setup**, accept it
(on TorchNeuron, if the op raises, run that step on CPU before moving tensors to the device); if it
runs **every step in the hot loop**, you must remove it or rethink the model.

### Optional: PyTorch/XLA — the silent CPU fallback

This one produces **no error** — just unexplained slowness.

**What happens.** When the Neuron compiler / PyTorch-XLA has no device lowering for an operator, it
does **not** crash. It runs that op on the **CPU** (an "aten fallback"), copying tensors
host↔device. A few of these per step quietly serialize your training and waste the NeuronCore.
(PyTorch/XLA troubleshooting guide.)

**Detect it — the canonical, documented way:**
```python
import torch_xla.debug.metrics as met

# ... run one training step, then:
print(met.metrics_report())
```
**Any counter named `aten::<op>` is an op that executed on CPU.** That's your list of fallbacks.
A couple are *expected/inherent* — `aten::nonzero`, `aten::_local_scalar_dense` (they produce
data-dependent sizes a static-shape device can't). Others usually mean a missing lowering.

More signal when you need it:
```bash
PT_XLA_DEBUG_LEVEL=2     # auto-flags metrics anomalies + context switches
NEURONX_DUMP_TO=./dir    # Neuron compiler logs/IR (ops that didn't lower)
```

The [debugging walkthrough](../examples/debugging/diagnose_common_failures.py) demonstrates all
three outcomes with `--device xla --only fallback`: discover the `aten::` counter, fix it with
`torch.where`, and recognize the unavoidable case.

---

## A worked debugging example

The repo ships a runnable debugging walkthrough that *deliberately* triggers the three classic
failures and shows how to diagnose them with these tools:
[`examples/debugging/diagnose_common_failures.py`](../examples/debugging/diagnose_common_failures.py).
It reproduces (1) the bf16 SDPA→`nan` forward-pass failure and the eager fix, (2) the
variable-shape recompile storm vs. the `drop_last` fix — counting compilations so you can *see* the
difference — and (3) the op without a device lowering (graph breaks under `torch.compile`; the silent
`aten::` CPU fallback on XLA) and how to vectorize it away. Read its companion notes in
[`examples/debugging/README.md`](../examples/debugging/README.md).

All three demos also **run on a laptop** (the default `--device cpu`, stock PyTorch). There, demos 2
and 3 show the same lessons through `torch.compile(backend="eager")`: Dynamo graph counts for ragged
vs fixed shapes, and `torch._dynamo.explain` graph breaks for `.nonzero()` vs `torch.where`.
The CLI default stays `cpu`. On Trainium, `--device neuron` is the hardware mode on the default
path (TorchNeuron, Trn2/Trn3; it falls back to CPU when TorchNeuron isn't installed), and
`--device xla` is the optional PyTorch/XLA mode (e.g. Trn1), which counts real Neuron compilations
and reads real `aten::` counters. The walkthrough's neuron mode hasn't been run on hardware, but the
TorchNeuron facts above come from a real Trn2 run (`validation/torchneuron_facts.py`).

---

> **Where this fits:** come here whenever something **nans / won't compile / is slow / lands ops on
> CPU** — start with the symptom→tool table above. Background: [best practices](trainium_development_best_practices.md).
> Earlier in the path: [choose your path](choose_your_path.md).
