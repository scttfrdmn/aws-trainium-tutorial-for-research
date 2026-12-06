# Debugging walkthrough

A runnable companion to [docs/neuron_tools_and_debugging.md](../../docs/neuron_tools_and_debugging.md).
It reproduces the three classic Trainium failures — on purpose — and shows the diagnosis and fix for
each. All were hit for real on the PyTorch/XLA path while building the
[validated NER example](../use_cases/biomedical_ner.py). TorchNeuron, the tutorial's default backend,
behaves differently on two of them (the bf16 `nan` didn't reproduce, and unlowerable ops raise instead
of falling back silently); the table below gives the diagnosis on each backend.

> **Assumed knowledge:** you can run a Python script and have read the
> [best-practices chapter](../../docs/trainium_development_best_practices.md).
> The CPU mode needs `pip install torch transformers` (stock CPU PyTorch; `transformers` only for
> the `nan` demo). All three demos actually *run* on CPU — no Neuron SDK or compiler toolchain.
> **What you'll get:** hands-on recognition of (1) the bf16 SDPA→`nan` forward-pass failure,
> (2) the variable-shape recompile storm, and (3) the silent CPU fallback — and the fix for each.

## Run it

```bash
# CPU walkthrough (the default; free; every demo runs with stock PyTorch):
python examples/debugging/diagnose_common_failures.py

# On Trainium via TorchNeuron (the tutorial's default hardware path; Trn2/Trn3, still AWS public
# beta in Neuron 2.34) — torch.compile(backend="neuron"); falls back to CPU with a warning if absent:
python examples/debugging/diagnose_common_failures.py --device neuron

# Optional: on Trainium via PyTorch/XLA (e.g. Trn1; unsupported by AWS for training since Neuron
# 2.30, still works without fixes) — real compile counts + aten:: counters:
python examples/debugging/diagnose_common_failures.py --device xla

# Just one demo:
python examples/debugging/diagnose_common_failures.py --only nan
python examples/debugging/diagnose_common_failures.py --only recompile
python examples/debugging/diagnose_common_failures.py --only fallback
```

## What it teaches

| Failure | Symptom | Diagnosis on TorchNeuron (`--device neuron`) | Diagnosis on PyTorch/XLA (`--device xla`, optional) | Same lesson on your laptop (CPU) | Fix |
|---------|---------|-----------|-----------|-----------|-----|
| **bf16 SDPA → nan** | `nan` loss at **step 0** (forward) | Didn't reproduce on TorchNeuron: SDPA and plain attention both stayed finite under bf16 autocast (trn2.3xlarge). Still compare against CPU/fp32 if you see a step-0 `nan` | Same model+data on CPU/fp32 is finite ⇒ it's the bf16 path, not your LR | Runs bert-tiny SDPA vs eager on CPU/fp32 (both finite — that *is* the CPU half of the diagnosis) | `attn_implementation="eager"` (keeps bf16; **not** `--auto-cast=none`) |
| **Recompile storm** | "stuck", host CPU busy, cores idle, no step progress | Under `torch.compile`: `TORCH_LOGS=recompiles`, or `torch._dynamo.utils.counters["stats"]["unique_graphs"]`. Eager mode compiles each op per new shape, and the `Compilation Successfully Completed` line never appears | `grep -c "Compilation Successfully Completed"` ≫ a handful | `torch.compile(backend="eager")` graph count (`torch._dynamo` counters): fixed → **1**, ragged `dynamic=False` → **4**, ragged default → **2** | fixed shapes: `drop_last=True` + fixed `max_length` |
| **Silent CPU fallback** | slow; no error; device underused | Not silent: an op TorchNeuron can't lower raises an error (trn2.3xlarge). Data-dependent ops still split a compiled region: `TORCH_LOGS=graph_breaks`, `torch._dynamo.explain` | `torch_xla.debug.metrics.metrics_report()` → any **`aten::`** counter = an op ran on CPU | `torch._dynamo.explain`: `.nonzero()` mask → 2 graphs / **1 graph break**; `torch.where` → 1 graph / **0 breaks** | vectorize to a fixed-shape op (`torch.where`, masking); avoid `.item()`/`.nonzero()` in the hot loop |

The TorchNeuron behaviors in that column (the `nan` not reproducing, per-op compiles, the missing
compile line, unlowerable ops raising) come from a facts probe on a `trn2.3xlarge` (TorchNeuron
2.14.3, Neuron 2.33; 2.34 re-run pending; `python -m validation.torchneuron_facts`), not from this
walkthrough. The `TORCH_LOGS` and Dynamo tools are stock `torch.compile`. See
[tools & debugging](../../docs/neuron_tools_and_debugging.md).

**About the CPU column.** Those counts were measured with CPU PyTorch 2.14. They use the same
`torch.compile` machinery as TorchNeuron's compiled mode (with `backend="eager"` instead of
`"neuron"`), and are *analogues* of the XLA mechanism, not the XLA mechanism itself:

- **Recompiles.** By default Dynamo recompiles once on the 2nd distinct shape and then marks the
  dimension dynamic ("automatic dynamic shapes"), so ragged gives 2 graphs, not 4.
  `dynamic=False` gives one graph per shape, which is closer to PyTorch/XLA on Neuron (a new static
  graph for every new shape). It's also what to expect from TorchNeuron on Neuron 2.34, whose
  `torch.compile` requires `dynamic=False`. Live signal: `TORCH_LOGS=recompiles`.
- **Fallback vs graph break.** XLA runs an op it can't lower on the host and records an `aten::`
  counter. Dynamo instead *breaks the graph* at a data-dependent op and runs that part eagerly.
  It's the same lesson (data-dependent shapes and host reads split the compiled region), but a
  different mechanism. Live signal: `TORCH_LOGS=graph_breaks`.
- **`--device neuron`** (TorchNeuron) runs the same torch.compile demos with `backend="neuron"`.
  This walkthrough has **not** verified that mode on Trn2 hardware; the TorchNeuron column above
  comes from the facts probe.

The first two aren't toys: on the PyTorch/XLA path on a real `trn1.2xlarge` we measured SDPA→`nan`
vs eager→loss 1.13, and ragged shapes → 7+ compiles vs fixed → ~2; the validated example bakes in
both fixes, and runs them on both backends.

### The CPU-fallback case in detail

**On TorchNeuron** this failure isn't silent: an op it can't lower raises an error instead of
quietly running on the host. What remains is the compiled-mode version of the same lesson — a
data-dependent op such as `.nonzero()` or `.item()` splits a `torch.compile` region (a graph break),
which the CPU demo shows. The fix is the same: express the intent as a fixed-shape op.

### Optional: PyTorch/XLA (discover → fix → accept)

On the XLA path this is the one you can hit without any crash: the Neuron compiler has no device
lowering for an op, so PyTorch/XLA runs it on the **CPU** ("aten fallback") and copies tensors
host↔device every step. The demo walks three outcomes:

1. **Discover** — a mask built with `.nonzero()`/host-reads makes `metrics_report()` list
   `aten::nonzero`, `aten::_local_scalar_dense`. Any `aten::` line = that op left the device.
2. **Fix** — the same intent via `torch.where(...)` / boolean masking keeps a **fixed shape**, stays
   on the device, and the `aten::` counters disappear.
3. **Accept (when it can't be fixed)** — `aten::nonzero` / `_local_scalar_dense` on genuinely
   *data-dependent shapes* are inherent: the result *size* depends on the data, which a static-shape
   accelerator can't produce on-device. The PyTorch/XLA docs treat these as expected. **The call:**
   if such an op runs once at setup, accept it; if it's per-step in the hot loop, it must be removed
   or the model rethought — no flag makes a dynamic-size op fast on a static-shape device.

Detection is documented in the PyTorch/XLA troubleshooting guide; deeper signals: `PT_XLA_DEBUG_LEVEL=2`,
and `NEURONX_DUMP_TO=./dir` for compiler logs. See [tools & debugging](../../docs/neuron_tools_and_debugging.md).

> **Confirmed on real hardware** (trn1.2xlarge, Neuron 2.30, torch-neuronx 2.9): the `--only fallback`
> demo showed `Counter: aten::nonzero` in `metrics_report()` for the `.nonzero()` path, and **0
> `aten::` counters** for the `torch.where` path — i.e. detection and fix both work as described.
