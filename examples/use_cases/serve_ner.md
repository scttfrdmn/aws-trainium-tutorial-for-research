# Serving the NER classifier on Trainium2/3 (TorchNeuron)

[`serve_ner.py`](serve_ner.py) serves the [biomedical NER](biomedical_ner.md) token classifier
(`bert-base-cased`, NCBI-disease labels) on Trn2/Trn3 with **TorchNeuron**, AWS's native PyTorch
backend (public beta in Neuron 2.34), and measures what a serving decision needs: fidelity, first-call
cost and latency. It's the Trn2/Trn3 counterpart to the [train→serve pipeline](../complete_workflow/),
which serves on Inf2 through `torch_neuronx.trace()`.

## Why not `trace()` or vLLM?

- **`torch_neuronx.trace()`** is the PyTorch/XLA inference path. It ended on Trn2/Trn3 in Neuron
  2.34, and on Inf2/Trn1 it has been in maintenance mode (critical fixes only) since 2.31.
- **vLLM Neuron** is GA in 2.34 and is AWS's recommended way to serve LLMs, but its pooling support
  is `embed` only, with no `classify` or `token_classify`. It can't serve this classifier.
- For a model like this one, AWS recommends **TorchNeuron eager (`.to("neuron")`) or
  `torch.compile(backend="neuron")`**. That's all this example uses: no special export step.

## Run it

```bash
# On a Trn2/Trn3 instance, in the DLAMI's TorchNeuron venv
# (/opt/aws_neuronx_venv_torch_neuronx_*, `_2_14_3_1` on 2.34):
python examples/use_cases/serve_ner.py

# Serve your own fine-tuned weights (a directory written by save_pretrained):
SERVE_CHECKPOINT=/path/to/ner-checkpoint python examples/use_cases/serve_ner.py

# Measure, then keep serving over HTTP on localhost (stdlib server; a teaching sketch with no
# auth or TLS; SERVE_HOST=0.0.0.0 exposes it on every interface, so front it with a real server):
SERVE_PORT=8080 python examples/use_cases/serve_ner.py
curl -s -X POST localhost:8080/predict -d '{"texts": ["BRCA1 mutations cause breast cancer"]}'

# Laptop smoke (CPU; tiny model; timings not meaningful):
SERVE_SMOKE=1 python examples/use_cases/serve_ner.py
```

Or through the harness: `python -m validation.run_on_hardware --in-instance --example serve_ner`.

## What it measures

For eager and `torch.compile`, at batch sizes 1 and 8 (every text padded to 128 tokens):

| Metric | Meaning |
|---|---|
| `logit_fidelity` (**gated ≥ 0.99**) | 1 − relative L2 error of the device's logits against a CPU fp32 reference, worst case over modes and batch sizes |
| `token_agreement` | fraction of real (unpadded) tokens whose predicted label matches the CPU reference |
| `<mode>_first_call_s_b<B>` | the first request at that shape, where TorchNeuron compiles |
| `<mode>_p50_ms_b<B>`, `_p95_ms_b<B>` | per-request latency after warm-up, end to end: forward pass plus copying the predicted labels back to the host |
| `<mode>_seq_per_s_b<B>` | sequences per second at the median latency |

It runs in **fp32** (`autocast_bf16=False`) because it's judged on fidelity, and bf16 trades fidelity
for speed. Without `SERVE_CHECKPOINT` the classification head is randomly initialized from a fixed
seed: fidelity and latency are still meaningful, but the labels aren't.

## The serving lessons

- **Fix every shape.** TorchNeuron's `torch.compile` needs static shapes (`dynamic=False`), and every
  new input shape compiles its own graph, in eager mode too. Pad each text to `max_length`, and pad
  each request's batch up to one of a few fixed sizes ("buckets"). The HTTP server does both and warms
  every bucket before it takes traffic, so no request ever triggers a compile.
- **Pay the compile before traffic.** The first call at a shape is slow; warm up at startup.
  TorchNeuron keeps compiled graphs in `TORCH_NEURONX_NEFF_CACHE_DIR` (a local directory, default
  `/tmp/neff_cache`), so a restart on the same box reuses them.
- **Measure eager vs `torch.compile`.** Which one is faster depends on the model and batch size; this
  example reports both instead of assuming.

## Status

✅ **Hardware-validated** on `trn2.3xlarge`, Neuron 2.34 (torch-neuronx 2.14.3.1, neuronx-cc 2.29,
fp32, 2026-12-09; 71 s for the whole run):

| | eager | `torch.compile` |
|---|---:|---:|
| first call, batch 1 / 8 | 5.9 s / 5.0 s | 20.6 s / 22.5 s |
| p50 latency, batch 1 | 14.9 ms | **2.8 ms** |
| p50 latency, batch 8 | 26.9 ms | **7.9 ms** |
| throughput at p50, batch 8 | 298 seq/s | **1018 seq/s** |

`logit_fidelity` 0.999999 against the CPU fp32 reference (max abs logit difference 3e-6), and every
real token's predicted label matched it. p95 sat within 2% of p50 in every case. Compiled is about
5× faster per request at batch 1 and 3.4× at batch 8, for a first call about 4× slower. Pay it once
at startup, as the HTTP server does. See [`VALIDATED.md`](../../VALIDATED.md).
