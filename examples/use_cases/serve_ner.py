#!/usr/bin/env python3
"""Serve the NER token classifier on Trainium2/3 with TorchNeuron (issue #25).

The train→serve pipeline in ``examples/complete_workflow`` serves on Inf2 through
``torch_neuronx.trace()``, the PyTorch/XLA inference path. That path ended on Trn2/Trn3 in Neuron
2.34, and vLLM Neuron (GA in 2.34) serves LLMs only: its pooling support is ``embed``, with no
``classify``/``token_classify``. For a fine-tuned BERT-style classifier on Trn2/Trn3, AWS's
recommendation is plain TorchNeuron: eager ``.to("neuron")`` or ``torch.compile(backend="neuron")``.
This example does exactly that, and measures it:

  * **fidelity** -- the device's logits against a CPU fp32 reference (``logit_fidelity`` =
    1 - relative L2 error; the gated metric), plus token-level argmax agreement;
  * **latency** -- p50/p95 per request at fixed batch sizes, timed end to end (forward plus copying
    the predicted labels back to the host, which is what a server returns);
  * **first call** -- the cost of the first request, which is where TorchNeuron compiles.

Shapes are fixed (``padding="max_length"``; requests padded up to a few batch-size buckets), because
TorchNeuron's ``torch.compile`` needs static shapes (``dynamic=False``) and every new shape compiles
its own graph -- in eager mode too.

The model is ``bert-base-cased`` with the NER example's label set. Pass ``checkpoint`` (a directory
written by ``save_pretrained``, e.g. from your own fine-tune) to serve trained weights; without it
the head is randomly initialized from ``seed``, which is fine for fidelity and latency but not for
the labels' meaning.

    # Laptop smoke (CPU; tiny model; timings are not meaningful):
    SERVE_SMOKE=1 python examples/use_cases/serve_ner.py

    # On a Trn2/Trn3 instance, in the TorchNeuron venv (the real measurement):
    python examples/use_cases/serve_ner.py

    # ...then keep serving over HTTP (stdlib server; POST {"texts": [...]} to /predict):
    SERVE_PORT=8080 python examples/use_cases/serve_ner.py
"""

from __future__ import annotations

# Allow `python examples/use_cases/<this>.py` as well as `-m`/the harness: put the repo root on
# sys.path so the `examples.use_cases.*` imports below resolve when run as a plain script.
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_ROOT = str(_Path(__file__).resolve().parents[2])
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import json
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

# The NER example's NCBI-disease label set (IOB2).
LABELS = ("O", "B-Disease", "I-Disease")

# Request texts for the measurement (written for this example; no dataset download).
SAMPLE_TEXTS = (
    "Germline mutations in BRCA1 are associated with hereditary breast and ovarian cancer.",
    "Patients with cystic fibrosis frequently develop chronic lung infections.",
    "The study enrolled adults with type 2 diabetes and early diabetic nephropathy.",
    "Ataxia-telangiectasia is a rare neurodegenerative disorder.",
    "No association was found between the variant and Alzheimer disease.",
    "Duchenne muscular dystrophy is caused by mutations in the dystrophin gene.",
    "Familial hypercholesterolemia increases the risk of coronary artery disease.",
    "The cohort included children with acute lymphoblastic leukemia.",
)


@dataclass
class ServeConfig:
    """Knobs for the serving measurement."""

    # "auto" (default: TorchNeuron if available, else PyTorch/XLA, else CPU) | "neuron" | "xla" |
    # "cpu" | "cuda"
    device: str = "auto"
    model_name: str = "bert-base-cased"
    checkpoint: str | None = (
        None  # a save_pretrained() directory to serve instead of model_name
    )
    # fp32 by default: serving is judged on fidelity to the CPU reference, and bf16 trades that away.
    autocast_bf16: bool = False
    max_length: int = 128  # every request is padded to this (static shapes)
    batch_sizes: tuple[int, ...] = (1, 8)  # the buckets requests are padded up to
    warmup_iters: int = 3  # after the first (compiling) call
    timed_iters: int = 20
    seed: int = 0


def _load(cfg: ServeConfig):
    """Tokenizer + eval-mode token classifier (fp32, on CPU)."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(
        cfg.seed
    )  # a randomly-initialized head must be the same every run
    source = cfg.checkpoint or cfg.model_name
    tokenizer = AutoTokenizer.from_pretrained(source)
    kwargs: dict[str, Any] = {"attn_implementation": "eager"}
    if not cfg.checkpoint:
        kwargs.update(
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id={label: i for i, label in enumerate(LABELS)},
            # Our head replaces any head the base checkpoint ships (seeded random init).
            ignore_mismatched_sizes=True,
        )
    model = AutoModelForTokenClassification.from_pretrained(source, **kwargs)
    return tokenizer, model.eval()


def _encode(tokenizer, texts, max_length: int):
    return tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def _bucket(n: int, sizes: tuple[int, ...]) -> int:
    """The smallest configured batch size that fits ``n`` requests (else the largest)."""
    return next((s for s in sorted(sizes) if s >= n), max(sizes))


def _texts_for(batch: int) -> list[str]:
    return [SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)] for i in range(batch)]


def _on(enc, device) -> dict:
    """The encoded batch on ``device`` (explicitly, on every backend including XLA)."""
    return {k: v.to(device) for k, v in enc.items()}


def _request(fwd, amp, x):
    """One request end to end: forward, then the predicted labels copied back to the host."""
    import torch

    with torch.no_grad(), amp():
        logits = fwd(**x).logits
    return logits, logits.argmax(-1).cpu()


def run(config: dict | None = None) -> dict[str, Any]:
    """Measure TorchNeuron serving: fidelity vs CPU fp32, first-call cost, and p50/p95 latency."""
    import torch

    from examples.use_cases._device import resolve_device, wrap_model

    cfg = ServeConfig(
        **{k: v for k, v in (config or {}).items() if hasattr(ServeConfig, k)}
    )
    cfg.batch_sizes = tuple(cfg.batch_sizes)
    device, backend = resolve_device(cfg.device)
    if backend == "cpu":
        print("   (CPU run: fidelity is trivially 1.0 and timings are NOT meaningful.)")
    print(
        f"🛰  NER serving | model={cfg.checkpoint or cfg.model_name} | device={backend} | "
        f"max_length={cfg.max_length} | batches={cfg.batch_sizes}"
    )
    tokenizer, model = _load(cfg)

    # CPU fp32 reference logits, computed before the model moves to the device.
    inputs = {
        b: _encode(tokenizer, _texts_for(b), cfg.max_length) for b in cfg.batch_sizes
    }
    with torch.no_grad():
        ref = {b: model(**inputs[b]).logits for b in cfg.batch_sizes}

    model = model.to(device)
    metrics: dict[str, Any] = {"backend": backend}
    fidelities, agreements, max_diffs = [], [], []
    # torch.compile(backend="neuron") only exists on TorchNeuron; elsewhere only eager is measured.
    for mode in ("eager", "compile") if backend == "neuron" else ("eager",):
        fwd, amp = wrap_model(
            model, backend, compile=(mode == "compile"), autocast_bf16=cfg.autocast_bf16
        )
        for b in cfg.batch_sizes:
            x = _on(inputs[b], device)
            t0 = time.perf_counter()
            # First call: TorchNeuron compiles here (eager: per op and shape; compiled: the graph).
            logits, _ = _request(fwd, amp, x)
            metrics[f"{mode}_first_call_s_b{b}"] = round(time.perf_counter() - t0, 3)
            for _ in range(cfg.warmup_iters):
                _request(fwd, amp, x)
            lat_ms = []
            for _ in range(cfg.timed_iters):
                t0 = time.perf_counter()
                logits, _ = _request(fwd, amp, x)
                lat_ms.append((time.perf_counter() - t0) * 1e3)
            lat_ms.sort()
            p50 = statistics.median(lat_ms)
            p95 = lat_ms[min(len(lat_ms) - 1, round(0.95 * (len(lat_ms) - 1)))]
            metrics[f"{mode}_p50_ms_b{b}"] = round(p50, 3)
            metrics[f"{mode}_p95_ms_b{b}"] = round(p95, 3)
            metrics[f"{mode}_seq_per_s_b{b}"] = (
                round(b / (p50 / 1e3), 2) if p50 else 0.0
            )

            got = logits.float().cpu()
            err = torch.linalg.vector_norm(got - ref[b]) / torch.linalg.vector_norm(
                ref[b]
            )
            mask = inputs[b]["attention_mask"].bool()
            agree = (got.argmax(-1)[mask] == ref[b].argmax(-1)[mask]).float().mean()
            fidelities.append(1.0 - float(err))
            agreements.append(float(agree))
            max_diffs.append(float((got - ref[b]).abs().max()))
            print(
                f"  {mode:7s} b={b:<2d} first={metrics[f'{mode}_first_call_s_b{b}']:8.2f}s  "
                f"p50={p50:8.2f} ms  p95={p95:8.2f} ms  fidelity={fidelities[-1]:.6f}  "
                f"agree={agreements[-1]:.4f}"
            )

    metrics.update(
        logit_fidelity=round(min(fidelities), 6),
        token_agreement=round(min(agreements), 6),
        max_abs_logit_diff=round(max(max_diffs), 6),
        torch_compile=1.0 if backend == "neuron" else 0.0,
    )
    return metrics


def serve(
    config: dict | None = None, port: int = 8080, host: str = "127.0.0.1"
) -> None:
    """Keep the compiled model up behind a minimal HTTP endpoint (``POST /predict``).

    Each request's batch is padded up to a configured bucket size (and every text to
    ``max_length``), so the server only ever runs the shapes it warmed up -- no compiles at request
    time. Requests larger than the biggest bucket are split. stdlib only; a teaching sketch, not a
    production server: no auth or TLS, so it listens on localhost unless ``host`` says otherwise
    (``SERVE_HOST=0.0.0.0`` exposes it on every interface; put a real server in front first).
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from examples.use_cases._device import resolve_device, wrap_model

    cfg = ServeConfig(
        **{k: v for k, v in (config or {}).items() if hasattr(ServeConfig, k)}
    )
    cfg.batch_sizes = tuple(cfg.batch_sizes)
    device, backend = resolve_device(cfg.device)
    tokenizer, model = _load(cfg)
    fwd, amp = wrap_model(
        model.to(device), backend, compile=True, autocast_bf16=cfg.autocast_bf16
    )
    id2label = model.config.id2label

    def predict(texts: list[str]) -> list[list[dict[str, str]]]:
        out: list[list[dict[str, str]]] = []
        top = max(cfg.batch_sizes)
        for start in range(0, len(texts), top):
            chunk = texts[start : start + top]
            padded = chunk + [""] * (_bucket(len(chunk), cfg.batch_sizes) - len(chunk))
            enc = _encode(tokenizer, padded, cfg.max_length)
            _, ids = _request(fwd, amp, _on(enc, device))
            for row in range(len(chunk)):
                tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][row])
                keep = enc["attention_mask"][row].bool()
                out.append(
                    [
                        {"token": t, "label": id2label[int(i)]}
                        for t, i, k in zip(tokens, ids[row], keep, strict=True)
                        if k and t not in tokenizer.all_special_tokens
                    ]
                )
        return out

    for b in cfg.batch_sizes:  # warm every bucket before taking traffic
        predict(_texts_for(b))
    print(
        f'🛰  serving on {host}:{port} (device={backend}); POST {{"texts": [...]}} to /predict'
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if self.path != "/predict":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload = json.dumps({"entities": predict(list(body["texts"]))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main() -> None:
    """CLI entrypoint; SERVE_SMOKE runs a tiny CPU configuration.

    SERVE_DEVICE picks the backend (auto | neuron | xla | cpu | cuda), SERVE_CHECKPOINT serves a
    save_pretrained() directory, and SERVE_PORT keeps the model up over HTTP after measuring
    (on localhost; SERVE_HOST picks another interface).
    """
    cfg: dict[str, Any] = {}
    if os.environ.get("SERVE_SMOKE"):
        cfg = {
            "device": "cpu",
            "model_name": "hf-internal-testing/tiny-random-bert",
            "batch_sizes": (1, 2),
            "warmup_iters": 1,
            "timed_iters": 3,
        }
    if os.environ.get("SERVE_DEVICE"):
        cfg["device"] = os.environ["SERVE_DEVICE"]
    if os.environ.get("SERVE_CHECKPOINT"):
        cfg["checkpoint"] = os.environ["SERVE_CHECKPOINT"]
    print(json.dumps(run(cfg), indent=2))
    if os.environ.get("SERVE_PORT"):
        serve(
            cfg,
            port=int(os.environ["SERVE_PORT"]),
            host=os.environ.get("SERVE_HOST", "127.0.0.1"),
        )


if __name__ == "__main__":
    main()
