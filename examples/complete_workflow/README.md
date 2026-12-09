# Train on Trainium → serve on Inferentia (end-to-end pipeline)

> **XLA path (Trn1 → Inf2).** Unlike the other examples, which run on TorchNeuron by default, this
> pipeline uses PyTorch/XLA end to end: it trains on Trn1 (`trn1.32xlarge` by default) and serves on
> Inf2 with `torch_neuronx.trace()`, both XLA-only. For Trn2/Trn3, see the TorchNeuron serving
> example [`serve_ner.py`](../use_cases/serve_ner.md) (hardware validation pending,
> [issue #25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)).
>
> **Training is on an unsupported stack; serving is in maintenance mode.** AWS hasn't supported
> PyTorch/XLA for training on Trainium since Neuron 2.30 (it still works, without fixes), and Trn1
> has no AWS-supported training path on current Neuron. The serving side, `torch_neuronx.trace()` on
> Inf2/Trn1, has been in maintenance mode (critical fixes only) since Neuron 2.31.

> **Assumed knowledge:** you've run the [biomedical NER example](../use_cases/biomedical_ner.py) and
> its optional PyTorch/XLA path (`NER_DEVICE=xla`), so the XLA training path is familiar, and read the
> [best-practices chapter](../../docs/trainium_development_best_practices.md).
> **What you'll get:** the *shape* of a real research deployment — train on Trainium, compile once
> for inference, serve on Inferentia — and the one boundary people get wrong (training vs inference
> graphs). This is a **template to adapt**, not a validated single-file example.

This is the tutorial's **"train then serve"** example, the last row of the
[choose-your-path guide](../../docs/choose_your_path.md). It orchestrates two EC2 phases:

1. **Train** on a Trainium instance using the XLA lazy-tensor path (`xm.xla_device()`,
   `xm.optimizer_step()`, `xm.mark_step()`), with a cost monitor logging spend every 5 min.
2. **Compile + serve** on an Inferentia instance: the trained checkpoint is
   `torch_neuronx.trace()`-d **once** into a frozen inference graph and served behind a small Flask
   `/predict` endpoint, again with cost tracking.

## ⚠️ Illustrative orchestration — read it, adapt it, don't run it blind

Unlike the [validated examples](../use_cases/), this one **launches real, billable EC2 instances**
and serves an **unauthenticated** endpoint, and it trains on a **placeholder dataset** (a `train.csv`
you supply in an S3 tarball). It is intentionally **not** in the validation harness — the harness
validates single-device `run(config)` examples; this is a multi-instance workflow. Every cost and
latency number it prints is an **estimate**.

So running it does nothing dangerous by default:

```bash
# DRY RUN (default) — explains what it would do + the cost/auth caveats, launches nothing:
python examples/complete_workflow/trainium_to_inferentia_pipeline.py

# Actually run it (launches instances — costs money). Supply your own bucket + dataset:
python examples/complete_workflow/trainium_to_inferentia_pipeline.py --run \
    --bucket my-ml-bucket --dataset-path s3://my-ml-bucket/data.tar.gz
```

## The one lesson: training graph ≠ inference graph

| Phase | Path | Key call |
|---|---|---|
| **Train** (Trainium) | XLA lazy tensors — gradients flow | `xm.optimizer_step()` + `xm.mark_step()` |
| **Serve** (Inferentia) | a **frozen** compiled graph — no gradients | `torch_neuronx.trace(model, example_inputs)` once |

You **cannot backprop through a traced graph** — `trace()` produces an inference-only artifact.
Tracing during training is the classic mistake; this example keeps the boundary explicit (train on
device, then reload best weights on CPU and trace once for serving).

## Cost numbers are illustrative

All `$/hr` rates live in one labeled table — `ILLUSTRATIVE_HOURLY_USD` at the top of the script —
and the comparison report derives every figure from it (no hand-typed savings percentages). They're
rough, region- and time-dependent estimates, **not** quotes or measured results. Confirm current
pricing at the [AWS pricing pages](https://aws.amazon.com/ec2/pricing/) before budgeting.

## Platform note (Neuron 2.34, December 2026)

AWS positions **Trainium2 for both training and inference**, and NxD Inference dropped Inf2/Trn1
support in Neuron 2.29. This example serves on **Inf2** to show the classic train-Trn/serve-Inf
split. `torch_neuronx.trace()` is the **PyTorch/XLA inference** path, which AWS ended on
**Trn2/Trn3 in Neuron 2.34** (NxD Inference ended there too). It remains the serving path on
**Inf2/Trn1**, which is what this example uses, in maintenance mode since Neuron 2.31. On Trn2/Trn3
the alternative for a BERT classifier like this one is TorchNeuron, eager or
`torch.compile(backend="neuron")`, still AWS public beta in Neuron 2.34. That path is
[`serve_ner.py`](../use_cases/serve_ner.md), a separate example (hardware validation pending,
[issue #25](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/25)). vLLM Neuron
(0.32.0.1.3.0, GA for LLMs in Neuron 2.34) isn't an option either: its pooling support is `embed`
only, with no `classify` or `token_classify`, so it can't serve this sequence classifier or the NER
example's token classifier. See the
[Inferentia vs Trn2 decision guide](../../VERSION_MATRIX.md#-when-to-use-inferentia2-vs-trainium2-for-inference).
