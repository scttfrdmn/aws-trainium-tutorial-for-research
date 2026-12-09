# Quick Start Guide

## Who this is for & what you'll get

**Before you start, you should have:**
- An AWS account with access to Trainium/Inferentia instances (and permission to launch EC2).
- Working Python knowledge and basic familiarity with PyTorch + Hugging Face `transformers`.
- Comfort on the command line. No prior Neuron/Trainium experience required.

**By the end of this quick start, you'll be able to:**
- Set up the repo and cost guardrails.
- Run the validated biomedical-NER example on CPU (smoke) and understand what a real Trainium run does.
- Know where to go next (the full tutorial, the best-practices chapter, the validation harness).

**Versions:** this tutorial targets **Neuron SDK 2.34** (latest, released November 30, 2026) and
**Python 3.12** via **uv** (the one supported version, pinned in `.python-version`). The default path
is **TorchNeuron** (`torch-neuronx` 2.14, PyTorch 2.14), AWS's native PyTorch backend: public beta as
of 2.34, Trn2/Trn3 only. Every example defaults to `device="auto"`: TorchNeuron if it's available,
else PyTorch/XLA, else CPU, with one log line saying which. **PyTorch/XLA** (`torch-neuronx
2.9.0.2.15`, unchanged since 2.31) is optional, and the only path on Trn1. AWS no longer supports it
for training (since Neuron 2.30): it still works but gets no fixes, so Trn1 has no AWS-supported
training path on current Neuron. TorchNeuron results are validated on Neuron 2.34 (6 of 7;
antibody misses its gate there, #155) and 2.33; PyTorch/XLA results on 2.33. See [Running on TorchNeuron](main_tutorial_doc.md#running-on-torchneuron) and
[TorchNeuron vs XLA](../VERSION_MATRIX.md#-the-pytorch-path-torchneuron-by-default-xla-optional).

## Installation

```bash
# Clone the repository
git clone https://github.com/scttfrdmn/aws-trainium-tutorial-for-research
cd aws-trainium-tutorial-for-research

# Install with uv (this repo standardizes on uv + Python 3.12)
make install-dev

# Neuron SDK (run this ON a Neuron instance — not your laptop). On a Neuron DLAMI (the AWS Deep
# Learning AMI with Neuron preinstalled) the bundled venv already has it. On the multi-framework
# DLAMI it's /opt/aws_neuronx_venv_torch_neuronx_* (_2_14_3_1 on 2.34):
#   source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
make install-neuron         # TorchNeuron (default; Trn2/Trn3)
# make install-neuron-xla   # or, in a separate venv: optional PyTorch/XLA (Trn1; optimum-neuron examples)
#                           # AWS no longer supports PyTorch/XLA for training (since Neuron 2.30)
```

## First Steps

### 1. Set up cost controls (do this first)

```bash
python scripts/setup_budget.py --limit 500 --email your-email@university.edu
```

### 2. Configure AWS

```bash
aws configure
python scripts/cost_monitor.py     # sanity-check credentials + spend
```

### 3. Run the reference example on CPU (free)

Before spending anything on hardware, run the **validated** example's smoke path on your laptop —
it proves the code works end to end:

```bash
NER_SMOKE=1 python examples/use_cases/biomedical_ner.py
```

F1 will be near zero (tiny subset, 1 epoch) — that's expected; this step tests plumbing, not
accuracy. See [`examples/use_cases/biomedical_ner.md`](../examples/use_cases/biomedical_ner.md).

### 4. Launch a real, auto-terminating instance (optional, costs money)

The default is a `trn2.3xlarge` running TorchNeuron, inside an EC2 Capacity Block you've bought; read
[Using Trn2](#using-trn2) below first. The cheaper alternative is a `trn1.2xlarge` on spot, running
PyTorch/XLA.

```bash
# Default: trn2.3xlarge (TorchNeuron) in your Capacity Block. Auto-terminates at --max-hours, or
# ~30 min before the block ends (AWS reclaims it then), whichever comes first:
python scripts/ephemeral_instance.py --name "test-experiment" --max-hours 2 \
    --region ap-southeast-4 --capacity-reservation-id cr-...

# Cheaper alternative: trn1.2xlarge on spot, PyTorch/XLA (TorchNeuron doesn't run on Trn1; AWS no
# longer supports XLA training, since Neuron 2.30, but it still runs):
python scripts/ephemeral_instance.py --name "test-experiment" --instance-type trn1.2xlarge --max-hours 2
```

The script resolves the current Neuron DLAMI from SSM (multi-framework for Trn2, PyTorch 2.9 for Trn1)
and activates its venv, so the examples' `device="auto"` finds TorchNeuron on Trn2 and PyTorch/XLA on
Trn1. AWS stopped publishing the PyTorch 2.9 DLAMI after Neuron 2.32; its SSM parameter is frozen at
a 20260813 build, which still has the unchanged `torch-neuronx` 2.9.0.2.15 stack. A Capacity Block
launch is prepaid: you've paid for the block whether or not the instance runs. Without
`--capacity-reservation-id`, a Trn2 launch usually fails on capacity, and the script prints how to find
and buy a block.

### 5. Validate on real hardware (optional)

The harness launches an instance, runs the example, captures provenance, and self-terminates. Its
defaults are the TorchNeuron path: `--instance trn2.3xlarge --region ap-southeast-4 --backend neuron`.

```bash
python -m validation.run_on_hardware --example ner_biomedical     # dry run (prints the plan, launches nothing)

# Trn1 / PyTorch/XLA instead (unsupported by AWS for training since 2.30, but it runs):
# --backend xla and the <key>_xla entry
python -m validation.run_on_hardware --instance trn1.2xlarge --region us-east-2 \
    --backend xla --bootstrap --example ner_biomedical_xla        # dry run; add --yes to launch (spot)
```

On Trn2, add `--yes` only together with a Capacity Block (next section): spot and on-demand Trn2
requests didn't get capacity in our tests.

<a id="using-trn2"></a>
### Using Trn2

**`trn2.3xlarge` is the default instance.** It runs TorchNeuron, this tutorial's default path.
[`VALIDATED.md`](../VALIDATED.md) shows 6 of the 7 single-device examples passing on it on
TorchNeuron with Neuron 2.34, including the `serve_ner` serving example (`antibody_affinity_slm`
passed on 2.33 but misses its mean gate on 2.34, #155), and all 6 on the
optional PyTorch/XLA path across `trn1.2xlarge` and `trn2.3xlarge`. What to know before you plan a Trn2
run:

- **Sizes:** `trn2.3xlarge` (1 Trainium2 chip, 4 logical NeuronCores at LNC=2, 96 GB HBM, 12 vCPU)
  and `trn2.48xlarge` (16 chips).
- **Regions are sparse.** For this project's account, `trn2.48xlarge` was offered only in
  `us-east-2` and `trn2.3xlarge` only in `sa-east-1` and `ap-southeast-4`; `us-east-1` offered no
  Trn2. Check what your account sees before planning.
- **Spot and on-demand may not get you an instance.** In Sept–Oct 2026, every spot and on-demand Trn2
  request we made, in every offered AZ, returned `InsufficientInstanceCapacity`. That includes a
  spot-retry watcher that ran for 12 hours. Spot prices for `trn2.3xlarge` were *observed* at about
  $6–8/hr when listed, but the capacity wasn't there. Check
  [current pricing](https://aws.amazon.com/ec2/pricing/).
- **EC2 Capacity Blocks for ML worked.** You buy a block ahead of time for a fixed window. For
  example, a ~14 h `trn2.3xlarge` block in `ap-southeast-4` cost **$32.07 prepaid
  (non-refundable)**, and a `trn2.48xlarge` block in `us-east-2` for the same window was quoted at
  about $514. In later searches the shortest `trn2.3xlarge` block offered was 17 h, at about $32–54
  per block. **AWS starts reclaiming the instance before the block ends** (we saw it ~30 min
  early), so finish your work and copy results off well before the end time.

**Find and buy a block** (the same commands `scripts/ephemeral_instance.py` prints after a capacity
error):

```bash
aws ec2 describe-capacity-block-offerings --region ap-southeast-4 \
    --instance-type trn2.3xlarge --instance-count 1 --capacity-duration-hours 24
aws ec2 purchase-capacity-block-offering --region ap-southeast-4 \
    --capacity-block-offering-id <offering-id> --instance-platform Linux/UNIX   # prepaid, non-refundable
```

Once the block is active, launch into it as in step 4 (`--region` and `--capacity-reservation-id`).
To run the validation harness inside the block, pass its reservation ID and AZ:

```bash
python -m validation.run_on_hardware --instance trn2.3xlarge --region ap-southeast-4 \
    --az <block-az> --capacity-reservation-id cr-... --launcher awscli --bootstrap \
    --example ner_biomedical          # dry run; add --yes to launch
```

`--bootstrap` clones the repo on the bare DLAMI and activates its TorchNeuron venv. See
`python -m validation.run_on_hardware --help` for the other flags.

**TorchNeuron is AWS public beta** as of Neuron 2.34. Measured on NER on this instance (Neuron
2.33), its warm throughput was 199.5 samples/s eager vs 228.5 on PyTorch/XLA, at about the same F1.
Eager mode compiles each op and each new shape on first use. The S3 compile cache
(`NEURON_COMPILE_CACHE_URL`) had no effect on it, because TorchNeuron ignores that variable: its NEFF
cache is the local directory `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`). See
[Running on TorchNeuron](main_tutorial_doc.md#running-on-torchneuron).

**`trn1.2xlarge` is the cheaper alternative.** It's usually available on spot (about $0.40/hr,
illustrative) but runs only PyTorch/XLA, since TorchNeuron doesn't support Trn1. AWS no longer
supports PyTorch/XLA for training (since Neuron 2.30): it still works, and is validated here on
Neuron 2.33, but it gets no fixes. The examples' `device="auto"` picks XLA there, so the same
commands work. In the harness, use `--backend xla` and the `<key>_xla` entries (step 5). PyTorch/XLA
is also what `qwen3_lora` and `tp_full_finetune` (optimum-neuron) and the Inf2 serving pipeline need,
on any instance.

## Cost monitoring

```bash
make monitor-costs        # cost report
make emergency-shutdown   # terminate all ML instances if something runs away
```

## Next steps

1. Read the [complete tutorial](main_tutorial_doc.md).
2. Read [Trainium development best practices](trainium_development_best_practices.md) — the
   bf16, static-shape and compile-cost lessons that save you hours (they apply to both paths; the
   S3 compile-cache advice is for PyTorch/XLA).
3. Explore the [use-case examples](../examples/use_cases/) and the
   [validation harness](../validation/README.md).

## Getting help

- [Neuron tools & debugging](neuron_tools_and_debugging.md) — the symptom→tool table for
  "it nans / won't compile / is slow / lands ops on CPU".
- The runnable [debugging walkthrough](../examples/debugging/) — reproduces the three classic
  failures (bf16 `nan`, recompile storm, silent CPU fallback) with diagnosis + fix.
- Open an issue on [GitHub](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues).
