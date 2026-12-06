# Hardware Validation Harness

This directory holds the machinery that keeps one promise: **every tutorial example is proven to
run on real AWS Neuron hardware**, with the proof captured as a provenance artifact rather than a
hand-typed claim. The current status table is [`/VALIDATED.md`](../VALIDATED.md).

## How it works

```
registry.py           catalog of validatable examples + pass thresholds + backend
provenance.py         result schema + environment capture (SDK/instance/commit/metrics/backend)
launcher.py           spawn|awscli launcher (auto-terminate + cost ceiling)
run_on_hardware.py    orchestrator (local launch  OR  --in-instance execution)
render_status.py      results/*.json  ->  /VALIDATED.md
torchneuron_smoke.py  TorchNeuron stack check (not an example; not counted in VALIDATED.md)
torchneuron_facts.py  probe that records observed TorchNeuron behaviour (compiles, cache, fallbacks)
results/              captured provenance artifacts (local; gitignored by the repo's *.json rule)
logs/                 raw run logs (gitignored)
```

The artifacts in `results/` aren't committed. [`/VALIDATED.md`](../VALIDATED.md), rendered from them
by `render_status.py`, is the committed record; each of its rows names the instance, SDK,
`torch-neuronx` build and commit of the run behind it.

An example is **validatable** when it exposes `def run(config: dict) -> dict[str, float]`, returning
its metrics plus `"backend"`, the device backend that actually ran. The harness imports it, runs it,
times it, checks that it ran on its registry entry's backend, and checks the returned metrics against
the registry thresholds (`metric >= min`).

## Backends and registry keys

TorchNeuron is the default path; PyTorch/XLA is optional (the only path on Trn1). AWS no longer
supports PyTorch/XLA for training (since Neuron 2.30): the `<key>_xla` entries still run, and are
validated on Neuron 2.33.38, but that stack gets no fixes. `--backend` picks one per launch, because
the two need different venvs:

| `--backend` | Runs | Typical instance | DLAMI and its venv | Venv guard |
|---|---|---|---|---|
| `neuron` (default) | the plain keys | `trn2.3xlarge` (the `--instance` default) | multi-framework; `/opt/aws_neuronx_venv_torch_neuronx_*` (`_2_14_3_1` on 2.34) | `torch.neuron.is_available()` |
| `xla` | the `<key>_xla` keys | `trn1.2xlarge` (pass `--instance`), or a Trn2 | PyTorch 2.9 (not published since 2.32; its SSM parameter is frozen at a 20260813 build); `/opt/aws_neuronx_venv_pytorch_2_9*` | `torch_xla` + `torch_neuronx` import |

`--backend` selects the `--all` set, the venv guard, the DLAMI and the `--create-venv` stack. A local
launch refuses keys from the other backend.

**Key naming** (`registry.py`):
- **Plain keys** (`ner_biomedical`, `satellite_landcover`, `cv_utilization_spike`, `distill_ner_slm`,
  `antibody_affinity_slm`, `crystal_cif_slm`) are the TorchNeuron defaults. VALIDATED.md's coverage
  line counts these.
- **`<key>_xla`** (e.g. `ner_biomedical_xla`) is the same example on PyTorch/XLA, derived from the
  default entry. It has its own coverage line.
- **Extras** (`ner_biomedical_compile`, `cv_utilization_spike_eager`, `antibody_affinity_slm_bf16`)
  are other TorchNeuron configurations, listed for comparison but not counted.
- **torchrun examples** (`qwen3_lora`, `ddp_ner`, `tp_full_finetune`) are validated by manual
  launch and recorded in their own table.
- **Legacy keys:** artifacts written before #121 used `<key>_torchneuron` keys, or no `variant` at
  all for the then-default XLA runs. `registry.canonical_key` maps them onto today's keys (via
  `registry.LEGACY_KEYS`, e.g. `ner_biomedical_torchneuron` → `ner_biomedical`), so old evidence still
  renders.

**Backend check.** The harness records the backend each run reports in its artifact. A full run whose
backend differs from its entry's (e.g. a TorchNeuron entry that fell back to CPU) is ❌ failed.

**Seeds.** Entries with `default_seeds` run once per seed; `antibody_affinity_slm` uses seeds 1–5 and
is gated on the mean. `--seeds N …` overrides. The harness's exit code follows the same mean gate as
VALIDATED.md (#144): a full sweep passes when the mean of that run's seed artifacts meets the threshold,
even if single seeds miss it, and fails when the mean doesn't. If a seed's artifact is missing (e.g. its
child process crashed), the per-run outcomes stand. Seeded TorchNeuron results from Neuron 2.34 aren't
bit-comparable with 2.33: its random streams changed for the default seed and for seeds ≥ 2^24.

## Usage

```bash
# 1) From your workstation — see exactly what would launch (no cost). Defaults: --instance
#    trn2.3xlarge --region ap-southeast-4 --backend neuron (TorchNeuron):
python -m validation.run_on_hardware --example ner_biomedical

# 2) Launch for real on Trn2, inside a purchased EC2 Capacity Block (spot and on-demand Trn2 didn't get
#    capacity in our tests; add --region if your block isn't in ap-southeast-4). --bootstrap clones the
#    repo on the bare DLAMI and activates its TorchNeuron venv. Needs AWS creds:
python -m validation.run_on_hardware --capacity-reservation-id cr-... --az <block-az> \
    --bootstrap --example ner_biomedical --yes

# 2b) Optional PyTorch/XLA path on Trn1 (spot + auto-terminate + --cost-limit). With --backend xla,
#     --cache-url points NEURON_COMPILE_CACHE_URL at S3 so compiled XLA graphs survive throwaway
#     instances (see best-practices §1b). AWS no longer supports XLA training (since 2.30); it runs.
python -m validation.run_on_hardware --instance trn1.2xlarge --region us-east-2 --backend xla \
    --bootstrap --example ner_biomedical_xla --cache-url s3://my-bucket/neuron-cache --yes

# 3) On a Neuron instance — run examples and write artifacts:
python -m validation.run_on_hardware --in-instance --all                 # Trn2, TorchNeuron venv active
python -m validation.run_on_hardware --in-instance --all --backend xla   # PyTorch/XLA venv active (e.g. Trn1)

# 4) Regenerate the status table:
python -m validation.render_status            # writes /VALIDATED.md
python -m validation.render_status --check    # exit 1 if anything is unvalidated (CI gate)
```

Other launch flags (see `--help`):
- With `--bootstrap`, `--venv PATH` activates a specific venv, and `--create-venv` builds it with the
  backend's stack (e.g. `--backend xla` on the 2.33/2.34 multi-framework DLAMI, which has no XLA venv).
- `--cache-url` sets the compile cache for the run, per backend:
  - `--backend xla`: `NEURON_COMPILE_CACHE_URL`. An `s3://` URL persists compiled graphs across
    instances.
  - `--backend neuron`: `TORCH_NEURONX_NEFF_CACHE_DIR`, TorchNeuron's NEFF cache, which is a local
    directory (default `/tmp/neff_cache`). Pass a path; an `s3://` URL is rejected. TorchNeuron
    ignores `NEURON_COMPILE_CACHE_URL`, which is why it had no effect in our earlier tests.
- `--results-s3 s3://…` with `--iam-instance-profile` copies artifacts back from a self-terminating
  instance.
- `--image-id` pins an AMI instead of the SSM-resolved DLAMI.

## Launcher: spawn vs awscli

The harness prefers [`spawn`](https://github.com/spore-host/spawn)
when it's installed (launch + lifecycle + guaranteed auto-terminate + `--cost-limit`), and falls
back to raw `aws ec2 run-instances` otherwise — so it stays runnable without spore.host tools.
Choose explicitly with `--launcher spawn|awscli|auto`.

> Trn2 single-device (`trn2.3xlarge`) via `spawn` is pending [spore-host/spawn#205](https://github.com/spore-host/spawn/issues/205);
> until then it uses the awscli launcher.

## Running long jobs on the instance

With spawn, the launcher runs validation inside a **detached tmux session**
(`tmux new-session -d -s validate`); a headless awscli launch (user-data, no tty, which is what Trn2
uses today) runs it inline. Either way output is **unbuffered** (`python3 -u … | tee ~/validate.log`).
This matters:

- **tmux** keeps the run alive across SSH disconnects; re-attach with `tmux attach -t validate`.
- **`-u`** makes epoch/progress prints appear live. Without it, `tee` block-buffers stdout and you
  see *nothing* until the run ends — which looks like a hang on a slow single-NeuronCore run.

To watch progress without holding a connection: `spawn connect <id> -- 'tail -f ~/validate.log'`,
or attach the tmux session. Results land in `validation/results/*.json` regardless.

## Safety

Every launch path enforces **auto-termination** (spawn `--on-complete terminate --ttl`, or awscli
`instance-initiated-shutdown-behavior=terminate` + a `timeout` in user-data) plus a dollar ceiling,
so a failed or hung run cannot leak cost. Nothing is launched without an explicit `--yes`.
A Capacity Block (`--capacity-reservation-id`) is different: you pay for the whole block up front.
AWS reclaims the instance ~30 min before the block ends, so keep `--max-hours` inside the block.
