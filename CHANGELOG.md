# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Project work (milestones, issues, labels) is tracked on
[GitHub](https://github.com/scttfrdmn/aws-trainium-tutorial-for-research) — not in local files.

## [Unreleased]

### Fixed (antibody_affinity_slm learning rate, #155)
- **antibody_affinity_slm trains at `learning_rate=3e-5`** (it was 3e-4).
  - A CPU fp32 reference sweep (seeds 1–10, the same code, packages and seeds as the Neuron 2.34
    runs) scored 0.383 ± 0.104, matching Neuron 2.34's 0.383 ± 0.040. So the gate miss came from
    the config, not from Neuron: full fine-tuning of the ESM-2 encoder at 3e-4 was unstable.
  - Tuned on held-out seeds 101–105 (3e-4 / 1e-4 / 5e-5 / 3e-5 / 2e-5 gave 0.421 / 0.636 / 0.686 /
    0.742 / 0.709), 3e-5 was confirmed once on seeds 1–10: **0.678 ± 0.069**, lowest seed 0.539.
  - The gate stays at a 0.40 mean.
  - **Hardware re-validated** on trn2.3xlarge, Neuron 2.34 (run
    `tn-2.34-20261210T2156Z-antibody-lr3e-5`, commit 9144233): seeds 1–5 averaged **0.689 ± 0.065**,
    with every seed passing on its own. All 7 TorchNeuron examples now pass on 2.34.
  - VALIDATED.md now also groups seed sweeps by code commit, so re-running the same seeds after a
    config change adds a row instead of pooling the two configs.

### Validated (Neuron 2.34 on trn2.3xlarge: 6 of 7 TorchNeuron examples, #147, #25)
- **The run:** harness run `tn-2.34-20261209T1800Z` on the SDK 2.34.0 DLAMI, with torch-neuronx
  2.14.3.1, neuronx-cc 2.29.16866.0 and commit ab4a6a5, on 2026-12-09, in the trnsci window. Every
  artifact records `backend: neuron`. Results:
  - NER: eval_f1 0.850, 141 s
  - satellite: 0.75, 58 s
  - cv spike, compiled: ViT/CNN 2.97, 218 s
  - distill: 0.589, 131 s
  - crystal: inv_ppl 0.5766, 131 s
  - smoke check: passed
- **New: `serve_ner` validated (#25).**
  - Fidelity 0.999999 against CPU fp32.
  - `torch.compile` p50 is 2.8 ms at batch 1 and 7.9 ms at batch 8, against 14.9 ms and 26.9 ms
    eager.
  - The first compiled call takes about 21 s.
- **antibody_affinity_slm misses its mean gate on 2.34** (#155).
  - A pre-registered 10-seed sweep (seeds 6–10 in run `tn-2.34-20261209T2104Z-antibody-s6-10`)
    gave 0.383 ± 0.040 over seeds 1–10, with each half near 0.38.
  - The first 5 seeds gave 0.381 ± 0.032, against 0.430 on 2.33. Rerunning with
    `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0` (run `tn-2.34-20261209T1852Z-antibody-ab`) reproduced
    every seed exactly, so the dynamic kernels aren't the cause.
  - Whether 2.34 really scores lower, or 2.33's 5-seed estimate was high, is open. The gate is
    unchanged.
- **aws-neuron-sdk#1444 still reproduces on neuronx-cc 2.29.** It's the same segfault in
  `Tensorizer/TensorInitialization`, from a CPU-only compile on the 2.34 DLAMI. The follow-up is
  posted upstream with logs; our #23 stays blocked.
- **PyTorch/XLA wasn't rerun.** It's unsupported for training, and its rows stay on Neuron 2.33.
- **VALIDATED.md provenance fixes:**
  - Each hardware run's artifacts live in their own `validation/results/<run-id>/`, read
    recursively, so a new release no longer overwrites the last one's history.
  - Seed sweeps group by instance and Neuron version.
  - The column formerly labelled "Neuron SDK" was always the `neuron-ls` tools version (2.33.38 on
    a 2.33 DLAMI, 2.34.29 in SDK 2.34.0). It's now labelled "Neuron tools", and the docs say
    "Neuron 2.33" instead of "Neuron SDK 2.33.38".
  - A new line states the latest release's pass count next to the overall coverage: 7/7 overall,
    6/7 on 2.34.

### Added (Trn2/Trn3 serving path on TorchNeuron, #25)
- **`examples/use_cases/serve_ner.py`** serves the NER token classifier (`bert-base-cased`, NCBI
  labels) on Trn2/Trn3 with TorchNeuron, in eager mode and with `torch.compile(backend="neuron")`.
  - XLA `trace()` inference ended on Trn2/Trn3 in Neuron 2.34, and vLLM Neuron can't serve
    classifiers, so this is AWS's recommended route for this kind of model.
  - It measures fidelity against a CPU fp32 reference: `logit_fidelity`, gated at ≥ 0.99, plus
    token agreement. It also measures the first-call (compile) cost and p50/p95 latency at batch
    sizes 1 and 8, timed end to end.
  - An optional stdlib HTTP endpoint (`SERVE_PORT`) pads every request to fixed-shape batch
    buckets and warms them all first, so no request triggers a compile.
  - `SERVE_CHECKPOINT` serves your own `save_pretrained` weights.
  - The HTTP endpoint listens on `127.0.0.1` by default; `SERVE_HOST` opts in to other interfaces
    (it has no auth or TLS).
  - The CPU smoke runs pass, with the tiny test model and with `bert-base-cased`.
- **Registry:** `serve_ner` is a counted TorchNeuron default with no XLA twin (new `Example.xla_twin`
  field), because XLA inference on Trn2/Trn3 ended. VALIDATED.md coverage is 6/7 until its first
  hardware run, which is scheduled in the Neuron 2.34 window.
- **Docs:** a new `serve_ner.md`. The README, VERSION_MATRIX, main tutorial §6 and the
  complete_workflow README now point at it instead of "not in this tutorial yet".

### Changed (Neuron SDK 2.34.0 refresh: docs, #147)
- **The docs now target Neuron 2.34.0 (2026-11-30).** Component versions follow the 2.34 release
  notes:
  - TorchNeuron 2.14.3.1 / 2.13.3.1, still public beta.
  - neuronx-cc 2.29.16866.0, NKI 0.8.0, runtime 2.36.8.
  - vLLM Neuron 0.32.0.1.3.0, now GA.
  - The unchanged XLA build, torch-neuronx 2.9.0.2.15.32035.

  Measured results stay labelled Neuron 2.33.38; the 2.34 rerun is pending.
- **XLA is labelled unsupported for training.** AWS stopped supporting PyTorch/XLA for training on
  Trainium in Neuron 2.30, and the docs hadn't said so. Every XLA training path now carries
  "unsupported by AWS since 2.30; still works (validated on 2.33.38), no fixes". Trn1 has no
  AWS-supported training path on current Neuron. Inf2/Trn1 XLA inference has been in maintenance
  mode since 2.31.
- **Statements about 2.34 are now past tense.**
  - XLA inference and NxD Inference ended on Trn2/Trn3 in 2.34.
  - vLLM Neuron is GA for LLMs, but its pooling support is `embed` only, so it can't serve the
    tutorial's BERT token classifier. The Trn2 path is TorchNeuron eager or `torch.compile` (#25).
- **TorchNeuron 2.34 notes:**
  - Its NEFF cache is the local `TORCH_NEURONX_NEFF_CACHE_DIR`, not `NEURON_COMPILE_CACHE_URL`,
    which explains the earlier "no effect" result.
  - Dynamic NKI kernels are on by default; `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0` restores the
    old behaviour.
  - A stalled op now raises after 600 s.
  - Random streams changed, so seeded results aren't bit-comparable with 2.33.
  - `torch.compile` needs `dynamic=False`.
  - The 2.34 wheels install on Ubuntu 22.04, 24.04 and 26.04.
- **NKI 0.8.0:**
  - Snippets use `import nki` / `nki.language` (`neuronxcc.nki` was removed) and `nki.simulate`.
  - aws-neuron-sdk#1454 was closed as working as designed, so its workaround is now standing
    guidance.
- **Venv paths** are written as `/opt/aws_neuronx_venv_torch_neuronx_*` (`_2_14_3_1` on 2.34).

### Changed (Neuron SDK 2.34.0 refresh: code and config, #147)
- **TorchNeuron venv names are globbed.** The 2.34 multi-framework DLAMI renamed
  `/opt/aws_neuronx_venv_torch_neuronx_2_14_0` to `…_2_14_3_1`. `scripts/ephemeral_instance.py`
  now globs `/opt/aws_neuronx_venv_torch_neuronx_*`, preferring 2.14, as the harness already did.
  The constant `TORCHNEURON_VENV` is now `TORCHNEURON_VENV_GLOB`. The Makefile, the environment
  checker and the probe docstrings are updated.
- **`--cache-url` sets the right cache per backend.**
  - On `--backend neuron` it sets `TORCH_NEURONX_NEFF_CACHE_DIR`, a local directory. An `s3://`
    URL is rejected, because TorchNeuron ignores `NEURON_COMPILE_CACHE_URL` and has no S3 cache
    (Neuron 2.34 env-var docs). That explains the earlier finding that the variable "had no
    effect".
  - On `--backend xla` it still sets `NEURON_COMPILE_CACHE_URL`.
- **Fixed: the harness exit code follows the mean gate (#144).** A `gate="mean"` sweep is now
  judged by its mean from that run's seed artifacts, using the same `render_status._mean_gate` as
  VALIDATED.md. The 2026-12-01 antibody sweep, with two seeds below 0.40 and a mean of 0.430, now
  exits 0. A mean below the gate still fails.
- **NKI 0.8.0 imports.** Neuron 2.34 removed `neuronxcc.nki`, so the illustrative
  `advanced/advanced_patterns_nki.py` uses `import nki` / `import nki.language as nl` and
  `nki.simulate`. The trace-cache note now records that aws-neuron-sdk#1454 was closed as working
  as designed.
- **TorchNeuron `torch.compile` passes `dynamic=False`** (`examples/use_cases/_device.py`,
  `biomedical_ner.py`). The Neuron 2.34 known issues say TorchNeuron's `torch.compile` requires
  it. PyTorch's default can switch a graph to dynamic shapes after a second input shape. The
  examples keep their shapes fixed, so each new shape still gets its own static graph.
- **Install comments.** `requirements.txt` and `Makefile` now say Neuron 2.34, and that AWS no
  longer supports PyTorch/XLA for training (since 2.30). The pins are unchanged:
  `torch-neuronx==2.14.*`, `2.9.*`, `neuronx-cc==2.*`, `nki`. The PyTorch 2.9 DLAMI, which AWS
  hasn't published since 2.32, is noted where the XLA launch paths use it.

### Validated (TorchNeuron default path: 6/6 on trn2.3xlarge, #121)
- **All 6 single-device examples pass on TorchNeuron under the harness.** That's trn2.3xlarge,
  Neuron SDK 2.33.38, torch-neuronx 2.14.3, commit 722bc2d, on 2026-12-01, and every artifact
  records `backend: neuron`.
  - NER eval_f1 0.849 (175 s); satellite 0.75 (82 s).
  - cv spike compiled 2.49 (236 s); distill 0.5875 (188 s); crystal inv_ppl 0.5766 (168 s).
  - Antibody passed its 5-seed mean gate in fp32: Spearman 0.430 ± 0.091, reproducing the earlier
    manual run seed for seed.
  - The TorchNeuron smoke check passed. VALIDATED.md coverage is 6/6 (TorchNeuron) and 6/6 (XLA).
- **The run used a borrowed slot on the trnsci trn2.3xlarge Capacity Block.**
  - It ran in a private venv layered over the DLAMI's read-only TorchNeuron venv. Two setup lessons
    from the first attempts:
    - The layer needs `site.addsitedir`, because `torch_neuronx` is an editable install.
    - The TorchNeuron venv's `bin` has to be on PATH for `neuronx-cc`.
  - The harness exited 1 because two antibody seeds missed 0.40 on their own, even though the mean
    passed (#144).

### Changed (docs: TorchNeuron first, PyTorch/XLA optional, #121)
- **The docs lead with TorchNeuron.** That covers the README, VERSION_MATRIX, quick start, main
  tutorial, best practices, tools and debugging, and every example's page. PyTorch/XLA material is
  kept, under "Optional: PyTorch/XLA (Trn1, and libraries that need it)" headings.
  - TorchNeuron's public-beta status is stated as a fact, with the reasons for defaulting to it.
  - The measured costs stay visible:
    - warm XLA is faster on NER (228.5 vs 199.5 samples/s);
    - eager mode compiles per op and per shape;
    - the S3 compile cache had no effect on TorchNeuron.
- **The Quick Start leads with trn2.3xlarge on an EC2 Capacity Block.** `trn1.2xlarge` with
  `--backend xla` is the cheaper alternative.
- **New sections and labels:**
  - The main tutorial's "Trying TorchNeuron" is now "Running on TorchNeuron"; the old anchor still
    works.
  - The best-practices training skeleton has a TorchNeuron version first.
  - XLA-only examples are badged: `qwen3_lora`, the tensor-parallel fine-tune, satellite's torchrun
    path, and the Inf2 train→serve pipeline.
  - Native DDP on TorchNeuron is the documented default.
- **Fixed:**
  - The main tutorial's `{#id}` heading anchors don't render on GitHub, so its table of contents
    and 13 inbound links were broken. They now use explicit `<a id>` anchors.
  - validation/README no longer claims result artifacts are committed. They're gitignored;
    VALIDATED.md is the committed record.
  - Stale lines are corrected: the "#27 still open" note on cold `torch.compile`, antibody's
    "Spearman 0.54", us-east-1 recommended for Trainium, and a python3.11 dev setup.

### Changed (TorchNeuron is the default path, #121)
This reverses the earlier "TorchNeuron is beta; XLA leads until GA" policy (see "TorchNeuron
framing: beta until GA" below). TorchNeuron is still AWS public beta as of Neuron 2.33.
- **Every example defaults to `device="auto"`.** It tries TorchNeuron, then PyTorch/XLA, then CPU,
  and prints one line saying which ran (`[device] device=auto -> neuron`).
  - Explicit `device="xla"` / `"neuron"` behave as before.
  - Each `run()` now returns `"backend"`: the backend that actually ran.
- **New per-example defaults:**
  - **cv_utilization_spike:** compiles by default (`compile=True`). Eager TorchNeuron gives a
    ViT/CNN ratio of 0.80, below the 2.0 gate; compiled gives 2.33.
  - **antibody_affinity_slm:** runs fp32 (`autocast_bf16=False`). bf16 gave Spearman 0.354±0.023
    and fp32 gave 0.430±0.091, over 5 seeds each (#24).
  - Both settings are no-ops on XLA.
- **Native DDP is the default on TorchNeuron.**
  - `data_parallel_ner` picks native DDP with process-group backend `neuron`, verified on
    trn2.3xlarge, unless TorchNeuron is absent. `DDP_PG_BACKEND` still overrides.
  - satellite's torchrun path stays XLA-only, and says so when XLA is missing.
- **qwen3_lora / tensor-parallel** now check for the XLA stack: optimum-neuron doesn't run in the
  TorchNeuron venv.
- **Fixed:** `NER_SMOKE=1` no longer drops `NER_DEVICE` / `NER_COMPILE`.
- **Registry re-keyed.**
  - The six default entries (`ner_biomedical`, …) run on TorchNeuron on trn2.3xlarge.
  - `<key>_xla` entries are the optional PyTorch/XLA path, with the same configs as before.
  - `ner_biomedical_compile`, `cv_utilization_spike_eager` and `antibody_affinity_slm_bf16` are
    extras, listed but not counted.
  - `registry.LEGACY_KEYS` / `canonical_key` map every pre-#121 artifact onto today's keys.
- **Harness: `--backend {neuron,xla}`** (default neuron).
  - It selects the `--all` set, the venv guard (`torch.neuron.is_available()` or the XLA import
    check), the DLAMI (multi-framework or PyTorch 2.9), and the `--create-venv` stack.
  - Defaults move to `--instance trn2.3xlarge --region ap-southeast-4`.
  - The harness now records the backend each run reports (`backend` in the artifact; `torch_xla`
    in `versions`). A full run that fell back to another backend is ❌ failed.
- **VALIDATED.md is TorchNeuron-first.**
  - Coverage counts the TorchNeuron defaults: 5/6. antibody shows unvalidated until its fp32 sweep
    runs under the harness; the existing fp32 result is a manual log.
  - PyTorch/XLA has its own section and coverage line: 6/6.

### Changed (helper scripts default to Trn2 + TorchNeuron, #121)
- **`scripts/ephemeral_instance.py` launches a real Neuron DLAMI.** It looks up the AMI in SSM
  instead of returning a placeholder: the multi-framework DLAMI (TorchNeuron venv) for trn2/trn3,
  the PyTorch 2.9 DLAMI (XLA venv) for trn1/inf2. `--image-id` overrides it.
- **It defaults to `trn2.3xlarge` and can launch into a Capacity Block.**
  - `--capacity-reservation-id` sets `MarketType=capacity-block`, places the instance in the
    block's AZ and warns about the ~30-minute early reclaim. `--spot` with a reservation is rejected.
  - A trn2/trn3 capacity error prints Capacity Block guidance. New flags: `--region`,
    `--on-demand`, `--neuron-stack {auto,torchneuron,xla}`.
- **User-data activates the DLAMI's venv** instead of an unpinned `pip install torch-neuronx`.
- **Fixed: auto-termination.**
  - The `at`-based timer fired after twice `--max-hours` and needed `at` installed. It's now
    `shutdown -h +<minutes>`, armed first.
  - Every launch sets `InstanceInitiatedShutdownBehavior=terminate`, so on-demand and Capacity
    Block instances terminate instead of stopping.
- **`scripts/aws_environment_checker.py`:**
  - reports TorchNeuron availability next to `torch_xla`, informational only;
  - recommends trn2.3xlarge first, with trn1.2xlarge as the cheaper XLA option;
  - lists trn2.3xlarge in its catalog. Unknown prices show as "n/a" rather than guesses.
- **`make install-neuron` installs TorchNeuron** (`torch-neuronx==2.14.*`, `nki`). The new
  `make install-neuron-xla` keeps the PyTorch 2.9 / XLA install.

### Changed (structure-prediction owner decisions, #55)
- **The accuracy gate passes at ≥ 17 of 19.** T1047s1 has no public ground truth, so it is
  timing-only: it stays in every timing and cost table and is marked "no ground truth, timing
  only" in the accuracy table. The threshold is now the number of targets with ground truth
  minus 2, so it returns to 18 of 20 if CASP supplies the file (#95).
- **Primary rows use Boltz-2's default MSA depth.** T1061 at `--max_msa_seqs 2048` is a labelled
  secondary row (`--variant msa2048`, gated per target, no phase verdict). The harness refuses a
  non-default depth on an unlabelled run.
- **New cost-table columns** (`sp-cost/1.1`, appended):
  - per-sample columns beside the per-structure ones;
  - an end-to-end batch column that bills instance boot, model load, MSA and cache restore,
    amortised over the 20-target directory run. It uses the new `harness.run directory` and
    `harness.stages`.
- **The CPU oracle runs as parallel pinned workers** (`harness.run oracle`). It is calibrated on
  one ~300-residue target first (`oracle-calibrate`, `harness.oracle budget`).
- **The oracle's fp32 check now includes a dtype audit.** Forward hooks confirm that every
  submodule's floating output is float32, including the diffusion module, with no autocast
  active.

### Added (structure-prediction Phase A harness, #55)
- **`benchmarks/structure-prediction/`: Phase A harness for Boltz-2 on Trainium2 vs G7e** (Apache-2.0,
  this directory only). Implemented and unit-tested without hardware; **no measured numbers yet**.
  Target set (20 CASP14 targets from Didi et al. 2025 + two >1,500-token ceiling complexes, ground
  truth from the PDB or the CASP Prediction Center), ColabFold-search MSA scripts (MMseqs2-GPU on g7e,
  MMseqs2-CPU timing on r7a), run manifest with live prices, a CLI with `neuron` / `gpu` /
  `openfold-trt` / `cpu` backends and `--dry-run`, accuracy scoring with the work plan's gate,
  a profile classifier, a fixed-schema $/structure cost table, host launch/teardown configs, and
  RUNBOOK-A0 / RUNBOOK-A. Status lives on the charter (#54) and the Phase A milestone.
- `docs/structure-prediction/`: the background analysis for the project.
- `science` extra: `gemmi` and `openpyxl` (structure parsing; reading the supplement).

### Changed (versioning stays on 0.x, #52)
- **Package version is now `0.1.0`**, replacing the calendar-style `2026.3.0`, in `pyproject.toml`, `uv.lock`,
  the README badge and the main tutorial doc footer. Nothing had been tagged or released under the old scheme.
- **`CONTRIBUTING.md` no longer defines a 1.0.0.** The tutorial stays on `0.MINOR.PATCH`. The
  every-example-hardware-validated milestone is now v0.4.0.

### Added (Trn2 full fine-tune, #26)
- **`tensor_parallel_full_finetune` fits on Trn2 at TP=4.** On a `trn2.3xlarge` (Neuron 2.33,
  optimum-neuron 0.4.5), the Qwen3-1.7B full fine-tune ran 20/20 steps at final loss 1.72, using about
  11.4 GiB of HBM per core. Of its **29 min wall time, ~28 min was compilation**: steps 4–20 took about
  1 s each. **TP=2 OOMs after 2 steps** (`NRT_RESOURCE`), reproduced twice. The distributed README has the
  timing breakdown.
- **Warning:** a S3 `NEURON_COMPILE_CACHE_URL` hung the multi-process TP=4 run for 52 min, with a rank
  waiting on a compile lock while no compiler ran. The local cache works. Documented in the distributed
  README.

### Added
- **Warning for an NKI trace-cache bug (#48, upstream aws-neuron-sdk#1454).** `import torch_neuronx`
  enables NKI's trace cache, which ignores constants a kernel captures from its enclosing scope. Kernels
  made by a factory can then silently reuse the wrong trace. The novel-kernels chapter, the README NKI
  snippet and `advanced/advanced_patterns_nki.py` now say to launch with `NKI_ENABLE_TRACE_CACHE=0`,
  or pass such constants as kernel arguments. Reported by the trnsci project.

### Changed (Nov 1 Trn2 slot)
- **Antibody's TorchNeuron gap is bf16 autocast (#24).** With autocast off (fp32), 5-seed spearman on a
  `trn2.3xlarge` is **0.430 ± 0.091**, which passes the mean gate; with bf16 it was 0.354 ± 0.023. The
  `antibody_affinity_slm_torchneuron` variant now runs fp32. The other TorchNeuron variants keep bf16.
- **`tp_full_finetune` on Trn2 is still unvalidated (#26):**
  - TP=2 ran 2 of 20 steps (about 35 min, mostly compiling), then ran out of device memory loading
    collectives (`NRT_RESOURCE`).
  - TP=4 hadn't finished compiling when the slot ended.

### Fixed
- The `tp_full_finetune` OOM messages hardcoded Trn1's "16.00 GB per core"; they now say "per-core HBM
  ceiling (16.00 GB on trn1.2xlarge)".
- `test_cli_json_writes_report` failed on the 1st of every month, because it ran on the real clock and
  the report correctly skips month-to-date on day 1. It now pins the date.

### Added (Trn2 results from a shared Capacity Block slot)
Run on a `trn2.3xlarge` (Neuron 2.33) during a 5-hour slot on trnsci's Capacity Block.
- **TorchNeuron facts (#28)**, measured with `validation/torchneuron_facts.py`. The debugging chapters'
  "not yet verified" lists now state these instead:
  - Eager mode compiles per op and per shape. The "Compilation Successfully Completed" line never
    appears, and `NEURON_COMPILE_CACHE_URL` had no effect.
  - Ops it can't lower raise an error rather than silently falling back to CPU.
  - The bf16 SDPA `nan` doesn't reproduce.
  - `torch.neuron.synchronize()` blocks, so use it as the timing fence.
- **Native PyTorch DDP on TorchNeuron (#26):** the process-group backend is `neuron` (`gloo` and `nccl`
  fail). `ddp_ner` with `DDP_DEVICE=neuron` reached eval_f1 0.833 at 117 samples/s, with replicas in
  sync; XLA DDP got 0.826.
- **`qwen3_lora` on Trn2 (#26):** Qwen3-1.7B, tensor-parallel over 2 cores, 597 steps in 34 min, final
  loss 1.40. optimum-neuron (even 0.4.5) pins the 2.26-era stack (`torch-neuronx 2.8`, `neuronx-cc 2.21`,
  Python <3.12, NumPy <2), so it needs its own venv: Python 3.11 via uv, plus `pyarrow<19`.
- **cv spike (#33):** the TorchNeuron ViT/CNN ratio is 0.80 in eager mode but **2.33 under
  `torch.compile`**, so the thesis holds once compiled.
- **Cold-cache `torch.compile` NER (#27):** 49 min of training wall time (vs ~13 min warm), steady state
  31.9 samples/s, eval_f1 0.860.
- **Antibody seed sweep (#24):** on XLA, 4 of 5 seeds pass (spearman 0.41 ± 0.12; one seed at 0.21), so
  the earlier failure was seed variance. On TorchNeuron all 5 seeds fail (0.354 ± 0.023), a consistent
  gap.
- **#23 reduced to a standalone repro.** The saved HLO segfaults `neuronx-cc 2.28` for `--target=trn2`
  (with NumPy 2.5 and 2.3), and `neuronx-cc 2.27` fails on it with `NCC_ISMP902`. The same graph
  compiles for `--target=trn1`. It's a Trn2 compiler bug; artifacts are in S3.

### Fixed
- `tensor_parallel_full_finetune.py` crashed under `torchrun` with `No module named 'examples'` (the same
  plain-script import bug fixed elsewhere), so its Trn2 run didn't happen. The script now puts the repo
  root on `sys.path`.

### Changed (cleanup batch: #28, #35–#38)
- **Cost dashboard no longer takes AWS credentials (#36).**
  - `scripts/cost_monitor.py --json` builds a report using the normal credential chain (profile/SSO).
  - `monitoring/cost_monitoring_dashboard.html` is now a static viewer of that report: no AWS SDK and
    no key inputs.
  - The docs now recommend `aws configure sso` / `aws sso login` over long-lived access keys.
- **Debugging walkthrough runs on a laptop (#28).**
  - The recompile and CPU-fallback demos now run code on CPU via `torch.compile(backend="eager")`:
    1 vs 4 graphs for fixed vs ragged shapes, and a graph break for `.nonzero()` vs none for
    `torch.where`.
  - Adds an opt-in `--device neuron` (beta) mode, plus beta sidebars in the debugging chapters that
    list what isn't verified on Trn2.
- **Trn2 docs (#38).** A new "Using Trn2" section covers sizes, sparse regions, the lack of
  spot/on-demand capacity, and EC2 Capacity Blocks. Trn1 stays the default. The README validation box
  now matches VALIDATED.md.
- **Removed empty directories and stale links (#37).**
- **Tooling (#35).**
  - Removed the dead `test_suite.py` and `test_runner.py`.
  - ruff and mypy now target Python 3.12.
  - **mypy is blocking in CI**, and `scripts/` passes `--strict`. Fixing the types surfaced three real
    bugs in `aws_environment_checker.py`: `--auto-fix` crashed on a missing method, now implemented;
    VPC problems are now reported rather than auto-repaired; and 17 prompts printed a literal `\n`.
  - `pre-commit run --all-files` now passes cleanly.
  - The unreachable 85% coverage gate is dropped; coverage is reported only.
- **Project status:** GitHub project board #82 tracks all open issues.

### Fixed (correction: the "TorchNeuron 4.5× faster than XLA" result was compile time)
- A seed sweep (#27) on the Trn2 Capacity Block's last hour **overturns the single-run comparison from
  #22**. Both used NER on one trn2.3xlarge core:

  | Path | Steady-state samples/s (warm cache) | eval_f1 |
  |---|---|---|
  | XLA | **228.5 ± 1.3** (n=3; 240.2 alone on the chip) | 0.853 ± 0.005 |
  | TorchNeuron eager | 199.5 ± 0.1 (199.3 alone) | 0.850 ± 0.005 |
  | TorchNeuron + `torch.compile` | 31.0 (n=1) | 0.860 |

  - With a warm cache, **XLA is ~15–20% faster**, at the same accuracy.
  - The earlier "4.5×" came from XLA's first run, which was mostly **cold compilation** (889 s train
    wall vs 196 s for eager TorchNeuron).
  - "Trying TorchNeuron" now shows both numbers and says which is which. The cold-cache
    `torch.compile` number is still open.

### Added (Trn2 validation of the #26 TorchNeuron ports)
- **TorchNeuron ports on trn2.3xlarge / Neuron 2.33.38:**

  | Example | Result | XLA, same box |
  |---|---|---|
  | satellite | ✅ eval_acc 0.75, 108 s | 0.75, 636 s |
  | crystal | ✅ 0.577 | 0.576 |
  | distill | ✅ student_f1 0.588 | 0.573 |
  | antibody | ❌ spearman 0.333 | ❌ 0.387 |
  | cv spike | ❌ ViT/CNN 0.84 vs gate 2.0 | — |

  - Antibody is below its gate on Trn2 under both backends (#24).
  - The cv spike's thesis held on XLA but not on TorchNeuron eager (#33). Its script now prints the
    "small CNN under-fills the array" conclusion only when the measurement supports it.
- `VALIDATED.md` renders the seed sweeps as `mean±std (n=k)` rows.

### Changed (TorchNeuron framing: beta until GA)
- **Policy:** TorchNeuron is treated as **beta** and isn't promoted until AWS declares it GA. XLA stays
  the tutorial's path; TorchNeuron backends are opt-in. Recorded on #26/#28.
  - README status box, the CUDA-chapter note, "Trying TorchNeuron" and VERSION_MATRIX no longer present
    AWS's "use TorchNeuron for new work" as this tutorial's advice. The measured NER table stays, framed
    neutrally (one run, includes compile, beta).
- **Serving on Trn2/Trn3 after 2.34:** the docs now say that both AWS replacements (vLLM Neuron and
  TorchNeuron + `torch.compile`) are **beta** as of 2.33, and that the `trace()` path stays supported on
  Inf2/Trn1.
- **Fixed a contradiction in best-practices §4 (bf16 nan).** It blamed a `-1e9` mask overflow and
  suggested "SDPA-style masking" as the fix. What was measured is the reverse: HF's default **SDPA**
  attention gave `nan` at step 0 on the Neuron bf16 path, and `attn_implementation="eager"` fixed it
  (loss 1.13, bf16 still on). This now matches the NER example and the debugging walkthrough.

### Added (Trn2 validation + TorchNeuron NER, via an EC2 Capacity Block)
- **First Trn2 hardware run** (`trn2.3xlarge`, Neuron 2.33.38, ap-southeast-4). It ran on a prepaid
  EC2 Capacity Block for ML, after spot and on-demand Trn2 had no capacity in any offered AZ (#21).
  The launcher gains `--capacity-reservation-id`.
- **NER on TorchNeuron.** `biomedical_ner` gets a `device="neuron"` backend: eager execution, bf16 via
  `torch.autocast`, a plain `optimizer.step()`, and optional `torch.compile(backend="neuron")`. The new
  registry entries (`TORCHNEURON_EXAMPLES`) are kept out of the XLA coverage count, and their
  artifacts carry a `variant` so they can't overwrite the XLA run from the same box.
- **Same box, same NER config, one logical core each:**

  | Path | eval_f1 | Samples/s |
  |---|---|---|
  | XLA | 0.846 | 18.2 |
  | TorchNeuron eager | **0.849** | **83.0** |
  | TorchNeuron + `torch.compile` | 0.837 | 20.9 |

  The `torch.compile` run started with a warm compile cache. The "Trying TorchNeuron" section now
  reports these numbers instead of "unvalidated".
- **TorchNeuron smoke check passed on Trn2** (eager + `torch.compile`).
- **XLA examples on Trn2:** `satellite_landcover` 0.75, `distill_ner_slm` 0.573, `crystal_cif_slm` 0.576,
  and 2-core `ddp_ner` eval_f1 0.826 (11.6 samples/s). Two failed, and are recorded as failed:
  - `cv_utilization_spike` ❌: **`neuronx-cc 2.28` segfaults** compiling one of its graphs for Trn2.
    It reproduced with `--retry_failed_compilation`, and the same example passes on trn1.2xlarge.
  - `antibody_affinity_slm` ❌: spearman **0.387**, under the 0.40 gate. It was 0.474 on trn1 / 2.33.
- **Provenance fix.** The `neuron-ls` probe now also tries `/opt/aws/neuron/bin`. Runs launched over
  SSM lacked it on `PATH`, so a few Trn2 artifacts record `neuron_sdk` as empty. They ran on the same
  2.33.38 box, but the artifacts are left as captured.

### Added (Neuron 2.33.0 refresh + hardware re-validation)
- **Targets Neuron SDK 2.33.0** (2026-10-19). The XLA path is unchanged (`torch-neuronx 2.9.0.2.15`,
  same build since 2.31.1); the compiler moved to `neuronx-cc 2.28.7631`.
- **TorchNeuron (public beta, Trn2/Trn3 only) documented**: XLA-vs-TorchNeuron comparison and guidance in
  `VERSION_MATRIX.md`, plus a clearly-unvalidated "Trying TorchNeuron" subsection in the CUDA→Neuron
  chapter (commands from AWS's quickstart). The examples stay on XLA, the only path on Trn1.
- **Serving guidance for 2.34**: NxD Inference APIs and PyTorch/XLA inference end on Trn2/Trn3, so new
  Trn2/Trn3 serving points to vLLM Neuron / TorchNeuron + `torch.compile`.
- **6/6 single-device examples pass on real `trn1.2xlarge` / Neuron 2.33.38**, using the 2.33
  multi-framework DLAMI with a harness-built PyTorch 2.9 / XLA venv: `ner_biomedical` eval_f1 **0.848**,
  `satellite_landcover` eval_acc **0.75**, `cv_utilization_spike` vit/cnn **4.65**, `distill_ner_slm`
  student_f1 **0.573**, `antibody_affinity_slm` spearman **0.474** (down from 0.542 on 2.31.15, still
  above the 0.40 gate), `crystal_cif_slm` inv_val_perplexity **0.576**.
  - **satellite passes again.** The `neuronx-cc` host-OOM (`F137`) seen on 2.31.15's compiler (2.26) is
    gone with 2.28.
- **Harness fixes found while bringing 2.33 up**:
  - **Per-example process isolation.** The first `--all` run failed the last three examples with
    `NRT_RESOURCE` at load, because earlier examples' graphs stayed resident on the NeuronCore in the one
    harness process (13 GB of DMA-ring spill on a 16 GB core). Each example now runs in its own process.
    The three re-ran isolated and passed (`VALIDATED.md` commit `f6e9475` vs `5351772` marks which run
    produced each row).
  - **`--venv` / `--create-venv` + an XLA-stack guard.** The 2.33 multi-framework DLAMI has no PyTorch 2.9
    venv, and the old glob would have activated its vLLM `torch 2.13` venv.
  - **Logs always come back.** Results and logs upload from an `EXIT` trap, so a bootstrap failure still
    returns its log.

### Added (hardware re-validation on Neuron 2.31.15)
- **Re-validated the six single-device examples on real `trn1.2xlarge`** via the `validation/`
  harness (bootstrap + S3 hand-back from #15/#16/#17), on the **latest available Neuron DLAMI —
  2.31.15** (torch-neuronx `2.9.0.2.15.32035`, neuronx-cc `2.26.6360`). `VALIDATED.md` now reflects
  this: **5/6 pass** — `ner_biomedical` eval_f1 **0.847**, `distill_ner_slm` student_f1 **0.586**,
  `antibody_affinity_slm` spearman **0.542**, `crystal_cif_slm` inv_val_perplexity **0.578**,
  `cv_utilization_spike` vit/cnn TFLOP/s **4.99**.
- **`satellite_landcover` ❌ fails on 2.31.15** — `neuronx-cc` was host-OOM-killed (`[F137]`)
  compiling the CNN graph on `trn1.2xlarge`. It **passed on 2.30.10** previously; this is a
  **compile-time host-memory limit, not a code/model bug** (the compiler itself suggests a
  larger/more-RAM host for the compile step — consistent with the tutorial's "compilation is a
  host-memory job" guidance). Recorded honestly as failed rather than hidden; fix is to compile on a
  bigger-RAM box, tracked as follow-up.

### Fixed — retraction of an incorrect version claim (from #18)
- #18 claimed "Neuron 2.32.0 is a PyTorch 2.11/2.12 jump, not the 2.9 stack." **That was wrong.** It was
  inferred from `torch-xla 2.11/2.12` wheels on the Neuron index. Those back **vLLM Neuron's XLA path**
  (the 2.33 DLAMI's vLLM venv pairs `torch 2.13` + `torch-xla 2.13`), not a new training path. AWS's
  per-instance release tables show **2.32.0 and 2.33.0 both ship `torch-neuronx 2.9.0.2.15.32035`** — the
  PyTorch 2.9 / XLA build this tutorial uses — and AWS states "PyTorch 2.9 is the last version on
  PyTorch/XLA." So the "2.32 is the same PyTorch 2.9 / XLA stack" framing from #12 was correct, and the
  2.31.15 runs above used the *identical* torch-neuronx build as 2.32/2.33 (only `neuronx-cc` differs).

### Changed (version refresh → Neuron 2.32.0)
- **Bumped the tutorial's target to Neuron SDK 2.32.0** (released 2026-08-17) across the README
  badge/status box, `VERSION_MATRIX.md`, `docs/quick-start.md`, `main_tutorial_doc.md`,
  `local_setup_guide.md`, the docker-image tags, and the `biomedical_ner` / enterprise example
  docstrings. Also rolled the tutorial's calendar version `2026.1.0 → 2026.2.0`
  (`pyproject.toml`, README badge, doc footers).
- **2.32 is the same PyTorch 2.9 / XLA stack** as 2.30/2.31 — no code or training-path changes; the
  native (non-XLA) **TorchNeuron** backend is still **Private Preview** (not GA), still slated for
  PyTorch 2.10+.
- **Refreshed component-version facts** in `VERSION_MATRIX.md`: **NKI 0.4.0 → 0.6.0** (`nisa.topk`,
  variable-length collectives `all_gather_v`, `fori_loop`/`while_loop`); **vLLM Neuron plugin
  0.24.0.1.1.0** (vLLM 0.24.0); **NxD Inference now in maintenance mode** (2.32); **JAX 0.10.0
  support** added; **NumPy 2.1 dropped** (use 2.2/2.3). neuronx-cc for 2.32 is 2.27.5334.0.
- **No new hardware run was performed for this bump.** The captured provenance stands unchanged —
  `ner_biomedical` on **2.31.13** and the other five examples on **2.30.10** in `VALIDATED.md` (and
  `validation/results/*.json`) — and carries over to 2.32 because the PyTorch 2.9 / XLA stack is
  unchanged. torch-neuronx's exact 2.32 patch string is intentionally left generic (`2.9.x`, resolve
  from the Neuron index); only the captured-run rows keep their real pinned versions.

### Added
- **Agentic Neuron development side-quest** (`docs/agentic_development_sidequest.md`) — an optional
  capstone pointing at AWS's official [`aws-neuron/neuron-agentic-development`](https://github.com/aws-neuron/neuron-agentic-development)
  (agents + skills for **Claude Code** and **Kiro**: NKI writing/debugging, profiling, GPU-model
  autoport, equivalence checking). Maps each agent to the tutorial chapter that teaches the same task
  by hand, with honest "do the manual version first" guidance. Linked from the README reading order
  and `choose_your_path.md`.

### Removed
- **Deleted two orphaned validation scripts** (`scripts/validate_hardware_performance.py`,
  `scripts/validate_end_to_end.py`). They were referenced nowhere (not CI/tests/docs), duplicated the
  provenance-backed `validation/` harness, and carried **hand-typed performance baselines**
  (`expected_bert_throughput: 450`, `expected_latency_p99: 15ms`, …) plus a stale `PyTorch 2.4.0`
  header — exactly the un-provenanced claims the repo's honesty policy forbids. `validation/` (which
  generates `VALIDATED.md` from captured artifacts) is the single source of truth.

### Changed (version refresh → Neuron 2.31.0)
- **Bumped the tutorial's target to Neuron SDK 2.31.0** (released 2026-07-07; `torch-neuronx`
  2.9.0.2.15) across the README badge/status box, `VERSION_MATRIX.md`, `docs/quick-start.md`,
  `main_tutorial_doc.md`, `local_setup_guide.md`, and the docker-image tags. 2.31 is the **same
  PyTorch 2.9 / XLA stack** as 2.30 — no code or guidance changes; the native (non-XLA) **TorchNeuron**
  backend is still **Private Preview** (not GA), still slated for PyTorch 2.10+.
- **Re-validated the NER exemplar on real 2.31 hardware.** Ran `ner_biomedical` through the
  `validation/` harness on a fresh **trn1.2xlarge / Neuron 2.31.13** DLAMI (neuronx-cc 2.26.6360,
  torch-neuronx 2.9.0.2.15, transformers 5.13.0): **eval_f1 0.8467** (vs 0.8462 on 2.30 — the stack
  carries over cleanly). `VALIDATED.md` now shows `ner_biomedical` on **2.31.13** with a captured
  artifact; the other five examples retain their **2.30.10** records (each still a real run) until
  re-run. So "we target 2.31" is now backed by a real 2.31 provenance row, not just an inference.

### Added (multi-core parallelism: measured on real hardware)
- **Data-parallel throughput measured (`data_parallel_ner.py`).** Same NER job single-core vs. 2-core
  DDP on one trn1.2xlarge, warm compile cache: **90.1 → 119.8 samples/s (~1.33×, not 2×)**. Added
  `train_wall_s` / `train_throughput_samples_s` metrics + `DDP_*` env knobs so a benchmark can match a
  single-core run's config. The README explains the ~1.33× (per-step overhead + all-reduce + serial
  rank-0 eval dominate at small scale) and why to benchmark **warm** (single-core cold spent 201 s of
  844 s on first-step compile; warm 844 s → 36 s).
- **Tensor-parallel full fine-tune (`examples/distributed/tensor_parallel_full_finetune.py`, +README).**
  The load-bearing counterpart to data parallelism: a **full** (non-LoRA) fine-tune too big for one
  NeuronCore, via optimum-neuron `NeuronModelForCausalLM` + `tensor_parallel_size`. **Validated on a
  real trn1.2xlarge** across two models — the honest finding is that TP is *necessary but, on 2 cores,
  not sufficient* for full FT. Each core has a hard **16.00 GB** HBM ceiling: 1 core always OOMs
  (Qwen3-1.7B 17.87 GB at compile, `NCC_EOOM001`; Llama-3.2-1B at runtime, `NRT_RESOURCE`); TP=2 shards
  the model and Llama-3.2-1B trains steps but tips over at **15.958 GB** (32 MB short), Qwen3-1.7B needs
  19.59 GB/core. This is why the Qwen3 example uses **LoRA** on trn1.2xlarge and reserves **full** FT for
  trn1.32xlarge/Trn2 (more cores → more aggregate HBM + a data-parallel dimension for ZeRO-1). The
  example catches both compile- and runtime-OOMs and explains them; registered in `TORCHRUN_EXAMPLES`.
- `VALIDATED.md` manual table now renders **⏳ pending hardware** for torchrun examples whose
  `validated_note` is empty/placeholder, so it never claims "validated" before a real run.

### Removed / fixed (repo audit)
- **Deleted stale pre-revamp clutter** that contradicted reality and the repo's own CONTRIBUTING
  policy: `PROJECT_STATUS.md`, `NEXT_ACTIONS.md`, `RESUMPTION_GUIDE.md`, `DEVELOPMENT_COMPLETE.md`,
  `docs/REVAMP_PLAN.md` (a "not yet executed" plan that's fully done), `docs/research_papers/`
  (papers for the deleted, partly-fabricated genomics/finance examples), `docs/video_tutorials/`
  (pinned retired versions: torch-neuronx 2.2.0, plain pip), and `docs/aws_engagement/` (re:Invent-2025
  outreach). Project tracking lives in CHANGELOG + GitHub issues.
- **Made the validation count honest.** `VALIDATED.md` now also lists the two `torchrun`-validated
  examples (`qwen3_lora`, `ddp_ner`) in a separate "validated by manual launch" table; the README no
  longer claims "6/6 registered" (the registry has 8 — 6 auto + 2 manual). Added a `validated_note`
  field to the registry to record their observed hardware results.
- **Consistency fixes:** README install now `[dev,science]` (the examples need rasterio/pymatgen/…);
  "real run" command flagged as on-Trainium-only (it silently CPU-degrades off-device); VERSION_MATRIX
  reconciled to "this repo pins 3.12" + TensorFlow row marked archived (was ✅) + unsubstantiated
  Lightning row dropped; crystal `run()` docstring fixed (`inv_val_perplexity`, not the nonexistent
  `neg_val_perplexity`); cv_spike "EuroSAT" comments removed (it's synthetic input); `main_tutorial_doc`
  body headings renumbered 1–9 to match the TOC; macOS setup uses uv (not plain venv); fixed the
  `_legacy/README` link to a deleted file and the `validation/` refs to the deleted REVAMP_PLAN.

### Validated (hardware — all on trn1.2xlarge, with an S3 compile cache)
- **6/6 examples now hardware-validated**, each with a captured provenance artifact. Metrics:
  ner_biomedical f1=0.846, satellite_landcover (RODA) eval_acc=0.75, cv_utilization_spike ViT
  **5.18× the CNN's TFLOP/s** (CNN 1.069 / ViT 5.535), distill_ner_slm student_f1=0.573,
  antibody_affinity_slm spearman=0.542, crystal_cif_slm perplexity 1.735 + `validity_rate`=0.0%
  (honest — a 1-epoch char-GPT learns CIF syntax but not yet parseable structures; why validity is
  reported, not gated).
- **Satellite compile story (a real teaching artifact).** The small-conv residual CNN is *slow to
  compile* on the trn1.2xlarge's 8 vCPUs — a cold compile took **~44 min** (compilation is a
  CPU-bound, ahead-of-time step; `neuronx-cc` lowers the whole graph to a NEFF before step 1). The fix
  is the standard Neuron pattern, **not** a bigger accelerator: `neuron_parallel_compile` + a
  persistent **S3 compile cache** made it one-time, and the validated **warm re-run finished in
  ~1.5 min** (`Using a cached neff`, 0 recompiles). Eval runs on-device (Trainium tutorial).
- Process lessons captured along the way: the **stale-S3-cache-lock** failure mode (a run killed
  mid-compile leaves a `.lock` with no `.neff` and wedges the next run on a *shared* prefix → use a
  per-run prefix), and that the cold-compile cost — not bad hosts — was what made earlier runs look
  "degraded." Both folded into best-practices §1.

### Changed (RODA open data)
- **`satellite_landcover.py` now builds its training set from the AWS Registry of Open Data**, not a
  pre-tiled Hugging Face benchmark. It reads **Sentinel-2 L2A** COGs (`s3://sentinel-cogs`) + **ESA
  WorldCover** label rasters (`s3://esa-worldcover`) anonymously via `rasterio`, co-registers them,
  tiles into 64×64 patches, and labels each by majority WorldCover class — real `(image → land-cover)`
  pairs from live open data. Harder than EuroSAT (majority-label noise), so the gate is 0.60 (CPU
  smoke already hits ~0.77). The CNN/training/utilization-lesson code is unchanged.
- Added an honest **"why Hugging Face, not RODA?"** note to the other five examples — RODA is
  geospatial/genomics/climate-centric and has no NLP/protein/materials/LLM corpus, so only the
  geospatial example converts. (The earlier fake `aws_open_data.py` that *pretended* to serve RODA
  was deleted in the audit; this is the real thing.)
- `rasterio` + `pymatgen` added to the `science` extra.

### Added (crystal validity + bookkeeping)
- **Crystal-CIF example now reports a pymatgen-based `validity_rate`** — the fraction of generated
  CIFs that parse into a real structure. Reported, NOT gated (validity on a small/short run is
  noisy; perplexity stays the gate). pymatgen is optional — absent → `validity_rate = -1.0` and the
  run still works. Unit-tested locally (0.5 on a valid+garbage CIF pair); hardware-validated on
  trn1.2xlarge — `validity_rate` measured at 0.0% (a 1-epoch char-GPT learns CIF syntax, not yet
  parseable structures; see the 6/6 summary above).
- README gained an at-a-glance hardware-validation pointer to `VALIDATED.md`.
- Closed GitHub issues #2 (Qwen3 LoRA — shipped + validated) and #5 (NER bf16 exemplar — shipped).

### Added (SLM / "build a small model" track)
- **All three new SLM examples are now hardware-validated on trn1.2xlarge** (Neuron 2.30, torch 2.9.1):
  distillation **student F1 0.5732** (71.4% of the 0.80 teacher at 3.8× fewer params), antibody
  affinity **Spearman 0.542**, crystal-CIF **perplexity 1.735**. Validation surfaced (and fixed) three
  real hardware bugs, each now a documented teaching point: a **dynamic-shape recompile storm** from
  boolean-mask token selection in the distill loss (→ dense masked KL), a **bf16 `-inf`-mask → nan** in
  the crystal GPT's causal attention (→ `-1e9`), and a from-scratch student that under-learns (→ init
  from pretrained `bert-small`). Added per-step **progress logging** (`_progress.py`) with a
  "first step is compiling, not hung" heads-up so long runs are legible to learners.
- **Three new academic-domain examples** centered on making small/specialized models — all built to
  the gold-standard template (`run(config)` contract, CPU smoke path, companion `.md`, registry
  entry):
  - `distill_ner_slm.py` — knowledge distillation (temperature KL + hard-label CE) of the validated
    NER teacher into a ~4-layer student SLM; reports student-vs-teacher F1 retention + compression.
  - `antibody_affinity_slm.py` — fine-tunes a small **ESM-2** protein LM to predict antibody
    **binding affinity** from sequence on the public AbBibench benchmark; scored by Spearman.
  - `crystal_cif_slm.py` — a **CrystaLLM**-style character GPT trained from scratch to generate
    crystal-structure **CIFs** from a composition; reports perplexity + a sampled structure (LM
    quality only — structural-validity scoring is a documented follow-up).

### Changed (train→serve example)
- Brought `examples/complete_workflow/trainium_to_inferentia_pipeline.py` up to the repo's tone:
  assumed-knowledge/what-you'll-get header, the train-graph-vs-inference-graph (`trace()`) lesson
  front-and-center, a single labeled `ILLUSTRATIVE_HOURLY_USD` cost table (no hand-typed savings
  multipliers), and a DRY-by-default `main()` (`--run` to actually launch). Added companion README.

### Changed (learner-experience audit)
- **Standardized on a single Python version (3.12) + uv everywhere.** Removed per-OS native Python
  installs and plain-`pip`/`venv` paths from the setup guide and README; `requires-python` tightened
  to `>=3.12,<3.13` and CI matrix reduced to 3.12 only. `pip install awscli` (deprecated v1) replaced
  with a pointer to the AWS CLI v2 install.
- **Fixed first-five-minutes blockers:** README's first real command now includes the required
  `--email`; clarified that the CPU smoke run yields near-zero F1 (plumbing check, not the 0.846
  validated number); fixed dead links (`docs/README.md`, `scripts/neuron_migration.py`,
  `examples/quickstart/`, dashboard path) and pruned the README/tutorial TOCs to real sections.
- **Discoverability:** rewrote `examples/use_cases/README.md` with a suggested learning order
  surfacing all five validated examples (NER → satellite → utilization spike → distributed → Qwen3
  LoRA); added a "Start here" reading path and reverse-nav "Where this fits" footers across the
  conceptual docs and the debugging front door.
- **Pedagogy gaps closed:** define **MFU** and the **128×128 systolic array** in plain language in
  the entry doc (`choose_your_path.md`); added the bf16-inputs/**FP32-accumulation** reassurance and
  a lazy-execution/`mark_step` mental-model intro to best-practices; corrected "two failures" → three
  in the debugging walkthrough.

### Removed (learner-experience audit)
- Deleted stale/contradictory legacy material that undercut the validated tier: the CUDA-API-ridden
  `docs/error_handling_debugging.md` and `docs/troubleshooting/` (superseded by
  `neuron_tools_and_debugging.md` + the runnable debugging walkthrough), and two examples that
  contradicted the "real data, no toys" promise — `financial_modeling.py` (CPU-only, synthetic
  fallback, hand-typed cost claims) and `aws_open_data.py` (all loaders returned `np.random` mock
  data). Stripped the false "✅ validated" claim from `security_compliance_patterns.py` and labeled it
  a read-don't-run reference.

### Added
- Hardware-validation harness (`validation/`): provenance capture, example registry,
  `spawn`/`awscli` launcher with auto-terminate + cost ceiling, and `VALIDATED.md` status
  rendering. ([#1])
- Research-grade biomedical NER fine-tune example (`examples/use_cases/biomedical_ner.py`) on the
  real NCBI-disease corpus, with entity-level F1 and the `run(config)` harness contract.
- `docs/trainium_development_best_practices.md` — "build in the form the hardware wants",
  grounded in findings reproduced on a real trn1.2xlarge:
  - HF v5 default **SDPA attention produces `nan` on the Neuron bf16 path**; `attn_implementation=
    "eager"` fixes it (loss 1.13, matching CPU fp32) **without disabling bf16**. ([#5])
  - Fixed batch shapes (`drop_last`) compile in ~2 graphs vs 7+ for ragged shapes.
- `CHANGELOG.md` (Keep a Changelog) and SemVer 2.0.0 adoption.
- GitHub project structure: milestones (v0.1.0 → v1.0.0), `type:`/`area:`/`status:` label
  taxonomy, and tracking issues.
- **Learner-expectations framing** throughout — main tutorial and each chapter/example open with
  "assumed knowledge / what you'll be able to do".
- `docs/choose_your_path.md` — decision guide mapping research domains and problem-shapes to
  Trainium fit (with honest "use a GPU instead" verdicts) and a starting example.
- `docs/neuron_tools_and_debugging.md` — Neuron tools/profiling/tracing/simulator chapter
  (neuron-ls/top/monitor, Neuron Explorer, torch_xla profiler, NKI simulation, compile cache),
  with a symptom→tool table. Public sources; thin areas flagged.
- `examples/debugging/diagnose_common_failures.py` (+README) — runnable reproduction of the
  bf16 SDPA→`nan` and recompile-storm failures, with diagnosis + fix.
- `docs/novel_kernels_on_trainium.md` — Trainium architecture (quoted from the public NKI
  architecture guide) + a "does your problem map?" framework + the novel-kernel thesis: a
  **better numerical result** via FP32-resident fusion (PSUM always accumulates FP32), not just speed.
- `examples/distributed/data_parallel_ner.py` (+README) — real multi-NeuronCore data-parallel
  training (torchrun + XLA DDP), demonstrating gradient all-reduce and Neuron-correct checkpointing.
- Satellite land-cover CV example (`examples/use_cases/satellite_landcover.py`, +README) — EuroSAT
  10-class residual CNN with a CPU smoke path, the `run(config)` harness contract, and an optional
  `torchrun` data-parallel mode.
- **`examples/use_cases/cv_utilization_spike.py` (+README) — *measures* Trainium under-utilization.**
  A controlled CNN-vs-ViT experiment (same device/input/batch) reporting achieved TFLOP/s.
  **Measured on a real trn1.2xlarge: the ViT achieves 5.1× the small CNN's TFLOP/s while doing 2.7×
  fewer FLOPs (CNN 1.07 vs ViT 5.51 TFLOP/s; 307 ms vs 22 ms/step)** — proving a small CNN starves the
  128×128 systolic array. On CPU the ordering flips, isolating the cause to the hardware's shape. This
  turns "build in the form the hardware wants" from advice into a number.

### Changed
- **Qwen3-8B LoRA validated through a full epoch on trn1.32xlarge (32 NeuronCores).** Loss 1.93→1.43,
  steady-state ~5 s/step / ~13.5k tok/s / MFU ~29%. Documented the measured **per-step compile decay**
  (step 1 ~119 s → step 4+ ~5 s, a ~20-40× cliff) and that a warm S3 cache removes the cold phase on
  re-run, plus three real gotchas (32-rank HF-hub download race → pre-fetch once; `HF_HUB_OFFLINE`
  breaks the post-train hub-cache sync; `TrainOutput.training_loss` reports `nan` on XLA so the metric
  is now derived from `trainer.state.log_history`). Best-practices §1c gained a "slow first step is
  compilation" subsection.
- **Compile-cache guidance promoted for the cloud workflow** (best-practices §1b): on a fresh
  instance a *local* cache is always cold, so an **S3** `NEURON_COMPILE_CACHE_URL` is what actually
  saves the recompile tax across reprovisions. Added compiler-version pinning + cache-key caveats, and
  wired a `--cache-url` flag into the validation harness (exports the env on the launched instance).
- Tutorial refreshed for **June 2026**: Neuron SDK 2.30.0, PyTorch 2.9 (XLA path), a brief
  public note that 2.9 is the last XLA version, and Trainium-for-inference positioning.
- Tooling modernized to **ruff** (lint+format), **uv**, pinned Python (3.12), and CI.
- Fixed on-ramp blockers: README/quick-start/local-setup dead links, wrong script names, and
  stale versions reconciled to the uv + Neuron 2.30 / PyTorch 2.9 path.

### Removed
- Redundant `setup.py` (consolidated into `pyproject.toml`).
- Toy/synthetic examples (easter-eggs, `np.random` "genomics"/"computer vision"); remaining
  mock/stale/illustrative examples quarantined to `examples/_legacy/` with an honest banner.

[Unreleased]: https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/compare/main...HEAD
[#1]: https://github.com/scttfrdmn/aws-trainium-tutorial-for-research/issues/1
