<!-- Copyright 2026 Scott Friedman. SPDX-License-Identifier: Apache-2.0 -->

# Campaign runner

`harness.campaign` runs a block's stages from a YAML file (`blocks/<name>.yaml`) on a host. It
works on a box we own (a Capacity Block, a spawn-launched x86 compile host or a g7e). It also
works on a shared trn2 box that the trn2 coordinator schedules. `run.sh` is the host bootstrap.
It clones this repository and the boltz-neuron fork, sets up the venv, runs the campaign and
always writes the completion file, which spored acts on when `on_complete: terminate` is set
(with `--keep-on-fail`, a failed run writes `<completion file>.failed` instead). Tracking
issue: #134.

| File | Purpose |
|---|---|
| `blocks/example-trn2-block.yaml` | block 1 of #135 (skeleton, both modes) |
| `blocks/example-x86-compile.yaml` | off-box NEFF warming on an x86_64 host |
| `blocks/example-g7e.yaml` | stock drift check, then GPU-tuned rows |
| `run.sh` | bootstrap on the host (`--help`) |
| `userdata.sh` | user-data template that clones at a SHA and runs `run.sh` as ubuntu |
| `spawn/*.yaml` | lagotto spawn-configs (trn2 block, x86 compile, g7e) |
| `spawn/iam-s3-prefix.json` | instance policy scoped to one bucket prefix |

Templates hold `<NAME>` placeholders and never real IDs, prices or account numbers. Fill them
with `python -m harness.campaign render`, which refuses to leave any placeholder outside `#`
comments. The runner also refuses a block YAML that still holds one; `--dry-run` lists them.

## What a stage is

Each stage has a `name`, `kind`, `budget_s` (used by the deadline guard), `timeout_s` per step,
`retries`, `env` and `mode_lock`. Kind-specific keys are `targets`, `groups`, `seeds`, `ds`,
`workers`, `lnc`, `args`, `run` and `check`. A stage expands into steps, each one command:

| kind | steps |
|---|---|
| `bootstrap` | clone the extra `repos`, sync the MSAs, write the inputs, check every MSA is there, fetch and check the Boltz weights (from `weights_prefix` first), then `run` |
| `restore_cache` | download and extract each NEFF archive (name `cache_restore_lnc<N>` so the cost table bills it) |
| `predict` / `profile` | one `harness.run predict` per target × ds × seed on the stage's cores; ds > 1 runs in 1-sample chunks (#106) |
| `warmbatch` | one `harness.run warmbatch` per group × ds × seed. A neuron group may put at most 3 shapes on a worker: 5 hung the device |
| `compile` | `predict` steps whose job is to fill the NEFF cache. A NEFF archive follows. `on_device: true` puts them on the chip |
| `archive` | tar `neff_lnc<N>` + `inductor_lnc<N>` and upload them with an index |
| `shell` | `run` commands; `{py}`, `{out}`, `{work}`, `{bn}`, `{repo_<name>}`... are filled and shell-quoted |

Other stage keys: `cores` (explicit core list), `repo` (a second checkout from `repos`, e.g. the
upstream port for the flags-off identity check), `outputs` (extra paths to sync),
`step_budget_s`, `sampling_steps`, `ds5_chunked`, `big_neff_bytes`, `note`. Unknown keys are
errors; top-level `x-*` keys hold YAML anchors.

Every step runs in its own session through `harness.run.execute` (#125). Inside the session:
the shared-box locks, then the CPU set, then `timeout --foreground --kill-after=30 T`, then the
command. A timeout or a signal takes the whole process tree. A `check` command runs after a
stage's steps and fails the stage on a non-zero exit. `on_fail: stop` skips the remaining
stages except those marked `always: true`. `when: {stage: X, miss_rate_above: R}` runs a stage
only if the NEFF check X missed more than R. `when: {stage: X, ok: true}` runs it only if the earlier
stage X ended ok (or was resumed as ok); `ok: false` only if X did not (failed, incomplete, skipped,
excluded). A pair of them picks one arm from the result of a gate stage, unattended; the dry-run
plan schedules the `ok: true` arm.

**Deadline guard.** A stage starts only if `now + budget_s` is no later than the deadline minus
`margin_min` (default 45). No step runs past the deadline minus `kill_margin_min` (default 10),
and in coordinated mode none runs past its window's end.

**After each stage.** The stage's outputs are synced to
`<s3-prefix>/results/<campaign>/<stage>/` (processed inputs and worker shards are excluded).
A record goes into `stages.json` (the `harness.stages` file that run.sh's `boot` and `setup`
records share) and is uploaded with the logs. Compile stages then upload
`<neff_tag>_lnc<N>_<campaign>_<stage>.tgz` and its `.index.json` to `<neff-prefix>/`.

**Finish.** The completion file (default `/var/tmp/sp-campaign.done`) holds
`{"campaign", "rc", "finished", "stages": {name: status}}`. With `run.sh --keep-on-fail`
(`SP_KEEP_ON_FAIL=1`; `userdata.sh` has the same switch), a run that exits non-zero writes it as
`<completion file>.failed` and skips `--shutdown`, so the box stays up for debugging until its
TTL. The exit codes:

| Exit code | Meaning |
|---|---|
| 0 | every stage `ok`, `not-needed` or excluded |
| 1 | a stage failed, was skipped by the guard or was incomplete |
| 2 | config error |
| 128+N | signal N |

**Tracks** (exclusive mode only; #162). Top-level `tracks` names a set of env settings and a CPU
set per track, for example one GPU each:

```yaml
tracks:
  s: {env: {CUDA_VISIBLE_DEVICES: "0"}, cpus: "0-11,96-107"}
  k: {env: {CUDA_VISIBLE_DEVICES: "4"}, cpus: "48-59,144-155"}
```

A stage with `track: s` gets that env (the defaults' env, then the track's, then the stage's own;
the nearest wins), and its steps run under `taskset -c` with that CPU set. Consecutive track
stages form a run. Each track in the run starts in its own thread when the run starts and runs
its stages in order. A stage without a track waits until every track has finished. A `when` may
name a stage on the same track or one before the run, never one on another track of the same run
(which has no defined order). The deadline guard applies to each stage as usual. The dry-run plan
starts every track with the run and counts the run's longest track in the total. A signal stops
every track: the running stages are recorded `interrupted`, and no new stage starts. On GPU hosts
`harness.run` hands the track's `CUDA_VISIBLE_DEVICES` to Boltz. The manifest records it
(`accelerator.visible_devices`) along with the vCPUs the run may use (`host.cpu_affinity`), and
the cost table prices the row at those GPUs' share of the instance (`price_share`, sp-cost/1.5).
`blocks/gpu-tracks.yaml` runs the GPU-tuned rows one per GPU on a p5en.48xlarge.

## The two modes

**exclusive:** a box we own. There are no locks, and the stages use the cores they ask for.

**coordinated:** a shared trn2 box. Copy the block YAML and set `coordinated.windows` to the
coordinator's assignment. Each window has a `lock` (`host`, `shared-core` with its `cores`, or
`exclusive`) and a start and end.

- Every stage runs in the first window of its kind that fits its budget, and waits for that
  window to open. `none` stages fit any window.
- A `shared-core` step runs under `flock -s -o -w W chip.lock` and `flock -x -o -w W core<N>.lock`
  (exit 75 if a lock wait times out). It is pinned to `cpu_sets[N]` (0,6 and 1,7 for cores 2 and
  3), with `timeout_s` at most 1140 s (19 min). Each step takes the locks again, so other lanes
  get the chip between steps.
- An `exclusive` stage logs to CHIP_LOCK.md, creates `chip.want_x.sp` and `chip.want_x`, and then
  takes `chip.lock` exclusively with `fcntl` from the runner. Its fds are not inherited by
  children. The lock is held across consecutive exclusive stages in the same window. On release,
  `chip.want_x` is removed only if no lane still wants the chip.
- Nothing new starts while another lane's `chip.want_x.*` exists. A step gives up if the wait
  outlasts its window.
- Host-only work runs under `nice -n 19` on `host_cpus`. HOME and TMPDIR are private, and the
  venv is private (`infra/private_neuron_venv.sh`, #107).
- Lock events go to `/home/ubuntu/CHIP_LOCK.md` as `<ISO8601Z> sp <scope>: <message>`, where the
  scope is `host`, `chip` or `core2,core3`. Nothing is ever shut down.
- At the end, whatever the outcome, the lane releases each core in `cpu_sets`:
  `<ISO8601Z> <lane> core<N>: done (core <N> released)`. The other lanes wait for this line.

## Commands

All from `benchmarks/structure-prediction` on the workstation unless noted.

**1. Check a block.** This validates the YAML and prints the schedule with budgets. It runs
nothing:

```bash
python -m harness.campaign run infra/campaign/blocks/example-trn2-block.yaml --dry-run -v \
  --start 2026-12-08T11:30:00Z --deadline 2026-12-09T11:30:00Z
python -m harness.campaign run infra/campaign/blocks/example-trn2-block.yaml --dry-run --mode coordinated
```

**2. Render the user data and the IAM policy** (scratch under `~/.xtmp`):

```bash
python -m harness.campaign render --set BLOCK=example-trn2-block HARNESS_SHA=$(git rev-parse HEAD) \
  FORK_REF=<FORK_REF> PLATFORM=neuron ROLE=trn2 REGION=<BLOCK_REGION> DEADLINE=<BLOCK_END_ISO8601Z> \
  S3_PREFIX=s3://<BUCKET>/sp NEFF_PREFIX=s3://<BUCKET>/sp/neff MSA_PREFIX=s3://<BUCKET>/sp/msas \
  SHUTDOWN=0 > ~/.xtmp/sp-ud-block1.sh
python -m harness.campaign render --template infra/campaign/spawn/iam-s3-prefix.json \
  --set BUCKET=<BUCKET> PREFIX=sp > ~/.xtmp/sp-iam.json
aws ssm get-parameter --region <BLOCK_REGION> --query Parameter.Value --output text \
  --name /aws/service/neuron/dlami/torch-neuronx-2.14.0/ubuntu-24.04/latest/image_id   # read-only
```

**3. trn2 Capacity Block.** The owner buys the block (`truffle capacity-blocks`, then
`spawn capacity-block purchase`). Then:

```bash
python -m harness.campaign render --template infra/campaign/spawn/trn2-capacity-block.yaml --set \
  BLOCK_REGION=<BLOCK_REGION> NEURON_DLAMI_AMI_ID=<AMI_FROM_SSM> RENDERED_USERDATA=$HOME/.xtmp/sp-ud-block1.sh \
  RENDERED_IAM_POLICY=$HOME/.xtmp/sp-iam.json S3_PREFIX=s3://<BUCKET>/sp > ~/.xtmp/sp-block1.yaml
lagotto launch --reservation-id <CAPACITY_RESERVATION_ID> --at-reservation-start --spawn-config ~/.xtmp/sp-block1.yaml
```

**Fallback until spore-host/spawn#205 (trn2.3xlarge in spawn) lands.** Render the user data with
`SHUTDOWN=1`, because there is no spored and the box must shut itself down. Its instance profile
must carry the scoped policy above. `plan` prints the command and launches nothing:

```bash
python infra/launch.py plan trn2 --region <BLOCK_REGION> --az <BLOCK_AZ> --reservation-id <CAPACITY_RESERVATION_ID> \
  --key-name <KEY> --iam-instance-profile <PROFILE> --user-data-file ~/.xtmp/sp-ud-block1.sh
python infra/launch.py launch trn2 ... --yes     # the same arguments
```

The launch.py user data runs `shutdown -h +1440` first and the campaign second. The box
terminates at its TTL or one minute after the campaign ends, whichever comes first.

**4. Coordinated shared box.** Run as ubuntu on the box, after the coordinator assigns windows:

```bash
D=/home/ubuntu/agent-sp-campaign
git clone -q https://github.com/scttfrdmn/aws-trainium-tutorial-for-research $D/repo && git -C $D/repo checkout -q <SHA>
cp $D/repo/benchmarks/structure-prediction/infra/campaign/blocks/example-trn2-block.yaml $D/block.yaml   # edit windows
setsid nohup bash $D/repo/benchmarks/structure-prediction/infra/campaign/run.sh --mode coordinated \
  --block $D/block.yaml --harness-dir $D/repo --fork-ref <FORK_REF> --work $D \
  --s3-prefix s3://<BUCKET>/sp --neff-prefix s3://<BUCKET>/sp/neff --msa-prefix s3://<BUCKET>/sp/msas \
  --region <REGION> --deadline <LAST_WINDOW_END> --completion-file $D/done.json > /dev/null 2>&1 < /dev/null &
grep " sp " /home/ubuntu/CHIP_LOCK.md | tail
```

**5. Off-box compile host** (x86_64, booted from the same Neuron DLAMI):

```bash
python -m harness.campaign render --set BLOCK=example-x86-compile HARNESS_SHA=$(git rev-parse HEAD) \
  FORK_REF=<FORK_REF> PLATFORM=neuron ROLE=x86-compile REGION=<REGION> DEADLINE=+450m \
  S3_PREFIX=s3://<BUCKET>/sp NEFF_PREFIX=s3://<BUCKET>/sp/neff MSA_PREFIX=s3://<BUCKET>/sp/msas \
  SHUTDOWN=0 > ~/.xtmp/sp-ud-x86.sh
python -m harness.campaign render --template infra/campaign/spawn/x86-compile.yaml --set REGION=<REGION> \
  NEURON_DLAMI_AMI_ID=<AMI_FROM_SSM> RENDERED_USERDATA=$HOME/.xtmp/sp-ud-x86.sh \
  RENDERED_IAM_POLICY=$HOME/.xtmp/sp-iam.json > ~/.xtmp/sp-x86.yaml
lagotto watch "r7i.8xlarge,r7i.12xlarge" --action spawn --until-landed --spawn-config ~/.xtmp/sp-x86.yaml
```

The comment at the top of `spawn/x86-compile.yaml` gives the same launch as `spawn launch` flags.

**6. g7e:**

```bash
python -m harness.campaign render --set BLOCK=example-g7e HARNESS_SHA=$(git rev-parse HEAD) FORK_REF=- \
  PLATFORM=gpu ROLE=g7e REGION=<REGION> DEADLINE=+690m S3_PREFIX=s3://<BUCKET>/sp NEFF_PREFIX= \
  MSA_PREFIX=s3://<BUCKET>/sp/msas SHUTDOWN=0 > ~/.xtmp/sp-ud-g7e.sh
python -m harness.campaign render --template infra/campaign/spawn/g7e.yaml --set REGION=<REGION> \
  GPU_DLAMI_AMI_ID=<AMI_FROM_SSM> RENDERED_USERDATA=$HOME/.xtmp/sp-ud-g7e.sh \
  RENDERED_IAM_POLICY=$HOME/.xtmp/sp-iam.json > ~/.xtmp/sp-g7e.yaml
lagotto watch "g7e.2xlarge" --action spawn --until-landed --spawn-config ~/.xtmp/sp-g7e.yaml
```

The GPU-tuned rows pass `--skip-null-guidance` to `harness.run warmbatch`. That flag is being
added in parallel, so the stage fails until it lands. The drift check needs the published g7e
`model_s` for its two targets in the block YAML.

**Rerun after a crash** (on the host): `run.sh` with the same arguments skips a venv that is
already set up. Add `--resume` to a direct `python -m harness.campaign run` to skip stages that
are already `ok` in `stages.json`. `--only` and `--skip` select stages.

## The off-box compile and the cache-hit check

The x86 block compiles each shape in compile-only mode, using the trnsci#118 overrides
`TORCH_NEURONX_COMPILE_ONLY=1`, `NEURON_PLATFORM_TARGET_OVERRIDE=trn2`,
`NEURON_RT_FAKE_INSTANCE_TYPE` and `NKI_ENABLE_TRACE_CACHE=0`. It runs through `harness.run predict`
into `neff_lnc2/`, then archives that directory. The block's first device stages restore the
archive and measure whether the device actually hits it.

What is known (#98, #113):

- The NEFF key is xxh3 of `module.mlir` plus the compiler flags and version. The toolchain must
  be identical, so boot both hosts from the same DLAMI AMI. trnsci's
  `warm_neuron_cache.py check` compares them against the box's manifest (block 1 stage
  `toolchain_manifest`).
- In the 8eil test, compile-only aborted inside torch.compile with `expected OutputCode`. Only
  the small eager NEFFs (≤ 0.2 MB) carried over, not the diffusion graphs (2–6 MB). Until
  compile-only supports torch.compile, expect the off-box cache to save little.
- boltz-neuron's own AOT and inductor layer keys on the torch_neuronx source hash. A private venv
  (shared boxes) puts torch_neuronx at a different path. Whether that changes the keys is
  untested, so run the compile host with the same `--work` and venv mode as the device host.

How block 1 measures it: `cache_hit_check` runs one predict per (target, ds), one at a time,
straight after `cache_restore_lnc2`. It inventories `neff_lnc2/` before and after each step. A
shape misses if it compiled a NEFF of at least `big_neff_bytes` (0.5 MB) on the device. The
result goes to `results/<campaign>/cache_hit_check/neff_check.json` and to the stage's record in
`stages.json`. It holds the shapes, misses, `hit_rate`, the missed (target, ds) pairs, and the
new NEFFs and bytes.

If the miss rate is above 0.10, `compile_missing_lnc2` compiles the remaining shapes on the box
and skips the ones the check already compiled. `archive_final` uploads the on-box NEFFs for the
next block. This test is a proxy: it counts the large NEFFs compiled, not cache-lookup counters.
trnsci's `verify` reads those counters, but only for pytest units.

## Off-box warming rules (measured 2026-12-01, #134)
An x86 test (r7i.8xlarge, the same SDK 2.33.1 Neuron DLAMI, no Trainium) found what makes off-box NEFFs hit on the device:

1. **Turn off the port's bundled AOTAutograd cache in compile-only mode.** With `BOLTZ_NEURON_AOT_CACHE=0`, and `TORCHINDUCTOR_AUTOGRAD_CACHE=0 TORCHINDUCTOR_FX_GRAPH_CACHE=0`, every compute graph compiles. With the cache on, torch.compile aborts with `expected OutputCode, got function` (#98). The runner adds these, plus the trnsci#118 compile-only variables, to every off-box `compile` stage (`COMPILE_ONLY_ENV`).
2. **Set the port's trn2 defaults explicitly.** The preamble picks them from `/sys/devices/virtual/dmi/id/product_name`, so an x86 host silently compiles the stock layers instead. The runner parses them from the checked-out `boltz_neuron/preamble.py` (`port_trn2_defaults`). A stage's own `env` still wins.
3. **Use the same absolute paths on both hosts.** torch.compile NEFF keys include Python source locations: the same function in another directory or file gets a new key, while eager graphs don't. So keep the same work dir (`/home/ubuntu/...` on any host; `run.sh` creates it with sudo), the same venv mode (DLAMI venv, or the private venv at `{work}/venv`), the fork installed into site-packages (not a `PYTHONPATH` clone), and the same code SHA. With window 9's paths mirrored, 83 % of keys and 8 of 10 large graphs matched its on-box cache.
4. **Bootstrap on x86:** with no `/dev/neuron*`, `run.sh` exports the compile-only variables for the whole run (setup and every step), and takes ownership of the DLAMI venv and its `/source-repos` torch-neuronx when another user owns them.

Block 1's `cache_hit_check` still measures the real hit rate. The remaining misses look like graphs whose branches depend on placeholder data.

### Window 10 layout (coordinator, 2026-12-01)
Planned to match window 9 exactly:
- user `ubuntu`;
- AMI ami-04d1699041ef4da6c, the SDK 2.33.1 DLAMI, in ap-southeast-4c;
- the base venv at `/opt/aws_neuronx_venv_torch_neuronx_2_14_0`, read-only;
- the lane dir `/home/ubuntu/agent-sp`, with a private venv at `/home/ubuntu/agent-sp/venv`.

Warm off-box to match:
- **work dir and venv:** `--work /home/ubuntu/agent-sp --private-venv`, on the same AMI ID (an x86 instance in ap-southeast-4) or the same DLAMI build;
- **fork install:** the fork at the pinned SHA, installed into that venv by `setup.sh`;
- **tuned runs:** use the installed fork with flags set, never a second checkout on `PYTHONPATH`.

## Known pitfalls (window 10)

Found in real use on 2026-12-06/08 (#134), and now handled by the runner:

1. **neuronx-cc not found** (`posix_spawn failed: No such file or directory`). torch_neuronx
   runs neuronx-cc by name, and it lives in the venv's `bin`. `run.sh` now puts the bin
   directory of the interpreter it runs on `PATH` for the whole campaign. That is `{work}/venv`
   with `--private-venv`, `$NEURON_VENV` otherwise, or the directory of `--python`.
2. **torch_neuronx fails to load on an x86 compile host** (`Failed to load the backend
   extension`). With no `/dev/neuron*`, `run.sh` exports the compile-only variables for the
   whole run, not only for setup. A stage's own `lnc` still sets `NEURON_LOGICAL_NC_CONFIG`.
3. **`/home/ubuntu` not traversable.** The DLAMI's own `ubuntu` user has a 750 home. After it
   creates `{work}` with sudo, `run.sh` runs `chmod o+x` on each ancestor the spawn user cannot
   search, and on no other.
4. **The box was terminated by an early failure.** `--keep-on-fail` (`SP_KEEP_ON_FAIL=1`) writes
   `<completion file>.failed` on a non-zero exit, so spored does not terminate the box.
5. **A truncated checkpoint passed bootstrap.** The `weights` step (`python -m harness.campaign
   weights`) checks each file against `pins.BOLTZ_WEIGHTS`: the size, plus the sha256 of
   `boltz2_conf.ckpt`. It deletes a wrong file, including a partial file left by a killed
   attempt, and downloads once more before it fails. Set the top-level
   `weights_prefix: s3://<BUCKET>/sp/boltz-cache/` to sync the weights from S3 first. A
   `SHA256SUMS` file there is checked too. Hugging Face fetches whatever is still missing.
6. **Cores never released on a shared box.** See the coordinated mode above. The runner writes
   the release lines in its `finally`. `run.sh` writes them from its exit trap if the campaign
   was killed, or failed before it started (that case needs PyYAML in the system `python3`).
   Each line is written once.

A stage that references `{repo_<name>}` without a `repos.<name>` entry is now a config error, so
`--dry-run` catches it. Window 10's block lacked `trnsci` for `toolchain_manifest`.
