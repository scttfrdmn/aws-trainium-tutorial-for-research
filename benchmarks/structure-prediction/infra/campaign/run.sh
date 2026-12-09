#!/usr/bin/env bash
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
#
# Campaign host bootstrap (#134): clone this repository at a SHA and the boltz-neuron fork at a
# ref, set up the venv (RUNBOOK-A0 step 5; a private venv on shared boxes, #107), then run
# `python -m harness.campaign run`. On every exit path the completion file is written LAST, after
# the log upload, so spored (on_complete: terminate) or --shutdown ends a box we own. Nothing is
# ever shut down in coordinated mode (the shared box is not ours). With --keep-on-fail a failed
# run writes <completion file>.failed instead and does not shut down: the box lives to its TTL.
#
#   bash infra/campaign/run.sh --block example-trn2-block --harness-sha SHA --fork-ref REF \
#     --s3-prefix s3://BUCKET/sp --neff-prefix s3://BUCKET/sp/neff --msa-prefix s3://BUCKET/sp/msas \
#     --region REGION --deadline 2026-12-09T11:30:00Z
#
# Every option is also an SP_* environment variable (the user data sets those):
#   --block NAME|PATH     SP_BLOCK          a name in infra/campaign/blocks/, or a YAML path
#   --harness-sha SHA     SP_HARNESS_SHA    commit of this repository to run (cloned into WORK/repo)
#   --harness-dir DIR     SP_HARNESS_DIR    use this checkout instead of cloning
#   --fork-ref REF        SP_FORK_REF       scttfrdmn/boltz-neuron ref ('-' = none: GPU hosts)
#   --platform P          SP_PLATFORM       neuron (default) | gpu
#   --role ROLE           SP_ROLE           harness.stages role (default trn2 / g7e by platform)
#   --mode M              SP_MODE           exclusive (default) | coordinated
#   --work DIR            SP_WORK           default /home/ubuntu/sp-campaign
#   --private-venv        SP_PRIVATE_VENV=1 private Neuron venv (default in coordinated mode)
#   --python PY           SP_PYTHON         use this interpreter and skip the venv setup
#   --lock-dir DIR        SP_LOCK_DIR       coordinated: CHIP_LOCK.md and the locks (/home/ubuntu)
#   --s3-prefix URI       SP_S3_PREFIX      results, stages.json, logs
#   --neff-prefix URI     SP_NEFF_PREFIX    NEFF archives
#   --msa-prefix URI      SP_MSA_PREFIX     published MSAs
#   --region R            SP_REGION
#   --deadline T          SP_DEADLINE       ISO-8601 UTC, or +<N>h / +<N>m counted from boot
#   --completion-file F   SP_COMPLETION_FILE  default /var/tmp/sp-campaign.done
#   --keep-on-fail        SP_KEEP_ON_FAIL=1 rc != 0: write F.failed, not F, and no --shutdown
#   --shutdown            SP_SHUTDOWN=1     shut down at the end (infra/launch.py hosts have no spored)
#   --no-sync             SP_NO_SYNC=1      no S3 uploads
#   --dry-run             SP_DRY_RUN=1      print the plan; clone, install and write nothing
set -uo pipefail

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
while [ $# -gt 0 ]; do
  case "$1" in
    --block) SP_BLOCK=$2; shift ;;
    --harness-sha) SP_HARNESS_SHA=$2; shift ;;
    --harness-dir) SP_HARNESS_DIR=$2; shift ;;
    --fork-ref) SP_FORK_REF=$2; shift ;;
    --platform) SP_PLATFORM=$2; shift ;;
    --role) SP_ROLE=$2; shift ;;
    --mode) SP_MODE=$2; shift ;;
    --work) SP_WORK=$2; shift ;;
    --private-venv) SP_PRIVATE_VENV=1 ;;
    --python) SP_PYTHON=$2; shift ;;
    --lock-dir) SP_LOCK_DIR=$2; shift ;;
    --s3-prefix) SP_S3_PREFIX=$2; shift ;;
    --neff-prefix) SP_NEFF_PREFIX=$2; shift ;;
    --msa-prefix) SP_MSA_PREFIX=$2; shift ;;
    --region) SP_REGION=$2; shift ;;
    --deadline) SP_DEADLINE=$2; shift ;;
    --completion-file) SP_COMPLETION_FILE=$2; shift ;;
    --keep-on-fail) SP_KEEP_ON_FAIL=1 ;;
    --shutdown) SP_SHUTDOWN=1 ;;
    --no-sync) SP_NO_SYNC=1 ;;
    --dry-run) SP_DRY_RUN=1 ;;
    -h|--help) sed -n '2,37p' "$SELF"; exit 0 ;;
    *) echo "run.sh: unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

export SP_BLOCK=${SP_BLOCK:-} SP_HARNESS_SHA=${SP_HARNESS_SHA:-} SP_HARNESS_DIR=${SP_HARNESS_DIR:-}
export SP_FORK_REF=${SP_FORK_REF:-} SP_PLATFORM=${SP_PLATFORM:-neuron} SP_MODE=${SP_MODE:-exclusive}
export SP_WORK=${SP_WORK:-/home/ubuntu/sp-campaign} SP_PYTHON=${SP_PYTHON:-} SP_LOCK_DIR=${SP_LOCK_DIR:-/home/ubuntu}
export SP_S3_PREFIX=${SP_S3_PREFIX:-} SP_NEFF_PREFIX=${SP_NEFF_PREFIX:-} SP_MSA_PREFIX=${SP_MSA_PREFIX:-}
export SP_REGION=${SP_REGION:-} SP_DEADLINE=${SP_DEADLINE:-} SP_SHUTDOWN=${SP_SHUTDOWN:-0}
export SP_COMPLETION_FILE=${SP_COMPLETION_FILE:-/var/tmp/sp-campaign.done} SP_NO_SYNC=${SP_NO_SYNC:-0}
export SP_DRY_RUN=${SP_DRY_RUN:-0} SP_HOST_CPUS=${SP_HOST_CPUS:-0,1,6,7} SP_KEEP_ON_FAIL=${SP_KEEP_ON_FAIL:-0}
[ "$SP_PLATFORM" = gpu ] && : "${SP_ROLE:=g7e}"
export SP_ROLE=${SP_ROLE:-trn2}
[ "$SP_MODE" = coordinated ] && : "${SP_PRIVATE_VENV:=1}"
export SP_PRIVATE_VENV=${SP_PRIVATE_VENV:-0}
export SP_HARNESS_URL=${SP_HARNESS_URL:-https://github.com/scttfrdmn/aws-trainium-tutorial-for-research}
export SP_FORK_URL=${SP_FORK_URL:-https://github.com/scttfrdmn/boltz-neuron}
NEURON_VENV=${NEURON_VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0}

W=$SP_WORK
NAME=$(basename "${SP_BLOCK:-campaign}" .yaml)
LOG=$W/logs/run.sh.$NAME.log
CAMPAIGN_DONE=$W/state/$NAME.done
RELEASE=$W/state/core-release.pending   # harness.campaign RELEASE_PENDING: core-release lines still owed
BN=$W/boltz-neuron
RG=(); [ -n "$SP_REGION" ] && RG=(--region "$SP_REGION")
TS=(); [ "$SP_MODE" = coordinated ] && TS=(nice -n 19 taskset -c "$SP_HOST_CPUS")   # host-only work

now() { date -u +%FT%TZ; }
chip() {  # CHIP_LOCK.md line on a shared box: <ISO8601Z> sp <scope>: <message>
  if [ "$SP_MODE" = coordinated ] && [ "$SP_DRY_RUN" != 1 ]; then echo "$(now) sp $1" >> "$SP_LOCK_DIR/CHIP_LOCK.md"; fi
}
die() { echo "FATAL: $1"; exit "${2:-1}"; }
traversable() {  # make each ancestor of $1 searchable by us, top down and only where it is not
  local d=$1 up=()
  while d=$(dirname "$d"); [ "$d" != / ] && [ "$d" != . ]; do up=("$d" ${up[@]+"${up[@]}"}); done
  for d in ${up[@]+"${up[@]}"}; do
    [ -x "$d" ] || { echo "making $d traversable (o+x)"; sudo -n chmod o+x "$d"; } || return 1
  done
}

# Off-box compile host (x86, no Trainium; #134 test 2026-12-01): torch_neuronx imports only in compile-only
# mode. Exported for the whole run (setup and every campaign step: the bootstrap's weights and import
# checks too, window 10); a stage's own env (NEURON_LOGICAL_NC_CONFIG from its lnc) still wins.
DEVICELESS=0
if [ "$SP_PLATFORM" = neuron ] && ! ls /dev/neuron* >/dev/null 2>&1; then
  DEVICELESS=1
  export TORCH_NEURONX_COMPILE_ONLY=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 \
    NEURON_RT_FAKE_INSTANCE_TYPE=trn2.48xlarge NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG:-2} NKI_ENABLE_TRACE_CACHE=0
fi

# ---- internal: the venv setup, timed by harness.stages as stage "setup" ----------------------
if [ "${SP_INTERNAL_SETUP:-0}" = 1 ]; then
  if [ "$DEVICELESS" = 1 ]; then
    # the DLAMI venv and its editable /source-repos torch-neuronx belong to another user
    for d in "$NEURON_VENV" "/source-repos/$(basename "$NEURON_VENV")"; do
      if [ -d "$d" ] && [ ! -w "$d" ]; then sudo -n chown -R "$(id -u):$(id -g)" "$d" || exit 2; fi
    done
  fi
  if [ "$SP_PLATFORM" = neuron ]; then
    if [ "$SP_PRIVATE_VENV" = 1 ]; then
      ${TS[@]+"${TS[@]}"} timeout 2700 bash "$R/infra/private_neuron_venv.sh" "$W" || exit 2
      (cd "$W" && BOLTZ_NEURON_VENV=$W/venv BOLTZ_NEURON_SKIP_SWAP=1 ${TS[@]+"${TS[@]}"} timeout 1800 bash "$BN/scripts/setup.sh") || exit 3
      bash "$R/infra/private_neuron_venv.sh" --check "$W" || exit 4
    else
      (cd "$BN" && timeout 1800 bash scripts/setup.sh) || exit 3
    fi
  else
    python3 -m venv "$W/bz" 2>/dev/null || { sudo -n apt-get -qq update && sudo -n apt-get -qq install -y python3-venv >/dev/null && python3 -m venv "$W/bz"; } || exit 2
    timeout 1800 "$W/bz/bin/pip" install -q "boltz[cuda]==2.2.1" boto3 pyyaml || exit 3
  fi
  exit 0
fi

# ---- the completion file, written last on every exit -----------------------------------------
CPID=
# shellcheck disable=SC2329  # invoked from the EXIT trap
finish() {
  local rc=$?
  trap - EXIT
  [ "$SP_DRY_RUN" = 1 ] && exit "$rc"
  echo "run.sh end rc=$rc $(now)"
  if [ "$SP_MODE" = coordinated ]; then  # a campaign killed with -9 cannot drop its want_x itself
    rm -f "$SP_LOCK_DIR/chip.want_x.sp"
    ls "$SP_LOCK_DIR"/chip.want_x.* >/dev/null 2>&1 || rm -f "$SP_LOCK_DIR/chip.want_x"
    if [ -s "$RELEASE" ]; then  # nor release its cores: the runner removes the file once it has
      while IFS= read -r line; do echo "$(now) $line" >> "$SP_LOCK_DIR/CHIP_LOCK.md"; done < "$RELEASE"
      rm -f "$RELEASE"
    fi
  fi
  chip "host: campaign $NAME run.sh end rc=$rc"
  if [ -n "$SP_S3_PREFIX" ] && [ "$SP_NO_SYNC" != 1 ] && command -v aws >/dev/null; then
    timeout 120 aws s3 cp "$LOG" "$SP_S3_PREFIX/logs/$NAME/run.sh.log" --only-show-errors ${RG[@]+"${RG[@]}"} || true
  fi
  local out=$SP_COMPLETION_FILE keep=0
  if [ "$SP_KEEP_ON_FAIL" = 1 ] && [ "$rc" != 0 ]; then  # spored does not watch this name
    keep=1 out=$SP_COMPLETION_FILE.failed
    echo "keep-on-fail: writing $out instead of the completion file; the box stays up until its TTL"
  fi
  mkdir -p "$(dirname "$out")" 2>/dev/null
  if [ -s "$CAMPAIGN_DONE" ]; then
    cp "$CAMPAIGN_DONE" "$out.tmp" && mv -f "$out.tmp" "$out"
  else
    printf '{"campaign": "%s", "rc": %d, "stage": "run.sh", "finished": "%s"}\n' "$NAME" "$rc" "$(now)" > "$out"
  fi
  if [ "$SP_SHUTDOWN" = 1 ] && [ "$SP_MODE" != coordinated ] && [ "$keep" = 0 ]; then
    sudo -n shutdown -h +1 "sp campaign $NAME finished rc=$rc" || shutdown -h +1 || true
  fi
  exit "$rc"
}
trap finish EXIT
# shellcheck disable=SC2329  # invoked from the signal traps
forward() { [ -n "$CPID" ] && kill -TERM "$CPID" 2>/dev/null; }
trap 'forward; [ -n "$CPID" ] || exit 143' TERM
trap 'forward; [ -n "$CPID" ] || exit 129' HUP
trap 'forward; [ -n "$CPID" ] || exit 130' INT

if [ "$SP_DRY_RUN" != 1 ]; then
  # The work dir is part of every NEFF key (#134): keep the trn2 box's path (/home/ubuntu/...) on any host.
  # The DLAMI's own ubuntu user has a 750 home, so another spawn user also needs its ancestors searchable.
  if ! mkdir -p "$W" 2>/dev/null; then
    sudo -n mkdir -p "$W" && sudo -n chown "$(id -u):$(id -g)" "$W" && traversable "$W"
  fi
  mkdir -p "$W/logs" "$W/state" || die "cannot create $W"
  rm -f "$CAMPAIGN_DONE"
  exec > >(tee -a "$LOG") 2>&1
fi
echo "run.sh start $(now): block=$SP_BLOCK mode=$SP_MODE platform=$SP_PLATFORM work=$W harness=${SP_HARNESS_SHA:-$SP_HARNESS_DIR} fork=$SP_FORK_REF"
[ -n "$SP_BLOCK" ] || die "--block is required" 2
case "$SP_MODE" in exclusive|coordinated) ;; *) die "--mode must be exclusive or coordinated" 2 ;; esac
case "$SP_PLATFORM" in neuron|gpu) ;; *) die "--platform must be neuron or gpu" 2 ;; esac
if [ "$SP_MODE" = coordinated ]; then
  export HOME=$W/home TMPDIR=$W/tmp   # private HOME/TMPDIR on a shared box (window 9)
  [ "$SP_DRY_RUN" = 1 ] || mkdir -p "$HOME" "$TMPDIR"
fi

# ---- deadline: +<N>h / +<N>m count from boot (the TTL starts at launch) ----------------------
case "$SP_DEADLINE" in
  +*[hm])
    n=${SP_DEADLINE#+}; unit=${n: -1}; n=${n%?}
    [[ $n =~ ^[0-9]+$ ]] || die "bad --deadline $SP_DEADLINE (use +<N>h or +<N>m)" 2
    base=$(date +%s); [ -r /proc/uptime ] && base=$(( base - $(cut -d. -f1 /proc/uptime) ))
    t=$(( base + n * $([ "$unit" = h ] && echo 3600 || echo 60) ))
    SP_DEADLINE=$(date -u -d "@$t" +%FT%TZ 2>/dev/null || date -u -r "$t" +%FT%TZ)
    echo "deadline $SP_DEADLINE" ;;
esac

# ---- this repository -------------------------------------------------------------------------
if [ -n "$SP_HARNESS_DIR" ]; then
  REPO=$(cd "$SP_HARNESS_DIR" && pwd) || die "no $SP_HARNESS_DIR"
else
  [ -n "$SP_HARNESS_SHA" ] || die "--harness-sha (or --harness-dir) is required" 2
  REPO=$W/repo
  if [ "$SP_DRY_RUN" = 1 ]; then
    echo "would clone $SP_HARNESS_URL into $REPO at $SP_HARNESS_SHA"
  else
    [ -d "$REPO/.git" ] || git clone -q "$SP_HARNESS_URL" "$REPO" || die "clone $SP_HARNESS_URL failed"
    { git -C "$REPO" fetch -q origin && git -C "$REPO" checkout -q "$SP_HARNESS_SHA"; } || die "checkout $SP_HARNESS_SHA failed"
    git -C "$REPO" log --oneline -1
  fi
fi
R=$REPO/benchmarks/structure-prediction
[ -d "$R/harness" ] || [ ! -d "$REPO/harness" ] || R=$REPO   # --harness-dir may be the harness dir
export R
if [ -f "$SP_BLOCK" ]; then BLOCK_PATH=$(cd "$(dirname "$SP_BLOCK")" && pwd)/$(basename "$SP_BLOCK")
else BLOCK_PATH=$R/infra/campaign/blocks/${SP_BLOCK%.yaml}.yaml; fi
chip "host: campaign $NAME run.sh start (setup is host-only: nice 19, CPUs $SP_HOST_CPUS)"
if [ "$SP_MODE" = coordinated ] && [ "$SP_DRY_RUN" != 1 ]; then
  # Owe the core-release lines from now on, so a setup failure releases the cores too. Best effort: the
  # system python3 may lack PyYAML, and the runner records them again when it starts.
  PYTHONPATH=$R python3 -P -m harness.campaign cores "$BLOCK_PATH" --out "$RELEASE" 2>/dev/null \
    || echo "core-release lines: recorded once the campaign starts"
fi

if [ "$SP_MODE" = exclusive ] && [ -r /proc/uptime ] && [ "$SP_DRY_RUN" != 1 ]; then
  PYTHONPATH=$R python3 -P -m harness.stages boot --out "$W/stages.json" --role "$SP_ROLE" || echo "boot record failed"
fi

# ---- the boltz-neuron fork -------------------------------------------------------------------
if [ "$SP_PLATFORM" = neuron ] && { [ -z "$SP_FORK_REF" ] || [ "$SP_FORK_REF" = - ]; }; then
  [ -n "$SP_PYTHON" ] || die "--fork-ref is required on neuron hosts" 2
fi
if [ -n "$SP_FORK_REF" ] && [ "$SP_FORK_REF" != - ]; then
  if [ "$SP_DRY_RUN" = 1 ]; then
    echo "would clone $SP_FORK_URL into $BN at $SP_FORK_REF"
  else
    [ -d "$BN/.git" ] || ${TS[@]+"${TS[@]}"} git clone -q "$SP_FORK_URL" "$BN" || die "clone $SP_FORK_URL failed"
    { git -C "$BN" fetch -q --tags origin && git -C "$BN" checkout -q "$SP_FORK_REF"; } || die "checkout $SP_FORK_REF failed"
    git -C "$BN" log --oneline -1
  fi
fi

# ---- the venv --------------------------------------------------------------------------------
if [ -n "$SP_PYTHON" ]; then
  PY=$SP_PYTHON
else
  if [ "$SP_PLATFORM" = gpu ]; then PY=$W/bz/bin/python
  elif [ "$SP_PRIVATE_VENV" = 1 ]; then PY=$W/venv/bin/python
  else PY=$NEURON_VENV/bin/python; fi
  STAMP="$SP_PLATFORM $SP_PRIVATE_VENV $SP_FORK_REF"
  if [ "$SP_DRY_RUN" = 1 ]; then
    echo "would set up the $SP_PLATFORM venv (private=$SP_PRIVATE_VENV) -> $PY"
  elif [ "$(cat "$W/state/setup.ok" 2>/dev/null)" = "$STAMP" ]; then
    echo "venv already set up ($STAMP)"
  else
    PYTHONPATH=$R SP_INTERNAL_SETUP=1 python3 -P -m harness.stages time setup --out "$W/stages.json" -- bash "$SELF" \
      || die "venv setup failed"
    echo "$STAMP" > "$W/state/setup.ok"
  fi
fi
# The venv's bin on PATH for the whole campaign: neuronx-cc lives there, and torch_neuronx spawns it
# by name (window 10: every compile failed with "posix_spawn failed" without it).
case "$PY" in */*) VENV_BIN=$(dirname "$PY"); export PATH="$VENV_BIN:$PATH"; echo "PATH starts with $VENV_BIN" ;; esac
[ "$DEVICELESS" = 1 ] && echo "no /dev/neuron*: compile-only env for the whole run"
if [ "$SP_DRY_RUN" != 1 ]; then
  "$PY" -c "import yaml" 2>/dev/null || "$PY" -m pip install -q pyyaml || die "no pyyaml for $PY"
fi

# ---- the campaign ----------------------------------------------------------------------------
args=(run "$BLOCK_PATH" --mode "$SP_MODE" --work "$W" --python "$(printf '%q' "$PY") -P" --completion-file "$CAMPAIGN_DONE")
[ -n "$SP_DEADLINE" ] && args+=(--deadline "$SP_DEADLINE")
[ -n "$SP_S3_PREFIX" ] && args+=(--s3-prefix "$SP_S3_PREFIX")
[ -n "$SP_NEFF_PREFIX" ] && args+=(--neff-prefix "$SP_NEFF_PREFIX")
[ -n "$SP_MSA_PREFIX" ] && args+=(--msa-prefix "$SP_MSA_PREFIX")
[ -n "$SP_REGION" ] && args+=(--region "$SP_REGION")
[ "$SP_MODE" = coordinated ] && args+=(--lock-dir "$SP_LOCK_DIR")
[ "$SP_NO_SYNC" = 1 ] && args+=(--no-sync)
if [ "$SP_DRY_RUN" = 1 ]; then
  echo "would run: (cd $R && PYTHONPATH=$R $PY -P -m harness.campaign ${args[*]})"
  if [ -x "$PY" ] && [ -d "$R/harness" ]; then (cd "$R" && PYTHONPATH=$R "$PY" -P -m harness.campaign "${args[@]}" --dry-run); fi
  exit $?
fi
cd "$R" || die "no $R"
PYTHONPATH=$R "$PY" -P -m harness.campaign "${args[@]}" &
CPID=$!
rc=0; wait "$CPID" || rc=$?
while kill -0 "$CPID" 2>/dev/null; do wait "$CPID"; rc=$?; done   # a forwarded signal: let it clean up
exit "$rc"
