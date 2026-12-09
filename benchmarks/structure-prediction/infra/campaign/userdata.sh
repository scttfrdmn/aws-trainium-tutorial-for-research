#!/bin/bash
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
#
# User data for a campaign host we own (trn2 Capacity Block, x86 compile host, g7e). Runs as root
# at boot: lagotto/spawn append it after spored's install; infra/launch.py --user-data-file
# appends it after its TTL shutdown line. Fill every <NAME> first (the renderer refuses to leave
# one), e.g.
#   python -m harness.campaign render --set BLOCK=example-trn2-block HARNESS_SHA=<sha> ... > ud.sh
# It clones this repository at HARNESS_SHA and runs infra/campaign/run.sh as ubuntu. The
# completion file is written on every exit path (spored terminates on it); SHUTDOWN=1 also shuts
# the instance down, for launches without spored (infra/launch.py).
set -uo pipefail
export SP_BLOCK='<BLOCK>' SP_HARNESS_SHA='<HARNESS_SHA>' SP_FORK_REF='<FORK_REF>'
export SP_PLATFORM='<PLATFORM>' SP_ROLE='<ROLE>' SP_REGION='<REGION>' SP_DEADLINE='<DEADLINE>'
export SP_S3_PREFIX='<S3_PREFIX>' SP_NEFF_PREFIX='<NEFF_PREFIX>' SP_MSA_PREFIX='<MSA_PREFIX>'
export SP_MODE=exclusive SP_COMPLETION_FILE=/var/tmp/sp-campaign.done
export SP_KEEP_ON_FAIL=0   # 1: a failed run writes $SP_COMPLETION_FILE.failed instead; the box lives to its TTL
SHUTDOWN='<SHUTDOWN>'
U=ubuntu
export SP_WORK=/home/$U/sp-campaign
R=$SP_WORK/repo
exec >> /var/log/sp-campaign-userdata.log 2>&1

finish() {
  rc=$?
  if [ "$SP_KEEP_ON_FAIL" = 1 ] && [ "$rc" != 0 ]; then
    [ -e "$SP_COMPLETION_FILE.failed" ] || printf '{"campaign": "userdata", "rc": %d}\n' "$rc" > "$SP_COMPLETION_FILE.failed"
    return
  fi
  [ -e "$SP_COMPLETION_FILE" ] || printf '{"campaign": "userdata", "rc": %d}\n' "$rc" > "$SP_COMPLETION_FILE"
  if [ "$SHUTDOWN" = 1 ]; then shutdown -h +1 "sp campaign done rc=$rc"; fi
}
trap finish EXIT

echo "userdata start $(date -u +%FT%TZ)"
rm -f "$SP_COMPLETION_FILE"
install -d -o "$U" -g "$U" "$SP_WORK" || exit 1
[ -d "$R/.git" ] || sudo -u "$U" -H git clone -q https://github.com/scttfrdmn/aws-trainium-tutorial-for-research "$R" || exit 1
sudo -u "$U" -H git -C "$R" checkout -q "$SP_HARNESS_SHA" || exit 1
sudo -u "$U" -H \
  --preserve-env=SP_BLOCK,SP_HARNESS_SHA,SP_FORK_REF,SP_PLATFORM,SP_ROLE,SP_REGION,SP_DEADLINE,SP_S3_PREFIX,SP_NEFF_PREFIX,SP_MSA_PREFIX,SP_MODE,SP_COMPLETION_FILE,SP_WORK,SP_KEEP_ON_FAIL \
  bash "$R/benchmarks/structure-prediction/infra/campaign/run.sh" --harness-dir "$R"
