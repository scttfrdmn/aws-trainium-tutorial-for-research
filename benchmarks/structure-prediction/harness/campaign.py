# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Campaign runner: run a block's stages on a box we own or on a coordinated shared box (#134).

    python -m harness.campaign run infra/campaign/blocks/<name>.yaml --dry-run
    python -m harness.campaign run infra/campaign/blocks/<name>.yaml --mode exclusive \
        --deadline 2026-12-05T11:30:00Z --s3-prefix s3://BUCKET/sp --neff-prefix s3://BUCKET/sp/neff \
        --python /opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python
    python -m harness.campaign compare --results DIR --expect T1041=7.9 --tol 0.10
    python -m harness.campaign render --template infra/campaign/userdata.sh --set NAME=VALUE ...

A campaign YAML lists stages in order. Each stage is expanded into steps (one `harness.run`
invocation each, or a shell command) and run in its own session through `harness.run.execute`,
so a timeout or a signal takes the whole process tree (#125). Per step: a GNU `timeout`, retries,
and a log file. After each stage: its outputs are synced to S3, a record goes into stages.json
(the `harness.stages` file, so `cache_restore_lnc<N>` stages are billed by the cost table), and
compile stages are followed by a NEFF archive. The completion file is always written at the end.

Deadline guard: a stage starts only if its `budget_s` ends before the deadline minus the margin
(default 45 min), and no step runs past the deadline minus `kill_margin_min` (default 10 min).

Two modes:

* exclusive: a box we own; no locks.
* coordinated: a shared trn2 box run with the trn2 coordinator. Every stage runs inside a window
  the coordinator assigned. Shared-core steps run under `flock -s -o chip.lock` plus `flock -x -o
  core<N>.lock`, pinned to that core's CPU set, at most 19 min each. Exclusive stages create
  `chip.want_x.<lane>` and `chip.want_x`, then hold `chip.lock` exclusively for the stage. Nothing
  new starts while another lane's `chip.want_x.*` exists. Lock events go to CHIP_LOCK.md as
  `<ISO8601Z> <lane> <scope>: <message>`.

Tracks (exclusive mode only; #162, one row per GPU on a multi-GPU box): top-level `tracks` names
an env (e.g. CUDA_VISIBLE_DEVICES) and a CPU set per track, and a stage's `track` puts it on one.
A run of consecutive track stages runs one thread per track at once, each track's stages in
order; a stage without a track waits for all of them, and the next run starts after it.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from harness import pins
from harness import run as hrun
from harness import stages as hstages

HERE = Path(__file__).resolve().parents[1]  # benchmarks/structure-prediction
KINDS = (
    "bootstrap",
    "compile",
    "restore_cache",
    "predict",
    "warmbatch",
    "profile",
    "archive",
    "shell",
)
LOCKS = ("shared-core", "exclusive", "none")
WINDOW_LOCKS = ("host", "shared-core", "exclusive")
DEVICE_KINDS = ("predict", "warmbatch", "profile")
HOST_KINDS = ("bootstrap", "restore_cache", "archive")
RESERVED_NAMES = ("boot", "setup")  # written by harness.stages from run.sh
LOCK_TIMEOUT_RC = 75  # flock -E: the lock was not acquired in time
TIMEOUT_RCS = (124, 137)
OK_STATUSES = ("ok", "resumed", "excluded", "not-needed")
SHARED_STEP_MAX_S = 1140  # 19 min
# under the work dir; run.sh's finish trap writes these lines if the runner could not
RELEASE_PENDING = Path("state") / "core-release.pending"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
REPO_REF = re.compile(r"\{(repo_[a-z0-9_]+)\}")  # {repo_<name>}: a checkout from repos
PLACEHOLDER_TOKEN = re.compile(r"<([A-Z][A-Z0-9_]+)>")
ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
PROFILE_ENV = {"NEURON_RT_INSPECT_SYS_TRACE_MAX_EVENTS_PER_NC": "30000000"}  # window 9
DS5_CHUNKED = ["--cap-parallel-samples", "--max-parallel-samples", "1"]  # #106 defect B

Executor = Callable[[list[str], dict[str, str]], tuple[int, str, float]]


class ConfigError(ValueError):
    """A campaign YAML that does not validate; the message lists every problem."""


class Interrupted(BaseException):
    """A signal stopped the campaign."""


# --------------------------------------------------------------------------------------------
# time helpers


def parse_time(value: Any, now: float | None = None) -> float | None:
    """Epoch seconds from an ISO-8601 time (UTC if no zone), a YAML datetime or `+6h`/`+90m`."""
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        d = value if value.tzinfo else value.replace(tzinfo=dt.UTC)
        return d.timestamp()
    if isinstance(value, int | float):
        return float(value)
    s = str(value).strip()
    m = re.fullmatch(r"\+(\d+(?:\.\d+)?)([hms])", s)
    if m:
        mult = {"h": 3600, "m": 60, "s": 1}[m.group(2)]
        return (time.time() if now is None else now) + float(m.group(1)) * mult
    s = s.replace(" ", "T", 1)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.UTC)
    return d.timestamp()


def iso(epoch: float | None) -> str | None:
    """ISO-8601 UTC with a Z suffix, to the second."""
    if epoch is None:
        return None
    return dt.datetime.fromtimestamp(epoch, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def hms(seconds: float | None) -> str:
    """Seconds as H:MM:SS."""
    if seconds is None:
        return "-"
    s = int(round(seconds))
    sign = "-" if s < 0 else ""
    s = abs(s)
    return f"{sign}{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def expand_env(value: Any, environ: dict[str, str] | None = None) -> Any:
    """Expand `${VAR}` and `${VAR:-default}` in a global setting (never in stage commands)."""
    if not isinstance(value, str):
        return value
    env = os.environ if environ is None else environ

    def sub(m: re.Match[str]) -> str:
        got = env.get(m.group(1))
        return got if got else (m.group(2) or "")

    return ENV_RE.sub(sub, value)


def fill(text: str, ctx: dict[str, str]) -> str:
    """Replace `{name}` placeholders that ctx knows; leave anything else (shell braces) alone."""
    return PLACEHOLDER_RE.sub(lambda m: ctx.get(m.group(1), m.group(0)), text)


# --------------------------------------------------------------------------------------------
# configuration


@dataclass
class Window:
    """A coordinator-assigned time window on a shared box."""

    lock: str
    start: float
    end: float
    cores: list[int] = field(default_factory=list)


@dataclass
class Coordinated:
    """Shared-box settings (mode: coordinated)."""

    lock_dir: Path = Path("/home/ubuntu")
    lane: str = "sp"
    windows: list[Window] = field(default_factory=list)
    cpu_sets: dict[int, str] = field(default_factory=dict)
    host_cpus: str | None = None
    shared_step_max_s: int = SHARED_STEP_MAX_S
    lock_wait_max_s: int = 1800
    window_margin_s: int = 120
    poll_s: int = 60
    flock: str = "flock"


@dataclass
class Stage:
    """One campaign stage."""

    name: str
    kind: str
    budget_s: int
    timeout_s: int
    retries: int = 0
    env: dict[str, str] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)
    groups: list[list[str]] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [0])
    ds: list[int] = field(default_factory=lambda: [1])
    workers: int = 1
    cores: list[int] | None = None
    lnc: int | None = None
    lncs: list[int] = field(default_factory=list)  # archive
    backend: str | None = None
    mode_lock: str = "none"
    args: list[str] = field(default_factory=list)
    run: list[str] = field(default_factory=list)
    check: str | None = None
    on_fail: str = "continue"
    always: bool = False
    archive_neff: bool = False
    neff_check: bool = False
    big_neff_bytes: int = 500_000
    when: dict[str, Any] | None = None
    archives: list[str] = field(default_factory=list)
    on_device: bool = False  # compile: run on the chip (steps get --core)
    repo: str = "boltz-neuron"
    step_budget_s: int | None = None
    ds5_chunked: bool | None = None
    sampling_steps: int | None = None
    outputs: list[str] = field(default_factory=list)
    track: str | None = None  # tracks: runs alongside the other tracks' stages
    own_env: set[str] = field(
        default_factory=set
    )  # env keys the stage sets (not defaults)


@dataclass
class Track:
    """A parallel track (exclusive mode): its stages' extra env and CPU set."""

    name: str
    env: dict[str, str] = field(default_factory=dict)
    cpus: str | None = None


@dataclass
class Campaign:
    """A parsed campaign YAML plus run-time overrides."""

    name: str
    stages: list[Stage]
    platform: str = "neuron"
    mode: str = "exclusive"
    role: str = "trn2"
    deadline: float | None = None
    margin_s: int = 45 * 60
    kill_margin_s: int = 10 * 60
    work: Path = Path("/home/ubuntu/sp-campaign")
    harness: Path = HERE
    python: list[str] = field(default_factory=lambda: [sys.executable])
    s3_prefix: str = ""
    neff_prefix: str = ""
    neff_tag: str = "neff"
    msa_prefix: str = ""
    weights_prefix: str = ""  # s3://.../boltz-cache: bootstrap syncs the weights first
    region: str = ""
    completion_file: Path = Path("/var/tmp/sp-campaign.done")
    targets_json: Path = HERE / "targets" / "targets.json"
    inputs: Path | None = None
    repos: dict[str, dict[str, str]] = field(default_factory=dict)
    max_shapes_per_worker: int = 3
    timeout_bin: str = "timeout"
    kill_after_s: int = 30
    sync_timeout_s: int = 900
    coordinated: Coordinated = field(default_factory=Coordinated)
    tracks: dict[str, Track] = field(default_factory=dict)
    placeholders: list[str] = field(default_factory=list)  # <NAME> tokens left to fill

    @property
    def stages_json(self) -> Path:
        """The harness.stages file shared with run.sh's boot and setup records."""
        return self.work / "stages.json"

    @property
    def logs(self) -> Path:
        """This campaign's log directory."""
        return self.work / "logs" / self.name

    @property
    def inputs_dir(self) -> Path:
        """Boltz input YAMLs written by the bootstrap stage."""
        return self.inputs or self.work / "inputs"

    def out(self, stage: Stage) -> Path:
        """A stage's output directory (synced to S3 after the stage)."""
        return self.work / "results" / self.name / stage.name

    def repo_path(self, name: str) -> Path:
        """Checkout path of a named repo."""
        r = self.repos.get(name, {})
        return Path(r.get("path") or self.work / name)


STAGE_KEYS = {
    "name", "kind", "budget_s", "timeout_s", "retries", "env", "targets", "groups", "seeds",
    "ds", "workers", "cores", "lnc", "backend", "mode_lock", "args", "run", "check",
    "on_fail", "always", "archive_neff", "neff_check", "big_neff_bytes", "when", "archives",
    "repo", "step_budget_s", "ds5_chunked", "sampling_steps", "outputs", "note",
    "on_device", "track",
}  # fmt: skip
TOP_KEYS = {
    "campaign", "platform", "mode", "role", "deadline", "margin_min", "kill_margin_min",
    "work", "s3_prefix", "neff_prefix", "neff_tag", "msa_prefix", "region", "completion_file",
    "targets_json", "inputs", "repos", "defaults", "stages", "coordinated",
    "max_shapes_per_worker", "timeout_bin", "note", "weights_prefix", "tracks",
}  # fmt: skip
COORD_KEYS = {
    "lock_dir", "lane", "windows", "cpu_sets", "host_cpus", "shared_step_max_s",
    "lock_wait_max_s", "window_margin_s", "poll_s", "flock",
}  # fmt: skip


def _list(v: Any) -> list[Any]:
    if v is None:
        return []
    return list(v) if isinstance(v, list | tuple) else [v]


def _int(v: Any, what: str, errs: list[str], *, minimum: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        errs.append(f"{what}: expected an integer >= {minimum}, got {v!r}")
        return minimum
    return v


def _ints(v: Any, what: str, errs: list[str]) -> list[int]:
    out = []
    for x in _list(v):
        if isinstance(x, bool) or not isinstance(x, int):
            errs.append(f"{what}: expected integers, got {x!r}")
            continue
        out.append(x)
    return out


def _parse_stage(raw: Any, defaults: dict[str, Any], errs: list[str], i: int) -> Stage:
    if not isinstance(raw, dict):
        errs.append(f"stages[{i}]: expected a mapping")
        return Stage(name=f"stage{i}", kind="shell", budget_s=1, timeout_s=1)
    merged = {**defaults, **raw}
    merged["env"] = {**defaults.get("env", {}), **raw.get("env", {})}
    name = str(merged.get("name", f"stages[{i}]"))
    where = f"stage {name}"
    for k in sorted(set(raw) - STAGE_KEYS):
        errs.append(f"{where}: unknown key {k!r}")
    if not NAME_RE.match(name):
        errs.append(f"{where}: name must match {NAME_RE.pattern}")
    if name in RESERVED_NAMES:
        errs.append(
            f"{where}: {name!r} is reserved for run.sh's harness.stages records"
        )
    kind = merged.get("kind")
    if kind not in KINDS:
        errs.append(f"{where}: kind must be one of {', '.join(KINDS)}, got {kind!r}")
        kind = "shell"
    if "budget_s" not in merged:
        errs.append(f"{where}: budget_s is required (the deadline guard uses it)")
    st = Stage(
        name=name,
        kind=kind,
        budget_s=_int(merged.get("budget_s", 1), f"{where}: budget_s", errs, minimum=1),
        timeout_s=_int(
            merged.get("timeout_s", 3600), f"{where}: timeout_s", errs, minimum=1
        ),
        retries=_int(merged.get("retries", 0), f"{where}: retries", errs),
    )
    env = merged.get("env") or {}
    if not isinstance(env, dict):
        errs.append(f"{where}: env must be a mapping")
        env = {}
    st.env = {str(k): str(v) for k, v in env.items()}
    st.own_env = (
        {str(k) for k in (raw.get("env") or {})}
        if isinstance(raw.get("env"), dict)
        else set()
    )
    st.targets = [str(t) for t in _list(merged.get("targets"))]
    groups = _list(merged.get("groups"))
    st.groups = [[str(t) for t in _list(g)] for g in groups]
    st.seeds = _ints(merged.get("seeds", [0]), f"{where}: seeds", errs)
    st.ds = _ints(merged.get("ds", [1]), f"{where}: ds", errs)
    st.workers = _int(merged.get("workers", 1), f"{where}: workers", errs, minimum=1)
    if merged.get("cores") is not None:
        st.cores = _ints(merged["cores"], f"{where}: cores", errs)
    st.on_device = bool(merged.get("on_device", st.cores is not None))
    lnc = merged.get("lnc")
    if kind == "archive":
        st.lncs = _ints(lnc, f"{where}: lnc", errs) or [2, 1]
    elif lnc is not None:
        if lnc not in (1, 2):
            errs.append(f"{where}: lnc must be 1 or 2")
        st.lnc = int(lnc)
    st.backend = merged.get("backend")
    default_lock = (
        "exclusive"
        if kind in DEVICE_KINDS or (kind == "compile" and st.on_device)
        else "none"
    )
    st.mode_lock = merged.get("mode_lock", default_lock)
    if st.mode_lock not in LOCKS:
        errs.append(f"{where}: mode_lock must be one of {', '.join(LOCKS)}")
    st.args = [str(a) for a in _list(merged.get("args"))]
    st.run = [str(c) for c in _list(merged.get("run"))]
    st.check = merged.get("check")
    st.on_fail = merged.get(
        "on_fail", "stop" if kind in ("bootstrap", "restore_cache") else "continue"
    )
    if st.on_fail not in ("continue", "stop"):
        errs.append(f"{where}: on_fail must be continue or stop")
    st.always = bool(merged.get("always", False))
    st.archive_neff = bool(merged.get("archive_neff", kind == "compile"))
    st.neff_check = bool(merged.get("neff_check", False))
    st.big_neff_bytes = _int(
        merged.get("big_neff_bytes", 500_000), f"{where}: big_neff_bytes", errs
    )
    st.when = merged.get("when")
    st.archives = [str(a) for a in _list(merged.get("archives"))]
    st.repo = str(merged.get("repo", "boltz-neuron"))
    if merged.get("step_budget_s") is not None:
        st.step_budget_s = _int(
            merged["step_budget_s"], f"{where}: step_budget_s", errs, minimum=1
        )
    st.ds5_chunked = merged.get("ds5_chunked")
    if merged.get("sampling_steps") is not None:
        st.sampling_steps = int(merged["sampling_steps"])
    st.outputs = [str(o) for o in _list(merged.get("outputs"))]
    if merged.get("track") is not None:
        st.track = str(merged["track"])
    return st


def load(
    path: Path,
    overrides: dict[str, Any] | None = None,
    environ: dict[str, str] | None = None,
) -> Campaign:
    """Parse and validate a campaign YAML; CLI overrides win over the file."""
    text = Path(path).read_text()
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    ov = {k: v for k, v in (overrides or {}).items() if v not in (None, "")}
    errs: list[str] = []
    for k in sorted(set(raw) - TOP_KEYS):
        if not str(k).startswith("x-"):  # x-* keys hold YAML anchors
            errs.append(f"unknown top-level key {k!r}")

    def g(key: str, default: Any = None) -> Any:
        if key in ov:
            return ov[key]
        return expand_env(raw.get(key, default), environ)

    # expanded like the other globals: one block can serve several hosts (#162)
    name = g("campaign")
    if not name or not NAME_RE.match(str(name)):
        errs.append("campaign: a name matching " + NAME_RE.pattern + " is required")
        name = "campaign"
    defaults = raw.get("defaults") or {}
    stages_raw = raw.get("stages") or []
    if not stages_raw:
        errs.append("stages: at least one stage is required")
    stages = [_parse_stage(s, defaults, errs, i) for i, s in enumerate(stages_raw)]
    c = Campaign(name=str(name), stages=stages)
    c.platform = g("platform", "neuron")
    c.mode = g("mode", "exclusive")
    c.role = g("role", "trn2")
    try:
        c.deadline = parse_time(g("deadline"))
    except ValueError as exc:
        errs.append(f"deadline: {exc}")
    c.margin_s = int(float(g("margin_min", 45)) * 60)
    c.kill_margin_s = int(float(g("kill_margin_min", 10)) * 60)
    c.work = Path(g("work", "/home/ubuntu/sp-campaign")).expanduser()
    if ov.get("python"):
        c.python = shlex.split(ov["python"])
    for key in ("s3_prefix", "neff_prefix", "msa_prefix", "weights_prefix"):
        val = str(g(key, "") or "").rstrip("/")
        if val and not val.startswith("s3://"):
            errs.append(f"{key}: must be an s3:// URI, got {val!r}")
        setattr(c, key, val)
    c.neff_tag = str(g("neff_tag", "neff"))
    c.region = str(g("region", "") or "")
    c.completion_file = Path(g("completion_file", "/var/tmp/sp-campaign.done"))
    tj = Path(g("targets_json", "targets/targets.json"))
    c.targets_json = tj if tj.is_absolute() else c.harness / tj
    if g("inputs"):
        c.inputs = Path(g("inputs"))
    c.max_shapes_per_worker = int(g("max_shapes_per_worker", 3))
    c.timeout_bin = str(g("timeout_bin", "timeout"))
    c.repos = {
        str(k): {kk: str(vv) for kk, vv in (v or {}).items()}
        for k, v in (raw.get("repos") or {}).items()
    }
    for r in c.repos.values():
        if "path" in r:
            r["path"] = fill(r["path"], {"work": str(c.work)})
    c.repos.setdefault("boltz-neuron", {"path": str(c.work / "boltz-neuron")})
    c.coordinated = _parse_coordinated(raw.get("coordinated") or {}, errs, ov)
    c.tracks = _parse_tracks(raw.get("tracks") or {}, errs, environ)
    body = "\n".join(ln.split("#", 1)[0] for ln in text.splitlines())  # not in comments
    c.placeholders = sorted(set(PLACEHOLDER_TOKEN.findall(body)))
    validate(c, errs)
    if errs:
        raise ConfigError("\n".join(errs))
    return c


def _parse_tracks(
    raw: Any, errs: list[str], environ: dict[str, str] | None
) -> dict[str, Track]:
    """`tracks: {NAME: {env: {...}, cpus: "0-23"}}`; values take ${VAR} like the globals."""
    if not isinstance(raw, dict):
        errs.append("tracks must be a mapping of track name to {env, cpus}")
        return {}
    out: dict[str, Track] = {}
    for name, spec in raw.items():
        where = f"track {name}"
        spec = spec or {}
        if not NAME_RE.match(str(name)):
            errs.append(f"{where}: name must match {NAME_RE.pattern}")
        if not isinstance(spec, dict):
            errs.append(f"{where}: expected a mapping with env and cpus")
            continue
        for k in sorted(set(spec) - {"env", "cpus"}):
            errs.append(f"{where}: unknown key {k!r}")
        env = spec.get("env") or {}
        if not isinstance(env, dict):
            errs.append(f"{where}: env must be a mapping")
            env = {}
        cpus = expand_env(spec.get("cpus"), environ)
        if cpus is not None and not re.fullmatch(
            r"\d+(-\d+)?(,\d+(-\d+)?)*", str(cpus)
        ):
            errs.append(
                f"{where}: cpus must be a taskset list like 0-11,96-107, got {cpus!r}"
            )
        out[str(name)] = Track(
            name=str(name),
            env={str(k): str(expand_env(v, environ)) for k, v in env.items()},
            cpus=str(cpus) if cpus not in (None, "") else None,
        )
    return out


def _parse_coordinated(
    raw: dict[str, Any], errs: list[str], ov: dict[str, Any]
) -> Coordinated:
    co = Coordinated()
    for k in sorted(set(raw) - COORD_KEYS):
        errs.append(f"coordinated: unknown key {k!r}")
    co.lock_dir = Path(ov.get("lock_dir") or raw.get("lock_dir", co.lock_dir))
    co.lane = str(raw.get("lane", co.lane))
    co.cpu_sets = {int(k): str(v) for k, v in (raw.get("cpu_sets") or {}).items()}
    co.host_cpus = raw.get("host_cpus")
    for key in ("shared_step_max_s", "lock_wait_max_s", "window_margin_s", "poll_s"):
        if key in raw:
            setattr(co, key, _int(raw[key], f"coordinated.{key}", errs, minimum=1))
    co.flock = str(ov.get("flock") or raw.get("flock", "flock"))
    for i, w in enumerate(raw.get("windows") or []):
        where = f"coordinated.windows[{i}]"
        try:
            start, end = parse_time(w.get("start")), parse_time(w.get("end"))
        except (ValueError, AttributeError) as exc:
            errs.append(f"{where}: {exc}")
            continue
        lock = w.get("lock")
        if lock not in WINDOW_LOCKS:
            errs.append(f"{where}: lock must be one of {', '.join(WINDOW_LOCKS)}")
        if start is None or end is None or end <= start:
            errs.append(f"{where}: needs start < end")
            continue
        cores = [int(x) for x in _list(w.get("cores"))]
        if lock == "shared-core" and not cores:
            errs.append(f"{where}: a shared-core window lists its cores")
        co.windows.append(Window(lock=str(lock), start=start, end=end, cores=cores))
    return co


def validate(c: Campaign, errs: list[str]) -> None:
    """Cross-field checks; append messages to errs."""
    if c.mode not in ("exclusive", "coordinated"):
        errs.append(f"mode must be exclusive or coordinated, got {c.mode!r}")
    if c.platform not in ("neuron", "gpu", "cpu"):
        errs.append(f"platform must be neuron, gpu or cpu, got {c.platform!r}")
    if c.deadline is not None and c.margin_s < 0:
        errs.append("margin_min must be >= 0")
    seen: dict[str, int] = {}
    neff_checks: set[str] = set()
    known: set[str] | None = None
    if c.targets_json.exists():
        known = {t["id"] for t in json.loads(c.targets_json.read_text())["targets"]}
    have = set(context(c))  # repo_root and {repo_<name>} for every configured repo
    for i, st in enumerate(c.stages):
        w = f"stage {st.name}"
        texts = [*st.run, *st.args, *st.env.values(), *st.outputs, str(st.check or "")]
        for ref in sorted({r for t in texts for r in REPO_REF.findall(t)} - have):
            # fill() would leave it as is, and the step would fail on the box (#134, window 10)
            errs.append(f"{w}: {{{ref}}} names a repo that is not in repos")
        if known is not None:
            unknown = sorted({*st.targets, *(t for g in st.groups for t in g)} - known)
            if unknown:
                errs.append(
                    f"{w}: targets not in {c.targets_json.name}: {' '.join(unknown)}"
                )
        if st.name in seen:
            errs.append(f"{w}: duplicate name (also stage {seen[st.name] + 1})")
        seen[st.name] = i
        backend = st.backend or c.platform
        if st.kind in ("predict", "profile", "compile") and not (
            st.targets or _when_miss(st)
        ):
            errs.append(f"{w}: targets are required for kind {st.kind}")
        if st.kind in ("predict", "profile", "compile", "warmbatch"):
            if backend not in ("neuron", "gpu", "cpu"):
                errs.append(f"{w}: backend must be neuron, gpu or cpu")
            if backend == "neuron" and st.lnc is None:
                errs.append(f"{w}: neuron stages set lnc (1 or 2)")
            cap = 8 if st.lnc == 1 else 4
            if backend == "neuron" and st.workers > cap:
                errs.append(f"{w}: at most {cap} workers at LNC={st.lnc}")
            for s in st.seeds:
                if not 0 <= s <= 14:
                    errs.append(f"{w}: seeds are 0-14")
            if any(d < 1 for d in st.ds):
                errs.append(f"{w}: ds values are >= 1")
        if st.kind == "warmbatch":
            if not st.groups:
                errs.append(f"{w}: warmbatch needs groups (lists of target IDs)")
            for g in st.groups:
                per = math.ceil(len(g) / st.workers) if g else 0
                if not g:
                    errs.append(f"{w}: empty group")
                elif per > c.max_shapes_per_worker and backend == "neuron":
                    errs.append(
                        f"{w}: group {' '.join(g)} puts {per} shapes on a worker "
                        f"(max {c.max_shapes_per_worker}; 5+ per worker hung the device)"
                    )
        if st.kind == "shell" and not st.run:
            errs.append(f"{w}: shell stages need run (a command or a list of them)")
        if st.kind == "restore_cache" and not st.archives:
            errs.append(f"{w}: restore_cache needs archives")
        if st.neff_check:
            if st.kind not in ("predict", "profile"):
                errs.append(f"{w}: neff_check applies to predict stages")
            if st.lnc is None:
                errs.append(f"{w}: neff_check needs lnc (it reads that NEFF cache)")
            if st.workers != 1 or (st.cores and len(st.cores) != 1):
                errs.append(f"{w}: neff_check runs one step at a time (workers: 1)")
            neff_checks.add(st.name)
        if st.when is not None:
            ref = st.when.get("stage") if isinstance(st.when, dict) else None
            keys = (
                set(st.when) & {"miss_rate_above", "ok"}
                if isinstance(st.when, dict)
                else set()
            )
            if len(keys) != 1:
                errs.append(f"{w}: when needs exactly one of miss_rate_above, ok")
            elif "ok" in keys:
                if ref not in seen or ref == st.name:
                    errs.append(f"{w}: when.stage must name an earlier stage")
                if not isinstance(st.when["ok"], bool):
                    errs.append(f"{w}: when.ok must be true or false")
            elif ref not in neff_checks:
                errs.append(f"{w}: when.stage must name an earlier neff_check stage")
        if st.repo not in c.repos:
            errs.append(f"{w}: repo {st.repo!r} is not in repos")
        if st.kind == "compile" and st.archive_neff and st.lnc is None:
            errs.append(f"{w}: a compile stage with archive_neff needs lnc")
        if c.mode == "coordinated":
            _validate_coordinated(c, st, w, errs)
        if st.track is not None:
            if c.mode != "exclusive":
                errs.append(f"{w}: tracks run only in exclusive mode (a box we own)")
            if st.track not in c.tracks:
                errs.append(f"{w}: track {st.track!r} is not in tracks")
    _validate_track_deps(c, errs)


def track_runs(stages: Sequence[Stage]) -> list[list[Stage]]:
    """Split stages into runs: a lone stage without a track, or consecutive track stages."""
    runs: list[list[Stage]] = []
    for st in stages:
        if st.track is not None and runs and runs[-1][0].track is not None:
            runs[-1].append(st)
        else:
            runs.append([st])
    return runs


def _validate_track_deps(c: Campaign, errs: list[str]) -> None:
    """A `when` on another track of the same run has no defined order: refuse it."""
    for run in track_runs(c.stages):
        where = {st.name: st.track for st in run}
        for st in run:
            ref = st.when.get("stage") if isinstance(st.when, dict) else None
            if st.track is not None and ref in where and where[ref] != st.track:
                errs.append(
                    f"stage {st.name}: when.stage {ref} runs at the same time on track "
                    f"{where[ref]}; put it on track {st.track} or before this run"
                )


def _validate_coordinated(c: Campaign, st: Stage, w: str, errs: list[str]) -> None:
    co = c.coordinated
    if not co.windows:
        errs.append("coordinated mode needs coordinated.windows from the coordinator")
        return
    on_device = st.kind in DEVICE_KINDS or (st.kind == "compile" and st.on_device)
    if on_device and st.mode_lock == "none":
        errs.append(f"{w}: device work on a shared box needs shared-core or exclusive")
    if st.mode_lock == "shared-core":
        if st.kind in ("warmbatch", *HOST_KINDS):
            errs.append(f"{w}: kind {st.kind} cannot run as shared-core steps")
        if st.timeout_s > co.shared_step_max_s:
            errs.append(
                f"{w}: shared-core steps are <= {co.shared_step_max_s} s "
                f"(timeout_s {st.timeout_s})"
            )
        wins = [x for x in co.windows if x.lock == "shared-core"]
        if not wins:
            errs.append(f"{w}: no shared-core window assigned")
        for x in wins:
            bad = sorted(set(st.cores or []) - set(x.cores))
            if bad:
                errs.append(f"{w}: cores {bad} are not in the shared-core window")
    if st.mode_lock == "exclusive" and not any(
        x.lock == "exclusive" for x in co.windows
    ):
        errs.append(f"{w}: no exclusive window assigned")


# --------------------------------------------------------------------------------------------
# steps


@dataclass
class Step:
    """One command of a stage."""

    tag: str
    argv: list[str]
    core_flag: bool = False  # append --core <c> once a core is assigned
    host: bool = False  # host-only (niced on a shared box)
    target: str | None = None
    ds: int | None = None

    def for_core(self, core: int | None) -> list[str]:
        """The step's argv with the assigned core."""
        if self.core_flag and core is not None:
            return [*self.argv, "--core", str(core)]
        return list(self.argv)


def context(c: Campaign, st: Stage | None = None) -> dict[str, str]:
    """Placeholder values for commands, args and env."""
    ctx = {
        "work": str(c.work),
        "harness": str(c.harness),
        "repo_root": str(c.harness.parents[1]),
        "py": shlex.join(c.python),
        "inputs": str(c.inputs_dir),
        "targets_json": str(c.targets_json),
        "campaign": c.name,
        "s3_prefix": c.s3_prefix,
        "neff_prefix": c.neff_prefix,
        "region": c.region,
        "logs": str(c.logs),
        "msas": str(c.work / "msas"),
        "stages_json": str(c.stages_json),
        "neff_tag": c.neff_tag,
    }
    for name in c.repos:
        ctx["repo_" + name.replace("-", "_")] = str(c.repo_path(name))
    if st is not None:
        ctx.update(
            stage=st.name,
            out=str(c.out(st)),
            bn=str(c.repo_path(st.repo)),
            lnc=str(st.lnc or ""),
        )
    return ctx


def shell_ctx(ctx: dict[str, str]) -> dict[str, str]:
    """Placeholder values quoted for a shell command (`py` is already a quoted command)."""
    return {k: v if k == "py" else shlex.quote(v) for k, v in ctx.items()}


def stage_env(c: Campaign, st: Stage) -> dict[str, str]:
    """Environment overrides for every step of a stage."""
    env: dict[str, str] = {"BOLTZ_CACHE": str(c.work / "boltz-cache")}
    if c.region:  # for aws calls inside shell steps
        env["AWS_DEFAULT_REGION"] = c.region
    if c.mode == "coordinated":  # private HOME/TMPDIR on a shared box (window 9)
        env.update(HOME=str(c.work / "home"), TMPDIR=str(c.work / "tmp"))
    if st.lnc is not None and (st.backend or c.platform) == "neuron":
        env.update(
            NEURON_LOGICAL_NC_CONFIG=str(st.lnc),
            TORCH_NEURONX_NEFF_CACHE_DIR=str(neff_dir(c, st.lnc)),
            TORCHINDUCTOR_CACHE_DIR=str(c.work / f"inductor_lnc{st.lnc}"),
        )
    if st.kind == "profile" and (st.backend or c.platform) == "neuron":
        env.update(PROFILE_ENV)
    if (
        st.kind == "compile"
        and not st.on_device
        and (st.backend or c.platform) == "neuron"
    ):
        env.update(compile_only_env(c, st))  # the stage's own env (below) still wins
    if (
        st.repo != "boltz-neuron"
    ):  # a second checkout (upstream, a tuned branch) wins imports
        env["PYTHONPATH"] = f"{c.repo_path(st.repo)}{os.pathsep}{c.harness}"
    ctx = context(c, st)
    # defaults' env, then the track's, then the stage's own: the nearest setting wins
    layered = {k: v for k, v in st.env.items() if k not in st.own_env}
    if st.track is not None and st.track in c.tracks:
        layered.update(c.tracks[st.track].env)
    layered.update({k: st.env[k] for k in st.own_env if k in st.env})
    env.update({k: fill(v, ctx) for k, v in layered.items()})
    return env


# Off-box (compile-only) compiles, measured 2026-12-01 on x86 (#134): the port's bundled AOTAutograd cache aborts
# torch.compile in compile-only mode (#98: "expected OutputCode, got function"); with it off, every compute graph
# compiles and the keys match on-box ones when the paths match. Keys of torch.compile graphs include Python
# source locations, so compile and run hosts must use the same absolute paths (work dir, venv, site-packages).
COMPILE_ONLY_ENV = {
    "TORCH_NEURONX_COMPILE_ONLY": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NEURON_RT_FAKE_INSTANCE_TYPE": "trn2.48xlarge",
    "NKI_ENABLE_TRACE_CACHE": "0",
    "BOLTZ_NEURON_AOT_CACHE": "0",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
}
_SETDEFAULT = re.compile(
    r"os\.environ\.setdefault\(\s*\"([A-Z0-9_]+)\"\s*,\s*\"([^\"]*)\"\s*\)"
)


def port_trn2_defaults(
    preamble: Path, lnc: int, lnc1_kernels: bool = False
) -> dict[str, str]:
    """The env defaults boltz-neuron's preamble applies on a trn2 instance at `lnc`.

    The preamble picks them from /sys/devices/virtual/dmi/id/product_name, so an x86 compile host would silently
    compile the stock layers (different graphs, no cache hits). Parsed from the checked-out preamble so the
    compile host follows the same port revision: the `if INSTANCE.startswith("trn2"):` block, its LNC=2 branch,
    or the LNC=1 kernels branch.
    """
    text = preamble.read_text()
    start = text.find('if INSTANCE.startswith("trn2"):')
    if start < 0:
        raise ValueError(f"{preamble}: no trn2 defaults block")
    block = text[start:]
    split = block.find('elif os.environ.get("BOLTZ_NEURON_LNC1_KERNELS"')
    end = block.find("\nimport ", 1)
    lnc2, lnc1k = (
        block[: split if split > 0 else end],
        block[split:end] if split > 0 else "",
    )
    part = lnc2 if lnc == 2 else (lnc1k if lnc1_kernels else "")
    return dict(_SETDEFAULT.findall(part))


def compile_only_env(c: Campaign, st: Stage) -> dict[str, str]:
    """Env for an off-box compile-only stage: COMPILE_ONLY_ENV plus the port's trn2 defaults."""
    env = dict(COMPILE_ONLY_ENV)
    pre = c.repo_path("boltz-neuron") / "boltz_neuron" / "preamble.py"
    try:
        # an untraversable parent (a box path such as /home/ubuntu on another host) raises
        # PermissionError from exists(); treat it like a missing checkout
        has_pre = pre.exists()
    except OSError:
        has_pre = False
    if has_pre and st.lnc is not None:
        lnc1k = str(st.env.get("BOLTZ_NEURON_LNC1_KERNELS", "0")) == "1"
        env.update(port_trn2_defaults(pre, st.lnc, lnc1k))
    return env


def neff_dir(c: Campaign, lnc: int) -> Path:
    """NEFF cache directory for one LNC layout."""
    return c.work / f"neff_lnc{lnc}"


def _sh(cmd: str) -> list[str]:
    return ["bash", "-c", cmd]


def _tail_of(log: Path, n: int = 3) -> str:
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        return "(no log)"
    return " | ".join(x.strip()[:200] for x in lines[-n:]) or "(empty)"


def _aws(c: Campaign, *args: str) -> list[str]:
    argv = ["aws", "s3", *args, "--only-show-errors"]
    if c.region:
        argv += ["--region", c.region]
    return argv


def build_steps(
    c: Campaign, st: Stage, skip: set[tuple[str, int]] | None = None
) -> list[Step]:
    """Expand a stage into its steps (pure: nothing runs)."""
    ctx = context(c, st)
    py = list(c.python)
    out = c.out(st)
    backend = st.backend or c.platform
    chunk = st.ds5_chunked if st.ds5_chunked is not None else backend == "neuron"
    repos = ["--repo", f"this-repo={c.harness.parents[1]}"]
    if backend == "neuron":
        repos = ["--repo", f"boltz-neuron={c.repo_path(st.repo)}", *repos]
    steps: list[Step] = []
    if st.kind in ("predict", "profile", "compile"):
        for t in st.targets:
            for d in st.ds:
                if skip and (t, d) in skip:
                    continue
                for s in st.seeds:
                    args = _step_args(st, ctx, target=t, ds=d, seed=s)
                    argv = [
                        *py, "-m", "harness.run", "predict", "--backend", backend,
                        "--ds", str(d), "--seed", str(s), "--target-id", t,
                        "--input", str(c.inputs_dir / f"{t}.yaml"),
                        "--out-dir", str(out / f"ds{d}" / f"s{s}" / t),
                        "--targets-json", str(c.targets_json), *repos,
                    ]  # fmt: skip
                    if st.lnc is not None:
                        argv += ["--lnc", str(st.lnc)]
                    if st.sampling_steps is not None:
                        argv += ["--sampling-steps", str(st.sampling_steps)]
                    if d > 1 and chunk:
                        argv += DS5_CHUNKED
                    if st.kind == "profile":
                        argv.append("--profile")
                    if s > 1 and "--accuracy-only" not in args:
                        argv.append("--accuracy-only")
                    # the neuron backend always takes a core (off-box too: harmless there)
                    on_core = backend == "neuron"
                    steps.append(
                        Step(
                            f"ds{d}_s{s}_{t}",
                            argv + args,
                            core_flag=on_core,
                            target=t,
                            ds=d,
                        )
                    )
    elif st.kind == "warmbatch":
        for gi, grp in enumerate(st.groups):
            for d in st.ds:
                for s in st.seeds:
                    args = _step_args(st, ctx, ds=d, seed=s, group=gi + 1)
                    argv = [
                        *py, "-m", "harness.run", "warmbatch", "--backend", backend,
                        "--workers", str(st.workers), "--ds", str(d), "--seed", str(s),
                        "--inputs", str(c.inputs_dir), "--targets-json", str(c.targets_json),
                        "--out-root", str(out), *repos, "--only", *grp,
                    ]  # fmt: skip
                    if st.lnc is not None:
                        argv += ["--lnc", str(st.lnc)]
                    if d > 1 and chunk:
                        argv += DS5_CHUNKED
                    if s > 1 and "--accuracy-only" not in args:
                        argv.append("--accuracy-only")
                    steps.append(Step(f"g{gi + 1}_ds{d}_s{s}", argv + args))
    elif st.kind == "shell":
        for i, cmd in enumerate(st.run):
            steps.append(
                Step(
                    f"run{i + 1}",
                    _sh(fill(cmd, shell_ctx(ctx))),
                    host=st.mode_lock == "none",
                )
            )
    elif st.kind == "bootstrap":
        steps += _bootstrap_steps(c, st, ctx)
    elif st.kind == "restore_cache":
        tmp = c.work / "tmp"
        for i, a in enumerate(st.archives):
            uri = a if a.startswith("s3://") else f"{c.neff_prefix}/{fill(a, ctx)}"
            local = tmp / Path(uri).name
            cmd = (
                f"mkdir -p {shlex.quote(str(tmp))} && "
                f"{shlex.join(_aws(c, 'cp', uri, str(local)))} && "
                f"tar xzf {shlex.quote(str(local))} -C {shlex.quote(str(c.work))} && "
                f"rm -f {shlex.quote(str(local))}"
            )
            steps.append(Step(f"restore{i + 1}", _sh(cmd), host=True))
    elif st.kind == "archive":
        for lnc in st.lncs:
            steps += archive_steps(c, st, lnc)
    return steps


def _step_args(st: Stage, ctx: dict[str, str], **per: Any) -> list[str]:
    """Stage args with `{target}`, `{ds}`, `{seed}`, `{group}` filled for one step."""
    full = {**ctx, **{k: str(v) for k, v in per.items()}}
    return [fill(a, full) for a in st.args]


def _bootstrap_steps(c: Campaign, st: Stage, ctx: dict[str, str]) -> list[Step]:
    steps: list[Step] = []
    for name, r in c.repos.items():
        if not r.get("url"):
            continue
        path = shlex.quote(str(c.repo_path(name)))
        ref = shlex.quote(r.get("ref", "HEAD"))
        url = shlex.quote(r["url"])
        steps.append(
            Step(
                f"clone_{name}",
                _sh(
                    f"[ -d {path}/.git ] || git clone -q {url} {path}; "
                    f"git -C {path} fetch -q --tags origin && git -C {path} checkout -q {ref} "
                    f"&& git -C {path} log --oneline -1"
                ),
                host=True,
            )
        )
    msas = c.work / "msas"
    if c.msa_prefix:
        steps.append(
            Step(
                "msas", _aws(c, "sync", c.msa_prefix + "/", str(msas) + "/"), host=True
            )
        )
    steps.append(
        Step(
            "inputs",
            [
                *c.python,
                "-m",
                "harness.run",
                "inputs",
                "--targets",
                str(c.targets_json),
                "--msa-dir",
                str(msas),
                "--out",
                str(c.inputs_dir),
            ],  # fmt: skip
            host=True,
        )
    )
    # every protein chain's MSA must be there: a missing .a3m would only fail at predict time
    check_msas = (
        "import json, pathlib, sys; "
        f"d = pathlib.Path({str(msas)!r}); "
        f"t = json.loads(pathlib.Path({str(c.targets_json)!r}).read_text())['targets']; "
        "m = sorted({ch['msa_id'] for x in t for ch in x['chains'] if ch['entity'] == 'protein' "
        "and not (d / (ch['msa_id'] + '.a3m')).is_file()}); "
        "print('MSAs missing:', *m) if m else print('MSAs ok'); sys.exit(1 if m else 0)"
    )
    steps.append(Step("check_msas", [*c.python, "-c", check_msas], host=True))
    # into $BOLTZ_CACHE: S3 first if weights_prefix is set, then download_boltz2; checked
    # against pins.BOLTZ_WEIGHTS (fetch_weights)
    weights = [*c.python, "-m", "harness.campaign", "weights"]
    if c.weights_prefix:
        weights += ["--prefix", c.weights_prefix]
        if c.region:
            weights += ["--region", c.region]
    steps.append(Step("weights", weights, host=True))
    for i, cmd in enumerate(st.run):
        steps.append(Step(f"run{i + 1}", _sh(fill(cmd, shell_ctx(ctx))), host=True))
    return steps


# --------------------------------------------------------------------------------------------
# Boltz weights (the bootstrap's weights step)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_problems(
    cache: Path, manifest: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """Pinned weight files that are missing or wrong: name -> the problem (size, then sha256)."""
    bad: dict[str, str] = {}
    for name, pin in manifest.items():
        p = cache / name
        if not p.is_file():
            bad[name] = "missing"
        elif p.stat().st_size != pin["bytes"]:
            bad[name] = f"{p.stat().st_size} bytes, expected {pin['bytes']}"
        elif pin.get("sha256") and _sha256(p) != pin["sha256"]:
            bad[name] = "sha256 differs from the pin"
    return bad


def _sums_problems(cache: Path) -> list[str]:
    """Files listed in cache/SHA256SUMS (sha256sum format) whose sha256 differs."""
    root = cache.resolve()
    bad = []
    for line in (cache / "SHA256SUMS").read_text().splitlines():
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line.strip())
        if not m:
            continue
        p = (cache / m.group(2)).resolve()
        if root in p.parents and p.is_file() and _sha256(p) != m.group(1).lower():
            bad.append(m.group(2))
    return bad


def _discard(cache: Path, name: str) -> None:
    """Delete a bad weight file; a bad mols.tar also takes the mols/ extracted from it."""
    with contextlib.suppress(FileNotFoundError):
        (cache / name).unlink()
    if Path(name).parts[:1] in (("mols.tar",), ("mols",)):
        shutil.rmtree(cache / "mols", ignore_errors=True)
        with contextlib.suppress(FileNotFoundError):
            (cache / "mols.tar").unlink()


def _boltz_download(cache: Path) -> None:
    from boltz.main import download_boltz2  # the venv's boltz; only this step needs it

    download_boltz2(cache)


def _rc(argv: list[str]) -> int:
    try:
        return subprocess.run(argv, check=False).returncode
    except OSError as exc:
        print(f"{argv[0]}: {exc}", flush=True)
        return 127


def fetch_weights(
    cache: Path,
    *,
    prefix: str = "",
    region: str = "",
    manifest: dict[str, dict[str, Any]] | None = None,
    download: Callable[[Path], None] | None = None,
    run: Callable[[list[str]], int] = _rc,
    say: Callable[[str], None] = lambda m: print(m, flush=True),
) -> int:
    """Fetch the Boltz weights into `cache` and check them; 0 if every pinned file matches.

    With `prefix` (s3://.../boltz-cache) the weights are synced from S3 first, and the files a
    SHA256SUMS there lists are checked. Then download_boltz2 fetches what is missing. Every file
    is checked against pins.BOLTZ_WEIGHTS (size, and sha256 where pinned). A wrong file is
    deleted, also before the download, which would otherwise keep a partial file left by a
    killed attempt (#134); the download then runs once more before the step fails.
    """
    manifest = pins.BOLTZ_WEIGHTS if manifest is None else manifest
    download = download or _boltz_download
    cache.mkdir(parents=True, exist_ok=True)
    if prefix:
        src = prefix.rstrip("/") + "/"
        argv = ["aws", "s3", "sync", src, f"{cache}/", "--only-show-errors"]
        rc = run(argv + (["--region", region] if region else []))
        if rc != 0:
            say(f"weights: S3 sync from {prefix} exited {rc}; Hugging Face next")
        if (cache / "SHA256SUMS").is_file():
            sums = _sums_problems(cache)
            for name in sums:
                say(f"weights: {name} does not match SHA256SUMS: deleted")
                _discard(cache, name)
            if not sums:
                say("weights: SHA256SUMS ok")
    bad = weights_problems(cache, manifest)
    for attempt in (1, 2):
        for name, why in bad.items():
            if why != "missing":
                say(f"weights: {name}: {why}: deleted")
            _discard(cache, name)
        if attempt == 2:
            say("weights: downloading once more")
        try:
            download(cache)
        except Exception as exc:  # a failed download is then checked like a partial one
            say(f"weights: download failed: {exc!r}")
        bad = weights_problems(cache, manifest)
        if not bad:
            say(f"weights ok: {', '.join(manifest)} in {cache}")
            return 0
    for name, why in bad.items():
        say(f"weights: {name}: {why}")
        _discard(cache, name)
    say("weights: still wrong after a second download; bootstrap fails")
    return 1


def archive_name(c: Campaign, st: Stage, lnc: int) -> str:
    """NEFF archive file name: <neff_tag>_lnc<N>_<campaign>_<stage>.tgz."""
    return f"{c.neff_tag}_lnc{lnc}_{c.name}_{st.name}.tgz"


def archive_steps(c: Campaign, st: Stage, lnc: int) -> list[Step]:
    """Tar the NEFF and inductor caches for one LNC and copy them to the NEFF prefix."""
    name = archive_name(c, st, lnc)
    tmp = c.work / "tmp"
    local = tmp / name
    index = c.out(st) / f"{name}.index.json"
    dirs = [f"neff_lnc{lnc}", f"inductor_lnc{lnc}"]
    w = shlex.quote(str(c.work))
    present = " ".join(f"$( [ -d {w}/{d} ] && echo {d} )" for d in dirs)
    tar = (
        f"[ -d {w}/neff_lnc{lnc} ] || {{ echo 'no neff_lnc{lnc}: nothing to archive'; exit 0; }}; "
        f"mkdir -p {shlex.quote(str(tmp))} && "
        f"nice -n 19 tar czf {shlex.quote(str(local))} -C {w} {present} && "
        f"{shlex.join(_aws(c, 'cp', str(local), c.neff_prefix + '/' + name))} && "
        f"{shlex.join(_aws(c, 'cp', str(index), c.neff_prefix + '/' + name + '.index.json'))} && "
        f"rm -f {shlex.quote(str(local))}"
    )
    return [Step(f"archive_lnc{lnc}", _sh(tar), host=True)]


# --------------------------------------------------------------------------------------------
# NEFF inventory (cache-hit check)


def neff_inventory(root: Path) -> dict[str, int]:
    """Relative path -> size of every *.neff under a cache directory."""
    if not root.is_dir():
        return {}
    return {
        str(p.relative_to(root)): p.stat().st_size
        for p in root.rglob("*.neff")
        if p.is_file()
    }


def neff_delta(
    before: dict[str, int], after: dict[str, int], big: int
) -> dict[str, Any]:
    """NEFFs compiled between two inventories; a shape misses if one is at least `big` bytes."""
    new = {k: v for k, v in after.items() if k not in before}
    return {
        "new_neffs": len(new),
        "new_bytes": sum(new.values()),
        "max_new_bytes": max(new.values(), default=0),
        "miss": any(v >= big for v in new.values()),
    }


def summarize_check(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape hit rate over the steps of a neff_check stage."""
    shapes = [s for s in steps if s.get("neff") is not None]
    misses = [s for s in shapes if s["neff"]["miss"]]
    n = len(shapes)
    return {
        "shapes": n,
        "misses": len(misses),
        "hit_rate": (n - len(misses)) / n if n else None,
        "miss_rate": len(misses) / n if n else None,
        "missed": [[s["target"], s["ds"]] for s in misses],
        "checked": [[s["target"], s["ds"]] for s in shapes],
        "new_neffs": sum(s["neff"]["new_neffs"] for s in shapes),
        "new_bytes": sum(s["neff"]["new_bytes"] for s in shapes),
    }


# --------------------------------------------------------------------------------------------
# locks (coordinated mode)


class ChipLocks:
    """CHIP_LOCK.md logging, want_x yielding and the chip/core locks of a shared box."""

    def __init__(
        self,
        co: Coordinated,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Bind to the shared lock directory."""
        self.co = co
        self.dir = co.lock_dir
        self.now = now
        self.sleep = sleep
        self._fd: int | None = None
        self._mu = threading.Lock()

    def log(self, scope: str, msg: str) -> None:
        """Append `<ISO8601Z> <lane> <scope>: <message>` to CHIP_LOCK.md."""
        line = f"{iso(self.now())} {self.co.lane} {scope}: {msg}\n"
        with self._mu, open(self.dir / "CHIP_LOCK.md", "a") as fh:
            fh.write(line)

    def others_want_x(self) -> list[str]:
        """Other lanes' exclusive requests (chip.want_x.<lane> files)."""
        mine = f"chip.want_x.{self.co.lane}"
        return sorted(p.name for p in self.dir.glob("chip.want_x.*") if p.name != mine)

    def gate(self, until: float, abort: threading.Event | None = None) -> bool:
        """Wait while another lane wants the chip; False if `until` passes first."""
        while self.others_want_x():
            if self.now() >= until or (abort is not None and abort.is_set()):
                return False
            self.sleep(min(self.co.poll_s, max(1.0, until - self.now())))
        return self.now() < until

    def shared_prefix(self, core: int, wait_s: int) -> list[str]:
        """Lock prefix: `flock -s chip.lock` + `flock -x core<N>.lock`, each -o (no child holds the fd)."""
        w = str(max(1, int(wait_s)))
        e = str(LOCK_TIMEOUT_RC)
        fl = self.co.flock
        return [
            fl, "-s", "-o", "-w", w, "-E", e, str(self.dir / "chip.lock"),
            fl, "-x", "-o", "-w", w, "-E", e, str(self.dir / f"core{core}.lock"),
        ]  # fmt: skip

    @property
    def held(self) -> bool:
        """True while this process holds chip.lock exclusively."""
        return self._fd is not None

    def acquire_exclusive(
        self, until: float, abort: threading.Event | None = None
    ) -> bool:
        """Announce want_x, then take chip.lock exclusively; give up at `until`."""
        if self._fd is not None:
            return True
        for f in (f"chip.want_x.{self.co.lane}", "chip.want_x"):
            (self.dir / f).touch()
        path = self.dir / "chip.lock"
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        except PermissionError:
            fd = os.open(path, os.O_RDONLY)
        # os.open fds are non-inheritable (PEP 446): no step can inherit and keep the lock.
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return True
            except BlockingIOError:
                if self.now() >= until or (abort is not None and abort.is_set()):
                    os.close(fd)
                    self._clear_want()
                    return False
                self.sleep(min(5.0, max(0.5, until - self.now())))

    def release_exclusive(self) -> None:
        """Drop chip.lock and our want_x; chip.want_x goes once no lane wants the chip."""
        if self._fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
        self._clear_want()

    def _clear_want(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            (self.dir / f"chip.want_x.{self.co.lane}").unlink()
        if not list(self.dir.glob("chip.want_x.*")):
            with contextlib.suppress(FileNotFoundError):
                (self.dir / "chip.want_x").unlink()


def release_lines(co: Coordinated) -> list[str]:
    """CHIP_LOCK.md lines, after the timestamp, that hand the lane's cores back at its end.

    The coordinator's lanes wait for `<ISO8601Z> <lane> core<N>: done (core <N> released)`
    (#134, window 10: core 2 sat idle for 50 min without it). One per core in cpu_sets.
    """
    return [f"{co.lane} core{n}: done (core {n} released)" for n in sorted(co.cpu_sets)]


def write_release_pending(path: Path, co: Coordinated) -> None:
    """Record the release lines for run.sh's finish trap, which writes them if we cannot."""
    lines = release_lines(co)
    if not lines:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(x + "\n" for x in lines))


# --------------------------------------------------------------------------------------------
# runner


def wrap(
    argv: list[str],
    *,
    timeout_s: int,
    log: Path,
    timeout_bin: str = "timeout",
    kill_after_s: int = 30,
    lock_prefix: Sequence[str] = (),
    cpus: str | None = None,
    nice: bool = False,
) -> list[str]:
    """The full command of one attempt: log redirect, locks, CPU set, nice, timeout, argv.

    The locks sit outside the timeout, so a lock wait (bounded by flock -w) is not charged to
    the step. `sh` execs the first element, which leads the session execute() starts.
    `timeout --foreground` keeps timeout in that process group (without it, timeout under flock
    makes its own group, which execute()'s group kill would miss). On expiry timeout signals
    only its direct child (harness.run then kills its own sessions, #125); whatever is left in
    the group is swept by execute() when the leader exits.
    """
    cmd = [*lock_prefix]
    if cpus:
        cmd += ["taskset", "-c", cpus]
    if nice:
        cmd += ["nice", "-n", "19"]
    cmd += [
        timeout_bin,
        "--foreground",
        f"--kill-after={kill_after_s}",
        str(int(timeout_s)),
    ]
    cmd += argv
    return ["sh", "-c", 'l=$1; shift; exec "$@" >>"$l" 2>&1', "sh", str(log), *cmd]


class Runner:
    """Run a campaign's stages in order."""

    def __init__(
        self,
        c: Campaign,
        *,
        executor: Executor = hrun.execute,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        out: Callable[[str], None] | None = None,
        sync: bool = True,
        only: Sequence[str] = (),
        skip: Sequence[str] = (),
        resume: bool = False,
    ) -> None:
        """Set up; nothing runs until run()."""
        self.c = c
        self.executor = executor
        self.now = now
        self.sleep = sleep
        self._out = out
        self.sync = sync
        self.only = set(only)
        self.skip = set(skip)
        self.resume = resume
        self.locks = (
            ChipLocks(c.coordinated, now, sleep) if c.mode == "coordinated" else None
        )
        self.hold_window: Window | None = None
        self.stopped: str | None = None
        self.checks: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.abort = threading.Event()
        self._mu = threading.Lock()
        self._running: dict[
            str, tuple[Stage, float]
        ] = {}  # stages running now (tracks: >1)
        self._rec_mu = (
            threading.Lock()
        )  # records and stages.json (tracks write from threads)
        self._cores_released = False

    # ---- logging -------------------------------------------------------------------------
    def say(self, msg: str) -> None:
        """Campaign log line (stdout and logs/<campaign>/campaign.log)."""
        line = f"{iso(self.now())} {msg}"
        with self._mu:
            if self._out:
                self._out(line)
            else:
                print(line, flush=True)
            with contextlib.suppress(OSError):
                self.c.logs.mkdir(parents=True, exist_ok=True)
                with open(self.c.logs / "campaign.log", "a") as fh:
                    fh.write(line + "\n")

    def chip(self, scope: str, msg: str) -> None:
        """Shared-box log line in CHIP_LOCK.md (coordinated mode only)."""
        if self.locks:
            self.locks.log(scope, msg)

    # ---- the plan ------------------------------------------------------------------------
    def window_for(self, st: Stage, at: float) -> Window | None:
        """First assigned window that fits the stage's budget at or after `at`."""
        co = self.c.coordinated
        allowed = {"exclusive": ["exclusive"], "shared-core": ["shared-core"]}.get(
            st.mode_lock, list(WINDOW_LOCKS)
        )
        for w in sorted(co.windows, key=lambda x: x.start):
            if (
                w.lock in allowed
                and max(at, w.start) + st.budget_s <= w.end - co.window_margin_s
            ):
                return w
        return None

    def limit(self, w: Window | None) -> float:
        """Latest end time for a stage (deadline minus margin, window end minus its margin)."""
        lim = (self.c.deadline or math.inf) - self.c.margin_s
        if w is not None:
            lim = min(lim, w.end - self.c.coordinated.window_margin_s)
        return lim

    def hard_end(self, w: Window | None) -> float:
        """No attempt runs past this (deadline minus kill margin, or the window end)."""
        end = (self.c.deadline or math.inf) - self.c.kill_margin_s
        return min(end, w.end) if w is not None else end

    # ---- run -----------------------------------------------------------------------------
    def run(self) -> int:
        """Run every stage, then write the completion file. Returns the exit code."""
        c = self.c
        rc = 1
        started = self.now()
        for d in (c.work / "tmp", c.logs, c.work / "results" / c.name):
            d.mkdir(parents=True, exist_ok=True)
        if c.mode == "coordinated":
            (c.work / "home").mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):  # for a kill -9: run.sh writes them then
                write_release_pending(c.work / RELEASE_PENDING, c.coordinated)
        try:
            self.say(
                f"campaign {c.name} start: mode={c.mode} deadline={iso(c.deadline)} "
                f"margin={c.margin_s // 60}m stages={len(c.stages)}"
            )
            self.chip(
                "host",
                f"campaign {c.name} start ({len(c.stages)} stages, deadline {iso(c.deadline)})",
            )
            if self.resume:
                self._load_done()
            for run in track_runs(c.stages):
                if self.abort.is_set():
                    break
                if run[0].track is None:
                    self._stage(run[0])
                else:
                    self._tracks(run)
            bad = [n for n, r in self.records.items() if r["status"] not in OK_STATUSES]
            rc = 1 if bad or self.abort.is_set() else 0
            if bad:
                self.say(f"not ok: {', '.join(bad)}")
        except Interrupted as exc:
            self.say(f"interrupted by signal {exc.args[0] if exc.args else '?'}")
            rc = 128 + int(exc.args[0]) if exc.args else 1
            for st, t0 in list(self._running.values()):
                self._record(st, "interrupted", rc, t0, self.now(), [])
        finally:
            self._release()
            self._release_cores()
            self._campaign_record(started, rc)
            self._final_sync()
            self.chip("host", f"campaign {c.name} end rc={rc}")
            self._complete(rc)
        return rc

    def _tracks(self, run: list[Stage]) -> None:
        """One thread per track, each running its stages in order; wait for all of them."""
        order: dict[str, list[Stage]] = {}
        for st in run:
            order.setdefault(str(st.track), []).append(st)
        self.say(
            "tracks start: "
            + "; ".join(
                f"{t}: {' '.join(s.name for s in sts)}" for t, sts in order.items()
            )
        )

        def track(stages: list[Stage]) -> None:
            for st in stages:
                if self.abort.is_set():
                    return
                self._stage(st)

        with cf.ThreadPoolExecutor(max_workers=len(order)) as pool:
            futs = [pool.submit(track, sts) for sts in order.values()]
            while futs:  # a short wait, so a signal reaches the main thread
                done, pending = cf.wait(futs, timeout=1.0)
                for f in done:
                    f.result()
                futs = list(pending)

    def _load_done(self) -> None:
        doc = hstages._load(self.c.stages_json)
        for name, rec in doc.get("stages", {}).items():
            if rec.get("campaign") == self.c.name and rec.get("status") == "ok":
                self.skip.add(name)
                self.records[name] = {**rec, "status": "resumed"}
                if rec.get("neff_check"):
                    self.checks[name] = rec["neff_check"]

    def _stage(self, st: Stage) -> None:
        c = self.c
        if st.name in self.skip or (self.only and st.name not in self.only):
            if st.name not in self.records:
                self.records[st.name] = {"status": "excluded"}
                self.say(f"{st.name}: excluded by --only/--skip")
            return
        if self.stopped and not st.always:
            self._skipped(st, f"stopped after {self.stopped} failed")
            return
        skip_shapes: set[tuple[str, int]] = set()
        if st.when is not None and "ok" in st.when:
            rec = self.records.get(st.when["stage"]) or {}
            done = rec.get("status") in ("ok", "resumed")
            if done != st.when["ok"]:
                self._skipped(
                    st, f"when: {st.when['stage']} {rec.get('status', 'not run')}, needs "
                    f"{'ok' if st.when['ok'] else 'not ok'}", status="not-needed",
                )  # fmt: skip
                return
        elif st.when is not None:
            ref = self.checks.get(st.when["stage"])
            thr = float(st.when["miss_rate_above"])
            if ref is None or ref.get("miss_rate") is None:
                self._skipped(st, f"when: {st.when['stage']} has no hit-rate result")
                return
            if ref["miss_rate"] <= thr:
                why = f"when: miss rate {ref['miss_rate']:.2f} <= {thr:.2f}, cache hits"
                self._skipped(st, why, status="not-needed")
                return
            skip_shapes = {(t, int(d)) for t, d in ref["checked"]}
        steps = build_steps(c, st, skip_shapes)
        if not steps:
            self._record(
                st, "ok", 0, self.now(), self.now(), [], reason="nothing to do"
            )
            return
        now = self.now()
        win = self.window_for(st, now) if c.mode == "coordinated" else None
        if c.mode == "coordinated" and win is None:
            self._release()
            self._skipped(
                st, f"no assigned {st.mode_lock} window fits budget {hms(st.budget_s)}"
            )
            return
        start_at = max(now, win.start) if win else now
        lim = self.limit(win)
        if start_at + st.budget_s > lim:
            self._skipped(
                st,
                f"deadline guard: budget {hms(st.budget_s)} > {hms(lim - start_at)} left "
                f"before deadline-{c.margin_s // 60}m",
            )
            return
        if self.hold_window is not None and (
            st.mode_lock != "exclusive" or win is not self.hold_window or start_at > now
        ):
            self._release()
        if start_at > now:
            self.say(f"{st.name}: waiting for its window at {iso(start_at)}")
            while self.now() < start_at and not self.abort.is_set():
                self.sleep(min(600.0, start_at - self.now()))
        if self.locks and not self._enter(st, win, lim):
            return
        self._run_stage(st, steps, win)

    def _enter(self, st: Stage, win: Window | None, lim: float) -> bool:
        """Coordinated mode: yield to other lanes, then announce or lock as the stage needs."""
        assert self.locks is not None
        latest = lim - st.budget_s
        if st.mode_lock == "exclusive":
            if self.locks.held:
                return True
            if not self.locks.gate(latest, self.abort):
                self._skipped(st, "another lane's want_x outlasted the window")
                return False
            self.chip(
                "chip",
                f"EXCLUSIVE {st.name}: setting want_x, waiting for in-flight jobs; "
                f"budget {hms(st.budget_s)}, hard end {iso(self.hard_end(win))}",
            )
            if not self.locks.acquire_exclusive(latest, self.abort):
                self.chip(
                    "chip", f"EXCLUSIVE {st.name}: lock not acquired by {iso(latest)}"
                )
                self._skipped(st, "exclusive lock not acquired in time")
                return False
            self.hold_window = win
            self.chip("chip", f"EXCLUSIVE {st.name}: lock acquired")
            return True
        if st.mode_lock == "none" and not self.locks.gate(latest, self.abort):
            self._skipped(st, "another lane's want_x outlasted the window")
            return False
        return True

    def _release(self) -> None:
        if self.locks and self.locks.held:
            self.locks.release_exclusive()
            self.chip("chip", "EXCLUSIVE released")
        self.hold_window = None

    def _release_cores(self) -> None:
        """Coordinated: log each cpu_sets core as released, once, whatever the outcome."""
        if not self.locks or self._cores_released:
            return
        self._cores_released = True
        with contextlib.suppress(OSError):
            for n in sorted(self.c.coordinated.cpu_sets):
                self.locks.log(f"core{n}", f"done (core {n} released)")
            (self.c.work / RELEASE_PENDING).unlink(missing_ok=True)

    def _cores(self, st: Stage, win: Window | None) -> list[int | None]:
        backend = st.backend or self.c.platform
        if st.cores is not None:
            return list(st.cores)
        if win is not None and st.mode_lock == "shared-core":
            return list(win.cores)[:1] if st.neff_check else list(win.cores)
        if backend == "neuron" and st.kind in ("predict", "profile", "compile"):
            return list(range(st.workers))
        return [None] * (st.workers if st.kind == "compile" else 1)

    def _run_stage(self, st: Stage, steps: list[Step], win: Window | None) -> None:
        c = self.c
        env = stage_env(c, st)
        for key in (
            "TORCH_NEURONX_NEFF_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TMPDIR",
            "HOME",
        ):
            if key in env:
                Path(env[key]).mkdir(parents=True, exist_ok=True)
        c.out(st).mkdir(parents=True, exist_ok=True)
        cores = self._cores(st, win)
        scope = self._scope(st, cores)
        t0 = self.now()
        self._running[st.name] = (st, t0)
        self.say(
            f"{st.name} ({st.kind}, {st.mode_lock}) start: {len(steps)} steps on "
            f"{scope}, budget {hms(st.budget_s)}, timeout {st.timeout_s}s x{st.retries + 1}"
        )
        if st.mode_lock == "shared-core":
            self.chip(
                scope,
                f"shared {st.name}: {len(steps)} steps, one per lock, <= {st.timeout_s // 60} min each; "
                f"window until {iso(win.end if win else None)}",
            )
        if st.kind == "archive":
            # the archive steps upload the index beside each tarball
            for lnc in st.lncs:
                self._write_index(st, lnc)
        before = neff_inventory(neff_dir(c, st.lnc)) if st.lnc is not None else {}
        results = self._dispatch(st, steps, cores, env, win)
        after = neff_inventory(neff_dir(c, st.lnc)) if st.lnc is not None else {}
        failed = [r for r in results if r["rc"] != 0]
        if not failed:
            status = "ok"
        elif self.abort.is_set():
            status = "interrupted"  # a track thread: the signal killed its steps
        elif all(r["rc"] is None for r in failed):
            status = "incomplete"  # steps skipped for time or yielded to another lane
        else:
            status = "failed"
        extra: dict[str, Any] = {}
        if st.lnc is not None:
            extra["neff"] = neff_delta(before, after, st.big_neff_bytes)
            extra["neff"]["total"] = len(after)
        if st.neff_check:
            summary = summarize_check(results)
            self.checks[st.name] = summary
            extra["neff_check"] = summary
            (c.out(st) / "neff_check.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            self.say(
                f"{st.name}: NEFF cache-hit check {summary['shapes'] - summary['misses']}/"
                f"{summary['shapes']} shapes hit, {summary['new_neffs']} new NEFFs "
                f"({summary['new_bytes'] / 1e6:.1f} MB)"
            )
        if not failed and st.check and not self.abort.is_set():
            chk = self._attempt(
                st, Step("check", _sh(fill(st.check, shell_ctx(context(c, st)))), host=True),
                None, env, win, 1,
            )  # fmt: skip
            extra["check_rc"] = chk["rc"]
            if chk["rc"] != 0:
                status = "failed"
                extra["reason"] = f"check exited {chk['rc']}"
        (c.out(st) / "steps.json").write_text(json.dumps(results, indent=2) + "\n")
        if st.kind == "compile" and st.archive_neff and st.lnc is not None:
            extra["archive"] = self._archive(st, st.lnc)
        rc = 0
        if status != "ok":
            rc = (
                next((r["rc"] for r in failed if r["rc"]), None)
                or extra.get("check_rc")
                or 1
            )
        t1 = self.now()
        self._record(st, status, rc, t0, t1, results, **extra)
        n_ok = len(results) - len(failed)
        if st.mode_lock == "shared-core":
            self.chip(
                scope, f"shared {st.name} end: {status}, {n_ok}/{len(results)} steps ok"
            )
        elif st.mode_lock == "exclusive":
            self.chip(
                scope,
                f"EXCLUSIVE {st.name} end: {status}, {n_ok}/{len(results)} steps ok",
            )
        self._running.pop(st.name, None)
        if (
            not self.abort.is_set()
        ):  # as without tracks: an interrupted stage is not synced
            self._sync_stage(st)
        if status != "ok" and st.on_fail == "stop":
            self.stopped = st.name

    def _scope(self, st: Stage, cores: list[int | None]) -> str:
        if st.mode_lock == "exclusive":
            return "chip"
        real = [x for x in cores if x is not None]
        if st.mode_lock == "shared-core" and real:
            return ",".join(f"core{x}" for x in real)
        return "host"

    def _dispatch(
        self,
        st: Stage,
        steps: list[Step],
        cores: list[int | None],
        env: dict[str, str],
        win: Window | None,
    ) -> list[dict[str, Any]]:
        """Run steps on the stage's cores: one worker thread per core pulls the next step."""
        results: list[dict[str, Any] | None] = [None] * len(steps)
        nxt = iter(range(len(steps)))
        mu = threading.Lock()

        def worker(core: int | None) -> None:
            while not self.abort.is_set():
                with mu:
                    i = next(nxt, None)
                if i is None:
                    return
                results[i] = self._step(st, steps[i], core, env, win)

        if len(cores) == 1:
            worker(cores[0])
        else:
            with cf.ThreadPoolExecutor(max_workers=len(cores)) as pool:
                futs = [pool.submit(worker, core) for core in cores]
                while futs:
                    done, pending = cf.wait(futs, timeout=1.0)
                    for f in done:
                        f.result()
                    futs = list(pending)
        return [
            r
            if r is not None
            else {
                "tag": s.tag,
                "rc": None,
                "status": "not-run",
                "target": s.target,
                "ds": s.ds,
            }
            for r, s in zip(results, steps, strict=True)
        ]

    def _step(
        self,
        st: Stage,
        step: Step,
        core: int | None,
        env: dict[str, str],
        win: Window | None,
    ) -> dict[str, Any]:
        """Run one step with retries; neff_check stages record the NEFFs it compiled."""
        before = (
            neff_inventory(neff_dir(self.c, st.lnc))
            if st.neff_check and st.lnc is not None
            else None
        )
        res: dict[str, Any] = {}
        attempts: list[dict[str, Any]] = []
        for n in range(1, st.retries + 2):
            res = self._attempt(st, step, core, env, win, n)
            attempts.append({k: res[k] for k in ("rc", "wall_s", "start", "status")})
            if res["rc"] == 0 or res["status"] == "skipped" or self.abort.is_set():
                break
            if n <= st.retries:
                self.say(f"{st.name}/{step.tag}: retry {n} of {st.retries}")
        res["attempts"] = attempts
        if before is not None and st.lnc is not None:
            res["neff"] = neff_delta(
                before, neff_inventory(neff_dir(self.c, st.lnc)), st.big_neff_bytes
            )
        return res

    def _attempt(
        self,
        st: Stage,
        step: Step,
        core: int | None,
        env: dict[str, str],
        win: Window | None,
        n: int,
    ) -> dict[str, Any]:
        c = self.c
        base = {"tag": step.tag, "core": core, "target": step.target, "ds": step.ds}
        end = self.hard_end(win)
        shared = st.mode_lock == "shared-core" and not step.host
        budget = st.step_budget_s or (st.timeout_s if shared else 60)
        if self.locks and shared and not self.locks.gate(end - budget, self.abort):
            return {**base, "rc": None, "status": "skipped", "wall_s": 0.0,
                    "start": iso(self.now()), "reason": "another lane wants the chip"}  # fmt: skip
        now = self.now()
        left = end - now
        if left < budget or left < 60:
            return {**base, "rc": None, "status": "skipped", "wall_s": 0.0,
                    "start": iso(now), "reason": f"only {hms(left)} before the hard end"}  # fmt: skip
        timeout = int(min(st.timeout_s, left))
        prefix: list[str] = []
        cpus = None
        host_nice = False
        if core is not None:
            env = {**env, "SP_CORE": str(core)}
            if st.kind == "shell":
                env["NEURON_RT_VISIBLE_CORES"] = str(core)
        if self.locks:
            co = c.coordinated
            if shared and core is not None:
                # two nested flock waits plus the step must end by the hard end
                wait = int(min(co.lock_wait_max_s, (left - timeout) // 2))
                if wait < 1:
                    # the step needs all the time left: shorten it, keep a wait
                    wait = int(min(co.lock_wait_max_s, 60))
                    timeout = int(left - 2 * wait)
                prefix = self.locks.shared_prefix(core, wait)
                cpus = co.cpu_sets.get(core)
            elif st.mode_lock == "none" or step.host:
                cpus, host_nice = co.host_cpus, True
        elif st.track is not None and st.track in c.tracks:
            cpus = c.tracks[st.track].cpus
        log = c.logs / st.name / f"{step.tag}.attempt{n}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        argv = wrap(
            step.for_core(core),
            timeout_s=timeout,
            log=log,
            timeout_bin=c.timeout_bin,
            kill_after_s=c.kill_after_s,
            lock_prefix=prefix,
            cpus=cpus,
            nice=host_nice,
        )
        t0 = self.now()
        rc, _tail, wall = self.executor(argv, env)
        status = "ok" if rc == 0 else "failed"
        if rc in TIMEOUT_RCS:
            status = "timeout"
        elif rc == LOCK_TIMEOUT_RC and prefix:
            status = "lock-timeout"
        if rc != 0:
            self.say(
                f"{st.name}/{step.tag}: rc={rc} ({status}); log tail: {_tail_of(log)}"
            )
        return {**base, "rc": rc, "status": status, "wall_s": round(wall, 3),
                "start": iso(t0), "timeout_s": timeout, "log": str(log)}  # fmt: skip

    # ---- archive, sync, records -----------------------------------------------------------
    def _write_index(self, st: Stage, lnc: int) -> Path:
        c = self.c
        inv = neff_inventory(neff_dir(c, lnc))
        index = {
            "archive": archive_name(c, st, lnc),
            "campaign": c.name,
            "stage": st.name,
            "lnc": lnc,
            "created": iso(self.now()),
            "neffs": len(inv),
            "bytes": sum(inv.values()),
            "env": {
                k: v
                for k, v in stage_env(c, st).items()
                if k.startswith(("BOLTZ_", "NEURON_", "TORCH_NEURONX_", "NKI_"))
            },
            "files": inv,
        }
        path = c.out(st) / f"{archive_name(c, st, lnc)}.index.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(index, indent=2) + "\n")
        return path

    def _archive(self, st: Stage, lnc: int) -> dict[str, Any]:
        """NEFF archive after a compile stage: index, tar, copy to the NEFF prefix."""
        c = self.c
        self._write_index(st, lnc)
        if not (self.sync and c.neff_prefix):
            self.say(f"{st.name}: NEFF archive skipped (no neff_prefix or --no-sync)")
            return {"status": "skipped"}
        host = Stage(
            name=st.name,
            kind="archive",
            budget_s=1,
            timeout_s=max(st.timeout_s, 2 * c.sync_timeout_s),
            mode_lock="none",
        )
        results = [
            self._attempt(host, s, None, {}, None, 1) for s in archive_steps(c, st, lnc)
        ]
        ok = all(r["rc"] == 0 for r in results)
        self.say(
            f"{st.name}: NEFF archive {archive_name(c, st, lnc)} {'ok' if ok else 'FAILED'}"
        )
        return {"status": "ok" if ok else "failed", "name": archive_name(c, st, lnc)}

    def _host(self, tag: str, argv: list[str]) -> int:
        """A host-only helper command (S3 sync) under timeout, niced on a shared box."""
        c = self.c
        cpus = c.coordinated.host_cpus if self.locks else None
        log = c.logs / "sync.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rc, _tail, _wall = self.executor(
            wrap(argv, timeout_s=c.sync_timeout_s, log=log, timeout_bin=c.timeout_bin,
                 kill_after_s=c.kill_after_s, cpus=cpus, nice=self.locks is not None),
            {},
        )  # fmt: skip
        if rc != 0:
            self.say(f"sync {tag}: rc={rc}")
        return rc

    def _sync_stage(self, st: Stage) -> None:
        c = self.c
        if not (self.sync and c.s3_prefix):
            return
        dest = f"{c.s3_prefix}/results/{c.name}/{st.name}/"
        self._host(
            st.name,
            _aws(c, "sync", str(c.out(st)) + "/", dest, "--exclude", "*/processed/*",
                 "--exclude", "*/shards/*"),
        )  # fmt: skip
        ctx = context(c, st)
        for i, o in enumerate(st.outputs):
            src = fill(o, ctx)
            self._host(
                f"{st.name}.out{i + 1}",
                _aws(c, "sync", src, f"{dest}extra{i + 1}/"),
            )
        self._sync_meta()

    def _sync_meta(self) -> None:
        c = self.c
        self._host(
            "stages",
            _aws(c, "cp", str(c.stages_json), f"{c.s3_prefix}/stages/{c.name}.json"),
        )
        self._host(
            "logs", _aws(c, "sync", str(c.logs) + "/", f"{c.s3_prefix}/logs/{c.name}/")
        )

    def _final_sync(self) -> None:
        if self.sync and self.c.s3_prefix:
            with contextlib.suppress(Exception):
                self._sync_meta()

    def _record(
        self,
        st: Stage,
        status: str,
        rc: int | None,
        t0: float,
        t1: float,
        results: list[dict[str, Any]],
        **extra: Any,
    ) -> None:
        rec: dict[str, Any] = {
            "wall_s": round(t1 - t0, 3),
            "rc": rc,
            "status": status,
            "kind": st.kind,
            "campaign": self.c.name,
            "start": iso(t0),
            "end": iso(t1),
            "budget_s": st.budget_s,
            "steps": len(results),
            "steps_ok": sum(1 for r in results if r.get("rc") == 0),
            "attempts": sum(len(r.get("attempts", [])) for r in results),
            **extra,
        }
        with self._rec_mu:
            self.records[st.name] = rec
            doc = hstages._load(self.c.stages_json)
            doc["stages"][st.name] = rec
            hstages._save(self.c.stages_json, doc)
        self.say(
            f"{st.name}: {status} rc={rc} wall {hms(t1 - t0)}"
            + (f" ({extra['reason']})" if extra.get("reason") else "")
        )

    def _skipped(self, st: Stage, reason: str, status: str = "skipped") -> None:
        if st.mode_lock != "none" and status == "skipped":
            self.chip("host", f"{st.name} not started: {reason}")
        self._record(st, status, None, self.now(), self.now(), [], reason=reason)

    def _campaign_record(self, started: float, rc: int) -> None:
        doc = hstages._load(self.c.stages_json)
        doc.setdefault("campaigns", {})[self.c.name] = {
            "mode": self.c.mode,
            "deadline": iso(self.c.deadline),
            "started": iso(started),
            "finished": iso(self.now()),
            "rc": rc,
            "stages": {n: r["status"] for n, r in self.records.items()},
        }
        hstages._save(self.c.stages_json, doc)

    def _complete(self, rc: int) -> None:
        """Write the completion file (spored terminates the box when it appears)."""
        stages = {n: r["status"] for n, r in self.records.items()}
        err = _complete_file(
            self.c.completion_file, self.c.name, rc, stages, self.now()
        )
        if err:
            self.say(err)


DEFAULT_DONE = "/var/tmp/sp-campaign.done"


def _complete_file(
    path: Path,
    name: str,
    rc: int,
    stages: dict[str, str] | None = None,
    now: float | None = None,
) -> str | None:
    """Write the completion file; returns an error message instead of raising."""
    body = {"campaign": name, "rc": rc, "finished": iso(now or time.time())}
    body["stages"] = stages or {}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body) + "\n")
    except OSError as exc:
        return f"completion file {path}: {exc}"
    return None


# --------------------------------------------------------------------------------------------
# dry run


def _when_miss(st: Stage) -> bool:
    """A NEFF-check fallback (when: miss_rate_above): its shapes may come from the check."""
    return isinstance(st.when, dict) and "miss_rate_above" in st.when


def _when_fallback(st: Stage) -> bool:
    """Off the expected path: a NEFF-check fallback, or when: {ok: false}.

    when: {ok: false} runs only if the stage it names is not ok; when: {ok: true} stages are the
    expected path, so the plan schedules them.
    """
    return _when_miss(st) or (isinstance(st.when, dict) and st.when.get("ok") is False)


def plan(c: Campaign, start: float) -> list[dict[str, Any]]:
    """Projected schedule if every stage takes exactly its budget (nothing runs)."""
    r = Runner(
        c, executor=lambda a, e: (0, "", 0.0), now=lambda: start, out=lambda _: None
    )
    rows: list[dict[str, Any]] = []

    def one(st: Stage, t: float) -> float:
        """Plan one stage from t; returns when the next stage on its track starts."""
        steps = build_steps(c, st)
        win = r.window_for(st, t) if c.mode == "coordinated" else None
        begin = max(t, win.start) if win else t
        lim = r.limit(win)
        fits = (
            not (c.mode == "coordinated" and win is None) and begin + st.budget_s <= lim
        )
        row = {
            "stage": st.name,
            "kind": st.kind,
            "lock": st.mode_lock,
            "steps": len(steps),
            "budget_s": st.budget_s,
            "timeout_s": st.timeout_s,
            "tries": st.retries + 1,
            "start": begin,
            "end": begin + st.budget_s,
            "window": (iso(win.start), iso(win.end)) if win else None,
            "fits": fits or _when_fallback(st),
            "conditional": st.when is not None,
            "first": shlex.join(steps[0].for_core(0 if steps[0].core_flag else None))
            if steps
            else "",
            "track": st.track,
        }
        rows.append(row)
        return begin + st.budget_s if fits and not _when_fallback(st) else t

    t = start
    for run in track_runs(c.stages):
        if run[0].track is None:
            t = one(run[0], t)
            continue
        ends: dict[str, float] = {}
        for (
            st
        ) in run:  # every track starts with the run; the run ends with the last one
            ends[str(st.track)] = one(st, ends.get(str(st.track), t))
        t = max(ends.values())
    return rows


def critical_budget(c: Campaign) -> int:
    """Total budget of the unconditional stages, a track run counting its longest track."""
    total = 0
    for run in track_runs(c.stages):
        per: dict[str | None, int] = {}
        for st in run:
            if st.when is None:
                per[st.track] = per.get(st.track, 0) + st.budget_s
        total += max(per.values(), default=0)
    return total


def print_plan(c: Campaign, start: float, verbose: bool = False) -> int:
    """Print the schedule; returns 1 if a stage would be skipped by the guard, else 0."""
    rows = plan(c, start)
    dl = iso(c.deadline) if c.deadline else "none (set --deadline)"
    print(
        f"campaign {c.name}: mode={c.mode} platform={c.platform} start={iso(start)} "
        f"deadline={dl} margin={c.margin_s // 60}m kill_margin={c.kill_margin_s // 60}m"
    )
    print(
        f"work={c.work} s3_prefix={c.s3_prefix or '-'} neff_prefix={c.neff_prefix or '-'}"
    )
    print(f"completion_file={c.completion_file}")
    hdr = f"{'#':>2}  {'stage':<26} {'kind':<13} {'lock':<11} {'steps':>5} {'budget':>8} {'timeout':>8} {'x':>2}  {'start':<20} {'end':<20} note"
    print(hdr)
    bad = 0
    for i, r in enumerate(rows, 1):
        note = (
            "conditional (when)"
            if r["conditional"]
            else ("" if r["fits"] else "SKIP: deadline guard / no window")
        )
        if r["window"]:
            note = (note + f" window {r['window'][0]}..{r['window'][1]}").strip()
        if r["track"]:
            note = (f"track {r['track']} " + note).strip()
        bad += 0 if r["fits"] else 1
        print(
            f"{i:>2}  {r['stage']:<26} {r['kind']:<13} {r['lock']:<11} {r['steps']:>5} "
            f"{hms(r['budget_s']):>8} {hms(r['timeout_s']):>8} {r['tries']:>2}  "
            f"{iso(r['start']):<20} {iso(r['end']):<20} {note}"
        )
        if verbose and r["first"]:
            print(f"      first step: {r['first']}")
    total = critical_budget(c)
    left = (c.deadline - c.margin_s - start) if c.deadline else None
    print(
        f"total budget {hms(total)} (unconditional stages"
        + ("; a track run counts its longest track" if c.tracks else "")
        + f"); available {hms(left)} before deadline-margin"
    )
    if bad:
        print(f"{bad} stage(s) would be skipped")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------
# compare (reproduction check) and userdata rendering


def compare(
    results: Path, expect: dict[str, float], tol: float, fld: str = "model_s"
) -> dict[str, Any]:
    """Median `fld` per target over measured result.json files vs expected seconds."""
    got: dict[str, list[float]] = {}
    for p in sorted(results.rglob("result.json")):
        d = json.loads(p.read_text())
        if d.get("status") == "measured" and d.get(fld) is not None:
            got.setdefault(d["target_id"], []).append(float(d[fld]))
    rows = {}
    for t, e in expect.items():
        if t not in got:
            rows[t] = {
                "expected_s": e,
                "median_s": None,
                "within": False,
                "missing": True,
            }
            continue
        m = statistics.median(got[t])
        rows[t] = {
            "expected_s": e,
            "median_s": m,
            "relative_diff": (m - e) / e,
            "within": abs(m - e) / e <= tol,
        }
    return {
        "field": fld,
        "tol": tol,
        "targets": rows,
        "within": all(r["within"] for r in rows.values()),
    }


def identical(a: Path, b: Path, pattern: str = "*_model_*.cif") -> dict[str, Any]:
    """Pair prediction files under two result roots by relative path and compare bytes."""
    fa = {str(p.relative_to(a)): p for p in a.rglob(pattern)} if a.is_dir() else {}
    fb = {str(p.relative_to(b)): p for p in b.rglob(pattern)} if b.is_dir() else {}
    pairs = sorted(set(fa) & set(fb))
    differ = [k for k in pairs if fa[k].read_bytes() != fb[k].read_bytes()]
    only = sorted(set(fa) ^ set(fb))
    return {
        "pairs": len(pairs),
        "identical": len(pairs) - len(differ),
        "differ": differ,
        "unpaired": only,
        "ok": bool(pairs) and not differ and not only,
    }


def render(template: str, values: dict[str, str]) -> str:
    """Substitute `<NAME>` placeholders; refuse if any remain outside `#` comments."""
    out = template
    for k, v in values.items():
        out = out.replace(f"<{k}>", v)
    body = "\n".join(ln.split("#", 1)[0] for ln in out.splitlines())
    left = sorted(set(PLACEHOLDER_TOKEN.findall(body)))
    if left:
        raise ConfigError("unset placeholders: " + ", ".join(left))
    return out


# --------------------------------------------------------------------------------------------
# CLI


def _pairs(items: Sequence[str], what: str) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"{what}: expected NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main(argv: Sequence[str] | None = None, executor: Executor = hrun.execute) -> int:
    """CLI entry point; returns the exit code (0 ok, 1 a stage not ok, 2 config error)."""
    ap = argparse.ArgumentParser(
        prog="harness.campaign", description=__doc__.split("\n\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or --dry-run) a campaign YAML")
    r.add_argument("config", type=Path)
    r.add_argument(
        "--dry-run", action="store_true", help="validate and print the schedule"
    )
    r.add_argument("--start", help="dry-run: plan from this time (default now)")
    r.add_argument("-v", "--verbose", action="store_true")
    r.add_argument("--mode", choices=("exclusive", "coordinated"))
    r.add_argument("--deadline", help="block end, ISO-8601 UTC or +23h")
    r.add_argument(
        "--margin-min", type=float, help="deadline guard margin (default 45)"
    )
    r.add_argument("--work")
    r.add_argument(
        "--python", help="interpreter for the steps (the Neuron or GPU venv)"
    )
    r.add_argument("--s3-prefix")
    r.add_argument("--neff-prefix")
    r.add_argument("--msa-prefix")
    r.add_argument("--region")
    r.add_argument("--completion-file")
    r.add_argument(
        "--lock-dir", help="coordinated: shared lock directory (default /home/ubuntu)"
    )
    r.add_argument("--only", nargs="*", default=[], help="run only these stages")
    r.add_argument("--skip", nargs="*", default=[], help="skip these stages")
    r.add_argument(
        "--resume", action="store_true", help="skip stages already ok in stages.json"
    )
    r.add_argument("--no-sync", action="store_true", help="no S3 sync or NEFF upload")
    cp = sub.add_parser(
        "compare", help="median model_s per target vs expected (exit 3 if off)"
    )
    cp.add_argument("--results", type=Path, required=True)
    cp.add_argument("--expect", nargs="+", required=True, metavar="TARGET=SECONDS")
    cp.add_argument("--tol", type=float, default=0.10)
    cp.add_argument("--field", default="model_s")
    ic = sub.add_parser(
        "identical", help="byte-identical CIFs under two roots (exit 3 if not)"
    )
    ic.add_argument("a", type=Path)
    ic.add_argument("b", type=Path)
    ic.add_argument("--pattern", default="*_model_*.cif")
    u = sub.add_parser(
        "render",
        aliases=["userdata"],
        help="fill <NAME> placeholders (user data, spawn config, IAM policy)",
    )
    u.add_argument(
        "--template", type=Path, default=HERE / "infra" / "campaign" / "userdata.sh"
    )
    u.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    wt = sub.add_parser(
        "weights",
        help="bootstrap: fetch the Boltz weights and check them against the pins",
    )
    wt.add_argument("--cache", type=Path, help="default $BOLTZ_CACHE")
    wt.add_argument(
        "--prefix", default="", help="s3://.../boltz-cache: sync from it first"
    )
    wt.add_argument("--region", default="")
    co = sub.add_parser(
        "cores",
        help="coordinated: record the core-release lines for run.sh's finish trap",
    )
    co.add_argument("config", type=Path)
    co.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args(argv)

    if ns.cmd == "compare":
        exp = {k: float(v) for k, v in _pairs(ns.expect, "--expect").items()}
        res = compare(ns.results, exp, ns.tol, ns.field)
        print(json.dumps(res))
        return 0 if res["within"] else 3
    if ns.cmd == "identical":
        res = identical(ns.a, ns.b, ns.pattern)
        print(json.dumps(res))
        return 0 if res["ok"] else 3
    if ns.cmd == "weights":
        cache = ns.cache or os.environ.get("BOLTZ_CACHE")
        if not cache:
            print("weights: --cache or BOLTZ_CACHE is required", file=sys.stderr)
            return 2
        return fetch_weights(Path(cache), prefix=ns.prefix, region=ns.region)
    if ns.cmd == "cores":  # the raw YAML only: this must work before a config error too
        try:
            raw = yaml.safe_load(ns.config.read_text())
            co = raw.get("coordinated") if isinstance(raw, dict) else None
            write_release_pending(ns.out, _parse_coordinated(co or {}, [], {}))
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
            print(f"cores: {exc}", file=sys.stderr)
            return 2
        return 0
    if ns.cmd in ("render", "userdata"):
        try:
            sys.stdout.write(render(ns.template.read_text(), _pairs(ns.set, "--set")))
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
        return 0

    over = {
        "mode": ns.mode,
        "deadline": ns.deadline,
        "work": ns.work,
        "python": ns.python,
        "s3_prefix": ns.s3_prefix,
        "neff_prefix": ns.neff_prefix,
        "msa_prefix": ns.msa_prefix,
        "region": ns.region,
        "completion_file": ns.completion_file,
        "lock_dir": ns.lock_dir,
        "margin_min": ns.margin_min,
    }
    try:
        c = load(ns.config, over)
    except (ConfigError, yaml.YAMLError, OSError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        if not ns.dry_run:  # the box must still terminate
            _complete_file(Path(ns.completion_file or DEFAULT_DONE), "config", 2)
        return 2
    if ns.dry_run:
        start = parse_time(ns.start) or time.time()
        print_plan(c, start, ns.verbose)
        if c.placeholders:
            print("placeholders to fill before a run: " + ", ".join(c.placeholders))
        return 0
    missing = []
    if c.placeholders:
        missing.append("values for " + ", ".join(f"<{p}>" for p in c.placeholders))
    if c.deadline is None:
        missing.append("a deadline (--deadline or deadline:)")
    if not ns.no_sync and not c.s3_prefix:
        missing.append("an S3 results prefix (--s3-prefix) or --no-sync")
    if (
        not ns.no_sync
        and not c.neff_prefix
        and any(
            s.archive_neff or s.kind in ("archive", "restore_cache") for s in c.stages
        )
    ):
        missing.append("a NEFF archive prefix (--neff-prefix) or --no-sync")
    if missing:
        print("config error: the run needs " + "; ".join(missing), file=sys.stderr)
        _complete_file(c.completion_file, c.name, 2)
        return 2
    runner = Runner(
        c,
        executor=executor,
        sync=not ns.no_sync,
        only=ns.only,
        skip=ns.skip,
        resume=ns.resume,
    )

    def on_signal(signum: int, _frame: Any) -> None:
        if runner.abort.is_set():  # already stopping: let the cleanup write its records
            return
        runner.abort.set()
        hrun.kill_children()
        raise Interrupted(signum)

    old = {
        s: signal.signal(s, on_signal)
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    }
    try:
        return runner.run()
    finally:
        for s, h in old.items():
            signal.signal(s, h)


if __name__ == "__main__":
    sys.exit(main())
