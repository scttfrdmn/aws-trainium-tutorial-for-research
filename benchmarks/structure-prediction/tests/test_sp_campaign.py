# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""harness.campaign (#134): validation, deadline guard, retries, locks, dry run, completion.

Hermetic: a fake executor and a fake clock stand in for processes and time, a fake flock for the
shared-box locks; the few real-process tests use GNU timeout and skip without it. Nothing here
touches AWS.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from harness import campaign
from harness import run as hrun
from harness import stages as hstages

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "infra" / "campaign" / "blocks"
RUN_SH = ROOT / "infra" / "campaign" / "run.sh"
T0 = campaign.parse_time("2030-01-01T00:00:00Z")
DEADLINE = "2030-01-01T12:00:00Z"  # T0 + 12 h
HAS_TIMEOUT = shutil.which("timeout") is not None
needs_timeout = pytest.mark.skipif(not HAS_TIMEOUT, reason="needs GNU timeout")


class Clock:
    """Fake time: sleep advances it."""

    def __init__(self, t: float = T0) -> None:
        self.t = t
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class Fake:
    """Fake executor: records the wrapped argv, returns scripted rcs, advances the clock."""

    def __init__(
        self, clock: Clock | None = None, rcs=(), dur: float = 60.0, hook=None
    ):
        self.clock = clock
        self.rcs = list(rcs)
        self.dur = dur
        self.hook = hook
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, argv, env):
        self.calls.append((argv, env))
        inner = campaign_inner(argv)
        if self.hook and inner[0] != "aws":
            self.hook(inner, env)
        rc = 0 if inner[0] == "aws" or not self.rcs else self.rcs.pop(0)
        if self.clock and inner[0] != "aws":
            self.clock.t += self.dur
        return rc, "", self.dur

    def steps(self) -> list[list[str]]:
        """Inner argv of every non-S3 call."""
        return [
            campaign_inner(a) for a, _ in self.calls if campaign_inner(a)[0] != "aws"
        ]

    def s3(self) -> list[list[str]]:
        return [
            campaign_inner(a) for a, _ in self.calls if campaign_inner(a)[0] == "aws"
        ]


def campaign_inner(argv: list[str]) -> list[str]:
    """The command inside wrap(): everything after `timeout --foreground --kill-after=K T`."""
    i = argv.index("--foreground")
    return argv[i + 3 :]


def timeout_of(argv: list[str]) -> int:
    return int(argv[argv.index("--foreground") + 2])


def write_cfg(tmp_path: Path, stages: list, **top) -> Path:
    doc = {
        "campaign": "t",
        "work": str(tmp_path / "work"),
        "completion_file": str(tmp_path / "done.json"),
        "deadline": DEADLINE,
        "s3_prefix": "s3://bucket/sp",
        "neff_prefix": "s3://bucket/sp/neff",
        "stages": stages,
        **top,
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def load(tmp_path: Path, stages: list, **top) -> campaign.Campaign:
    return campaign.load(write_cfg(tmp_path, stages, **top))


def shell(name: str, cmd: str = "true", **kw) -> dict:
    return {"name": name, "kind": "shell", "run": cmd, "budget_s": 600, **kw}


def runner(c, fake, clock, **kw) -> campaign.Runner:
    return campaign.Runner(
        c, executor=fake, now=clock.now, sleep=clock.sleep, out=lambda _: None, **kw
    )


# ---------------------------------------------------------------------------- validation


@pytest.mark.parametrize("name", sorted(p.stem for p in BLOCKS.glob("*.yaml")))
def test_example_blocks_validate_and_dry_run(name, capsys):
    assert campaign.main(["run", str(BLOCKS / f"{name}.yaml"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "stage" in out and "budget" in out


def test_example_blocks_cover_issue_135():
    c = campaign.load(BLOCKS / "example-trn2-block.yaml", {"deadline": DEADLINE})
    names = [s.name for s in c.stages]
    assert names[:3] == ["bootstrap", "cache_restore_lnc2", "cache_hit_check"]
    kinds = {s.kind for s in c.stages}
    assert kinds >= {"bootstrap", "restore_cache", "predict", "warmbatch", "compile"}
    assert kinds >= {"profile", "shell", "archive"}
    envs = [
        s.env.get("BOLTZ_NEURON_FUSED_STEP")
        for s in c.stages
        if s.name.startswith("ab_")
    ]
    assert set(envs) == {None, "1", "fp32"}
    ab = [s for s in c.stages if s.name.startswith("ab_")]
    assert all("T1061" in s.targets for s in ab)
    k24 = next(s for s in c.stages if s.name == "k24_sweep")
    assert "scripts/k24_bench.py" in k24.run[0]
    assert next(s for s in c.stages if s.name == "repro_published").on_fail == "stop"
    assert c.placeholders == ["W9_T1037_MODEL_S", "W9_T1041_MODEL_S"]
    g7e = campaign.load(BLOCKS / "example-g7e.yaml")
    assert "--skip-null-guidance" in g7e.stages[-1].args


def test_coordinated_example_validates():
    c = campaign.load(BLOCKS / "example-trn2-block.yaml", {"mode": "coordinated"})
    assert {w.lock for w in c.coordinated.windows} == {
        "host",
        "shared-core",
        "exclusive",
    }
    assert all(s.timeout_s <= 1140 for s in c.stages if s.mode_lock == "shared-core")


@pytest.mark.parametrize(
    "stage, message",
    [
        ({"name": "a", "kind": "shell", "run": "x"}, "budget_s is required"),
        ({"name": "a", "kind": "nope", "budget_s": 1}, "kind must be one of"),
        (
            {"name": "a", "kind": "shell", "run": "x", "budget_s": 1, "tymeout_s": 3},
            "unknown key 'tymeout_s'",
        ),
        ({"name": "boot", "kind": "shell", "run": "x", "budget_s": 1}, "reserved"),
        (
            {"name": "a", "kind": "predict", "budget_s": 1, "lnc": 2},
            "targets are required",
        ),
        (
            {"name": "a", "kind": "predict", "budget_s": 1, "targets": ["T1041"]},
            "neuron stages set lnc",
        ),
        (
            {
                "name": "a",
                "kind": "predict",
                "budget_s": 1,
                "lnc": 2,
                "targets": ["T9999"],
            },
            "targets not in targets.json: T9999",
        ),
        (
            {
                "name": "a",
                "kind": "warmbatch",
                "budget_s": 1,
                "lnc": 2,
                "workers": 1,
                "groups": [["T1041", "T1037", "T1094", "T1096"]],
            },
            "puts 4 shapes on a worker",
        ),  # fmt: skip
        (
            {
                "name": "a",
                "kind": "predict",
                "budget_s": 1,
                "lnc": 2,
                "workers": 5,
                "targets": ["T1041"],
            },
            "at most 4 workers at LNC=2",
        ),  # fmt: skip
        (
            {
                "name": "a",
                "kind": "predict",
                "budget_s": 1,
                "lnc": 2,
                "workers": 2,
                "targets": ["T1041"],
                "neff_check": True,
            },
            "one step at a time",
        ),  # fmt: skip
        (
            {
                "name": "a",
                "kind": "compile",
                "budget_s": 1,
                "lnc": 2,
                "targets": ["T1041"],
                "when": {"stage": "nope", "miss_rate_above": 0.1},
            },
            "when.stage must name an earlier neff_check stage",
        ),  # fmt: skip
        ({"name": "a", "kind": "restore_cache", "budget_s": 1}, "needs archives"),
        (
            {"name": "a", "kind": "shell", "budget_s": 1, "repo": "x", "run": "y"},
            "repo 'x'",
        ),
        (
            {"name": "a", "kind": "shell", "budget_s": 1, "seeds": ["x"], "run": "y"},
            "seeds",
        ),
        (
            shell("a", "{py} {repo_trnsci}/scripts/warm_neuron_cache.py manifest"),
            "stage a: {repo_trnsci} names a repo that is not in repos",
        ),
        (shell("a", env={"X": "{repo_extra}/x"}), "{repo_extra} names a repo"),
    ],
)
def test_stage_validation(tmp_path, stage, message):
    with pytest.raises(campaign.ConfigError, match=re.escape(message)):
        load(tmp_path, [stage])


def test_repo_placeholders_of_configured_repos_validate(tmp_path):
    """#134 (window 10): a block without the trnsci repo failed toolchain_manifest on the box."""
    c = load(
        tmp_path,
        [shell("a", "{py} {repo_trnsci}/x.py {repo_boltz_neuron} {repo_root}",
               check="test -d {repo_trnsci}")],
        repos={"trnsci": {"url": "https://example.invalid/t", "ref": "main"}},
    )  # fmt: skip
    (step,) = campaign.build_steps(c, c.stages[0])
    assert shlex.quote(str(tmp_path / "work" / "trnsci")) + "/x.py" in step.argv[2]


def test_gpu_warmbatch_may_hold_many_shapes_per_worker(tmp_path):
    big = [["T1031", "T1033", "T1064", "T1029", "T1040", "T1049"]]
    c = load(tmp_path, [{"name": "a", "kind": "warmbatch", "budget_s": 1, "groups": big}],
             platform="gpu")  # fmt: skip
    assert len(campaign.build_steps(c, c.stages[0])) == 1


def test_duplicate_names_and_unknown_top_level_key(tmp_path):
    with pytest.raises(campaign.ConfigError) as ei:
        load(tmp_path, [shell("a"), shell("a")], colour="blue")
    assert "duplicate name" in str(
        ei.value
    ) and "unknown top-level key 'colour'" in str(ei.value)


def _windows(now: float) -> list[dict]:
    return [
        {"lock": "shared-core", "cores": [2, 3], "start": campaign.iso(now - 60),
         "end": campaign.iso(now + 4 * 3600)},
        {"lock": "exclusive", "start": campaign.iso(now + 4 * 3600),
         "end": campaign.iso(now + 8 * 3600)},
    ]  # fmt: skip


def test_coordinated_rules(tmp_path):
    co = {"lock_dir": str(tmp_path), "windows": _windows(T0)}
    bad = [
        {"name": "w", "kind": "warmbatch", "lnc": 2, "workers": 4, "budget_s": 60,
         "groups": [["T1041"]], "mode_lock": "shared-core"},
        {"name": "p", "kind": "predict", "lnc": 2, "budget_s": 60, "targets": ["T1041"],
         "mode_lock": "shared-core", "timeout_s": 1500},
        {"name": "n", "kind": "predict", "lnc": 2, "budget_s": 60, "targets": ["T1041"],
         "mode_lock": "none"},
        {"name": "c", "kind": "predict", "lnc": 2, "budget_s": 60, "targets": ["T1041"],
         "mode_lock": "shared-core", "cores": [0]},
    ]  # fmt: skip
    with pytest.raises(campaign.ConfigError) as ei:
        load(tmp_path, bad, mode="coordinated", coordinated=co)
    msg = str(ei.value)
    assert "kind warmbatch cannot run as shared-core" in msg
    assert "shared-core steps are <= 1140 s" in msg
    assert "device work on a shared box needs shared-core or exclusive" in msg
    assert "cores [0] are not in the shared-core window" in msg
    with pytest.raises(campaign.ConfigError, match="needs coordinated.windows"):
        load(tmp_path, [shell("a")], mode="coordinated")


def test_device_stages_default_to_exclusive(tmp_path):
    c = load(tmp_path, [
        {"name": "p", "kind": "predict", "lnc": 2, "budget_s": 60, "targets": ["T1041"]},
        {"name": "c", "kind": "compile", "lnc": 2, "budget_s": 60, "targets": ["T1041"]},
        {"name": "d", "kind": "compile", "lnc": 2, "budget_s": 60, "targets": ["T1041"],
         "on_device": True},
    ])  # fmt: skip
    assert [s.mode_lock for s in c.stages] == ["exclusive", "none", "exclusive"]


def test_env_expansion_and_overrides(tmp_path):
    p = write_cfg(tmp_path, [shell("a")], s3_prefix="${SP_TEST_S3:-s3://dflt/x}")
    c = campaign.load(p, environ={"SP_TEST_S3": "s3://from-env/sp"})
    assert c.s3_prefix == "s3://from-env/sp"
    c = campaign.load(
        p, {"s3_prefix": "s3://cli/sp", "deadline": "2031-01-01T00:00:00Z"}, {}
    )
    assert (
        c.s3_prefix == "s3://cli/sp"
        and campaign.iso(c.deadline) == "2031-01-01T00:00:00Z"
    )
    with pytest.raises(campaign.ConfigError, match="must be an s3:// URI"):
        campaign.load(p, {"s3_prefix": "bucket/sp"})


def test_placeholders_block_a_run_and_still_write_the_completion_file(tmp_path):
    p = write_cfg(tmp_path, [shell("a", "echo <SOME_VALUE>")])
    assert campaign.load(p).placeholders == ["SOME_VALUE"]
    fake = Fake()
    assert campaign.main(["run", str(p)], executor=fake) == 2
    assert not fake.calls
    assert json.loads((tmp_path / "done.json").read_text())["rc"] == 2


def test_config_error_writes_the_completion_file(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("campaign: x\nstages: [{name: a, kind: shell}]\n")
    done = tmp_path / "d.json"
    assert campaign.main(["run", str(p), "--completion-file", str(done)]) == 2
    assert json.loads(done.read_text())["rc"] == 2
    assert (
        campaign.main(
            ["run", str(p), "--dry-run", "--completion-file", str(tmp_path / "x")]
        )
        == 2
    )
    assert not (tmp_path / "x").exists()


# ---------------------------------------------------------------------------- steps


def test_predict_steps(tmp_path):
    c = load(tmp_path, [{
        "name": "p", "kind": "predict", "lnc": 2, "budget_s": 60, "targets": ["T1041", "T1061"],
        "ds": [1, 5], "seeds": [0, 3], "args": ["--dump-steps", "{out}/d/{target}-{ds}-{seed}"],
        "env": {"X": "{work}/x"},
    }])  # fmt: skip
    st = c.stages[0]
    steps = campaign.build_steps(c, st)
    assert [s.tag for s in steps][:4] == [
        "ds1_s0_T1041",
        "ds1_s3_T1041",
        "ds5_s0_T1041",
        "ds5_s3_T1041",
    ]
    a = steps[2].for_core(1)
    assert a[a.index("--ds") + 1] == "5" and a[-2:] == ["--core", "1"]
    assert (
        "--cap-parallel-samples" in a
        and a[a.index("--max-parallel-samples") + 1] == "1"
    )
    assert a[a.index("--dump-steps") + 1].endswith("/d/T1041-5-0")
    assert "--accuracy-only" in steps[1].argv and "--accuracy-only" not in steps[0].argv
    assert a[a.index("--lnc") + 1] == "2"
    env = campaign.stage_env(c, st)
    assert env["X"] == str(tmp_path / "work" / "x")
    assert env["NEURON_LOGICAL_NC_CONFIG"] == "2"
    assert env["TORCH_NEURONX_NEFF_CACHE_DIR"] == str(tmp_path / "work" / "neff_lnc2")
    assert "PYTHONPATH" not in env  # the default fork is the venv's own copy


def test_warmbatch_and_second_repo_steps(tmp_path):
    c = load(
        tmp_path,
        [{"name": "w", "kind": "warmbatch", "lnc": 2, "workers": 4, "budget_s": 60,
          "groups": [["T1061", "T1037"], ["T1041"]], "seeds": [0, 1], "repo": "upstream",
          "env": {"BOLTZ_NEURON_CAST_ONCE": "1"}}],
        repos={"upstream": {"url": "https://example.invalid/u", "ref": "abc", "path": "{work}/up"}},
    )  # fmt: skip
    st = c.stages[0]
    steps = campaign.build_steps(c, st)
    assert [s.tag for s in steps] == [
        "g1_ds1_s0",
        "g1_ds1_s1",
        "g2_ds1_s0",
        "g2_ds1_s1",
    ]
    a = steps[0].argv
    assert a[a.index("--only") + 1 : a.index("--only") + 3] == ["T1061", "T1037"]
    assert f"boltz-neuron={tmp_path / 'work' / 'up'}" in a
    env = campaign.stage_env(c, st)
    assert env["PYTHONPATH"].startswith(str(tmp_path / "work" / "up"))
    assert env["BOLTZ_NEURON_CAST_ONCE"] == "1"


def test_bootstrap_restore_and_archive_steps(tmp_path):
    c = load(
        tmp_path,
        [{"name": "b", "kind": "bootstrap", "budget_s": 60},
         {"name": "r", "kind": "restore_cache", "budget_s": 60, "archives": ["{neff_tag}_x.tgz"]},
         {"name": "a", "kind": "archive", "budget_s": 60, "lnc": [2]}],
        msa_prefix="s3://bucket/sp/msas", neff_tag="tagx", region="sa-east-1",
        repos={"extra": {"url": "https://example.invalid/e", "ref": "r1"}},
    )  # fmt: skip
    boot, rest, arch = (campaign.build_steps(c, s) for s in c.stages)
    assert [s.tag for s in boot] == [
        "clone_extra",
        "msas",
        "inputs",
        "check_msas",
        "weights",
    ]
    assert boot[1].argv[:3] == ["aws", "s3", "sync"] and boot[1].argv[-2:] == [
        "--region",
        "sa-east-1",
    ]
    assert "s3://bucket/sp/neff/tagx_x.tgz" in rest[0].argv[2]
    assert (
        "tar czf" in arch[0].argv[2]
        and "s3://bucket/sp/neff/tagx_lnc2_t_a.tgz" in arch[0].argv[2]
    )


# ---------------------------------------------------------------------------- wrap / locks


def test_wrap_puts_locks_outside_the_timeout(tmp_path):
    co = campaign.Coordinated(lock_dir=tmp_path, flock="/fake/flock")
    locks = campaign.ChipLocks(co)
    argv = campaign.wrap(
        ["python", "-m", "harness.run"],
        timeout_s=900,
        log=tmp_path / "l.log",
        lock_prefix=locks.shared_prefix(2, 120),
        cpus="0,6",
    )
    assert argv[:2] == ["sh", "-c"] and argv[4] == str(tmp_path / "l.log")
    assert argv[5:] == [
        "/fake/flock", "-s", "-o", "-w", "120", "-E", "75", str(tmp_path / "chip.lock"),
        "/fake/flock", "-x", "-o", "-w", "120", "-E", "75", str(tmp_path / "core2.lock"),
        "taskset", "-c", "0,6",
        "timeout", "--foreground", "--kill-after=30", "900",
        "python", "-m", "harness.run",
    ]  # fmt: skip


def _coord(tmp_path, stages, now=T0, **co):
    cfg = {"lock_dir": str(tmp_path / "locks"), "windows": _windows(now),
           "cpu_sets": {2: "0,6", 3: "1,7"}, "host_cpus": "0,1", "poll_s": 60, **co}  # fmt: skip
    (tmp_path / "locks").mkdir(exist_ok=True)
    return load(tmp_path, stages, mode="coordinated", coordinated=cfg)


def test_shared_core_steps_take_the_chip_and_core_locks(tmp_path):
    c = _coord(tmp_path, [
        {"name": "host", "kind": "shell", "run": ["true"], "budget_s": 60},
        {"name": "p", "kind": "predict", "lnc": 2, "budget_s": 3600, "timeout_s": 1140,
         "targets": ["T1041", "T1037", "T1094"], "mode_lock": "shared-core"},
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock)
    assert runner(c, fake, clock).run() == 0
    calls = [(a, e) for a, e in fake.calls if campaign_inner(a)[0] != "aws"]
    host_argv = calls[0][0]
    assert "nice" in host_argv and host_argv[host_argv.index("taskset") + 2] == "0,1"
    assert "flock" not in " ".join(host_argv)
    pred = [(a, e) for a, e in calls if "predict" in a]
    assert len(pred) == 3
    for a, e in pred:
        core = a[a.index("--core") + 1]
        assert a[a.index("-s") + 6] == str(tmp_path / "locks" / "chip.lock")
        assert str(tmp_path / "locks" / f"core{core}.lock") in a
        cpus = a[a.index("taskset") + 2]
        assert cpus == {"2": "0,6", "3": "1,7"}[core]
        assert timeout_of(a) == 1140 and e["SP_CORE"] == core
    log = (tmp_path / "locks" / "CHIP_LOCK.md").read_text().splitlines()
    pat = re.compile(
        r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ sp (host|core2,core3|core\d|chip): .+"
    )
    assert log and all(pat.match(x) for x in log), log
    assert any("shared p: 3 steps" in x for x in log)
    assert [x.split(" ", 1)[1] for x in log if x.endswith("released)")] == [
        "sp core2: done (core 2 released)",
        "sp core3: done (core 3 released)",
    ]


def test_shared_steps_yield_to_another_lanes_want_x(tmp_path):
    c = _coord(tmp_path, [
        {"name": "p", "kind": "predict", "lnc": 2, "budget_s": 3600, "targets": ["T1041"],
         "mode_lock": "shared-core", "cores": [2], "timeout_s": 1140},
    ])  # fmt: skip
    other = tmp_path / "locks" / "chip.want_x.qsched"
    other.touch()
    clock = Clock()

    def sleep(s):
        clock.sleep(s)
        if len(clock.slept) == 3:
            other.unlink()

    fake = Fake(clock)
    r = campaign.Runner(
        c, executor=fake, now=clock.now, sleep=sleep, out=lambda _: None
    )
    assert r.run() == 0
    assert len(clock.slept) == 3 and len(fake.steps()) == 1


def test_shared_step_gives_up_when_the_window_closes(tmp_path):
    c = _coord(tmp_path, [
        {"name": "p", "kind": "predict", "lnc": 2, "budget_s": 1200, "targets": ["T1041"],
         "mode_lock": "shared-core", "cores": [2], "timeout_s": 1140},
    ])  # fmt: skip
    (tmp_path / "locks" / "chip.want_x.qsched").touch()  # never released
    clock = Clock()
    fake = Fake(clock)
    assert runner(c, fake, clock).run() == 1
    assert not fake.steps()
    rec = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]["p"]
    assert rec["status"] == "incomplete"


def test_exclusive_stages_hold_chip_lock_and_announce_want_x(tmp_path):
    c = _coord(tmp_path, [
        {"name": "x1", "kind": "predict", "lnc": 2, "budget_s": 600, "targets": ["T1041"]},
        {"name": "x2", "kind": "predict", "lnc": 2, "budget_s": 600, "targets": ["T1037"]},
        {"name": "after", "kind": "shell", "run": "true", "budget_s": 60},
    ])  # fmt: skip
    locks = tmp_path / "locks"
    seen = []

    def hook(inner, env):
        if inner[0] == "bash":  # the host stage after the exclusive ones
            seen.append(("host", (locks / "chip.want_x.sp").exists()))
            return
        fd = os.open(locks / "chip.lock", os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            held = False
        except BlockingIOError:
            held = True
        finally:
            os.close(fd)
        seen.append(
            (
                held,
                (locks / "chip.want_x.sp").exists(),
                (locks / "chip.want_x").exists(),
            )
        )

    clock = Clock(T0 + 4 * 3600 + 10)  # inside the exclusive window
    c.coordinated.windows[1].end = clock.t + 4 * 3600
    assert runner(c, Fake(clock, hook=hook), clock).run() == 0
    assert seen == [(True, True, True), (True, True, True), ("host", False)]
    assert not (locks / "chip.want_x").exists()
    log = (locks / "CHIP_LOCK.md").read_text()
    assert (
        log.count("lock acquired") == 1
    )  # one hold across consecutive exclusive stages
    assert "EXCLUSIVE released" in log


def test_release_keeps_chip_want_x_while_another_lane_wants_it(tmp_path):
    co = campaign.Coordinated(lock_dir=tmp_path)
    locks = campaign.ChipLocks(co)
    assert locks.acquire_exclusive(time.time() + 5)
    assert locks._fd is not None and not os.get_inheritable(locks._fd)
    (tmp_path / "chip.want_x.other").touch()
    locks.release_exclusive()
    assert (
        not (tmp_path / "chip.want_x.sp").exists()
        and (tmp_path / "chip.want_x").exists()
    )


def test_exclusive_lock_wait_is_bounded(tmp_path):
    co = campaign.Coordinated(lock_dir=tmp_path)
    fd = os.open(tmp_path / "chip.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_SH)  # another lane's shared step
    try:
        clock = Clock()
        locks = campaign.ChipLocks(co, clock.now, clock.sleep)
        assert not locks.acquire_exclusive(clock.t + 30)
        assert not (tmp_path / "chip.want_x.sp").exists()
    finally:
        os.close(fd)


def test_stage_waits_for_its_window(tmp_path):
    c = _coord(tmp_path, [
        {"name": "x", "kind": "predict", "lnc": 2, "budget_s": 600, "targets": ["T1041"]},
    ])  # fmt: skip
    clock = Clock()  # the exclusive window opens at T0 + 4 h
    fake = Fake(clock)
    assert runner(c, fake, clock).run() == 0
    assert sum(clock.slept) >= 4 * 3600 - 60
    rec = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]["x"]
    assert campaign.parse_time(rec["start"]) >= T0 + 4 * 3600


# ---------------------------------------------------------------------------- deadline guard


def test_deadline_guard_skips_stages_that_cannot_finish(tmp_path):
    c = load(tmp_path, [
        shell("fits", budget_s=3600),
        shell("too_long", budget_s=11 * 3600),  # 1 h in, 11 h left minus 45 min
        shell("still_fits", budget_s=3600),
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock, dur=3600)
    assert runner(c, fake, clock).run() == 1  # a skipped stage is not ok
    doc = json.loads((tmp_path / "work" / "stages.json").read_text())
    st = doc["stages"]
    assert st["fits"]["status"] == "ok" and st["still_fits"]["status"] == "ok"
    assert (
        st["too_long"]["status"] == "skipped"
        and "deadline guard" in st["too_long"]["reason"]
    )
    assert doc["campaigns"]["t"]["stages"]["too_long"] == "skipped"


def test_margin_is_configurable_and_defaults_to_45_min(tmp_path):
    c = load(tmp_path, [shell("a", budget_s=12 * 3600 - 45 * 60)])
    assert c.margin_s == 2700
    clock = Clock()
    assert runner(c, Fake(clock), clock).run() == 0
    c = load(tmp_path, [shell("a", budget_s=12 * 3600 - 45 * 60 + 1)])
    clock = Clock()
    assert runner(c, Fake(clock), clock).run() == 1


def test_attempt_timeout_is_capped_at_the_hard_end(tmp_path):
    c = load(tmp_path, [shell("a", timeout_s=40000, budget_s=60)])
    clock = Clock(T0 + 11 * 3600)  # 1 h before the deadline; kill margin 10 min
    fake = Fake(clock)
    runner(c, fake, clock).run()
    (argv,) = [a for a, _ in fake.calls if campaign_inner(a)[0] == "bash"]
    assert timeout_of(argv) == 3000


def test_no_step_starts_in_the_last_minute(tmp_path):
    c = load(tmp_path, [shell("a", budget_s=1, run=["true", "true"])], margin_min=0)
    clock = Clock(T0 + 12 * 3600 - 600 - 90)
    fake = Fake(clock, dur=60)
    assert runner(c, fake, clock).run() == 1
    assert len(fake.steps()) == 1


# ---------------------------------------------------------------------------- retry / timeout


def test_retry_after_a_timeout(tmp_path):
    c = load(tmp_path, [shell("a", retries=1)])
    clock = Clock()
    fake = Fake(clock, rcs=[124, 0])
    assert runner(c, fake, clock).run() == 0
    res = json.loads(
        (tmp_path / "work" / "results" / "t" / "a" / "steps.json").read_text()
    )
    assert [x["status"] for x in res[0]["attempts"]] == ["timeout", "ok"]
    assert len(fake.steps()) == 2


def test_failures_exhaust_retries_then_stop_skips_all_but_always(tmp_path):
    c = load(tmp_path, [
        shell("bad", retries=2, on_fail="stop"),
        shell("next"),
        {"name": "fin", "kind": "archive", "budget_s": 60, "lnc": [2], "always": True},
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock, rcs=[1, 1, 1])
    assert runner(c, fake, clock).run() == 1
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]
    assert (
        st["bad"]["status"] == "failed"
        and st["bad"]["rc"] == 1
        and st["bad"]["attempts"] == 3
    )
    assert (
        st["next"]["status"] == "skipped"
        and "stopped after bad" in st["next"]["reason"]
    )
    assert st["fin"]["status"] == "ok"


def test_check_command_fails_the_stage(tmp_path):
    c = load(tmp_path, [shell("a", check="exit 3")])
    clock = Clock()
    fake = Fake(clock, rcs=[0, 3])
    assert runner(c, fake, clock).run() == 1
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]["a"]
    assert st["status"] == "failed" and st["check_rc"] == 3 and st["rc"] == 3


@needs_timeout
def test_real_timeout_kills_the_whole_tree(tmp_path):
    pidfile = tmp_path / "bg.pid"
    cmd = f"sleep 60 & echo $! > {shlex.quote(str(pidfile))}; wait"
    c = load(tmp_path, [shell("a", cmd, timeout_s=2)])
    r = campaign.Runner(c, executor=hrun.execute, out=lambda _: None, sync=False)
    t0 = time.monotonic()
    assert r.run() == 1
    assert time.monotonic() - t0 < 30
    st = json.loads(
        (tmp_path / "work" / "results" / "t" / "a" / "steps.json").read_text()
    )
    assert st[0]["status"] == "timeout"
    pid = int(pidfile.read_text())
    end = time.monotonic() + 10
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        out = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        )
        if out.stdout.strip().startswith("Z") or not out.stdout.strip():
            break
        time.sleep(0.1)
    else:
        pytest.fail("the backgrounded grandchild survived the step timeout")


@needs_timeout
def test_real_shared_step_through_a_fake_flock(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    flock = bin_ / "flock"
    flock.write_text(
        "#!/bin/bash\n"
        'echo "$*" >> "$FAKE_FLOCK_LOG"\n'
        'while [ $# -gt 0 ]; do case "$1" in -s|-x|-o) shift;; -w|-E) shift 2;; *) break;; esac; done\n'
        'shift; exec "$@"\n'
    )
    flock.chmod(0o755)
    flog = tmp_path / "flock.log"
    os.environ["FAKE_FLOCK_LOG"] = str(flog)
    try:
        now = time.time()
        c = _coord(
            tmp_path,
            [shell("s", "echo core=$SP_CORE visible=$NEURON_RT_VISIBLE_CORES > {out}/$SP_CORE.txt",
                   mode_lock="shared-core", timeout_s=60, budget_s=300)],
            now=now, flock=str(flock), cpu_sets={}, host_cpus=None,
        )  # fmt: skip
        c.deadline = now + 3 * 3600
        r = campaign.Runner(c, executor=hrun.execute, out=lambda _: None, sync=False)
        assert r.run() == 0
    finally:
        del os.environ["FAKE_FLOCK_LOG"]
    out = tmp_path / "work" / "results" / "t" / "s"
    assert (out / "2.txt").read_text().strip() == "core=2 visible=2"
    lines = flog.read_text().splitlines()
    locks = tmp_path / "locks"
    assert (
        lines[0].startswith("-s -o -w ") and f"-E 75 {locks / 'chip.lock'} " in lines[0]
    )
    assert (
        lines[1].startswith("-x -o -w ")
        and f"-E 75 {locks / 'core2.lock'} " in lines[1]
    )


# ---------------------------------------------------------------------------- NEFF check


def test_cache_hit_check_and_conditional_fallback(tmp_path):
    c = load(tmp_path, [
        {"name": "check", "kind": "predict", "lnc": 2, "budget_s": 600, "neff_check": True,
         "targets": ["T1041", "T1037"], "big_neff_bytes": 1000},
        {"name": "fallback", "kind": "compile", "lnc": 2, "budget_s": 600, "on_device": True,
         "targets": ["T1041", "T1037", "T1094"],
         "when": {"stage": "check", "miss_rate_above": 0.1}},
    ])  # fmt: skip
    neff = tmp_path / "work" / "neff_lnc2"
    n = [0]

    def hook(inner, env):
        if "predict" not in inner:
            return
        n[0] += 1
        d = neff / "ab" / "cd"
        d.mkdir(parents=True, exist_ok=True)
        size = (
            5000 if "T1037" in inner and n[0] <= 2 else 10
        )  # T1037 misses a graph NEFF
        (d / f"k{n[0]}.neff").write_bytes(b"x" * size)

    clock = Clock()
    fake = Fake(clock, hook=hook)
    assert runner(c, fake, clock).run() == 0
    chk = json.loads(
        (tmp_path / "work" / "results" / "t" / "check" / "neff_check.json").read_text()
    )
    assert chk["shapes"] == 2 and chk["misses"] == 1 and chk["missed"] == [["T1037", 1]]
    targets = [
        a[a.index("--target-id") + 1] for a in fake.steps() if "--target-id" in a
    ]
    assert targets == [
        "T1041",
        "T1037",
        "T1094",
    ]  # the fallback skips the checked shapes
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]
    assert st["fallback"]["archive"]["status"] == "ok"
    idx = (
        tmp_path
        / "work"
        / "results"
        / "t"
        / "fallback"
        / "neff_lnc2_t_fallback.tgz.index.json"
    )
    assert json.loads(idx.read_text())["neffs"] == 3


def test_fallback_not_needed_when_the_cache_hits(tmp_path):
    c = load(tmp_path, [
        {"name": "check", "kind": "predict", "lnc": 2, "budget_s": 600, "neff_check": True,
         "targets": ["T1041"]},
        {"name": "fallback", "kind": "compile", "lnc": 2, "budget_s": 600, "targets": ["T1094"],
         "when": {"stage": "check", "miss_rate_above": 0.1}},
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock)
    assert runner(c, fake, clock).run() == 0
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]
    assert st["fallback"]["status"] == "not-needed"
    assert len(fake.steps()) == 1


def test_when_ok_validation(tmp_path):
    bad = [
        shell("gate"),
        shell("a", when={"stage": "later", "ok": True}),
        shell("b", when={"stage": "gate", "ok": "yes"}),
        shell("c", when={"stage": "gate", "ok": True, "miss_rate_above": 0.1}),
        shell("d", when={"stage": "gate"}),
        shell("e", when={"stage": "e", "ok": True}),
        shell("later"),
    ]  # fmt: skip
    with pytest.raises(campaign.ConfigError) as ei:
        load(tmp_path, bad)
    msg = str(ei.value)
    assert "stage a: when.stage must name an earlier stage" in msg
    assert "stage b: when.ok must be true or false" in msg
    assert "stage c: when needs exactly one of miss_rate_above, ok" in msg
    assert "stage d: when needs exactly one of miss_rate_above, ok" in msg
    assert "stage e: when.stage must name an earlier stage" in msg
    # an ok-gated device stage still needs its own targets (only the NEFF-check fallback borrows shapes)
    with pytest.raises(
        campaign.ConfigError, match="targets are required for kind compile"
    ):
        load(
            tmp_path,
            [
                shell("gate"),
                {
                    "name": "x",
                    "kind": "compile",
                    "lnc": 2,
                    "budget_s": 60,
                    "when": {"stage": "gate", "ok": True},
                },
            ],
        )


@pytest.mark.parametrize(
    "gate_rc, ran", [(0, ["arm_v3", "both"]), (3, ["arm_nov3", "both"])]
)
def test_when_ok_picks_one_arm(tmp_path, gate_rc, ran):
    c = load(tmp_path, [
        shell("gate", "gatecmd"),
        shell("arm_v3", "v3cmd", when={"stage": "gate", "ok": True}),
        shell("arm_nov3", "nov3cmd", when={"stage": "gate", "ok": False}),
        shell("both", "bothcmd"),
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock, rcs=[gate_rc, 0, 0])
    runner(c, fake, clock).run()
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]
    assert st["gate"]["status"] == ("ok" if gate_rc == 0 else "failed")
    names = {"v3cmd": "arm_v3", "nov3cmd": "arm_nov3", "bothcmd": "both"}
    assert [names[x[-1]] for x in fake.steps() if x[-1] in names] == ran
    other = ({"arm_v3", "arm_nov3"} - set(ran)).pop()
    assert st[other]["status"] == "not-needed"
    assert "when: gate" in st[other]["reason"]


def test_when_ok_false_runs_if_the_gate_did_not_run(tmp_path):
    c = load(tmp_path, [
        shell("gate", "gatecmd"),
        shell("arm_v3", "v3cmd", when={"stage": "gate", "ok": True}),
        shell("arm_nov3", "nov3cmd", when={"stage": "gate", "ok": False}),
    ])  # fmt: skip
    clock = Clock()
    fake = Fake(clock)
    r = runner(c, fake, clock, skip={"gate"})
    r.run()
    assert r.records["gate"]["status"] == "excluded"
    assert r.records["arm_v3"]["status"] == "not-needed"
    assert [x[-1] for x in fake.steps()] == ["nov3cmd"]


def test_when_ok_resumed_gate_counts_as_ok(tmp_path):
    stages = [
        shell("gate", "gatecmd"),
        shell("arm_v3", "v3cmd", when={"stage": "gate", "ok": True}),
        shell("arm_nov3", "nov3cmd", when={"stage": "gate", "ok": False}),
    ]  # fmt: skip
    c = load(tmp_path, stages)
    clock = Clock()
    runner(c, Fake(clock, rcs=[0, 1]), clock).run()  # gate ok, arm_v3 fails
    fake = Fake(clock)
    runner(load(tmp_path, stages), fake, clock, resume=True).run()
    assert [x[-1] for x in fake.steps()] == ["v3cmd"]


def test_plan_schedules_the_ok_true_arm_only(tmp_path):
    c = load(tmp_path, [
        shell("gate", budget_s=600),
        shell("arm_v3", budget_s=1200, when={"stage": "gate", "ok": True}),
        shell("arm_nov3", budget_s=1200, when={"stage": "gate", "ok": False}),
        shell("tail", budget_s=600),
    ])  # fmt: skip
    rows = {r["stage"]: r for r in campaign.plan(c, T0)}
    assert rows["arm_v3"]["start"] == T0 + 600
    assert rows["arm_nov3"]["start"] == T0 + 1800
    assert rows["tail"]["start"] == T0 + 1800
    assert rows["arm_v3"]["conditional"] and rows["arm_nov3"]["conditional"]


# ---------------------------------------------------------------------------- tracks (#162)

TRACKS = {
    "g0": {"env": {"CUDA_VISIBLE_DEVICES": "0"}, "cpus": "0-11,96-107"},
    "g1": {"env": {"CUDA_VISIBLE_DEVICES": "1"}, "cpus": "12-23,108-119"},
    "g2": {"env": {"CUDA_VISIBLE_DEVICES": "2"}},
}


def _track_stages():
    return [
        shell("head", "headcmd"),
        shell("a1", "a1cmd", track="g0"),
        shell("b1", "b1cmd", track="g1"),
        shell("c1", "c1cmd", track="g2", budget_s=300),
        shell("c2", "c2cmd", track="g2", budget_s=900),
        shell("tail", "tailcmd"),
    ]


@pytest.mark.parametrize(
    "stages, top, message",
    [
        ([shell("a", track="gx")], {"tracks": TRACKS}, "track 'gx' is not in tracks"),
        ([shell("a", track="g0")], {}, "track 'g0' is not in tracks"),
        (
            [shell("a")],
            {"tracks": {"g0": {"cpus": "0-3", "gpu": 0}}},
            "unknown key 'gpu'",
        ),
        (
            [shell("a")],
            {"tracks": {"g0": {"cpus": "zero"}}},
            "cpus must be a taskset list",
        ),
        ([shell("a")], {"tracks": {"g0": {"env": ["X=1"]}}}, "env must be a mapping"),
        (
            [
                shell("gate", track="g0"),
                shell("arm", track="g1", when={"stage": "gate", "ok": True}),
            ],
            {"tracks": TRACKS},
            "when.stage gate runs at the same time on track g0",
        ),
    ],
)
def test_track_validation(tmp_path, stages, top, message):
    with pytest.raises(campaign.ConfigError, match=re.escape(message)):
        load(tmp_path, stages, **top)


def test_track_when_on_the_same_track_or_an_earlier_stage_is_allowed(tmp_path):
    load(tmp_path, [
        shell("gate"),
        shell("a", track="g0", when={"stage": "gate", "ok": True}),
        shell("g", track="g1"),
        shell("b", track="g1", when={"stage": "g", "ok": True}),
    ], tracks=TRACKS)  # fmt: skip


def test_tracks_are_exclusive_mode_only(tmp_path):
    now = T0
    with pytest.raises(campaign.ConfigError, match="tracks run only in exclusive mode"):
        load(
            tmp_path,
            [shell("a", track="g0")],
            tracks=TRACKS,
            mode="coordinated",
            coordinated={"windows": _windows(now), "lock_dir": str(tmp_path)},
        )


def test_track_env_and_cpus_reach_every_step(tmp_path):
    c = load(tmp_path, _track_stages(), tracks=TRACKS)
    clock = Clock()
    fake = Fake(clock)
    r = runner(c, fake, clock)
    assert r.run() == 0
    by_cmd = {campaign_inner(a)[-1]: (a, e) for a, e in fake.calls}
    for cmd, dev, cpus in (
        ("a1cmd", "0", "0-11,96-107"),
        ("b1cmd", "1", "12-23,108-119"),
    ):
        argv, env = by_cmd[cmd]
        assert env["CUDA_VISIBLE_DEVICES"] == dev
        assert argv[argv.index("taskset") + 2] == cpus
    argv, env = by_cmd["c1cmd"]
    assert env["CUDA_VISIBLE_DEVICES"] == "2" and "taskset" not in argv
    argv, env = by_cmd["headcmd"]
    assert "CUDA_VISIBLE_DEVICES" not in env and "taskset" not in argv
    order = [x[-1] for x in fake.steps()]
    assert order[0] == "headcmd" and order[-1] == "tailcmd"
    assert order.index("c1cmd") < order.index("c2cmd")
    assert {n: rec["status"] for n, rec in r.records.items()} == dict.fromkeys(
        ["head", "a1", "b1", "c1", "c2", "tail"], "ok"
    )
    st = json.loads((tmp_path / "work" / "stages.json").read_text())["stages"]
    assert set(st) >= {"a1", "b1", "c1", "c2"}


def test_env_layers_defaults_then_track_then_stage(tmp_path):
    tracks = {"g0": {"env": {"CUDA_VISIBLE_DEVICES": "0", "CACHE": "{work}/c0"}}}
    c = load(tmp_path, [
        shell("a", track="g0", env={"CUDA_VISIBLE_DEVICES": "7"}),
        shell("b", track="g0"),
        shell("c"),
    ], tracks=tracks, defaults={"env": {"CACHE": "{work}/shared", "X": "1"}})  # fmt: skip
    a, b, d = (campaign.stage_env(c, st) for st in c.stages)
    work = str(tmp_path / "work")
    assert (a["CUDA_VISIBLE_DEVICES"], a["CACHE"], a["X"]) == ("7", f"{work}/c0", "1")
    assert (b["CUDA_VISIBLE_DEVICES"], b["CACHE"]) == ("0", f"{work}/c0")
    assert "CUDA_VISIBLE_DEVICES" not in d and d["CACHE"] == f"{work}/shared"


def test_tracks_really_run_at_the_same_time(tmp_path):
    import threading

    c = load(tmp_path, _track_stages(), tracks=TRACKS)
    meet = threading.Barrier(
        3, timeout=10
    )  # broken (and the test fails) if they ran in turn
    met: list[str] = []

    def hook(inner, env):
        if inner[-1] in ("a1cmd", "b1cmd", "c1cmd"):
            meet.wait()
            met.append(inner[-1])

    r = runner(c, Fake(None, hook=hook), Clock())
    assert r.run() == 0
    assert sorted(met) == ["a1cmd", "b1cmd", "c1cmd"]


def test_a_failed_track_stage_does_not_stop_the_other_tracks(tmp_path):
    c = load(tmp_path, _track_stages(), tracks=TRACKS)
    calls = []

    def ex(argv, env):
        inner = campaign_inner(argv)
        calls.append(inner[-1])
        return (1 if inner[-1] == "b1cmd" else 0), "", 1.0

    r = runner(c, ex, Clock())
    assert r.run() == 1
    assert r.records["b1"]["status"] == "failed"
    assert r.records["c2"]["status"] == "ok" and r.records["tail"]["status"] == "ok"


def test_an_abort_in_a_track_marks_its_stage_interrupted_and_stops_the_rest(tmp_path):
    import threading

    c = load(tmp_path, _track_stages(), tracks=TRACKS)
    r = None
    ran: list[str] = []
    running = threading.Barrier(3, timeout=10)
    aborted = threading.Barrier(3, timeout=10)

    def ex(argv, env):
        inner = campaign_inner(argv)
        if inner[0] == "aws":
            return 0, "", 0.0
        ran.append(inner[-1])
        if inner[-1] in ("a1cmd", "b1cmd", "c1cmd"):
            running.wait()  # all three running, then the signal handler's abort kills them
            if inner[-1] == "a1cmd":
                r.abort.set()
            aborted.wait()
            return 143, "", 1.0
        return 0, "", 1.0

    r = runner(c, ex, Clock())
    assert r.run() == 1
    assert {r.records[n]["status"] for n in ("a1", "b1", "c1")} == {"interrupted"}
    assert "c2cmd" not in ran and "tailcmd" not in ran


@needs_timeout
@pytest.mark.skipif(shutil.which("taskset") is None, reason="needs taskset (Linux)")
def test_real_tracks_overlap_pinned_with_their_env(tmp_path):
    """Real processes: both tracks' steps run at once, each pinned and with its track's env."""
    tracks = {t: {"env": {"TRACK_GPU": t}, "cpus": "0"} for t in ("x", "y")}

    def step(t):
        f = shlex.quote(str(tmp_path / f"{t}.txt"))
        return (
            f"echo $TRACK_GPU $(taskset -pc $$ | sed 's/.*: //') > {f}; "
            f"touch {shlex.quote(str(tmp_path))}/{t}.up; "
            f"for i in $(seq 100); do [ -e {shlex.quote(str(tmp_path))}/x.up ] && "
            f"[ -e {shlex.quote(str(tmp_path))}/y.up ] && exit 0; sleep 0.1; done; exit 1"
        )

    c = load(tmp_path, [shell("sx", step("x"), track="x"), shell("sy", step("y"), track="y")],
             tracks=tracks)  # fmt: skip
    r = campaign.Runner(c, executor=hrun.execute, out=lambda _: None, sync=False)
    assert (
        r.run() == 0
    )  # each step waits (<= 10 s) for the other to be up: both ran at once
    assert (tmp_path / "x.txt").read_text().split() == ["x", "0"]
    assert (tmp_path / "y.txt").read_text().split() == ["y", "0"]


def test_plan_runs_tracks_side_by_side(tmp_path, capsys):
    c = load(tmp_path, _track_stages(), tracks=TRACKS)
    rows = {r["stage"]: r for r in campaign.plan(c, T0)}
    assert rows["a1"]["start"] == rows["b1"]["start"] == rows["c1"]["start"] == T0 + 600
    assert rows["c2"]["start"] == T0 + 900
    assert rows["tail"]["start"] == T0 + 1800  # after the longest track (g2: 300 + 900)
    assert rows["a1"]["track"] == "g0" and rows["head"]["track"] is None
    assert campaign.critical_budget(c) == 600 + 1200 + 600
    campaign.print_plan(c, T0)
    out = capsys.readouterr().out
    assert "track g2" in out and "total budget 0:40:00" in out


# ---------------------------------------------------------------------------- sync, records


def test_sync_after_each_stage_and_stages_json_compat(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    hstages.record_boot(
        work / "stages.json",
        "trn2",
        uptime=lambda: 42.0,
        instance_type=lambda: "trn2.3xlarge",
    )
    c = load(tmp_path, [
        {"name": "cache_restore", "kind": "restore_cache", "budget_s": 60, "archives": ["a.tgz"]},
        {"name": "comp", "kind": "compile", "lnc": 2, "budget_s": 60, "targets": ["T1041"]},
    ], region="sa-east-1")  # fmt: skip
    clock = Clock()
    fake = Fake(clock, dur=30)
    assert runner(c, fake, clock).run() == 0
    s3 = [" ".join(a) for a in fake.s3()]
    assert any(
        f"sync {work}/results/t/cache_restore/ s3://bucket/sp/results/t/cache_restore/"
        in x
        for x in s3
    )
    assert any(
        "cp " + str(work / "stages.json") + " s3://bucket/sp/stages/t.json" in x
        for x in s3
    )
    assert s3 and all(x.endswith("--region sa-east-1") for x in s3)
    tar = [a for a in fake.steps() if a[0] == "bash" and "tar czf" in a[2]]
    assert len(tar) == 1 and "s3://bucket/sp/neff/neff_lnc2_t_comp.tgz" in tar[0][2]
    doc = hstages._load(work / "stages.json")
    assert (
        doc["stages"]["boot"]["wall_s"] == 42.0
        and doc["instance_type"] == "trn2.3xlarge"
    )
    total, used = hstages.billed_seconds(doc)
    assert used == ["boot", "cache_restore"] and total == 42.0 + 30


def test_no_sync_runs_no_s3_commands(tmp_path):
    c = load(tmp_path, [shell("a")])
    clock = Clock()
    fake = Fake(clock)
    assert runner(c, fake, clock, sync=False).run() == 0
    assert not fake.s3()


def test_resume_skips_stages_already_ok(tmp_path):
    c = load(tmp_path, [shell("a"), shell("b")])
    clock = Clock()
    fake = Fake(clock, rcs=[0, 1])
    assert runner(c, fake, clock).run() == 1
    fake2 = Fake(clock)
    assert runner(c, fake2, clock, resume=True).run() == 0
    assert len(fake2.steps()) == 1


# ---------------------------------------------------------------------------- completion file


def test_completion_file_on_success_and_on_a_crash(tmp_path):
    c = load(tmp_path, [shell("a"), shell("b")])
    clock = Clock()
    assert runner(c, Fake(clock), clock).run() == 0
    done = json.loads((tmp_path / "done.json").read_text())
    assert done == {**done, "campaign": "t", "rc": 0, "stages": {"a": "ok", "b": "ok"}}
    (tmp_path / "done.json").unlink()

    def boom(argv, env):
        raise RuntimeError("executor bug")

    with pytest.raises(RuntimeError):
        runner(c, boom, clock).run()
    assert json.loads((tmp_path / "done.json").read_text())["rc"] == 1


def test_completion_file_after_a_signal(tmp_path):
    c = load(tmp_path, [shell("a"), shell("b")])
    clock = Clock()

    def hook(inner, env):
        raise campaign.Interrupted(15)

    r = runner(c, Fake(clock, hook=hook), clock)
    assert r.run() == 143
    done = json.loads((tmp_path / "done.json").read_text())
    assert done["rc"] == 143 and done["stages"] == {"a": "interrupted"}


def _run_sh(tmp_path, *args, env=None):
    e = {**os.environ, **(env or {})}
    return subprocess.run(
        ["bash", str(RUN_SH), *args], capture_output=True, text=True, env=e, timeout=120
    )


def test_run_sh_writes_the_completion_file_when_the_clone_fails(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "git").write_text("#!/bin/sh\nexit 1\n")
    (bin_ / "git").chmod(0o755)
    done = tmp_path / "done.json"
    p = _run_sh(tmp_path, "--block", "example-trn2-block", "--harness-sha", "deadbeef",
                "--fork-ref", "x", "--work", str(tmp_path / "w"), "--completion-file", str(done),
                env={"PATH": f"{bin_}:{os.environ['PATH']}"})  # fmt: skip
    assert p.returncode != 0
    doc = json.loads(done.read_text())
    assert doc["rc"] != 0 and doc["stage"] == "run.sh"


def test_run_sh_rejects_bad_arguments_but_still_completes(tmp_path):
    done = tmp_path / "done.json"
    p = _run_sh(tmp_path, "--work", str(tmp_path / "w"), "--completion-file", str(done))
    assert p.returncode == 2 and json.loads(done.read_text())["rc"] == 2


@needs_timeout
def test_run_sh_runs_a_campaign_end_to_end(tmp_path):
    block = tmp_path / "tiny.yaml"
    block.write_text(yaml.safe_dump({
        "campaign": "tiny", "deadline": "${SP_DEADLINE}",
        "stages": [{"name": "hello", "kind": "shell", "budget_s": 60, "timeout_s": 60,
                    "run": "echo hello > {out}/hello.txt"}],
    }))  # fmt: skip
    done = tmp_path / "done.json"
    w = tmp_path / "w"
    p = _run_sh(tmp_path, "--block", str(block), "--harness-dir", str(ROOT.parents[1]),
                "--python", sys.executable, "--work", str(w), "--completion-file", str(done),
                "--no-sync", "--deadline", "+3h")  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr
    assert (w / "results" / "tiny" / "hello" / "hello.txt").read_text() == "hello\n"
    doc = json.loads(done.read_text())
    assert doc["rc"] == 0 and doc["stages"] == {"hello": "ok"}


def test_run_sh_dry_run_changes_nothing(tmp_path):
    p = _run_sh(tmp_path, "--block", "example-g7e", "--harness-dir", str(ROOT.parents[1]),
                "--platform", "gpu", "--python", sys.executable, "--work", str(tmp_path / "w"),
                "--completion-file", str(tmp_path / "d"), "--dry-run")  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr
    assert "would run:" in p.stdout and "drift_check" in p.stdout
    assert not (tmp_path / "w").exists() and not (tmp_path / "d").exists()


def _exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


DEVICELESS = not any(Path("/dev").glob("neuron*"))
COMPILE_ONLY_BASE = {
    "TORCH_NEURONX_COMPILE_ONLY": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NEURON_RT_FAKE_INSTANCE_TYPE": "trn2.48xlarge", "NEURON_LOGICAL_NC_CONFIG": "2",
    "NKI_ENABLE_TRACE_CACHE": "0",
}  # fmt: skip


@needs_timeout
def test_run_sh_puts_the_venv_bin_on_path_and_compile_only_env_on_every_step(tmp_path):
    """#134 window 10: neuronx-cc was not on PATH, and only setup had the compile-only env."""
    w = tmp_path / "w"
    _exe(w / "venv" / "bin" / "python", f'exec {shlex.quote(sys.executable)} "$@"\n')
    _exe(w / "venv" / "bin" / "neuronx-cc", "echo fake neuronx-cc\n")
    (w / "state").mkdir(parents=True)
    (w / "state" / "setup.ok").write_text("neuron 1 x\n")  # the private venv is set up
    _exe(tmp_path / "bin" / "git", "exit 0\n")  # the fork is checked out
    block = tmp_path / "cc.yaml"
    block.write_text(yaml.safe_dump({
        "campaign": "cc", "deadline": "${SP_DEADLINE}",
        "stages": [{"name": "cc", "kind": "shell", "budget_s": 60, "timeout_s": 60,
                    "run": "neuronx-cc > {out}/cc.txt && env > {out}/env.txt"}],
    }))  # fmt: skip
    done = tmp_path / "done.json"
    p = _run_sh(tmp_path, "--block", str(block), "--harness-dir", str(ROOT.parents[1]),
                "--fork-ref", "x", "--private-venv", "--work", str(w), "--completion-file",
                str(done), "--no-sync", "--deadline", campaign.iso(time.time() + 3 * 3600),
                "--keep-on-fail",
                env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr
    out = w / "results" / "cc" / "cc"
    assert (out / "cc.txt").read_text() == "fake neuronx-cc\n"
    lines = (out / "env.txt").read_text().splitlines()
    env = dict(x.split("=", 1) for x in lines if "=" in x)
    assert env["PATH"].startswith(f"{w / 'venv' / 'bin'}:")
    if DEVICELESS:
        assert {k: env.get(k) for k in COMPILE_ONLY_BASE} == COMPILE_ONLY_BASE
    # --keep-on-fail changes nothing when the run is ok
    assert json.loads(done.read_text())["rc"] == 0
    assert not Path(f"{done}.failed").exists()


def test_stage_env_never_sets_path():
    """Steps inherit run.sh's PATH (the venv's bin) through execute()'s os.environ."""
    for b in BLOCKS.glob("*.yaml"):
        c = campaign.load(b, {"deadline": DEADLINE})
        assert not any("PATH" in campaign.stage_env(c, st) for st in c.stages), b.name


def test_compile_only_env_survives_an_unreadable_checkout_path(monkeypatch):
    """CI 12-22: the runner's /home/ubuntu is untraversable, so exists() raised PermissionError."""
    b = next(iter(sorted(BLOCKS.glob("*.yaml"))))
    c = campaign.load(b, {"deadline": DEADLINE})

    def denied(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(campaign.Path, "exists", denied)
    for st in c.stages:
        env = campaign.compile_only_env(c, st)
        assert set(campaign.COMPILE_ONLY_ENV) <= set(env)


@pytest.mark.parametrize("how", ["flag", "env"])
def test_run_sh_keep_on_fail_writes_the_failed_file_instead(tmp_path, how):
    """#134 window 10: a setup failure wrote the completion file and spored killed the box."""
    done = tmp_path / "done.json"
    args = ["--work", str(tmp_path / "w"), "--completion-file", str(done)]
    if how == "flag":
        p = _run_sh(tmp_path, *args, "--keep-on-fail")
    else:
        p = _run_sh(tmp_path, *args, env={"SP_KEEP_ON_FAIL": "1"})
    assert p.returncode == 2  # no --block
    assert not done.exists()
    assert json.loads(Path(f"{done}.failed").read_text())["rc"] == 2
    assert "keep-on-fail" in p.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root can search any directory")
def test_run_sh_makes_the_work_dirs_ancestors_traversable(tmp_path):
    """#134: the DLAMI's own /home/ubuntu is 750, so another spawn user cannot reach {work}."""
    home = tmp_path / "home" / "ubuntu"
    home.mkdir(parents=True)
    home.chmod(0o600)  # not searchable by this user
    w = home / "agent-sp"
    log = tmp_path / "sudo.log"
    # sudo as root would act: no search permission needed; `chmod o+x` lets the spawn user in
    # (here the test user owns the directory, so it gets u+x too)
    sudo = f"""echo "$*" >> {shlex.quote(str(log))}
[ "$1" = -n ] && shift
[ "$1" = chmod ] && exec chmod u+x,o+x "$3"
d={shlex.quote(str(home))}; was=1; [ -x "$d" ] || {{ was=0; chmod u+x "$d"; }}
"$@"; rc=$?
[ $was = 1 ] || chmod u-x "$d"
exit $rc
"""
    _exe(tmp_path / "bin" / "sudo", sudo)
    env = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    try:
        for _ in range(2):  # the second run finds everything in place: no sudo
            p = _run_sh(tmp_path, "--work", str(w), "--completion-file",
                        str(tmp_path / "done.json"), env=env)  # fmt: skip
            assert p.returncode == 2, p.stdout + p.stderr  # no --block
            assert (w / "logs").is_dir()
    finally:
        home.chmod(0o755)
    assert log.read_text().splitlines() == [
        f"-n mkdir -p {w}", f"-n chown {os.getuid()}:{os.getgid()} {w}", f"-n chmod o+x {home}",
    ]  # fmt: skip


def _coord_block(tmp_path: Path, now: float) -> Path:
    block = tmp_path / "co.yaml"
    block.write_text(yaml.safe_dump({
        "campaign": "co", "deadline": campaign.iso(now + 3 * 3600),
        "coordinated": {"lane": "sp", "cpu_sets": {2: "0,6", 3: "1,7"}, "windows": [
            {"lock": "host", "start": campaign.iso(now - 3600), "end": campaign.iso(now + 3 * 3600)}]},
        "stages": [{"name": "hello", "kind": "shell", "budget_s": 60, "timeout_s": 60,
                    "run": "echo hello > {out}/hello.txt"}],
    }))  # fmt: skip
    return block


def _released(locks: Path) -> list[str]:
    lines = (locks / "CHIP_LOCK.md").read_text().splitlines()
    return [x.split(" ", 1)[1] for x in lines if x.endswith("released)")]


RELEASED = ["sp core2: done (core 2 released)", "sp core3: done (core 3 released)"]


def test_run_sh_releases_the_cores_when_it_fails_before_the_campaign(tmp_path):
    """#134 window 10: the coordinator's lanes wait for the release lines; a failed run owes them too."""
    locks = tmp_path / "locks"
    locks.mkdir()
    w = tmp_path / "w"
    # run.sh records the lines with the system python3, which needs PyYAML: use this one's
    _exe(tmp_path / "bin" / "python3", f'exec {shlex.quote(sys.executable)} "$@"\n')
    p = _run_sh(tmp_path, "--mode", "coordinated", "--block", str(_coord_block(tmp_path, time.time())),
                "--harness-dir", str(ROOT.parents[1]), "--python", str(tmp_path / "none" / "python"),
                "--work", str(w), "--lock-dir", str(locks), "--completion-file", str(tmp_path / "d"),
                env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})  # fmt: skip
    assert p.returncode != 0 and "no pyyaml" in p.stdout
    assert _released(locks) == RELEASED
    assert not (w / campaign.RELEASE_PENDING).exists()


@needs_timeout
def test_run_sh_coordinated_releases_the_cores_once(tmp_path):
    """The runner writes the release lines and clears run.sh's copy: no second set at exit."""
    locks = tmp_path / "locks"
    locks.mkdir()
    w = tmp_path / "w"
    _exe(tmp_path / "bin" / "python3", f'exec {shlex.quote(sys.executable)} "$@"\n')
    p = _run_sh(tmp_path, "--mode", "coordinated", "--block", str(_coord_block(tmp_path, time.time())),
                "--harness-dir", str(ROOT.parents[1]), "--python", sys.executable, "--work", str(w),
                "--lock-dir", str(locks), "--completion-file", str(tmp_path / "d"), "--no-sync",
                env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr
    assert (w / "results" / "co" / "hello" / "hello.txt").read_text() == "hello\n"
    assert _released(locks) == RELEASED
    assert not (w / campaign.RELEASE_PENDING).exists()


# ---------------------------------------------------------------------------- dry run, helpers


def test_dry_run_prints_the_schedule_and_runs_nothing(tmp_path, capsys):
    p = write_cfg(
        tmp_path, [shell("short", budget_s=3600), shell("huge", budget_s=13 * 3600)]
    )

    def never(argv, env):
        raise AssertionError("dry run executed something")

    rc = campaign.main(
        ["run", str(p), "--dry-run", "--start", "2030-01-01T00:00:00Z"], executor=never
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert re.search(r"short\s+shell\s+none\s+1\s+1:00:00", out)
    assert re.search(r"huge .* SKIP: deadline guard", out)
    assert "2030-01-01T01:00:00Z" in out and "1 stage(s) would be skipped" in out
    assert not (tmp_path / "work").exists() and not (tmp_path / "done.json").exists()


def test_run_requires_a_deadline_and_prefixes(tmp_path, capsys):
    p = write_cfg(tmp_path, [shell("a")], deadline=None, s3_prefix=None)
    assert campaign.main(["run", str(p)], executor=Fake()) == 2
    err = capsys.readouterr().err
    assert "a deadline" in err and "an S3 results prefix" in err


def test_compare_identical_and_userdata(tmp_path):
    for t, s in (("T1041", 8.0), ("T1037", 12.0)):
        d = tmp_path / "r" / t
        d.mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps({"status": "measured", "target_id": t, "model_s": s})
        )
    ok = campaign.compare(tmp_path / "r", {"T1041": 7.5, "T1037": 12.5}, 0.10)
    assert ok["within"]
    bad = campaign.compare(tmp_path / "r", {"T1041": 7.0, "T1094": 1.0}, 0.10)
    assert not bad["within"] and bad["targets"]["T1094"]["missing"]
    assert (
        campaign.main(
            ["compare", "--results", str(tmp_path / "r"), "--expect", "T1041=5"]
        )
        == 3
    )

    for root, txt in (("a", "same"), ("b", "same")):
        f = tmp_path / root / "x" / "T_model_0.cif"
        f.parent.mkdir(parents=True)
        f.write_text(txt)
    assert campaign.identical(tmp_path / "a", tmp_path / "b")["ok"]
    (tmp_path / "b" / "x" / "T_model_0.cif").write_text("other")
    res = campaign.identical(tmp_path / "a", tmp_path / "b")
    assert not res["ok"] and res["differ"] == ["x/T_model_0.cif"]
    assert not campaign.identical(tmp_path / "a", tmp_path / "missing")["ok"]


@pytest.mark.parametrize(
    "template",
    ["userdata.sh", "spawn/trn2-capacity-block.yaml", "spawn/x86-compile.yaml",
     "spawn/g7e.yaml", "spawn/iam-s3-prefix.json"],
)  # fmt: skip
def test_templates_render_completely(template, tmp_path, capsys):
    path = ROOT / "infra" / "campaign" / template
    tpl = path.read_text()
    body = "\n".join(ln.split("#", 1)[0] for ln in tpl.splitlines())
    names = sorted(set(campaign.PLACEHOLDER_TOKEN.findall(body)))
    assert names, "a template without placeholders"
    with pytest.raises(campaign.ConfigError, match="unset placeholders"):
        campaign.render(tpl, {names[0]: "x"} if len(names) > 1 else {})
    sets = [f"{n}=v-{n.lower()}" for n in names]
    assert campaign.main(["render", "--template", str(path), "--set", *sets]) == 0
    out = capsys.readouterr().out
    assert all(f"v-{n.lower()}" in out for n in names)
    if template.endswith(".yaml"):
        doc = yaml.safe_load(out)
        assert doc["on_complete"] == "terminate"
        assert doc["completion_file"] == "/var/tmp/sp-campaign.done"
        assert set(doc) <= LAGOTTO_KEYS, set(doc) - LAGOTTO_KEYS
    if template.endswith(".json"):
        pol = json.loads(out)
        res = [r for s in pol["Statement"] for r in _list(s["Resource"])]
        assert "arn:aws:s3:::v-bucket/v-prefix/*" in res and "arn:aws:s3:::*" not in res


def _list(x):
    return x if isinstance(x, list) else [x]


# lagotto's accepted spawn-config keys (lagotto README, spawn-config-keys block)
LAGOTTO_KEYS = {
    "name", "instance_type", "region", "ami", "spot", "ttl", "idle_timeout", "on_complete",
    "pre_stop", "pre_stop_timeout", "completion_file", "command", "user_data", "user_data_file",
    "iam_policy", "iam_role", "iam_policy_file", "iam_policy_document", "volume_size",
    "reservation_id", "capacity_block", "spot_max_price", "cost_limit", "key_name",
    "session_timeout", "tags",
}  # fmt: skip


def test_parse_time_forms():
    assert campaign.parse_time("2030-01-01T00:00Z") == T0
    assert campaign.parse_time("2030-01-01 00:00") == T0
    assert campaign.parse_time("+2h", now=T0) == T0 + 7200
    assert campaign.parse_time("+90m", now=T0) == T0 + 5400
    assert campaign.hms(3725) == "1:02:05"


# ---------------------------------------------------------------------------- launch.py fallback


def test_launch_py_appends_campaign_user_data(tmp_path):
    import importlib.util

    path = ROOT / "infra" / "launch.py"
    spec = importlib.util.spec_from_file_location("launch", path)
    launch = importlib.util.module_from_spec(spec)
    sys.modules["launch"] = launch
    spec.loader.exec_module(launch)
    ud = tmp_path / "ud.sh"
    ud.write_text("#!/bin/bash\necho campaign\n")
    text = launch.user_data(24, None, ud.read_text())
    lines = text.splitlines()
    assert lines[0] == "#!/bin/bash" and lines[1] == "shutdown -h +1440"
    assert lines[-1] == "echo campaign" and text.count("#!/bin/bash") == 1
    cfg = launch.load_hosts()
    argv = launch.plan(
        "trn2", cfg, ami="ami-1", reservation_id="cr-0abc", user_data_file=ud
    )
    assert "echo campaign" in argv[argv.index("--user-data") + 1]
    cfg["hosts"]["trn2"]["launcher"] = "spawn"
    argv = launch.plan(
        "trn2", cfg, ami="ami-1", reservation_id="cr-0abc", user_data_file=ud
    )
    assert argv[argv.index("--user-data-file") + 1] == str(ud)


def test_bootstrap_msa_check(tmp_path):
    c = load(tmp_path, [{"name": "b", "kind": "bootstrap", "budget_s": 60}])
    (step,) = [s for s in campaign.build_steps(c, c.stages[0]) if s.tag == "check_msas"]
    msas = tmp_path / "work" / "msas"
    msas.mkdir(parents=True)
    p = subprocess.run(step.argv, capture_output=True, text=True)
    assert p.returncode == 1 and "MSAs missing:" in p.stdout
    ids = {ch["msa_id"] for t in json.loads(c.targets_json.read_text())["targets"]
           for ch in t["chains"] if ch["entity"] == "protein"}  # fmt: skip
    for i in ids:
        (msas / f"{i}.a3m").write_text(">q\nA\n")
    p = subprocess.run(step.argv, capture_output=True, text=True)
    assert p.returncode == 0 and "MSAs ok" in p.stdout


# ---------------------------------------------------------------------------- Boltz weights


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


GOOD = {"boltz2_conf.ckpt": b"conf-weights", "mols.tar": b"mols"}
MANIFEST = {
    "boltz2_conf.ckpt": {"bytes": 12, "sha256": _sha(GOOD["boltz2_conf.ckpt"])},
    "mols.tar": {"bytes": 4},
}


class Download:
    """Fake download_boltz2: writes each missing file (it keeps files that exist), from `rounds`."""

    def __init__(self, *rounds: dict[str, bytes]) -> None:
        self.rounds = list(rounds) or [GOOD]
        self.calls = 0
        self.wrote: list[str] = []

    def __call__(self, cache: Path) -> None:
        data = self.rounds[min(self.calls, len(self.rounds) - 1)]
        self.calls += 1
        for name, body in data.items():
            if not (cache / name).exists():
                (cache / name).write_bytes(body)
                self.wrote.append(name)


def _fetch(cache: Path, download: Download, **kw) -> int:
    return campaign.fetch_weights(
        cache, manifest=MANIFEST, download=download, say=lambda _: None, **kw
    )


def test_pinned_boltz_weights():
    from harness import pins

    conf = pins.BOLTZ_WEIGHTS["boltz2_conf.ckpt"]
    assert conf["bytes"] == 2286561469 and conf["sha256"].startswith("090e82ac")
    assert pins.BOLTZ_WEIGHTS["boltz2_aff.ckpt"] == {"bytes": 2062139170}
    assert pins.BOLTZ_WEIGHTS["mols.tar"] == {"bytes": 1855662080}


def test_weights_truncated_by_a_killed_attempt_are_downloaded_again(tmp_path):
    """#134 (2026-12-07): the retry kept a 1.30 of 2.29 GB boltz2_conf.ckpt and bootstrap passed."""
    cache = tmp_path / "boltz-cache"
    cache.mkdir()
    (cache / "boltz2_conf.ckpt").write_bytes(b"conf-")  # partial
    (cache / "mols.tar").write_bytes(GOOD["mols.tar"])
    (cache / "mols").mkdir()  # extracted from the good tar: kept
    dl = Download()
    assert _fetch(cache, dl) == 0
    assert dl.calls == 1 and dl.wrote == ["boltz2_conf.ckpt"]
    assert (cache / "boltz2_conf.ckpt").read_bytes() == GOOD["boltz2_conf.ckpt"]
    assert (cache / "mols").is_dir()


def test_weights_mismatch_is_deleted_and_downloaded_once_more_then_fails(tmp_path):
    cache = tmp_path / "c"
    # the right size, the wrong sha256
    same_size = {**GOOD, "boltz2_conf.ckpt": b"CONF-WEIGHTS"}
    dl = Download(same_size, GOOD)
    assert _fetch(cache, dl) == 0 and dl.calls == 2
    dl = Download({**GOOD, "mols.tar": b"mo"})  # always truncated
    shutil.rmtree(cache)
    assert _fetch(cache, dl) == 1 and dl.calls == 2
    assert not (cache / "mols.tar").exists()  # no bad file left for the stage's retry

    def boom(_cache):
        raise OSError("connection reset")

    rc = campaign.fetch_weights(
        tmp_path / "d", manifest=MANIFEST, download=boom, say=lambda _: None
    )
    assert rc == 1


def test_weights_from_s3_first_checked_against_sha256sums(tmp_path):
    cache = tmp_path / "boltz-cache"
    bucket = {**GOOD, "mols.tar": b"MOLS"}  # the bucket's mols.tar is corrupt
    sums = "".join(f"{_sha(GOOD[n])}  {n}\n" for n in GOOD)
    sums += f"{'0' * 64}  ../outside\n"
    argvs = []

    def sync(argv):
        argvs.append(argv)
        for name, body in bucket.items():
            (cache / name).write_bytes(body)
        (cache / "mols").mkdir()
        (cache / "SHA256SUMS").write_text(sums)
        return 0

    (tmp_path / "outside").write_text("not ours")
    dl = Download()
    rc = _fetch(cache, dl, prefix="s3://b/sp/boltz-cache/", region="r-1", run=sync)
    assert rc == 0
    assert argvs == [["aws", "s3", "sync", "s3://b/sp/boltz-cache/", f"{cache}/",
                      "--only-show-errors", "--region", "r-1"]]  # fmt: skip
    # only the file SHA256SUMS rejected comes from Hugging Face
    assert dl.wrote == ["mols.tar"]
    assert (cache / "mols.tar").read_bytes() == GOOD["mols.tar"]
    # mols/ was extracted from the bad tar: gone, so download_boltz2 extracts it again
    assert not (cache / "mols").exists()
    assert (tmp_path / "outside").exists()


def test_weights_fall_back_to_hugging_face_when_the_sync_fails(tmp_path):
    dl = Download()
    assert _fetch(tmp_path / "c", dl, prefix="s3://b/x", run=lambda argv: 1) == 0
    assert sorted(dl.wrote) == sorted(GOOD)


def test_bootstrap_weights_step_and_the_cli(tmp_path, monkeypatch):
    c = load(tmp_path, [{"name": "b", "kind": "bootstrap", "budget_s": 60}],
             weights_prefix="s3://bucket/sp/boltz-cache/", region="r-1")  # fmt: skip
    assert c.weights_prefix == "s3://bucket/sp/boltz-cache"
    (step,) = [s for s in campaign.build_steps(c, c.stages[0]) if s.tag == "weights"]
    assert step.argv[-7:] == ["-m", "harness.campaign", "weights", "--prefix",
                              "s3://bucket/sp/boltz-cache", "--region", "r-1"]  # fmt: skip
    c = load(tmp_path, [{"name": "b", "kind": "bootstrap", "budget_s": 60}])
    (step,) = [s for s in campaign.build_steps(c, c.stages[0]) if s.tag == "weights"]
    assert step.argv[-3:] == ["-m", "harness.campaign", "weights"]
    env = campaign.stage_env(c, c.stages[0])
    assert env["BOLTZ_CACHE"] == str(tmp_path / "work" / "boltz-cache")
    with pytest.raises(campaign.ConfigError, match="weights_prefix: must be an s3://"):
        load(tmp_path, [shell("a")], weights_prefix="bucket/boltz-cache")

    from harness import pins

    monkeypatch.setattr(pins, "BOLTZ_WEIGHTS", MANIFEST)
    dl = Download()
    monkeypatch.setattr(campaign, "_boltz_download", dl)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "bc"))
    assert campaign.main(["weights"]) == 0 and dl.calls == 1
    conf = tmp_path / "bc" / "boltz2_conf.ckpt"
    assert conf.read_bytes() == GOOD["boltz2_conf.ckpt"]
    monkeypatch.delenv("BOLTZ_CACHE")
    assert campaign.main(["weights"]) == 2


# ---------------------------------------------------------------------------- core release


def test_coordinated_campaign_releases_its_cores_once_whatever_the_outcome(tmp_path):
    """#134 window 10: without `sp core<N>: done (core <N> released)` core 2 sat idle 50 min."""
    pending = tmp_path / "work" / campaign.RELEASE_PENDING
    for rcs, want in (([0], 0), ([1], 1)):
        c = _coord(tmp_path, [shell("a")], lane="spx")
        (tmp_path / "locks" / "CHIP_LOCK.md").unlink(missing_ok=True)
        clock = Clock()
        seen: list[str] = []

        def hook(inner, env, seen=seen):
            seen.append(pending.read_text())

        r = runner(c, Fake(clock, rcs=rcs, hook=hook), clock)
        assert r.run() == want
        spx = [x.replace("sp ", "spx ") for x in RELEASED]
        assert seen == ["".join(x + "\n" for x in spx)]
        assert _released(tmp_path / "locks") == spx
        assert not pending.exists()  # run.sh's finish trap has nothing left to write
        r._release_cores()
        assert len(_released(tmp_path / "locks")) == 2

    def stop(inner, env):
        raise campaign.Interrupted(15)

    (tmp_path / "locks" / "CHIP_LOCK.md").unlink()
    c = _coord(tmp_path, [shell("a")])
    clock = Clock()
    assert runner(c, Fake(clock, hook=stop), clock).run() == 143
    assert _released(tmp_path / "locks") == RELEASED


def test_exclusive_campaign_writes_no_release_lines(tmp_path):
    c = load(tmp_path, [shell("a")], coordinated={"cpu_sets": {2: "0,6"}})
    clock = Clock()
    assert runner(c, Fake(clock), clock).run() == 0
    assert not (tmp_path / "work" / campaign.RELEASE_PENDING).exists()


def test_cores_command_records_the_release_lines(tmp_path):
    out = tmp_path / "state" / "core-release.pending"

    def cores(block: Path) -> int:
        return campaign.main(["cores", str(block), "--out", str(out)])

    assert cores(BLOCKS / "example-trn2-block.yaml") == 0
    assert out.read_text().splitlines() == RELEASED
    # not a valid campaign: only the coordinated section counts
    bad = tmp_path / "bad.yaml"
    bad.write_text("campaign: x\nstages: nope\ncoordinated: {cpu_sets: {2: '0'}}\n")
    assert cores(bad) == 0
    assert out.read_text() == "sp core2: done (core 2 released)\n"
    assert cores(tmp_path / "missing.yaml") == 2


@needs_timeout
def test_sigterm_stops_the_campaign_and_still_completes(tmp_path):
    pidfile = tmp_path / "sleep.pid"
    cmd = f"sleep 120 & echo $! > {shlex.quote(str(pidfile))}; wait"
    p = write_cfg(tmp_path, [shell("long", cmd, timeout_s=600), shell("never")])
    proc = subprocess.Popen(
        [sys.executable, "-m", "harness.campaign", "run", str(p), "--no-sync"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    end = time.monotonic() + 30
    while not (pidfile.exists() and pidfile.read_text().strip()):
        assert time.monotonic() < end, "the step never started"
        time.sleep(0.1)
    proc.terminate()
    assert proc.wait(timeout=60) == 143
    done = json.loads((tmp_path / "done.json").read_text())
    assert done["rc"] == 143 and done["stages"] == {"long": "interrupted"}
    pid = int(pidfile.read_text())
    end = time.monotonic() + 10
    while time.monotonic() < end:
        st = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        )
        if not st.stdout.strip() or st.stdout.strip().startswith("Z"):
            break
        time.sleep(0.1)
    else:
        pytest.fail("the step's grandchild outlived the campaign")


PREAMBLE = """
INSTANCE = _instance_type()
if INSTANCE.startswith("trn2"):
    if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") == "2":
        os.environ.setdefault("BOLTZ_NEURON_ATOM_GRAPH_BREAK", "1")
        os.environ.setdefault("BOLTZ_NEURON_TRI_ATTN", "k24")
        os.environ.setdefault("BOLTZ_FIX_MAX_PARALLEL_SAMPLES", "1")
        if os.environ["BOLTZ_FIX_MAX_PARALLEL_SAMPLES"] == "1":
            os.environ.setdefault("BOLTZ_NEURON_AUTO_MPS", "1")
    elif os.environ.get("BOLTZ_NEURON_LNC1_KERNELS", "0") == "1":
        os.environ.setdefault("BOLTZ_NEURON_TRIMUL", "split")

import torch
os.environ.setdefault("NOT_TRN2_BLOCK", "1")
"""


def test_port_trn2_defaults_parsed_from_the_preamble(tmp_path):
    p = tmp_path / "preamble.py"
    p.write_text(PREAMBLE)
    assert campaign.port_trn2_defaults(p, 2) == {
        "BOLTZ_NEURON_ATOM_GRAPH_BREAK": "1", "BOLTZ_NEURON_TRI_ATTN": "k24",
        "BOLTZ_FIX_MAX_PARALLEL_SAMPLES": "1", "BOLTZ_NEURON_AUTO_MPS": "1",
    }  # fmt: skip
    assert campaign.port_trn2_defaults(p, 1) == {}
    assert campaign.port_trn2_defaults(p, 1, lnc1_kernels=True) == {
        "BOLTZ_NEURON_TRIMUL": "split"
    }
    p.write_text("nothing here")
    with pytest.raises(ValueError):
        campaign.port_trn2_defaults(p, 2)


def test_off_box_compile_env_aot_off_and_trn2_defaults(tmp_path):
    """#134 (2026-12-01): off-box compiles need the AOTAutograd cache off and the port's trn2 defaults."""
    pre = tmp_path / "work" / "boltz-neuron" / "boltz_neuron" / "preamble.py"
    pre.parent.mkdir(parents=True)
    pre.write_text(PREAMBLE)
    c = load(tmp_path, [
        {"name": "off", "kind": "compile", "lnc": 2, "budget_s": 60, "targets": ["T1041"],
         "env": {"BOLTZ_NEURON_TRI_ATTN": "stock"}},
        {"name": "on", "kind": "compile", "lnc": 2, "budget_s": 60, "targets": ["T1041"], "on_device": True},
    ])  # fmt: skip
    off, on = (campaign.stage_env(c, st) for st in c.stages)
    for k, v in campaign.COMPILE_ONLY_ENV.items():
        assert off[k] == v
    assert (
        off["BOLTZ_NEURON_ATOM_GRAPH_BREAK"] == "1"
        and off["BOLTZ_NEURON_AUTO_MPS"] == "1"
    )
    assert off["BOLTZ_NEURON_TRI_ATTN"] == "stock"  # the stage's own env wins
    assert off["TORCH_NEURONX_NEFF_CACHE_DIR"].endswith("neff_lnc2")
    assert "TORCH_NEURONX_COMPILE_ONLY" not in on and "BOLTZ_NEURON_AOT_CACHE" not in on
