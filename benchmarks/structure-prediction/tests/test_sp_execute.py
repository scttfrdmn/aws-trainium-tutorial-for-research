# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""execute() runs each child in its own session and never leaves its process tree behind (#112)."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from harness import run

pytestmark = pytest.mark.skipif(
    not hasattr(os, "killpg"), reason="POSIX process groups"
)

# A child that starts a long-lived grandchild, records the grandchild's pid, then sleeps.
TREE = (
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "open(sys.argv[1], 'w').write(str(g.pid))\n"
    "time.sleep(120)\n"
)


def _wait_for(pred, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); treat it as dead
    try:
        st = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        )
        return bool(st.stdout.strip()) and not st.stdout.strip().startswith("Z")
    except OSError:
        return True


def test_child_runs_in_its_own_session():
    rc, out, _ = run.execute(
        [sys.executable, "-c", "import os; print(os.getsid(0))"], {}
    )
    assert rc == 0
    assert int(out.split()[0]) != os.getsid(0)


def test_kill_children_takes_the_grandchildren_too(tmp_path: Path):
    pidfile = tmp_path / "g.pid"
    res: dict = {}
    th = threading.Thread(
        target=lambda: res.update(
            r=run.execute([sys.executable, "-c", TREE, str(pidfile)], {})
        )
    )
    th.start()
    assert _wait_for(lambda: pidfile.exists() and pidfile.read_text().strip())
    gpid = int(pidfile.read_text())
    run.kill_children(grace_s=2)
    th.join(20)
    assert not th.is_alive()
    assert res["r"][0] != 0
    assert _wait_for(lambda: not _alive(gpid))
    assert not run._LIVE


def test_sigterm_to_the_harness_kills_the_whole_tree(tmp_path: Path):
    """What timeout(1) does: signal only the harness process."""
    pidfile = tmp_path / "g.pid"
    script = (
        "import signal, sys\n"
        "from harness import run\n"
        "signal.signal(signal.SIGTERM, run._on_signal)\n"
        f"run.execute([sys.executable, '-c', {TREE!r}, {str(pidfile)!r}], {{}})\n"
    )
    here = str(Path(run.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": here + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    h = subprocess.Popen([sys.executable, "-c", script], env=env)
    try:
        assert _wait_for(lambda: pidfile.exists() and pidfile.read_text().strip())
        gpid = int(pidfile.read_text())
        h.send_signal(signal.SIGTERM)
        assert h.wait(30) == 128 + signal.SIGTERM
        assert _wait_for(lambda: not _alive(gpid))
    finally:
        if h.poll() is None:
            h.kill()


def test_main_restores_signal_handlers():
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        run.main(["predict"])  # argparse error inside the handler scope
    assert signal.getsignal(signal.SIGTERM) is before
