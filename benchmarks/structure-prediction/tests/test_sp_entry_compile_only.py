# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""#134 (12-10 warm, SDK 2.34): compile-only runs drop Boltz's output writers.

The fused-fp32 step handed BoltzWriter a garbage atom mask after every graph had compiled; the
writer's ValueError made complete off-box compiles report `failed`. A stub Lightning keeps these
tests torch-free.
"""

import sys
import types

import pytest

from harness import entry


class _Recorder:
    def start(self, *_):
        pass

    def end(self):
        pass

    def write(self, *_):
        pass


def _writer_cls(name):
    cls = type(name, (), {})
    cls.__module__ = entry.WRITER_MODULE
    return cls


class _Other:
    """A non-writer callback (e.g. the port's or a user's) must survive."""


@pytest.fixture
def stub_pl(monkeypatch):
    seen = {}

    class Trainer:
        def __init__(self, *args, **kwargs):
            seen["callbacks"] = kwargs.get("callbacks")
            seen["kwargs"] = kwargs

    pl = types.ModuleType("pytorch_lightning")
    pl.Callback = type("Callback", (), {})
    pl.Trainer = Trainer
    monkeypatch.setitem(sys.modules, "pytorch_lightning", pl)
    return pl, seen


def _trainer_callbacks(pl, seen, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(entry.COMPILE_ONLY_FLAG, raising=False)
    else:
        monkeypatch.setenv(entry.COMPILE_ONLY_FLAG, flag)
    entry.install(_Recorder(), fp32_cpu=False)
    writer, affinity, other = (
        _writer_cls("BoltzWriter")(),
        _writer_cls("BoltzAffinityWriter")(),
        _Other(),
    )
    pl.Trainer(callbacks=[writer, affinity, other], precision="bf16-mixed")
    return seen["callbacks"], (writer, affinity, other)


@pytest.mark.parametrize("flag", [None, "", "0"])
def test_writers_kept_outside_compile_only(stub_pl, monkeypatch, flag):
    pl, seen = stub_pl
    cbs, (writer, affinity, other) = _trainer_callbacks(pl, seen, monkeypatch, flag)
    assert cbs[1:] == [writer, affinity, other]
    assert type(cbs[0]).__name__ == "_Timing"  # still ahead of the writer


def test_compile_only_drops_writers_and_keeps_timing_and_others(
    stub_pl, monkeypatch, capsys
):
    pl, seen = stub_pl
    cbs, (_, _, other) = _trainer_callbacks(pl, seen, monkeypatch, "1")
    assert [type(c).__name__ for c in cbs] == ["_Timing", "_Other"] and cbs[1] is other
    assert seen["kwargs"]["precision"] == "bf16-mixed"  # nothing else changes
    assert "Boltz output writers skipped" in capsys.readouterr().out


def test_drop_writers_matches_on_the_defining_module():
    w = _writer_cls("BoltzWriter")()
    sub = type(
        "PortWriter", (_writer_cls("BoltzWriter"),), {}
    )()  # defined elsewhere: kept
    assert entry.drop_writers([w, sub, 3]) == [sub, 3]


def test_compile_only_flag(monkeypatch):
    for v, want in (
        (None, False),
        ("", False),
        ("0", False),
        ("1", True),
        (" 1 ", True),
    ):
        if v is None:
            monkeypatch.delenv(entry.COMPILE_ONLY_FLAG, raising=False)
        else:
            monkeypatch.setenv(entry.COMPILE_ONLY_FLAG, v)
        assert entry.compile_only() is want


def test_campaign_compile_env_sets_the_flag_entry_reads():
    from harness import campaign

    assert campaign.COMPILE_ONLY_ENV[entry.COMPILE_ONLY_FLAG] == "1"
