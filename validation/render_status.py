#!/usr/bin/env python3
"""Render captured validation artifacts into VALIDATED.md.

Reads every validation/results/*.json and produces a single human-readable status table at the
repo root (VALIDATED.md). This is the honest, machine-generated source of truth for "what has
actually been proven on hardware" -- it never asserts more than the artifacts support.

Run after a validation pass:
    python -m validation.render_status
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO_ROOT / "validation" / "results"
OUT = _REPO_ROOT / "VALIDATED.md"

from validation import registry  # noqa: E402
from validation.provenance import meets_thresholds  # noqa: E402


def _load_results() -> dict[str, list[dict]]:
    """Load all result artifacts, grouped by registry key (``registry.canonical_key``).

    An entry may have MORE than one artifact -- one per instance it was validated on (e.g.
    trn1.2xlarge and trn2.3xlarge), per seed, or per Neuron release. Each key maps to a list of its
    results, sorted by instance, Neuron version and seed so the rendered rows are stable. Artifacts
    from before #121 map onto today's keys.

    Artifact names don't carry the Neuron version, so each hardware run's artifacts are kept in their
    own subdirectory (``results/<run-id>/``; searched recursively) to keep every release's rows.
    """
    results: dict[str, list[dict]] = {}
    if RESULTS_DIR.is_dir():
        for path in sorted(RESULTS_DIR.rglob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            key = registry.canonical_key(data) or data.get("example", path.stem)
            results.setdefault(key, []).append(data)
    for rows in results.values():
        # Seed-sweep artifacts (``seed`` set) order numerically within their instance; artifacts
        # without the field (all pre-sweep ones) keep their previous order.
        rows.sort(
            key=lambda d: (
                d.get("instance_type") or "",
                _neuron_version(d),
                -1 if d.get("seed") is None else d["seed"],
            )
        )
    return results


def _neuron_version(d: dict) -> str:
    """The Neuron version an artifact recorded ("" if none).

    It is the ``neuron-ls`` version, i.e. the aws-neuronx-tools package (e.g. 2.34.29 in Neuron SDK
    2.34.0), stored under ``versions.neuron_sdk`` for historical reasons.
    """
    return (d.get("versions") or {}).get("neuron_sdk") or ""


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split(".") if p.isdigit())


def _latest_release(results: dict[str, list[dict]], examples) -> str:
    """The newest Neuron (tools) version among these entries' artifacts ("" if none recorded)."""
    seen = {_neuron_version(r) for ex in examples for r in results.get(ex.key, [])}
    seen.discard("")
    return max(seen, key=_version_key) if seen else ""


def _rows_for(results: dict[str, list[dict]], ex) -> list[dict]:
    """Artifacts for one registry entry."""
    return list(results.get(ex.key, []))


_TABLE_HEADER = (
    "| Example | Status | Instance | Neuron tools | torch-neuronx | Key metric | Wall clock | Commit | When |",
    "|---------|--------|----------|-----------|---------------|-----------|-----------|--------|------|",
)


def _group_rows(rows: list[dict]) -> list[list[dict]]:
    """Split one entry's artifacts into display groups, preserving their order.

    Every unseeded artifact is its own group (one row, exactly as before seed sweeps). Seeded
    artifacts (``seed`` set) on the same instance, Neuron version and code commit form a single
    group, placed where the first of them appears, so a sweep renders as one aggregated row per
    instance, release and commit (a 2.33 sweep and a 2.34 sweep stay separate rows, and so do sweeps
    of the same seeds before and after a config change).
    """
    groups: list[list[dict]] = []
    seeded: dict[tuple[str | None, str, str | None], list[dict]] = {}
    for r in rows:
        if r.get("seed") is None:
            groups.append([r])
            continue
        k = (r.get("instance_type"), _neuron_version(r), r.get("commit"))
        if k not in seeded:
            seeded[k] = []
            groups.append(seeded[k])
        seeded[k].append(r)
    return groups


def _joined(values: list[str | None]) -> str:
    """Distinct non-empty values in first-seen order, joined with ``/`` (``—`` if none)."""
    seen = list(dict.fromkeys(v for v in values if v))
    return "/".join(seen) or "—"


def _metric_vals(group: list[dict], mk: str) -> list[float]:
    """Values of metric ``mk`` across the artifacts in ``group`` that reported it."""
    return [
        float((r.get("metrics") or {})[mk])
        for r in group
        if mk in (r.get("metrics") or {})
    ]


def _required_seeds(ex) -> int:
    """Seeds a mean-gated group needs before its mean can count (at least one)."""
    return max(1, len(ex.default_seeds))


def _mean_gate(ex, group: list[dict]) -> tuple[str, int]:
    """Judge one display group under ``gate="mean"``: ``(verdict, n)``.

    ``verdict`` is ``"passed"`` iff every threshold metric was reported by at least
    ``len(ex.default_seeds)`` artifacts and its MEAN meets the threshold; ``"insufficient"`` if
    fewer seeds reported it (never a pass on too little evidence); else ``"failed"``. ``n`` is the
    smallest per-metric sample count (or the group size when there are no thresholds).
    """
    required = _required_seeds(ex)
    if not ex.thresholds:
        n = len(group)
        if n < required:
            return "insufficient", n
        ok = all(r.get("status") == "passed" for r in group)
        return ("passed" if ok else "failed"), n
    samples = {mk: _metric_vals(group, mk) for mk in ex.thresholds}
    n = min(len(v) for v in samples.values())
    if n < required:
        return "insufficient", n
    ok, _ = meets_thresholds(
        {mk: statistics.fmean(v) for mk, v in samples.items()}, ex.thresholds
    )
    return ("passed" if ok else "failed"), n


def _group_passed(ex, group: list[dict]) -> bool:
    """Whether one display group counts as validated under the example's gate."""
    if ex.gate == "mean":
        return _mean_gate(ex, group)[0] == "passed"
    return any(r.get("status") == "passed" for r in group)


def _sweep_row(ex, group: list[dict]) -> str:
    """One aggregated markdown row for a seed sweep (>1 seeded artifacts on one instance).

    The headline metric is ``name=mean±std (n=k)`` (sample std over the seeds that reported it),
    the wall clock is the mean, and the status is ✅ only if every seed passed. For a
    ``gate="mean"`` example every group renders here (even a single run) and the status is the mean
    gate's verdict instead, labelled ``(mean)`` / ``insufficient seeds`` so the gate kind is visible.
    """
    n = len(group)
    mean_gate = ex.gate == "mean"
    if mean_gate:
        verdict, n_seeds = _mean_gate(ex, group)
        icon = {
            "passed": "✅ passed (mean)",
            "failed": "❌ failed (mean)",
        }.get(verdict, f"⚠️ insufficient seeds ({n_seeds}/{_required_seeds(ex)})")
    else:
        n_failed = sum(1 for r in group if r.get("status") != "passed")
        icon = "✅ passed" if not n_failed else f"❌ failed ({n_failed}/{n} seeds)"
    metric_str = "—"
    if ex.thresholds:
        mk = next(iter(ex.thresholds))
        vals = _metric_vals(group, mk)
        gate_note = ", gate: mean" if mean_gate else ""
        if vals and mean_gate and len(vals) == 1:
            metric_str = f"{mk}={vals[0]:.4f} (n=1{gate_note})"
        elif vals:
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            metric_str = f"{mk}={statistics.fmean(vals):.4f}±{std:.4f} (n={len(vals)}{gate_note})"
    walls = [r["wall_clock_s"] for r in group if r.get("wall_clock_s") is not None]
    wall = f"{round(statistics.fmean(walls), 2)}s" if walls else "—"
    versions = [r.get("versions") or {} for r in group]
    when = max((r.get("timestamp") or "")[:10] for r in group) or "—"
    return (
        f"| `{ex.key}` | {icon} | {group[0].get('instance_type') or '—'} | "
        f"{_joined([v.get('neuron_sdk') for v in versions])} | "
        f"{_joined([v.get('torch_neuronx') for v in versions])} | "
        f"{metric_str} | {wall} | {_joined([r.get('commit') for r in group])} | {when} |"
    )


def _table_rows(ex, rows: list[dict]) -> list[str]:
    """One markdown row per artifact (per instance), or a single unvalidated row.

    A seed sweep (several seeded artifacts on one instance) collapses into one aggregated row
    (see ``_sweep_row``); unseeded artifacts render one row each, unchanged.
    """
    if not rows:
        return [f"| `{ex.key}` | ⚠️ unvalidated | — | — | — | — | — | — | — |"]
    out = []
    for group in _group_rows(rows):
        if len(group) > 1 or ex.gate == "mean":
            out.append(_sweep_row(ex, group))
            continue
        r = group[0]
        icon = {
            "passed": "✅ passed",
            "failed": "❌ failed",
            "skipped": "⏭ skipped",
        }.get(r.get("status", ""), "? ")
        versions = r.get("versions") or {}
        metrics = r.get("metrics") or {}
        # Show the first declared threshold metric as the headline number.
        metric_str = "—"
        if ex.thresholds:
            mk = next(iter(ex.thresholds))
            if mk in metrics:
                metric_str = f"{mk}={metrics[mk]:.4f}"
        wall = r.get("wall_clock_s")
        out.append(
            f"| `{ex.key}` | {icon} | {r.get('instance_type') or '—'} | "
            f"{versions.get('neuron_sdk') or '—'} | {versions.get('torch_neuronx') or '—'} | "
            f"{metric_str} | {f'{wall}s' if wall is not None else '—'} | "
            f"{r.get('commit') or '—'} | {(r.get('timestamp') or '—')[:10]} |"
        )
    return out


def _passed_on_any(rows: list[dict], ex=None) -> bool:
    """True if the example passed on at least one instance (under its gate).

    ``gate="each"`` (or no ``ex``): any passing artifact counts (unchanged). ``gate="mean"``: some
    display group (a seed sweep on one instance) must pass the mean gate, so a run with fewer seeds
    than ``default_seeds`` never suffices.
    """
    if ex is None or ex.gate != "mean":
        return any(r.get("status") == "passed" for r in rows)
    return any(_group_passed(ex, g) for g in _group_rows(rows))


def render(clock: str | None = None) -> str:
    """Build the VALIDATED.md content from registry + result artifacts."""
    results = _load_results()
    lines: list[str] = []
    lines.append("# Hardware Validation Status")
    lines.append("")
    lines.append(
        "This file is **generated** by `validation/render_status.py` from the provenance artifacts "
        "in `validation/results/`. Do not edit by hand. Each row reflects a real run on real Neuron "
        "hardware (or marks the example as not-yet-validated)."
    )
    lines.append("")
    if clock:
        lines.append(f"_Last rendered: {clock}_")
        lines.append("")

    def coverage(examples) -> tuple[int, int, int]:
        """(passed, total, validated on >1 instance) for one set of entries."""
        passed = sum(1 for ex in examples if _passed_on_any(_rows_for(results, ex), ex))
        # Distinct instances, not artifacts: a seed sweep on one instance is not "more than one".
        multi = sum(
            1
            for ex in examples
            if len({r.get("instance_type") for r in _rows_for(results, ex)}) > 1
        )
        return passed, len(examples), multi

    passed, total, multi = coverage(registry.EXAMPLES)
    lines.append("## TorchNeuron (default path; Trn2/Trn3)")
    lines.append("")
    lines.append(
        "The tutorial's default path: AWS's native PyTorch backend (`torch-neuronx` 2.13+, "
        '`device="neuron"`; public beta as of Neuron SDK 2.34). These are the runs the coverage '
        "line counts."
    )
    lines.append("")
    cov = f"**Coverage: {passed}/{total} examples validated on hardware.**"
    if multi:
        cov += f" ({multi} validated on more than one instance — one row each below.)"
    lines.append(cov)
    latest = _latest_release(results, registry.EXAMPLES)
    if latest:
        on_latest = [
            ex
            for ex in registry.EXAMPLES
            if _passed_on_any(
                [r for r in _rows_for(results, ex) if _neuron_version(r) == latest], ex
            )
        ]
        failing = [ex.key for ex in registry.EXAMPLES if ex not in on_latest]
        line = f"On the latest Neuron release run (tools {latest}): {len(on_latest)}/{total} pass."
        if failing:
            line += f" Not passing there: {', '.join(f'`{k}`' for k in failing)}."
        lines.append("")
        lines.append(line)
    lines.append("")
    lines.extend(_TABLE_HEADER)
    for ex in registry.EXAMPLES:
        lines.extend(_table_rows(ex, _rows_for(results, ex)))

    extras = getattr(registry, "TORCHNEURON_EXTRAS", ())
    if extras:
        lines.append("")
        lines.append("### More TorchNeuron configurations")
        lines.append("")
        lines.append(
            "Other settings of the same examples (e.g. eager vs `torch.compile`, bf16 vs fp32), kept "
            "for comparison. Not counted in the coverage line."
        )
        lines.append("")
        lines.extend(_TABLE_HEADER)
        for ex in extras:
            lines.extend(_table_rows(ex, _rows_for(results, ex)))

    xla = getattr(registry, "XLA_EXAMPLES", ())
    if xla:
        x_passed, x_total, x_multi = coverage(xla)
        lines.append("")
        lines.append("## PyTorch/XLA (optional; the path on Trn1)")
        lines.append("")
        lines.append(
            'The same examples on the PyTorch/XLA path (`torch-neuronx` 2.9, `device="xla"`): '
            "the only path on Trn1, and the stack AWS's optimum-neuron libraries still need."
        )
        lines.append("")
        x_cov = (
            f"**XLA coverage: {x_passed}/{x_total} examples validated on hardware.**"
        )
        if x_multi:
            x_cov += f" ({x_multi} validated on more than one instance — one row each below.)"
        lines.append(x_cov)
        lines.append("")
        lines.extend(_TABLE_HEADER)
        for ex in xla:
            lines.extend(_table_rows(ex, _rows_for(results, ex)))

    # Multi-process (torchrun) examples — validated by manual launch, not the single-device
    # auto-harness, so they carry no results/*.json. Listed separately so the count above stays
    # honest about what the harness auto-verifies, while still recording their hardware runs.
    torchrun = getattr(registry, "TORCHRUN_EXAMPLES", ())
    if torchrun:
        lines.append("")
        lines.append(
            "## Multi-process examples (torchrun — validated by manual launch)"
        )
        lines.append("")
        lines.append(
            "These need one process per NeuronCore (`torchrun`), which the single-device auto-harness "
            "doesn't orchestrate, so they're validated by a manual launch and recorded here rather "
            "than in the auto-table above."
        )
        lines.append("")
        lines.append("| Example | Status | Instance | Observed | Notes |")
        lines.append("|---------|--------|----------|----------|-------|")
        for ex in torchrun:
            note = (ex.description or "").replace("|", "·")
            # Only claim "validated" when a real hardware observation has been recorded. A missing or
            # placeholder validated_note (e.g. "TODO-AFTER-HW") means the run hasn't happened yet —
            # render it as pending so the table never overstates what was verified.
            observed = (ex.validated_note or "").strip()
            pending = (not observed) or observed.upper().startswith("TODO")
            status = "⏳ pending hardware" if pending else "✅ validated (manual)"
            lines.append(
                f"| `{ex.key}` | {status} | "
                f"{', '.join(ex.instances) or '—'} | {observed or '—'} | {note} |"
            )

    lines.append("")
    lines.append("### Legend")
    lines.append(
        "- ✅ **passed** — ran on the listed instance and met its registry thresholds."
    )
    lines.append(
        "- ❌ **failed** — ran but missed a threshold or errored (see the artifact's `error`)."
    )
    lines.append(
        "- ⚠️ **unvalidated** — no provenance artifact yet; not proven on hardware."
    )
    lines.append(
        "- A full run that reports a different backend than its entry's (e.g. a silent CPU "
        "fallback) is recorded as ❌ failed."
    )
    if any(
        e.gate == "mean"
        for e in (
            *registry.EXAMPLES,
            *registry.TORCHNEURON_EXTRAS,
            *registry.XLA_EXAMPLES,
        )
    ):
        lines.append(
            "- **(mean)** / ⚠️ **insufficient seeds** — the example is gated on the mean of its "
            "metric over a multi-seed sweep (`gate: mean`); a run with fewer seeds than its "
            "registry `default_seeds` is not counted as validated."
        )
    lines.append("")
    lines.append(
        "- **Neuron tools** is the `neuron-ls` (aws-neuronx-tools) version the run recorded, not "
        "the SDK release number: 2.33.38 is from a Neuron 2.33 DLAMI, 2.34.29 ships in Neuron "
        "SDK 2.34.0."
    )
    lines.append("")
    lines.append(
        "Artifacts: `validation/results/**/*.json` (one subdirectory per hardware run) · "
        "Logs: `validation/logs/`"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write VALIDATED.md and report coverage."""
    import argparse

    p = argparse.ArgumentParser(
        description="Render VALIDATED.md from validation artifacts."
    )
    p.add_argument(
        "--clock", default=None, help="Fixed timestamp for deterministic output."
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any example is unvalidated.",
    )
    args = p.parse_args(argv)

    content = render(clock=args.clock)
    OUT.write_text(content)
    print(f"Wrote {OUT.relative_to(_REPO_ROOT)}")

    if args.check:
        results = _load_results()
        unvalidated = [
            e.key
            for e in registry.EXAMPLES
            if not _passed_on_any(_rows_for(results, e), e)
        ]
        if unvalidated:
            print(f"Unvalidated: {', '.join(unvalidated)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
