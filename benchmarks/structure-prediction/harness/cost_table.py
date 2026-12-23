# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""$/structure tables from result JSONs (Phase A task 5).

    python -m harness.cost_table --results RESULTS_ROOT --targets targets/targets.json \
        --msa-gpu msa_gpu_timing.json --msa-cpu msa_cpu_timing.json \
        --out results/phaseA.csv --markdown results/phaseA.md

Definitions (fixed with the schema; later phases append rows, never redefine columns):

* One row per target × platform × ds. A platform is (instance type, backend, LNC, workers).
  Rows need both seeds; a row with a missing seed is written with `ran=false` and no numbers
  (no single-seed numbers in any table).
* "Structure" = one prediction call for one target (the top-ranked model is what a user
  receives), at the row's ds.
* DL seconds per structure = mean over the two seeds of `model_s` (predict-loop time, excluding
  process start-up, weight load and output writing) divided by `workers`: N concurrent workers
  on one device each hold 1/N of it. Rows without `model_s` get no DL numbers.
* DL $/structure = DL seconds × instance $/h ÷ 3600, at on-demand and at spot, both read from
  the run manifests (prices fetched at run time; never hard-coded here).
* End-to-end adds the MSA term: MSA seconds for the target × the MSA host's $/h. On g7e the MSA
  runs on the same GPU (MMseqs2-GPU timing file); for trn2 it is MMseqs2-CPU on a separate
  r7a.48xlarge host (CPU timing file), billed at that host's prices.
* ceiling_tokens = the largest token count that ran on that platform at that ds (over every
  target including the ceiling complexes); repeated on each of the platform's rows.
* Mean rows (`target_id = __mean__`) average the CASP14 targets that ran, T1047s1 included
  (timing-only: no ground truth, but its DL time is valid and it keeps the set identical to
  Didi et al.'s).
* 1.1 columns: `variant` / `max_msa_seqs` label secondary rows (T1061 at --max_msa_seqs 2048;
  no mean row). Per-sample columns divide the per-structure ones by ds, comparable with the
  port's throughput tables. "DL warm" is the `dl_*` columns (excludes start-up; Didi's DL
  column). The end-to-end batch columns, on mean rows, bill what EC2 bills (instance boot,
  model load inside the directory run, MSA, compile-cache restore; `harness.stages`) amortised
  over the directory run's targets, the same way on every platform; start-up is never billed
  per structure. One-time setup stages are reported but billed only with --bill-setup.
* 1.3, the obtainable basis (the headline): what the capacity can actually be bought at. That
  is on-demand where the instance type offers it, else the Capacity Block effective rate
  (trn2.3xlarge has no on-demand and is rented only as Capacity Blocks). Spot is never the
  headline: spot capacity for these types is rarely (g7e) or never (trn2) there. On a
  Capacity-Block-only type the spot columns are left empty. A Capacity Block is paid upfront
  for the whole block, so its per-structure figure assumes full use; `comparison()` reports
  the utilisation above which a Capacity Block row stays cheaper than the reference
  (the cheapest obtainable GPU platform at the same ds, or --reference).
* 1.4, tuned rows (#138): a run with opt-in tuning flags set (`TUNING_FLAGS`: the port fork's
  features, or the harness's GPU hooks: the null-guidance skip and stock Boltz's torch.compile
  switches) is its own platform, labelled `tuned[...]`, with its own mean row and its own
  accuracy gate; it never merges with the as-published rows. The flags come from the run
  manifest's recorded environment (plus the result's run env); `port_rev` is the boltz-neuron
  commit of neuron rows. A label only names the port commit when one platform ran on more than
  one. Untuned labels are unchanged. A flag the port itself defaults on (`PORT_DEFAULTS`,
  e.g. BOLTZ_NEURON_K62=1) tunes a row only at another value, so K62=0 is labelled.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from harness import gpu_tuning
from harness.schema import COST_COLUMNS, COST_SCHEMA

PHASE = "A"

# Opt-in tuning flags (#138): exact names, or prefixes (ending in "_"). The port's own settings
# that the harness keys or sets (BOLTZ_NEURON_ATOM_GRAPH_BREAK, BOLTZ_FIX_MAX_PARALLEL_SAMPLES,
# NEURON_RT_*, NEURON_CC_*, cache directories, profiling switches) are not tuning.
TUNING_FLAGS = (
    "BOLTZ_NEURON_CAST_ONCE",
    "BOLTZ_NEURON_SKIP_NULL_GUIDANCE",
    "BOLTZ_NEURON_FUSED_STEP",
    "BOLTZ_NEURON_TRIMUL_LAYOUT",
    "BOLTZ_NEURON_K24_",
    "BOLTZ_NEURON_TRIMUL_NKI",  # the fork's NKI trimul glue (#80) and its _MSA / _TAIL modes
    "BOLTZ_NEURON_TRIMUL_NKI_",
    "BOLTZ_NEURON_K62",  # upstream's packed triangle-attention core and its knobs
    "BOLTZ_NEURON_K62_",
    "BOLTZ_NEURON_TRANSITION_NKI",  # the fork's fused NKI pair transition (#80) and its knobs
    "BOLTZ_NEURON_TRANSITION_NKI_",
    "BOLTZ_FIX_SKIP_NULL_GUIDANCE",  # the harness's GPU hook (harness.null_guidance)
    "BOLTZ_FIX_COMPILE",  # stock Boltz's torch.compile switches (harness.gpu_tuning)
)
# Tuning flags the port sets itself (boltz_neuron.preamble's setdefault, or a module default):
# the as-published value is not tuning, any other value is, off values ("0") included.
PORT_DEFAULTS = {
    "BOLTZ_NEURON_K62": "1",
    "BOLTZ_NEURON_K62_MAX_N": "512",
    "BOLTZ_NEURON_K62_BIAS": "pe",
    "BOLTZ_NEURON_K62_PT": "dman",
    "BOLTZ_NEURON_K62_V3_MIN_N": "0",
    "BOLTZ_NEURON_TRIMUL_NKI_MSA": "stock",
    "BOLTZ_NEURON_TRIMUL_NKI_TAIL": "stock",
    "BOLTZ_NEURON_TRIMUL_NKI_RSTD": "act",
}
# A comma separates two flags only before a flag name: BOLTZ_FIX_COMPILE's value is a list.
_SPEC_SPLIT = re.compile(r"[\s;]+|,(?=\s*[A-Z][A-Z0-9_]*(?:=|[\s,;]|$))")
OFF_VALUES = ("", "0", "false", "no", "off")
PORT_REPO = "boltz-neuron"  # the --repo NAME whose commit is a neuron row's port_rev


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def is_tuning_flag(name: str) -> bool:
    """True for a name in TUNING_FLAGS, or under one of its prefixes."""
    return any(
        name == f or (f.endswith("_") and name.startswith(f)) for f in TUNING_FLAGS
    )


def _flag_value(name: str, value: str) -> str:
    """A tuning flag's value, canonical where the flag has a canonical form."""
    if name == gpu_tuning.FLAG:
        try:
            return gpu_tuning.canonical(value)
        except ValueError:
            return value
    return value


def _tunes(name: str, value: str) -> bool:
    """True when `value` of tuning flag `name` departs from the as-published port."""
    if name in PORT_DEFAULTS:
        return value.lower() != PORT_DEFAULTS[name]
    return value.lower() not in OFF_VALUES


def tuning_of(env: Mapping[str, Any], backend: str | None = None) -> str:
    """The tuning flags set in `env`, canonical: sorted "FLAG=value", space-separated.

    Off values (unset, "", 0, false, no, off) do not count, so "" is an untuned run; for a flag
    in PORT_DEFAULTS only its default does not count. The BOLTZ_NEURON_* flags are read by the
    port only, so they never tune a row of another backend.
    """
    out = []
    for k, v in env.items():
        val = str(v).strip()
        if not is_tuning_flag(k) or not _tunes(k, val):
            continue
        if backend not in (None, "neuron") and k.startswith("BOLTZ_NEURON_"):
            continue
        out.append(f"{k}={_flag_value(k, val)}")
    return " ".join(sorted(out))


def tuning_label(tuning: str) -> str:
    """Platform label suffix, e.g. " tuned[FUSED_STEP=fp32,SKIP_NULL_GUIDANCE]" ("" if untuned).

    The BOLTZ_NEURON_ / BOLTZ_FIX_ prefix is dropped and a value of 1 is implied.
    """
    names: list[str] = []
    for item in tuning.split():
        k, _, v = item.partition("=")
        short = k.removeprefix("BOLTZ_NEURON_").removeprefix("BOLTZ_FIX_")
        name = short if v == "1" else f"{short}={v}"
        if name not in names:
            names.append(name)
    return f" tuned[{','.join(names)}]" if names else ""


def _gate_tuning(g: Mapping[str, Any]) -> str:
    """The tuning a gate result covers: `tuning` (top level, or in `acc`), canonical.

    A list of "FLAG=value" (a bare FLAG means FLAG=1), a mapping, or a string separated by
    spaces, commas or semicolons (a comma inside a value, as in BOLTZ_FIX_COMPILE=structure,
    confidence, stays in the value). Absent = untuned. Unlike `tuning_of`, names are not
    filtered, so a gate naming something else never matches a row.
    """
    spec = g.get("tuning", (g.get("acc") or {}).get("tuning"))
    if not spec:
        return ""
    if isinstance(spec, Mapping):
        items = [f"{k}={v}" for k, v in spec.items()]
    else:
        text = spec if isinstance(spec, str) else " ".join(map(str, spec))
        items = [x for x in _SPEC_SPLIT.split(text) if x]
    out = []
    for item in items:
        k, eq, v = item.partition("=")
        k, v = k.strip(), (v.strip() if eq else "1")
        if _tunes(k, v):
            out.append(f"{k}={_flag_value(k, v)}")
    return " ".join(sorted(out))


def _manifest(result_path: Path, doc: dict[str, Any]) -> dict[str, Any]:
    """The run manifest (empty when there is none or it cannot be read)."""
    m = _manifest_path(result_path, doc)
    if m is None:
        return {}
    try:
        return _load(m)
    except (OSError, ValueError):
        return {}


def _run_env(result_path: Path, doc: dict[str, Any]) -> dict[str, Any]:
    """The environment the model process saw, as far as the run recorded it.

    The manifest's `env` (the harness's environment, which the children inherit, and the tuning
    flags the harness set), its `extra.run_env` (predict's overrides), then the result's `env`
    (the child's own overrides) on top.
    """
    m = _manifest(result_path, doc)
    env: dict[str, Any] = dict(m.get("env") or {})
    env.update((m.get("extra") or {}).get("run_env") or {})
    env.update(doc.get("env") or {})
    return env


def _port_rev(result_path: Path, doc: dict[str, Any]) -> str | None:
    """Short boltz-neuron commit of a neuron run (None for other backends or if unrecorded)."""
    if doc.get("backend") != "neuron":
        return None
    sha = (_manifest(result_path, doc).get("git_commits") or {}).get(PORT_REPO)
    return str(sha)[:7] if sha else None


def _cpu_layout(result_path: Path) -> str | None:
    """Return "spread" when a warmbatch group's worker CPU sets were uneven, else None.

    warmbatch records `cpu_layout` and `cpu_sets` in group.json one level above the per-target
    results. When the vCPUs divide evenly between the workers, spread and floor give the same
    sets, so only uneven spread groups are a different platform (#114).
    """
    g = result_path.parent.parent / "group.json"
    if not g.exists():
        return None
    d = _load(g)
    if d.get("cpu_layout") != "spread":
        return None
    sizes = set()
    for cs in d.get("cpu_sets") or []:
        lo, _, hi = str(cs).partition("-")
        sizes.add(int(hi or lo) - int(lo) + 1)
    return "spread" if len(sizes) > 1 else None


def _manifest_path(result_path: Path, doc: dict[str, Any]) -> Path | None:
    """The run manifest: the recorded path, else beside the result, else one level up.

    warmbatch writes one manifest per worker group, above the per-target results.
    """
    rec = Path(doc["manifest_path"]) if doc.get("manifest_path") else None
    for cand in (
        rec,
        result_path.parent / "manifest.json",
        result_path.parent.parent / "manifest.json",
    ):
        if cand is not None and cand.is_absolute() and cand.exists():
            return cand
    return None


def _captured_at(result_path: Path, doc: dict[str, Any]) -> str:
    """The run manifest's capture time (ISO 8601), or "" when there is no manifest."""
    m = _manifest_path(result_path, doc)
    if m is None:
        return ""
    try:
        return str(_load(m).get("captured_at") or "")
    except (OSError, ValueError):
        return ""


def latest_per_seed(
    docs: Sequence[tuple[Path, dict[str, Any]]],
) -> tuple[list[tuple[Path, dict[str, Any]]], int]:
    """One result per seed, and how many were superseded.

    A target re-run after a failure (a shard that ran out of memory, a group that hung and was
    re-run in smaller groups) leaves the earlier did-not-run/failed document beside the new one.
    Per seed, a measured document beats any other status; between documents of the same kind
    the most recent run wins (manifest capture time, else the result file's mtime).
    """
    by_seed: dict[Any, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for p, d in docs:
        by_seed[d["seed"]].append((p, d))
    kept = []
    for _, cands in sorted(by_seed.items(), key=lambda kv: str(kv[0])):
        kept.append(
            max(
                cands,
                key=lambda pd: (
                    pd[1]["status"] == "measured",
                    _captured_at(*pd),
                    pd[0].stat().st_mtime if pd[0].exists() else 0.0,
                ),
            )
        )
    return kept, len(docs) - len(kept)


def _price_info(
    result_path: Path, doc: dict[str, Any], fallback: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Instance, region, on-demand / spot / Capacity Block $/h and where they came from.

    The run manifest's prices come first. Where the manifest has none (the price lookup failed
    on the host), `fallback` (a `harness.prices fetch` document) fills them, and the row's
    price_source says so. Spot is the exception: a fallback spot that is a windowed median
    (sp-prices/1.1) replaces the manifest's single run-time reading, so every platform's spot
    rows share one basis.
    """
    info: dict[str, Any] = dict.fromkeys(
        ("inst", "region", "od", "spot", "cb", "source")
    )
    mpath = _manifest_path(result_path, doc)
    if mpath is None:
        return info
    m = _load(mpath)
    ident = m.get("instance") or {}
    prices = m.get("prices") or {}
    info.update(inst=ident.get("instance_type"), region=ident.get("region"))
    keys = (("od", "on_demand"), ("spot", "spot"), ("cb", "capacity_block"))
    for k, key in keys:
        info[k] = (prices.get(key) or {}).get("usd_per_hour")
    src = ["manifest"] if any(info[k] is not None for k, _ in keys) else []
    if fallback and info["inst"]:
        fb = (fallback.get("prices") or {}).get(
            f"{info['inst']}@{info['region']}"
        ) or {}
        used = False
        for k, key in keys:
            v = (fb.get(key) or {}).get("usd_per_hour")
            if info[k] is None and v is not None:
                info[k], used = v, True
        sp = fb.get("spot") or {}
        median = sp.get("window_days") and sp.get("usd_per_hour") is not None
        if median and info["spot"] != sp["usd_per_hour"]:
            info["spot"], used = sp["usd_per_hour"], True
        if used:
            src.append(
                f"prices.json fetched {str(fallback.get('fetched_at', ''))[:10]}"
                + (f" (spot: {sp['window_days']}-day median)" if median else "")
            )
    info["source"] = " + ".join(src) or None
    info["share"], info["share_note"] = instance_share(m)
    if info["share"] != 1.0:
        for k, _ in keys:  # $/h, so not _mul (that one is s x $/h -> $)
            if info[k] is not None:
                info[k] = info[k] * info["share"]
    return info


def instance_share(manifest: dict[str, Any]) -> tuple[float, str | None]:
    """The share of the instance a run is priced at, and a note when it is not all of it.

    A GPU run that could see only some of the instance's GPUs (CUDA_VISIBLE_DEVICES, recorded
    as accelerator.visible_devices) is priced at those GPUs' share: one row per GPU of a
    p5en.48xlarge is 1/8 of its price, as a p5.4xlarge (one H100) is priced on its own (#162).
    """
    acc = manifest.get("accelerator") or {}
    if acc.get("kind") != "gpu" or not acc.get("visible_devices"):
        return 1.0, None
    total = acc.get("device_count") or 0
    used = len([x for x in str(acc["visible_devices"]).split(",") if x.strip()])
    if not 0 < used < total:
        return 1.0, None
    vcpus = (manifest.get("host") or {}).get("vcpus")
    pinned = (manifest.get("host") or {}).get("cpu_affinity")
    note = f"priced at {used}/{total} of the instance ({used} of {total} GPUs"
    note += f", {pinned} of {vcpus} vCPUs)" if pinned and vcpus else ")"
    return used / total, note


def _prices(
    result_path: Path, doc: dict[str, Any], fallback: dict[str, Any] | None = None
) -> tuple[str | None, float | None, float | None]:
    i = _price_info(result_path, doc, fallback)
    return i["inst"], i["od"], i["spot"]


def _gate_for(
    gates: Sequence[dict[str, Any]],
    backend: str,
    lnc: Any,
    ds: Any,
    workers: int = 1,
    agb: int | None = None,
    mps: int | None = None,
    tuning: str = "",
    instance_type: str | None = None,
) -> dict[str, Any] | None:
    """The calibrated gate result whose accuracy-run filter is this platform (primary rows).

    A gate result may name the worker count its runs used (`workers`). Without one it covers
    every neuron worker count (one per LNC) but only single-process gpu rows, so shared-GPU rows
    are never labelled with a verdict measured on other runs. Non-default port settings must
    match exactly: a gate result names them as `atom_graph_break` / `max_parallel_samples`
    (absent = the port default), so a verdict never crosses configurations. So must the tuning
    flags: a gate result names them as `tuning` (absent = untuned; see `_gate_tuning`). A gate
    result naming an `instance_type` (top level, or in `acc`) covers that instance type only, so
    one GPU's verdict never labels another's rows; without one it covers every instance type.
    """
    for g in gates:
        acc = g.get("acc") or {}
        gi = g.get("instance_type", acc.get("instance_type"))
        if gi and gi != instance_type:
            continue
        if g.get("atom_graph_break") != agb or g.get("max_parallel_samples") != mps:
            continue
        if _gate_tuning(g) != tuning:
            continue
        gw = g.get("workers")
        if gw is not None and int(gw) != workers:
            continue
        if gw is None and backend == "gpu" and workers != 1:
            continue
        if (
            acc.get("backend") == backend
            and acc.get("diffusion_samples") == str(ds)
            and acc.get("lnc", "") == ("" if lnc is None else str(lnc))
            and not acc.get("variant")
        ):
            return g
    return None


def _gate_note(g: dict[str, Any] | None, tid: str | None) -> str | None:
    if g is None:
        return None
    if tid is None:  # the platform's mean row: the phase verdict
        verdict = f"{g.get('method')} {'PASS' if g.get('phase_pass') else 'FAIL'}"
        reasons = "; ".join(g.get("reasons") or [])
        return verdict + (f": {reasons[:240]}" if reasons else "")
    if tid in (g.get("incomplete") or []):
        return "incomplete"
    if tid in (g.get("cap_exceeded") or []):
        return "over per-target cap"
    if tid in (g.get("timing_only") or []):
        return None
    return "ok"


def _msa(path: Path | None) -> dict[str, Any]:
    return _load(path) if path and path.exists() else {}


def _mul(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a * b / 3600.0


def _add(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def build_rows(
    results_root: Path,
    targets: dict[str, Any],
    msa_gpu: dict[str, Any],
    msa_cpu: dict[str, Any],
    stages: Sequence[dict[str, Any]] = (),
    bill_setup: bool = False,
    prices: dict[str, Any] | None = None,
    gates: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """All cost rows (per target, then per-platform mean rows)."""
    by_id = {t["id"]: t for t in targets["targets"]}
    groups: dict[tuple[Any, ...], dict[str, list[tuple[Path, dict[str, Any]]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for res in sorted(results_root.rglob("result.json")):
        doc = _load(res)
        if (
            doc["backend"] == "cpu"
            or doc["status"] == "dry-run"
            or doc.get("accuracy_only")
        ):
            continue
        pi = _price_info(res, doc)
        inst = pi["inst"]
        key = (
            inst,
            doc["backend"],
            doc["lnc"],
            doc["workers"] or 1,
            doc["diffusion_samples"],
            doc.get("variant") or "",
            doc.get("atom_graph_break"),
            doc.get("max_parallel_samples"),
            _cpu_layout(res),
            _port_rev(res, doc),
            tuning_of(_run_env(res, doc), doc["backend"]),
            pi["share"],
        )
        groups[key][doc["target_id"]].append((res, doc))
    directories = [(p, _load(p)) for p in sorted(results_root.rglob("directory.json"))]
    labels = {key: _platform_label(*key) for key in groups}
    revs: dict[str, set[str | None]] = defaultdict(set)
    for key, label in labels.items():
        revs[label].add(key[9])

    rows: list[dict[str, Any]] = []
    for key, per_target in sorted(groups.items(), key=str):
        inst, backend, lnc, workers, ds, variant, agb, mps, _, port_rev, tuning, _ = key
        platform = labels[key]
        if len(revs[platform]) > 1:  # one platform on several port commits: name each
            platform += f" port={port_rev or 'unrecorded'}"
        ran_tokens = [
            d["tokens"]
            for docs in per_target.values()
            for _, d in docs
            if d["status"] == "measured" and d["tokens"]
        ]
        ceiling = max(ran_tokens) if ran_tokens else None
        on_gpu_host = backend in ("gpu", "openfold-trt")
        msa = msa_gpu if on_gpu_host else msa_cpu
        gate = (
            None
            if variant
            else _gate_for(gates, backend, lnc, ds, workers, agb, mps, tuning, inst)
        )
        plat_rows = []
        for tid, all_docs in sorted(per_target.items()):
            t = by_id.get(tid, {})
            docs, superseded = latest_per_seed(all_docs)
            seeds = sorted(d["seed"] for _, d in docs)
            measured = [(p, d) for p, d in docs if d["status"] == "measured"]
            row: dict[str, Any] = dict.fromkeys(COST_COLUMNS)
            row.update(
                schema=COST_SCHEMA,
                phase=PHASE,
                target_id=tid,
                tokens=t.get("tokens") or docs[0][1]["tokens"],
                platform=platform,
                instance_type=inst,
                backend=backend,
                lnc=lnc,
                workers=workers,
                diffusion_samples=ds,
                seeds=",".join(map(str, seeds)),
                ceiling_tokens=ceiling,
                msa_host=msa.get("host_instance_type"),
                variant=variant or None,
                max_msa_seqs=docs[0][1].get("max_msa_seqs"),
                timing_only=bool(t.get("timing_only")),
                accuracy_gate=_gate_note(gate, tid),
                port_rev=port_rev,
                tuning=tuning or None,
            )
            label = f"secondary ({variant}); " if variant else ""
            label += "no ground truth, timing only; " if t.get("timing_only") else ""
            if superseded:
                label += f"{superseded} superseded run(s) not used; "
            if sorted(d["seed"] for _, d in measured) != [0, 1]:
                status = sorted({d["status"] for _, d in docs})
                row.update(
                    ran=False,
                    note=label
                    + f"needs both seeds measured; got {status} for seeds {seeds}",
                )
                plat_rows.append(row)
                continue
            model = [d["model_s"] for _, d in measured]
            if any(m is None for m in model):
                row.update(
                    ran=True, note=label + "model_s missing; DL time not reported"
                )
                plat_rows.append(row)
                continue
            dl = statistics.mean(model) / workers
            pinfo = _price_info(*measured[0], prices)
            od, spot, cb = pinfo["od"], pinfo["spot"], pinfo["cb"]
            msa_s = (msa.get("per_target_s") or {}).get(tid)
            msa_od = od if on_gpu_host else msa.get("price_od_usd_per_h")
            msa_spot = spot if on_gpu_host else msa.get("price_spot_usd_per_h")
            row.update(
                ran=True,
                dl_s_per_structure=dl,
                msa_s=msa_s,
                price_od_usd_per_h=od,
                price_spot_usd_per_h=spot,
                msa_price_od_usd_per_h=msa_od,
                msa_price_spot_usd_per_h=msa_spot,
                dl_usd_per_structure_od=_mul(dl, od),
                dl_usd_per_structure_spot=_mul(dl, spot),
                e2e_usd_per_structure_od=_add(_mul(dl, od), _mul(msa_s, msa_od)),
                e2e_usd_per_structure_spot=_add(_mul(dl, spot), _mul(msa_s, msa_spot)),
                dl_s_per_sample=dl / ds,
                dl_usd_per_sample_od=_div(_mul(dl, od), ds),
                dl_usd_per_sample_spot=_div(_mul(dl, spot), ds),
                price_cb_usd_per_h=cb,
                dl_usd_per_structure_cb=_mul(dl, cb),
                dl_usd_per_sample_cb=_div(_mul(dl, cb), ds),
                price_source=pinfo["source"],
                price_share=pinfo["share"],
                note=(label + (pinfo["share_note"] or "")).rstrip("; "),
            )
            plat_rows.append(row)
        rows += plat_rows
        if not variant:  # secondary rows get no mean row
            mean = _mean_row(plat_rows, by_id, platform, ceiling)
            mean["accuracy_gate"] = _gate_note(gate, None)
            mean.update(
                _batch_columns(
                    directories,
                    stages,
                    msa_cpu,
                    inst,
                    backend,
                    lnc,
                    workers,
                    ds,
                    bill_setup,
                    prices,
                    agb,
                    mps,
                    tuning,
                )
            )
            rows.append(mean)
    return rows


def _platform_label(
    inst: str | None,
    backend: str,
    lnc: int | None,
    workers: int,
    ds: int,
    variant: str,
    agb: int | None,
    mps: int | None,
    cpus: str | None,
    port_rev: str | None,
    tuning: str,
    share: float = 1.0,
) -> str:
    """The platform label of a row group (without the port commit; see build_rows)."""
    platform = f"{inst} {backend}" + (
        f" LNC={lnc} x{workers}"
        if lnc
        else (f" x{workers} (shared GPU)" if workers > 1 else "")
    )
    # non-default port settings are part of the platform label (charter: baseline-model row)
    if agb is not None:
        platform += f" split={agb}"
    if mps is not None:
        platform += f" chunks<={mps}"
    if cpus is not None:
        platform += f" cpus={cpus}"
    if (
        share != 1.0
    ):  # one row per GPU (#162): a different platform from the whole instance
        platform += f" share={share:g}"
    return platform + tuning_label(tuning)


def _div(a: float | None, b: float) -> float | None:
    return None if a is None else a / b


def _stage_doc(
    stages: Sequence[dict[str, Any]], inst: str | None
) -> dict[str, Any] | None:
    for s in stages:
        if inst is not None and s.get("instance_type") == inst:
            return s
    return None


def _batch_columns(
    directories: Sequence[tuple[Path, dict[str, Any]]],
    stages: Sequence[dict[str, Any]],
    msa_cpu: dict[str, Any],
    inst: str | None,
    backend: str,
    lnc: int | None,
    workers: int,
    ds: int,
    bill_setup: bool,
    prices: dict[str, Any] | None = None,
    agb: int | None = None,
    mps: int | None = None,
    tuning: str = "",
) -> dict[str, Any]:
    """End-to-end batch: billed host time amortised over the directory run's targets.

    Accelerator host: its billed stages (boot, cache restore, database preload, MSA when the MSA
    runs on it) plus the directory run's group wall (mean over seeds 0 and 1). trn2 also pays the
    separate MSA host's billed stages at that host's prices. Start-up is never billed per
    structure: it only enters here, divided by the number of targets in the directory. A
    directory run counts only for the platform with its tuning flags.
    """
    from harness.stages import billed_seconds

    runs = []
    for p, d in directories:
        if (
            d.get("backend"),
            d.get("lnc"),
            d.get("workers"),
            d.get("diffusion_samples"),
            d.get("atom_graph_break"),
            d.get("max_parallel_samples"),
        ) != (
            backend,
            lnc,
            workers,
            ds,
            agb,
            mps,
        ) or d.get("status") != "measured":
            continue
        if tuning_of(_run_env(p, d), backend) != tuning:
            continue
        dinst, od, spot = _prices(p, d, prices)
        if dinst == inst:
            runs.append((d, od, spot))
    seeds = sorted(d["seed"] for d, _, _ in runs)
    missing = []
    if seeds != [0, 1]:
        missing.append(f"directory runs for seeds 0 and 1 (have {seeds})")
    host = _stage_doc(stages, inst)
    if host is None:
        missing.append(f"stages.json for {inst}")
    msa_host = None
    if backend == "neuron":
        msa_host = _stage_doc(stages, msa_cpu.get("host_instance_type"))
        if msa_host is None:
            missing.append(
                f"stages.json for the MSA host {msa_cpu.get('host_instance_type')}"
            )
    if missing:
        return {
            "batch_targets": None,
            "note": "batch column needs " + ", ".join(missing),
        }
    assert host is not None
    wall = statistics.mean(d["group_wall_s"] for d, _, _ in runs)
    n = runs[0][0]["n_targets"]
    od, spot = runs[0][1], runs[0][2]
    host_s, used = billed_seconds(host, bill_setup, lnc)
    billed = host_s + wall
    cost_od, cost_spot = _mul(billed, od), _mul(billed, spot)
    note = f"batch: {n} targets; billed stages {used} + directory run"
    if msa_host is not None:
        m_s, m_used = billed_seconds(msa_host, bill_setup)
        cost_od = _add(cost_od, _mul(m_s, msa_cpu.get("price_od_usd_per_h")))
        cost_spot = _add(cost_spot, _mul(m_s, msa_cpu.get("price_spot_usd_per_h")))
        note += f"; MSA host stages {m_used}"
    return {
        "batch_targets": n,
        "batch_billed_s": billed,
        "batch_e2e_usd_per_structure_od": _div(cost_od, n),
        "batch_e2e_usd_per_structure_spot": _div(cost_spot, n),
        "note": note,
    }


def _mean_row(
    plat_rows: list[dict[str, Any]],
    by_id: dict[str, Any],
    platform: str,
    ceiling: int | None,
) -> dict[str, Any]:
    # Timing and cost cover the whole Didi et al. set, T1047s1 (timing only) included.
    casp = [
        r
        for r in plat_rows
        if r["ran"] and by_id.get(r["target_id"], {}).get("set") == "casp14"
    ]
    first = plat_rows[0]
    mean: dict[str, Any] = dict.fromkeys(COST_COLUMNS)
    mean.update(
        {
            k: first[k]
            for k in (
                "schema",
                "phase",
                "platform",
                "instance_type",
                "backend",
                "lnc",
                "workers",
                "diffusion_samples",
                "msa_host",
                "port_rev",
                "tuning",
                "price_share",
            )
        }
    )
    mean.update(
        target_id="__mean__",
        seeds="0,1",
        ceiling_tokens=ceiling,
        ran=bool(casp),
        timing_only=False,
    )
    for col in (
        "dl_s_per_structure", "msa_s", "dl_usd_per_structure_od", "dl_usd_per_structure_spot",
        "e2e_usd_per_structure_od", "e2e_usd_per_structure_spot",
        "dl_s_per_sample", "dl_usd_per_sample_od", "dl_usd_per_sample_spot",
        "dl_usd_per_structure_cb", "dl_usd_per_sample_cb",
    ):  # fmt: skip
        vals = [r[col] for r in casp if r[col] is not None]
        mean[col] = statistics.mean(vals) if vals and len(vals) == len(casp) else None
    mean["note"] = f"mean over {len(casp)} CASP14 targets that ran"
    return mean


SPOT_COLUMNS = (
    "price_spot_usd_per_h",
    "dl_usd_per_structure_spot",
    "e2e_usd_per_structure_spot",
    "dl_usd_per_sample_spot",
    "batch_e2e_usd_per_structure_spot",
)
CB_ONLY_NOTE = "spot not obtainable: Capacity Blocks only"


def apply_obtainable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill the obtainable-basis columns; empty the spot columns of Capacity-Block-only rows."""
    for r in rows:
        if r.get("dl_usd_per_structure_od") is not None or r.get("price_od_usd_per_h"):
            r["obtainable_basis"] = "on_demand"
            r["dl_usd_per_structure_obtainable"] = r.get("dl_usd_per_structure_od")
            r["dl_usd_per_sample_obtainable"] = r.get("dl_usd_per_sample_od")
        elif (
            r.get("dl_usd_per_structure_cb") is not None
            or r.get("price_cb_usd_per_h") is not None
        ):
            r["obtainable_basis"] = "capacity_block"
            r["dl_usd_per_structure_obtainable"] = r.get("dl_usd_per_structure_cb")
            r["dl_usd_per_sample_obtainable"] = r.get("dl_usd_per_sample_cb")
            if any(r.get(c) is not None for c in SPOT_COLUMNS):
                for c in SPOT_COLUMNS:
                    r[c] = None
                r["note"] = "; ".join(x for x in (r.get("note"), CB_ONLY_NOTE) if x)
    return rows


def comparison(
    rows: Sequence[dict[str, Any]], reference: str | None = None
) -> list[dict[str, Any]]:
    """Each platform against a reference at the same ds, on the targets both ran.

    The reference is `reference` (a platform label) or, per ds, the GPU platform with the
    lowest mean obtainable $/structure, among the untuned (stock Boltz) GPU platforms when there
    are any: tuned rows, the GPU's included, are compared against stock, and the default
    reference does not move when tuned rows are added. `breakeven_utilisation` (Capacity Block
    rows against an on-demand reference) is the fraction of the paid block that must do work
    for the row to stay cheaper: the obtainable ratio itself; >= 1 means never.
    """
    per: dict[tuple[str, Any], dict[str, dict[str, Any]]] = defaultdict(dict)
    means: dict[tuple[str, Any], dict[str, Any]] = {}
    for r in rows:
        if r.get("variant"):
            continue
        key = (r["platform"], r["diffusion_samples"])
        if r["target_id"] == "__mean__":
            means[key] = r
        elif r.get("dl_usd_per_structure_obtainable") is not None:
            per[key][r["target_id"]] = r
    out: list[dict[str, Any]] = []
    for ds in sorted({k[1] for k in per}, key=str):
        cands = [k for k in per if k[1] == ds]
        if reference is not None:
            ref = next((k for k in cands if k[0] == reference), None)
        else:
            gpus = [
                k
                for k in cands
                if means.get(k, {}).get("backend") in ("gpu", "openfold-trt")
                and means[k].get("dl_usd_per_structure_obtainable") is not None
            ]
            stock = [k for k in gpus if not means[k].get("tuning")]
            ref = min(
                stock or gpus,
                key=lambda k: means[k]["dl_usd_per_structure_obtainable"],
                default=None,
            )
        if ref is None:
            continue
        for k in sorted(cands):
            if k == ref:
                continue
            common = sorted(set(per[k]) & set(per[ref]))
            if not common:
                continue

            def m(key: tuple[str, Any], col: str, common: list[str] = common) -> float:
                return statistics.mean(float(per[key][t][col]) for t in common)

            ratio = m(k, "dl_usd_per_structure_obtainable") / m(
                ref, "dl_usd_per_structure_obtainable"
            )
            basis = next(iter(per[k].values()))["obtainable_basis"]
            ref_basis = next(iter(per[ref].values()))["obtainable_basis"]
            out.append(
                {
                    "platform": k[0],
                    "diffusion_samples": ds,
                    "reference": ref[0],
                    "targets": len(common),
                    "s_per_structure": m(k, "dl_s_per_structure"),
                    "reference_s_per_structure": m(ref, "dl_s_per_structure"),
                    "basis": basis,
                    "reference_basis": ref_basis,
                    "usd_per_structure": m(k, "dl_usd_per_structure_obtainable"),
                    "reference_usd_per_structure": m(
                        ref, "dl_usd_per_structure_obtainable"
                    ),
                    "cost_ratio": ratio,
                    "breakeven_utilisation": ratio
                    if basis == "capacity_block" and ref_basis == "on_demand"
                    else None,
                    "accuracy_gate": means.get(k, {}).get("accuracy_gate"),
                }
            )
    return out


def comparison_markdown(comp: Sequence[dict[str, Any]]) -> str:
    """The matched-target comparison as a markdown section."""
    out = [
        "",
        "### Matched-target comparison (obtainable basis)",
        "",
        "| platform | ds | reference | targets | s/structure (ref) | slower | "
        "$/structure obtainable (ref) | cost ratio | Capacity Block break-even "
        "utilisation | accuracy gate |",
        "|---|---:|---|---:|---|---:|---|---:|---:|---|",
    ]
    names = {"on_demand": "OD", "capacity_block": "CB"}
    for c in comp:
        be = c["breakeven_utilisation"]
        be_s = "—" if be is None else ("never" if be >= 1 else f"{be:.0%}")
        out.append(
            f"| {c['platform']} | {c['diffusion_samples']} | {c['reference']} | "
            f"{c['targets']} | {c['s_per_structure']:.2f} ({c['reference_s_per_structure']:.2f}) | "
            f"{c['s_per_structure'] / c['reference_s_per_structure']:.2f}x | "
            f"{c['usd_per_structure']:.5f} {names.get(c['basis'], c['basis'])} "
            f"({c['reference_usd_per_structure']:.5f} "
            f"{names.get(c['reference_basis'], c['reference_basis'])}) | "
            f"{c['cost_ratio']:.2f}x | {be_s} | {c['accuracy_gate'] or ''} |"
        )
    return "\n".join(out) + "\n"


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """CSV with the fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COST_COLUMNS))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r[k] for k in COST_COLUMNS})


BASIS_SHORT = {"on_demand": "OD", "capacity_block": "CB"}


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """Markdown table (one row per target × platform × ds, plus mean rows)."""

    def f(v: Any, nd: int) -> str:
        return "—" if v is None or v == "" else f"{float(v):.{nd}f}"

    out = [
        "| target | tokens | platform | ds | DL warm s/structure "
        "| DL warm $/structure obtainable | basis | DL warm $/structure OD "
        "| DL warm $/structure spot | DL warm $/structure CB | DL warm $/sample OD "
        "| E2E $/structure OD | E2E $/structure spot | E2E batch $/structure OD "
        "| E2E batch $/structure spot | ceiling (tokens) | accuracy gate | note |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        name = "**mean**" if r["target_id"] == "__mean__" else r["target_id"]
        out.append(
            f"| {name} | {r['tokens'] or ''} | {r['platform']} | {r['diffusion_samples']} | "
            f"{f(r['dl_s_per_structure'], 2)} | "
            f"{f(r.get('dl_usd_per_structure_obtainable'), 5)} | "
            f"{BASIS_SHORT.get(r.get('obtainable_basis') or '', '—')} | "
            f"{f(r['dl_usd_per_structure_od'], 5)} | "
            f"{f(r['dl_usd_per_structure_spot'], 5)} | {f(r.get('dl_usd_per_structure_cb'), 5)} | "
            f"{f(r.get('dl_usd_per_sample_od'), 5)} | "
            f"{f(r['e2e_usd_per_structure_od'], 5)} | {f(r['e2e_usd_per_structure_spot'], 5)} | "
            f"{f(r.get('batch_e2e_usd_per_structure_od'), 5)} | "
            f"{f(r.get('batch_e2e_usd_per_structure_spot'), 5)} | "
            f"{r['ceiling_tokens'] or '—'} | {r.get('accuracy_gate') or ''} | {r['note'] or ''} |"
        )
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="harness.cost_table")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--msa-gpu", type=Path)
    ap.add_argument("--msa-cpu", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--markdown", type=Path, required=True)
    ap.add_argument(
        "--stages", type=Path, nargs="*", default=[], help="per-host stages.json"
    )
    ap.add_argument(
        "--bill-setup", action="store_true", help="also bill setup/db_build/cache_build"
    )
    ap.add_argument(
        "--prices",
        type=Path,
        help="harness.prices fetch output, for manifests without prices",
    )
    ap.add_argument(
        "--gate", type=Path, action="append", default=[],
        help="calibrated gate result (harness.score gate-cal .json), one per platform",
    )  # fmt: skip
    ap.add_argument(
        "--reference",
        help="comparison reference platform label (default: cheapest obtainable GPU per ds)",
    )
    ap.add_argument("--compare-out", type=Path, help="also write the comparison as CSV")
    ns = ap.parse_args(argv)
    rows = build_rows(
        ns.results,
        _load(ns.targets),
        _msa(ns.msa_gpu),
        _msa(ns.msa_cpu),
        [_load(s) for s in ns.stages],
        ns.bill_setup,
        _load(ns.prices) if ns.prices else None,
        [_load(g) for g in ns.gate],
    )
    apply_obtainable(rows)
    comp = comparison(rows, ns.reference)
    write_csv(rows, ns.out)
    ns.markdown.parent.mkdir(parents=True, exist_ok=True)
    ns.markdown.write_text(to_markdown(rows) + comparison_markdown(comp))
    if ns.compare_out:
        ns.compare_out.parent.mkdir(parents=True, exist_ok=True)
        with ns.compare_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(comp[0]) if comp else ["platform"])
            w.writeheader()
            w.writerows(comp)
    print(f"{len(rows)} rows -> {ns.out}, {ns.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
