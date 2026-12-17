# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Fixed schemas for per-run results and the cost table.

The schemas are fixed from the first commit. Later phases may only append optional fields
(bump the minor part of the schema id); they never rename or remove a field. Validation is
hand-rolled so the harness has no schema-library dependency.
"""

from __future__ import annotations

from typing import Any

RESULT_SCHEMA = "sp-result/1.1"
COST_SCHEMA = "sp-cost/1.5"
# 1.1 appends optional fields/columns (variant, max_msa_seqs, precision, dtype_audit; per-sample
# and end-to-end batch cost columns). 1.0 documents remain valid. sp-cost/1.2 appends the
# Capacity Block price basis, the price source and the accuracy-gate verdict (#75, #103).
# sp-cost/1.3 appends the obtainable basis (on-demand where offered, else Capacity Block; spot is
# never the headline: capacity is rarely or never there, and trn2 is Capacity-Block-only).
# sp-cost/1.4 appends the port commit and the opt-in tuning flags of a row (port tuned and GPU
# tuned rows are separate platforms, never merged with the as-published ones; #138).
# sp-cost/1.5 appends price_share: the share of the instance a row is priced at (1 of 8 GPUs of a
# p5en.48xlarge when each GPU ran its own row; 1.0 for a whole instance; #162).
RESULT_SCHEMAS = ("sp-result/1.0", RESULT_SCHEMA)

BACKENDS = ("neuron", "gpu", "openfold-trt", "cpu")
STATUSES = ("measured", "dry-run", "failed", "did-not-run")

# field -> (allowed types, required). None in the type tuple means the value may be null.
_NUM = (int, float)
RESULT_FIELDS: dict[str, tuple[tuple[Any, ...], bool]] = {
    "schema": ((str,), True),
    "status": ((str,), True),
    "target_id": ((str,), True),
    "backend": ((str,), True),
    "seed": ((int,), True),
    "diffusion_samples": ((int,), True),
    "recycling_steps": ((int,), True),
    "sampling_steps": ((int,), True),
    "tokens": ((int, None), True),
    "lnc": ((int, None), True),
    "atom_graph_break": ((int, None), True),
    "worker_index": ((int, None), True),
    "workers": ((int, None), True),
    "run_group": ((str,), True),
    "wall_cold_s": ((*_NUM, None), True),
    "wall_warm_s": ((*_NUM, None), True),
    "model_s": ((*_NUM, None), True),
    "peak_accel_mem_bytes": ((int, None), True),
    "peak_accel_mem_source": ((str, None), True),
    "predictions": ((list,), True),
    "profile_path": ((str, None), True),
    "command": ((list,), True),
    "returncode": ((int, None), True),
    "error": ((str, None), True),
    "manifest_path": ((str, None), True),
    # 1.1, optional
    "variant": ((str, None), False),
    "max_msa_seqs": ((int, None), False),
    "precision": ((str, None), False),
    "dtype_audit": ((dict, None), False),
    "timing_method": (
        (str, None),
        False,
    ),  # "in-process-warm" (harness.warmbatch) or absent
    # diagnostics (#106), optional
    "max_parallel_samples": ((int, None), False),
    "step_dump": ((str, None), False),
    "accuracy_only": ((bool, None), False),
}

COST_COLUMNS = (
    "schema",
    "phase",
    "target_id",
    "tokens",
    "platform",
    "instance_type",
    "backend",
    "lnc",
    "workers",
    "diffusion_samples",
    "seeds",
    "dl_s_per_structure",
    "msa_s",
    "msa_host",
    "price_od_usd_per_h",
    "price_spot_usd_per_h",
    "msa_price_od_usd_per_h",
    "msa_price_spot_usd_per_h",
    "dl_usd_per_structure_od",
    "dl_usd_per_structure_spot",
    "e2e_usd_per_structure_od",
    "e2e_usd_per_structure_spot",
    "ran",
    "ceiling_tokens",
    "note",
    # 1.1 (appended)
    "variant",
    "max_msa_seqs",
    "timing_only",
    "dl_s_per_sample",
    "dl_usd_per_sample_od",
    "dl_usd_per_sample_spot",
    "batch_targets",
    "batch_billed_s",
    "batch_e2e_usd_per_structure_od",
    "batch_e2e_usd_per_structure_spot",
    # 1.2
    "price_cb_usd_per_h",
    "dl_usd_per_structure_cb",
    "dl_usd_per_sample_cb",
    "price_source",
    "accuracy_gate",
    # 1.3
    "obtainable_basis",
    "dl_usd_per_structure_obtainable",
    "dl_usd_per_sample_obtainable",
    # 1.4
    "port_rev",
    "tuning",
    # 1.5
    "price_share",
)


class SchemaError(ValueError):
    """A result document does not match the fixed schema."""


def _type_ok(value: Any, types: tuple[Any, ...]) -> bool:
    if value is None:
        return None in types
    # bool is an int subclass: valid only where a field lists bool
    if isinstance(value, bool):
        return bool in types
    return isinstance(value, tuple(t for t in types if t is not None))


def validate_result(doc: dict[str, Any]) -> None:
    """Raise SchemaError if `doc` is not a valid result document.

    Beyond types, enforces the honesty rules: a non-measured result carries no measured numbers,
    and a measured result has its wall times (warm as well as cold, except for the single-run CPU
    oracle) and a manifest.
    """
    missing = [k for k, (_, req) in RESULT_FIELDS.items() if req and k not in doc]
    if missing:
        raise SchemaError(f"missing fields: {missing}")
    for key, (types, _) in RESULT_FIELDS.items():
        if key in doc and not _type_ok(doc[key], types):
            raise SchemaError(f"field {key!r} has invalid value {doc[key]!r}")
    if doc["schema"] not in RESULT_SCHEMAS:
        raise SchemaError(f"schema {doc['schema']!r} not in {RESULT_SCHEMAS}")
    if doc["status"] not in STATUSES:
        raise SchemaError(f"status {doc['status']!r} not in {STATUSES}")
    if doc["backend"] not in BACKENDS:
        raise SchemaError(f"backend {doc['backend']!r} not in {BACKENDS}")
    measured = ("wall_cold_s", "wall_warm_s", "model_s", "peak_accel_mem_bytes")
    if doc["status"] != "measured" and any(doc[k] is not None for k in measured):
        raise SchemaError(f"status {doc['status']!r} must not carry measured values")
    if doc["status"] == "measured":
        if doc["wall_warm_s"] is None and doc["backend"] != "cpu":
            raise SchemaError("a measured accelerator result needs wall_warm_s")
        if doc["wall_cold_s"] is None:
            raise SchemaError("a measured result needs wall_cold_s")
        if doc["manifest_path"] is None:
            raise SchemaError("a measured result needs a manifest")


def empty_result(**fields: Any) -> dict[str, Any]:
    """A result document with every field present and no measured values."""
    doc: dict[str, Any] = dict.fromkeys(RESULT_FIELDS)
    doc.update(
        schema=RESULT_SCHEMA,
        predictions=[],
        command=[],
        status="dry-run",
        run_group="",
    )
    doc.update(fields)
    return doc
