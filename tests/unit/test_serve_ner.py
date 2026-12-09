"""Unit tests for the TorchNeuron serving example (issue #25). torch-free except the smoke run."""

from __future__ import annotations

import importlib.util

import pytest

from examples.use_cases import serve_ner

pytestmark = pytest.mark.unit


def test_defaults_serve_fp32_static_shapes():
    cfg = serve_ner.ServeConfig()
    assert cfg.device == "auto" and cfg.model_name == "bert-base-cased"
    assert cfg.autocast_bf16 is False  # fidelity to the CPU fp32 reference is the gate
    assert cfg.max_length == 128 and cfg.batch_sizes == (1, 8)


@pytest.mark.parametrize(
    ("n", "bucket"), [(1, 1), (2, 8), (5, 8), (8, 8), (9, 8), (20, 8)]
)
def test_requests_pad_up_to_a_bucket(n, bucket):
    """A request batch runs at the smallest warmed-up bucket that fits (no new shapes)."""
    assert serve_ner._bucket(n, (1, 8)) == bucket


def test_sample_texts_cycle_to_any_batch():
    assert len(serve_ner._texts_for(13)) == 13
    assert serve_ner._texts_for(9)[8] == serve_ner.SAMPLE_TEXTS[0]


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None,
    reason="needs torch + transformers (and the tiny test model from the HF hub)",
)
def test_cpu_smoke_reports_backend_and_fidelity():
    out = serve_ner.run(
        {
            "device": "cpu",
            "model_name": "hf-internal-testing/tiny-random-bert",
            "batch_sizes": (1, 2),
            "warmup_iters": 0,
            "timed_iters": 2,
        }
    )
    assert out["backend"] == "cpu" and out["logit_fidelity"] == 1.0
    assert (
        "eager_p50_ms_b2" in out and "compile_p50_ms_b1" not in out
    )  # no compile off-neuron
