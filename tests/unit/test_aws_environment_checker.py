"""Unit tests for the AWS environment checker's Neuron/instance guidance (no real AWS calls)."""

import subprocess
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from aws_environment_checker import AWSEnvironmentChecker


@pytest.fixture
def checker() -> AWSEnvironmentChecker:
    # conftest stubs boto3.client with a MagicMock, so construction makes no AWS calls
    return AWSEnvironmentChecker(region="us-east-1")


def _proc(returncode: int) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout="")


def _fake_run(available: set[str]) -> Any:
    """subprocess.run stand-in: succeed for `import <pkg>` probes in `available`.

    The TorchNeuron probe (it calls ``is_available()``) succeeds iff "torchneuron" is in the set.
    """

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        code = cmd[-1] if len(cmd) > 2 else ""
        if "is_available" in code:
            return _proc(0 if "torchneuron" in available else 1)
        if code.startswith("import "):
            return _proc(0 if code.split()[1] in available else 1)
        return _proc(0)  # system dependency probes (python3/pip/aws --version)

    return run


@pytest.mark.unit
def test_catalog_has_trn2_with_documented_specs(checker):
    trn2_3 = checker.ml_instances["trn2.3xlarge"]
    assert trn2_3["vcpus"] == 12
    assert trn2_3["neuron_cores"] == 4
    assert trn2_3["device_memory_gb"] == 96
    assert (
        trn2_3["cost_per_hour"] is None
    )  # Capacity Blocks only; no invented hourly price

    trn2_48 = checker.ml_instances["trn2.48xlarge"]
    assert trn2_48["device_memory_gb"] == 1536
    assert trn2_48["cost_per_hour"] == 40.00


@pytest.mark.unit
@pytest.mark.parametrize(
    ("available", "torchneuron", "torch_xla"),
    [
        ({"boto3", "torch_neuronx", "neuronx_cc", "torchneuron"}, True, False),
        ({"boto3", "torch_neuronx", "neuronx_cc", "torch_xla"}, False, True),
        ({"boto3"}, False, False),
    ],
)
def test_pytorch_backend_checks_are_informational(
    checker, available, torchneuron, torch_xla
):
    with patch("subprocess.run", side_effect=_fake_run(available)):
        result = checker._check_neuron_dependencies()

    assert result["details"]["pytorch_backends"] == {
        "torchneuron": torchneuron,
        "torch_xla": torch_xla,
    }
    # Pass/fail depends only on boto3, never on a Neuron backend being present
    assert result["passed"] is True


@pytest.mark.unit
def test_missing_backend_recommends_both_stacks(checker):
    with patch("subprocess.run", side_effect=_fake_run({"boto3"})):
        checker._check_neuron_dependencies()
    rec = " ".join(checker.recommendations)
    assert "/opt/aws_neuronx_venv_torch_neuronx_2_14_0" in rec
    assert "make install-neuron" in rec
    assert "make install-neuron-xla" in rec


@pytest.mark.unit
def test_torchneuron_probe_handles_timeout(checker):
    with patch(
        "subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="python", timeout=1)
    ):
        assert checker._torchneuron_available() is False


@pytest.mark.unit
def test_next_steps_recommend_trn2_then_trn1(checker, capsys):
    results = {
        "all_checks_passed": True,
        "region": "us-east-1",
        "account_id": "123456789012",
        "timestamp": "now",
        "individual_results": {},
    }
    checker._generate_summary_report(results)
    out = capsys.readouterr().out
    assert "trn2.3xlarge, TorchNeuron" in out
    assert "trn1.2xlarge, the cheaper PyTorch/XLA option" in out
    assert "--capacity-reservation-id" in out
    assert "pip install torch-neuronx" not in out
    assert out.index("trn2.3xlarge") < out.index("trn1.2xlarge")


@pytest.mark.unit
def test_cost_table_handles_unknown_prices(checker, capsys):
    results: dict[str, Any] = {
        "individual_results": {
            "Instance Availability": {
                "details": {"available_ml_types": ["trn2.3xlarge", "trn1.2xlarge"]}
            }
        }
    }
    checker._print_cost_estimates(results)
    out = capsys.readouterr().out
    trn2_row = next(
        line for line in out.splitlines() if line.strip().startswith("trn2.3xlarge ")
    )
    assert "n/a" in trn2_row
    trn1_row = next(
        line for line in out.splitlines() if line.strip().startswith("trn1.2xlarge ")
    )
    assert "$1.34" in trn1_row and "$32.16" in trn1_row
    assert "no documented price" in out


@pytest.mark.unit
def test_quota_check_covers_trn2(checker):
    checker._get_quota_value = MagicMock(return_value=256.0)
    result = checker._check_service_quotas()
    assert "trn2.3xlarge" in result["details"]["sufficient_instances"]
