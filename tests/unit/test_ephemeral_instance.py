"""Unit tests for ephemeral instance management (no real AWS calls)."""

import os
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

# Add scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../scripts"))

import ephemeral_instance
from ephemeral_instance import (
    DLAMI_SSM_PARAMETERS,
    TORCHNEURON_VENV_GLOB,
    EphemeralMLInstance,
    capacity_block_guidance,
    default_neuron_stack,
)

AMI = "ami-0123456789abcdef0"


@pytest.fixture
def aws() -> Any:
    """Patch boto3.client with separate EC2 and SSM mocks (SSM returns a DLAMI id)."""
    ec2 = MagicMock()
    ec2.meta.region_name = "us-east-1"
    ec2.run_instances.return_value = {
        "Instances": [{"InstanceId": "i-1234567890abcdef0"}]
    }
    ec2.describe_capacity_reservations.return_value = {
        "CapacityReservations": [
            {
                "AvailabilityZone": "ap-southeast-4a",
                "State": "active",
                "EndDate": "2026-12-01T11:30:00Z",
            }
        ]
    }
    ssm = MagicMock()
    ssm.get_parameter.return_value = {"Parameter": {"Value": AMI}}
    clients = {"ec2": ec2, "ssm": ssm}

    with patch("boto3.client") as mock_client:
        mock_client.side_effect = lambda service, **kwargs: clients[service]
        yield MagicMock(ec2=ec2, ssm=ssm, client=mock_client)


def _launch_kwargs(aws: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = aws.ec2.run_instances.call_args.kwargs
    return kwargs


def _client_error(code: str, op: str = "RunInstances") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": f"{code} (test)"}}, op)


@pytest.mark.unit
def test_ephemeral_instance_initialization():
    """Test EphemeralMLInstance initialization"""
    instance = EphemeralMLInstance(instance_type="trn1.32xlarge", max_hours=6)

    assert instance.instance_type == "trn1.32xlarge"
    assert instance.max_hours == 6
    assert instance.instance_id is None
    assert instance.market_type == "spot"


@pytest.mark.unit
def test_default_instance_type_is_trn2_3xlarge():
    instance = EphemeralMLInstance()
    assert instance.instance_type == "trn2.3xlarge"
    assert instance.neuron_stack == "torchneuron"


# Trn3 sizes aren't in the repo; this placeholder only exercises the "trn3" family prefix.
TRN3 = "trn3.placeholder"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("instance_type", "stack"),
    [
        ("trn2.3xlarge", "torchneuron"),
        ("trn2.48xlarge", "torchneuron"),
        (TRN3, "torchneuron"),
        ("trn1.2xlarge", "xla"),
        ("trn1.32xlarge", "xla"),
        ("inf2.xlarge", "xla"),
    ],
)
def test_default_neuron_stack_per_family(instance_type, stack):
    assert default_neuron_stack(instance_type) == stack


@pytest.mark.unit
def test_default_neuron_stack_rejects_non_neuron_types():
    with pytest.raises(ValueError, match="Unsupported instance type"):
        default_neuron_stack("g5.xlarge")


@pytest.mark.unit
def test_torchneuron_rejected_on_trn1():
    with pytest.raises(ValueError, match="Trn2/Trn3 only"):
        EphemeralMLInstance("trn1.2xlarge", neuron_stack="torchneuron")


@pytest.mark.unit
def test_get_hourly_rate():
    """Spot rates come from the repo's documented figures; unknown stays unknown."""
    instance = EphemeralMLInstance("trn1.2xlarge")
    assert instance.get_hourly_rate() == 0.40

    instance.instance_type = "trn1.32xlarge"
    assert instance.get_hourly_rate() == 6.45

    instance.instance_type = "inf2.xlarge"
    assert instance.get_hourly_rate() == 0.227

    # No invented fallback price for unknown types
    instance.instance_type = "unknown.type"
    assert instance.get_hourly_rate() is None


@pytest.mark.unit
def test_hourly_rate_on_demand_and_capacity_block():
    on_demand = EphemeralMLInstance("trn1.2xlarge", use_spot=False)
    assert on_demand.market_type == "on-demand"
    assert on_demand.get_hourly_rate() == 1.34

    # trn2.3xlarge has no documented on-demand price
    assert EphemeralMLInstance("trn2.3xlarge", use_spot=False).get_hourly_rate() is None

    # Capacity Blocks are prepaid per block, not billed per hour
    block = EphemeralMLInstance("trn2.3xlarge", capacity_reservation_id="cr-0abc")
    assert block.get_hourly_rate() is None


@pytest.mark.unit
def test_instance_pricing_coverage():
    """Instance types with a repo-documented spot price"""
    instance = EphemeralMLInstance()

    expected_types = [
        "trn1.2xlarge",
        "trn1.32xlarge",
        "trn2.3xlarge",
        "trn2.48xlarge",
        "inf2.xlarge",
        "inf2.48xlarge",
    ]

    for instance_type in expected_types:
        instance.instance_type = instance_type
        rate = instance.get_hourly_rate()
        assert rate is not None and rate > 0, f"No pricing for {instance_type}"


@pytest.mark.unit
def test_launch_instance_success(aws):
    """Test successful spot instance launch"""
    instance = EphemeralMLInstance(instance_type="trn1.2xlarge", max_hours=4)
    instance_id = instance.launch("test-experiment")

    assert instance_id == "i-1234567890abcdef0"
    assert instance.instance_id == "i-1234567890abcdef0"

    call_args = _launch_kwargs(aws)
    assert call_args["InstanceType"] == "trn1.2xlarge"
    assert call_args["ImageId"] == AMI
    assert call_args["MinCount"] == 1
    assert call_args["MaxCount"] == 1
    # The user-data shutdown must terminate, not merely stop, the instance
    assert call_args["InstanceInitiatedShutdownBehavior"] == "terminate"

    tags = call_args["TagSpecifications"][0]["Tags"]
    tag_dict = {tag["Key"]: tag["Value"] for tag in tags}
    assert tag_dict["Name"] == "ML-Experiment-test-experiment"
    assert tag_dict["AutoTerminate"] == "true"
    assert tag_dict["MaxHours"] == "4"
    assert tag_dict["NeuronStack"] == "xla"

    assert call_args["InstanceMarketOptions"]["MarketType"] == "spot"
    assert "CapacityReservationSpecification" not in call_args


@pytest.mark.unit
def test_launch_on_demand_has_no_market_options(aws):
    EphemeralMLInstance("trn1.2xlarge", use_spot=False).launch("od")
    assert "InstanceMarketOptions" not in _launch_kwargs(aws)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("instance_type", "stack", "param"),
    [
        ("trn2.3xlarge", "auto", DLAMI_SSM_PARAMETERS["torchneuron"]),
        ("trn2.48xlarge", "auto", DLAMI_SSM_PARAMETERS["torchneuron"]),
        (TRN3, "auto", DLAMI_SSM_PARAMETERS["torchneuron"]),
        ("trn1.2xlarge", "auto", DLAMI_SSM_PARAMETERS["xla"]),
        ("inf2.xlarge", "auto", DLAMI_SSM_PARAMETERS["xla"]),
        ("trn2.3xlarge", "xla", DLAMI_SSM_PARAMETERS["xla"]),
    ],
)
def test_get_neuron_ami_ssm_parameter_per_family(aws, instance_type, stack, param):
    instance = EphemeralMLInstance(
        instance_type, region="sa-east-1", neuron_stack=stack
    )
    assert instance.get_neuron_ami() == AMI
    aws.ssm.get_parameter.assert_called_once_with(Name=param)
    aws.client.assert_any_call("ssm", region_name="sa-east-1")


@pytest.mark.unit
def test_ssm_parameter_paths():
    assert (
        DLAMI_SSM_PARAMETERS["torchneuron"]
        == "/aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id"
    )
    assert (
        DLAMI_SSM_PARAMETERS["xla"]
        == "/aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id"
    )


@pytest.mark.unit
def test_get_neuron_ami_image_id_override_skips_ssm(aws):
    instance = EphemeralMLInstance(image_id="ami-0fedcba9876543210")
    assert instance.get_neuron_ami() == "ami-0fedcba9876543210"
    aws.ssm.get_parameter.assert_not_called()


@pytest.mark.unit
def test_get_neuron_ami_missing_in_region_is_a_clear_error(aws):
    aws.ssm.get_parameter.side_effect = _client_error(
        "ParameterNotFound", "GetParameter"
    )
    instance = EphemeralMLInstance(region="mars-1")
    with pytest.raises(RuntimeError, match="mars-1") as exc:
        instance.get_neuron_ami()
    assert "--image-id" in str(exc.value)
    assert DLAMI_SSM_PARAMETERS["torchneuron"] in str(exc.value)


@pytest.mark.unit
def test_get_neuron_ami_rejects_non_ami_value(aws):
    aws.ssm.get_parameter.return_value = {"Parameter": {"Value": ""}}
    with pytest.raises(RuntimeError, match="returned no AMI id"):
        EphemeralMLInstance().get_neuron_ami()


@pytest.mark.unit
def test_capacity_block_launch_params(aws, capsys):
    instance = EphemeralMLInstance(
        "trn2.3xlarge",
        max_hours=3,
        region="ap-southeast-4",
        capacity_reservation_id="cr-0123456789abcdef0",
    )
    assert instance.market_type == "capacity-block"
    instance.launch("block-run")

    call_args = _launch_kwargs(aws)
    assert call_args["InstanceMarketOptions"] == {"MarketType": "capacity-block"}
    assert call_args["CapacityReservationSpecification"] == {
        "CapacityReservationTarget": {"CapacityReservationId": "cr-0123456789abcdef0"}
    }
    assert call_args["Placement"] == {"AvailabilityZone": "ap-southeast-4a"}
    aws.ec2.describe_capacity_reservations.assert_called_once_with(
        CapacityReservationIds=["cr-0123456789abcdef0"]
    )
    tags = {t["Key"]: t["Value"] for t in call_args["TagSpecifications"][0]["Tags"]}
    assert tags["CapacityReservationId"] == "cr-0123456789abcdef0"

    out = capsys.readouterr().out
    assert "~30 min" in out
    assert "prepaid" in out


@pytest.mark.unit
def test_capacity_block_launch_without_readable_reservation(aws):
    aws.ec2.describe_capacity_reservations.side_effect = _client_error(
        "UnauthorizedOperation", "DescribeCapacityReservations"
    )
    EphemeralMLInstance(capacity_reservation_id="cr-0abc").launch("block-run")
    call_args = _launch_kwargs(aws)
    assert "Placement" not in call_args
    assert call_args["InstanceMarketOptions"] == {"MarketType": "capacity-block"}


@pytest.mark.unit
def test_spot_with_capacity_reservation_rejected():
    with pytest.raises(ValueError, match="Spot"):
        EphemeralMLInstance(capacity_reservation_id="cr-0abc", use_spot=True)


@pytest.mark.unit
def test_cli_rejects_spot_with_capacity_reservation(capsys):
    with pytest.raises(SystemExit) as exc:
        ephemeral_instance.main(
            ["--name", "x", "--spot", "--capacity-reservation-id", "cr-0abc"]
        )
    assert exc.value.code == 2
    assert "--spot" in capsys.readouterr().err


@pytest.mark.unit
def test_cli_defaults_and_flags(aws):
    rc = ephemeral_instance.main(
        [
            "--name",
            "cli-run",
            "--region",
            "ap-southeast-4",
            "--capacity-reservation-id",
            "cr-0abc",
        ]
    )
    assert rc == 0
    call_args = _launch_kwargs(aws)
    assert call_args["InstanceType"] == "trn2.3xlarge"
    assert call_args["InstanceMarketOptions"] == {"MarketType": "capacity-block"}
    aws.client.assert_any_call("ec2", region_name="ap-southeast-4")
    aws.ssm.get_parameter.assert_called_once_with(
        Name=DLAMI_SSM_PARAMETERS["torchneuron"]
    )


@pytest.mark.unit
def test_launch_instance_user_data_generation(aws):
    """Test user data script generation"""
    instance = EphemeralMLInstance("trn1.2xlarge", max_hours=2)
    instance.launch("test-exp")

    user_data = _launch_kwargs(aws)["UserData"]

    assert "test-exp" in user_data
    assert "2 hours" in user_data
    # Termination timer is armed before anything else runs
    first_command = [
        line for line in user_data.splitlines() if line and not line.startswith("#")
    ][0]
    assert first_command == "shutdown -h +120"
    # Never a torch / torch-neuronx (re)install over the DLAMI's matched stack
    pip_lines = [line for line in user_data.splitlines() if "pip install" in line]
    assert pip_lines == ["pip install psutil boto3"]


@pytest.mark.unit
def test_user_data_activates_torchneuron_venv_on_trn2():
    user_data = EphemeralMLInstance("trn2.3xlarge").build_user_data("exp")
    # The venv name is SDK-versioned (2_14_0 on 2.33, 2_14_3_1 on 2.34), so it is globbed.
    assert f"for v in {TORCHNEURON_VENV_GLOB}; do" in user_data
    assert "/opt/aws_neuronx_venv_torch_neuronx_2_14*" in TORCHNEURON_VENV_GLOB
    assert '. "$NEURON_VENV/bin/activate"' in user_data
    assert "aws_neuronx_venv_pytorch_2_9" not in user_data


@pytest.mark.unit
@pytest.mark.parametrize("instance_type", ["trn1.2xlarge", "inf2.xlarge"])
def test_user_data_activates_xla_venv_on_trn1_inf2(instance_type):
    user_data = EphemeralMLInstance(instance_type).build_user_data("exp")
    assert (
        "for v in /opt/aws_neuronx_venv_pytorch_2_9 /opt/aws_neuronx_venv_pytorch_2_9*;"
        in user_data
    )
    assert '. "$NEURON_VENV/bin/activate"' in user_data
    assert "torch_neuronx" not in user_data


@pytest.mark.unit
def test_user_data_quotes_experiment_name():
    user_data = EphemeralMLInstance().build_user_data("x $(rm -rf ~)")
    assert "'x $(rm -rf ~)'" in user_data


@pytest.mark.unit
@pytest.mark.parametrize(
    "code", ["InsufficientInstanceCapacity", "InsufficientCapacity", "Unsupported"]
)
def test_trn2_capacity_error_prints_capacity_block_guidance(aws, capsys, code):
    aws.ec2.run_instances.side_effect = _client_error(code)
    instance = EphemeralMLInstance("trn2.3xlarge")
    with pytest.raises(ClientError):
        instance.launch("no-capacity")

    out = capsys.readouterr().out
    assert "aws ec2 describe-capacity-block-offerings" in out
    assert "aws ec2 purchase-capacity-block-offering" in out
    assert "--capacity-reservation-id" in out
    assert "sa-east-1" in out and "ap-southeast-4" in out and "us-east-2" in out


@pytest.mark.unit
def test_capacity_error_cli_exit_code(aws, capsys):
    aws.ec2.run_instances.side_effect = _client_error("InsufficientInstanceCapacity")
    assert ephemeral_instance.main(["--name", "no-capacity"]) == 1
    assert "describe-capacity-block-offerings" in capsys.readouterr().out


@pytest.mark.unit
def test_no_guidance_for_trn1_or_non_capacity_errors(aws, capsys):
    aws.ec2.run_instances.side_effect = _client_error("InsufficientInstanceCapacity")
    with pytest.raises(ClientError):
        EphemeralMLInstance("trn1.2xlarge").launch("trn1")
    assert "capacity-block-offerings" not in capsys.readouterr().out

    aws.ec2.run_instances.side_effect = _client_error("UnauthorizedOperation")
    with pytest.raises(ClientError):
        EphemeralMLInstance("trn2.3xlarge").launch("trn2")
    assert "capacity-block-offerings" not in capsys.readouterr().out


@pytest.mark.unit
def test_no_guidance_when_already_in_a_capacity_block(aws, capsys):
    aws.ec2.run_instances.side_effect = _client_error("InsufficientInstanceCapacity")
    with pytest.raises(ClientError):
        EphemeralMLInstance(capacity_reservation_id="cr-0abc").launch("block")
    assert "capacity-block-offerings" not in capsys.readouterr().out


@pytest.mark.unit
def test_capacity_block_guidance_region_per_type():
    assert "--region us-east-2" in capacity_block_guidance("trn2.48xlarge")
    assert "--region ap-southeast-4" in capacity_block_guidance("trn2.3xlarge")
    assert "--region <region>" in capacity_block_guidance(TRN3)


@pytest.mark.unit
def test_unknown_price_is_reported_not_invented(aws, capsys):
    EphemeralMLInstance("trn2.3xlarge", use_spot=False).launch("od-trn2")
    assert "Estimated max cost: unknown" in capsys.readouterr().out
