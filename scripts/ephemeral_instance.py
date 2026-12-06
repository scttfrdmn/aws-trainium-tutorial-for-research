#!/usr/bin/env python3
"""Ephemeral Machine Learning Instance Manager.

This module provides tools for launching self-terminating AWS instances specifically
designed for machine learning research. The primary goal is cost control through
automatic instance termination, preventing the common research scenario of
forgotten instances running indefinitely and generating large bills.

The ephemeral instance system is particularly valuable for:
- Training experiments that may fail or complete early
- Research environments where instances are easily forgotten
- Student projects with limited budgets
- Batch inference jobs with defined runtime limits

Key Features:
- Automatic termination after specified time limit
- Neuron DLAMI resolved from SSM for the instance family:
  * trn2 / trn3: multi-framework DLAMI, TorchNeuron venv (torch-neuronx 2.14, public beta)
  * trn1 / inf2: PyTorch 2.9 DLAMI, PyTorch/XLA venv (the only path on Trn1/Inf2)
- Launch into a purchased EC2 Capacity Block (the reliable way to get Trn2), or spot
- Experiment logging and tagging for cost tracking

Examples:
    Launch a 4-hour trn2.3xlarge (the default) into an EC2 Capacity Block:
        python ephemeral_instance.py --name climate-training --max-hours 4 \
            --region ap-southeast-4 --capacity-reservation-id cr-...

    Launch the cheaper PyTorch/XLA option, a trn1.2xlarge on spot:
        python ephemeral_instance.py --name bert-xla --instance-type trn1.2xlarge --max-hours 4

    From Python code:
        launcher = EphemeralMLInstance("trn1.2xlarge", max_hours=6)
        instance_id = launcher.launch("bert-pretraining")

Cost Considerations:
    - Capacity Blocks are prepaid when you buy them; terminating early does not refund them
    - Spot can be much cheaper but is interruptible (and Trn2 spot rarely has capacity)
    - Auto-termination prevents forgotten instance charges
    - trn1.2xlarge spot: ~$0.40/hour vs $1.34/hour on-demand

Safety Features:
    - Maximum runtime enforcement prevents runaway costs
    - Cost estimation before launch (when the repo has a price for the instance type)
    - Automatic shutdown even if experiment hangs
    - Clear instance tagging for cost tracking
"""

import argparse
import shlex
import sys
from datetime import datetime
from typing import Any

import boto3
from botocore.exceptions import ClientError

DEFAULT_INSTANCE_TYPE = "trn2.3xlarge"

# TorchNeuron (torch-neuronx 2.14, `device="neuron"`) is a public beta on Trn2/Trn3 only.
# PyTorch/XLA (torch-neuronx 2.9) is the only path on Trn1/Inf2, and still runs on Trn2.
TORCHNEURON_FAMILIES = ("trn2", "trn3")
XLA_ONLY_FAMILIES = ("trn1", "inf2")
NEURON_STACKS = ("auto", "torchneuron", "xla")

# Neuron DLAMI image ids, published per region in SSM. The multi-framework DLAMI carries the
# TorchNeuron venv but NO PyTorch 2.9/XLA venv, so XLA launches use the PyTorch 2.9 DLAMI. AWS
# stopped publishing that one after Neuron 2.32 (its parameter is frozen at a 2026-08 build); it still
# carries the unchanged torch-neuronx 2.9.0.2.15 XLA stack.
DLAMI_SSM_PARAMETERS = {
    "torchneuron": "/aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id",
    "xla": "/aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id",
}
# Venv names are SDK-versioned (2.33: ..._torch_neuronx_2_14_0; 2.34: ..._torch_neuronx_2_14_3_1), so
# glob them, preferring the 2.14 line.
TORCHNEURON_VENV_GLOB = (
    "/opt/aws_neuronx_venv_torch_neuronx_2_14* /opt/aws_neuronx_venv_torch_neuronx_*"
)
XLA_VENV_GLOB = "/opt/aws_neuronx_venv_pytorch_2_9 /opt/aws_neuronx_venv_pytorch_2_9*"

# Approximate hourly prices, ONLY where the repo documents a figure; anything else is unknown
# (None), never guessed. Sources: README.md, docs/main_tutorial_doc.md (instance comparison
# table), docs/quick-start.md ("Using Trn2"). Confirm at https://aws.amazon.com/ec2/pricing/.
SPOT_PRICES: dict[str, float] = {
    "trn1.2xlarge": 0.40,
    "trn1.32xlarge": 6.45,
    # Upper end of the ~$6-8/hr observed when trn2.3xlarge spot was listed (docs/quick-start.md);
    # in practice the capacity was never there.
    "trn2.3xlarge": 8.00,
    "trn2.48xlarge": 12.00,
    "inf2.xlarge": 0.227,
    "inf2.48xlarge": 3.89,
}
ON_DEMAND_PRICES: dict[str, float] = {
    "trn1.2xlarge": 1.34,
    "trn2.48xlarge": 40.00,  # "~$40/hour (est.)" in docs/main_tutorial_doc.md
    "inf2.xlarge": 0.758,
    "inf2.48xlarge": 12.98,
}

# ClientError codes that mean "no capacity for this type here" rather than a config mistake.
CAPACITY_ERROR_CODES = frozenset(
    {"InsufficientInstanceCapacity", "InsufficientCapacity", "Unsupported"}
)

# Where this project's account was offered Capacity Blocks (Oct 2026). Account-specific; check yours.
CAPACITY_BLOCK_REGIONS = {
    "trn2.3xlarge": ("sa-east-1", "ap-southeast-4"),
    "trn2.48xlarge": ("us-east-2",),
}


def instance_family(instance_type: str) -> str:
    """Return the family prefix of an instance type, e.g. ``trn2`` for ``trn2.3xlarge``."""
    return instance_type.split(".", 1)[0].lower()


def default_neuron_stack(instance_type: str) -> str:
    """Pick the PyTorch stack for an instance type: TorchNeuron on Trn2/Trn3, XLA on Trn1/Inf2.

    Raises:
        ValueError: For instance types that aren't trn1/trn2/trn3/inf2.
    """
    family = instance_family(instance_type)
    if family.startswith(TORCHNEURON_FAMILIES):
        return "torchneuron"
    if family.startswith(XLA_ONLY_FAMILIES):
        return "xla"
    raise ValueError(
        f"Unsupported instance type {instance_type!r}: expected a trn1, trn2, trn3 or inf2 type"
    )


def capacity_block_guidance(instance_type: str) -> str:
    """Concise how-to for getting Trn2/Trn3 capacity through an EC2 Capacity Block."""
    regions = CAPACITY_BLOCK_REGIONS.get(instance_type, ())
    region = regions[-1] if regions else "<region>"
    return f"""
💡 Trn2/Trn3 capacity is scarce. In this project's tests, spot and on-demand Trn2 requests never
   got an instance, but EC2 Capacity Blocks for ML did. trn2.3xlarge was offered only in
   sa-east-1 and ap-southeast-4, trn2.48xlarge only in us-east-2 (check what your account sees).
   1. Find a block:
        aws ec2 describe-capacity-block-offerings --region {region} \\
            --instance-type {instance_type} --instance-count 1 --capacity-duration-hours 24
   2. Buy it (prepaid, non-refundable):
        aws ec2 purchase-capacity-block-offering --region {region} \\
            --capacity-block-offering-id <offering-id> --instance-platform Linux/UNIX
   3. Once the block is active, launch into it:
        python scripts/ephemeral_instance.py --name <name> --instance-type {instance_type} \\
            --region {region} --capacity-reservation-id cr-...
   AWS starts terminating Capacity Block instances ~30 min before the block ends."""


class EphemeralMLInstance:
    """Self-terminating machine learning instance manager.

    Manages AWS EC2 instances specifically configured for ML research with automatic
    termination to prevent runaway costs. The class resolves the right Neuron DLAMI,
    launches on spot, on-demand or into an EC2 Capacity Block, activates the DLAMI's
    preinstalled PyTorch venv, and tags the instance for cost tracking.

    Attributes:
        instance_type (str): AWS instance type (e.g., 'trn2.3xlarge', 'trn1.2xlarge')
        max_hours (int): Maximum runtime before automatic termination
        instance_id (Optional[str]): ID of launched instance, None before launch
        region (str): AWS region the instance is launched in
        capacity_reservation_id (Optional[str]): Capacity Block reservation to launch into
        ec2: Boto3 EC2 client for instance management

    Examples:
        >>> # Launch a 2-hour trn2.3xlarge into a purchased Capacity Block
        >>> launcher = EphemeralMLInstance(
        ...     "trn2.3xlarge",
        ...     max_hours=2,
        ...     region="ap-southeast-4",
        ...     capacity_reservation_id="cr-...",
        ... )
        >>> instance_id = launcher.launch("bert-fine-tuning")

        >>> # Launch a cheaper trn1.2xlarge spot instance (PyTorch/XLA)
        >>> launcher = EphemeralMLInstance("trn1.2xlarge", max_hours=8)
        >>> launcher.launch("batch-training-job")
    """

    def __init__(
        self,
        instance_type: str = DEFAULT_INSTANCE_TYPE,
        max_hours: int = 4,
        *,
        region: str | None = None,
        capacity_reservation_id: str | None = None,
        use_spot: bool | None = None,
        image_id: str | None = None,
        neuron_stack: str = "auto",
    ):
        """Initialize ephemeral ML instance manager.

        Args:
            instance_type (str): AWS instance type. Default: trn2.3xlarge (TorchNeuron).
                - Trainium2/3 (TorchNeuron by default): trn2.3xlarge, trn2.48xlarge
                - Trainium1 (PyTorch/XLA, cheaper): trn1.2xlarge, trn1.32xlarge
                - Inferentia2 (PyTorch/XLA): inf2.xlarge ... inf2.48xlarge
            max_hours (int): Maximum runtime in hours before automatic termination.
            region (str, optional): AWS region; defaults to your AWS config's region.
                A Capacity Block can only be used in the region it was bought in.
            capacity_reservation_id (str, optional): ``cr-...`` id of a purchased EC2
                Capacity Block to launch into.
            use_spot (bool, optional): ``None`` (default) means spot unless a Capacity
                Block is given; ``False`` means on-demand. Spot can't be combined with
                a Capacity Block.
            image_id (str, optional): AMI override; skips the SSM DLAMI lookup.
            neuron_stack (str): ``auto`` (TorchNeuron on trn2/trn3, XLA on trn1/inf2),
                ``torchneuron`` or ``xla`` (e.g. to run the XLA examples on Trn2).

        Raises:
            ValueError: If spot is requested together with a Capacity Block, or the
                requested Neuron stack doesn't fit the instance type.
            RuntimeError: If AWS EC2 client creation fails due to missing
                credentials or configuration issues.
        """
        if capacity_reservation_id and use_spot:
            raise ValueError(
                "Spot can't be combined with a Capacity Block: a --capacity-reservation-id "
                "launch uses the capacity-block market type"
            )
        if neuron_stack not in NEURON_STACKS:
            raise ValueError(
                f"neuron_stack must be one of {', '.join(NEURON_STACKS)}, got {neuron_stack!r}"
            )

        try:
            self.ec2 = boto3.client("ec2", region_name=region)
        except Exception as e:
            raise RuntimeError(f"Failed to create EC2 client: {e}") from e

        self.instance_type = instance_type
        self.max_hours = max_hours
        self.instance_id: str | None = None
        self.region: str = region or self.ec2.meta.region_name
        self.capacity_reservation_id = capacity_reservation_id
        self.use_spot = (
            use_spot if use_spot is not None else not capacity_reservation_id
        )
        self.image_id = image_id
        self._requested_stack = neuron_stack
        if neuron_stack != "auto":
            _ = self.neuron_stack  # fail fast on e.g. torchneuron + trn1

    @property
    def neuron_stack(self) -> str:
        """The PyTorch stack this launch sets up: ``torchneuron`` or ``xla``."""
        if self._requested_stack == "auto":
            return default_neuron_stack(self.instance_type)
        if self._requested_stack == "torchneuron" and not instance_family(
            self.instance_type
        ).startswith(TORCHNEURON_FAMILIES):
            raise ValueError(
                f"TorchNeuron is Trn2/Trn3 only; use the XLA stack on {self.instance_type}"
            )
        return self._requested_stack

    @property
    def market_type(self) -> str:
        """``capacity-block``, ``spot`` or ``on-demand``."""
        if self.capacity_reservation_id:
            return "capacity-block"
        return "spot" if self.use_spot else "on-demand"

    def build_user_data(self, experiment_name: str) -> str:
        """Build the boot script: auto-termination timer, experiment log, Neuron venv.

        The termination timer is armed first so it holds even if a later step fails. The
        instance is launched with ``InstanceInitiatedShutdownBehavior=terminate``, so the
        shutdown terminates it rather than leaving a stopped instance.

        Nothing torch-related is pip-installed: the DLAMI's venv already has a matched
        torch / torch-neuronx / neuronx-cc, and an unpinned reinstall can clobber it.
        """
        name = shlex.quote(experiment_name)
        if self.neuron_stack == "torchneuron":
            comment = "# TorchNeuron venv bundled with the multi-framework Neuron DLAMI"
            venv_glob = TORCHNEURON_VENV_GLOB
        else:
            comment = (
                "# PyTorch 2.9 / XLA venv bundled with the PyTorch 2.9 Neuron DLAMI"
            )
            venv_glob = XLA_VENV_GLOB
        venv_setup = (
            f"{comment} (name is SDK-versioned, so glob it)\n"
            'NEURON_VENV=""\n'
            f"for v in {venv_glob}; do\n"
            '    if [ -f "$v/bin/activate" ]; then NEURON_VENV="$v"; break; fi\n'
            "done\n"
        )

        return f"""#!/bin/bash
# Auto-termination timer: shut down (= terminate) after {self.max_hours} hours
shutdown -h +{int(self.max_hours * 60)}

# Log experiment details
echo "Experiment: "{name} > /home/ubuntu/experiment.log
echo "Started: $(date)" >> /home/ubuntu/experiment.log
echo "Auto-terminates: $(date -d '+{self.max_hours} hours')" >> /home/ubuntu/experiment.log
echo "Neuron stack: {self.neuron_stack}" >> /home/ubuntu/experiment.log

{venv_setup}if [ -n "$NEURON_VENV" ] && [ -f "$NEURON_VENV/bin/activate" ]; then
    . "$NEURON_VENV/bin/activate"
    echo "Neuron venv: $NEURON_VENV" >> /home/ubuntu/experiment.log
    # Interactive logins get the same venv
    echo ". $NEURON_VENV/bin/activate" >> /home/ubuntu/.bashrc
else
    echo "WARNING: Neuron venv not found; nothing activated" >> /home/ubuntu/experiment.log
fi

# Cost-tracker dependencies only (torch / torch-neuronx come with the venv)
pip install psutil boto3

# Run cost tracker in background
nohup python3 /home/ubuntu/track_cost.py > /home/ubuntu/cost_log.txt 2>&1 &
"""

    def build_launch_params(self, experiment_name: str) -> dict[str, Any]:
        """Build the ``ec2.run_instances`` keyword arguments (resolves the AMI)."""
        tags = [
            {"Key": "Name", "Value": f"ML-Experiment-{experiment_name}"},
            {"Key": "AutoTerminate", "Value": "true"},
            {"Key": "MaxHours", "Value": str(self.max_hours)},
            {"Key": "ExperimentStart", "Value": datetime.now().isoformat()},
            {"Key": "NeuronStack", "Value": self.neuron_stack},
        ]
        params: dict[str, Any] = {
            "ImageId": self.get_neuron_ami(),
            "InstanceType": self.instance_type,
            "MinCount": 1,
            "MaxCount": 1,
            "UserData": self.build_user_data(experiment_name),
            "InstanceInitiatedShutdownBehavior": "terminate",
            "TagSpecifications": [{"ResourceType": "instance", "Tags": tags}],
        }

        if self.capacity_reservation_id:
            params["InstanceMarketOptions"] = {"MarketType": "capacity-block"}
            params["CapacityReservationSpecification"] = {
                "CapacityReservationTarget": {
                    "CapacityReservationId": self.capacity_reservation_id
                }
            }
            # A Capacity Block instance doesn't report its CapacityReservationId afterwards,
            # so tag it to keep the instance traceable to the block in cost reports.
            tags.append(
                {"Key": "CapacityReservationId", "Value": self.capacity_reservation_id}
            )
            az = self._capacity_block_az()
            if az:
                params["Placement"] = {"AvailabilityZone": az}
        elif self.use_spot:
            params["InstanceMarketOptions"] = {
                "MarketType": "spot",
                "SpotOptions": {
                    "SpotInstanceType": "one-time",
                    "InstanceInterruptionBehavior": "terminate",
                },
            }
        return params

    def _capacity_block_az(self) -> str | None:
        """Look up the Capacity Block's AZ (and report its window); None if it can't be read."""
        try:
            resp = self.ec2.describe_capacity_reservations(
                CapacityReservationIds=[self.capacity_reservation_id]
            )
        except ClientError as e:
            print(f"⚠️  Could not describe {self.capacity_reservation_id}: {e}")
            return None
        reservations = resp.get("CapacityReservations") or []
        if not reservations:
            return None
        reservation = reservations[0]
        state, end = reservation.get("State"), reservation.get("EndDate")
        if state and state != "active":
            print(
                f"⚠️  Capacity Block {self.capacity_reservation_id} is '{state}', not active; "
                "the launch fails until the block starts"
            )
        if end:
            print(
                f"⏳ Capacity Block ends {end}; AWS starts terminating its instances "
                "~30 min before that, so copy results off early"
            )
        az = reservation.get("AvailabilityZone")
        return az if isinstance(az, str) and az else None

    def launch(self, experiment_name: str) -> str:
        """Launch ephemeral ML instance with automatic termination.

        Args:
            experiment_name (str): Descriptive name for the experiment. Used for
                instance tagging, logging, and cost tracking.

        Returns:
            str: AWS instance ID of the launched instance.

        Raises:
            ValueError: If experiment_name is empty or whitespace-only.
            RuntimeError: If no Neuron DLAMI can be resolved for the region.
            botocore.exceptions.ClientError: For AWS API errors, e.g.
                InsufficientInstanceCapacity. For trn2/trn3 without a Capacity Block,
                Capacity Block guidance is printed before the error is re-raised.

        Note:
            The instance will terminate automatically after max_hours regardless
            of job status. Save results to S3 or EFS to prevent data loss.
        """
        if not experiment_name or not experiment_name.strip():
            raise ValueError("Experiment name cannot be empty")

        params = self.build_launch_params(experiment_name)
        try:
            response = self.ec2.run_instances(**params)
        except ClientError as e:
            print(f"❌ Failed to launch instance: {e}")
            if self._is_capacity_error(e):
                print(capacity_block_guidance(self.instance_type))
            raise
        except Exception as e:
            print(f"❌ Failed to launch instance: {e}")
            raise

        self.instance_id = response["Instances"][0]["InstanceId"]
        print(
            f"✅ Launched {self.instance_type} ({self.market_type}, {self.neuron_stack}) "
            f"instance: {self.instance_id}"
        )
        print(f"⏰ Will auto-terminate in {self.max_hours} hours")
        print(self._cost_line())
        return self.instance_id

    def _is_capacity_error(self, error: ClientError) -> bool:
        """True for a no-capacity error on a trn2/trn3 launch that wasn't into a Capacity Block."""
        code = error.response.get("Error", {}).get("Code", "")
        return (
            not self.capacity_reservation_id
            and instance_family(self.instance_type).startswith(TORCHNEURON_FAMILIES)
            and code in CAPACITY_ERROR_CODES
        )

    def _cost_line(self) -> str:
        """One-line cost note for the launch summary."""
        if self.market_type == "capacity-block":
            return "💰 Capacity Block: prepaid at purchase; terminating early doesn't refund it"
        rate = self.get_hourly_rate()
        if rate is None:
            return (
                f"💰 Estimated max cost: unknown (no {self.market_type} price on file for "
                f"{self.instance_type}; see https://aws.amazon.com/ec2/pricing/)"
            )
        return (
            f"💰 Estimated max cost: ${rate * self.max_hours:.2f} "
            f"(~${rate}/hr {self.market_type})"
        )

    def get_hourly_rate(self) -> float | None:
        """Approximate hourly price for this instance type and market, if the repo has one.

        Returns:
            Optional[float]: USD/hour from ``SPOT_PRICES`` (spot) or ``ON_DEMAND_PRICES``
                (on-demand). ``None`` for Capacity Block launches (prepaid per block, not per
                hour) and for instance types without a documented price. Prices are never
                guessed: an unknown price stays unknown.

        Examples:
            >>> launcher = EphemeralMLInstance("trn1.2xlarge")
            >>> launcher.get_hourly_rate()
            0.4
        """
        if self.market_type == "capacity-block":
            return None
        table = SPOT_PRICES if self.market_type == "spot" else ON_DEMAND_PRICES
        return table.get(self.instance_type)

    def get_neuron_ami(self) -> str:
        """Resolve the Neuron DLAMI for this instance type from SSM (or the image_id override).

        - trn2 / trn3 (TorchNeuron): the multi-framework DLAMI, which carries
          ``/opt/aws_neuronx_venv_torch_neuronx_*`` (``_2_14_3_1`` on 2.34; no PyTorch 2.9/XLA venv).
        - trn1 / inf2, or ``neuron_stack="xla"``: the PyTorch 2.9 DLAMI.

        Returns:
            str: AMI id.

        Raises:
            RuntimeError: If SSM has no DLAMI for this region.
            ValueError: If the instance type isn't a trn1/trn2/trn3/inf2 type.
        """
        if self.image_id:
            return self.image_id

        param = DLAMI_SSM_PARAMETERS[self.neuron_stack]
        hint = "Use a region with Neuron DLAMIs, or pass --image-id ami-..."
        try:
            ssm = boto3.client("ssm", region_name=self.region)
            value = ssm.get_parameter(Name=param)["Parameter"]["Value"]
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "error")
            raise RuntimeError(
                f"No Neuron DLAMI at SSM parameter {param} in region {self.region} ({code}). "
                f"{hint}"
            ) from e
        if not isinstance(value, str) or not value.startswith("ami-"):
            raise RuntimeError(
                f"SSM parameter {param} in region {self.region} returned no AMI id "
                f"({value!r}). {hint}"
            )
        return value


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        description="""
        Launch ephemeral machine learning instances with automatic cost control.

        This script creates self-terminating AWS instances optimized for ML research.
        The instances automatically terminate after a specified time limit to prevent
        runaway costs, a common issue in research environments.

        Defaults to trn2.3xlarge with TorchNeuron (Neuron SDK 2.33, public beta). Trn2
        capacity usually needs an EC2 Capacity Block: buy one, then pass
        --region and --capacity-reservation-id. trn1.2xlarge is the cheaper
        PyTorch/XLA option and is usually available on spot.

        Examples:
            # trn2.3xlarge (TorchNeuron) inside a purchased Capacity Block
            python ephemeral_instance.py --name bert-training --max-hours 4 \\
                --region ap-southeast-4 --capacity-reservation-id cr-...

            # Cheaper PyTorch/XLA option on spot
            python ephemeral_instance.py --name bert-xla --instance-type trn1.2xlarge

            # The tutorial's XLA examples on Trn2 (PyTorch 2.9 DLAMI instead of TorchNeuron)
            python ephemeral_instance.py --name ner-xla --neuron-stack xla \\
                --region ap-southeast-4 --capacity-reservation-id cr-...
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="""Experiment name for tagging and tracking. Use descriptive names
        like 'bert-climate-classification' or 'llama-inference-test' for easy
        identification in cost reports and instance management.""",
    )
    parser.add_argument(
        "--instance-type",
        type=str,
        default=DEFAULT_INSTANCE_TYPE,
        help="""AWS instance type. Trainium2 (TorchNeuron by default): trn2.3xlarge,
        trn2.48xlarge; capacity usually needs a Capacity Block. Trainium1 (PyTorch/XLA,
        cheaper): trn1.2xlarge (~$0.40/hr spot), trn1.32xlarge. Inferentia2 (PyTorch/XLA):
        inf2.xlarge (~$0.227/hr spot) to inf2.48xlarge. Default: %(default)s""",
    )
    parser.add_argument(
        "--max-hours",
        type=int,
        default=4,
        help="""Maximum runtime in hours before automatic termination.
        Recommendations:
        - 1-4 hours: Quick experiments and debugging
        - 4-8 hours: Standard training jobs
        - 8-24 hours: Large model training
        Safety limit: 168 hours (1 week)""",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="AWS region (default: your AWS config). Must match the Capacity Block's region.",
    )
    parser.add_argument(
        "--capacity-reservation-id",
        type=str,
        default=None,
        help="""Launch into this purchased EC2 Capacity Block (cr-...). Can't be combined
        with --spot. AWS starts terminating the instance ~30 min before the block ends.""",
    )
    market = parser.add_mutually_exclusive_group()
    market.add_argument(
        "--spot",
        dest="use_spot",
        action="store_const",
        const=True,
        default=None,
        help="Use spot (the default without --capacity-reservation-id).",
    )
    market.add_argument(
        "--on-demand",
        dest="use_spot",
        action="store_const",
        const=False,
        help="Use on-demand instead of spot.",
    )
    parser.add_argument(
        "--image-id",
        type=str,
        default=None,
        help="AMI override; skips the SSM lookup of the Neuron DLAMI.",
    )
    parser.add_argument(
        "--neuron-stack",
        choices=NEURON_STACKS,
        default="auto",
        help="""PyTorch stack: auto (TorchNeuron on trn2/trn3, PyTorch/XLA on trn1/inf2),
        torchneuron, or xla (PyTorch 2.9 DLAMI; e.g. the XLA examples on Trn2).
        Default: %(default)s""",
    )

    args = parser.parse_args(argv)
    if args.capacity_reservation_id and args.use_spot:
        parser.error("--spot can't be combined with --capacity-reservation-id")

    try:
        launcher = EphemeralMLInstance(
            args.instance_type,
            args.max_hours,
            region=args.region,
            capacity_reservation_id=args.capacity_reservation_id,
            use_spot=args.use_spot,
            image_id=args.image_id,
            neuron_stack=args.neuron_stack,
        )
        launcher.launch(args.name)
    except ValueError as e:
        parser.error(str(e))
    except RuntimeError as e:
        print(f"❌ {e}")
        return 1
    except ClientError:
        return 1  # launch() already printed the error (and any Capacity Block guidance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
