"""Helpers for training on AWS (new in ThinkForge).

Two things matter on a rented cloud GPU:

  1. The machine's disk is deleted when the instance is terminated, so
     checkpoints are copied to S3 (AWS's file storage) as they are saved.
  2. A cheap "Spot" instance can be taken back by AWS with a two-minute
     warning. Training asks AWS whether a warning has been issued and, if so,
     saves its state and stops so a new instance can continue.

Everything here is optional and does nothing unless switched on in the config.
The AWS command-line tool is used for S3, so no extra Python package is needed.
"""

import subprocess
import urllib.error
import urllib.request
from pathlib import Path

# Every AWS instance can reach this address to ask about itself.
INSTANCE_METADATA_URL = "http://169.254.169.254"

# Never send these requests through a proxy.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def spot_interruption_pending(
    base_url: str = INSTANCE_METADATA_URL, timeout: float = 1.0
) -> bool:
    """True if AWS has announced it will take this Spot instance back.

    Returns False when there is no warning, and also when this is not an AWS
    machine or the question cannot be asked, so it is always safe to call.
    """
    try:
        token_request = urllib.request.Request(
            f"{base_url}/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with _opener.open(token_request, timeout=timeout) as response:
            token = response.read().decode()

        # This address answers "404 not found" until a warning is issued.
        action_request = urllib.request.Request(
            f"{base_url}/latest/meta-data/spot/instance-action",
            headers={"X-aws-ec2-metadata-token": token},
        )
        with _opener.open(action_request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _s3_copy(source: str, destination: str) -> bool:
    try:
        result = subprocess.run(
            ["aws", "s3", "cp", source, destination, "--only-show-errors"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print("\rS3 copy skipped: the 'aws' command is not installed")
        return False
    if result.returncode != 0:
        print(f"\rS3 copy failed: {result.stderr.strip()}")
        return False
    return True


def upload_to_s3(path, s3_uri: str) -> bool:
    """Copy a file to s3_uri (for example "s3://my-bucket/run1").

    A failed upload prints a message and returns False. It never stops
    training, because the local file is still there.
    """
    if not s3_uri:
        return False
    path = Path(path)
    return _s3_copy(str(path), f"{s3_uri.rstrip('/')}/{path.name}")


def download_from_s3(path, s3_uri: str) -> bool:
    """Fetch a file saved by upload_to_s3. Returns True if it now exists."""
    if not s3_uri:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return _s3_copy(f"{s3_uri.rstrip('/')}/{path.name}", str(path)) and path.exists()
