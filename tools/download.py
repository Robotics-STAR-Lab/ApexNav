"""Download pinned public dependencies with integrity checks and resumable transfers."""

import hashlib
import subprocess
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def download(url, target, sha256, offline=False):
    target = Path(target)
    if target.exists():
        if digest(target) != sha256:
            raise ValueError(f"Unexpected SHA256 for existing file {target}. Check it before replacing.")
        return target
    if offline:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".part")
    print(f"Downloading {target.name}", flush=True)
    args = [
        "curl", "--fail", "--show-error", "--location", "--proto", "=https",
        "--connect-timeout", "30", "--retry", "5", "--retry-delay", "3",
        "--speed-limit", "1024", "--speed-time", "120", "--output", str(pending), url,
    ]
    if not pending.exists() or digest(pending) != sha256:
        proc = subprocess.run(args + ["--continue-at", "-"])
        if proc.returncode == 33:  # Server does not support range requests.
            subprocess.run(args, check=True)
        else:
            proc.check_returncode()
        if digest(pending) != sha256:
            raise ValueError(f"Checksum mismatch for {pending}. Check the download before retrying.")
    pending.replace(target)
    return target
