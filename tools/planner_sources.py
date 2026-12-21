"""Guard against stale colcon binaries when reusing a Jazzy workspace."""

import hashlib
from pathlib import Path
import sys


def fingerprint(root):
    digest = hashlib.sha256()
    for entry in sorted((root / "src").rglob("*")):
        if "__pycache__" in entry.parts or not entry.is_file() or entry.suffix == ".pyc":
            continue
        digest.update(entry.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(entry.read_bytes()).digest())
    return digest.hexdigest()


def check_build(root):
    stamp = root / "install/.apexnav-sources"
    if not stamp.is_file() or stamp.read_text().strip() != fingerprint(root):
        raise ValueError("No matching Jazzy build. Run 'python3 tools/jazzy.py build' "
                         "or omit --no-build before running the simulation.")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    if sys.argv[1:] == ["--verify"]:
        check_build(repo)
    else:
        print(fingerprint(repo))
