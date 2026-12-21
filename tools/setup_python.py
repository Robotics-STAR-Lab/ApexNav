#!/usr/bin/env python3
"""Set up isolated Habitat and optional inference environments on Linux x86-64."""

import argparse
import os
from pathlib import Path
import platform
import subprocess

from download import download
from prepare_hm3dv2 import prepare as prepare_hm3d


REPO = Path(__file__).resolve().parents[1]
SIM_BUILD = "habitat-sim-0.3.1-py3.9_headless_linux_3d6d67d6deae4ab2472cc84df7a3cef1503f606d.tar.bz2"


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def checkout(directory, repository, revision, offline):
    def git(*args):
        run("git", "-C", directory, *args)

    if not directory.exists() and not offline:
        directory.mkdir(parents=True)
        git("init", "--quiet")
        git("remote", "add", "origin", "https://github.com/" + repository + ".git")
    if not (directory / ".git").exists():
        raise FileNotFoundError(f"Expected {repository} checkout at {directory}")
    revision_cmd = ["git", "-C", directory, "rev-parse", "--verify", "HEAD"]
    head = subprocess.run(revision_cmd, capture_output=True, text=True).stdout.strip()
    if not head and not offline:
        git("fetch", "--depth", "1", "origin", revision)
        git("checkout", "--detach", "FETCH_HEAD")
        head = subprocess.check_output(revision_cmd, text=True).strip()
    if head != revision:
        raise RuntimeError(f"Expected {repository} at {revision} in {directory}, found {head!r}")


def environment(root, name, version, offline):
    venv = root / name
    python = venv / "bin/python"
    if not python.is_file():
        run("uv", "venv", *(["--offline"] if offline else []), "--python", version, venv)
    run(python, "-c", f"import sys; assert sys.version_info[:2] == {tuple(map(int, version.split('.')))}")
    args = ["uv", "pip", "install", "--python", python, "--no-deps", "-r",
            REPO / "requirements/jazzy" / (name + ".txt")]
    if offline:
        args.append("--offline")
        wheels = root / f"wheels{version}"
        if wheels.is_dir():
            args.extend(["--find-links", wheels])
    run(*args)
    run("uv", "pip", "check", "--python", python)
    return python


def simulation(root, offline):
    python = environment(root, "simenv", "3.9", offline)
    checkout(root / "habitat-lab", "facebookresearch/habitat-lab",
             "142616776544f918c19e7f0392b65cc8cc69fa13", offline)
    archive = download("https://conda.anaconda.org/aihabitat/linux-64/" + SIM_BUILD,
                       root / "sim.tar.bz2",
                       "2be134a85da0907525839decb298dec52c7f4cf8dfae0978880ba0451a33928a", offline)
    sim = root / "sim"
    packages = sim / "lib/python3.9/site-packages"
    egg = packages / "habitat_sim-0.3.1-py3.9-linux-x86_64.egg"
    if not egg.exists():
        sim.mkdir(exist_ok=True)
        run("tar", "-xjf", archive, "-C", sim, "--no-same-owner")
    paths = [packages, egg, root / "habitat-lab/habitat-lab"]
    pth = root / "simenv/lib/python3.9/site-packages/apex-habitat.pth"
    pth.write_text("".join(f"{p}\n" for p in paths))
    run(python, "-c", "import habitat_sim, habitat; print('Habitat imports OK')")
    prepare_hm3d(root / "data", root, offline)
    link = REPO / "data"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(root / "data", target_is_directory=True)
    elif link.resolve() != root / "data":
        print(f"Existing data directory kept at {link}. Use tools/prepare_hm3dv2.py --data {link}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get(
        "APEXNAV_HOME", Path.home() / ".cache/apexnav-dev")))
    parser.add_argument("--models", action="store_true", help="Also install the GPU model stack")
    parser.add_argument("--offline", action="store_true", help="Use cached dependencies")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("The pinned headless Habitat-Sim build requires Linux x86-64")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    simulation(root, args.offline)
    if args.models:
        from model_assets import CLIP_REVISION, install_weights
        environment(root, "liteenv", "3.10", args.offline)
        checkout(root / "CLIP", "ultralytics/CLIP", CLIP_REVISION, args.offline)
        install_weights(root / "data", args.offline)


if __name__ == "__main__":
    main()
