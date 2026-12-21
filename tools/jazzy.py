#!/usr/bin/env python3
"""Build, test, or run a ROS 2 Jazzy planner without mixing ROS and Habitat ABIs."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

if __package__:
    from .local_processes import start_models, stop_container, stop_process, wait_until
    from .planner_sources import check_build
    from .prepare_hm3dv2 import check
else:
    from local_processes import start_models, stop_container, stop_process, wait_until
    from planner_sources import check_build
    from prepare_hm3dv2 import check


REPO = Path(__file__).resolve().parents[1]


def container(stack, args, run, mode):
    name = "apexnav-" + run.name
    cmd = [
        "docker", "run", "--rm", "--init", "--network", "none", "--name", name,
        "--user", f"{os.getuid()}:{os.getgid()}", "--shm-size", "1g",
        "-v", f"{REPO}:/ws", "-v", f"{run}:/run/apexnav", "-w", "/ws",
        args.image, "bash", "tools/jazzy_container.sh", mode,
    ]
    child = subprocess.Popen(cmd, start_new_session=True)
    stack.callback(stop_container, child, name)
    return child


def simulate(args, extra, run):
    scene = [] if args.all_scenes else [
        v for scene in (args.scene or ["GLAQ4DNUx5U"]) for v in ("--scene", scene)]
    with ExitStack() as stack:
        planner = container(stack, args, run, "serve-existing" if args.no_build else "serve")
        path = run / "plan.sock"
        wait_until(path.is_socket, [("ROS container", planner)], 1800, "planner socket")
        if args.perception == "models":
            print("Checking model services", flush=True)
            start_models(stack, args.root, run, args.reuse_models)
        env = dict(os.environ, PYTHONPATH=str(REPO), MAGNUM_LOG="quiet", HABITAT_SIM_LOG="quiet",
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        cmd = [args.root / "simenv/bin/python", "habitat_evaluation.py", "--dataset", "hm3dv2",
               "--socket", path, "--perception", args.perception, *scene, *extra]
        result = subprocess.Popen(cmd, cwd=REPO, env=env)
        stack.callback(stop_process, result)
        return result.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=["build", "test", "run"])
    parser.add_argument("--root", default=Path(os.environ.get(
        "APEXNAV_HOME", Path.home() / ".cache/apexnav-dev")), type=Path)
    parser.add_argument("--image", default="apexnav-jazzy:local")
    parser.add_argument("--no-build", action="store_true", help="Reuse the compiled ROS workspace")
    parser.add_argument("--reuse-models", action="store_true", help="Use existing local model services")
    parser.add_argument("--perception", choices=["models", "semantic"], default="models")
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--scene", action="append")
    scenes.add_argument("--all-scenes", action="store_true", help="Requires the licensed validation scenes")
    args, extra = parser.parse_known_args()
    args.root = args.root.resolve()
    if args.mode != "run" and extra:
        parser.error("Unexpected arguments " + " ".join(extra))
    if any(arg.split("=")[0] in ("--socket", "--dataset") for arg in extra):
        parser.error("This wrapper selects the planner socket and HM3Dv2 dataset")
    if args.mode == "build" and args.no_build:
        parser.error("--no-build applies to run and test")
    try:
        if args.mode == "run" and args.all_scenes:
            check(REPO / "data", require_all=True)
        if args.no_build:
            check_build(REPO)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    logs = args.root / "runs"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=logs))
    print(f"Runtime logs in {run}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.mode == "run":
        return simulate(args, extra, run)
    with ExitStack() as stack:
        return container(stack, args, run, "test-existing" if args.no_build else args.mode).wait()


if __name__ == "__main__":
    sys.exit(main())
