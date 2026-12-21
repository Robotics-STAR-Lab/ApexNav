"""Lifecycle for the local model servers and disposable planner containers."""

import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import urlopen


REPO = Path(__file__).resolve().parents[1]
MODELS = (
    ("blip2itm", "vlm.itm.blip2itm", 12182),
    ("gdino", "vlm.detector.grounding_dino", 12181),
    ("mobile_sam", "vlm.segmentor.sam", 12183),
    ("yolov7", "vlm.detector.yolov7", 12184),
)


def wait_until(ready, processes, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for name, child in processes:
            if child.poll() is not None:
                raise RuntimeError(f"{name} exited unexpectedly with code {child.returncode}")
        if ready():
            return
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {what}")


def stop_process(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def stop_container(child, name):
    if child.poll() is None:
        subprocess.run(["docker", "stop", "--time", "10", name], stdout=subprocess.DEVNULL)
    stop_process(child)


def healthy(name, port):
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as reply:
            status = json.load(reply)
        return status.get("ready") is True and status.get("model") == name
    except (OSError, ValueError, AttributeError):
        return False


def start_models(stack, root, run, reuse):
    env = dict(os.environ, TORCH_HOME=str(root / "torch"), HF_HOME=str(root / "huggingface"),
               TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", MKL_NUM_THREADS="2",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(map(str, [
        REPO, root / "lib", root / "MobileSAM", root / "GroundingDINO", root / "yolov7",
    ]))
    children = []
    for name, module, port in MODELS:
        if reuse:
            if not healthy(name, port):
                raise RuntimeError(f"Expected {name} on port {port}")
            continue
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} in use. To reuse all four servers use --reuse-models.")
        log = stack.enter_context((run / f"{name}.log").open("wb"))
        process = subprocess.Popen([root / "vlmenv/bin/python", "-u", "-m", module],
                                   env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        stack.callback(stop_process, process)
        children.append((name, process))
    wait_until(lambda: all(healthy(n, p) for n, _, p in MODELS), children, 240, "model services")
