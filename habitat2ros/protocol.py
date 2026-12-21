"""Local simulation protocol. Only JSON and little-endian float32 arrays cross processes."""

import json
import socket
import struct

import numpy as np


_HEADER = struct.Struct("!II")
_MAX_JSON = 64 * 1024
_MAX_ARRAYS = 64 * 1024 * 1024


def _read(sock, length):
    buf = bytearray(length)
    view = memoryview(buf)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Peer disconnected during a planning request")
        view = view[n:]
    return buf


def send(sock, meta, arrays=()):
    header = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    data = [memoryview(np.ascontiguousarray(a, dtype="<f4")).cast("B") for a in arrays]
    size = sum(map(len, data))
    if len(header) > _MAX_JSON or size > _MAX_ARRAYS:
        raise ValueError("Observation is too large")
    sock.sendall(_HEADER.pack(len(header), size) + header)
    for buf in data:
        sock.sendall(buf)


def receive(sock):
    size, nbytes = _HEADER.unpack(_read(sock, _HEADER.size))
    if not 0 < size <= _MAX_JSON or nbytes > _MAX_ARRAYS or nbytes % 4:
        raise ValueError("Invalid frame size")
    meta = json.loads(_read(sock, size))
    if not isinstance(meta, dict):
        raise ValueError("Invalid JSON header")
    return meta, np.frombuffer(_read(sock, nbytes), dtype="<f4")


class Planner:
    def __init__(self, path, timeout=45):
        self.path = str(path)
        self.timeout = timeout

    def step(self, episode, step, pose, depth, objects, threshold, itm, intrinsics):
        """Send one observation. Retrying a timed-out step uses the same idempotency key."""
        metadata = {
            "episode": episode, "step": step, "pose": pose, "shape": list(depth.shape),
            "intrinsics": intrinsics, "threshold": threshold, "itm": itm,
            "objects": [[float(score), int(label), len(xyz)] for score, label, xyz in objects],
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
            send(sock, metadata, [depth] + [xyz for _, _, xyz in objects])
            result, _ = receive(sock)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Missing planning result"))
        if (result.get("episode"), result.get("step")) != (episode, step):
            raise RuntimeError("Response does not match the current observation")
        if result["action"] not in range(6):
            raise ValueError("Planner returned an invalid Habitat action")
        return result
