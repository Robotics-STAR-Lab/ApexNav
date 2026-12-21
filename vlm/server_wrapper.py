import base64
import binascii
import random
import time
from typing import Any, Dict

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, request


class ServerMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def process_payload(self, payload: dict) -> dict:
        raise NotImplementedError


def host_model(model: Any, name: str, port: int = 5000) -> None:
    """
    Hosts a model as a REST API using Flask.
    """
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(model=name, ready=True)

    @app.route(f"/{name}", methods=["POST"])
    def process_request() -> Dict[str, Any]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Request body must be a JSON object"), 400
        try:
            return jsonify(model.process_payload(payload))
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify(error=str(exc)), 400

    # Model objects are generally backed by a single GPU context.  Serializing
    # requests here prevents Flask's development server from entering inference
    # concurrently when multiple clients are active.
    app.run(host="127.0.0.1", port=port, threaded=False)


def bool_arr_to_str(arr: np.ndarray) -> str:
    """Converts a boolean array to a string."""
    bool_array = np.asarray(arr, dtype=np.bool_)
    return base64.b64encode(bool_array.tobytes()).decode("ascii")


def str_to_bool_arr(s: str, shape: tuple) -> np.ndarray:
    """Converts a string to a boolean array."""
    if not isinstance(shape, tuple) or not shape or any(int(v) < 0 for v in shape):
        raise ValueError(f"Invalid mask shape: {shape!r}")
    try:
        bytes_ = base64.b64decode(s, validate=True)
    except (binascii.Error, TypeError) as exc:
        raise ValueError("Mask payload is not valid base64") from exc
    expected = int(np.prod(shape, dtype=np.int64))
    if len(bytes_) != expected:
        raise ValueError(
            f"Mask payload has {len(bytes_)} values, expected {expected} for shape {shape}"
        )
    return np.frombuffer(bytes_, dtype=np.bool_).reshape(shape)


def image_to_str(img_np: np.ndarray, quality: float = 90.0) -> str:
    if not isinstance(img_np, np.ndarray) or img_np.ndim not in (2, 3):
        raise ValueError("Image must be a 2D or 3D numpy array")
    if img_np.ndim == 3:
        if img_np.shape[2] != 3:
            raise ValueError("Expected RGB image")
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    quality_int = max(0, min(100, int(quality)))
    retval, buffer = cv2.imencode(
        ".jpg", img_np, [int(cv2.IMWRITE_JPEG_QUALITY), quality_int]
    )
    if not retval:
        raise ValueError("OpenCV could not encode the image")
    return base64.b64encode(buffer).decode("ascii")


def str_to_image(img_str: str) -> np.ndarray:
    try:
        img_bytes = base64.b64decode(img_str, validate=True)
    except (binascii.Error, TypeError) as exc:
        raise ValueError("Image payload is not valid base64") from exc
    img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_np = cv2.imdecode(img_arr, cv2.IMREAD_ANYCOLOR)
    if img_np is None:
        raise ValueError("OpenCV could not decode the image")
    return cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB) if img_np.ndim == 3 else img_np


def send_request(url: str, retries: int = 3, **kwargs: Any) -> dict:
    """Send one model request with bounded retries and useful errors."""
    if retries < 1:
        raise ValueError("retries must be at least 1")
    last_error = None
    for attempt in range(retries):
        try:
            return _send_request(url, **kwargs)
        except (OSError, requests.RequestException, TimeoutError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                delay = min(5.0, 0.5 * (2**attempt)) + random.random() * 0.25
                print(f"Error: {exc}. Retrying in {delay:.2f} seconds...")
                time.sleep(delay)
    raise RuntimeError(f"Request to {url} failed after {retries} attempts") from last_error


def _send_request(url: str, **kwargs: Any) -> dict:
    # Each GPU server already handles one request at a time. Client-side lock
    # files could outlive a crashed process or be stolen by a concurrent retry.
    payload = {
        key: image_to_str(value, quality=kwargs.get("quality", 90))
        if isinstance(value, np.ndarray) else value
        for key, value in kwargs.items()
    }
    response = requests.post(url, json=payload, timeout=(3, 20))
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object from the model server")
    return result
