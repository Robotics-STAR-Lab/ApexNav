"""Decode ROS images with their actual row stride and byte order."""

import numpy as np


def rgb_image(msg):
    if msg.encoding.lower() not in ("rgb8", "bgr8"):
        raise ValueError(f"Expected rgb8 or bgr8, got {msg.encoding}")
    image = np.ndarray((msg.height, msg.width, 3), np.uint8, buffer=msg.data,
                       strides=(msg.step, 3, 1))
    return (image if msg.encoding.lower() == "rgb8" else image[:, :, ::-1]).copy()


def depth_image(msg, *, metric=False, max_depth=5.0):
    encoding = msg.encoding.upper()
    if encoding != "32FC1" and not (metric and encoding == "16UC1"):
        raise ValueError("Expected normalized 32FC1 or a configured metric_depth_topic")
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("f4" if encoding == "32FC1" else "u2"))
    depth = np.ndarray((msg.height, msg.width), dtype, buffer=msg.data,
                       strides=(msg.step, dtype.itemsize)).astype(np.float32)
    depth[~np.isfinite(depth) | (depth < 0)] = 0
    if metric:
        depth /= max_depth * (1000 if encoding == "16UC1" else 1)
        np.minimum(depth, 1, out=depth)
    elif np.any(depth > 1):
        raise ValueError("Depth exceeds 1. Use metric_depth_topic for a physical camera.")
    return depth


def image_message(image_type, header, pixels, encoding):
    pixels = np.ascontiguousarray(pixels, dtype="<f4" if encoding == "32FC1" else np.uint8)
    return image_type(header=header, height=pixels.shape[0], width=pixels.shape[1],
                      encoding=encoding, is_bigendian=0, step=pixels.strides[0],
                      data=pixels.tobytes())
