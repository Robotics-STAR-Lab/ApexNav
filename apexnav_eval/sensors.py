"""Use the same optical-frame transform for depth and object detections."""

import math

import cv2
import numpy as np


def intrinsics(sensor):
    if not sensor.normalize_depth or not 0 < sensor.hfov < 180:
        raise ValueError("Expected normalized perspective depth with a valid HFOV")
    # Habitat uses a pinhole camera with square pixels. VFOV is not HFOV * H / W.
    f = sensor.width / (2 * math.tan(math.radians(sensor.hfov) / 2))
    return [f, f, sensor.width / 2, sensor.height / 2, sensor.min_depth, sensor.max_depth]


def pose_from_obs(obs, pitch, height):
    x, y, z = map(float, obs["gps"])
    return [-z, -x, y, float(obs["compass"][0]), float(pitch), float(height)]


def project(depth, mask, pose, calibration):
    """Back-project an eroded instance mask into the planner's episode frame."""
    if depth.shape != mask.shape:
        raise ValueError("Depth and segmentation dimensions must match")
    x, y, z, yaw, pitch, height = pose
    fx, fy, cx, cy, near, far = calibration
    eroded = cv2.erode(mask.astype(np.uint8), None, iterations=1)
    v, u = np.nonzero((eroded != 0) & (depth > 0) & np.isfinite(depth))
    forward = depth[v, u] * (far - near) + near
    left = (cx - u) * forward / fx
    up = (cy - v) * forward / fy
    horizontal = forward * math.cos(pitch) - up * math.sin(pitch)
    return np.column_stack((
        x + horizontal * math.cos(yaw) - left * math.sin(yaw),
        y + horizontal * math.sin(yaw) + left * math.cos(yaw),
        z + height + forward * math.sin(pitch) + up * math.cos(pitch),
    )).astype(np.float32)


def observation_frame(obs, sensor, pitch, detections):
    depth = np.ascontiguousarray(obs["depth"].squeeze(-1), dtype=np.float32)
    if depth.shape != (sensor.height, sensor.width):
        raise ValueError("Depth image does not match the configured camera")
    pose = pose_from_obs(obs, pitch, sensor.position[1])
    calibration = intrinsics(sensor)
    objects = []
    for score, label, mask in detections:
        cloud = project(depth, mask, pose, calibration)
        if len(cloud):
            objects.append((float(score), int(label), cloud))
    return pose, depth, objects, calibration
