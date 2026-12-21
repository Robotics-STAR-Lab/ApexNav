"""ROS 2 Jazzy side of the Habitat step bridge. Run with python3 -m habitat2ros.step_bridge."""

import argparse
import math
import os
from pathlib import Path
import socket
import stat

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2, PointField
from tf_transformations import quaternion_from_euler

from plan_env.srv import PlanStep
from .protocol import receive, send


def odometry(stamp, xyz, angles, child):
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = "world"
    msg.child_frame_id = child
    msg.pose.pose.position = Point(x=xyz[0], y=xyz[1], z=xyz[2])
    x, y, z, w = map(float, quaternion_from_euler(*angles))
    msg.pose.pose.orientation = Quaternion(x=x, y=y, z=z, w=w)
    return msg


def request_from_frame(stamp, meta, data):
    height, width = meta["shape"]
    n = width * height
    if min(height, width) <= 0 or n > data.size or not np.isfinite(data).all():
        raise ValueError("Invalid depth or point cloud array")
    if data[:n].min() < 0 or data[:n].max() > 1:
        raise ValueError("Habitat depth must be normalized to [0, 1]")
    req = PlanStep.Request()
    req.episode, req.step = meta["episode"], meta["step"]
    req.itm_score = float(meta["itm"])
    req.confidence_threshold = float(meta["threshold"])
    req.intrinsics = list(map(float, meta["intrinsics"]))
    x, y, z, yaw, pitch, sensor_height = map(float, meta["pose"])
    req.odom = odometry(stamp, (x, y, z), (0, 0, yaw), "base_link")
    req.camera = odometry(stamp, (x, y, z + sensor_height),
                          (pitch + math.pi / 2, math.pi, yaw + math.pi / 2), "camera_optical")
    req.depth = Image(height=height, width=width, step=width * 4, encoding="32FC1")
    req.depth.header.stamp = stamp
    req.depth.header.frame_id = "camera_optical"
    req.depth.data = data[:n].tobytes()
    for score, label, count in meta["objects"]:
        if count <= 0 or n + count * 3 > len(data) or not (0 <= score <= 1 and 0 <= label < 5):
            raise ValueError("Invalid detection")
        cloud = PointCloud2(height=1, width=count, is_dense=True, point_step=12, row_step=count * 12)
        cloud.header.stamp = stamp
        cloud.header.frame_id = "world"
        cloud.fields = [PointField(name=axis, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                        for i, axis in enumerate("xyz")]
        cloud.data = data[n:n + count * 3].tobytes()
        n += count * 3
        req.objects.point_clouds.append(cloud)
        req.objects.confidence_scores.append(float(score))
        req.objects.label_indices.append(int(label))
    if n != len(data):
        raise ValueError("Unexpected trailing data")
    return req


def call(node, client, conn, timeout):
    header, data = receive(conn)
    req = request_from_frame(node.get_clock().now().to_msg(), header, data)
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        client.remove_pending_request(future)
        raise TimeoutError(f"plan_step timed out after {timeout}s")
    result = future.result()
    return {name: getattr(result, name) for name in result.get_fields_and_field_types()}


def serve(node, path, timeout):
    client = node.create_client(PlanStep, "plan_step")
    if not client.wait_for_service(timeout_sec=timeout):
        raise TimeoutError("Start exploration.launch.py with synchronous_steps:=true")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise FileExistsError(path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError(f"Bridge already running on {path}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(1)
        server.settimeout(0.5)
        node.get_logger().info(f"Ready on {path}")
        try:
            while rclpy.ok():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(timeout)
                    try:
                        result = call(node, client, conn, timeout)
                    except (EOFError, ConnectionError):
                        continue
                    except Exception as exc:
                        node.get_logger().error(f"Rejected frame: {exc!r}")
                        result = {"ok": False, "error": str(exc)}
                    try:
                        send(conn, result)
                    except ConnectionError:
                        continue
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30)
    opts = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("apexnav_step_bridge")
    try:
        serve(node, opts.socket, opts.timeout)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
