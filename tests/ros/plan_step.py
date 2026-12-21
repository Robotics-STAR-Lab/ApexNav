"""Validate request ordering and retry behavior on an isolated synchronous planner."""

import secrets
import struct
import sys
import unittest

import numpy as np
import rclpy

from habitat2ros.step_bridge import request_from_frame
from plan_env.srv import PlanStep

from habitat2ros.protocol import Planner
from params import ACTION


class PlanStepTests(unittest.TestCase):
    def setUp(self):
        self.planner = Planner(socket_path, timeout=10)
        self.token = secrets.randbits(62) + 1

    def step(self, step, episode=None, depth=0.5, x=0.0, objects=()):
        return self.planner.step(
            self.token if episode is None else episode, step, [x, 0, 0, 0, 0, 0.88],
            np.full((48, 64), depth, np.float32), objects, 0.5, -1.0, [40, 40, 32, 24, 0, 5])

    def test_retry_requires_the_same_observation(self):
        # The bridge re-stamps a repeated request. Only that shared time may change.
        cloud = [(0.9, 0, np.array([[1.0, 0.0, 0.5]], dtype=np.float32))]
        original = self.step(0, objects=cloud)
        self.assertEqual(original, self.step(0, objects=cloud))
        for change in (dict(depth=0.4, objects=cloud), dict(x=0.25, objects=cloud), dict(objects=[]),
                       dict(objects=[(0.9, 0, np.array([[1.0, 0.0, 0.6]], dtype=np.float32))])):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.step(0, **change)
        self.assertEqual(original, self.step(0, objects=cloud))
        self.assertEqual(self.step(1)["action"], ACTION.TURN_LEFT)

    def test_invalid_frames_are_recoverable(self):
        with self.assertRaises(RuntimeError):
            self.step(0, episode=0)
        with self.assertRaises(RuntimeError):
            self.step(0, depth=1.2)
        with self.assertRaises(RuntimeError):
            self.step(0, x=1000)
        self.assertEqual(self.step(0)["action"], ACTION.TURN_DOWN)

    def test_bad_direct_request_cannot_retire_active_episode(self):
        self.assertEqual(self.step(0)["action"], ACTION.TURN_DOWN)
        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        node = rclpy.create_node("plan_step_input_test")
        self.addCleanup(node.destroy_node)
        client = node.create_client(PlanStep, "plan_step")
        self.assertTrue(client.wait_for_service(timeout_sec=10))

        def frame():
            meta = {"episode": self.token + 1, "step": 0, "pose": [0, 0, 0, 0, 0, 0.88],
                    "shape": [48, 64], "intrinsics": [40, 40, 32, 24, 0, 5], "itm": 0.2,
                    "threshold": 0.5, "objects": [[0.9, 0, 1]]}
            return request_from_frame(node.get_clock().now().to_msg(), meta,
                                      np.full(48 * 64 + 3, 0.5, np.float32))

        def reject(req):
            future = client.call_async(req)
            rclpy.spin_until_future_complete(node, future, timeout_sec=10)
            self.assertTrue(future.done())
            self.assertFalse(future.result().ok)
            self.assertTrue(future.result().error)

        req = frame()
        req.objects.point_clouds[0].fields.pop()
        reject(req)
        req = frame()
        req.objects.label_indices[0] = 5
        reject(req)
        req = frame()
        req.camera.header.stamp = node.get_clock().now().to_msg()
        req.camera.header.stamp.sec += 1
        reject(req)
        req = frame()
        struct.pack_into("f", req.depth.data, 0, float("nan"))
        reject(req)
        self.assertEqual(self.step(1)["action"], ACTION.TURN_LEFT)

    def test_retry_order_and_reset(self):
        a = self.step(0)
        self.assertEqual(a, self.step(0))
        self.assertEqual(a["action"], ACTION.TURN_DOWN)
        with self.assertRaises(RuntimeError):
            self.step(2)
        actions = [self.step(i)["action"] for i in range(1, 26)]
        self.assertEqual(actions, [ACTION.TURN_LEFT] * 12 + [ACTION.TURN_UP] + [ACTION.TURN_LEFT] * 12)
        with self.assertRaises(RuntimeError):
            self.step(1)
        self.assertEqual(self.step(0, self.token + 1)["action"], ACTION.TURN_DOWN)
        with self.assertRaises(RuntimeError):
            self.step(0)


if __name__ == "__main__":
    socket_path = sys.argv.pop(1)
    unittest.main()
