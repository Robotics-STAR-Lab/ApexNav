"""Regression tests for the continuous Habitat demo. No ROS master or GPU required."""

import math
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from basic_utils.object_point_cloud_utils.projection import intrinsics, pose_from_obs, project
from habitat2ros.motion import VelocityCommand, measured_twist
from real_world_test_example.camera import depth_image, image_message, rgb_image


class ContinuousTests(unittest.TestCase):
    def test_camera_and_world_frame(self):
        path = Path(__file__).resolve().parents[1] / "real_world_test_example/config/real_world_test.yaml"
        sensor = OmegaConf.load(path).habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
        calibration = intrinsics(sensor)
        self.assertAlmostEqual(calibration[0], calibration[1])
        obs = dict(gps=[0, 0.3, 0], compass=[0])
        pose = pose_from_obs(obs, 0, sensor.position[1])
        mask = np.zeros((480, 640), np.uint8)
        mask[239:242, 319:322] = 1
        depth = np.full(mask.shape, .4, np.float32)
        np.testing.assert_allclose(project(depth, mask, pose, calibration), [[2, 0, 1.18]], atol=1e-6)
        for invalid in (0, np.nan, np.inf):
            depth[240, 320] = invalid
            self.assertEqual(project(depth, mask, pose, calibration).shape, (0, 3))

    def test_metric_and_normalized_inputs(self):
        for pixels, encoding in ((np.array([[1000, 2000, 0]], ">u2"), "16UC1"),
                                 (np.array([[1, 2, np.nan]], ">f4"), "32FC1")):
            msg = Obj(height=1, width=3, encoding=encoding, step=pixels.nbytes + 2,
                      data=pixels.tobytes() + bytes(2), is_bigendian=True)
            with self.assertRaises(ValueError):
                depth_image(msg)
            normalized = depth_image(msg, metric=True, max_depth=5)
            output = image_message(Obj, "stamp", normalized, "32FC1")
            self.assertEqual(output.header, "stamp")
            np.testing.assert_allclose(depth_image(output), [[.2, .4, 0]])

    def test_bgr_padding(self):
        msg = Obj(encoding="bgr8", height=2, width=1, step=4, data=bytes(range(8)))
        np.testing.assert_equal(rgb_image(msg), [[[2, 1, 0]], [[6, 5, 4]]])

    def test_displacement_and_wrap(self):
        first = dict(gps=[0, 0, 0], compass=[math.pi - .01])
        last = dict(gps=[0, 0, .1], compass=[-math.pi])
        np.testing.assert_allclose(measured_twist(first, last, .5), [.2, 0, .02], atol=1e-7)
        self.assertEqual(measured_twist(first, first, .5), (0, 0, 0))

    @patch("habitat2ros.motion.time.monotonic")
    def test_expiry_and_invalid_command(self, clock):
        command = VelocityCommand(.5)
        clock.return_value = 2
        msg = Obj(linear=Obj(x=.3), angular=Obj(z=.2))
        command.receive(msg)
        self.assertEqual(command.read(), (.3, .2))
        clock.return_value = 2.5
        self.assertEqual(command.read(), (0, 0))
        msg.linear.x = float("nan")
        command.receive(msg)
        self.assertIsNotNone(command.sample)  # An invalid command must not restart the sweep.
        self.assertEqual(command.read(), (0, 0))
