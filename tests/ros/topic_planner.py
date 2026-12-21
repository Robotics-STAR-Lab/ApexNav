"""Exercise the original topic interface in a dedicated, isolated ROS domain."""

import argparse
import math
import struct
import time
import unittest

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from trajectory_manager.msg import PolyTraj
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Empty, Float64, Int32

from habitat2ros.habitat_publisher import ROSPublisher, ROSPublisherNonNode
from params import ACTION, HABITAT_STATE, ROS_STATE


class Topics(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.node = ROSPublisher("apexnav_topic_test")
        self.sensor = ROSPublisherNonNode(self.node)
        self.states, self.actions, self.stops = [], [], []
        for topic, out in [("/ros/state", self.states), ("/habitat/plan_action", self.actions)]:
            self.node.create_subscription(Int32, topic, self.capture(out), 10)
        self.node.create_subscription(Empty, "/traj_server/stop", self.stops.append, 10)
        self.trajectories, self.commands, self.maps = [], [], []
        self.node.create_subscription(PointCloud2, "/grid_map/depth_cloud", self.capture_map, 10)
        self.node.create_subscription(PolyTraj, "/planning/trajectory", self.trajectories.append, 10)
        self.node.create_subscription(Twist, "/cmd_vel", self.commands.append, 10)
        self.threshold = self.node.create_publisher(Float64, "/detector/confidence_threshold", 10)
        self.state = self.node.create_publisher(Int32, "/habitat/state", 10)
        self.trigger = self.node.create_publisher(PoseStamped, "/move_base_simple/goal", 10)
        self.goal = self.node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.wait(lambda: self.states and self.threshold.get_subscription_count() and
                  self.sensor.odom_pub.get_subscription_count() and self.state.get_subscription_count()
                  and self.trigger.get_subscription_count(), timeout=12)

    @staticmethod
    def capture(out):
        return lambda msg: out.append(msg.data)

    def capture_map(self, msg):
        self.maps.append((msg.header.stamp, msg.width))
        if msg.width:
            self.corner = struct.unpack_from(">fff" if msg.is_bigendian else "<fff", msg.data)

    def tearDown(self):
        self.node.destroy_node()
        rclpy.shutdown()

    def wait(self, condition, timeout=3):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if condition():
                return
        self.fail(f"No expected response, last states {self.states[-6:]} actions {self.actions[-6:]}")

    def send_frame(self, yaw=0.0):
        return self.sensor.habitat_publish_ros_topic({
            "depth": np.full((480, 640, 1), 0.6, dtype=np.float32),
            "rgb": np.zeros((480, 640, 3), dtype=np.uint8),
            "gps": np.zeros(3), "compass": np.array([yaw]), "camera_pitch": 0.0,
        })

    def ready(self):
        self.states.clear()
        # Sensor publishers use BEST_EFFORT. Discovery after reset can lag
        # behind odometry, so wait for actual map readiness under a deadline.
        next_send = 0.0

        def waiting_for_trigger():
            nonlocal next_send
            if ROS_STATE.WAIT_TRIGGER in self.states:
                return True
            if time.monotonic() >= next_send:
                self.threshold.publish(Float64(data=0.5))
                self.send_frame()
                next_send = time.monotonic() + 0.10
            return False

        self.wait(waiting_for_trigger, timeout=8)

    def check_requires_map(self):
        if continuous:
            self.wait(lambda: self.goal.get_subscription_count())
        self.states.clear()
        # Drain startup messages as well. The state timer can be faster than DDS discovery.
        until = time.monotonic() + 0.35
        next_send = 0.0
        while time.monotonic() < until:
            if time.monotonic() >= next_send:
                self.threshold.publish(Float64(data=0.5))
                self.sensor.publish_robot_odom(self.node.get_clock().now().to_msg(), np.zeros(3), 0.0)
                next_send = time.monotonic() + 0.10
            rclpy.spin_once(self.node, timeout_sec=0.02)
            self.assertNotIn(ROS_STATE.WAIT_TRIGGER, self.states)
        self.assertGreaterEqual(len(self.states), 5)
        self.assertFalse(self.trajectories)

    def integrate_heading(self, yaw):
        self.wait(lambda: self.sensor.depth_pub.get_subscription_count()
                  and self.sensor.pose_pub.get_subscription_count())
        self.maps.clear()
        stamps = []
        next_send = 0.0

        def processed():
            nonlocal next_send
            if any(stamp in stamps and width > 0 for stamp, width in self.maps):
                return True
            if time.monotonic() >= next_send:
                stamps.append(self.send_frame(yaw))
                next_send = time.monotonic() + 0.10
            return False

        self.wait(processed)

    def check_simulation_camera(self):
        # The first sampled pixel is (2, 2). Habitat's 79 degree pinhole camera
        # has square pixels and reports normalized axial Z, not Euclidean range.
        self.integrate_heading(0.0)
        depth = 0.6 * 5.0
        focal = 320 / math.tan(math.radians(79 / 2))
        expected = [depth, 318 * depth / focal, self.sensor.sensor_height + 238 * depth / focal]
        np.testing.assert_allclose(self.corner, expected, atol=1e-4)

    def check_straight_goal(self):
        # Exercise kinodynamic search -> MINCO -> MPC, followed by a lost odometry feed.
        self.wait(lambda: self.goal.get_subscription_count())
        # Require a nonempty cloud from this episode at every heading.
        for yaw in np.linspace(-2 * np.pi, 0, 13):
            self.integrate_heading(yaw)
        goal = PoseWithCovarianceStamped()
        goal.pose.pose.position.x = 1.0
        goal.pose.pose.orientation.w = 1.0
        self.goal.publish(goal)
        self.wait(lambda: self.trajectories)
        traj = self.trajectories[0]
        self.assertEqual(traj.order, 7)
        self.assertTrue(len(traj.duration) and all(t > 0 for t in traj.duration))
        self.assertTrue(np.isfinite(traj.duration).all())
        for coeffs in (traj.coef_x, traj.coef_y, traj.coef_z):
            self.assertEqual(len(coeffs), 8 * len(traj.duration))
            self.assertTrue(np.isfinite(coeffs).all())
        self.wait(lambda: any(t.linear.x > 1e-4 for t in self.commands))
        self.commands.clear()
        self.wait(lambda: self.commands and self.commands[-1].linear.x == 0.0
                  and self.commands[-1].angular.z == 0.0 and self.states[-1] == ROS_STATE.INIT)

    def test_planner(self):
        self.check_requires_map()
        self.ready()
        if continuous:
            # A zero quaternion and invalid coordinates must not enter the optimizer.
            goal = PoseWithCovarianceStamped()
            goal.pose.pose.position.x = float("nan")
            goal.pose.pose.orientation.w = 0.0
            self.goal.publish(goal)
            self.states.clear()
            self.wait(lambda: self.stops and ROS_STATE.INIT in self.states)
            self.ready()
            before = len(self.stops)
            bad = Odometry()
            bad.pose.pose.position.x = float("nan")
            self.sensor.odom_pub.publish(bad)
            self.wait(lambda: len(self.stops) > before and self.states[-1] == ROS_STATE.INIT)
        else:
            self.check_simulation_camera()
            self.trigger.publish(PoseStamped())
            self.wait(lambda: self.actions and self.states[-1] == ROS_STATE.WAIT_ACTION_FINISH)
            self.assertEqual(self.actions, [ACTION.TURN_DOWN])
            self.state.publish(Int32(data=HABITAT_STATE.ACTION_FINISH))
            self.wait(lambda: len(self.actions) == 2)
            self.assertEqual(self.actions[-1], ACTION.TURN_LEFT)

        self.states.clear()
        self.state.publish(Int32(data=HABITAT_STATE.EPISODE_FINISH))
        self.wait(lambda: ROS_STATE.INIT in self.states)
        self.ready()
        if continuous:
            self.check_straight_goal()
        else:
            self.actions.clear()
            self.trigger.publish(PoseStamped())
            self.wait(lambda: self.actions)
            self.assertEqual(self.actions, [ACTION.TURN_DOWN])


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--continuous", action="store_true")
    opts, other = args.parse_known_args()
    continuous = opts.continuous
    unittest.main(argv=[__file__, *other])
