"""Drive only a test trajectory server in an isolated ROS domain with no hardware connected."""

import math
import time
import unittest

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from std_msgs.msg import Empty, Float32
from trajectory_manager.msg import PolyTraj


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("apexnav_trajectory_test")
        cls.odom = cls.node.create_publisher(Odometry, "odometry", 10)
        cls.traj = cls.node.create_publisher(PolyTraj, "trajectory", 10)
        cls.angle = cls.node.create_publisher(Float32, "/traj_server/target_angle", 10)
        cls.stop = cls.node.create_publisher(Empty, "/traj_server/stop", 10)
        cls.cmd = []
        cls.sub = cls.node.create_subscription(
            Twist, "cmd_vel", lambda msg: cls.cmd.append((msg.linear.x, msg.angular.z)), 10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            pubs = (cls.odom, cls.traj, cls.angle, cls.stop)
            if all(p.get_subscription_count() for p in pubs) and cls.sub.get_publisher_count():
                return
            rclpy.spin_once(cls.node, timeout_sec=0.05)
        raise TimeoutError("Trajectory server is unavailable")

    @classmethod
    def tearDownClass(cls):
        cls.stop.publish(Empty())
        cls.node.destroy_node()
        rclpy.shutdown()

    def wait(self, seconds, odom=False):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if odom:
                msg = Odometry()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.pose.pose.orientation.w = 1.0
                self.odom.publish(msg)
            rclpy.spin_once(self.node, timeout_sec=0.02)
        for v, w in self.cmd:
            self.assertTrue(math.isfinite(v) and 0 <= v <= 0.6)
            self.assertTrue(math.isfinite(w) and abs(w) <= 1.2)

    def setUp(self):
        self.stop.publish(Empty())
        self.wait(0.1)
        self.cmd.clear()

    def straight(self):
        return PolyTraj(start_time=self.node.get_clock().now().to_msg(), traj_id=7, order=7,
                        duration=[2.0], coef_x=[0.0] * 6 + [0.4, 0.0],
                        coef_y=[0.0] * 8, coef_z=[0.0] * 8)

    def test_missing_and_invalid_odometry(self):
        self.wait(0.65)
        self.angle.publish(Float32(data=1.0))
        self.wait(0.15)
        self.assertFalse(any(v or w for v, w in self.cmd))
        msg = Odometry()
        msg.pose.pose.position.x = float("nan")
        self.odom.publish(msg)
        self.wait(0.1)
        self.assertEqual(self.cmd[-1], (0, 0))

    def test_rotation_and_stop(self):
        self.wait(0.1, True)
        self.angle.publish(Float32(data=-2.0))
        self.wait(0.2, True)
        self.assertTrue(any(v == 0 and w < 0 for v, w in self.cmd))
        self.stop.publish(Empty())
        self.wait(0.15, True)
        self.assertEqual(self.cmd[-1], (0, 0))
        self.cmd.clear()
        self.wait(0.15, True)
        self.assertFalse(any(v or w for v, w in self.cmd))

    def test_invalid_trajectory(self):
        for field, value in [("duration", []), ("coef_y", [0.0]), ("coef_z", []),
                             ("duration", [float("nan")]), ("duration", [0.0]),
                             ("coef_x", [float("inf")] * 8), ("order", 6)]:
            msg = self.straight()
            setattr(msg, field, value)
            self.traj.publish(msg)
            self.wait(0.08, True)
        self.assertFalse(any(v or w for v, w in self.cmd))

    def test_straight_then_odometry_loss(self):
        self.wait(0.12, True)
        self.traj.publish(self.straight())
        self.wait(0.35, True)
        self.assertTrue(any(v > 0 and abs(w) < 1e-3 for v, w in self.cmd))
        self.wait(0.72)
        self.assertEqual(self.cmd[-1], (0, 0))
        self.cmd.clear()
        self.wait(0.1, True)
        self.assertFalse(any(v or w for v, w in self.cmd))


if __name__ == "__main__":
    unittest.main()
