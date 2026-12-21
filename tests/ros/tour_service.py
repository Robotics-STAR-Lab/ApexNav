"""Integration tests. Start lkh_mtsp_solver/tsp_node in the same ROS domain."""

import unittest

import rclpy
from lkh_mtsp_solver.srv import SolveTour


class TourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("apexnav_tour_test")
        cls.client = cls.node.create_client(SolveTour, "solve_tour")
        if not cls.client.wait_for_service(timeout_sec=10):
            raise TimeoutError("solve_tour is unavailable")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def solve(self, dimension, costs):
        future = self.client.call_async(SolveTour.Request(dimension=dimension, costs=costs))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5)
        self.assertTrue(future.done(), "Solver did not reply")
        return future.result()

    def test_invalid_input(self):
        for n, costs in [(2, [0] * 4), (4, [0] * 3), (3, [-1] * 9),
                         (3, [10000001] * 9), (65, [1] * (65 * 65))]:
            result = self.solve(n, costs)
            self.assertFalse(result.success)
            self.assertEqual(list(result.order), [])
            self.assertTrue(result.message)

    def test_independent_tours(self):
        for route in [[0, 1, 2], [0, 2, 1, 3], [0, 3, 1, 2], [0, 1, 2, 3, 4]] * 3:
            n = len(route)
            costs = [200] * (n * n)
            for i, origin in enumerate(route):
                costs[origin * n + route[(i + 1) % n]] = 1
            result = self.solve(n, costs)
            self.assertTrue(result.success, result.message)
            self.assertEqual(list(result.order), route[1:])


if __name__ == "__main__":
    unittest.main()
