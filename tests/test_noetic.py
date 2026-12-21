"""Tests for evaluation semantics. These do not require a ROS master or GPU."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from basic_utils.episode import execute, selected_indices, wait_for_action
from basic_utils.object_point_cloud_utils.projection import intrinsics, pose_from_obs, project
from basic_utils.record_episode.read_record import read_record
from basic_utils.record_episode.results import episode_key, Run, source_fingerprint
from basic_utils.record_episode.write_record import write_record
from params import ACTION
from llm.answer_reader.answer_reader import read_answer


class Episodes(unittest.TestCase):
    def test_offline_hm3d_answers(self):
        with TemporaryDirectory() as d:
            response = Path(d) / "should-not-exist.txt"
            cache = Path(d) / "answers.txt"
            contents = "chair: ['couch', 0.5, 'everywhere']"
            cache.write_text(contents)
            offline = SimpleNamespace(llm_client="cache_only")
            self.assertEqual(read_answer(cache, response, "chair", offline),
                             (["couch"], "everywhere", 0.5))
            with self.assertRaisesRegex(ValueError, "No cached answer"):
                read_answer(cache, response, "missing", offline)
            self.assertFalse(response.exists())
            self.assertEqual(cache.read_text(), contents)

    def test_selection_is_zero_based(self):
        self.assertEqual(list(selected_indices(5, 0, 0)), [0])
        self.assertEqual(list(selected_indices(5, 2, 4)), [4])
        self.assertEqual(list(selected_indices(5, 2, -1)), [2, 3, 4])
        for cursor, single in [(0, 5), (0, -2), (5, -1)]:
            with self.assertRaises(ValueError):
                selected_indices(5, cursor, single)

    def test_named_actions_and_pitch(self):
        env = SimpleNamespace(step=lambda name: name, elapsed_steps=499)
        config = {key: SimpleNamespace(tilt_angle=30) for key in ["look_up", "look_down"]}
        # The final step must execute the actual action, even close to a timeout.
        self.assertEqual(execute(env, ACTION.MOVE_FORWARD, 0, config), ("move_forward", 0))
        name, pitch = execute(env, ACTION.TURN_DOWN, 0, config)
        self.assertEqual(name, "look_down")
        self.assertAlmostEqual(pitch, -math.pi / 6)
        self.assertEqual(execute(env, ACTION.TURN_UP, pitch, config), ("look_up", 0.0))
        self.assertEqual(execute(env, ACTION.STOP, 0, config), ("stop", 0))

    def test_bounded_wait_and_zero_action(self):
        running = lambda: False
        self.assertEqual(wait_for_action(Mock(side_effect=[None, ACTION.STOP]), running, 1), ACTION.STOP)
        with self.assertRaises(TimeoutError):
            wait_for_action(lambda: None, running, 0)
        with self.assertRaises(ValueError):
            wait_for_action(lambda: 10, running, 1)
        with self.assertRaises(InterruptedError):
            wait_for_action(lambda: None, lambda: True, 1)

    def test_body_height_and_rotated_projection(self):
        spec = SimpleNamespace(width=640, height=480, hfov=90, normalize_depth=True, min_depth=0, max_depth=5)
        np.testing.assert_allclose(intrinsics(spec), [320, 320, 320, 240, 0, 5])
        pose = pose_from_obs({"gps": [1, 2, -3], "compass": [math.pi / 2]}, -math.pi / 6, 1)
        mask = np.ones((3, 3))
        depth = np.zeros((3, 3), np.float32)
        depth[1, 1] = 0.4
        points = project(depth, mask, pose, [2, 2, 1, 1, 0, 5])
        np.testing.assert_allclose(points, [[3, math.sqrt(3) - 1, 2]], atol=1e-6)
        self.assertEqual(points.nbytes, 12)
        with self.assertRaises(ValueError):
            project(depth, mask[1:], pose, [2, 2, 1, 1, 0, 5])


class Checkpoints(unittest.TestCase):
    def test_fingerprint_without_local_setup_tools(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "habitat_evaluation.py").touch()
            params = root / "params.py"
            params.write_text("LIMIT = 500\n")
            initial = source_fingerprint(root)
            self.assertEqual(initial, source_fingerprint(root))
            params.write_text("LIMIT = 400\n")
            self.assertNotEqual(initial, source_fingerprint(root))

    def test_resume_latest_legacy_record(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "continue.txt"
            self.assertEqual(read_record(path)[0], 0)
            for n in [1, 2]:
                table = (f"| Total Success | {n} |\n| Total SPL | 0.8 |\n"
                         "| Total Soft SPL | 0.81 |\n| Total Distance to Goal | 0.12 |")
                write_record("scene", n, table, "ok", "bed", n, 5.25, path)
            self.assertEqual(read_record(path), (2, 2, 0.8, 0.81, 0.12, 0.0, 5.25))
            self.assertEqual(read_record(path, True)[0], 0)
            path.write_text("Scene ID: test\nTotal Success | 1")
            with self.assertRaises(ValueError):
                read_record(path)

    def test_incomplete_changed_or_mismatched_run(self):
        ep = SimpleNamespace(scene_id="a/scene.basis.glb", object_category="bed", episode_id=5,
                             start_position=[1, 2, 3], start_rotation=[0, 0, 0, 1])
        key = episode_key(ep)
        settings = dict(count=1, dataset="hm3dv2", perception="models")
        with TemporaryDirectory() as d:
            run = Run(d, settings, False)
            with self.assertRaises(RuntimeError):
                run.record(0, key, {"episode_over": False})
            self.assertFalse(run.completed(0, key))
            run.record(0, key, dict(episode_over=True, success=1, spl=0.7, soft_spl=0.68,
                                    distance_to_goal=0.03, steps=1, collisions=0, end="success"))
            resumed = Run(d, settings, True)
            self.assertTrue(resumed.completed(0, key))
            self.assertEqual(resumed.summary()["successes"], 1)
            ep.start_position = [1, 2, 4]
            with self.assertRaises(ValueError):
                resumed.completed(0, episode_key(ep))
            with self.assertRaises(ValueError):
                Run(d, dict(settings, count=2), True)


if __name__ == "__main__":
    unittest.main()
