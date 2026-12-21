import gzip
import json
import math
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Namespace
import unittest
from unittest.mock import patch

import numpy as np

from apexnav_eval.actions import execute
from apexnav_eval.perception import Perception
from apexnav_eval.results import episode_key, Run, save_json
from apexnav_eval.sensors import intrinsics, observation_frame, pose_from_obs, project
from basic_utils.dataset_labels import load_category_aliases, normalize_category
from habitat2ros import protocol
from params import ACTION


class Observations(unittest.TestCase):
    def test_pitch_follows_action_name(self):
        env = Namespace(step=lambda name: name)
        actions = {k: Namespace(tilt_angle=30) for k in ("look_up", "look_down")}
        down, angle = execute(env, ACTION.TURN_DOWN, 0, actions)
        self.assertEqual(down, "look_down")
        self.assertAlmostEqual(angle, -math.pi / 6)
        up, angle = execute(env, ACTION.TURN_UP, angle, actions)
        self.assertEqual(up, "look_up")
        self.assertAlmostEqual(angle, 0)
        self.assertEqual(execute(env, ACTION.STOP, angle, actions)[0], "stop")

    def test_square_pixels_and_rotated_projection(self):
        spec = Namespace(width=640, height=480, hfov=90, normalize_depth=True, min_depth=0, max_depth=5)
        np.testing.assert_allclose(intrinsics(spec), [320, 320, 320, 240, 0, 5])
        pose = pose_from_obs({"gps": [1, 2, -3], "compass": [math.pi / 2]}, -math.pi / 6, 1)
        mask = np.ones((3, 3))
        depth = np.zeros((3, 3), np.float32)
        depth[1, 1] = 0.4
        points = project(depth, mask, pose, [2, 2, 1, 1, 0, 5])
        np.testing.assert_allclose(points, [[3, math.sqrt(3) - 1, 2]], atol=1e-6)
        with self.assertRaises(ValueError):
            project(depth, mask[1:], pose, [2, 2, 1, 1, 0, 5])
        with self.assertRaises(ValueError):
            observation_frame({"depth": depth[..., None]}, spec, 0, [])

    def test_dataset_labels(self):
        self.assertEqual(load_category_aliases(), {})
        for key, expected in [("tv_monitor", "tv"), ("plant", "potted plant"), ("sofa", "couch")]:
            self.assertEqual(normalize_category(key, {}), expected)
        with TemporaryDirectory() as d:
            f = Path(d) / "val.json.gz"
            with gzip.open(f, "wt") as out:
                json.dump({"category_to_task_category_id": {"first": 0, "bad": -1}}, out)
            aliases = load_category_aliases(f)
            self.assertEqual(list(aliases), ["first"])

    def test_models_do_not_access_goals_or_semantic_image(self):
        config = Namespace(llm=Namespace(llm_answer_path="llm/answers/llm_answer_hm3d.txt",
                                         llm_response_path=None, llm_client="none"), detector=None, need_video=False)
        model = Perception(config, "hm3dv2", "models")
        model.reset(Namespace(object_category="bed"))
        rgb = np.zeros((4, 8, 3), np.uint8)
        with patch("vlm.utils.get_itm_message.get_itm_message_cosine", return_value=0.2), \
             patch("vlm.utils.get_object_utils.get_object", return_value=(rgb, [], [], [])):
            score, masks, _ = model.process({"rgb": rgb})
        self.assertEqual((score, masks), (0.2, []))
        self.assertEqual(model.threshold, 0.65)

    def test_diagnostic_mode_uses_only_target_instances(self):
        model = Perception(Namespace(llm=None), "hm3dv2", "semantic")
        model.reset(Namespace(object_category="chair", goals=[Namespace(object_id=3)]))
        score, masks, _ = model.process({"semantic": np.array([[[3], [5]]]), "rgb": None})
        self.assertEqual(score, -1)
        self.assertEqual(len(masks), 1)
        np.testing.assert_array_equal(masks[0][2], [[True, False]])


class FrameProtocol(unittest.TestCase):
    def setUp(self):
        self.a, self.b = socket.socketpair()
        self.b.settimeout(1)
        self.addCleanup(self.a.close)
        self.addCleanup(self.b.close)

    def test_roundtrip_non_contiguous_arrays(self):
        data = np.arange(24).reshape(4, 6)[:, ::2]
        protocol.send(self.a, {"frame": 17}, [data, data.T])
        header, received = protocol.receive(self.b)
        self.assertEqual(header, {"frame": 17})
        np.testing.assert_array_equal(received, np.r_[data.ravel(), data.T.ravel()])
        self.assertEqual(received.dtype, np.dtype("<f4"))

    def test_truncated(self):
        self.a.sendall(struct.pack("!II", 2, 4) + b"{}")
        self.a.shutdown(socket.SHUT_WR)
        with self.assertRaises(EOFError):
            protocol.receive(self.b)

    def test_reject_unbounded_or_unaligned_frames(self):
        for sizes in [(0, 0), (65537, 0), (5, 3), (5, 2 ** 31)]:
            self.a.sendall(struct.pack("!II", *sizes))
            with self.assertRaises(ValueError):
                protocol.receive(self.b)

    def test_reject_nonfinite_metadata(self):
        with self.assertRaises(ValueError):
            protocol.send(self.a, {"score": math.nan})


class ResumeTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.directory = Path(d.name)
        ep = Namespace(scene_id="a/b/scene.basis.glb", object_category="bed", episode_id=5,
                       start_position=[1, 2, 3], start_rotation=[0, 0, 0, 1])
        self.key = episode_key(ep)
        self.settings = {"dataset": "hm3dv2", "perception": "models", "count": 2}
        self.run = Run(self.directory, self.settings, resume=False)

    def test_only_complete_same_run_is_resumed(self):
        with self.assertRaises(RuntimeError):
            self.run.record(0, self.key, {"episode_over": False})
        self.run.record(0, self.key, dict(episode_over=True, success=1, spl=0.5, soft_spl=0.6,
                                          distance_to_goal=0.01, steps=28, collisions=0, end="success"))
        resume = Run(self.directory, self.settings, resume=True)
        self.assertTrue(resume.completed(0, self.key))
        self.assertFalse(resume.completed(1, self.key))
        self.assertEqual(resume.summary()["successes"], 1)
        with self.assertRaises(ValueError):
            resume.completed(0, dict(self.key, category="chair"))
        with self.assertRaises(ValueError):
            Run(self.directory, dict(self.settings, perception="semantic"), resume=True)
        with self.assertRaises(FileExistsError):
            Run(self.directory, self.settings, resume=False)

    def test_required_trace_cannot_be_lost_on_resume(self):
        settings = dict(self.settings, trace=True, video=True)
        folder = self.directory / "with_trace"
        run = Run(folder, settings, resume=False)
        run.record(0, self.key, dict(episode_over=True, success=1, spl=0.5, soft_spl=0.6,
                                     distance_to_goal=0.01, steps=1, collisions=0, end="success"))
        resumed = Run(folder, settings, resume=True)
        with self.assertRaisesRegex(ValueError, "trace"):
            resumed.completed(0, self.key)
        save_json(folder / "00000.trace.json", [{"action": "stop"}])
        with self.assertRaisesRegex(ValueError, "video"):
            resumed.completed(0, self.key)
        self.assertFalse(resumed.rows)

    def test_atomic_save(self):
        result = self.directory / "result.json"
        save_json(result, {"valid": 1})
        with self.assertRaises(ValueError):
            save_json(result, {"bad": math.nan})
        self.assertEqual(json.loads(result.read_text()), {"valid": 1})


if __name__ == "__main__":
    unittest.main()
