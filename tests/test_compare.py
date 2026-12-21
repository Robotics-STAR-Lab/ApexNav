"""Cross-version metrics must refer to the same task, start pose and action sequence."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from apexnav_eval.results import Run, save_json
from apexnav_eval.verify import verify, verify_path
from tools.compare_runs import compare
from tools.planner_sources import check_build, fingerprint


class CompareRuns(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.before = Path(temporary.name) / "before"
        self.after = Path(temporary.name) / "after"
        self.settings = dict(dataset="hm3dv2", split="val", max_steps=3, success_distance=0.2,
                             first=2, available=3, count=1, perception="models")
        self.key = dict(scene="test", episode_id="2", start_hash="aa", category="bed")
        self.output = redirect_stdout(StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def record(self, directory, seq, traced=False, success=True, distance=None):
        run = Run(directory, dict(self.settings, trace=traced), resume=False)
        if distance is None:
            distance = 0.1 if success else 0.8
        row = dict(steps=len(seq), success=float(success), spl=float(success), soft_spl=0.9,
                   end="success" if success else "stop_outside_goal", collisions=0,
                   seconds=0.25, initial_distance=1.0, distance_to_goal=distance,
                   min_distance=distance, last_action=seq[-1], episode_over=True)
        if traced:
            save_json(directory / "00002.trace.json", [
                dict(action=action, step=step, collision=False, distance=distance, itm=0.4)
                for step, action in enumerate(seq, 1)
            ])
        else:
            row["actions"] = seq
        run.record(2, self.key, row)

    def test_strict_success_distance(self):
        self.record(self.before, ["stop"], success=False, distance=0.2)
        self.record(self.after, ["stop"], success=True, distance=0.2)
        verify(self.before)
        with self.assertRaisesRegex(ValueError, "STOP and distance"):
            verify(self.after)

    def test_failure_after_stop_inside_goal_is_inconsistent(self):
        self.record(self.before, ["stop"], success=False, distance=0.19)
        with self.assertRaisesRegex(ValueError, "STOP and distance"):
            verify(self.before)

    def test_different_trace_formats(self):
        self.record(self.before, ["turn_left", "stop"], success=False)
        self.record(self.after, ["turn_left", "move_forward", "stop"], traced=True)
        row, = compare(self.before, self.after)
        self.assertEqual((row["change"], row["first_different_action"]), ("gained", 2))
        row, = compare(self.after, self.before)
        self.assertEqual(row["change"], "lost")
        row, = compare(self.after, self.after)
        self.assertEqual(row["first_different_action"], 0)

    def test_same_index_different_pose(self):
        self.record(self.before, ["stop"])
        self.key["start_hash"] = "bb"
        self.record(self.after, ["stop"])
        with self.assertRaisesRegex(ValueError, "start pose"):
            list(compare(self.before, self.after))

    def test_mismatched_step_budget(self):
        self.record(self.before, ["stop"])
        self.settings["max_steps"] = 5
        self.record(self.after, ["stop"])
        with self.assertRaisesRegex(ValueError, "max_steps"):
            list(compare(self.before, self.after))

    def test_detect_trace_corruption(self):
        self.record(self.before, ["move_forward", "stop"], traced=True)
        save_json(self.before / "00002.trace.json", [])
        with self.assertRaisesRegex(ValueError, "trace"):
            verify(self.before)

    def test_spl_from_gps(self):
        # The path is 1.5 m with two turns in the vertical plane. Only positions count.
        trace = [{"pose_before_action": p} for p in
                 [[0, 0, 0, 0, 0], [0.75, 0, 0, 0.5, 0], [0.75, 0, 0.75, 1, 0]]]
        row = dict(index=2, initial_distance=1.0, distance_to_goal=0.1, last_action="stop",
                   final_position=[0.75, 0, 0.75], success=1, spl=1.0 / 1.5, soft_spl=0.6)
        verify_path(row, trace)
        with self.assertRaisesRegex(ValueError, "inconsistent with spl"):
            verify_path(dict(row, spl=1), trace)
        with self.assertRaisesRegex(ValueError, "Moved during STOP"):
            verify_path(dict(row, final_position=[0.75, 0, 0.8]), trace)
        with self.assertRaisesRegex(ValueError, "pose"):
            verify_path(row, [{}, *trace[1:]])
        # For an episode that timed out, the last displacement must count as well.
        timeout = dict(row, last_action="move_forward", success=0, spl=0)
        verify_path(timeout, trace[:2])
        with self.assertRaisesRegex(ValueError, "inconsistent with soft_spl"):
            verify_path(dict(timeout, soft_spl=0.9), trace[:2])

    def test_reject_extra_actions_after_stop(self):
        self.record(self.before, ["stop", "move_forward", "stop"])
        self.record(self.after, ["stop"])
        with self.assertRaisesRegex(ValueError, "actions"):
            list(compare(self.before, self.after))


class BuildStamp(unittest.TestCase):
    def test_changes_to_planner_require_build(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "install").mkdir()
            (root / "src/planner.cpp").write_text("first")
            with self.assertRaises(ValueError):
                check_build(root)
            (root / "install/.apexnav-sources").write_text(fingerprint(root))
            (root / "src/__pycache__").mkdir()
            (root / "src/__pycache__/launch.pyc").write_text("cache")
            check_build(root)
            (root / "src/planner.cpp").write_text("second")
            with self.assertRaises(ValueError):
                check_build(root)


if __name__ == "__main__":
    unittest.main()
