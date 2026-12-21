"""Independently verify the episode files, action traces and aggregate metrics of a run."""

import argparse
import json
import math
from pathlib import Path

from .actions import TASK_ACTIONS
from .results import summarize


def validate_actions(row, actions):
    index = row["index"]
    require(isinstance(actions, list) and len(actions) == row["steps"] and
            all(action in TASK_ACTIONS.values() for action in actions) and
            actions[-1] == row["last_action"] and "stop" not in actions[:-1],
            f"Invalid actions at {index}")


def verify_path(row, trace):
    """Recompute Habitat SPL from the episode's 3D GPS track, including the last action."""
    index = row["index"]
    poses = [entry.get("pose_before_action") for entry in trace]
    final = row.get("final_position")
    if final is None and all(p is None for p in poses):
        return  # Older minimal traces have no GPS samples.
    require(all(isinstance(p, list) and len(p) >= 3 and all(map(math.isfinite, p))
                for p in poses), f"Missing or invalid pose at {index}")
    points = [p[:3] for p in poses]
    if final is not None:
        require(isinstance(final, list) and len(final) == 3 and all(map(math.isfinite, final)),
                f"Invalid final position at {index}")
        if row["last_action"] == "stop":
            require(math.dist(points[-1], final) < 1e-5, f"Moved during STOP at {index}")
        points.append(final)
    elif row["last_action"] != "stop":
        return  # A legacy timeout trace omits the displacement of its last action.
    length = math.fsum(math.dist(a, b) for a, b in zip(points, points[1:]))
    start = row["initial_distance"]
    denominator = max(start, length)
    if denominator > 0:
        expected = {
            "spl": row["success"] * start / denominator,
            "soft_spl": max(0.0, start - row["distance_to_goal"]) / denominator,
        }
        for field, value in expected.items():
            # Habitat uses world positions and the GPS sensor returns float32 local positions.
            require(math.isclose(row[field], value, abs_tol=1e-5),
                    f"Path length inconsistent with {field} at {index}")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify(directory):
    run = load(directory / "run.json")
    stats = load(directory / "summary.json")
    require(run["perception"] == stats["perception"] and run["dataset"] == stats["dataset"],
            "Run mode or dataset mismatch")
    require(run["perception"] in {"models", "semantic"}, "Unknown perception mode")
    rows = []
    first, count = run["first"], run["count"]
    require(count > 0 and first >= 0 and first + count <= run["available"], "Invalid episode range")
    require(len(list((directory / "episodes").glob("*.json"))) == count,
            "Missing or extra episode records")
    for index in range(first, first + count):
        name = f"{index:05d}"
        row = load(directory / "episodes" / f"{name}.json")
        require(row["index"] == index and row["episode_over"] is True, f"Unfinished episode {name}")
        steps = row["steps"]
        require(1 <= steps <= run["max_steps"], f"Unexpected step count at {name}")
        require(row["success"] in (0.0, 1.0) and 0 <= row["spl"] <= row["success"] and
                0 <= row["soft_spl"] <= 1 and 0 <= row["collisions"] <= steps,
                f"Invalid metrics at {name}")
        require((row["end"] == "success") == bool(row["success"]), f"Wrong end reason at {name}")
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in
                    ("seconds", "initial_distance", "min_distance", "distance_to_goal")),
                f"Non-finite or negative measurements at {name}")
        require(row["min_distance"] <= min(row["initial_distance"], row["distance_to_goal"]),
                f"Invalid closest approach at {name}")
        require(row["last_action"] in TASK_ACTIONS.values() and
                row["end"] in {"success", "no_frontier", "stuck", "stop_outside_goal", "environment_limit"},
                f"Unknown action or end reason at {name}")
        if "actions" in row:
            validate_actions(row, row["actions"])
        if run.get("video"):
            video = directory / f"{name}.mp4"
            require(video.is_file() and video.stat().st_size > 0, f"Missing video at {name}")
        # Habitat's navigation Success measure uses a strict threshold, in both directions.
        stopped_inside = (row["last_action"] == "stop" and
                          row["distance_to_goal"] < run["success_distance"])
        require(bool(row["success"]) == stopped_inside, f"Success inconsistent with STOP and distance at {name}")
        if row["last_action"] == "stop":
            require(row["end"] != "environment_limit", f"Incorrect timeout at {name}")
        else:
            require(steps == run["max_steps"] and row["end"] == "environment_limit",
                    f"Episode {name} ended without a stop or a step limit")
        if run["trace"]:
            trace = load(directory / f"{name}.trace.json")
            require(len(trace) == steps and [a["step"] for a in trace] == list(range(1, steps + 1)),
                    f"Incomplete trace at {name}")
            validate_actions(row, [a["action"] for a in trace])
            require(all(math.isfinite(a["distance"]) and a["distance"] >= 0 for a in trace) and
                    math.isclose(trace[-1]["distance"], row["distance_to_goal"]),
                    f"Trace end mismatch at {name}")
            require(sum(a["collision"] for a in trace) == row["collisions"], f"Collision count at {name}")
            require(math.isclose(min([row["initial_distance"]] + [a["distance"] for a in trace]),
                                 row["min_distance"]), f"Incorrect closest approach at {name}")
            verify_path(row, trace)
            if "source_hash" in run:
                require(all(math.isfinite(a[k]) and a[k] >= 0 for a in trace
                            for k in ("perception_s", "planning_s", "simulation_s")),
                        f"Invalid timing at {name}")
            if run["perception"] == "semantic":
                require(all(a["itm"] == -1 for a in trace), f"ITM enabled in diagnostic {name}")
            else:
                require(all(math.isfinite(a["itm"]) and -1 < a["itm"] <= 1 for a in trace),
                        f"Missing model score at {name}")
        rows.append(row)
    require(stats["expected"] == count and stats["episodes"] == count, "Run is incomplete")
    require(stats["scenes"] == sorted({r["key"]["scene"] for r in rows}), "Scene list mismatch")
    require(len({(r["key"]["scene"], r["key"]["episode_id"], r["key"]["start_hash"],
                  r["key"]["category"]) for r in rows}) == count, "Duplicate episode identity")
    for key, value in summarize(rows).items():
        require(stats[key] == value, f"Aggregate mismatch for {key}")
    categories = {r["key"]["category"] for r in rows}
    require(stats["by_category"] == {c: summarize([r for r in rows if r["key"]["category"] == c])
                                     for c in categories}, "Per-category summary mismatch")
    print(f'{directory}  {run["perception"]}  {stats["successes"]}/{count} successful  '
          f'SPL {stats["spl"]:.4f}  {sum(r["steps"] for r in rows)} steps verified')
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="+", type=Path)
    args = parser.parse_args()
    reference = None
    for path in args.directory:
        keys = [r["key"] for r in verify(path)]
        if reference is None:
            reference = keys
        else:
            require(keys == reference, "Compared runs use different episodes or start poses")
