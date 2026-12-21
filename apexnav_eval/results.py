"""Atomic, per-episode checkpoints. A damaged or mismatched checkpoint is never skipped."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import tempfile


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(obj, stream, allow_nan=False, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def source_fingerprint(root):
    """Identify code and model configuration independently of Git worktree state."""
    root = Path(root)
    sources = {root / name for name in ("habitat_evaluation.py", "params.py", "tools/model_assets.py",
                                       "tools/prepare_model_imports.py")}
    for folder in ("apexnav_eval", "basic_utils", "habitat2ros", "llm", "vlm", "src", "requirements/jazzy"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and (path.suffix in {".py", ".h", ".hpp", ".cpp", ".c", ".srv", ".msg", ".yaml"}
                                   or path.name == "CMakeLists.txt" or path.parent.name == "jazzy"):
                sources.add(path)
    sources.update((root / "llm/answers").glob("llm_answer_*.txt"))
    result = hashlib.sha256()
    for path in sorted(sources):
        result.update(path.relative_to(root).as_posix().encode() + b"\0")
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def episode_key(episode):
    # Dataset loaders can renumber episode IDs, so also identify the actual start pose.
    start = json.dumps([episode.start_position, episode.start_rotation], separators=(",", ":"))
    return {
        "scene": Path(episode.scene_id).name.split(".")[0],
        "category": episode.object_category,
        "episode_id": str(episode.episode_id),
        "start_hash": hashlib.sha256(start.encode()).hexdigest()[:16],
    }


def summarize(results):
    keys = ("success", "spl", "soft_spl", "distance_to_goal", "steps", "collisions")
    return {
        "episodes": len(results),
        "successes": sum(int(r["success"]) for r in results),
        "end_reasons": dict(Counter(r["end"] for r in results)),
        **{key: fmean(r[key] for r in results) for key in keys},
    }


class Run:
    def __init__(self, directory, settings, resume):
        self.directory = Path(directory)
        self.resume = resume
        self.settings = settings
        self.rows = []
        manifest = self.directory / "run.json"
        if manifest.exists():
            if not resume:
                raise FileExistsError(f"Existing results at {directory}. Use --resume or a new --output.")
            if json.loads(manifest.read_text()) != settings:
                raise ValueError("Run settings changed. Use a new --output to avoid mixing results.")
        elif (self.directory / "episodes").exists():
            raise ValueError("Missing run manifest for existing checkpoints")
        else:
            save_json(manifest, settings)

    def checkpoint(self, index):
        return self.directory / "episodes" / f"{index:05d}.json"

    def completed(self, index, key):
        path = self.checkpoint(index)
        if not self.resume or not path.exists():
            return False
        obj = json.loads(path.read_text())
        if obj["key"] != key or obj["index"] != index or obj["episode_over"] is not True:
            raise ValueError(f"Invalid checkpoint {path}")
        if self.settings.get("trace"):
            trace_path = self.directory / f"{index:05d}.trace.json"
            if not trace_path.is_file() or len(json.loads(trace_path.read_text())) != obj["steps"]:
                raise ValueError(f"Missing or incomplete step trace at {trace_path}")
        if self.settings.get("video"):
            video = self.directory / f"{index:05d}.mp4"
            if not video.is_file() or not video.stat().st_size:
                raise ValueError(f"Missing video at {video}")
        self.rows.append(obj)
        return True

    def record(self, index, key, result):
        if not result["episode_over"]:
            raise RuntimeError("Refusing to record a partially executed episode")
        row = {"index": index, "key": key, **result}
        save_json(self.checkpoint(index), row)
        self.rows.append(row)
        self.summary()

    def summary(self):
        stats = summarize(self.rows)
        categories = sorted({r["key"]["category"] for r in self.rows})
        stats["by_category"] = {
            k: summarize([r for r in self.rows if r["key"]["category"] == k]) for k in categories
        }
        stats["perception"] = self.settings["perception"]
        stats["dataset"] = self.settings["dataset"]
        stats["scenes"] = sorted({r["key"]["scene"] for r in self.rows})
        stats["expected"] = self.settings["count"]
        save_json(self.directory / "summary.json", stats)
        return stats
