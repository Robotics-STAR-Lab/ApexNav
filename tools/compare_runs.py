"""Pair verified runs by episode, report changes and optionally write a compact CSV."""

import argparse
from collections import Counter
import csv
from itertools import zip_longest
import math
from pathlib import Path
from statistics import fmean

from apexnav_eval.verify import load, require, verify


def actions(path, row, traced):
    if traced:
        return [v["action"] for v in load(path / f"{row['index']:05d}.trace.json")]
    return row.get("actions")


def compare(before, after):
    manifests = [load(p / "run.json") for p in (before, after)]
    for field in ("dataset", "split", "max_steps", "success_distance", "first", "count"):
        require(manifests[0][field] == manifests[1][field], f"Different {field}")
    left, right = verify(before), verify(after)
    for old, new in zip(left, right):
        require(old["key"] == new["key"] and old["index"] == new["index"],
                f"Different episode or start pose at {old['index']}")
        require(math.isclose(old["initial_distance"], new["initial_distance"], abs_tol=1e-5),
                f"Different initial goal distance at {old['index']}")
        a = actions(before, old, manifests[0]["trace"])
        b = actions(after, new, manifests[1]["trace"])
        first_diff = None
        if a is not None and b is not None:
            first_diff = next((i for i, (x, y) in enumerate(zip_longest(a, b), 1) if x != y), 0)
        delta = int(new["success"]) - int(old["success"])
        row = {
            "index": old["index"], "scene": old["key"]["scene"], "category": old["key"]["category"],
            "change": {-1: "lost", 1: "gained", 0: "unchanged"}[delta],
            "first_different_action": first_diff,
        }
        for key in ("end", "success", "steps", "collisions", "spl", "distance_to_goal", "min_distance"):
            row["before_" + key], row["after_" + key] = old[key], new[key]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.before, args.after))
    changes = Counter(r["change"] for r in rows)
    print(f"{len(rows)} matched episodes. Gained {changes['gained']}, lost {changes['lost']}.")
    for key in ("success", "spl", "steps", "collisions"):
        old = fmean(r["before_" + key] for r in rows)
        new = fmean(r["after_" + key] for r in rows)
        print(f"{key:12s} {old:.4f} -> {new:.4f} ({new - old:+.4f})")
    for row in rows:
        if row["change"] != "unchanged":
            print(f"{row['index']:05d} {row['category']}  {row['before_end']} -> {row['after_end']}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
