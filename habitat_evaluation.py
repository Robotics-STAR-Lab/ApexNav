"""Evaluate ObjectNav in Habitat using the ROS 2 synchronous planner.

Run from the repository root with the Habitat interpreter. The ROS 2 Python
interpreter runs habitat2ros.step_bridge separately. See docs/jazzy_zh.md.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import secrets
import time

import habitat
from omegaconf import OmegaConf

from apexnav_eval.actions import execute, TASK_ACTIONS
from apexnav_eval.dataset import load_config, make_dataset
from apexnav_eval.perception import Perception
from apexnav_eval.results import episode_key, Run, save_json, source_fingerprint
from apexnav_eval.sensors import observation_frame, pose_from_obs
from habitat2ros.protocol import Planner
from params import ACTION, FINAL_RESULT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hm3dv1", "hm3dv2", "mp3d"], default="hm3dv2")
    parser.add_argument("--scene", action="append", help="Scene ID. Repeat for multiple scenes.")
    parser.add_argument("--perception", choices=["models", "semantic"], default="models",
                        help="semantic uses ground-truth instance masks for diagnostics only")
    parser.add_argument("--socket", default=os.environ.get("APEXNAV_SOCKET", "outputs/run/plan.sock"))
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--episodes", type=int, help="Limit the number of selected episodes")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Write per-step planning decisions")
    args, overrides = parser.parse_known_args()
    if args.resume and args.output is None:
        parser.error("--resume needs --output")
    if args.start < 0 or args.timeout <= 0 or args.delay < 0 or (
            args.episodes is not None and args.episodes <= 0):
        parser.error("Invalid start, episode count, timeout or delay")
    return args, overrides


def end_reason(info, action, state):
    if info["success"]:
        return "success"
    if action != ACTION.STOP:
        return "environment_limit"
    if state == FINAL_RESULT.NO_FRONTIER:
        return "no_frontier"
    if state == FINAL_RESULT.STUCKING:
        return "stuck"
    return "stop_outside_goal"


def evaluate(env, cfg, planner, perception, args, base):
    start = time.monotonic()
    obs = env.reset()
    token = secrets.randbits(63) or 1
    perception.reset(env.current_episode)
    sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    pitch = 0.0
    step = 0
    info = env.get_metrics()
    initial_distance = min_distance = float(info["distance_to_goal"])
    trace = []
    with ExitStack() as stack:
        video = None
        if cfg.need_video:
            import imageio.v2 as imageio
            video = stack.enter_context(imageio.get_writer(str(base.with_suffix(".mp4")), fps=6))
        while not env.episode_over:
            observed_at = time.monotonic()
            itm, detections, frame = perception.process(obs)
            pose, depth, clouds, calibration = observation_frame(obs, sensor, pitch, detections)
            projected_at = time.monotonic()
            result = planner.step(token, step, pose, depth, clouds, perception.threshold, itm, calibration)
            planned_at = time.monotonic()
            action = result["action"]
            if video is not None:
                video.append_data(frame)
            obs, pitch = execute(env, action, pitch, cfg.habitat.task.actions)
            step += 1
            info = env.get_metrics()
            distance = float(info["distance_to_goal"])
            min_distance = min(distance, min_distance)
            if args.trace:
                trace.append({
                    "step": step, "action": TASK_ACTIONS[action], "state": result["state"],
                    "result": result["result"], "itm": itm, "detections": len(clouds),
                    "target_masks": sum(label == 0 for _, label, _ in clouds),
                    "distance": distance, "collision": bool(info["collisions"]["is_collision"]),
                    "pose_before_action": pose[:5],
                    "perception_s": projected_at - observed_at,
                    "planning_s": planned_at - projected_at,
                    "simulation_s": time.monotonic() - planned_at,
                })
            if args.delay:
                time.sleep(args.delay)
        if video is not None:
            video.append_data(obs["rgb"])
    if args.trace:
        save_json(base.with_suffix(".trace.json"), trace)
    return {
        "episode_over": bool(env.episode_over), "steps": step, "seconds": time.monotonic() - start,
        "success": float(info["success"]), "spl": float(info["spl"]), "soft_spl": float(info["soft_spl"]),
        "initial_distance": initial_distance, "distance_to_goal": distance, "min_distance": min_distance,
        "collisions": int(info["collisions"]["count"]), "last_action": TASK_ACTIONS[action],
        "state": result["state"], "result": result["result"],
        "final_position": pose_from_obs(obs, pitch, sensor.position[1])[:3],
        "end": end_reason(info, action, result["state"]),
    }


def main():
    args, overrides = parse_args()
    cfg = load_config(args.dataset, args.scene, overrides, args.perception == "semantic")
    dataset = make_dataset(cfg)
    total = len(dataset.episodes)
    single = int(cfg.test_epi_num)
    if single != -1 and (args.start or args.episodes is not None):
        raise ValueError("Select either test_epi_num or --start/--episodes")
    first = single if single != -1 else args.start
    count = 1 if single != -1 else (args.episodes or total - first)
    if first < 0 or first >= total or first + count > total:
        raise ValueError(f"Requested episodes outside [0, {total})")
    output = args.output or Path("outputs") / f"{args.dataset}-{args.perception}-{datetime.now():%Y%m%d-%H%M%S}"
    cache = Path(cfg.llm.llm_answer_path)
    settings = {
        "dataset": args.dataset, "split": cfg.habitat.dataset.split, "perception": args.perception,
        "first": first, "count": count, "available": total, "trace": args.trace,
        "video": bool(cfg.need_video),
        "llm_sha256": (hashlib.sha256(cache.read_bytes()).hexdigest()
                       if args.perception == "models" and cache.is_file() else None),
        "source_hash": source_fingerprint(Path(__file__).resolve().parent),
        "max_steps": int(cfg.habitat.environment.max_episode_steps),
        "success_distance": float(cfg.habitat.task.measurements.success.success_distance),
        "config_hash": hashlib.sha256(OmegaConf.to_yaml(cfg, sort_keys=True).encode()).hexdigest(),
    }
    run = Run(output, settings, args.resume)
    planner = Planner(args.socket, args.timeout)
    perception = Perception(cfg, args.dataset, args.perception)
    print(f"Evaluating {count}/{total} episodes with {args.perception}, output {output}", flush=True)
    if args.perception == "semantic":
        print("DIAGNOSTIC ONLY. Uses ground-truth instance masks and disables ITM.", flush=True)
    with habitat.Env(config=cfg, dataset=dataset) as env:
        for index in range(first, first + count):
            episode = dataset.episodes[index]
            key = episode_key(episode)
            if run.completed(index, key):
                continue
            env.current_episode = episode
            result = evaluate(env, cfg, planner, perception, args, output / f"{index:05d}")
            run.record(index, key, result)
            print(f"[{len(run.rows)}/{count}] {index} {key['category']} {result['end']} "
                  f"steps={result['steps']} SPL={result['spl']:.3f} distance={result['distance_to_goal']:.3f}",
                  flush=True)
    print(json.dumps(run.summary(), indent=2))


if __name__ == "__main__":
    main()
