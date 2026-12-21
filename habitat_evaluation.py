"""
Habitat ObjectNav Evaluation Script for HM3D/MP3D Datasets

This script evaluates object navigation performance using the Habitat simulator
with support for HM3D-v1, HM3D-v2, and MP3D datasets. It communicates with ROS for
real-time planning and decision making, incorporates vision-language models
for object detection and image-text matching, and generates comprehensive
evaluation metrics.

Usage:
    # Run with HM3D-v1 dataset
    python habitat_evaluation.py --dataset hm3dv1

    # Run with HM3D-v2 dataset (default)
    python habitat_evaluation.py --dataset hm3dv2

    # Run with MP3D dataset
    python habitat_evaluation.py --dataset mp3d

    # Test specific episode
    python habitat_evaluation.py --dataset hm3dv2 test_epi_num=10

Author: Zager-Zhang
"""

# Standard library imports
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
import time

# Third-party library imports
from hydra import initialize, compose
import rospy
from omegaconf import DictConfig, OmegaConf
from prettytable import PrettyTable
from std_msgs.msg import Int32MultiArray, Float32MultiArray
import tqdm

# Habitat-related imports
import habitat
from habitat.config.default import patch_config
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    HabitatConfigPlugin,
    register_hydra_plugin,
    TopDownMapMeasurementConfig,
)
from habitat.utils.visualizations.utils import (
    images_to_video,
    observations_to_image,
    overlay_frame,
)

# ROS message imports
from plan_env.msg import MultipleMasksWithConfidence

# Local project imports
from basic_utils.failure_check.failure_check import check_failure
from vlm.label_utils import normalize_objectnav_label
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)
from basic_utils.record_episode.read_record import read_record
from basic_utils.record_episode.results import episode_key, Run, source_fingerprint
from basic_utils.record_episode.write_record import write_record
from habitat2ros.planner_topics import PlannerTopics
from llm.answer_reader.answer_reader import read_answer
from params import FINAL_RESULT, HABITAT_STATE, RESULT_TYPES
from basic_utils.episode import execute, selected_indices, TASK_ACTIONS
from vlm.utils.get_itm_message import get_itm_message_cosine
from vlm.utils.get_object_utils import get_object


def _parse_dataset_arg():
    """Parse CLI to choose dataset and capture remaining Hydra overrides."""
    parser = argparse.ArgumentParser(
        description="Habitat ObjectNav Evaluation", add_help=True
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hm3dv1", "hm3dv2", "mp3d"],
        default="hm3dv2",
        help="Choose dataset: hm3dv1, hm3dv2 or mp3d (default: hm3dv2)",
    )
    # Keep unknown so users can still pass Hydra-style overrides (e.g., key=value)
    args, unknown = parser.parse_known_args()
    return args.dataset, unknown


def main(cfg: DictConfig, dataset_name: str) -> None:
    start_time = time.time()

    outcomes = Counter()

    cfg = patch_config(cfg)

    # Extract configuration parameters
    video_output_path = cfg.video_output_path.format(split=cfg.habitat.dataset.split)
    need_video = cfg.need_video
    record_file_path = os.path.join(video_output_path, cfg.record_file_name)
    continue_path = os.path.join(video_output_path, cfg.continue_file_name)
    max_episode_steps = cfg.habitat.environment.max_episode_steps
    success_distance = cfg.habitat.task.measurements.success.success_distance

    detector_cfg = cfg.detector

    llm_cfg = cfg.llm
    llm_client = llm_cfg.llm_client
    llm_answer_path = llm_cfg.llm_answer_path
    llm_response_path = llm_cfg.llm_response_path

    # Single test parameters
    env_num_once = cfg.test_epi_num  # Which episode to test for single run
    flag_once = env_num_once != -1  # Whether to run single test

    # Create directories if they don't exist
    Path(llm_answer_path).parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(video_output_path, exist_ok=True)

    with habitat.config.read_write(cfg):
        cfg.habitat.task.measurements["collisions"] = CollisionsMeasurementConfig()
        if need_video:
            cfg.habitat.task.measurements["top_down_map"] = TopDownMapMeasurementConfig(
                map_padding=3, map_resolution=256, draw_source=True,
                draw_border=True, draw_shortest_path=True, draw_view_points=True,
                draw_goal_positions=True, draw_goal_aabbs=False,
                fog_of_war=FogOfWarConfig(draw=True, visibility_dist=5.0, fov=79),
            )

    env = habitat.Env(cfg)
    print("Environment creation successful")
    number_of_episodes = env.number_of_episodes

    # Read previous records and set initial values
    (
        num_total,
        num_success,
        spl_all,
        soft_spl_all,
        distance_to_goal_all,
        distance_to_goal_reward_all,
        last_time,
    ) = read_record(continue_path, flag_once)

    metrics_dir = Path(video_output_path) / "metrics"
    if flag_once:
        metrics_dir = metrics_dir / f"episode-{env_num_once}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    # Old text-only checkpoints can still be resumed. The JSON run describes exactly
    # the episodes for which individual records are available.
    if (metrics_dir / "run.json").exists():
        first = json.loads((metrics_dir / "run.json").read_text())["first"]
    else:
        first = num_total
    indices = selected_indices(number_of_episodes, first, env_num_once)
    run = Run(metrics_dir, {
        "dataset": dataset_name, "split": cfg.habitat.dataset.split, "perception": "models",
        "first": indices.start, "count": len(indices), "available": number_of_episodes,
        "max_steps": int(max_episode_steps), "success_distance": float(success_distance),
        "trace": False, "transport": "rospy",
        "llm_sha256": (hashlib.sha256(Path(llm_answer_path).read_bytes()).hexdigest()
                       if Path(llm_answer_path).is_file() else None),
        "source_hash": source_fingerprint(Path(__file__).resolve().parent),
        "config_hash": hashlib.sha256(OmegaConf.to_yaml(cfg, sort_keys=True).encode()).hexdigest(),
    }, resume=True)
    pbar = tqdm.tqdm(total=len(indices))

    sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    topics = PlannerTopics(sensor.position[1])
    progress_pub = rospy.Publisher("/habitat/progress", Int32MultiArray, queue_size=10)
    record_pub = rospy.Publisher("/habitat/record", Float32MultiArray, queue_size=10)

    for index in indices:
        key = episode_key(env.episodes[index])
        if run.completed(index, key):
            row = run.rows[-1]
            outcomes[row["diagnosis"]] += 1
            if index >= num_total:
                num_total += 1
                num_success += int(row["success"])
                spl_all += row["spl"]
                soft_spl_all += row["soft_spl"]
                distance_to_goal_all += row["distance_to_goal"]
            pbar.update()
            continue
        if not flag_once and index < num_total:
            raise ValueError(f"Missing JSON checkpoint for completed episode {index}")
        progress_pub.publish(Int32MultiArray(data=[index, number_of_episodes]))
        # Set the exact episode. Advancing the iterator before reset selects the previous one.
        env.current_episode = env.episodes[index]
        print(f"Evaluating index {index}, episode {env.current_episode.episode_id}")

        # Initialize episode variables
        pass_object = 0.0
        near_object = 0.0
        cld_with_score_msg = MultipleMasksWithConfidence()
        count_steps = 0

        camera_pitch = 0.0
        started = time.monotonic()
        observations = env.reset()
        actions = []
        inference = Counter()
        msg_observations = {**observations, "camera_pitch": camera_pitch}
        label = env.current_episode.object_category

        # Convert object category to coco name format
        label = normalize_objectnav_label(label, cfg.habitat.dataset.data_path)

        # Get LLM answer and fusion threshold for the target object
        llm_answer, room, fusion_threshold = read_answer(
            llm_answer_path, llm_response_path, label, llm_client
        )

        # Initialize video frame collection
        vis_frames = []
        info = env.get_metrics()
        initial_distance = min_distance = float(info["distance_to_goal"])
        if need_video:
            frame = observations_to_image(observations, info)
            info.pop("top_down_map")
            frame = overlay_frame(frame, info)
            vis_frames = [frame]

        action = topics.start(msg_observations, fusion_threshold)
        while not env.episode_over:
            count_steps += 1
            print(f"\n--------------Step: {count_steps}--------------")
            print(f"Finding [{label}]; Action: {action};")

            # Notify ROS system that action execution is starting
            topics.state.publish(HABITAT_STATE.ACTION_EXEC)

            observations, camera_pitch = execute(env, action, camera_pitch, cfg.habitat.task.actions)
            actions.append(TASK_ACTIONS[action])
            min_distance = min(min_distance, float(env.get_metrics()["distance_to_goal"]))
            if env.episode_over:
                if need_video:
                    info = env.get_metrics()
                    frame = observations_to_image(observations, info)
                    info.pop("top_down_map")
                    vis_frames.append(overlay_frame(frame, info))
                break

            # Calculate ITM cosine similarity score
            cosine, timing = get_itm_message_cosine(
                observations["rgb"], label, room, return_stats=True
            )
            inference["clip_calls"] += 1
            for field in ("client_total_ms", "server_total_ms", "model_inference_ms"):
                inference["clip_" + field] += timing.get(field, 0.0)
            print(f"Target related room: {room}")
            print(f"ITM cosine similarity: {cosine:.3f}")

            topics.score.publish(float(cosine))

            # Detect objects in the current observation
            frame_rgb, score_list, object_masks_list, label_list, timing = get_object(
                label, observations["rgb"], detector_cfg, llm_answer,
                return_stats=True, annotate=need_video,
            )
            inference["yoloe_calls"] += 1
            inference["yoloe_total_ms"] += timing["yoloe_latency_ms"]

            # Publish habitat observations to ROS
            msg_observations = {**observations, "camera_pitch": camera_pitch}
            topics.sensors.habitat_publish_ros_topic(msg_observations)

            obj_point_cloud_list = get_object_point_cloud(
                cfg, msg_observations, object_masks_list
            )

            # Publish detection-related information
            cld_with_score_msg.point_clouds = obj_point_cloud_list
            cld_with_score_msg.confidence_scores = score_list
            cld_with_score_msg.label_indices = label_list
            topics.clouds.publish(cld_with_score_msg)

            # Generate video frame
            info = env.get_metrics()
            if need_video:
                frame = observations_to_image({**observations, "rgb": frame_rgb}, info)
                info.pop("top_down_map")
                frame = overlay_frame(frame, info)
                vis_frames.append(frame)

            # Track if agent has passed close to the target
            distance_to_goal = info["distance_to_goal"]
            if distance_to_goal <= success_distance and pass_object == 0:
                pass_object = 1

            # Notify ROS system that action execution is complete
            action = topics.next_action()

        final_state, expl_result = topics.finish()

        # Collect evaluation metrics
        info = env.get_metrics()
        spl = info["spl"]
        soft_spl = info["soft_spl"]
        distance_to_goal = info["distance_to_goal"]
        distance_to_goal_reward = info["distance_to_goal_reward"]
        success = info["success"]

        # Check if agent got close to the target object
        if distance_to_goal <= success_distance:
            near_object = pass_object = 1
        print(f"Completed episode {env.current_episode.episode_id} in {count_steps} steps, "
              f"collisions={info['collisions']['count']}, success={success}, SPL={spl}")

        # Determine episode result
        if success == 1:
            num_success += 1
            result_text = "success"
        else:
            result_text = check_failure(
                env.current_episode,
                final_state,
                expl_result,
                count_steps,
                max_episode_steps,
                pass_object,
                near_object,
            )

        outcomes[result_text] += 1
        if success:
            reason = "success"
        elif actions[-1] != "stop":
            reason = "environment_limit"
        elif final_state == FINAL_RESULT.NO_FRONTIER:
            reason = "no_frontier"
        elif final_state == FINAL_RESULT.STUCKING:
            reason = "stuck"
        else:
            reason = "stop_outside_goal"
        run.record(index, key, {
            "episode_over": bool(env.episode_over), "steps": count_steps,
            "seconds": time.monotonic() - started, "success": float(success), "spl": float(spl),
            "soft_spl": float(soft_spl), "initial_distance": initial_distance,
            "distance_to_goal": float(distance_to_goal), "min_distance": min_distance,
            "collisions": int(info["collisions"]["count"]), "last_action": actions[-1],
            "state": final_state, "result": expl_result, "end": reason,
            "actions": actions, "diagnosis": result_text, "inference": dict(inference),
        })

        # Update cumulative statistics
        num_total += 1
        spl_all += spl
        soft_spl_all += soft_spl
        distance_to_goal_all += distance_to_goal
        distance_to_goal_reward_all += distance_to_goal_reward

        # Generate video file
        scene_id = env.current_episode.scene_id
        episode_id = env.current_episode.episode_id
        video_name = f"{os.path.basename(scene_id)}_{episode_id}"
        time_spend = time.time() - start_time + last_time

        img2video_output_path = os.path.join(video_output_path, result_text)

        if flag_once:
            img2video_output_path = "videos"
            video_name = "video_once"

        if need_video:
            images_to_video(
                vis_frames, img2video_output_path, video_name, fps=6, quality=9
            )
        vis_frames.clear()

        # Display average performance metrics
        table1 = PrettyTable(["Metric", "Average"])
        table1.add_row(["Average Success", f"{num_success/num_total * 100:.2f}%"])
        table1.add_row(["Average SPL", f"{spl_all/num_total * 100:.2f}%"])
        table1.add_row(["Average Soft SPL", f"{soft_spl_all/num_total * 100:.2f}%"])
        table1.add_row(
            ["Average Distance to Goal", f"{distance_to_goal_all/num_total:.4f}"]
        )
        for name in ("clip", "yoloe"):
            calls = inference[name + "_calls"]
            if calls:
                total = inference["clip_client_total_ms" if name == "clip" else "yoloe_total_ms"]
                table1.add_row([f"{name} ms/call (episode)", f"{total / calls:.2f}"])
        print(table1)
        print(f"Episode {index} data written to {run.checkpoint(index)}")
        pbar.update()
        print(f"Result: {result_text}")

        # Display total performance metrics
        table2 = PrettyTable(["Metric", "Total"])
        table2.add_row(["Total Success", f"{num_success}"])
        table2.add_row(["Total SPL", f"{spl_all:.12f}"])
        table2.add_row(["Total Soft SPL", f"{soft_spl_all:.12f}"])
        table2.add_row(["Total Distance to Goal", f"{distance_to_goal_all:.4f}"])

        if flag_once:
            break

        # Write results to record file
        write_record(
            scene_id,
            episode_id,
            table1,
            result_text,
            label,
            num_total,
            time_spend,
            record_file_path,
        )

        # Write results to continue file
        write_record(
            scene_id,
            episode_id,
            table2,
            result_text,
            label,
            num_total,
            time_spend,
            continue_path,
        )

        # Publish comprehensive record data
        record_data = [
            num_success / num_total * 100,
            spl_all / num_total * 100,
            soft_spl_all / num_total * 100,
            distance_to_goal_all / num_total,
        ]
        record_data.extend(outcomes[reason] for reason in RESULT_TYPES)
        record_pub.publish(Float32MultiArray(data=record_data))


    run.summary()
    env.close()
    pbar.close()


if __name__ == "__main__":
    rospy.init_node("habitat_eval_node", anonymous=True)

    try:
        dataset, overrides = _parse_dataset_arg()
        cfg_name = f"habitat_eval_{dataset}"
        # Compose the chosen config and pass through extra Hydra overrides
        register_hydra_plugin(HabitatConfigPlugin)
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name=cfg_name, overrides=overrides)
        main(cfg, dataset)
    except Exception as e:
        rospy.signal_shutdown(f"Evaluation failed: {e}")
        raise
