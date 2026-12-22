import os
import signal
import time

import habitat
import numpy as np
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from omegaconf import DictConfig
from habitat.config.default import patch_config
import hydra  # noqa
from habitat2ros.habitat_publisher import ROSPublisherNonNode
from basic_utils.dataset_labels import load_category_aliases, normalize_category
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from habitat2ros.motion import VelocityCommand, measured_twist
from std_msgs.msg import String
from geometry_msgs.msg import Twist
import habitat_sim
from habitat_sim.utils import common as utils

from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    TopDownMapMeasurementConfig,
)


class HabitatVelControlNode(Node):
    def __init__(self, timeout):
        super().__init__("habitat_ros_publisher")
        self.command = VelocityCommand(timeout)
        self.create_subscription(Twist, "/cmd_vel", self.command.receive, 1)
        # Retain the default for late subscribers without overwriting manual goals.
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.label_pub = self.create_publisher(String, "/detector/episode_label", qos)
        self.ros_pub = ROSPublisherNonNode(self)


def signal_handler(sig, frame):
    print("Ctrl+C detected! Shutting down...")
    rclpy.shutdown()
    os._exit(0)


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="habitat_vel_control",
)
def main(cfg: DictConfig) -> None:
    rclpy.init()
    node = HabitatVelControlNode(cfg.cmd_vel_timeout)

    try:
        run_simulation(cfg, node)
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        rclpy.shutdown()
        os._exit(1)
    finally:
        rclpy.shutdown()


def run_simulation(cfg: DictConfig, node: HabitatVelControlNode):
    category_aliases = load_category_aliases(
        "data/datasets/objectnav/mp3d/v1/val/val.json.gz"
    )

    cfg = patch_config(cfg)
    env_count = 0 if cfg.test_epi_num == -1 else cfg.test_epi_num
    # Control-related parameters
    fps = 30.0
    time_step = 1.0 / fps

    # Add top_down_map and collision measurements
    with habitat.config.read_write(cfg):
        cfg.habitat.task.measurements.update(
            {
                "top_down_map": TopDownMapMeasurementConfig(
                    map_padding=3,
                    map_resolution=256,
                    draw_source=True,
                    draw_border=True,
                    draw_shortest_path=True,
                    draw_view_points=True,
                    draw_goal_positions=True,
                    draw_goal_aabbs=False,
                    fog_of_war=FogOfWarConfig(
                        draw=True,
                        visibility_dist=5.0,
                        fov=79,
                    ),
                ),
                "collisions": CollisionsMeasurementConfig(),
            }
        )
    env = habitat.Env(cfg)
    sim = env.sim
    vel_control = habitat_sim.physics.VelocityControl()
    vel_control.controlling_lin_vel = True
    vel_control.controlling_ang_vel = True
    vel_control.lin_vel_is_local = True
    vel_control.ang_vel_is_local = True

    print("Environment creation successful")
    if not 0 <= env_count < len(env.episodes):
        raise ValueError("Requested episode is outside the dataset")
    env.current_episode = env.episodes[env_count]
    observations = env.reset()
    agent = sim.agents[0]
    sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    node.ros_pub.sensor_height = float(sensor.position[1])

    print("Agent stepping around inside environment.")

    label = env.current_episode.object_category

    label = normalize_category(label, category_aliases)

    # Publish the selected label so external nodes (e.g. real-world node) can receive it
    try:
        label_msg = String()
        label_msg.data = label
        node.label_pub.publish(label_msg)
        node.get_logger().info(f"Published target label: {label}")
    except Exception as e:
        print(f"Failed to publish label: {e}")

    scan_frames = int(4.0 * fps) + 5
    last_time = node.get_clock().now()

    while rclpy.ok() and not env.episode_over:
        loop_begin_time = node.get_clock().now()

        # Process ROS callbacks
        rclpy.spin_once(node, timeout_sec=0.0)

        cmd_vel, cmd_omega = node.command.read()
        vel_control.linear_velocity = np.array([0.0, 0.0, -cmd_vel])
        vel_control.angular_velocity = np.array([0.0, cmd_omega, 0.0])

        # The initial sweep must yield to the first external command, including stop.
        if scan_frames and node.command.sample is None:
            scan_frames -= 1
            vel_control.angular_velocity = np.array([0.0, np.pi / 2.0, 0.0])

        agent_state = agent.state
        previous_rigid_state = habitat_sim.RigidState(
            utils.quat_to_magnum(agent_state.rotation), agent_state.position
        )
        target_rigid_state = vel_control.integrate_transform(
            time_step, previous_rigid_state
        )
        end_pos = sim.step_filter(
            previous_rigid_state.translation, target_rigid_state.translation
        )
        agent_state.position = end_pos
        agent_state.rotation = utils.quat_from_magnum(target_rigid_state.rotation)
        agent.set_state(agent_state)

        # Log periodically
        current_time = node.get_clock().now()
        if (current_time - last_time).nanoseconds / 1e9 >= 5.0:
            node.get_logger().info(f"I'm finding {label}")
            last_time = current_time

        previous = observations
        observations = env.step(HabitatSimActions.move_forward)
        vx, vy, omega = measured_twist(previous, observations, time_step)
        observations.update(camera_pitch=0.0, linear_velocity=vx,
                            lateral_velocity=vy, angular_velocity=omega)
        node.ros_pub.habitat_publish_ros_topic(observations)
        habitat_env_time = node.get_clock().now() - loop_begin_time
        habitat_env_time_sec = habitat_env_time.nanoseconds / 1e9
        if habitat_env_time_sec >= time_step:
            print(
                f"env step time: {habitat_env_time_sec*1000.0:.1f}ms VS {time_step*1000.0:.1f}ms"
            )

        # Rate limiting
        elapsed = (node.get_clock().now() - loop_begin_time).nanoseconds / 1e9
        sleep_time = time_step - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)

    try:
        main()
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        rclpy.shutdown()
        os._exit(1)
