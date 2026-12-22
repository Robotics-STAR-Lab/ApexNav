#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import numpy as np
import message_filters
from tf_transformations import quaternion_matrix

import hydra
from omegaconf import DictConfig

from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, String
from plan_env.msg import MultipleMasksWithConfidence

current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from real_world_test_example.camera import depth_image, image_message, rgb_image
from vlm.utils.get_object_utils import get_object
from vlm.utils.get_itm_message import get_itm_message_cosine
from llm.answer_reader.answer_reader import read_answer
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)


def inverse_habitat_publisher_transform(sensor_pose_msg, height=0.88):
    """Invert the Habitat optical pose, including tilt and the configured camera offset."""
    pos = sensor_pose_msg.pose.pose.position
    orn = sensor_pose_msg.pose.pose.orientation
    gps = np.array([-pos.y, pos.z - height, -pos.x], dtype=np.float32)
    forward = quaternion_matrix([orn.x, orn.y, orn.z, orn.w])[:3, 2]
    compass = np.array([np.arctan2(forward[1], forward[0])], dtype=np.float32)
    pitch = np.arctan2(forward[2], np.hypot(forward[0], forward[1]))
    return gps, compass, pitch


class RealWorldNode(Node):
    def __init__(self, cfg):
        super().__init__('real_world_node')
        self.config = cfg

        self.label = None
        self.llm_answer = []
        self.room = "everywhere"
        self.fusion_score = float(cfg.fallback_threshold)
        self.processing_detect = False
        self.processing_value = False
        self.sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
        if (not self.sensor.normalize_depth or self.sensor.min_depth != 0 or
                not np.isfinite(self.sensor.max_depth) or self.sensor.max_depth <= 0):
            raise ValueError("Expected normalized depth with min_depth=0 and positive max_depth")

        # QoS profile
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Configure subscribers using message_filters with BEST_EFFORT QoS
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.rgb_sub_ = message_filters.Subscriber(self, Image, "/habitat/camera_rgb", qos_profile=best_effort_qos)
        self.depth_sub_ = message_filters.Subscriber(self, Image, "/habitat/camera_depth", qos_profile=best_effort_qos)
        self.sensor_pose_sub_ = message_filters.Subscriber(self, Odometry, "/habitat/sensor_pose", qos_profile=best_effort_qos)

        if cfg.metric_depth_topic:
            if self.resolve_topic_name(cfg.metric_depth_topic) == self.resolve_topic_name("/habitat/camera_depth"):
                raise ValueError("Raw and normalized depth topics must differ")
            self.depth_pub = self.create_publisher(Image, "/habitat/camera_depth", qos)
            self.create_subscription(Image, cfg.metric_depth_topic, self.metric_depth, best_effort_qos)

        # Configure publishers
        self.confidence_threshold_pub_ = self.create_publisher(
            Float64, "/detector/confidence_threshold", qos)
        self.itm_score_pub_ = self.create_publisher(
            Float64, "/blip2/cosine_score", qos)
        self.cld_with_score_pub_ = self.create_publisher(
            MultipleMasksWithConfidence, "/detector/clouds_with_scores", qos)
        self.detect_img_pub_ = self.create_publisher(
            Image, "/detector/detect_img", qos)

        # Initialize detector
        # Synchronize RGB, depth and sensor_pose topics
        self.sync_detect = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.sensor_pose_sub_],
            queue_size=5,
            slop=0.01,
        )
        self.sync_detect.registerCallback(self.sync_detect_callback)

        # Initialize value module
        # (uses synchronized RGB/depth/sensor_pose messages)
        self.sync_value = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.sensor_pose_sub_],
            queue_size=5,
            slop=0.01,
        )
        self.sync_value.registerCallback(self.sync_value_callback)

        # LLM config (used when label is provided via topic)
        llm_cfg = self.config.llm
        self.llm_answer_path = llm_cfg.llm_answer_path
        self.llm_response_path = llm_cfg.llm_response_path
        self.llm_client = llm_cfg.llm_client

        self.create_subscription(String, "/detector/label", self.label_callback, 1)

        episode_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/detector/episode_label", self.episode_label, episode_qos)
        self.create_timer(1.0, self.publish_confidence_threshold)

    def episode_label(self, msg):
        if self.label is None:
            self.label_callback(msg)

    def sync_detect_callback(self, rgb_msg, depth_msg, sensor_pose_msg):
        # If a detect run is already in progress, skip this invocation.
        if self.processing_detect:
            return
        self.processing_detect = True
        try:
            stamp = rgb_msg.header.stamp
            time_diff = abs((stamp.sec + stamp.nanosec * 1e-9) -
                          (sensor_pose_msg.header.stamp.sec + sensor_pose_msg.header.stamp.nanosec * 1e-9))
            if time_diff > 0.1:
                # If timestamps differ significantly, skip this pair
                # and allow the next synchronized callback to run.
                return

            rgb_cv = rgb_image(rgb_msg)
            depth_cv = depth_image(depth_msg)

            cld_with_score_msg = MultipleMasksWithConfidence()
            cld_with_score_msg.point_clouds = []
            cld_with_score_msg.confidence_scores = []
            cld_with_score_msg.label_indices = []
            self.get_logger().debug(f"detect: label: {self.label}")

            # If label not yet received, skip detection until available
            if self.label is None:
                self.get_logger().warn("Waiting for target label on /detector/label")
                return

            detect_img, score_list, object_masks_list, label_list = get_object(
                self.label, rgb_cv, self.config.detector, self.llm_answer
            )

            # Use inverse transform to recover original Habitat observations format
            gps, compass, pitch = inverse_habitat_publisher_transform(sensor_pose_msg, self.sensor.position[1])

            observations = {
                "depth": depth_cv,
                "camera_pitch": pitch,
                "gps": gps,
                "compass": compass,  # Already a numpy array from inverse function
            }

            obj_point_cloud_list = get_object_point_cloud(
                self.config, observations, object_masks_list, self
            )
            for cloud in obj_point_cloud_list:
                cloud.header.stamp = depth_msg.header.stamp
            cld_with_score_msg.point_clouds = obj_point_cloud_list
            cld_with_score_msg.confidence_scores = score_list
            cld_with_score_msg.label_indices = label_list
            # Publish the detection image for visualization
            self.detect_img_pub_.publish(
                image_message(Image, rgb_msg.header, detect_img, "rgb8")
            )

            # Also publish the detected object clouds with scores so other nodes / RViz can use them
            self.cld_with_score_pub_.publish(cld_with_score_msg)
        except Exception as e:
            self.get_logger().error(f"detect: Error in synchronized processing: {e}")
        finally:
            # mark processing complete so next invocation can proceed
            self.processing_detect = False

    def sync_value_callback(self, rgb_msg, depth_msg, sensor_pose_msg):
        # If a value run is already in progress, skip this invocation.
        if self.processing_value or self.label is None:
            return
        self.processing_value = True
        try:
            stamp = rgb_msg.header.stamp
            time_diff = abs((stamp.sec + stamp.nanosec * 1e-9) -
                          (sensor_pose_msg.header.stamp.sec + sensor_pose_msg.header.stamp.nanosec * 1e-9))
            if time_diff > 0.1:
                # If timestamps differ significantly, skip this pair
                return

            rgb_cv = rgb_image(rgb_msg)

            cosine = get_itm_message_cosine(rgb_cv, self.label, self.room)
            self.get_logger().debug(f"value: Computed cosine score: {cosine:.3f}")
            itm_score_msg = Float64()
            itm_score_msg.data = float(cosine)
            self.itm_score_pub_.publish(itm_score_msg)
        except Exception as e:
            self.get_logger().error(f"value: Error in synchronized processing: {e}")
        finally:
            self.processing_value = False

    def metric_depth(self, msg):
        """Convert once before the map and object detector consume the same frame."""
        try:
            depth = depth_image(msg, metric=True, max_depth=self.sensor.max_depth)
            if depth.shape != (self.sensor.height, self.sensor.width):
                raise ValueError("Depth dimensions do not match the camera configuration")
            self.depth_pub.publish(image_message(Image, msg.header, depth, "32FC1"))
        except ValueError as error:
            self.get_logger().warn(str(error))

    def label_callback(self, msg):
        label = msg.data.strip()
        if not label or label == self.label:
            return
        hints, room, score = [], "everywhere", float(self.config.fallback_threshold)
        if self.config.use_llm:
            try:
                hints, room, score = read_answer(
                    self.llm_answer_path, self.llm_response_path, label, self.llm_client
                )
            except Exception as error:
                self.get_logger().warn(f"Using fallback threshold for {label}: {error}")
        self.llm_answer, self.room, self.fusion_score = hints, room, score
        self.label = label
        self.publish_confidence_threshold()

    def publish_confidence_threshold(self):
        if self.label is None:
            return
        confidence_threshold_msg = Float64()
        confidence_threshold_msg.data = float(self.fusion_score)
        self.confidence_threshold_pub_.publish(confidence_threshold_msg)

    def run(self):
        self.get_logger().info("RealWorldNode running. Waiting for sensor messages...")
        rclpy.spin(self)


@hydra.main(version_base=None, config_path="config", config_name="real_world_test")
def main(cfg: DictConfig):
    rclpy.init()
    try:
        node = RealWorldNode(cfg)
        node.run()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
