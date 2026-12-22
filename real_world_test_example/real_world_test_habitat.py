#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import rospy
import numpy as np
import message_filters
import tf.transformations as tft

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
    forward = tft.quaternion_matrix([orn.x, orn.y, orn.z, orn.w])[:3, 2]
    compass = np.array([np.arctan2(forward[1], forward[0])], dtype=np.float32)
    pitch = np.arctan2(forward[2], np.hypot(forward[0], forward[1]))
    return gps, compass, pitch


class RealWorldNode:
    def __init__(self, cfg):
        self.config = cfg

        rospy.init_node("real_world_node", anonymous=False)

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

        # Configure subscribers
        self.rgb_sub_ = message_filters.Subscriber("/habitat/camera_rgb", Image, queue_size=1, buff_size=2**22)
        self.depth_sub_ = message_filters.Subscriber("/habitat/camera_depth", Image, queue_size=1, buff_size=2**22)
        self.sensor_pose_sub_ = message_filters.Subscriber(
            "/habitat/sensor_pose", Odometry
        )

        if cfg.metric_depth_topic:
            if rospy.resolve_name(cfg.metric_depth_topic) == rospy.resolve_name("/habitat/camera_depth"):
                raise ValueError("Raw and normalized depth topics must differ")
            self.depth_pub = rospy.Publisher("/habitat/camera_depth", Image, queue_size=1)
            rospy.Subscriber(cfg.metric_depth_topic, Image, self.metric_depth, queue_size=1, buff_size=2**22)

        # Configure publishers
        self.confidence_threshold_pub_ = rospy.Publisher(
            "/detector/confidence_threshold", Float64, queue_size=10
        )
        self.itm_score_pub_ = rospy.Publisher(
            "/blip2/cosine_score", Float64, queue_size=10
        )
        self.cld_with_score_pub_ = rospy.Publisher(
            "/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=10
        )
        self.detect_img_pub_ = rospy.Publisher(
            "/detector/detect_img", Image, queue_size=10
        )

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
        # Keep the complete client configuration.  ``read_answer`` accepts the
        # same object as the simulation runners and needs the Ollama model name.
        self.llm_client = llm_cfg.llm_client

        rospy.Subscriber("/detector/label", String, self.label_callback, queue_size=1)

        rospy.Timer(rospy.Duration(1.0), self.publish_confidence_threshold)

    def sync_detect_callback(self, rgb_msg, depth_msg, sensor_pose_msg):
        # If a detect run is already in progress, skip this invocation.
        if self.processing_detect:
            return
        self.processing_detect = True
        try:
            # rospy.loginfo("detect: Received synchronized RGB and depth images")
            stamp = rgb_msg.header.stamp
            time_diff = abs((stamp - sensor_pose_msg.header.stamp).to_sec())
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
            rospy.logdebug("detect: label: %s", self.label)
            # rospy.loginfo("detect: room: %s", self.room)

            # If label not yet received, skip detection until available
            if self.label is None:
                rospy.logwarn_throttle(5.0, "Waiting for target label on /detector/label")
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
                self.config, observations, object_masks_list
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
            rospy.logerr("detect: Error in synchronized processing: %s", e)
        finally:
            # mark processing complete so next invocation can proceed
            self.processing_detect = False

    def sync_value_callback(self, rgb_msg, depth_msg, sensor_pose_msg):
        # If a value run is already in progress, skip this invocation.
        if self.processing_value:
            return
        self.processing_value = True
        try:
            if self.label is None:
                rospy.logwarn_throttle(5.0, "value: waiting for target label")
                return
            stamp = rgb_msg.header.stamp
            time_diff = abs((stamp - sensor_pose_msg.header.stamp).to_sec())
            if time_diff > 0.1:
                # If timestamps differ significantly, skip this pair
                return

            rgb_cv = rgb_image(rgb_msg)
            # rospy.loginfo("value: room: %s", self.room)

            cosine = get_itm_message_cosine(rgb_cv, self.label, self.room)
            rospy.logdebug("value: Computed cosine score: %.3f", cosine)
            itm_score_msg = Float64()
            itm_score_msg.data = cosine
            self.itm_score_pub_.publish(itm_score_msg)
        except Exception as e:
            rospy.logerr("value: Error in synchronized processing: %s", e)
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
            rospy.logwarn(str(error))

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
                rospy.logwarn(f"Using fallback threshold for {label}: {error}")
        self.llm_answer, self.room, self.fusion_score = hints, room, score
        self.label = label
        self.publish_confidence_threshold()

    def publish_confidence_threshold(self, event=None):
        if self.label is None:
            return
        confidence_threshold_msg = Float64()
        confidence_threshold_msg.data = float(self.fusion_score)
        self.confidence_threshold_pub_.publish(confidence_threshold_msg)

    def run(self):
        rospy.loginfo("RealWorldNode running. Waiting for sensor messages...")
        rospy.spin()


@hydra.main(version_base=None, config_path="config", config_name="real_world_test")
def main(cfg: DictConfig):
    node = RealWorldNode(cfg)
    node.run()


if __name__ == "__main__":
    main()
