"""Bounded ROS1 topic exchange for Habitat. Only the active episode owns these callbacks."""

from queue import Empty, Queue
from threading import Event
import time

import rospy
from geometry_msgs.msg import PoseStamped
from plan_env.msg import MultipleMasksWithConfidence
from std_msgs.msg import Float64, Int32

from basic_utils.episode import wait_for_action
from params import HABITAT_STATE, ROS_STATE
from .habitat_publisher import ROSPublisher


class PlannerTopics:
    def __init__(self, height):
        self.sensors = ROSPublisher(height)
        self.actions = Queue()
        self.reset_ack = Event()
        self.final_state = self.result = 0
        self.state = rospy.Publisher("/habitat/state", Int32, queue_size=10)
        self.trigger = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)
        self.score = rospy.Publisher("/blip2/cosine_score", Float64, queue_size=1)
        self.threshold = rospy.Publisher("/detector/confidence_threshold", Float64, queue_size=1)
        self.clouds = rospy.Publisher("/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=1)
        self.subscribers = [
            rospy.Subscriber("/habitat/plan_action", Int32, lambda msg: self.actions.put(msg.data), queue_size=1),
            rospy.Subscriber("/ros/state", Int32, self._on_state, queue_size=1),
            rospy.Subscriber("/ros/expl_state", Int32, self._on_final, queue_size=1),
            rospy.Subscriber("/ros/expl_result", Int32, self._on_result, queue_size=1),
        ]

    def _on_state(self, msg):
        if msg.data == ROS_STATE.INIT:
            self.reset_ack.set()

    def _on_final(self, msg):
        self.final_state = msg.data

    def _on_result(self, msg):
        self.result = msg.data

    def _read_action(self):
        try:
            return self.actions.get_nowait()
        except Empty:
            return None

    def start(self, observation, threshold):
        self.final_state = self.result = 0
        while self._read_action() is not None:
            pass

        # Retry only the initial observation until all topic connections are ready.
        next_publish = 0.0

        def read_or_start():
            nonlocal next_publish
            action = self._read_action()
            if action is None and time.monotonic() >= next_publish:
                self.sensors.habitat_publish_ros_topic(observation)
                self.threshold.publish(float(threshold))
                self.trigger.publish(PoseStamped())
                next_publish = time.monotonic() + 0.25
            return action

        return wait_for_action(read_or_start, rospy.is_shutdown, timeout=60)

    def next_action(self):
        self.state.publish(HABITAT_STATE.ACTION_FINISH)
        return wait_for_action(self._read_action, rospy.is_shutdown, timeout=60)

    def finish(self):
        self.reset_ack.clear()
        self.state.publish(HABITAT_STATE.EPISODE_FINISH)
        if not self.reset_ack.wait(timeout=10):
            raise TimeoutError("No INIT acknowledgement after episode reset")
        return self.final_state, self.result
