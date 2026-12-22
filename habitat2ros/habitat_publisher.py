import rospy
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, Quaternion, Point, PoseStamped
from tf.transformations import quaternion_from_euler
from habitat.core.simulator import Observations
import numpy as np


class ROSPublisher:
    def __init__(self, sensor_height=0.88):
        self.sensor_height = float(sensor_height)
        # Create ROS publishers
        self.depth_pub = rospy.Publisher("/habitat/camera_depth", Image, queue_size=10)
        self.rgb_pub = rospy.Publisher("/habitat/camera_rgb", Image, queue_size=10)
        self.odom_pub = rospy.Publisher("/habitat/odom", Odometry, queue_size=10)
        self.pose_pub = rospy.Publisher("/habitat/sensor_pose", Odometry, queue_size=10)

    @staticmethod
    def _image(ros_time, image, encoding):
        # Habitat already supplies contiguous RGB8 and normalized float depth.
        # Packing these directly avoids importing the ROS/Python-specific cv_bridge ABI.
        dtype = "<f4" if encoding == "32FC1" else np.uint8
        values = np.ascontiguousarray(image, dtype=dtype)
        if encoding == "32FC1" and values.ndim == 3 and values.shape[-1] == 1:
            values = values[:, :, 0]
        if (encoding == "32FC1" and values.ndim != 2) or (
            encoding == "rgb8" and (values.ndim != 3 or values.shape[2] != 3)
        ):
            raise ValueError(f"Unexpected {encoding} image shape {values.shape}")
        height, width = values.shape[:2]
        msg = Image(height=height, width=width, encoding=encoding, step=values.strides[0],
                    data=values.tobytes(), is_bigendian=False)
        msg.header.stamp = ros_time
        msg.header.frame_id = "camera_optical"
        return msg

    def publish_depth(self, ros_time, depth_image):
        self.depth_pub.publish(self._image(ros_time, depth_image, "32FC1"))

    def publish_rgb(self, ros_time, rgb_image):
        if self.rgb_pub.get_num_connections():
            self.rgb_pub.publish(self._image(ros_time, rgb_image, "rgb8"))

    def publish_robot_odom(self, ros_time, gps, compass, vx=0.0, vy=0.0, omega=0.0):
        copy_compass = float(np.asarray(compass).item())
        odom = Odometry()
        odom.header.stamp = ros_time
        odom.header.frame_id = "world"
        odom.child_frame_id = "base_link"
        odom.pose.pose = Pose(
            position=Point(-gps[2], -gps[0], gps[1]),
            orientation=Quaternion(*quaternion_from_euler(0, 0, copy_compass)),
        )
        odom.twist.twist.linear.x = float(vx)
        odom.twist.twist.linear.y = float(vy)
        odom.twist.twist.angular.z = float(omega)
        self.odom_pub.publish(odom)

    def publish_camera_odom(self, ros_time, gps, compass, pitch):
        copy_compass = float(np.asarray(compass).item())
        copy_pitch = float(np.asarray(pitch).item())
        sensor_pose = Odometry()
        sensor_pose.header.stamp = ros_time
        sensor_pose.header.frame_id = "world"
        sensor_pose.child_frame_id = "camera_optical"
        sensor_pose.pose.pose = Pose(
            position=Point(-gps[2], -gps[0], gps[1] + self.sensor_height),
            orientation=Quaternion(
                *quaternion_from_euler(
                    copy_pitch + np.pi / 2.0, np.pi, copy_compass + np.pi / 2.0
                )
            ),
        )
        self.pose_pub.publish(sensor_pose)

    def habitat_publish_ros_topic(self, observations):
        depth_image = observations["depth"]
        rgb_image = observations["rgb"]
        gps = observations["gps"]
        compass = observations["compass"]
        camera_pitch = observations["camera_pitch"]
        ros_time = rospy.Time.now()
        self.publish_depth(ros_time, depth_image)
        self.publish_camera_odom(ros_time, gps, compass, camera_pitch)
        self.publish_rgb(ros_time, rgb_image)
        self.publish_robot_odom(
            ros_time, gps, compass, observations.get("linear_velocity", 0.0),
            observations.get("lateral_velocity", 0.0), observations.get("angular_velocity", 0.0),
        )
