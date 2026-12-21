"""Convert Habitat masks to world-frame ROS point clouds with calibrated pitch and height."""

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField
from .projection import intrinsics, pose_from_obs, project


def get_object_point_cloud(cfg, observations, object_masks_list):
    sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    calibration = intrinsics(sensor)
    pose = pose_from_obs(observations, observations.get("camera_pitch", 0.0), sensor.position[1])
    depth = np.asarray(observations["depth"], dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.shape != (sensor.height, sensor.width):
        raise ValueError("Depth image does not match the configured camera")
    return [convert_to_pointcloud2(project(depth, mask, pose, calibration)) for mask in object_masks_list]


def convert_to_pointcloud2(obj_point_cloud):
    """
    Convert numpy point cloud to ROS PointCloud2 message
    
    Args:
        obj_point_cloud: Numpy array of 3D points
        
    Returns:
        PointCloud2: ROS message containing the point cloud
    """
    obj_point_cloud = np.ascontiguousarray(obj_point_cloud[:, :3], dtype="<f4")

    # Create PointCloud2 message
    pc2 = PointCloud2()
    pc2.header.stamp = rospy.Time.now()
    pc2.header.frame_id = "world"
    pc2.height = 1
    pc2.width = obj_point_cloud.shape[0]
    pc2.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
    ]
    pc2.is_bigendian = False
    pc2.point_step = 12
    pc2.row_step = pc2.point_step * pc2.width
    pc2.is_dense = True
    pc2.data = obj_point_cloud.tobytes()
    return pc2
