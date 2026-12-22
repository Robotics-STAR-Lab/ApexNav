import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from builtin_interfaces.msg import Time
from .projection import intrinsics, pose_from_obs, project


def get_current_time_msg(node=None):
    """Get current ROS2 time as a message"""
    if node is not None:
        return node.get_clock().now().to_msg()
    else:
        # Default time if no node is available
        return Time(sec=0, nanosec=0)


def get_object_point_cloud(cfg, observations, object_masks_list, node=None):
    sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    calibration = intrinsics(sensor)
    pose = pose_from_obs(observations, observations.get("camera_pitch", 0.0), sensor.position[1])
    depth = np.asarray(observations["depth"], dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.shape != (sensor.height, sensor.width):
        raise ValueError("Depth image does not match the configured camera")
    return [convert_to_pointcloud2(project(depth, mask, pose, calibration), node) for mask in object_masks_list]


def convert_to_pointcloud2(obj_point_cloud, node=None):
    """
    Convert numpy point cloud to ROS PointCloud2 message

    Args:
        obj_point_cloud: Numpy array of 3D points
        node: Optional ROS2 node for getting current time

    Returns:
        PointCloud2: ROS message containing the point cloud
    """
    obj_point_cloud = obj_point_cloud.astype(np.float32)

    # Create PointCloud2 message
    pc2 = PointCloud2()
    pc2.header.stamp = get_current_time_msg(node)
    pc2.header.frame_id = "world"
    pc2.height = 1
    pc2.width = obj_point_cloud.shape[0]
    pc2.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    pc2.is_bigendian = False
    pc2.point_step = 12
    pc2.row_step = pc2.point_step * pc2.width
    pc2.is_dense = True
    pc2.data = obj_point_cloud.tobytes()
    return pc2
