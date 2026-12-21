/**
 * @file map_ros.cpp
 * @brief Implementation of ROS2 interface for 2D SDF mapping system
 *
 * This file implements the MapROS class which provides the ROS2 interface for
 * the 2D signed distance field mapping system. It handles sensor data processing,
 * object detection integration, and real-time map visualization.
 *
 * @author Zager-Zhang
 */

#include <plan_env/map_ros.h>
#include <plan_env/object_evidence.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/filters/crop_box.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/search/kdtree.h>

#include <vector>
#include <chrono>
#include <functional>

using namespace std;
using namespace std::chrono_literals;

namespace apexnav_planner {

void MapROS::setMap(SDFMap2D* map)
{
  this->map_ = map;
}

void MapROS::setNode(rclcpp::Node::SharedPtr node)
{
  node_ = node;
}

void MapROS::init()
{
  // Load camera intrinsic parameters from ROS2 parameter server
  if (!node_->has_parameter("map_ros/fx")) {
    node_->declare_parameter("map_ros/fx", -1.0);
  }
  if (!node_->has_parameter("map_ros/fy")) {
    node_->declare_parameter("map_ros/fy", -1.0);
  }
  if (!node_->has_parameter("map_ros/cx")) {
    node_->declare_parameter("map_ros/cx", -1.0);
  }
  if (!node_->has_parameter("map_ros/cy")) {
    node_->declare_parameter("map_ros/cy", -1.0);
  }
  fx_ = node_->get_parameter("map_ros/fx").as_double();
  fy_ = node_->get_parameter("map_ros/fy").as_double();
  cx_ = node_->get_parameter("map_ros/cx").as_double();
  cy_ = node_->get_parameter("map_ros/cy").as_double();

  // Load depth filtering parameters
  if (!node_->has_parameter("map_ros/depth_filter_maxdist")) {
    node_->declare_parameter("map_ros/depth_filter_maxdist", -1.0);
  }
  if (!node_->has_parameter("map_ros/depth_filter_mindist")) {
    node_->declare_parameter("map_ros/depth_filter_mindist", -1.0);
  }
  if (!node_->has_parameter("map_ros/depth_filter_margin")) {
    node_->declare_parameter("map_ros/depth_filter_margin", -1);
  }
  if (!node_->has_parameter("map_ros/filter_min_height")) {
    node_->declare_parameter("map_ros/filter_min_height", 0.5);
  }
  if (!node_->has_parameter("map_ros/filter_max_height")) {
    node_->declare_parameter("map_ros/filter_max_height", 0.88);
  }
  if (!node_->has_parameter("map_ros/k_depth_scaling_factor")) {
    node_->declare_parameter("map_ros/k_depth_scaling_factor", -1.0);
  }
  if (!node_->has_parameter("map_ros/skip_pixel")) {
    node_->declare_parameter("map_ros/skip_pixel", -1);
  }
  if (!node_->has_parameter("map_ros/frame_id")) {
    node_->declare_parameter("map_ros/frame_id", "world");
  }
  if (!node_->has_parameter("map_ros/virtual_ground_height")) {
    node_->declare_parameter("map_ros/virtual_ground_height", -0.28);
  }

  depth_filter_maxdist_ = node_->get_parameter("map_ros/depth_filter_maxdist").as_double();
  depth_filter_mindist_ = node_->get_parameter("map_ros/depth_filter_mindist").as_double();
  depth_filter_margin_ = node_->get_parameter("map_ros/depth_filter_margin").as_int();
  filter_min_height_ = node_->get_parameter("map_ros/filter_min_height").as_double();
  filter_max_height_ = node_->get_parameter("map_ros/filter_max_height").as_double();
  k_depth_scaling_factor_ = node_->get_parameter("map_ros/k_depth_scaling_factor").as_double();
  skip_pixel_ = node_->get_parameter("map_ros/skip_pixel").as_int();
  frame_id_ = node_->get_parameter("map_ros/frame_id").as_string();
  virtual_ground_height_ = node_->get_parameter("map_ros/virtual_ground_height").as_double();

  // Handle Habitat simulator vs real-world configuration
  if (!node_->has_parameter("is_real_world")) {
    node_->declare_parameter("is_real_world", false);
  }
  bool is_real_world = node_->get_parameter("is_real_world").as_bool();

  if (!is_real_world) {
    // Override depth parameters with Habitat simulator settings
    if (!node_->has_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth")) {
      node_->declare_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth", -1.0);
    }
    if (!node_->has_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.min_depth")) {
      node_->declare_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.min_depth", -1.0);
    }
    double habitat_max_depth = node_->get_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth").as_double();
    double habitat_min_depth = node_->get_parameter("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.min_depth").as_double();
    if (habitat_max_depth != -1.0 && habitat_min_depth != -1.0) {
      depth_filter_maxdist_ = habitat_max_depth;
      depth_filter_mindist_ = habitat_min_depth;
      RCLCPP_WARN(node_->get_logger(),
          "Using habitat simulator params, set depth_filter_range = [%.2f, %.2f] m",
          habitat_min_depth, habitat_max_depth);
    }
  }

  // Initialize point cloud data structures
  depth_cloud_.reset(new PointCloud3D());
  filtered_depth_cloud2d_.reset(new PointCloud2D());

  if (skip_pixel_ < 1 || depth_filter_margin_ < 0 || !std::isfinite(fx_) ||
      !std::isfinite(fy_) || fx_ <= 0.0 || fy_ <= 0.0 || !std::isfinite(cx_) ||
      !std::isfinite(cy_) || !std::isfinite(k_depth_scaling_factor_) ||
      k_depth_scaling_factor_ <= 0.0 || !std::isfinite(depth_filter_maxdist_) ||
      !std::isfinite(depth_filter_mindist_) || depth_filter_mindist_ < 0.0 ||
      depth_filter_maxdist_ <= depth_filter_mindist_)
    throw std::invalid_argument("Invalid camera intrinsics or depth filtering parameters");

  proj_points_cnt_ = 0;
  depth_image_.reset(new cv::Mat);
  camera_pos_.setZero();
  camera_q_.setIdentity();

  // Initialize state flags
  local_updated_ = false;
  esdf_need_update_ = false;
  map_ready_ = false;

  // Setup periodic timers for map updates and visualization
  if (!node_->get_parameter_or("synchronous_steps", false))
    esdf_timer_ = node_->create_wall_timer(100ms, std::bind(&MapROS::updateESDFCallback, this));
  vis_timer_ = node_->create_wall_timer(250ms, std::bind(&MapROS::visCallback, this));

  // Setup publishers for map visualization
  occupied_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("/grid_map/occupied", 10);
  unknown_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("/grid_map/unknown", 10);
  free_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("/grid_map/free", 10);
  occupied_inflate_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/occupied_inflate", 10);

  object_grid_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/occupancy_object", 10);
  esdf_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("/grid_map/esdf", 10);
  update_range_pub_ = node_->create_publisher<visualization_msgs::msg::Marker>(
      "/grid_map/update_range", 10);
  depth_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/depth_cloud", 10);
  filtered_depth_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/filtered_depth_cloud", 10);
  filtered_object_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/filtered_object_cloud", 10);
  all_object_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/all_object_cloud", 10);
  over_depth_object_cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/over_depth_object_cloud", 10);
  value_map_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("/grid_map/value_map", 10);
  confidence_map_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/grid_map/confidence_map", 10);

  // Initialize object tracking variables
  continue_over_depth_count_ = -1;
  itm_score_ = -1.0;
  map_start_time_ = node_->get_clock()->now();
  if (node_->get_parameter_or("synchronous_steps", false))
    return;

  // Setup subscribers for object detection and ITM scores
  detected_object_cloud_sub_ = node_->create_subscription<plan_env::msg::MultipleMasksWithConfidence>(
      "/detector/clouds_with_scores", 10,
      std::bind(&MapROS::detectedObjectCloudCallback, this, std::placeholders::_1));
  itm_score_sub_ = node_->create_subscription<std_msgs::msg::Float64>(
      "/blip2/cosine_score", 10,
      std::bind(&MapROS::itmScoreCallback, this, std::placeholders::_1));

  // Setup synchronized subscribers for depth image and pose data
  rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
  depth_sub_ = std::make_shared<message_filters::Subscriber<sensor_msgs::msg::Image>>(
      node_, "/map_ros/depth", qos_profile);
  pose_sub_ = std::make_shared<message_filters::Subscriber<nav_msgs::msg::Odometry>>(
      node_, "/map_ros/pose", qos_profile);

  sync_image_pose_ = std::make_shared<message_filters::Synchronizer<SyncPolicyImagePose>>(
      SyncPolicyImagePose(20), *depth_sub_, *pose_sub_);
  sync_image_pose_->registerCallback(
      std::bind(&MapROS::depthPoseCallback, this, std::placeholders::_1, std::placeholders::_2));
}

void MapROS::visCallback()
{
  // Publish all visualization topics
  if (occupied_pub_->get_subscription_count()) publishOccupied();
  if (occupied_inflate_pub_->get_subscription_count()) publishInfOccupied();
  if (object_grid_pub_->get_subscription_count()) publishObjectMap();
  if (unknown_pub_->get_subscription_count()) publishUnknown();
  if (free_pub_->get_subscription_count()) publishFree();
  if (value_map_pub_->get_subscription_count()) publishValueMap();
  // publishConfidenceMap();
  if (esdf_pub_->get_subscription_count()) publishESDFMap();
  // publishUpdateRange();
}

void MapROS::itmScoreCallback(const std_msgs::msg::Float64::SharedPtr msg)
{
  itm_score_ = std::isfinite(msg->data) ? msg->data : -1.0;
}

// Validate the entire observation before a service request can reset an episode or fuse a map.
bool MapROS::validDetections(const plan_env::msg::MultipleMasksWithConfidence& objects)
{
  if (objects.confidence_scores.size() != objects.point_clouds.size() ||
      objects.label_indices.size() != objects.point_clouds.size())
    return false;
  for (size_t i = 0; i < objects.point_clouds.size(); ++i) {
    const auto& cloud = objects.point_clouds[i];
    const auto confidence_score = objects.confidence_scores[i];
    const auto label = objects.label_indices[i];
    if (!std::isfinite(confidence_score) || confidence_score < 0.0 || confidence_score > 1.0 ||
        label < 0 || label >= 5 || cloud.width == 0 || cloud.height == 0 ||
        cloud.point_step < sizeof(float) * 3 ||
        static_cast<size_t>(cloud.width) * cloud.point_step > cloud.row_step ||
        static_cast<size_t>(cloud.row_step) * cloud.height != cloud.data.size())
      return false;
    const auto valid_xyz = [&](const char* axis) {
      return std::any_of(cloud.fields.begin(), cloud.fields.end(), [&](const auto& field) {
        return field.name == axis && field.datatype == sensor_msgs::msg::PointField::FLOAT32 &&
               field.count == 1 && field.offset <= cloud.point_step - sizeof(float);
      });
    };
    if (!valid_xyz("x") || !valid_xyz("y") || !valid_xyz("z"))
      return false;
  }
  return true;
}

void MapROS::detectedObjectCloudCallback(const plan_env::msg::MultipleMasksWithConfidence::SharedPtr msg)
{
  if (!validDetections(*msg)) {
    RCLCPP_ERROR(node_->get_logger(), "Invalid detection arrays or XYZ point cloud");
    return;
  }
  if (!depth_image_ || depth_image_->empty())
    return;

  auto t1 = node_->get_clock()->now();

  // Preserve the original optical-frame gate during the initial scan.
  Eigen::Vector3d euler =
      camera_q_.toRotationMatrix().eulerAngles(2, 1, 0);  // ZYX order: yaw, roll, pitch
  if (euler[2] < 0)
    euler[2] += M_PI;
  double camera_pitch = euler[2];
  if (camera_pitch < 1.5)
    return;

  const Eigen::Vector3d optical_axis = camera_q_ * Eigen::Vector3d::UnitZ();
  const auto previous_far_cloud = map_->object_map2d_->over_depth_object_cloud_;
  map_->object_map2d_->over_depth_object_cloud_.reset(new PointCloud3D());

  pcl::VoxelGrid<Point3D> voxel_filter;
  PointCloud3D::Ptr all_object_cloud(new PointCloud3D());
  PointCloud3D::Ptr filtered_all_object_cloud(new PointCloud3D());
  vector<DetectedObject> detected_objects;

  // Process each detected object in the message
  for (size_t i = 0; i < msg->confidence_scores.size(); i++) {
    const auto& cloud = msg->point_clouds[i];
    auto confidence_score = msg->confidence_scores[i];
    auto label = msg->label_indices[i];

    // Convert ROS2 message to PCL point cloud
    PointCloud3D::Ptr single_object_cloud(new PointCloud3D());
    pcl::fromROSMsg(cloud, *single_object_cloud);
    auto& pts = single_object_cloud->points;
    pts.erase(std::remove_if(pts.begin(), pts.end(), [](const auto& p) {
      return !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z);
    }), pts.end());
    if (pts.empty())
      continue;
    single_object_cloud->width = pts.size();
    single_object_cloud->height = 1;
    *all_object_cloud += *single_object_cloud;

    // Apply voxel grid downsampling to reduce computational load
    voxel_filter.setInputCloud(single_object_cloud);
    voxel_filter.setLeafSize(0.04f, 0.04f, 0.06f);
    voxel_filter.filter(*single_object_cloud);

    // Habitat reports axial depth. A point near the edge of the image can have
    // an in-range Z coordinate even when its Euclidean range exceeds max depth.
    PointCloud3D::Ptr measured(new PointCloud3D());
    PointCloud3D clipped;
    for (const auto& point : single_object_cloud->points) {
      const Eigen::Vector3d world(point.x, point.y, point.z);
      const double z = optical_axis.dot(world - camera_pos_);
      if (z <= depth_filter_mindist_)
        continue;
      if (z > depth_filter_maxdist_ - 0.10) {
        if (label == 0)
          clipped.push_back(point);
        continue;
      }
      measured->push_back(point);
    }
    // In both interfaces a fully clipped target supplies a bearing only.
    // Its points are never inserted into measured object clusters.
    if (measured->empty()) {
      if (!clipped.empty())
        *map_->object_map2d_->over_depth_object_cloud_ += clipped;
      continue;
    }
    single_object_cloud = measured;

    // Apply DBSCAN clustering to remove noise and outliers
    single_object_cloud = dbscan(single_object_cloud, 0.12f, 10);
    if (single_object_cloud == nullptr) {
      RCLCPP_ERROR(node_->get_logger(), "After DBSCAN, no point cloud cluster!!");
      continue;
    }

    if (single_object_cloud->points.empty()) {
      RCLCPP_ERROR(node_->get_logger(), "Single object point cloud is empty!!!");
      continue;
    }

    // Accumulate filtered object data
    *filtered_all_object_cloud += *single_object_cloud;
    DetectedObject detected_object;
    detected_object.cloud = single_object_cloud;
    detected_object.score = confidence_score;
    detected_object.label = label;
    detected_objects.push_back(detected_object);
  }

  auto& far_cloud = map_->object_map2d_->over_depth_object_cloud_;
  if (reuseFarDetection(!far_cloud->empty(), continue_over_depth_count_))
    far_cloud = previous_far_cloud;

  // Publish visualization point clouds for debugging and monitoring
  publishPointCloud(filtered_object_cloud_pub_, filtered_all_object_cloud);
  publishPointCloud(all_object_cloud_pub_, all_object_cloud);
  publishPointCloud(over_depth_object_cloud_pub_, map_->object_map2d_->over_depth_object_cloud_);

  // Update object map with processed detection results
  *map_->object_map2d_->all_object_clouds_ = *filtered_all_object_cloud;
  vector<int> detected_object_cluster_ids;
  map_->inputObjectCloud2D(detected_objects, detected_object_cluster_ids);

  // Extract observation data from depth sensor for objects not detected by vision
  getObservationObjectsCloud(detected_object_cluster_ids);

  double object_map_process_time = (node_->get_clock()->now() - t1).seconds();
  RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 10000,
      "[Calculating Time] Object Map process time = %.3f s", object_map_process_time);
}

void MapROS::updateESDFCallback()
{
  if (!esdf_need_update_)
    return;

  auto t1 = node_->get_clock()->now();
  map_->updateESDFMap();
  map_ready_ = true;
  esdf_need_update_ = false;
  double esdf_time = (node_->get_clock()->now() - t1).seconds();
  RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 50000,
      "[Calculating Time] ESDF Map process time = %.3f s", esdf_time);
}

bool MapROS::applyObservation(const plan_env::srv::PlanStep::Request::SharedPtr& frame)
{
  // Aliasing pointers share the request lifetime without copying images or XYZ data.
  const auto& k = frame->intrinsics;
  fx_ = k[0];
  fy_ = k[1];
  cx_ = k[2];
  cy_ = k[3];
  depth_filter_mindist_ = k[4];
  depth_filter_maxdist_ = k[5];
  itm_score_ = frame->itm_score;
  if (!depthPoseCallback({frame, &frame->depth}, {frame, &frame->camera}))
    return false;
  detectedObjectCloudCallback({frame, &frame->objects});
  updateESDFCallback();
  return true;
}

bool MapROS::depthPoseCallback(
    const sensor_msgs::msg::Image::ConstSharedPtr& img,
    const nav_msgs::msg::Odometry::ConstSharedPtr& pose)
{
  const auto& p = pose->pose.pose;
  Eigen::Vector3d position(p.position.x, p.position.y, p.position.z);
  Eigen::Quaterniond orientation(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
  const Eigen::Vector2d camera_pos = position.head<2>();
  if (!position.allFinite() || !std::isfinite(orientation.norm()) ||
      orientation.norm() < 1e-8 || !map_->isInMap(camera_pos) ||
      img->width == 0 || img->height == 0)
    return false;
  orientation.normalize();

  // Do not replace a valid camera pose with one from a rejected image.
  try {
    const auto cv_ptr = cv_bridge::toCvShare(img, img->encoding);
    if (img->encoding == sensor_msgs::image_encodings::TYPE_32FC1)
      cv_ptr->image.convertTo(*depth_image_, CV_16UC1, k_depth_scaling_factor_);
    else if (img->encoding == sensor_msgs::image_encodings::TYPE_8UC1)
      cv_ptr->image.convertTo(*depth_image_, CV_16UC1, k_depth_scaling_factor_ / 255.0);
    else if (img->encoding == sensor_msgs::image_encodings::TYPE_16UC1)
      cv_ptr->image.copyTo(*depth_image_);
    else {
      RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
          "Unsupported depth encoding: %s", img->encoding.c_str());
      return false;
    }
  } catch (const std::exception& e) {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
        "Ignoring invalid depth image: %s", e.what());
    return false;
  }
  camera_pos_ = position;
  camera_q_ = orientation;
  const Eigen::Vector3d forward = camera_q_ * Eigen::Vector3d::UnitZ();
  const double camera_yaw = std::atan2(forward.y(), forward.x());

  auto t1 = node_->get_clock()->now();

  // Process depth image into 3D point cloud and filter to 2D representation
  processDepthImage();
  filterPointCloudToXY();

  // Update occupancy grid with filtered depth data
  vector<Eigen::Vector2i> free_grids;
  map_->inputDepthCloud2D(filtered_depth_cloud2d_, camera_pos_, free_grids);
  double process_time = (node_->get_clock()->now() - t1).seconds();
  RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 50000,
      "[Calculating Time] Grid Map process time = %.3f s", process_time);

  t1 = node_->get_clock()->now();
  // Update semantic value map if ITM score is available
  if (itm_score_ != -1.0) {
    dilateGrids(free_grids, 1);
    const double hfov = 2.0 * std::atan(0.5 * img->width / fx_);
    map_->value_map_->updateValueMap(camera_pos, camera_yaw, free_grids, itm_score_, hfov);
  }
  double value_map_time = (node_->get_clock()->now() - t1).seconds();
  RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 50000,
      "[Calculating Time] Value Map process time = %.3f s", value_map_time);

  // Trigger ESDF update if local map has been updated
  if (local_updated_) {
    map_->clearAndInflateLocalMap();
    esdf_need_update_ = true;
    local_updated_ = false;
  }
  // A consumer can now distinguish a new observation from a queued pre-reset cloud.
  publishPointCloud(depth_cloud_pub_, depth_cloud_, &img->header.stamp);
  return true;
}

void MapROS::processDepthImage()
{
  proj_points_cnt_ = 0;

  if (!depth_image_ || depth_image_->empty())
    return;
  if (depth_image_->type() != CV_16UC1) {
    RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000, "Depth image must be CV_16UC1 after conversion");
    return;
  }

  const uint16_t* row_ptr;
  int cols = depth_image_->cols;
  int rows = depth_image_->rows;
  const int margin = std::min(depth_filter_margin_, std::min(rows, cols) / 2);
  const std::size_t max_points =
      static_cast<std::size_t>((rows + skip_pixel_ - 1) / skip_pixel_) *
      static_cast<std::size_t>((cols + skip_pixel_ - 1) / skip_pixel_);
  depth_cloud_->points.resize(max_points);
  double depth;
  Eigen::Matrix3d camera_r = camera_q_.toRotationMatrix();
  Eigen::Vector3d pt_cur, pt_world;
  const double inv_factor = 1.0 / k_depth_scaling_factor_;

  // Iterate through depth image pixels with margin and skipping for efficiency
  for (int v = margin; v < rows - margin; v += skip_pixel_) {
    row_ptr = depth_image_->ptr<uint16_t>(v);
    for (int u = margin; u < cols - margin; u += skip_pixel_) {
      // Convert pixel depth value to metric distance
      depth = row_ptr[u] * inv_factor * (depth_filter_maxdist_ - depth_filter_mindist_) +
              depth_filter_mindist_;

      // Apply depth range filtering
      if (depth > depth_filter_maxdist_)
        depth = depth_filter_maxdist_;
      else if (depth < depth_filter_mindist_)
        continue;

      // Project pixel to 3D camera coordinates
      pt_cur(0) = (u - cx_) * depth / fx_;
      pt_cur(1) = (v - cy_) * depth / fy_;
      pt_cur(2) = depth;

      // Transform to world coordinates
      pt_world = camera_r * pt_cur + camera_pos_;
      if (proj_points_cnt_ >= depth_cloud_->points.size())
        continue;
      auto& pt = depth_cloud_->points[proj_points_cnt_++];
      pt.x = pt_world[0];
      pt.y = pt_world[1];
      pt.z = pt_world[2];
    }
  }
  depth_cloud_->points.resize(proj_points_cnt_);
  depth_cloud_->width = proj_points_cnt_;
  depth_cloud_->height = 1;
  depth_cloud_->is_dense = true;
}

void MapROS::getObservationObjectsCloud(const std::vector<int>& filter_object_ids)
{
  vector<Eigen::Vector3d> bmins, bmaxs;
  map_->object_map2d_->getObjectBoxes(bmins, bmaxs);
  if (bmins.empty() || bmins.size() != bmaxs.size() || depth_cloud_->empty())
    return;
  // Downsample depth cloud for efficient processing
  PointCloud3D::Ptr filtered_depth_cloud(new PointCloud3D());
  pcl::VoxelGrid<Point3D> voxel_filter;
  voxel_filter.setInputCloud(depth_cloud_);
  voxel_filter.setLeafSize(0.1f, 0.1f, 0.1f);
  voxel_filter.filter(*filtered_depth_cloud);

  vector<char> filter_object_flag(bmins.size(), 0);
  for (int id : filter_object_ids)
    if (id >= 0 && static_cast<size_t>(id) < filter_object_flag.size())
      filter_object_flag[id] = 1;

  // Use CropBox filter to extract points within object bounding boxes
  pcl::CropBox<Point3D> crop_box_filter;
  crop_box_filter.setInputCloud(filtered_depth_cloud);
  vector<pcl::shared_ptr<PointCloud3D>> observation_clouds;

  for (size_t i = 0; i < bmins.size(); i++) {
    PointCloud3D::Ptr cloud_filtered(new PointCloud3D);
    if (filter_object_flag[i])
      observation_clouds.push_back(cloud_filtered);  // Empty cloud for detected objects
    else {
      // Extract points within bounding box for undetected objects
      double inf = 0.2f;  // Inflation factor for bounding box
      Eigen::Vector4f min_point(bmins[i][0] - inf, bmins[i][1] - inf, bmins[i][2] - inf, 1.0);
      Eigen::Vector4f max_point(bmaxs[i][0] + inf, bmaxs[i][1] + inf, bmaxs[i][2] + inf, 1.0);
      crop_box_filter.setMin(min_point);
      crop_box_filter.setMax(max_point);
      crop_box_filter.filter(*cloud_filtered);
      observation_clouds.push_back(cloud_filtered);
    }
  }

  // Update object map with observation data (using max of 0 and ITM score)
  map_->object_map2d_->inputObservationObjectsCloud(observation_clouds, max(0.0, itm_score_));
}

void MapROS::filterPointCloudToXY()
{
  // Default ground height assumption (currently set to 0)
  double cur_floor_height = 0.0;
  double virtual_ground = virtual_ground_height_;

  auto t1 = node_->get_clock()->now();
  PointCloud3D::Ptr filtered_cloud_3d(new PointCloud3D());
  PointCloud3D::Ptr down_depth_cloud_3d(new PointCloud3D());
  PointCloud3D::Ptr under_ground_cloud_3d(new PointCloud3D());
  PointCloud2D::Ptr under_ground_cloud_2d(new PointCloud2D());

  // Downsample point cloud for efficient processing
  pcl::VoxelGrid<Point3D> voxel_filter;
  voxel_filter.setInputCloud(depth_cloud_);
  voxel_filter.setLeafSize(0.04f, 0.04f, 0.1f);  // Different resolution for XY vs Z
  voxel_filter.filter(*down_depth_cloud_3d);

  filtered_depth_cloud2d_->clear();

  // Separate points by height categories
  for (size_t i = 0; i < down_depth_cloud_3d->points.size(); i++) {
    Point3D pt;
    pt.x = down_depth_cloud_3d->points[i].x;
    pt.y = down_depth_cloud_3d->points[i].y;
    pt.z = down_depth_cloud_3d->points[i].z;

    // Points below virtual ground (for virtual ground generation)
    if (down_depth_cloud_3d->points[i].z < cur_floor_height + virtual_ground)
      under_ground_cloud_3d->points.push_back(pt);
    // Points in obstacle height range
    else if (down_depth_cloud_3d->points[i].z > cur_floor_height + filter_min_height_ &&
             down_depth_cloud_3d->points[i].z < cur_floor_height + filter_max_height_)
      filtered_cloud_3d->points.push_back(pt);
  }

  pcl::RadiusOutlierRemoval<Point3D> outrem;

  // Remove outliers from obstacle points (handles noisy depth data from datasets)
  if (!filtered_cloud_3d->points.empty()) {
    outrem.setInputCloud(filtered_cloud_3d);
    outrem.setRadiusSearch(0.3);         // Search radius for neighbors
    outrem.setMinNeighborsInRadius(35);  // Minimum neighbor threshold
    outrem.filter(*filtered_cloud_3d);
  }

  publishPointCloud(filtered_depth_cloud_pub_, filtered_cloud_3d);

  // Project 3D obstacle points to 2D for occupancy mapping
  for (auto pt : filtered_cloud_3d->points) {
    Point2D pt_xy;
    pt_xy.x = pt.x;
    pt_xy.y = pt.y;
    filtered_depth_cloud2d_->points.push_back(pt_xy);
  }

  // Remove outliers from under-ground points (handles noisy depth data)
  if (!under_ground_cloud_3d->points.empty()) {
    outrem.setInputCloud(under_ground_cloud_3d);
    outrem.setRadiusSearch(0.21);        // Smaller search radius for ground points
    outrem.setMinNeighborsInRadius(40);  // Higher neighbor threshold
    outrem.filter(*under_ground_cloud_3d);
  }

  // Add virtual ground points to prevent getting stuck when going downstairs
  Eigen::Vector3d euler =
      camera_q_.toRotationMatrix().eulerAngles(2, 1, 0);  // ZYX order: yaw roll pitch
  if (euler[2] < 0)
    euler[2] += M_PI;
  double camera_pitch = euler[2];

  // When camera is pointing down (pitch > 1.5 rad) and under-ground points exist
  if (camera_pitch > 1.5 && !under_ground_cloud_3d->points.empty()) {
    for (auto pt : under_ground_cloud_3d->points) {
      Eigen::Vector3d pt_pos = Eigen::Vector3d(pt.x, pt.y, pt.z);
      Eigen::Vector2d ground_pos;

      // Interpolate ray from camera to point, finding intersection with virtual ground
      if (interpolateLineAtZ(pt_pos, camera_pos_, cur_floor_height + virtual_ground, ground_pos)) {
        Point2D pt_xy;
        pt_xy.x = ground_pos(0);
        pt_xy.y = ground_pos(1);
        filtered_depth_cloud2d_->points.push_back(pt_xy);
        under_ground_cloud_2d->points.push_back(pt_xy);
      }
    }
    map_->inputVirtualGround(under_ground_cloud_2d);
  }

  double filter_time = (node_->get_clock()->now() - t1).seconds();
  if (filter_time > 0.1) {
    RCLCPP_WARN(node_->get_logger(),
        "Filter point cloud time maybe a little long = %.3f ms", filter_time * 1000);
  }
}

bool MapROS::interpolateLineAtZ(
    const Eigen::Vector3d& A, const Eigen::Vector3d& B, double target_z, Eigen::Vector2d& P)
{
  // Check if target_z is between A.z and B.z (intersection possible)
  if ((A.z() - target_z) * (B.z() - target_z) > 0)
    return false;  // target_z not within segment bounds

  // A horizontal segment has no unique intersection with the target plane.
  const double denominator = B.z() - A.z();
  if (std::abs(denominator) < 1e-9)
    return false;
  // Calculate interpolation parameter t (0 = point A, 1 = point B)
  double t = (target_z - A.z()) / denominator;

  // Linear interpolation for X and Y coordinates
  double x = A.x() + t * (B.x() - A.x());
  double y = A.y() + t * (B.y() - A.y());
  P = Eigen::Vector2d(x, y);
  return true;
}

PointCloud3D::Ptr MapROS::dbscan(const PointCloud3D::Ptr& cloud, double eps, int minPts)
{
  if (!cloud || cloud->empty() || !std::isfinite(eps) || eps <= 0.0 || minPts < 1) {
    RCLCPP_ERROR(node_->get_logger(), "[DBSCAN] Input cloud is empty!");
    return nullptr;
  }

  // Build KD-tree for efficient neighbor search
  pcl::search::KdTree<Point3D>::Ptr tree(new pcl::search::KdTree<Point3D>);
  tree->setInputCloud(cloud);
  std::vector<pcl::PointIndices> cluster_indices;

  // Use PCL's EuclideanClusterExtraction to implement DBSCAN-like clustering
  pcl::EuclideanClusterExtraction<Point3D> ec;
  ec.setClusterTolerance(eps);                 // Neighborhood radius
  ec.setMinClusterSize(minPts);                // Minimum points per cluster
  ec.setMaxClusterSize(cloud->points.size());  // Maximum cluster size (full cloud)
  ec.setSearchMethod(tree);                    // Set KD-Tree for neighbor search
  ec.setInputCloud(cloud);                     // Input point cloud
  ec.extract(cluster_indices);                 // Extract clustering results

  // Return null if no clusters found
  if (cluster_indices.empty()) {
    RCLCPP_WARN(node_->get_logger(), "[DBSCAN] No clusters found!");
    return nullptr;
  }

  // Find the largest cluster by counting points
  int largest_cluster_index = -1;
  size_t max_size = 0;
  for (size_t i = 0; i < cluster_indices.size(); ++i) {
    if (cluster_indices[i].indices.size() > max_size) {
      max_size = cluster_indices[i].indices.size();
      largest_cluster_index = i;
    }
  }

  // Create new point cloud containing only the largest cluster
  PointCloud3D::Ptr largest_cluster(new PointCloud3D);
  for (int idx : cluster_indices[largest_cluster_index].indices)
    largest_cluster->points.push_back(cloud->points[idx]);
  return largest_cluster;
}

}  // namespace apexnav_planner
