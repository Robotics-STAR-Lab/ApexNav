#include <exploration_manager/exploration_fsm.h>
#include <exploration_manager/exploration_manager.h>
#include <exploration_manager/exploration_data.h>
#include <plan_env/map_ros.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace apexnav_planner {
namespace {
using Observation = plan_env::srv::PlanStep::Request;

bool coherentStamp(const Observation& frame)
{
  const auto& stamp = frame.depth.header.stamp;
  return frame.camera.header.stamp == stamp && frame.odom.header.stamp == stamp &&
         std::all_of(frame.objects.point_clouds.begin(), frame.objects.point_clouds.end(),
             [&](const auto& cloud) { return cloud.header.stamp == stamp; });
}

bool sameObservation(const Observation& cached, Observation retry)
{
  // The bridge gives a repeated observation a fresh, shared ROS time. Only
  // retries need a copy. Compare all other fields including depth and XYZ.
  const auto& stamp = cached.depth.header.stamp;
  retry.depth.header.stamp = retry.camera.header.stamp = retry.odom.header.stamp = stamp;
  for (auto& cloud : retry.objects.point_clouds)
    cloud.header.stamp = stamp;
  return cached == retry;
}

bool validPose(const geometry_msgs::msg::Pose& pose)
{
  const auto& p = pose.position;
  const auto& q = pose.orientation;
  const double norm = Eigen::Quaterniond(q.w, q.x, q.y, q.z).norm();
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
         std::isfinite(norm) && norm > 1e-8;
}
// The step bridge sends normalized native-order floats. Validate them here as
// direct ROS clients are also able to call PlanStep without the Python bridge.
bool validDepth(const sensor_msgs::msg::Image& depth)
{
  if (depth.encoding != "32FC1" || !depth.width || !depth.height ||
      depth.width > 8192 || depth.height > 8192 ||
      depth.step != sizeof(float) * depth.width ||
      depth.data.size() != static_cast<size_t>(depth.step) * depth.height)
    return false;
  const uint16_t marker = 1;
  const bool big_endian = *reinterpret_cast<const unsigned char*>(&marker) == 0;
  if (static_cast<bool>(depth.is_bigendian) != big_endian)
    return false;
  for (size_t offset = 0; offset < depth.data.size(); offset += sizeof(float)) {
    float sample;
    std::memcpy(&sample, depth.data.data() + offset, sizeof(sample));
    if (!(sample >= 0.0f && sample <= 1.0f))
      return false;
  }
  return true;
}
}  // namespace

void ExplorationFSM::planStep(const Step::Request::SharedPtr request,
    Step::Response::SharedPtr response)
{
  const auto& req = *request;
  auto& res = *response;
  res.episode = req.episode;
  res.step = req.step;
  res.action = ACTION::STOP;
  if (req.episode == 0 || retired_episodes_.count(req.episode) || !coherentStamp(req)) {
    res.error = "Invalid episode or mismatched frame stamps";
    return;
  }
  const bool new_episode = !last_step_.ok || req.episode != last_step_.episode;
  if (!new_episode && req.step == last_step_.step) {
    if (last_request_ && sameObservation(*last_request_, req))
      res = last_step_;
    else
      res.error = "Step already used for a different observation";
    return;
  }
  if ((new_episode && req.step != 0) || (!new_episode &&
       (req.step != last_step_.step + 1 || last_step_.action == ACTION::STOP))) {
    res.error = "Retired episode or unexpected step number";
    return;
  }
  const auto& k = req.intrinsics;
  if (!std::all_of(k.begin(), k.end(), [](double v) { return std::isfinite(v); }) ||
      k[0] <= 0 || k[1] <= 0 || k[2] < 0 || k[2] >= req.depth.width ||
      k[3] < 0 || k[3] >= req.depth.height || k[4] < 0 || k[5] <= k[4]) {
    res.error = "Invalid camera intrinsics or depth range";
    return;
  }
  const auto& objects = req.objects;
  const auto& v = req.odom.twist.twist.linear;
  const auto& w = req.odom.twist.twist.angular;
  if (!Eigen::Vector3d(v.x, v.y, v.z).allFinite() || !Eigen::Vector3d(w.x, w.y, w.z).allFinite() ||
      !validPose(req.odom.pose.pose) || !validPose(req.camera.pose.pose) ||
      !std::isfinite(req.confidence_threshold) || req.confidence_threshold < 0 ||
      req.confidence_threshold > 1 || !std::isfinite(req.itm_score) ||
      req.itm_score < -1 || req.itm_score > 1 ||
      !MapROS::validDetections(objects) || !validDepth(req.depth)) {
    res.error = "Invalid observation metadata";
    return;
  }
  const auto& pos = req.odom.pose.pose.position;
  const auto& camera = req.camera.pose.pose.position;
  if (!expl_manager_->sdf_map_->isInMap(Eigen::Vector2d(pos.x, pos.y)) ||
      !expl_manager_->sdf_map_->isInMap(Eigen::Vector2d(camera.x, camera.y))) {
    res.error = "Pose outside map";
    return;
  }
  try {
    if (new_episode && last_step_.ok) {
      retired_episodes_.insert(last_step_.episode);
      init(node_);
    }
    expl_manager_->object_map2d_->setConfidenceThreshold(req.confidence_threshold);
    fd_->have_confidence_ = true;
    odometryCallback({request, &request->odom});
    if (!expl_manager_->sdf_map_->rosInterface().applyObservation(request)) {
      res.error = "Depth processing failed";
      return;
    }
    advancePlanner();
    res.action = fd_->newest_action_;
    res.state = fd_->final_result_;
    res.result = exploration_result_;
    res.ok = true;
    last_request_ = request;
    last_step_ = res;
  } catch (const std::exception& e) {
    res.error = e.what();
    RCLCPP_ERROR(node_->get_logger(), "Planning failed: %s", e.what());
  }
}
}  // namespace apexnav_planner
