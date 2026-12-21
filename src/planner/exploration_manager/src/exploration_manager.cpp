/**
 * @file exploration_manager.cpp
 * @brief Implementation of exploration manager for autonomous semantic navigation
 * @author Zager-Zhang
 *
 * This file implements the ExplorationManager class that handles various
 * exploration strategies including distance-based, semantic-based, hybrid,
 * and TSP-optimized frontier selection for autonomous robot exploration.
 */

#include <exploration_manager/exploration_manager.h>
#include <exploration_manager/exploration_data.h>
#include <plan_env/map_ros.h>
#include <path_searching/kino_astar.h>
#include <trajectory_manager/optimizer.h>
#include <chrono>
#include <cmath>
#include <utility>

using namespace Eigen;

namespace apexnav_planner {

ExplorationManager::~ExplorationManager() = default;

void ExplorationManager::initialize(rclcpp::Node::SharedPtr node)
{
  node_ = node;

  // Initialize SDF map and get object map reference
  sdf_map_.reset(new SDFMap2D);
  sdf_map_->initMap(node_);
  object_map2d_ = sdf_map_->object_map2d_;

  // Initialize frontier map and path finder
  frontier_map2d_.reset(new FrontierMap2D(sdf_map_, node_));
  path_finder_.reset(new Astar2D);
  path_finder_->init(node_, sdf_map_);

  // Initialize exploration data and parameter containers
  ed_.reset(new ExplorationData);
  ep_.reset(new ExplorationParam);

  // Load exploration parameters from ROS2 parameter server
  if (!node_->has_parameter("exploration/policy")) {
    node_->declare_parameter("exploration/policy", 0);
  }
  if (!node_->has_parameter("exploration/sigma_threshold")) {
    node_->declare_parameter("exploration/sigma_threshold", 0.030);
  }
  if (!node_->has_parameter("exploration/max_to_mean_threshold")) {
    node_->declare_parameter("exploration/max_to_mean_threshold", 1.2);
  }
  if (!node_->has_parameter("exploration/max_to_mean_percentage")) {
    node_->declare_parameter("exploration/max_to_mean_percentage", 0.95);
  }

  ep_->policy_mode_ = node_->get_parameter("exploration/policy").as_int();
  ep_->sigma_threshold_ = node_->get_parameter("exploration/sigma_threshold").as_double();
  ep_->max_to_mean_threshold_ = node_->get_parameter("exploration/max_to_mean_threshold").as_double();
  ep_->max_to_mean_percentage_ = node_->get_parameter("exploration/max_to_mean_percentage").as_double();

  // Get map parameters for ray casting initialization
  double resolution = sdf_map_->getResolution();
  Eigen::Vector2d origin, size;
  sdf_map_->getRegion(origin, size);

  // Initialize ray caster for collision checking and TSP service client
  ray_caster2d_.reset(new RayCaster2D);
  ray_caster2d_->setParams(resolution, origin);
  tsp_cb_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  tsp_client_ = node_->create_client<lkh_mtsp_solver::srv::SolveTour>(
      "solve_tour", rclcpp::ServicesQoS(), tsp_cb_group_);

  // Initialize KinoAstar and GCopter for real-world trajectory planning
  if (node_->get_parameter_or("is_real_world", false)) {
    kinoastar_.reset(new KinoAstar(node_, sdf_map_));
    kinoastar_->init();
    Config gcopter_config(node_);
    gcopter_.reset(new Gcopter(gcopter_config, node_, sdf_map_, kinoastar_));
  }
}

int ExplorationManager::planNextBestPoint(const Vector3d& pos, const double& yaw)
{
  Vector2d pos2d = Vector2d(pos(0), pos(1));
  auto t1 = node_->get_clock()->now();
  auto t2 = t1;

  // Clear previous planning results
  ed_->tsp_tour_.clear();
  ed_->next_best_path_.clear();
  ed_->target_cluster_ = -1;
  using Selection = ObjectMap2D::Selection;
  // Keep the selected cluster and path together, including fallback searches.
  const auto approach = [&](const ObjectMap2D::Candidate& candidate, bool extreme) {
    const bool found = extreme ?
        searchObjectPathExtreme(pos, candidate.cloud, ed_->next_pos_, ed_->next_best_path_) :
        searchObjectPath(pos, candidate.cloud, ed_->next_pos_, ed_->next_best_path_);
    if (found)
      ed_->target_cluster_ = candidate.cluster;
    return found;
  };
  for (const auto& target : object_map2d_->candidates(Selection::Confident))
    if (approach(target, false))
      return SEARCH_BEST_OBJECT;

  // ==================== Navigation Mode: Over-Depth Objects ====================
  if (!object_map2d_->over_depth_object_cloud_->points.empty()) {
    RCLCPP_WARN(node_->get_logger(), "[Navigation Mode (Over Depth)] Get over depth object cloud");
    if (searchObjectPath(
            pos, object_map2d_->over_depth_object_cloud_, ed_->next_pos_, ed_->next_best_path_))
      return SEARCH_OVER_DEPTH_OBJECT;
  }

  // ==================== Exploration Mode: Frontier-Based Planning ====================
  // Apply selected exploration policy to choose next frontier
  Eigen::Vector2d next_best_pos;
  std::vector<Eigen::Vector2d> next_best_path;
  chooseExplorationPolicy(pos2d, ed_->frontier_averages_, next_best_pos, next_best_path);

  // Handle case when no passable frontiers are found
  if (next_best_path.empty()) {
    RCLCPP_WARN(node_->get_logger(), "Maybe no passable frontier.");

    // Only allocate lower-confidence clouds if ordinary exploration failed.
    const auto possible = object_map2d_->candidates(Selection::Possible);
    if (!possible.empty() && approach(possible.front(), false))
      return SEARCH_SUSPICIOUS_OBJECT;
    chooseExplorationPolicy(
        pos2d, ed_->dormant_frontier_averages_, next_best_pos, next_best_path);

    // Extreme search mode when all normal options fail
    if (next_best_path.empty()) {
      // Try each target once with relaxed path constraints. Merging clusters
      // would lose the identity needed to confirm arrival.
      for (const auto& candidate : object_map2d_->candidates(Selection::AnyTarget))
        if (approach(candidate, true))
          return SEARCH_EXTREME;

      // MapROS owns the bounded lifetime of far observations.
      const auto& far_cloud = object_map2d_->over_depth_object_cloud_;
      if (!far_cloud->empty() &&
          searchObjectPathExtreme(pos, far_cloud, ed_->next_pos_, ed_->next_best_path_)) {
        return SEARCH_EXTREME;
      }
    }

    // Final error handling when no valid targets exist
    if (next_best_path.empty()) {
      if (ed_->frontiers_.empty()) {
        RCLCPP_ERROR(node_->get_logger(), "No coverable frontier!!");
        return NO_COVERABLE_FRONTIER;
      }
      else {
        RCLCPP_ERROR(node_->get_logger(), "No passable frontier!!");
        return NO_PASSABLE_FRONTIER;
      }
    }
  }

  // Store successful planning results
  ed_->next_pos_ = next_best_pos;
  ed_->next_best_path_ = next_best_path;

  // Performance monitoring
  double total_time = (node_->get_clock()->now() - t2).seconds();
  if (total_time > 0.25) {
    RCLCPP_ERROR(node_->get_logger(), "[Plan NBV] Total time %.2lf s too long!!!", total_time);
  }

  return EXPLORATION;
}

void ExplorationManager::chooseExplorationPolicy(Vector2d cur_pos, vector<Vector2d> frontiers,
    Vector2d& next_best_pos, vector<Vector2d>& next_best_path)
{
  switch (ep_->policy_mode_) {
    case ExplorationParam::DISTANCE:
      RCLCPP_WARN(node_->get_logger(), "[Exploration Mode] Find Closest Frontier");
      findClosestFrontierPolicy(cur_pos, frontiers, next_best_pos, next_best_path);
      break;

    case ExplorationParam::SEMANTIC:
      RCLCPP_WARN(node_->get_logger(), "[Exploration Mode] Find Highest Semantic Value Frontier");
      findHighestSemanticsFrontierPolicy(cur_pos, frontiers, next_best_pos, next_best_path);
      break;

    case ExplorationParam::HYBRID:
      RCLCPP_WARN(node_->get_logger(), "[Exploration Mode] Working on Hybrid Mode");
      hybridExplorePolicy(cur_pos, frontiers, next_best_pos, next_best_path);
      break;

    case ExplorationParam::TSP_DIST: {
      RCLCPP_WARN(node_->get_logger(), "[Exploration Mode] Working on TSP Distance Mode");
      vector<SemanticFrontier> reachable;
      for (const auto& point : frontiers) {
        SemanticFrontier route{};
        if (!searchFrontierPath(cur_pos, point, route.position, route.path))
          continue;
        route.path_length = Astar2D::pathLength(route.path);
        reachable.push_back(std::move(route));
      }
      findTSPTourPolicy(cur_pos, std::move(reachable), next_best_pos, next_best_path);
      break;
    }

    default:
      RCLCPP_WARN(node_->get_logger(), "[Exploration Mode] Unknown Mode");
      break;
  }
}

void ExplorationManager::hybridExplorePolicy(Vector2d cur_pos, vector<Vector2d> frontiers,
    Vector2d& next_best_pos, vector<Vector2d>& next_best_path)
{
  double std_dev_threshold = ep_->sigma_threshold_;
  double max_to_mean_threshold = ep_->max_to_mean_threshold_;
  vector<SemanticFrontier> sem_frontiers;
  getSortedSemanticFrontiers(cur_pos, frontiers, sem_frontiers);
  if (sem_frontiers.empty())
    return;

  double std_dev, max_to_mean, mean;
  calcSemanticFrontierInfo(sem_frontiers, std_dev, max_to_mean, mean);

  // Decide between exploitation and exploration based on semantic statistics
  if (mean > 1e-9 && std_dev > std_dev_threshold && max_to_mean > max_to_mean_threshold) {
    RCLCPP_WARN(node_->get_logger(), "Exploit the semantic value (TSP)!!");
    vector<SemanticFrontier> high_sem_frontiers;

    // Select high-value frontiers for TSP optimization
    for (auto& sem_frontier : sem_frontiers) {
      double auto_max_to_mean_threshold =
          std::max(max_to_mean_threshold, ep_->max_to_mean_percentage_ * max_to_mean);
      if (sem_frontier.semantic_value / mean < auto_max_to_mean_threshold)
        break;
      high_sem_frontiers.push_back(std::move(sem_frontier));
    }
    findTSPTourPolicy(cur_pos, std::move(high_sem_frontiers), next_best_pos, next_best_path);
  }
  else {
    // Each reachable frontier already has an A* path for this observation.
    const auto closest = std::min_element(sem_frontiers.begin(), sem_frontiers.end(),
        [](const auto& a, const auto& b) { return a.path_length < b.path_length; });
    next_best_pos = closest->position;
    next_best_path = std::move(closest->path);
  }
}

void ExplorationManager::findHighestSemanticsFrontierPolicy(Vector2d cur_pos,
    vector<Vector2d> frontiers, Vector2d& next_best_pos, vector<Vector2d>& next_best_path)
{
  next_best_path.clear();

  // Container for frontier-value pairs for sorting
  vector<pair<Vector2d, double>> frontier_values;

  // Compute semantic value for each frontier
  for (auto frontier : frontiers) {
    Vector2i idx;
    sdf_map_->posToIndex(frontier, idx);
    auto nbrs = allNeighbors(idx, 2);  // 5x5 neighborhood

    // Find maximum semantic value in local neighborhood
    double value = sdf_map_->value_map_->getValue(idx);
    for (auto nbr : nbrs) value = std::max(value, sdf_map_->value_map_->getValue(nbr));

    frontier_values.emplace_back(frontier, value);
  }

  // Sort by semantic value (descending), then by distance (ascending)
  auto compareFrontiers = [&cur_pos](
                              const pair<Vector2d, double>& a, const pair<Vector2d, double>& b) {
    if (a.second != b.second) {
      return a.second > b.second;  // Higher semantic value first
    }
    else {
      double dist_a = (a.first - cur_pos).norm();
      double dist_b = (b.first - cur_pos).norm();
      return dist_a < dist_b;  // Closer distance first for tie-breaking
    }
  };

  std::sort(frontier_values.begin(), frontier_values.end(), compareFrontiers);

  // Update frontier list with sorted order
  frontiers.clear();
  for (const auto& fv : frontier_values) {
    frontiers.push_back(fv.first);
  }

  // Select first reachable frontier from sorted list
  for (int i = 0; i < (int)frontiers.size(); i++) {
    std::vector<Eigen::Vector2d> tmp_path;
    Eigen::Vector2d tmp_pos;
    if (!searchFrontierPath(cur_pos, frontiers[i], tmp_pos, tmp_path))
      continue;
    next_best_pos = tmp_pos;
    next_best_path = tmp_path;
    break;
  }
}

void ExplorationManager::findClosestFrontierPolicy(Vector2d cur_pos, vector<Vector2d> frontiers,
    Vector2d& next_best_pos, vector<Vector2d>& next_best_path)
{
  next_best_path.clear();

  // Sort frontiers by Euclidean distance for efficient processing
  std::sort(frontiers.begin(), frontiers.end(), [&cur_pos](const Vector2d& a, const Vector2d& b) {
    return (a - cur_pos).norm() < (b - cur_pos).norm();
  });

  double min_len = std::numeric_limits<double>::max();

  // Find the frontier with shortest actual path length
  for (int i = 0; i < (int)frontiers.size(); i++) {
    // Skip if Euclidean distance already exceeds best path length
    if ((frontiers[i] - cur_pos).norm() >= min_len)
      continue;

    std::vector<Eigen::Vector2d> tmp_path;
    Eigen::Vector2d tmp_pos;

    // Attempt path planning to this frontier
    if (!searchFrontierPath(cur_pos, frontiers[i], tmp_pos, tmp_path))
      continue;

    // Update best solution if this path is shorter
    double len = Astar2D::pathLength(tmp_path);
    if (len < min_len) {
      min_len = len;
      next_best_pos = tmp_pos;
      next_best_path = tmp_path;
    }
  }
}

void ExplorationManager::findTSPTourPolicy(const Vector2d& cur_pos, vector<SemanticFrontier> routes,
    Vector2d& next_best_pos, vector<Vector2d>& next_best_path)
{
  next_best_path.clear();
  if (routes.empty())
    return;

  vector<int> indices;
  computeATSPTour(routes, indices);
  if (indices.empty()) {
    // Keep the existing fallback when the tour service is unavailable.
    const auto closest = std::min_element(routes.begin(), routes.end(),
        [](const auto& a, const auto& b) { return a.path_length < b.path_length; });
    indices.push_back(static_cast<int>(closest - routes.begin()));
  }
  ed_->tsp_tour_.push_back(cur_pos);
  for (const auto idx : indices) {
    if (idx < 0 || static_cast<size_t>(idx) >= routes.size())
      continue;
    ed_->tsp_tour_.push_back(routes[idx].position);
    if (next_best_path.empty()) {
      next_best_pos = routes[idx].position;
      next_best_path = std::move(routes[idx].path);
    }
  }
}

double ExplorationManager::computePathCost(const Vector2d& pos1, const Vector2d& pos2)
{
  if (path_finder_->astarSearch(pos1, pos2, 0.25, 0.002) == Astar2D::REACH_END)
    return Astar2D::pathLength(path_finder_->getPath());
  return 10000.0;
}

void ExplorationManager::computeATSPTour(
    const vector<SemanticFrontier>& frontiers, vector<int>& indices)
{
  indices.clear();
  if (frontiers.empty()) {
    RCLCPP_ERROR(node_->get_logger(), "No frontier to compute tsp!");
    return;
  }
  else if (frontiers.size() == 1) {
    indices.push_back(0);
    return;
  }
  using Tour = lkh_mtsp_solver::srv::SolveTour;
  using Clock = std::chrono::steady_clock;
  Clock::duration budget = std::chrono::seconds(2);
  const bool fits = frontiers.size() + 1 <= Tour::Request::MAX_DIMENSION;
  bool ready = tsp_client_->service_is_ready();
  // Discovery can lag behind the first synchronized observation. The wait and
  // the solver RPC share the existing budget. Topic mode still falls back immediately.
  if (fits && !ready && node_->get_parameter_or("synchronous_steps", false)) {
    const auto started = Clock::now();
    ready = tsp_client_->wait_for_service(budget);
    budget -= Clock::now() - started;
  }
  if (!fits || !ready || budget <= Clock::duration::zero()) {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 10000,
        "Tour service unavailable or too many frontiers, using the nearest reachable one");
    return;
  }
  const Eigen::MatrixXd cost_mat = frontierCosts(frontiers,
      [this](const Vector2d& a, const Vector2d& b) { return computePathCost(a, b); });
  auto request = std::make_shared<Tour::Request>();
  request->dimension = cost_mat.rows();
  request->costs.reserve(cost_mat.size());
  for (int i = 0; i < cost_mat.rows(); ++i) {
    for (int j = 0; j < cost_mat.cols(); ++j) {
      const double cost = cost_mat(i, j);
      if (!std::isfinite(cost) || cost < 0.0)
        return;
      request->costs.push_back(static_cast<int32_t>(
          std::min(100.0 * cost, static_cast<double>(Tour::Request::MAX_COST))));
    }
  }
  auto result = tsp_client_->async_send_request(request);
  if (result.wait_for(budget) != std::future_status::ready) {
    tsp_client_->remove_pending_request(result);
    RCLCPP_WARN(node_->get_logger(), "Tour service timed out");
    return;
  }
  const auto response = result.get();
  if (!response->success || response->order.size() != frontiers.size()) {
    RCLCPP_WARN(node_->get_logger(), "Invalid solver response: %s", response->message.c_str());
    return;
  }
  vector<bool> seen(request->dimension, false);
  for (int vertex : response->order) {
    if (vertex <= 0 || static_cast<size_t>(vertex) >= seen.size() || seen[vertex]) {
      indices.clear();
      return;
    }
    seen[vertex] = true;
    indices.push_back(vertex - 1);
  }
}

Vector2d ExplorationManager::findNearestObjectPoint(
    const Vector3d& start, const pcl::shared_ptr<pcl::PointCloud<pcl::PointXYZ>>& object_cloud)
{
  if (!object_cloud || object_cloud->empty()) {
    RCLCPP_ERROR(node_->get_logger(), "[Bug] Object cloud is empty.");
    return Vector2d(-1000.0, -1000.0);
  }

  // Only one query is needed. A linear scan avoids copying the cloud and
  // constructing a separate k-d tree for every planning step.
  double best_distance = std::numeric_limits<double>::infinity();
  Vector2d nearest(-1000.0, -1000.0);
  for (const auto& pt : object_cloud->points) {
    const double d = (start - Vector3d(pt.x, pt.y, pt.z)).squaredNorm();
    if (d < best_distance) {
      best_distance = d;
      nearest = Vector2d(pt.x, pt.y);
    }
  }
  return nearest;
}

bool ExplorationManager::trySearchObjectPathWithDistance(const Vector2d& start2d,
    const Vector2d& object_pose, double distance, double max_search_time,
    Eigen::Vector2d& refined_pos, std::vector<Eigen::Vector2d>& refined_path,
    const std::string& debug_msg)
{
  if (path_finder_->astarSearch(start2d, object_pose, distance, max_search_time) ==
      Astar2D::REACH_END) {
    std::vector<Eigen::Vector2d> path = path_finder_->getPath();
    // The object itself may occupy an obstacle. Keep the already searched
    // path up to its last known free point instead of starting a second A*.
    while (!path.empty() && (sdf_map_->getOccupancy(path.back()) != SDFMap2D::FREE ||
                             sdf_map_->getInflateOccupancy(path.back()) == 1))
      path.pop_back();
    if (path.empty())
      return false;
    refined_pos = path.back();
    refined_path = std::move(path);
    RCLCPP_DEBUG(node_->get_logger(), "%s", debug_msg.c_str());
    return true;
  }
  return false;
}

bool ExplorationManager::searchObjectPath(const Vector3d& start,
    const pcl::shared_ptr<pcl::PointCloud<pcl::PointXYZ>>& object_cloud,
    Eigen::Vector2d& refined_pos, std::vector<Eigen::Vector2d>& refined_path)
{
  const double max_search_time = 0.2;  // Maximum planning time per attempt
  if (!object_cloud || object_cloud->points.empty())
    return false;
  Vector2d start2d = Vector2d(start(0), start(1));

  // Find nearest accessible point in object cloud
  Vector2d object_pose = findNearestObjectPoint(start, object_cloud);
  if (object_pose.x() < -999.0)
    return false;  // Error indicator from findNearestObjectPoint

  // Try different safety distances in order of preference
  const std::vector<double> distances = { 0.5, 0.70, 0.85 };
  const std::vector<std::string> debug_messages = { "I'm going to the object! dist = 0.5m!",
    "I'm going to the object! dist = 0.70m!", "I'm going to the object! dist = 0.85m!" };

  // Attempt path planning with each safety distance
  for (size_t i = 0; i < distances.size(); ++i) {
    if (trySearchObjectPathWithDistance(start2d, object_pose, distances[i], max_search_time,
            refined_pos, refined_path, debug_messages[i])) {
      return true;
    }
  }

  RCLCPP_ERROR(node_->get_logger(), "Failed to find object path.");
  return false;
}

void ExplorationManager::getSortedSemanticFrontiers(const Vector2d& cur_pos,
    const vector<Vector2d>& frontiers, vector<SemanticFrontier>& sem_frontiers)
{
  // Filter and sort frontiers based on semantic values and reachability
  sem_frontiers.clear();

  for (auto& frontier : frontiers) {
    SemanticFrontier sem_frontier;
    sem_frontier.position = frontier;

    // Compute semantic value from local neighborhood
    Vector2i idx;
    sdf_map_->posToIndex(frontier, idx);
    auto nbrs = allNeighbors(idx, 2);  // 5x5 grid neighborhood
    double value = sdf_map_->value_map_->getValue(idx);

    // Find maximum semantic value in neighborhood (ignoring occupied cells)
    for (auto& nbr : nbrs) {
      if (!sdf_map_->isInMap(nbr) || sdf_map_->getInflateOccupancy(nbr) == 1 ||
          sdf_map_->getOccupancy(nbr) == SDFMap2D::OCCUPIED)
        continue;
      value = std::max(value, sdf_map_->value_map_->getValue(nbr));
    }
    sem_frontier.semantic_value = value;

    // Validate reachability and compute path cost
    Vector2d tmp_pos;
    vector<Vector2d> tmp_path;
    if (!searchFrontierPath(cur_pos, frontier, tmp_pos, tmp_path)) {
      // Assign high cost penalty for unreachable frontiers
      sem_frontier.path_length = 1000000;
      sem_frontier.path.clear();
    }
    else {
      sem_frontier.path_length = Astar2D::pathLength(tmp_path);
      sem_frontier.path = std::move(tmp_path);
    }

    // Only include frontiers with valid paths
    if (!sem_frontier.path.empty())
      sem_frontiers.push_back(std::move(sem_frontier));
  }

  // Sort by semantic value (desc) then by path length (asc)
  std::sort(sem_frontiers.begin(), sem_frontiers.end());
}

void ExplorationManager::calcSemanticFrontierInfo(const vector<SemanticFrontier>& sem_frontiers,
    double& std_dev, double& max_to_mean, double& mean, bool if_print)
{
  // Handle empty frontier list
  if (sem_frontiers.empty()) {
    std::cout << "No semantic frontiers available." << std::endl;
    max_to_mean = 1.0;  // Neutral ratio
    std_dev = 0.0;      // No variation
    mean = 0.0;
    return;
  }

  // Compute mean and maximum semantic values
  double sum = 0.0;
  double max_value = 0.0;
  for (const auto& frontier : sem_frontiers) {
    sum += frontier.semantic_value;
    max_value = std::max(max_value, frontier.semantic_value);
  }
  mean = sum / sem_frontiers.size();

  // Compute standard deviation
  double variance_sum = 0.0;
  for (const auto& frontier : sem_frontiers)
    variance_sum += (frontier.semantic_value - mean) * (frontier.semantic_value - mean);

  max_to_mean = max_value / std::max(std::abs(mean), 1e-9);
  std_dev = std::sqrt(variance_sum / sem_frontiers.size());

  // Print summary statistics
  std::cout << "Mean Value: " << std::fixed << std::setprecision(3) << mean;
  std::cout << " , Standard Deviation: " << std::fixed << std::setprecision(3) << std_dev;
  std::cout << " , Max-to-Mean: " << std::fixed << std::setprecision(3) << max_to_mean << std::endl;

  // Print detailed frontier values if requested
  if (if_print) {
    for (const auto& sem_frontier : sem_frontiers)
      std::cout << "Value: " << std::fixed << std::setprecision(3) << sem_frontier.semantic_value
                << std::endl;
  }
}

bool ExplorationManager::planTrajectory(
    const Eigen::VectorXd& start, const Eigen::VectorXd& end, const Vector3d& ctrl)
{
  if (start.size() != 5 || end.size() != 5 || !start.allFinite() || !end.allFinite() ||
      !ctrl.allFinite() || !sdf_map_->isInMap(Vector2d(start[0], start[1])) ||
      !sdf_map_->isInMap(Vector2d(end[0], end[1])))
    return false;
  if (!gcopter_ || !kinoastar_) {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
        "[ExplorationManager] GCopter or KinoAstar not initialized for real-world mode");
    return false;
  }

  Eigen::VectorXd goal_state, current_state;
  Vector3d control = ctrl;
  goal_state = end;
  current_state = start;

  // Kinodynamic A* search
  kinoastar_->reset();
  kinoastar_->search(goal_state, current_state, control);
  kinoastar_->getKinoNode();

  if (kinoastar_->has_path_) {
    kinoastar_->kinoastarFlatPathPub(kinoastar_->flat_trajs_);
    if (!gcopter_->minco_plan())
      return false;
    gcopter_->mincoPathPub(gcopter_->final_trajes, gcopter_->final_singuls);
    return true;
  }

  return false;
}

}  // namespace apexnav_planner
