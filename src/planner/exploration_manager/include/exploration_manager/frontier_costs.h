#pragma once

#include <Eigen/Core>
#include <cmath>
#include <vector>

namespace apexnav_planner {

struct SemanticFrontier {
  Eigen::Vector2d position;      ///< 2D position of the frontier
  double semantic_value = 0.0;  ///< Semantic value at the frontier location
  double path_length = 0.0;     ///< Path length to reach this frontier
  std::vector<Eigen::Vector2d> path;  ///< Complete path to the frontier

  bool operator<(const SemanticFrontier& other) const
  {
    if (semantic_value == other.semantic_value) {
      // If semantic values are equal, sort by path length (ascending)
      return path_length < other.path_length;
    }
    // Otherwise, sort by semantic value (descending)
    return semantic_value > other.semantic_value;
  }
};

// The origin edges have been found on this very frame. Re-running A* under
// the shorter inter-frontier deadline could turn a known route into a failure.
template <typename PairCost>
Eigen::MatrixXd frontierCosts(const std::vector<SemanticFrontier>& routes, PairCost between)
{
  const Eigen::Index n = static_cast<Eigen::Index>(routes.size());
  Eigen::MatrixXd costs(n + 1, n + 1);
  costs.diagonal().setConstant(100000.0);
  for (Eigen::Index i = 0; i < n; ++i) {
    costs(0, i + 1) = routes[i].path_length;
    costs(i + 1, 0) = 0.0;
    for (Eigen::Index j = i + 1; j < n; ++j) {
      const double cost = between(routes[i].position, routes[j].position);
      costs(i + 1, j + 1) = costs(j + 1, i + 1) = cost;
    }
  }
  return costs;
}

}  // namespace apexnav_planner
