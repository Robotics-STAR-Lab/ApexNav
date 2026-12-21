#include <exploration_manager/frontier_costs.h>

int main()
{
  using apexnav_planner::SemanticFrontier;
  std::vector<SemanticFrontier> routes(3);
  for (int i = 0; i < 3; ++i) {
    routes[i].position = Eigen::Vector2d(i + 1, 0);
    routes[i].path_length = 5.0 + i;
    routes[i].semantic_value = 0.4 + i * 0.000075;
  }
  // Pairwise epsilon comparisons would make a < b < c < a for this triplet.
  if (!(routes[2] < routes[1] && routes[1] < routes[0] && routes[2] < routes[0]))
    return 4;
  routes[2].semantic_value = routes[1].semantic_value;
  if (!(routes[1] < routes[2]) || routes[2] < routes[1])
    return 5;
  // Only the three unordered pairs may require a new search. Simulate a
  // timeout on the last pair. It must not affect any origin cost.
  int calls = 0;
  auto between = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    ++calls;
    if (a.isZero() || b.isZero())
      return -1.0;
    return a.x() == 2.0 && b.x() == 3.0 ? 10000.0 : (b - a).norm();
  };
  Eigen::Matrix4d expected;
  expected << 100000, 5, 6, 7,
              0, 100000, 1, 2,
              0, 1, 100000, 10000,
              0, 2, 10000, 100000;
  const auto actual = apexnav_planner::frontierCosts(routes, between);
  if (calls != 3 || !actual.isApprox(expected))
    return 1;
  routes.resize(1);
  const auto one = apexnav_planner::frontierCosts(routes, between);
  if (calls != 3 || one.rows() != 2 || one(0, 1) != 5.0 || one(1, 0) != 0.0)
    return 2;
  routes.clear();
  const auto empty = apexnav_planner::frontierCosts(routes, between);
  return calls != 3 || empty.rows() != 1 || empty(0, 0) != 100000.0;
}
