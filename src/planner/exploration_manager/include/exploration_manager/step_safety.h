#pragma once

#include <cmath>

namespace apexnav_planner {

// Exclude the starting pose and include the destination. Floating strides can
// sample the same-length step nine or ten times depending on its heading.
template <int Count, class Query>
double stepSafetyCost(double minimum_clearance, Query clearance_at)
{
  static_assert(Count > 0, "A step needs at least one clearance sample");
  double cost = 0.0;
  for (int i = 1; i <= Count; ++i) {
    const double distance = clearance_at(static_cast<double>(i) / Count);
    // A point inside an obstacle must not decrease the path cost.
    const double clearance = std::isfinite(distance) && distance > 0.0 ? distance : 0.0;
    if (clearance < minimum_clearance)
      cost += 1.0 / (clearance + 1e-2);
  }
  return cost;
}

}  // namespace apexnav_planner
