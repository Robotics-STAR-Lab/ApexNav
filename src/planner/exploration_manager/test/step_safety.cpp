#include <exploration_manager/step_safety.h>
#include <cmath>
#include <limits>

int main()
{
  using apexnav_planner::stepSafetyCost;
  for (int heading = 0; heading < 12; ++heading) {
    const double angle = std::acos(-1.0) * heading / 6.0;
    const double x = 0.25 * std::cos(angle);
    const double y = 0.25 * std::sin(angle);
    int calls = 0;
    bool ordered = true;
    const double cost = stepSafetyCost<10>(0.15, [&](double fraction) {
      ++calls;
      ordered = ordered && fraction == calls / 10.0;
      const double radius = std::hypot(fraction * x, fraction * y);
      return radius > 0.24 ? 0.0 : 1.0;
    });
    if (calls != 10 || !ordered || std::abs(cost - 100.0) > 1e-9)
      return 1;
  }
  const auto cost = [](double d) {
    return stepSafetyCost<10>(0.15, [d](double) { return d; });
  };
  if (cost(0.15) != 0.0 || !(cost(0.0) > cost(0.05) && cost(0.05) > cost(0.14)))
    return 2;
  const double bad[] = {-0.01, -0.05, std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()};
  for (double value : bad)
    if (!std::isfinite(cost(value)) || cost(value) != cost(0.0))
      return 3;
  return 0;
}
