#pragma once

#include <cstddef>
#include <map>
#include <unordered_set>

namespace apexnav_planner {

// Match by distinct grid cells, not by PCL traversal order or point density.
// A direct overlap outranks a near miss. Ties use the oldest stable cluster id.
class ClusterVotes {
public:
  void observe(int address, int cluster, bool direct)
  {
    if (cluster < 0)
      return;
    auto& cells = direct ? overlapping_cells_ : nearby_cells_;
    auto& votes = direct ? overlap_ : nearby_;
    if (cells.insert(address).second)
      ++votes[cluster];
  }

  int winner() const
  {
    const auto& votes = overlap_.empty() ? nearby_ : overlap_;
    std::size_t support = 0;
    int best = -1;
    for (const auto& vote : votes) {
      if (vote.second > support) {
        best = vote.first;
        support = vote.second;
      }
    }
    return best;
  }

private:
  std::unordered_set<int> overlapping_cells_, nearby_cells_;
  std::map<int, std::size_t> overlap_, nearby_;
};

// New measurements always replace the history, which only bridges short gaps.
inline bool reuseFarDetection(bool observed, int& age)
{
  if (observed) {
    age = 0;
    return false;
  }
  if (age >= 0 && age < 5) {
    ++age;
    return true;
  }
  age = -1;
  return false;
}
}  // namespace apexnav_planner
