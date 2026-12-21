#include <plan_env/object_evidence.h>

using namespace apexnav_planner;

int main()
{
  ClusterVotes votes;
  votes.observe(0, -1, false);
  if (votes.winner() != -1)
    return 1;
  votes.observe(5, 3, false);
  votes.observe(6, 3, false);
  for (int i = 0; i < 30; ++i)
    votes.observe(7, 2, false);
  if (votes.winner() != 3)
    return 2;
  votes.observe(8, 1, true);
  if (votes.winner() != 1)
    return 3;
  votes.observe(9, 0, true);
  if (votes.winner() != 0)
    return 4;
  votes.observe(10, 1, true);
  votes.observe(9, 0, true);
  if (votes.winner() != 1)
    return 5;

  int age = -1;
  if (reuseFarDetection(false, age) || reuseFarDetection(true, age) ||
      !reuseFarDetection(false, age) || reuseFarDetection(true, age))
    return 6;
  for (int i = 0; i < 5; ++i)
    if (!reuseFarDetection(false, age))
      return 7;
  if (reuseFarDetection(false, age) || age != -1)
    return 8;
  return 0;
}
