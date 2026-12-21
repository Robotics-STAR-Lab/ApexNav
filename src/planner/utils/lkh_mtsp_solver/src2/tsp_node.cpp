#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <lkh_mtsp_solver/srv/solve_mtsp.hpp>
#include <lkh_mtsp_solver/srv/solve_tour.hpp>
#include <lkh_mtsp_solver/lkh3_interface.h>

namespace {
using Tour = lkh_mtsp_solver::srv::SolveTour;
using Legacy = lkh_mtsp_solver::srv::SolveMTSP;
namespace fs = std::filesystem;

// LKH reads TSPLIB files. Give each solve a private working directory so a
// timeout or a second planner can never make another client read stale data.
class SolveDirectory {
public:
  SolveDirectory()
  {
    char name[] = "/tmp/apexnav-tour-XXXXXX";
    if (!mkdtemp(name))
      throw std::runtime_error("Cannot create a private solver directory");
    path = name;
  }
  ~SolveDirectory()
  {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  SolveDirectory(const SolveDirectory&) = delete;
  SolveDirectory& operator=(const SolveDirectory&) = delete;
  fs::path path;
};

void writeProblem(const fs::path& dir, const Tour::Request& req)
{
  std::ofstream problem(dir / "problem.atsp");
  problem.exceptions(std::ios::badbit | std::ios::failbit);
  problem << "NAME : apexnav\nTYPE : ATSP\nDIMENSION : " << req.dimension
          << "\nEDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n";
  for (size_t i = 0; i < req.costs.size(); ++i)
    problem << req.costs[i] << ((i + 1) % req.dimension ? ' ' : '\n');
  problem << "EOF\n";
  problem.close();

  std::ofstream params(dir / "solve.par");
  params.exceptions(std::ios::badbit | std::ios::failbit);
  params << "SPECIAL\nPROBLEM_FILE = " << (dir / "problem.atsp").string()
         << "\nSALESMEN = 1\nMTSP_OBJECTIVE = MINSUM\nRUNS = 1\nTRACE_LEVEL = 0\n"
         << "TOUR_FILE = " << (dir / "result.tour").string() << '\n';
  params.close();
}

std::vector<int32_t> readTour(const fs::path& file, int dimension)
{
  std::ifstream input(file);
  std::string line;
  while (std::getline(input, line) && line != "TOUR_SECTION") {}
  std::vector<int32_t> path;
  std::vector<bool> visited(dimension, false);
  int vertex;
  while (input >> vertex && vertex != -1) {
    if (vertex < 1 || vertex > dimension || visited[vertex - 1])
      throw std::runtime_error("Invalid solver permutation");
    visited[vertex - 1] = true;
    path.push_back(vertex - 1);
  }
  if (!input || static_cast<int>(path.size()) != dimension)
    throw std::runtime_error("Incomplete solver tour");
  std::rotate(path.begin(), std::find(path.begin(), path.end(), 0), path.end());
  path.erase(path.begin());
  return path;
}

void solve(const Tour::Request::SharedPtr req, Tour::Response::SharedPtr res)
{
  const auto n = req->dimension;
  if (n < 3 || n > Tour::Request::MAX_DIMENSION || req->costs.size() != n * n ||
      !std::all_of(req->costs.begin(), req->costs.end(),
          [](int32_t value) { return value >= 0 && value <= Tour::Request::MAX_COST; })) {
    res->message = "Expected a square matrix of bounded, non-negative costs";
    return;
  }
  try {
    SolveDirectory work;
    writeProblem(work.path, *req);
    if (solveMTSPWithLKH3((work.path / "solve.par").c_str()) != EXIT_SUCCESS)
      throw std::runtime_error("LKH solver failed");
    res->order = readTour(work.path / "result.tour", n);
    res->success = true;
  } catch (const std::exception& error) {
    res->message = error.what();
  }
}
}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("tsp_node");
  auto service = node->create_service<Tour>("solve_tour", solve);
  // File-based clients can still opt into the old interface with a private dir.
  const auto legacy_dir = node->declare_parameter<std::string>("exploration/tsp_dir", "");
  rclcpp::Service<Legacy>::SharedPtr legacy;
  if (!legacy_dir.empty()) {
    const auto par = fs::path(legacy_dir) / "atsp_tour.par";
    legacy = node->create_service<Legacy>("solve_tsp",
        [par](const Legacy::Request::SharedPtr req, Legacy::Response::SharedPtr res) {
          res->empty = (req->prob != 1 || !fs::is_regular_file(par) ||
                        solveMTSPWithLKH3(par.c_str()) != EXIT_SUCCESS);
        });
  }
  // The underlying C solver has global state. Serialize all requests.
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
