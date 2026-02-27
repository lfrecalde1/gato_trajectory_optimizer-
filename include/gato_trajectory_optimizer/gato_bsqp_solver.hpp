#pragma once

#include <cstdint>
#include <vector>

namespace gato_trajectory_optimizer
{

struct ProblemDimensions
{
  std::uint32_t batch_size;
  std::uint32_t knot_points;
  std::uint32_t state_size;
  std::uint32_t control_size;
  std::uint32_t reference_traj_size;
  std::uint32_t trajectory_size;
};

struct SolverConfig
{
  float timestep{0.03F};
  std::uint32_t max_sqp_iters{10};
  float kkt_tol{1.0e-3F};
  std::uint32_t max_pcg_iters{100};
  float pcg_tol{1.0e-3F};
  float solve_ratio{1.0F};
  float mu{1.0F};
  float q_cost{0.0F};
  float qd_cost{0.0F};
  float u_cost{0.0F};
  float terminal_cost{0.0F};
  float q_limit_cost{0.0F};
  float velocity_limit_cost{0.0F};
  float control_limit_cost{0.0F};
  float rho{1.0e-3F};
};

struct SolveResult
{
  std::vector<float> optimized_trajectory;
  std::vector<float> final_merit_per_batch;
  double solve_time_ms;
  int sqp_iterations;
  bool converged;
  ProblemDimensions dimensions;
};

ProblemDimensions get_problem_dimensions();

std::vector<float> make_demo_reference_trajectory(
  float radius,
  float z_offset,
  float yaw_step);

SolveResult solve_reference_tracking(
  const std::vector<float> & initial_state,
  const std::vector<float> & reference_traj,
  const SolverConfig & config);

}  // namespace gato_trajectory_optimizer
