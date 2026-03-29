#include "gato_trajectory_optimizer/gato_bsqp_solver.hpp"

#include "bsqp/bsqp.cuh"
#include "constants.h"
#include "types.cuh"
#include "utils/cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace gato_trajectory_optimizer {
namespace {

using Scalar = sqp::T;
constexpr std::uint32_t kBatchSize = GATO_BATCH_SIZE;

void throw_on_cuda_error(cudaError_t status, const char *context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " +
                             cudaGetErrorString(status));
  }
}

template <typename T> void free_if_allocated(T *pointer) {
  if (pointer != nullptr) {
    cudaFree(pointer);
  }
}

} // namespace

ProblemDimensions get_problem_dimensions() {
  return ProblemDimensions{kBatchSize,
                           KNOT_POINTS,
                           gato::constants::STATE_SIZE,
                           gato::constants::CONTROL_SIZE,
                           gato::constants::REFERENCE_TRAJ_SIZE,
                           gato::constants::TRAJ_SIZE};
}

std::vector<float> make_demo_reference_trajectory(float radius, float z_offset,
                                                  float yaw_step) {
  const auto dimensions = get_problem_dimensions();
  std::vector<float> reference(dimensions.reference_traj_size, 0.0F);

  for (std::uint32_t k = 0; k < dimensions.knot_points; ++k) {
    const float theta = yaw_step * static_cast<float>(k);
    const std::size_t base = static_cast<std::size_t>(k) * 6U;
    reference[base + 0U] = radius * std::cos(theta);
    reference[base + 1U] = radius * std::sin(theta);
    reference[base + 2U] = z_offset;
    reference[base + 3U] = 0.0F;
    reference[base + 4U] = 0.0F;
    reference[base + 5U] = theta;
  }

  return reference;
}

SolveResult solve_reference_tracking(const std::vector<float> &initial_state,
                                     const std::vector<float> &reference_traj,
                                     const SolverConfig &config) {
  const auto dimensions = get_problem_dimensions();
  if (initial_state.size() != dimensions.state_size) {
    throw std::invalid_argument(
        "initial_state size does not match GATO state size");
  }
  if (reference_traj.size() != dimensions.reference_traj_size) {
    throw std::invalid_argument(
        "reference_traj size does not match GATO reference size");
  }

  std::vector<Scalar> initial_state_batch(
      static_cast<std::size_t>(dimensions.state_size * dimensions.batch_size));
  std::vector<Scalar> reference_batch(static_cast<std::size_t>(
      dimensions.reference_traj_size * dimensions.batch_size));
  std::vector<Scalar> warm_start(
      static_cast<std::size_t>(dimensions.trajectory_size *
                               dimensions.batch_size),
      0.0F);
  std::vector<Scalar> final_merit(dimensions.batch_size, 0.0F);

  // GATO solves a fixed-size batch. For this demo wrapper we replicate one
  // initial state and one reference trajectory across the full batch.
  for (std::uint32_t b = 0; b < dimensions.batch_size; ++b) {
    std::copy(initial_state.begin(), initial_state.end(),
              initial_state_batch.begin() +
                  static_cast<std::ptrdiff_t>(b * dimensions.state_size));
    std::copy(
        reference_traj.begin(), reference_traj.end(),
        reference_batch.begin() +
            static_cast<std::ptrdiff_t>(b * dimensions.reference_traj_size));

    // Warm start layout matches GATO's flattened trajectory storage:
    // [x0, u0, x1, u1, ..., x_{N-2}, u_{N-2}, x_{N-1}]
    // Here each state knot is initialized from the same initial state and each
    // control block stays zero because warm_start was value-initialized above.
    const std::size_t batch_offset =
        static_cast<std::size_t>(b) * dimensions.trajectory_size;
    for (std::uint32_t k = 0; k + 1U < dimensions.knot_points; ++k) {
      const std::size_t knot_offset =
          batch_offset + static_cast<std::size_t>(k) *
                             static_cast<std::size_t>(dimensions.state_size +
                                                      dimensions.control_size);
      std::copy(initial_state.begin(), initial_state.end(),
                warm_start.begin() + knot_offset);
    }

    const std::size_t final_state_offset =
        batch_offset + static_cast<std::size_t>(dimensions.knot_points - 1U) *
                           static_cast<std::size_t>(dimensions.state_size +
                                                    dimensions.control_size);
    std::copy(initial_state.begin(), initial_state.end(),
              warm_start.begin() + final_state_offset);
  }

  Scalar *device_reference_batch = nullptr;
  Scalar *device_initial_state_batch = nullptr;
  Scalar *device_warm_start = nullptr;

  try {
    throw_on_cuda_error(cudaMalloc(&device_reference_batch,
                                   reference_batch.size() * sizeof(Scalar)),
                        "cudaMalloc reference");
    throw_on_cuda_error(cudaMalloc(&device_initial_state_batch,
                                   initial_state_batch.size() * sizeof(Scalar)),
                        "cudaMalloc initial_state");
    throw_on_cuda_error(
        cudaMalloc(&device_warm_start, warm_start.size() * sizeof(Scalar)),
        "cudaMalloc warm_start");

    throw_on_cuda_error(cudaMemcpy(device_reference_batch,
                                   reference_batch.data(),
                                   reference_batch.size() * sizeof(Scalar),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy reference");
    throw_on_cuda_error(cudaMemcpy(device_initial_state_batch,
                                   initial_state_batch.data(),
                                   initial_state_batch.size() * sizeof(Scalar),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy initial_state");
    throw_on_cuda_error(cudaMemcpy(device_warm_start, warm_start.data(),
                                   warm_start.size() * sizeof(Scalar),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy warm_start");

    // This is the direct GATO connection: construct BSQP with the configured
    // SQP/PCG settings, then hand it the device-side warm start and
    // ProblemInputs bundle.
    BSQP<Scalar, kBatchSize> solver(
        config.timestep, config.max_sqp_iters, config.kkt_tol,
        config.max_pcg_iters, config.pcg_tol, config.solve_ratio, config.mu,
        config.q_cost, config.qd_cost, config.u_cost, config.terminal_cost,
        config.q_limit_cost, config.velocity_limit_cost,
        config.control_limit_cost, config.rho);

    ProblemInputs<Scalar, kBatchSize> inputs{};
    inputs.timestep = config.timestep;
    inputs.d_x_s_batch = device_initial_state_batch;
    inputs.d_reference_traj_batch = device_reference_batch;
    inputs.d_GRiD_mem = nullptr;

    auto stats = solver.solve(device_warm_start, inputs);
    solver.copy_final_merit_to_host(final_merit.data());

    throw_on_cuda_error(cudaMemcpy(warm_start.data(), device_warm_start,
                                   warm_start.size() * sizeof(Scalar),
                                   cudaMemcpyDeviceToHost),
                        "cudaMemcpy optimized_trajectory");
    throw_on_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    SolveResult result;
    result.optimized_trajectory.assign(
        warm_start.begin(),
        warm_start.begin() +
            static_cast<std::ptrdiff_t>(dimensions.trajectory_size));
    result.final_merit_per_batch.assign(final_merit.begin(), final_merit.end());
    result.solve_time_ms = stats.solve_time_us / 1000.0;
    result.sqp_iterations = stats.sqp_iterations.front();
    result.converged = stats.kkt_converged.front() != 0;
    result.dimensions = dimensions;

    cudaFree(device_reference_batch);
    cudaFree(device_initial_state_batch);
    cudaFree(device_warm_start);
    return result;
  } catch (...) {
    free_if_allocated(device_reference_batch);
    free_if_allocated(device_initial_state_batch);
    free_if_allocated(device_warm_start);
    throw;
  }
}

} // namespace gato_trajectory_optimizer
