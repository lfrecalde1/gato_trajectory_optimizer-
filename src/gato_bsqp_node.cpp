#include "gato_trajectory_optimizer/gato_bsqp_solver.hpp"

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace gato_trajectory_optimizer {

class GatoBsqpNode : public rclcpp::Node {
public:
  GatoBsqpNode() : Node("gato_bsqp_node") {
    timer_period_ms_ = declare_parameter<int>("timer_period_ms", 10);
    reference_radius_ = declare_parameter<double>("reference_radius", 0.20);
    reference_z_offset_ = declare_parameter<double>("reference_z_offset", 0.60);
    reference_yaw_step_ = declare_parameter<double>("reference_yaw_step", 0.05);
    preview_length_ = declare_parameter<int>("preview_length", 18);

    initial_state_ = declare_parameter<std::vector<double>>(
        "initial_state",
        {-1.0, -0.1, 0.8, -0.1, 0.5, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    solver_config_.timestep =
        static_cast<float>(declare_parameter<double>("timestep", 0.03));
    solver_config_.max_sqp_iters =
        static_cast<std::uint32_t>(declare_parameter<int>("max_sqp_iters", 10));
    solver_config_.kkt_tol =
        static_cast<float>(declare_parameter<double>("kkt_tol", 1.0e-3));
    solver_config_.max_pcg_iters = static_cast<std::uint32_t>(
        declare_parameter<int>("max_pcg_iters", 100));
    solver_config_.pcg_tol =
        static_cast<float>(declare_parameter<double>("pcg_tol", 1.0e-3));
    solver_config_.solve_ratio =
        static_cast<float>(declare_parameter<double>("solve_ratio", 1.0));
    solver_config_.mu =
        static_cast<float>(declare_parameter<double>("mu", 1.0));
    solver_config_.q_cost =
        static_cast<float>(declare_parameter<double>("q_cost", 0.0));
    solver_config_.qd_cost =
        static_cast<float>(declare_parameter<double>("qd_cost", 0.0));
    solver_config_.u_cost =
        static_cast<float>(declare_parameter<double>("u_cost", 0.0));
    solver_config_.terminal_cost =
        static_cast<float>(declare_parameter<double>("terminal_cost", 0.0));
    solver_config_.q_limit_cost =
        static_cast<float>(declare_parameter<double>("q_limit_cost", 0.0));
    solver_config_.velocity_limit_cost = static_cast<float>(
        declare_parameter<double>("velocity_limit_cost", 0.0));
    solver_config_.control_limit_cost = static_cast<float>(
        declare_parameter<double>("control_limit_cost", 0.0));
    solver_config_.rho =
        static_cast<float>(declare_parameter<double>("rho", 1.0e-3));

    trajectory_publisher_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "optimized_trajectory_preview", 10);

    timer_ =
        create_wall_timer(std::chrono::milliseconds(timer_period_ms_),
                          std::bind(&GatoBsqpNode::solve_and_publish, this));
  }

private:
  static std::string format_preview(const std::vector<float> &values,
                                    std::size_t max_count) {
    std::ostringstream stream;
    stream << "[";
    const auto count = std::min(values.size(), max_count);
    for (std::size_t i = 0; i < count; ++i) {
      if (i != 0U) {
        stream << ", ";
      }
      stream << values[i];
    }
    if (values.size() > count) {
      stream << ", ...";
    }
    stream << "]";
    return stream.str();
  }

  void solve_and_publish() {
    const auto dimensions = get_problem_dimensions();
    if (initial_state_.size() != dimensions.state_size) {
      RCLCPP_ERROR(
          get_logger(),
          "initial_state parameter has %zu elements but GATO indy7 expects %u",
          initial_state_.size(), dimensions.state_size);
      return;
    }

    std::vector<float> initial_state(initial_state_.begin(),
                                     initial_state_.end());
    const auto reference =
        make_demo_reference_trajectory(static_cast<float>(reference_radius_),
                                       static_cast<float>(reference_z_offset_),
                                       static_cast<float>(reference_yaw_step_));

    std::vector<float> warm_start_preview;
    warm_start_preview.reserve(dimensions.state_size + dimensions.control_size);
    warm_start_preview.insert(warm_start_preview.end(), initial_state.begin(),
                              initial_state.end());
    warm_start_preview.insert(warm_start_preview.end(),
                              static_cast<std::size_t>(dimensions.control_size),
                              0.0F);

    RCLCPP_INFO_ONCE(
        get_logger(),
        "This node calls GATO directly in C++/CUDA. Flow: build one initial "
        "state + one reference trajectory, replicate them across batch=%u, "
        "create warm start [x0,u0,x1,u1,...,xN], then call BSQP::solve(...) on "
        "the GPU.",
        dimensions.batch_size);
    RCLCPP_INFO(get_logger(),
                "GATO input preview: initial_state=%s reference_knot0=%s "
                "warm_start_knot0=[state(12),control(6)]=%s",
                format_preview(initial_state, dimensions.state_size).c_str(),
                format_preview(reference, 6).c_str(),
                format_preview(warm_start_preview, static_cast<std::size_t>(
                                                       dimensions.state_size +
                                                       dimensions.control_size))
                    .c_str());

    const auto result =
        solve_reference_tracking(initial_state, reference, solver_config_);

    std_msgs::msg::Float64MultiArray message;
    const auto preview_size =
        std::min(static_cast<std::size_t>(preview_length_),
                 result.optimized_trajectory.size());
    message.data.reserve(preview_size);
    for (std::size_t i = 0; i < preview_size; ++i) {
      message.data.push_back(result.optimized_trajectory[i]);
    }
    trajectory_publisher_->publish(message);

    const double merit_checksum =
        std::accumulate(result.final_merit_per_batch.begin(),
                        result.final_merit_per_batch.end(), 0.0);
    const std::vector<float> optimized_state_preview(
        result.optimized_trajectory.begin(),
        result.optimized_trajectory.begin() +
            static_cast<std::ptrdiff_t>(dimensions.state_size));

    RCLCPP_INFO(
        get_logger(),
        "GATO solve complete: batch=%u, knots=%u, state=%u, control=%u, "
        "solve_time=%.3f ms, sqp_iters=%d, converged=%s, merit_checksum=%.6f, "
        "optimized_state0=%s",
        result.dimensions.batch_size, result.dimensions.knot_points,
        result.dimensions.state_size, result.dimensions.control_size,
        result.solve_time_ms, result.sqp_iterations,
        result.converged ? "true" : "false", merit_checksum,
        format_preview(optimized_state_preview, dimensions.state_size).c_str());
  }

  int timer_period_ms_;
  int preview_length_;
  double reference_radius_;
  double reference_z_offset_;
  double reference_yaw_step_;
  std::vector<double> initial_state_;
  SolverConfig solver_config_;

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr
      trajectory_publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace gato_trajectory_optimizer

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<gato_trajectory_optimizer::GatoBsqpNode>());
  rclcpp::shutdown();
  return 0;
}
