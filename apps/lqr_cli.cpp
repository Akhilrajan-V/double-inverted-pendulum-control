// Closed-loop LQR simulation of the double inverted pendulum on a cart.
//
//   lqr_cli [--theta1 DEG] [--theta2 DEG] [--force-limit N] [--linear]
//           [--duration S] [--dt S] [--log-every K] [--out FILE]
//
// Designs the LQR gain with the in-house CARE solver, simulates the nonlinear
// plant (or the linearized one with --linear), and writes a CSV that
// tools/animate_csv.py can replay.

#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/plant/linear_plant.hpp"
#include "dip/sim/csv_logger.hpp"
#include "dip/sim/rk4.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  double theta1_deg = 10.0;
  double theta2_deg = -5.0;
  double force_limit = 40.0;
  bool linear = false;
  double duration = 10.0;
  double dt = 1e-3;
  long log_every = 10;
  std::string out = "lqr.csv";
};

void print_usage() {
  std::puts(
      "usage: lqr_cli [--theta1 DEG] [--theta2 DEG] [--force-limit N] [--linear]\n"
      "               [--duration S] [--dt S] [--log-every K] [--out FILE]");
}

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "-h" || key == "--help") {
      print_usage();
      std::exit(0);
    }
    if (key == "--linear") {
      opt.linear = true;
      continue;
    }
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string val = argv[++i];
    if (key == "--theta1") opt.theta1_deg = std::stod(val);
    else if (key == "--theta2") opt.theta2_deg = std::stod(val);
    else if (key == "--force-limit") opt.force_limit = std::stod(val);
    else if (key == "--duration") opt.duration = std::stod(val);
    else if (key == "--dt") opt.dt = std::stod(val);
    else if (key == "--log-every") opt.log_every = std::stol(val);
    else if (key == "--out") opt.out = val;
    else throw std::invalid_argument("unknown option " + key);
  }
  if (!(opt.dt > 0.0) || !(opt.duration > 0.0) || opt.log_every < 1) {
    throw std::invalid_argument("dt, duration and log-every must be positive");
  }
  return opt;
}

template <class System>
int run(const System& sys, const dip::DoubleInvertedPendulum& plant,
        const dip::LqrController& ctrl, const Options& opt) {
  using Plant = dip::DoubleInvertedPendulum;
  Plant::State s = Plant::State::Zero();
  s(1) = opt.theta1_deg * kPi / 180.0;
  s(2) = opt.theta2_deg * kPi / 180.0;

  dip::CsvLogger log(opt.out, {"t", "x", "th1", "th2", "xd", "th1d", "th2d", "F", "energy"});
  double peak_force = 0.0;
  long saturated_steps = 0;
  const long steps = std::lround(opt.duration / opt.dt);
  for (long k = 0; k <= steps; ++k) {
    const double t = static_cast<double>(k) * opt.dt;
    const Plant::Input u = ctrl.compute(s);
    peak_force = std::fmax(peak_force, std::abs(u(0)));
    if (std::abs(u(0)) >= ctrl.force_limit()) ++saturated_steps;
    if (k % opt.log_every == 0) {
      log.write_row({t, s(0), s(1), s(2), s(3), s(4), s(5), u(0), plant.total_energy(s)});
    }
    if (k < steps) s = dip::rk4_step(sys, s, u, opt.dt);
    if (!s.allFinite()) {
      std::puts("state diverged (NaN/Inf)");
      return 2;
    }
  }

  std::printf("plant: %s, start th1 = %.1f deg, th2 = %.1f deg, force limit %.1f N\n",
              opt.linear ? "linear" : "nonlinear", opt.theta1_deg, opt.theta2_deg,
              opt.force_limit);
  std::printf("peak |F| = %.2f N, saturated for %.3f s\n", peak_force,
              static_cast<double>(saturated_steps) * opt.dt);
  std::printf("final |s| = %.3e  (%s)\n", s.norm(), s.norm() < 1e-2 ? "balanced" : "NOT balanced");
  std::printf("wrote %zu rows to %s\n", log.rows_written(), opt.out.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse_args(argc, argv);
    const dip::DoubleInvertedPendulum plant;
    const auto lin = plant.linearize_upright();

    const Eigen::MatrixXd Q =
        Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
    const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 0.1);
    const dip::LqrDesign design = dip::design_lqr(lin.A, lin.B, Q, R);
    std::cout << "K = " << design.K << "\n";
    std::cout << "closed-loop poles: " << design.closed_loop_poles.transpose() << "\n";

    const dip::LqrController ctrl(design.K, opt.force_limit);
    if (opt.linear) {
      const dip::LinearPlant<6, 1> linear(lin.A, lin.B);
      return run(linear, plant, ctrl, opt);
    }
    return run(plant, plant, ctrl, opt);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    print_usage();
    return 1;
  }
}
