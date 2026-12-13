// Region-of-attraction sweep for the LQR-controlled double inverted pendulum.
//
//   roa_sweep [--force-limit N] [--max-deg D] [--step-deg S] [--out FILE]
//
// Starts the nonlinear plant at rest from every (theta1, theta2) on a grid,
// runs the saturated LQR loop, and records whether it balances. Prints an
// ASCII map and writes the full grid to CSV.

#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/closed_loop.hpp"
#include "dip/sim/csv_logger.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  double force_limit = 40.0;
  double max_deg = 30.0;
  double step_deg = 2.0;
  std::string out = "roa.csv";
};

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "-h" || key == "--help") {
      std::puts("usage: roa_sweep [--force-limit N] [--max-deg D] [--step-deg S] [--out FILE]");
      std::exit(0);
    }
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string val = argv[++i];
    if (key == "--force-limit") opt.force_limit = std::stod(val);
    else if (key == "--max-deg") opt.max_deg = std::stod(val);
    else if (key == "--step-deg") opt.step_deg = std::stod(val);
    else if (key == "--out") opt.out = val;
    else throw std::invalid_argument("unknown option " + key);
  }
  if (!(opt.max_deg > 0.0) || !(opt.step_deg > 0.0)) {
    throw std::invalid_argument("max-deg and step-deg must be positive");
  }
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse_args(argc, argv);
    using Plant = dip::DoubleInvertedPendulum;
    const Plant plant;
    const auto lin = plant.linearize_upright();
    const Eigen::MatrixXd Q =
        Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
    const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 0.1);
    const dip::LqrController ctrl(dip::design_lqr(lin.A, lin.B, Q, R).K, opt.force_limit);
    const dip::ClosedLoopOptions sim;

    const int n = static_cast<int>(std::lround(opt.max_deg / opt.step_deg));
    std::vector<double> angles;
    for (int i = -n; i <= n; ++i) angles.push_back(i * opt.step_deg);

    dip::CsvLogger log(opt.out, {"th1_deg", "th2_deg", "balanced", "fell", "peak_force",
                                 "saturated_time", "settle_time"});
    int balanced_count = 0;
    std::printf("force limit %.1f N   rows: theta2 (top = +%.0f deg), cols: theta1 (left = -%.0f deg)\n",
                opt.force_limit, opt.max_deg, opt.max_deg);
    std::printf("  # = balances   . = falls   + = origin\n\n");

    for (auto it2 = angles.rbegin(); it2 != angles.rend(); ++it2) {
      const double th2 = *it2;
      std::printf("%6.1f ", th2);
      for (const double th1 : angles) {
        Plant::State s0 = Plant::State::Zero();
        s0(1) = th1 * kPi / 180.0;
        s0(2) = th2 * kPi / 180.0;
        const auto r = dip::simulate_closed_loop(plant, ctrl, s0, sim);
        log.write_row({th1, th2, r.balanced ? 1.0 : 0.0, r.fell ? 1.0 : 0.0, r.peak_force,
                       r.saturated_time, r.settle_time});
        balanced_count += r.balanced ? 1 : 0;
        const bool origin = th1 == 0.0 && th2 == 0.0;
        std::putchar(origin ? '+' : (r.balanced ? '#' : '.'));
      }
      std::putchar('\n');
    }
    const std::size_t total = angles.size() * angles.size();
    std::printf("\nbalanced %d / %zu starts (%.1f%%), wrote %s\n", balanced_count, total,
                100.0 * balanced_count / static_cast<double>(total), opt.out.c_str());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
