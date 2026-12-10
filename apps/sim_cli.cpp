// Open-loop simulation of the double inverted pendulum on a cart.
//
//   sim_cli [--theta1 DEG] [--theta2 DEG] [--force N] [--damping B]
//           [--duration S] [--dt S] [--log-every K] [--out FILE]
//
// Writes t, state, input and total energy to CSV and prints the energy drift.

#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/csv_logger.hpp"
#include "dip/sim/rk4.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  double theta1_deg = 5.0;
  double theta2_deg = -5.0;
  double force = 0.0;
  double damping = 0.0;
  double duration = 10.0;
  double dt = 1e-3;
  long log_every = 10;
  std::string out = "open_loop.csv";
};

void print_usage() {
  std::puts(
      "usage: sim_cli [--theta1 DEG] [--theta2 DEG] [--force N] [--damping B]\n"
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
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string val = argv[++i];
    if (key == "--theta1") opt.theta1_deg = std::stod(val);
    else if (key == "--theta2") opt.theta2_deg = std::stod(val);
    else if (key == "--force") opt.force = std::stod(val);
    else if (key == "--damping") opt.damping = std::stod(val);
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

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse_args(argc, argv);

    dip::DipParams params;
    params.cart_damping = opt.damping;
    const dip::DoubleInvertedPendulum plant(params);

    using Plant = dip::DoubleInvertedPendulum;
    Plant::State s = Plant::State::Zero();
    s(1) = opt.theta1_deg * kPi / 180.0;
    s(2) = opt.theta2_deg * kPi / 180.0;
    const Plant::Input u = Plant::Input::Constant(opt.force);

    dip::CsvLogger log(opt.out, {"t", "x", "th1", "th2", "xd", "th1d", "th2d", "F", "energy"});
    const double e0 = plant.total_energy(s);
    double max_drift = 0.0;

    const long steps = std::lround(opt.duration / opt.dt);
    for (long k = 0; k <= steps; ++k) {
      const double t = static_cast<double>(k) * opt.dt;
      const double e = plant.total_energy(s);
      max_drift = std::fmax(max_drift, std::abs(e - e0));
      if (k % opt.log_every == 0) {
        log.write_row({t, s(0), s(1), s(2), s(3), s(4), s(5), u(0), e});
      }
      if (k < steps) s = dip::rk4_step(plant, s, u, opt.dt);
    }

    std::printf("simulated %.3f s at dt = %g s (%ld steps), wrote %zu rows to %s\n",
                opt.duration, opt.dt, steps, log.rows_written(), opt.out.c_str());
    std::printf("initial energy %.9f J, max |E - E0| = %.3e J\n", e0, max_drift);
    if (opt.force != 0.0 || opt.damping != 0.0) {
      std::puts("(energy is not conserved when force or damping is non-zero)");
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    print_usage();
    return 1;
  }
}
