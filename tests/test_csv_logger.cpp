#include "dip/control/controller_suite.hpp"
#include "dip/sim/csv_logger.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

fs::path temp_csv(const char* name) { return fs::temp_directory_path() / name; }

TEST(CsvLogger, WritesHeaderAndRoundTripsDoublesExactly) {
  const fs::path path = temp_csv("dip_csv_logger_test.csv");
  const double tricky = 0.1 + 0.2;  // not representable with few digits
  {
    dip::CsvLogger log(path.string(), {"t", "x"});
    log.write_row({0.0, tricky});
    log.write_row({1e-3, -1.0 / 3.0});
    EXPECT_EQ(log.rows_written(), 2u);
    EXPECT_EQ(log.num_columns(), 2u);
  }
  std::ifstream in(path);
  std::string header, row1, row2;
  std::getline(in, header);
  std::getline(in, row1);
  std::getline(in, row2);
  EXPECT_EQ(header, "t,x");
  EXPECT_EQ(std::stod(row1.substr(row1.find(',') + 1)), tricky);
  EXPECT_EQ(std::stod(row2.substr(row2.find(',') + 1)), -1.0 / 3.0);
  in.close();
  fs::remove(path);
}

TEST(CsvLogger, RejectsWrongColumnCount) {
  const fs::path path = temp_csv("dip_csv_logger_cols.csv");
  {
    dip::CsvLogger log(path.string(), {"a", "b", "c"});
    EXPECT_THROW(log.write_row({1.0, 2.0}), std::invalid_argument);
    EXPECT_EQ(log.rows_written(), 0u);
  }
  fs::remove(path);
}

TEST(CsvLogger, ThrowsWhenFileCannotBeOpened) {
  const fs::path bad = temp_csv("no_such_dir_dip") / "sub" / "out.csv";
  EXPECT_THROW(dip::CsvLogger(bad.string(), {"a"}), std::runtime_error);
}

TEST(ControllerSuite, NamesAreUniqueAndKindsRoundTrip) {
  std::set<std::string> names;
  for (const dip::ControllerKind kind : dip::kAllControllers) {
    names.insert(dip::to_string(kind));
    const auto ctrl = dip::make_controller(kind);
    EXPECT_EQ(ctrl->kind(), kind);
    EXPECT_DOUBLE_EQ(ctrl->force_limit(), 40.0);
  }
  EXPECT_EQ(names.size(), dip::kAllControllers.size());
}

TEST(ControllerSuite, ObserverFlagMatchesKind) {
  using K = dip::ControllerKind;
  EXPECT_FALSE(dip::make_controller(K::Lqr)->uses_observer());
  EXPECT_FALSE(dip::make_controller(K::Lqi)->uses_observer());
  EXPECT_TRUE(dip::make_controller(K::LqrLuenberger)->uses_observer());
  EXPECT_TRUE(dip::make_controller(K::Lqg)->uses_observer());
  EXPECT_TRUE(dip::make_controller(K::LqgIntegral)->uses_observer());
}

}  // namespace
