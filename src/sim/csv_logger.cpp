#include "dip/sim/csv_logger.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace dip {

CsvLogger::CsvLogger(const std::string& path, std::vector<std::string> columns)
    : out_(path), columns_(std::move(columns)) {
  if (!out_) {
    throw std::runtime_error("CsvLogger: cannot open '" + path + "' for writing");
  }
  if (columns_.empty()) {
    throw std::invalid_argument("CsvLogger: at least one column is required");
  }
  // Enough digits to round-trip a double exactly.
  out_.precision(std::numeric_limits<double>::max_digits10);
  for (std::size_t i = 0; i < columns_.size(); ++i) {
    out_ << (i ? "," : "") << columns_[i];
  }
  out_ << '\n';
}

void CsvLogger::write_row(const double* values, std::size_t n) {
  if (n != columns_.size()) {
    throw std::invalid_argument("CsvLogger: row has " + std::to_string(n) + " values, expected " +
                                std::to_string(columns_.size()));
  }
  for (std::size_t i = 0; i < n; ++i) {
    out_ << (i ? "," : "") << values[i];
  }
  out_ << '\n';
  ++rows_;
}

}  // namespace dip
