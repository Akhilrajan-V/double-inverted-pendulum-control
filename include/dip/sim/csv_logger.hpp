#pragma once

#include <cstddef>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace dip {

/// Minimal CSV writer: fixed header, numeric rows, column count checked per row.
class CsvLogger {
 public:
  /// @throws std::runtime_error if the file cannot be opened.
  CsvLogger(const std::string& path, std::vector<std::string> columns);

  CsvLogger(const CsvLogger&) = delete;
  CsvLogger& operator=(const CsvLogger&) = delete;

  /// @throws std::invalid_argument if n != number of columns.
  void write_row(const double* values, std::size_t n);
  void write_row(std::initializer_list<double> values) {
    write_row(values.begin(), values.size());
  }

  std::size_t num_columns() const { return columns_.size(); }
  std::size_t rows_written() const { return rows_; }

 private:
  std::ofstream out_;
  std::vector<std::string> columns_;
  std::size_t rows_ = 0;
};

}  // namespace dip
