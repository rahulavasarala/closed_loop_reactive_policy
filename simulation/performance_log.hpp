#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

// Set PANDA_PERF_DIR to an existing directory to enable one CSV per loop.
namespace perf {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
inline double ms(Time a, Time b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

class Log {
 public:
  Log(const char* name, std::initializer_list<const char*> labels) {
    const char* dir = std::getenv("PANDA_PERF_DIR");
    if (!dir || !*dir) return;
    file_.open(std::string(dir) + "/" + name + ".csv");
    if (!file_) return;
    file_ << std::fixed << std::setprecision(3);
    for (auto label : labels) labels_.emplace_back(label);
    samples_.resize(labels_.size());
    start_ = window_ = Clock::now();
    file_ << "unix_s,elapsed_s,count,rate_hz,missed";
    for (const auto& label : labels_) file_ << ',' << label << "_mean_ms," << label << "_p95_ms," << label << "_max_ms";
    file_ << '\n';
  }
  bool enabled() const { return file_.is_open(); }
  void add(std::initializer_list<double> values, bool missed = false) {
    if (!enabled()) return;
    std::size_t i = 0;
    for (double value : values) samples_[i++].push_back(value);
    ++count_; missed_ += missed;
    const auto now = Clock::now();
    double seconds = std::chrono::duration<double>(now - window_).count();
    if (seconds < 2.0) return;
    file_ << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() / 1000.0 << ',' << std::chrono::duration<double>(now - start_).count() << ',' << count_ << ',' << count_ / seconds << ',' << missed_;
    for (auto& samples : samples_) {
      double sum = 0, maximum = 0;
      for (double v : samples) { sum += v; maximum = std::max(maximum, v); }
      auto p95 = samples.begin() + (samples.size() - 1) * 95 / 100;
      std::nth_element(samples.begin(), p95, samples.end());
      file_ << ',' << sum / samples.size() << ',' << *p95 << ',' << maximum;
      samples.clear();
    }
    file_ << '\n'; file_.flush();
    count_ = missed_ = 0; window_ = now;
  }
 private:
  std::ofstream file_;
  std::vector<std::string> labels_;
  std::vector<std::vector<double>> samples_;
  Time start_, window_;
  std::size_t count_ = 0, missed_ = 0;
};
}
