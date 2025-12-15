#pragma once
#include "quantfx/core/ir.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace quantfx {

struct RunOptions {
  uint64_t shots{1024};
  uint64_t seed{0}; // 0 => random_device
};

struct Result {
  std::unordered_map<std::string, uint64_t> counts;
  std::unordered_map<std::string, double> metrics;
};

class IBackend {
public:
  virtual ~IBackend() = default;
  virtual std::string name() const = 0;
  virtual Result run(const Circuit& circuit, const RunOptions& opts) = 0;
};

} // namespace quantfx
