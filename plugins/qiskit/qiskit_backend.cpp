/**
 * @file qiskit_backend.cpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief qiskit backend plugin
 * @version 0.1
 * @date 2025-12-21
 * 
 * @copyright Copyright (c) 2025
 * 
 * Provides a backend that integrates into qiskit,
 * which allows for submitting jobs to IBM cloud
 * and simulators.
 */

#include <memory>

#include "qiskit.h"

#include "quantfx/core/backend.hpp"
#include "quantfx/core/registry.hpp"

class QiskitBackend : public quantfx::IBackend {

    std::string name() const override { return "qiskit"; }

  quantfx::Result run(const quantfx::Circuit& circuit, const quantfx::RunOptions& opts) override {
    quantfx::Result r;
    return r;
  }
};

extern "C" void qfx_register_plugin(quantfx::BackendRegistry* reg) {
  reg->register_backend("echo", [](){ return std::make_unique<QiskitBackend>(); });
}
