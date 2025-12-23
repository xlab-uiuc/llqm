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
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cstring>

#include "qiskit.h"
#include "qiskit_ibm_runtime/qiskit_ibm_runtime.h"

#include "quantfx/core/backend.hpp"
#include "quantfx/core/registry.hpp"

#include "conv.hpp"

class QiskitBackend : public quantfx::IBackend {
private:

  /// The circuit we are submitting
  QkCircuit* qc = nullptr;

  /// IBM service to utilize
  Service* service = nullptr;

public:

  /**
   * @brief Initializes the IBM service structure
   * 
   * We create the service structure via the IBM C runtime,
   * and we save the pointer for later use.
   *
   * @return int32_t Result code, 0 for success and failure otherwise
   */
  int32_t init_service() {

    return qkrt_service_new(&service);
  }

  std::string name() const override { return "qiskit"; }

  quantfx::Result run(const quantfx::Circuit& circuit, const quantfx::RunOptions& opts) override {
    quantfx::Result result;

    // Convert the circuit into the qiskit format

    try {
      qc = quantfx::qiskit::convert_to_qiskit_circuit(circuit);
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("Circuit conversion failed: ") + e.what());
    }

    // Initialize IBM Runtime service
    int32_t res = qkrt_service_new(&service);
    if (res != 0) {
      qk_circuit_free(qc);
      throw std::runtime_error("Failed to create IBM Runtime service");
    }

    // Search for available backends
    BackendSearchResults* backends = nullptr;
    res = qkrt_backend_search(&backends, service);
    if (res != 0) {
      qkrt_service_free(service);
      qk_circuit_free(qc);
      throw std::runtime_error("Failed to search for backends");
    }

    // Get the least busy backend
    Backend* backend = qkrt_backend_search_results_least_busy(backends);
    if (!backend) {
      qkrt_backend_search_results_free(backends);
      qkrt_service_free(service);
      qk_circuit_free(qc);
      throw std::runtime_error("No available backends found");
    }

    // Get backend name for logging
    char* backend_name = qkrt_backend_name(backend);

    // Submit job to IBM Runtime
    Job* job = nullptr;
    res = qkrt_sampler_job_run(&job, service, backend, qc, 
                               static_cast<int32_t>(opts.shots), nullptr);
    
    // Free backend name string
    if (backend_name) {
      qkrt_str_free(backend_name);
    }

    if (res != 0) {
      qkrt_backend_search_results_free(backends);
      qkrt_service_free(service);
      qk_circuit_free(qc);
      throw std::runtime_error("Failed to submit job to IBM Runtime");
    }

    // Poll for job completion
    uint32_t status = 0;
    while (true) {
      res = qkrt_job_status(&status, service, job);
      if (res != 0) {
        qkrt_job_free(job);
        qkrt_backend_search_results_free(backends);
        qkrt_service_free(service);
        qk_circuit_free(qc);
        throw std::runtime_error("Failed to get job status");
      }

      // Status codes: 0 = Pending, 1 = Running, 2 = Completed, 3+ = Error states
      if (status >= 2) {
        break;
      }

      // Wait a bit before polling again
      std::this_thread::sleep_for(std::chrono::seconds(2));
    }

    // Check if job completed successfully
    if (status != 2) {
      qkrt_job_free(job);
      qkrt_backend_search_results_free(backends);
      qkrt_service_free(service);
      qk_circuit_free(qc);
      throw std::runtime_error("Job failed with status: " + std::to_string(status));
    }

    // Fetch results
    Samples* samples = nullptr;
    res = qkrt_job_results(&samples, service, job);
    if (res != 0) {
      qkrt_job_free(job);
      qkrt_backend_search_results_free(backends);
      qkrt_service_free(service);
      qk_circuit_free(qc);
      throw std::runtime_error("Failed to fetch job results");
    }

    // Process results into quantfx::Result format
    size_t num_samples = qkrt_samples_num_samples(samples);
    for (size_t i = 0; i < num_samples; i++) {
      char* sample = qkrt_samples_get_sample(samples, i);
      if (sample) {
        std::string sample_str(sample);
        result.counts[sample_str]++;
        qkrt_str_free(sample);
      }
    }

    // Cleanup
    qkrt_samples_free(samples);
    qkrt_job_free(job);
    qkrt_backend_search_results_free(backends);
    qkrt_service_free(service);
    qk_circuit_free(qc);

    return result;
  }
};

extern "C" void qfx_register_plugin(quantfx::BackendRegistry* reg) {
  reg->register_backend("qiskit", [](){ return std::make_unique<QiskitBackend>(); });
}
