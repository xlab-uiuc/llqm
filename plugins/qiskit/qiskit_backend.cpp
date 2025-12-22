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

namespace {

// Helper function to map quantfx OpType to QkGate
QkGate map_optype_to_qkgate(quantfx::OpType op) {
  switch (op) {
    case quantfx::OpType::H:
      return QkGate_H;
    case quantfx::OpType::X:
      return QkGate_X;
    case quantfx::OpType::RX:
      return QkGate_RX;
    case quantfx::OpType::RZ:
      return QkGate_RZ;
    case quantfx::OpType::CX:
      return QkGate_CX;
    default:
      throw std::runtime_error("Unsupported gate type for conversion to qiskit");
  }
}

// Convert quantfx::Circuit to QkCircuit
QkCircuit* convert_to_qiskit_circuit(const quantfx::Circuit& circuit) {
  // Create new qiskit circuit with the same number of qubits and classical bits
  QkCircuit* qc = qk_circuit_new(circuit.num_qubits, circuit.num_clbits);
  if (!qc) {
    throw std::runtime_error("Failed to create qiskit circuit");
  }

  // Convert each instruction
  for (const auto& inst : circuit.insts) {
    switch (inst.op) {
      case quantfx::OpType::H:
      case quantfx::OpType::X:
      case quantfx::OpType::RX:
      case quantfx::OpType::RZ: {
        // Single qubit gate
        uint32_t qubits[1] = { static_cast<uint32_t>(inst.q0) };
        double params[1] = { inst.theta };
        QkExitCode res = qk_circuit_gate(qc, map_optype_to_qkgate(inst.op), 
                                         qubits, 
                                         (inst.op == quantfx::OpType::RX || inst.op == quantfx::OpType::RZ) ? params : nullptr);
        if (res != QkExitCode_Success) {
          qk_circuit_free(qc);
          throw std::runtime_error("Failed to add gate to qiskit circuit");
        }
        break;
      }
      case quantfx::OpType::CX: {
        // Two qubit gate
        uint32_t qubits[2] = { static_cast<uint32_t>(inst.q0), static_cast<uint32_t>(inst.q1) };
        QkExitCode res = qk_circuit_gate(qc, QkGate_CX, qubits, nullptr);
        if (res != QkExitCode_Success) {
          qk_circuit_free(qc);
          throw std::runtime_error("Failed to add CX gate to qiskit circuit");
        }
        break;
      }
      case quantfx::OpType::MEASURE: {
        // Measurement
        QkExitCode res = qk_circuit_measure(qc, static_cast<uint32_t>(inst.q0), static_cast<uint32_t>(inst.c));
        if (res != QkExitCode_Success) {
          qk_circuit_free(qc);
          throw std::runtime_error("Failed to add measurement to qiskit circuit");
        }
        break;
      }
      case quantfx::OpType::BARRIER: {
        // Barrier - apply to all qubits
        std::vector<uint32_t> all_qubits(circuit.num_qubits);
        for (int i = 0; i < circuit.num_qubits; i++) {
          all_qubits[i] = i;
        }
        QkExitCode res = qk_circuit_barrier(qc, all_qubits.data(), all_qubits.size());
        if (res != QkExitCode_Success) {
          qk_circuit_free(qc);
          throw std::runtime_error("Failed to add barrier to qiskit circuit");
        }
        break;
      }
      case quantfx::OpType::NOP:
        // Skip NOP
        break;
      default:
        qk_circuit_free(qc);
        throw std::runtime_error("Unsupported operation type");
    }
  }

  return qc;
}

} // anonymous namespace

class QiskitBackend : public quantfx::IBackend {

  std::string name() const override { return "qiskit"; }

  quantfx::Result run(const quantfx::Circuit& circuit, const quantfx::RunOptions& opts) override {
    quantfx::Result result;
    
    // Convert quantfx circuit to qiskit circuit
    QkCircuit* qc = nullptr;
    try {
      qc = convert_to_qiskit_circuit(circuit);
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("Circuit conversion failed: ") + e.what());
    }

    // Initialize IBM Runtime service
    Service* service = nullptr;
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
