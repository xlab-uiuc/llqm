/**
 * Provides a backend that integrates into qiskit,
 * which allows for submitting jobs to IBM cloud
 * and simulators.
 */

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cstring>

#include "qiskit.h"

// The IBM runtime header lacks an extern "C" guard.
extern "C" {
#include "qiskit_ibm_runtime/qiskit_ibm_runtime.h"
}

#include "quantfx/core/backend.hpp"
#include "quantfx/core/registry.hpp"

#include "conv.hpp"
#include "back.hpp"
#include "job.hpp"

class QiskitBackend : public quantfx::IBackend {
private:

  /// The circuit we are submitting
  QkCircuit* qc = nullptr;

  /// IBM service to utilize
  Service* service = nullptr;

  /// Backend results from searching
  quantfx::qiskit::BackendCollection backc;

  /// Current job we are working with
  quantfx::qiskit::Job jobv;

  /// Backend instance to utilize
  quantfx::qiskit::Backend* back = nullptr;

public:

  QiskitBackend() =default;

  /**
   * @brief Destroy the Qiskit Backend object
   *
   * We free any components in use,
   * if they exist.
   * 
   */
  ~QiskitBackend() {

    if (service != nullptr) {

      qkrt_service_free(service);
    }

    // TODO: We should probably define a qiskit circuit
    // class to provide this functionality for us

    if (qc != nullptr) {

      qk_circuit_free(qc);
    }
  }

  std::string name() const override { return "qiskit"; }

  /**
   * @brief Preforms a backend search and returns results
   *
   * This will preform a backend search in the qiskit C runtime API,
   * and will save the results to the internal backend instance.
   *
   * Once this is called, any previous backends you utilize
   * will be INVALID!
   * Be sure to discard any previous backends you are using
   * after calling this method.
   * 
   * @return quantfx::qiskit::BackendCollection& Backend search results
   */
  quantfx::qiskit::BackendCollection& backends() {

    // First, we need to manually clear any set backends,
    // as soon they will become invalid

    back = nullptr;

    // Next, manually free the current collection

    backc.free();

    // Next, prefrom a backend search
    // TODO: Preform error checking here

    BackendSearchResults* backends = nullptr;
    int32_t res = qkrt_backend_search(&backends, service);

    // Save the backend pointer to the collection

    backc.backend(backends);

    return backc;
  }

  /**
   * @brief Sets the backend to utilize
   *
   * We take in a reference to the backend component,
   * which you can get from the BackendCollection.
   * 
   * @param back Backend to utilize
   */
  void backend(quantfx::qiskit::Backend& bck) {

    back = &bck;
  }

  /**
   * @brief Gets the current job instance
   *
   * If a job is currently running,
   * you can get the instance to check it's status code.
   * 
   * @return quantfx::qiskit::Job& Job instance
   */
  quantfx::qiskit::Job& job() {
    return jobv;
  }

  /**
   * @brief Initializes the IBM service structure
   * 
   * We create the service structure via the IBM C runtime,
   * and we save the pointer for later use.
   *
   * @return int32_t Result code, 0 for success and failure otherwise
   */
  int32_t init_service() {

    // Create the service instance
    // TODO: Error correction

    int32_t res = qkrt_service_new(&service);

    // Set the service in the job

    jobv.service(service);

    return res;
  }

  quantfx::Result run(const quantfx::Circuit& circuit, const quantfx::RunOptions& opts) override {
    quantfx::Result result;

    int32_t res = 0;

    // Lazily initialize the IBM service if the caller did not explicitly
    // configure one. This keeps the demo code simple and prevents null
    // dereferences when the backend is used without prior setup.
    if (service == nullptr) {
      res = init_service();
      if (res != 0) {
        throw std::runtime_error("Failed to create IBM Runtime service");
      }
    }

    // If no backend was selected, pick the least busy backend from the
    // search results. Again, this avoids requiring the caller to perform
    // the backend selection ceremony for a quick demo.
    if (back == nullptr) {
      auto& backs = backends();
      if (backs.size() == 0) {
        throw std::runtime_error("No available backends found");
      }
      back = &backs.data().front();
    }

    // Convert the circuit into the qiskit format

    try {
      qc = quantfx::qiskit::convert_to_qiskit_circuit(circuit);
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("Circuit conversion failed: ") + e.what());
    }

    // Transpile the circuit to match the selected backend target
    QkTarget* target = qkrt_get_backend_target(service, *back);
    if (target == nullptr) {
      qk_circuit_free(qc);
      qc = nullptr;
      throw std::runtime_error("Failed to fetch backend target for transpilation");
    }

    QkTranspileResult transpile_result{};
    char* transpile_error = nullptr;
    QkExitCode transpile_code = qk_transpile(qc, target, nullptr, &transpile_result, &transpile_error);

    qk_target_free(target);

    if (transpile_code != QkExitCode_Success) {
      std::string error_msg = "unknown error";
      if (transpile_error != nullptr) {
        error_msg.assign(transpile_error);
        qk_str_free(transpile_error);
      }
      qk_circuit_free(qc);
      qc = nullptr;
      throw std::runtime_error("Transpilation failed: " + error_msg);
    }

    if (transpile_result.layout != nullptr) {
      qk_transpile_layout_free(transpile_result.layout);
    }

    if (transpile_result.circuit == nullptr) {
      qk_circuit_free(qc);
      qc = nullptr;
      throw std::runtime_error("Transpilation did not return a circuit");
    }

    qk_circuit_free(qc);
    qc = transpile_result.circuit;

    // Initialize IBM Runtime service
    // int32_t res = qkrt_service_new(&service);
    // if (res != 0) {
    //   qk_circuit_free(qc);
    //   throw std::runtime_error("Failed to create IBM Runtime service");
    // }

    // Search for available backends
    // BackendSearchResults* backends = nullptr;
    // res = qkrt_backend_search(&backends, service);
    // if (res != 0) {
    //   qkrt_service_free(service);
    //   qk_circuit_free(qc);
    //   throw std::runtime_error("Failed to search for backends");
    // }

    // Get the least busy backend
    // Backend* backend = qkrt_backend_search_results_least_busy(backends);
    // if (!backend) {
    //   qkrt_backend_search_results_free(backends);
    //   qkrt_service_free(service);
    //   qk_circuit_free(qc);
    //   throw std::runtime_error("No available backends found");
    // }

    // Get backend name for logging
    std::string backend_name = back->name();

    // Submit job to IBM Runtime
    Job* jobp = nullptr;
    res = qkrt_sampler_job_run(&jobp, service, *back, qc, 
                               static_cast<int32_t>(opts.shots), nullptr);
    
    // Save the job to the job instance

    jobv.job(jobp);

    if (res != 0) {
      // TODO: Error correction
    }

    // Poll for job completion
    uint32_t status = 0;
    while (true) {
      status = jobv.status();
      if (res != 0) {
        // qkrt_job_free(job);
        // qkrt_backend_search_results_free(backends);
        // qkrt_service_free(service);
        // qk_circuit_free(qc);
        // throw std::runtime_error("Failed to get job status");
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
      // qkrt_job_free(job);
      // qkrt_service_free(service);
      // qk_circuit_free(qc);
      // throw std::runtime_error("Job failed with status: " + std::to_string(status));
    }

    // Fetch results
    Samples* samples = nullptr;
    res = qkrt_job_results(&samples, service, jobv);
    if (res != 0) {
      // qkrt_job_free(jobv);
      // qkrt_service_free(service);
      // qk_circuit_free(qc);
      // throw std::runtime_error("Failed to fetch job results");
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
    // qkrt_job_free(&job);

    return result;
  }
};

extern "C" void qfx_register_plugin(quantfx::BackendRegistry* reg) {
  reg->register_backend("qiskit", [](){ return std::make_unique<QiskitBackend>(); });
}
