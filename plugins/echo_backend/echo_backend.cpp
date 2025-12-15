#include "quantfx/core/backend.hpp"
#include "quantfx/core/registry.hpp"
#include <iostream>
#include <memory>

using namespace quantfx;

class EchoBackend final : public IBackend {
public:
  std::string name() const override { return "echo"; }
  Result run(const Circuit& circuit, const RunOptions& opts) override {
    Result r;
    std::cout << "[echo backend] qubits=" << circuit.num_qubits
              << " clbits=" << circuit.num_clbits
              << " insts=" << circuit.insts.size()
              << " shots=" << opts.shots << "\n";
    r.counts[std::string((size_t)circuit.num_clbits, '0')] = opts.shots;
    r.metrics["echo"] = 1.0;
    return r;
  }
};

extern "C" void qfx_register_plugin(quantfx::BackendRegistry* reg) {
  reg->register_backend("echo", [](){ return std::make_unique<EchoBackend>(); });
}
