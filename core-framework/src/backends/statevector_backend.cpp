#include "quantfx/core/backend.hpp"
#include "quantfx/core/registry.hpp"
#include "quantfx/core/builtin_backends.hpp"
#include <complex>
#include <random>
#include <stdexcept>
#include <vector>
#include <cmath>

namespace quantfx {

using cpx = std::complex<double>;

static void apply_x(std::vector<cpx>& psi, int q) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t mask = 1ULL << q;
  for (uint64_t i = 0; i < N; i++) {
    if ((i & mask) == 0) std::swap(psi[i], psi[i | mask]);
  }
}

static void apply_h(std::vector<cpx>& psi, int q) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t mask = 1ULL << q;
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  for (uint64_t i = 0; i < N; i++) {
    if ((i & mask) == 0) {
      cpx a = psi[i];
      cpx b = psi[i | mask];
      psi[i] = (a + b) * inv_sqrt2;
      psi[i | mask] = (a - b) * inv_sqrt2;
    }
  }
}

static void apply_rz(std::vector<cpx>& psi, int q, double th) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t mask = 1ULL << q;
  cpx p0 = std::exp(cpx(0, -th/2.0));
  cpx p1 = std::exp(cpx(0, +th/2.0));
  for (uint64_t i = 0; i < N; i++) psi[i] *= ( (i & mask) ? p1 : p0 );
}

static void apply_rx(std::vector<cpx>& psi, int q, double th) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t mask = 1ULL << q;
  double c = std::cos(th/2.0);
  double s = std::sin(th/2.0);
  cpx a(c, 0.0);
  cpx b(0.0, -s); // -i s
  for (uint64_t i = 0; i < N; i++) {
    if ((i & mask) == 0) {
      cpx v0 = psi[i];
      cpx v1 = psi[i | mask];
      psi[i] = a*v0 + b*v1;
      psi[i | mask] = b*v0 + a*v1;
    }
  }
}

static void apply_cx(std::vector<cpx>& psi, int qc, int qt) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t cm = 1ULL << qc;
  uint64_t tm = 1ULL << qt;
  for (uint64_t i = 0; i < N; i++) {
    if ((i & cm) && ((i & tm) == 0)) std::swap(psi[i], psi[i | tm]);
  }
}

static int measure_and_collapse(std::vector<cpx>& psi, int q, std::mt19937_64& rng) {
  uint64_t N = (uint64_t)psi.size();
  uint64_t mask = 1ULL << q;
  double p1 = 0.0;
  for (uint64_t i = 0; i < N; i++) if (i & mask) p1 += std::norm(psi[i]);

  std::uniform_real_distribution<double> U(0.0, 1.0);
  int out = (U(rng) < p1) ? 1 : 0;

  double norm = std::sqrt(out ? p1 : (1.0 - p1));
  if (norm < 1e-16) norm = 1.0;

  for (uint64_t i = 0; i < N; i++) {
    if (((i & mask) ? 1 : 0) != out) psi[i] = cpx(0,0);
    else psi[i] /= norm;
  }
  return out;
}

static std::string bits_to_string(const std::vector<uint8_t>& c) {
  std::string s;
  s.reserve(c.size());
  for (int i = (int)c.size()-1; i >= 0; i--) s.push_back(c[i] ? '1' : '0');
  return s;
}

class StatevectorBackend final : public IBackend {
public:
  std::string name() const override { return "statevector"; }

  Result run(const Circuit& circuit, const RunOptions& opts) override {
    if (circuit.num_qubits <= 0) throw std::runtime_error("circuit has no qubits");
    if (circuit.num_qubits > 20) throw std::runtime_error("demo limit: <= 20 qubits");
    uint64_t dim = 1ULL << circuit.num_qubits;

    std::mt19937_64 rng(opts.seed ? opts.seed : std::random_device{}());

    Result res;
    for (uint64_t shot = 0; shot < opts.shots; shot++) {
      std::vector<cpx> psi(dim, cpx(0,0));
      psi[0] = cpx(1,0);
      std::vector<uint8_t> creg((size_t)circuit.num_clbits, 0);

      for (const auto& inst : circuit.insts) {
        switch (inst.op) {
          case OpType::H: apply_h(psi, inst.q0); break;
          case OpType::X: apply_x(psi, inst.q0); break;
          case OpType::RZ: apply_rz(psi, inst.q0, inst.theta); break;
          case OpType::RX: apply_rx(psi, inst.q0, inst.theta); break;
          case OpType::CX: apply_cx(psi, inst.q0, inst.q1); break;
          case OpType::MEASURE: {
            int out = measure_and_collapse(psi, inst.q0, rng);
            if (inst.c >= 0 && inst.c < (int)creg.size()) creg[(size_t)inst.c] = (uint8_t)out;
            break;
          }
          case OpType::BARRIER:
          case OpType::NOP:
          default:
            break;
        }
      }

      bool any_meas = false;
      for (const auto& inst : circuit.insts) if (inst.op == OpType::MEASURE) { any_meas = true; break; }
      if (!any_meas && circuit.num_clbits > 0) {
        for (int q = 0; q < circuit.num_qubits && q < circuit.num_clbits; q++) {
          int out = measure_and_collapse(psi, q, rng);
          creg[(size_t)q] = (uint8_t)out;
        }
      }

      res.counts[bits_to_string(creg)]++;
    }

    res.metrics["shots"] = (double)opts.shots;
    res.metrics["num_qubits"] = (double)circuit.num_qubits;
    return res;
  }
};

void register_builtin_backends() {
  global_registry().register_backend("statevector", [](){
    return std::make_unique<StatevectorBackend>();
  });
}

} // namespace quantfx
