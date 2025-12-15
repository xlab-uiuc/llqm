#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace quantfx {

enum class OpType : uint8_t {
  H,
  X,
  RX,
  RZ,
  CX,
  MEASURE,
  BARRIER,
  NOP
};

struct Inst {
  OpType op{OpType::NOP};
  int q0{-1};
  int q1{-1};
  double theta{0.0};
  int c{-1};
  std::string debug;
};

struct Circuit {
  int num_qubits{0};
  int num_clbits{0};
  std::vector<Inst> insts;
};

inline std::string to_string(OpType op) {
  switch (op) {
    case OpType::H: return "H";
    case OpType::X: return "X";
    case OpType::RX: return "RX";
    case OpType::RZ: return "RZ";
    case OpType::CX: return "CX";
    case OpType::MEASURE: return "MEASURE";
    case OpType::BARRIER: return "BARRIER";
    case OpType::NOP: default: return "NOP";
  }
}

} // namespace quantfx
