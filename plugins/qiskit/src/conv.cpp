/**
 * @file conv.cpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief Implementations for circuit conversions
 * @version 0.1
 * @date 2026-01-22
 * 
 * @copyright Copyright (c) 2026
 * 
 */

#include "conv.hpp"

QkGate op_quantfx_qiskit(quantfx::OpType op) {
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
        QkExitCode res = qk_circuit_gate(qc, op_quantfx_qiskit(inst.op), 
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
