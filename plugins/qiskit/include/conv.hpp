/**
 * @file conv.hpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief Tools for converting into qiskit circuits
 * @version 0.1
 * @date 2025-12-21
 * 
 * @copyright Copyright (c) 2025
 * 
 * This file contains components for converting quantfx circuits
 * into qiskit circuits and vice-a-versa.
 * These operations are used throughout this plugin.
 */

#pragma once

#include <qiskit.h>

#include "quantfx/core/ir.hpp"

namespace quantfx::qiskit {

/**
 * @brief Converts quantfx operations into qiskit operations
 *
 * We map the opcodes built into quantfx
 * to qiskit opcodes.
 * If we can't map an opcode,
 * then we throw an exception.
 * TODO: We should come up with a better fail case
 * 
 * @param op Quantfx code to convert
 * @return QkGate Resulting qiskit opcode
 */
QkGate op_quantfx_qiskit(quantfx::OpType op);

// Convert quantfx::Circuit to QkCircuit
QkCircuit* convert_to_qiskit_circuit(const quantfx::Circuit& circuit);

}
