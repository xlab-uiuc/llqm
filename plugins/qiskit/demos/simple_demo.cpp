/**
 * @file simple_demo.cpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief A very simple demo to showcase an entire workflow
 * @version 0.1
 * @date 2026-02-05
 * 
 * @copyright Copyright (c) 2026
 * 
 */

#include <iostream>

#include <quantfx/core/backend.hpp>
#include "quantfx/core/registry.hpp"
#include "quantfx/core/ir.hpp"

#ifndef QFX_QISKIT_PLUGIN_PATH
#define QFX_QISKIT_PLUGIN_PATH "plugins/qiskit/libqiskit_plugin.so"
#endif

int main() {

    // Get the qiskit backend

    auto reg = quantfx::global_registry();

    try {
        reg.load_plugin(QFX_QISKIT_PLUGIN_PATH);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load qiskit plugin: " << e.what() << "\n";
        return 1;
    }

    auto back = reg.create("qiskit");
    if (!back) {
        std::cerr << "Qiskit backend is not registered" << "\n";
        return 1;
    }

    // Create a very simple circuit,
    // it will just contain a single gate operation and a measure

    quantfx::Circuit cir;
    cir.num_qubits = 1;
    cir.num_clbits = 1;

    quantfx::Inst ham;
    ham.q0 = 0;
    ham.op = quantfx::OpType::H;

    quantfx::Inst meas;
    meas.q0 = 0;
    meas.c = 0;
    meas.op = quantfx::OpType::MEASURE;

    cir.insts.push_back(ham);
    cir.insts.push_back(meas);

    // Submit the circuit to the backend

    quantfx::RunOptions opts;

    auto res =back->run(cir, opts);

    return 0;
}