/**
 * @file samp.hpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief Components for interacting with qiskit samples
 * @version 0.1
 * @date 2025-12-28
 * 
 * @copyright Copyright (c) 2025
 * 
 * This file contains classes for representing IBM cloud samples,
 * which are the raw results from QPU runs.
 */

#pragma once

#include <qiskit_ibm_runtime/qiskit_ibm_runtime.h>

/// Forward declaration for QiskitBackend
class QiskitBackend;


namespace quantfx::qiskit {

class Samples {
private:

    /// Sample pointer handle to utilize
    ::Samples* sampp;

public:

    /**
     * @brief Automatically frees the sample on destruction
     * 
     */
    ~Samples() { qkrt_samples_free(sampp); }

    /**
     * @brief Gets the number of samples present
     * 
     * @return std::size_t Sample count
     */
    std::size_t size() { return qkrt_samples_num_samples(sampp); }

    /**
     * @brief Gets the sample string at the given index
     * 
     * @param index Index to retrieve
     * @return std::string Sample string at index
     */
    std::string at(std::size_t index) {

        // Get the sample at the given index

        auto* samp = qkrt_samples_get_sample(sampp, index);

        // Create a string from the results

        std::string sampr(samp);

        // Free the raw qiskit string

        qkrt_str_free(samp);

        return sampr;
    }
};

}
