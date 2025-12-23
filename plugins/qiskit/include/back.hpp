/**
 * @file back.hpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief Components for interacting with IBM cloud backends
 * @version 0.1
 * @date 2025-12-22
 * 
 * @copyright Copyright (c) 2025
 * 
 * We define classes for representing backends and backend results.
 * These classes not only simply the process of talking to backends,
 * but also handles the process of allocating and freeing backend components.
 */

#pragma once

#include <string>

#include <qiskit_ibm_runtime/qiskit_ibm_runtime.h>
#include <vector>

namespace quantfx::qiskit {

/**
 * @brief Represents a IBM runtime backend
 *
 * This qiskit C runtime defines backends,
 * which represent a runner for quantum programs.
 * These backends can be real QPU devices,
 * simulators, or any other methods that can run quantum circuits.
 *
 * We abstract all the details of the qiskit API away,
 * and provide methods that are easy to use.
 * You should probably not construct these directly,
 * instead you should allow other components to make these for you
 * (like the BackendCollection).
 * 
 */
class Backend {
private:

    /// Backend handle we are managing
    /// We do NOT free this, the backend collection
    /// will handle this for us
    ::Backend* back = nullptr;

public:

    /// No default constructor, we NEED a backend handle to work with
    Backend() =delete;

    /**
     * @brief Constructs a backend from a pointer
     * 
     * This constructor will take ownership of the pointer,
     * meaning you should NOT alter or free it after
     * it has been provided to this class!
     *
     * @param bck Pointer to utilize
     */
    Backend(::Backend* bck) : back(bck) {}

    /**
     * @brief Gets the name of the backend
     * 
     * @return std::string Name of backend
     */
    std::string name() {
        return std::string(qkrt_backend_name(back));
    }

    /**
     * @brief Gets the instance CRN (?) of the backend
     * 
     * @return std::string Instance CRN of the backend
     */
    std::string inst_crn() {
        return {qkrt_backend_instance_crn(back)};
    }

    /**
     * @brief Gets the instance name (?) of the backend
     * 
     * @return std::string Instance name of the backend
     */
    std::string inst_name() {
        return {qkrt_backend_instance_name(back)};
    }
};

/**
 * @brief Contains a collection of backends
 *
 * The qiskit C runtime is able to search for specific backends.
 * This class abstracts away the details of querying the results,
 * and offers easy to use entry points.
 *
 * You probably should not construct this class directly!
 * Instead, you should use the high level components to create these for you.
 * 
 */
class BackendCollection {
private:

    /// Collection of backend instances
    BackendSearchResults* back = nullptr;

    /// Vector of backend instances
    std::vector<Backend> backends;

    /**
     * @brief Pulls data from the backend
     *
     * We pull all the necessary info from the backend
     * and initialize our structures.
     * This should be called before any operations are preformed,
     * and in most cases this will be called automatically.
     * 
     */
    void init_collection() {

        // Extract the count from the backend

        uint64_t count = qkrt_backend_search_results_length(back);
        backends.reserve(count);

        // Grab the backend instances in this collection

        ::Backend** data = qkrt_backend_search_results_data(back);

        // We need to iterate over this data and construct the backend instances

        for (uint64_t i = 0; i < count; ++i) {

            // Create the new backend in the collection

            backends.emplace_back(data[i]);
        }
    }

public:

    /// Delete default constructor, we NEED the backend pointer
    BackendCollection() =delete;

    /**
     * @brief Creates a collection from the backend search results
     *
     * We save the backend search pointer for future use,
     * and we also initialize our structures.
     * 
     * @param backs Backend search results pointer
     */
    BackendCollection(BackendSearchResults* backs) : back(backs) {

        init_collection();
    }

    /**
     * @brief Frees the backend collection this instance utilizes
     * 
     */
    ~BackendCollection() {

        // We must call the qiskit runtime function here,
        // as it preforms many under the hood operations
        qkrt_backend_search_results_free(back);
    }

    /**
     * @brief Gets the number of backends in the collection
     * 
     * @return uint64_t Number of backends available
     */
    uint64_t size() {
        return backends.size();
    }

    /**
     * @brief Gets all the backend instances in this collection
     *
     * We fetch all the backend instances in the collection,
     * and we wrap them in a non-owning vector.
     * Once this class is destroyed, the contents of this vector
     * will be unusable!
     * Be sure to keep track of when this collection gets destroyed,
     * as all backends created from this collection will be invalid.
     * 
     * @return std::vector<Backend>& Vector of all backends
     */
    std::vector<Backend>& data() {
        return backends;
    }
};

}
