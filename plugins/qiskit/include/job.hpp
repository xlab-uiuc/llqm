/**
 * @file job.hpp
 * @author Owen Cochell (owencochell@gmail.com)
 * @brief Components for interacting with IBM qiskit cloud jobs
 * @version 0.1
 * @date 2025-12-23
 * 
 * @copyright Copyright (c) 2025
 * 
 * This file contains classes for representing IBM cloud jobs.
 * These classes will simplify the process of defining, querying,
 * and freeing cloud jobs.
 */

#pragma once

#include <cstdint>
#include <qiskit_ibm_runtime/qiskit_ibm_runtime.h>

/// Forward declaration for QiskitBackend
class QiskitBackend;

namespace quantfx::qiskit {

class Job {
private:

    /// Main QiskitBackend is our friend
    friend class ::QiskitBackend;

    /// Job handle we are managing 
    ::Job* jobp = nullptr;

    /// Service associated with the job,
    /// we do NOT own this value
    ::Service* servicep = nullptr;

protected:

    /**
     * @brief Frees the components in use by this instance
     *
     * We call the necessary components to free the job pointer.
     * We do NOT free the service pointer here,
     * that is instead managed by the QiskitBackend class.
     *
     * After this function is called,
     * you MUST reinitialize with a new job pointer,
     * otherwise working with this class will cause issues.
     * 
     */
    void free() {

        if (jobp != nullptr) {

            qkrt_job_free(jobp);
        }
    }

    /**
     * @brief Sets the job pointer
     *
     * We set the job pointer to the given value,
     * and free the old result if it exists.
     * 
     * @param jbb 
     */
    void job(::Job* jbb) {

        // Free the old job pointer
        // (if one already exists)

        free();

        // Set the new job pointer

        jobp = jbb;
    }

    /**
     * @brief Sets the service to use in this job
     * 
     * @param serv Service to set
     */
    void service(::Service* serv) {
        servicep = serv;
    }

    /**
     * @brief Implicit conversion to job pointer
     *
     * This will convert this instance into a proper
     * qiskit job pointer.
     * We are protected, so we can only be used by friend classes.
     * 
     */
    operator::Job*() const { return jobp; }

public:

    Job() =default;

    /**
     * @brief Creates a job with a given service
     *
     * We require both the job and the service
     * to interact with the IBM cloud API.
     * 
     * @param jbb Job pointer
     * @param serv Service pointer
     */
    Job(::Job* job, ::Service* serv) : jobp(job), servicep(serv) {}

    /**
     * @brief Frees the job component
     * 
     */
    ~Job() { free(); }

    /**
     * @brief Gets the status of this job
     * 
     * TODO: We need to document return codes here,
     * maybe even come up with an enum to represent states
     *
     * @return uint32_t Status code
     */
    uint32_t status() {

        uint32_t res = 0;

        // TODO: Do error correction here

        return qkrt_job_status(&res, servicep, jobp);
    }
};

};
