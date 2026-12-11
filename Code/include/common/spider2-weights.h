#ifndef SPIDER2_WEIGHTS_H
#define SPIDER2_WEIGHTS_H

/* === Include(s) === */

#include <cstddef>
#include <string>

namespace spider {

    namespace user {

        /* === Function(s) prototype === */

        /**
         * @brief Return the base address of the read-only, memory-mapped static weights.
         * @remark The file is mapped exactly ONCE, on the first call, and the mapping lives until
         *         @refitem releaseWeights() or process exit. Every subsequent call returns the same pointer, so
         *         the weights are never re-read nor copied.
         * @remark This is the pointer to hand to spider::api::createExternInputInterface(): Spider stores it
         *         verbatim and every consuming actor receives it unchanged, with no copy in between.
         * @return base address of the mapping, never nullptr.
         * @throws spider::Exception if the weights file can not be opened, stat'ed or mapped.
         */
        void *weightsBuffer();

        /**
         * @brief Size of the mapped weights, in bytes.
         * @throws spider::Exception if the weights file can not be loaded.
         */
        size_t weightsByteCount();

        /**
         * @brief Number of float32 values in the mapped weights.
         * @throws spider::Exception if the weights file can not be loaded, or if its size is not a multiple of
         *         sizeof(float).
         */
        size_t weightsFloatCount();

        /**
         * @brief Build the Spider rate expression covering the whole weights blob, e.g. "(469162) * 4".
         * @remark Deriving the rate from the file rather than hard-coding it keeps the graph and the data in
         *         lockstep: a different weights file simply changes the rate.
         * @throws spider::Exception if the weights file can not be loaded.
         */
        std::string weightsRateExpression();

        /**
         * @brief Address of a slice of the weights, @p floatOffset float32 values into the blob.
         * @remark Use this to give every consumer its OWN external input interface instead of routing the whole
         *         blob through a FORK. A FORK (or DUPLICATE) downstream of an EXTERN_IN vertex SEGFAULTS: the
         *         allocator copies the external-buffer *index* onto the FORK's output edges and then tags them
         *         RW_ONLY -- only an edge whose own source is EXTERN_IN gets RW_EXT -- so the index is looked up
         *         as if it were a virtual memory address and the FORK memcpys into a null destination.
         * @param floatOffset  Offset of the slice, in float32 units.
         * @throws spider::Exception if the slice starts outside the mapping.
         */
        void *weightsSlice(size_t floatOffset);

        /**
         * @brief Same as @refitem weightsSlice, in the policy-network weights of a dynamic model
         *        (POLICY_WEIGHTS_FILE, a separate read-only mapping created on first use).
         * @throws spider::Exception if POLICY_WEIGHTS_FILE is not set, can not be mapped, or the slice starts
         *         outside the mapping.
         */
        void *policyWeightsSlice(size_t floatOffset);

        /**
         * @brief Build the Spider rate expression for @p floatCount float32 values, e.g. "(432) * 4".
         */
        std::string weightsSliceRateExpression(size_t floatCount);

        /**
         * @brief Unmap the weights. Optional -- the OS reclaims the mapping at exit anyway.
         * @remark Must NOT be called while the graph still holds the pointer, i.e. not before spider::run()
         *         has returned.
         */
        void releaseWeights();
    }
}

#endif /* SPIDER2_WEIGHTS_H */
