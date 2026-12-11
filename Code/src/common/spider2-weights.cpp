/*
 * Zero-copy static weights, exposed to the dataflow graph through an external input interface.
 *
 * Why this exists
 * ---------------
 * Carrying weights around a persistent-delay feedback loop costs 2N bytes of memcpy per iteration and
 * nothing can turn that off: rt::init copies the reserved buffer into the FIFO at the top of every
 * iteration and rt::end copies it straight back at the bottom
 * (libspider/runtime/special-kernels/specialKernels.cpp:164-200). The guards in those two functions
 * (`if (out[0] != buffer)`) never fire for a persistent delay, because allocatePersistentDelays() packs
 * the delays into [0, reservedMemory_) and FifoAllocator::allocate() only ever hands out addresses from
 * reservedMemory_ upwards -- the two regions are disjoint by construction.
 *
 * An EXTERN_IN interface sidesteps all of it. spider::api::createExternInputInterface() registers a raw
 * user pointer in the platform (api/pisdf-api.cpp:253-264); the allocator tags every edge touching that
 * vertex FifoAttribute::RW_EXT (scheduling/memory/pisdf-based/PiSDFFifoAllocator.cpp:209-211); RW_EXT
 * dispatches to readExternBuffer(), which just returns platform()->getExternalBuffer(ix) + offset
 * (runtime/common/Fifo.cpp:54-60); and the EXTERN_IN kernel itself, rt::externIn, has an empty body.
 * The consuming actor therefore receives THIS pointer, unmodified, with no allocation, no refcount and
 * no copy -- every iteration, forever.
 *
 * That makes weights a natural fit: they are read-only and identical on every firing, so they do not
 * belong in a delay at all. A delay is for state the graph *mutates* each iteration; that round trip is
 * the whole point of the mechanism, and paying for it on constant data is pure waste.
 *
 * How the data gets here
 * ----------------------
 * mmap(PROT_READ, MAP_PRIVATE | MAP_POPULATE). The blob is never copied into the heap: the actor reads
 * straight out of the page cache. MAP_POPULATE prefaults the whole mapping up front so the first firing
 * does not pay a storm of page faults -- without it the cost does not disappear, it just moves into
 * iteration 0 and skews any profile.
 *
 * The mapping is read-only on purpose: static weights must never be written, and PROT_READ turns an
 * accidental write into an immediate SIGSEGV instead of silent corruption. If you ever need writable
 * weights, switch to PROT_READ | PROT_WRITE -- MAP_PRIVATE keeps the changes copy-on-write and local to
 * the process, so the file on disk stays intact (but each touched page then costs a copy).
 *
 * This file is user-owned: PREESM regenerates everything under Code/generated/, so the logic lives here and
 * the generated graph only carries the createExternInputInterface() calls (added by
 * tools/preesm/extern_weights.py).
 */

/* === Include(s) === */

#include "spider2-weights.h"
#include "static_weights_range.h"

#include <cerrno>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <common/Exception.h>
#include <common/Logger.h>
#include <common/Types.h>

/* == Path of the static weights blob, set by CMake (-DSTATIC_WEIGHTS_FILE=\"...\") == */
#ifndef STATIC_WEIGHTS_FILE
#   error "STATIC_WEIGHTS_FILE must be defined (CMake does it from MODEL_NAME)"
#endif

/* == Policy-network weights of dynamic models (-DPOLICY_WEIGHTS_FILE=\"...\", set by CMake when
 *    DYNAMIC_MODEL is ON). Mapped the same way, on first use only. == */
#ifndef POLICY_WEIGHTS_FILE
#   define POLICY_WEIGHTS_FILE ""
#endif

/* === Static variable(s) === */

namespace {

    struct Mapping {
        const char *path;
        void *base = nullptr;
        size_t size = 0u;
    };

    Mapping staticWeights{ STATIC_WEIGHTS_FILE };
    Mapping policyWeights{ POLICY_WEIGHTS_FILE };

    /* == Aliases used by the single-file accessors below == */
    void *&weightsMapping = staticWeights.base;
    size_t &weightsMappingSize = staticWeights.size;
}

/* === Static function(s) === */

namespace {

    /**
     * @brief Map a weights file, exactly once. Subsequent calls are no-ops.
     */
    void mapOnce(Mapping &m) {
        if (m.base) {
            return;
        }
        if (!m.path[0]) {
            throwSpiderException("weights: no file configured for this mapping (POLICY_WEIGHTS_FILE unset?).");
        }
        const auto fd = ::open(m.path, O_RDONLY);
        if (fd < 0) {
            throwSpiderException("weights: can not open [%s]: %s.", m.path, std::strerror(errno));
        }
        struct stat status { };
        if (::fstat(fd, &status) < 0) {
            const auto error = errno;
            ::close(fd);
            throwSpiderException("weights: can not stat [%s]: %s.", m.path, std::strerror(error));
        }
        const auto size = static_cast<size_t>(status.st_size);
        if (!size) {
            ::close(fd);
            throwSpiderException("weights: [%s] is empty.", m.path);
        }
        auto *mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        const auto mapError = errno;
        /* == The mapping keeps its own reference on the file, so the descriptor can go right away == */
        ::close(fd);
        if (mapping == MAP_FAILED) {
            throwSpiderException("weights: can not mmap %zu byte(s) of [%s]: %s.", size, m.path,
                                 std::strerror(mapError));
        }
        m.base = mapping;
        m.size = size;
        /* == Let the kernels know these bytes never change (reordered-weights caches) == */
        rt::register_static_weights(mapping, size);
        spider::log::info("weights: mapped %zu byte(s) (%zu float32) read-only at %p from [%s].\n", size,
                          size / sizeof(float), mapping, m.path);
    }

    void loadWeightsOnce() {
        mapOnce(staticWeights);
    }

    void *sliceOf(Mapping &m, size_t floatOffset) {
        mapOnce(m);
        const auto byteOffset = floatOffset * sizeof(float);
        if (byteOffset >= m.size) {
            throwSpiderException("weights: slice at float offset %zu (byte %zu) starts past the end of the %zu byte "
                                 "mapping of [%s].", floatOffset, byteOffset, m.size, m.path);
        }
        return static_cast<char *>(m.base) + byteOffset;
    }
}

/* === Function(s) definition === */

void *spider::user::weightsBuffer() {
    loadWeightsOnce();
    return weightsMapping;
}

size_t spider::user::weightsByteCount() {
    loadWeightsOnce();
    return weightsMappingSize;
}

size_t spider::user::weightsFloatCount() {
    loadWeightsOnce();
    if (weightsMappingSize % sizeof(float)) {
        throwSpiderException("weights: [%s] holds %zu byte(s), which is not a multiple of sizeof(float)=%zu.",
                             STATIC_WEIGHTS_FILE, weightsMappingSize, sizeof(float));
    }
    return weightsMappingSize / sizeof(float);
}

std::string spider::user::weightsRateExpression() {
    /* == Derived from the file itself so the graph rate can never drift from the data == */
    return "(" + std::to_string(weightsFloatCount()) + ") * " + std::to_string(sizeof(float));
}

void *spider::user::weightsSlice(size_t floatOffset) {
    return sliceOf(staticWeights, floatOffset);
}

void *spider::user::policyWeightsSlice(size_t floatOffset) {
    return sliceOf(policyWeights, floatOffset);
}

std::string spider::user::weightsSliceRateExpression(size_t floatCount) {
    return "(" + std::to_string(floatCount) + ") * " + std::to_string(sizeof(float));
}

void spider::user::releaseWeights() {
    if (!weightsMapping) {
        return;
    }
    if (::munmap(weightsMapping, weightsMappingSize) < 0) {
        log::warning("weights: munmap failed: %s.\n", std::strerror(errno));
    }
    weightsMapping = nullptr;
    weightsMappingSize = 0u;
}
