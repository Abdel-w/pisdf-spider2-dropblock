#ifndef STATIC_WEIGHTS_RANGE_H
#define STATIC_WEIGHTS_RANGE_H

/*
 * Address range of the read-only static weights mapping
 * (src/common/spider2-weights.cpp registers it right after mmap()).
 *
 * Kernels use it to tell immutable weights from FIFO-delivered ones: a pointer
 * inside this range always holds the same bytes (PROT_READ mapping, never
 * unmapped while the graph runs), so anything derived from it -- e.g. oneDNN's
 * reordered weights -- can be cached by address. A FIFO address can not: Spider2
 * recycles FIFOs, so the same address may carry a different weight slice in a
 * later iteration.
 *
 * Header-only on purpose: no link dependency on Spider2 for the kernels.
 */

#include <cstddef>

namespace rt {

    /* One range per mapped weights file (static model or backbone, policy network). */
    struct StaticWeightsRanges {
        static constexpr int MAX = 4;
        const char *begin[MAX] = { };
        const char *end[MAX]   = { };
        int count = 0;
    };

    inline StaticWeightsRanges &static_weights_ranges() {
        static StaticWeightsRanges r;
        return r;
    }

    /* Called once per mapping, before the graph runs (not thread-safe by design). */
    inline void register_static_weights(const void *base, size_t bytes) {
        auto &r = static_weights_ranges();
        if (r.count == StaticWeightsRanges::MAX) return;   /* extra ranges: just not cached */
        r.begin[r.count] = static_cast<const char *>(base);
        r.end[r.count]   = r.begin[r.count] + bytes;
        ++r.count;
    }

    /* True if [ptr, ptr + bytes) lies entirely in one static weights mapping. */
    inline bool is_static_weights(const void *ptr, size_t bytes) {
        const auto &r = static_weights_ranges();
        const auto *p = static_cast<const char *>(ptr);
        for (int i = 0; i < r.count; ++i)
            if (p >= r.begin[i] && p + bytes <= r.end[i]) return true;
        return false;
    }
}

#endif /* STATIC_WEIGHTS_RANGE_H */
