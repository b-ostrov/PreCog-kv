// Zero-copy 4 KiB page-aligned atomic seqlock header for Dormant-ANE <-> Metal/Zig/C++/Swift bridge.
// Uses plain uint64_t in struct layout for universal C/C++/Zig/Swift ABI compatibility,
// with acquire/release atomic memory barriers implemented via GCC/Clang __atomic builtins.
#ifndef PRECOG_ANE_SEQLOCK_H
#define PRECOG_ANE_SEQLOCK_H

#include <stdint.h>

#define PRECOG_SEQLOCK_PAGE_BYTES 4096

typedef struct PrecogSeqlockPage {
    uint64_t seq;                   // even = stable, odd = writer in progress (accessed atomically)
    uint64_t publish_timestamp_ns;  // monotonic ns
    uint32_t route_id;              // 0 = native, 1 = projector, 2 = mapper, 3 = exact_id_bypass
    uint32_t reasoning_budget;      // 0, 80, 192, 384
    float    p_none;                // Gatekeeper P(no_tool)
    uint32_t exact_id_flags;        // bitmask of triggered lexical exact-ID detectors
    uint32_t active_surface_slot;   // double-buffered IOSurface ping-pong index (0 or 1)
    uint32_t k_slots;               // 16 for Projector, 512/1024 for Mapper
    uint32_t n_qsa_layers;          // 10 (Qwen4-35B) or 12 (Qwen3.8-122B)
    uint32_t k_bytes_per_row;       // explicit IOSurfaceGetBytesPerRow(k_surf)
    uint32_t v_bytes_per_row;       // explicit IOSurfaceGetBytesPerRow(v_surf)
    uint32_t idx_bytes_per_row;     // explicit IOSurfaceGetBytesPerRow(idx_surf)
    uint64_t frames_published;
} PrecogSeqlockPage;

static inline void precog_seqlock_write_begin(PrecogSeqlockPage *page) {
    uint64_t s = __atomic_load_n(&page->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&page->seq, s + 1, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
}

static inline void precog_seqlock_write_end(PrecogSeqlockPage *page) {
    uint64_t s = __atomic_load_n(&page->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&page->seq, s + 1, __ATOMIC_RELEASE);
}

static inline uint64_t precog_seqlock_read_begin(const PrecogSeqlockPage *page) {
    return __atomic_load_n(&page->seq, __ATOMIC_ACQUIRE);
}

static inline int precog_seqlock_read_retry(const PrecogSeqlockPage *page, uint64_t start_seq) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return (start_seq & 1ULL) != 0 || __atomic_load_n(&page->seq, __ATOMIC_RELAXED) != start_seq;
}

#endif
