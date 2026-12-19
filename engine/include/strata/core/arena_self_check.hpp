// engine/include/strata/core/arena_self_check.hpp — 7.3 load-time arena round-trip self-check.
// Pure (no CUDA): shared by the engine hook and the hermetic test.
// Fail-closed: a mismatch or missing body aborts the process with stderr + exit != 0.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

// One expert's arena copy vs its re-read body. Aborts on any mismatch/missing bytes.
inline void arena_self_check(int expert_index, const uint8_t* arena, size_t arena_bytes,
                             const uint8_t* re_read, size_t re_read_bytes) {
    if (!arena || !re_read) {
        std::fprintf(stderr,
                     "[InkHybrid] arena self-check FAILED: expert %d missing bytes (arena=%p arena_len=%zu re_read=%p re_read_len=%zu); aborting (fail-closed)\n",
                     expert_index, (const void*)arena, arena_bytes, (const void*)re_read, re_read_bytes);
        std::abort();
    }
    if (arena_bytes != re_read_bytes || std::memcmp(arena, re_read, arena_bytes) != 0) {
        std::fprintf(stderr,
                     "[InkHybrid] arena self-check FAILED: expert %d body mismatch (arena %zu bytes vs re-read %zu bytes); aborting (fail-closed)\n",
                     expert_index, arena_bytes, re_read_bytes);
        std::abort();
    }
}

}  // namespace strata::core
