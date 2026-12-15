#pragma once
#include <cstdint>
#include "mference_mtp.h"

// Set only while constructing one Mference text context on the calling
// thread. All decisions used during inference live on that context.
namespace mf_qsa {
inline thread_local bool constructing = false;
inline thread_local mference_qsa_io rolling {};
constexpr uint32_t prefix = 2048;
inline uint32_t physical(uint32_t rank, uint32_t hot) {
    return rank < prefix ? rank : prefix + (rank - prefix) % (hot - prefix);
}
constexpr uint32_t raw_rows = 8192;
constexpr uint32_t padding = 256;
inline uint32_t rows(uint32_t positions) {
    return (positions / 4 + raw_rows + padding + 1) / 2;
}
}
