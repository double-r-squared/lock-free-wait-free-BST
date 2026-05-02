#pragma once

#include <cstdint>
#include <thread>

namespace pllbt {

using Key = std::int64_t;
using Value = std::int64_t;

enum class OpKind : std::uint8_t {
    Update,  // upsert: set key -> value
    Delete,
};

struct Op {
    Key key;
    Value value;   // unused for Delete
    OpKind kind;
};

inline unsigned hardware_cores() {
    unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 4u : n;
}

inline unsigned floor_pow2(unsigned x) {
    if (x < 2) return 1;
    unsigned r = 1;
    while ((r << 1) <= x) r <<= 1;
    return r;
}

// Partition count: largest power of two <= cores.
inline unsigned default_partition_count() {
    return floor_pow2(hardware_cores());
}

} // namespace pllbt
