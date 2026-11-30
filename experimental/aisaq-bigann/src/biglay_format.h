#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace biglay {
constexpr uint32_t page_bytes = 4096, slot_bytes = 1024;
constexpr uint32_t dims = 128, max_degree = 32, pq_bytes = 16, packed_nodes = 4;
constexpr uint32_t hot_pages_limit = 4080;
constexpr uint64_t empty_id = std::numeric_limits<uint64_t>::max(), id_limit = uint64_t{1} << 40;
constexpr uint32_t entry_pq_offset = 64;
constexpr uint32_t orig_id_offset = 0, degree_offset = 8, raw_offset = 16;
constexpr uint32_t neighbor_ids_offset = raw_offset + dims;
constexpr uint32_t neighbor_pq_offset = neighbor_ids_offset + 5 * max_degree;
static_assert(neighbor_pq_offset + max_degree * pq_bytes <= slot_bytes);
static_assert(packed_nodes * slot_bytes == page_bytes);

// BIGLAY01 and its inputs use the little-endian byte order on the supported hosts.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
template <typename T>
T
load(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

template <typename T>
void
store(uint8_t* p, T value) {
    std::memcpy(p, &value, sizeof value);
}

inline uint64_t
id40(const uint8_t* p) {
    return load<uint32_t>(p) | (uint64_t(p[4]) << 32);
}

inline void
put_id40(uint8_t* p, uint64_t id) {
    if (id >= id_limit)
        throw std::out_of_range("physical node ID exceeds 40 bits");
    store(p, uint32_t(id));
    p[4] = uint8_t(id >> 32);
}

struct Geometry {
    uint64_t rows = 0, pages = 0, entry = 0;
    uint32_t nodes_per_page = 0;

    uint64_t
    file_bytes() const {
        return (pages + 1) * page_bytes;
    }

    void
    validate() const {
        if ((nodes_per_page != 1 && nodes_per_page != packed_nodes) || !rows || rows > id_limit ||
            pages != 1 + (rows - 1) / nodes_per_page || entry >= rows)
            throw std::runtime_error("invalid BIGLAY01 geometry");
    }

    void
    encode(uint8_t* p) const {
        validate();
        std::memcpy(p, "BIGLAY01", 8);
        store(p + 8, rows);
        store(p + 16, pages);
        store(p + 24, entry);
        store(p + 32, dims);
        store(p + 36, max_degree);
        store(p + 40, pq_bytes);
        store(p + 44, nodes_per_page);
        store(p + 48, slot_bytes);
    }

    static Geometry
    decode(const uint8_t* p, uint64_t length) {
        if (length < page_bytes || std::memcmp(p, "BIGLAY01", 8) || load<uint32_t>(p + 32) != dims ||
            load<uint32_t>(p + 36) != max_degree || load<uint32_t>(p + 40) != pq_bytes ||
            load<uint32_t>(p + 48) != slot_bytes)
            throw std::runtime_error("invalid BIGLAY01 header");
        Geometry g{load<uint64_t>(p + 8), load<uint64_t>(p + 16), load<uint64_t>(p + 24), load<uint32_t>(p + 44)};
        g.validate();
        if (length != g.file_bytes())
            throw std::runtime_error("truncated or oversized BIGLAY01 graph");
        return g;
    }
};
}  // namespace biglay
