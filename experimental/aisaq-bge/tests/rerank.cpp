#include "exact_rerank.h"
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static void check_shared_tail(const char* pool, const float* query, unsigned width, bool extra) {
    constexpr unsigned first_slot = 2;
    ExactReranker rr(pool, 0, 0, width, 3);
    rr.candidates = {5, 4, 1};
    DirectReads queue(first_slot + std::max(width, 2U), 4096);
    RerankStats stats;
    rr.start_prefetch(stats);
    require(rr.prefetch(queue, first_slot, 2, 5, stats), "could not stage useful prefetch");
    if (extra)
        require(rr.prefetch(queue, first_slot, 2, 9, stats), "could not stage discarded prefetch");
    queue.submit();

    int64_t ids[10];
    float d[10];
    rr.run(query, ids, d, stats, &queue, first_slot);
    require(stats.prefetch_inflight == 1 && !stats.prefetch_ready, "incorrect in-flight coverage");
    require(stats.reads == 3 + unsigned(extra) && !rr.prefetch_pending(), "incorrect shared rerank reads");
    require(stats.peak == std::max(width, 2U), "tail did not use spare credits or inherited depth was lost");
    const int64_t expected[] = {1, 4, 5};
    for (unsigned i = 0; i < 3; ++i)
        require(ids[i] == expected[i] && d[i] == 1024.f * ids[i] * ids[i], "shared rerank changed an exact result");
    for (unsigned i = 3; i < 10; ++i)
        require(ids[i] == -1 && d[i] == std::numeric_limits<float>::infinity(), "shared rerank leaked stale results");
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    alignas(64) std::array<float, 1024> query{}, row{};
    std::array<float16_t, 1024> half{};
    std::array<uint8_t, 1024> codes{};
    double expected = 0, expected_half = 0, expected_sq = 0;
    for (unsigned i = 0; i < 1024; ++i) {
        query[i] = std::sin(i * .013);
        row[i] = std::cos(i * .007);
        half[i] = row[i];
        codes[i] = uint8_t(i);
        expected += std::pow(double(query[i]) - row[i], 2);
        expected_half += std::pow(double(query[i]) - float(half[i]), 2);
        expected_sq += std::pow(double(query[i]) - std::fma(float(codes[i]), .013f, -1.2f), 2);
    }
    require(
        std::abs(bge_l2::sq8(query.data(), codes.data(), -1.2f, .013f) - expected_sq) < expected_sq * 3e-6,
        "SQ8 L2 differs from scalar");
    require(std::abs(bge_l2::fp16(query.data(), half.data()) - expected_half) < expected_half * 3e-6,
            "FP16 L2 differs from scalar");
    require(std::abs(bge_l2::fp32(query.data(), row.data()) - expected) < expected * 3e-6,
            "FP32 L2 differs from scalar");
    std::fill(query.begin(), query.end(), 0);
    for (size_t cap : {1, 3, 5, 16}) {
        ExactReranker rr(argv[1], 0, 0, 4, cap);
        for (size_t n :
             {std::min(cap, size_t(13)), std::min(cap, size_t(2)), size_t(0), cap > 1 ? size_t(1) : cap}) {
            std::fill(rr.candidates.begin(), rr.candidates.end(), -1);
            for (size_t i = 0; i < n; ++i) rr.candidates[i] = 12 - i;
            int64_t ids[10];
            float d[10];
            std::fill_n(ids, 10, 12345);
            std::fill_n(d, 10, -7.f);
            RerankStats stats;
            rr.run(query.data(), ids, d, stats);
            require(stats.reads == n && stats.peak <= 4, "rerank submitted invalid reads");
            for (size_t i = 0; i < 10; ++i) {
                if (i < n) {
                    int64_t id = 13 - n + i;
                    require(ids[i] == id && d[i] == 1024.f * id * id, "incorrect valid candidate");
                } else
                    require(ids[i] == -1 && d[i] == std::numeric_limits<float>::infinity(), "stale candidate leaked");
            }
        }
    }
    // Keep one useful read pending, then submit two misses before harvesting it.
    check_shared_tail(argv[1], query.data(), 3, false);
    // A speculative slot can extend past a one-credit tail and still needs draining.
    check_shared_tail(argv[1], query.data(), 1, true);
    std::cout << "distance kernels and successive short, empty and full candidate lists passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
