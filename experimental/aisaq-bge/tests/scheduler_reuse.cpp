#include <array>
#include <iostream>

#include "diskann/percentile_stats.h"
#include "exact_rerank.h"

unsigned
schedule_setup(const char* prefix, unsigned width);
extern "C" void
schedule_reset(int query_id, int measure);
void
compact_search(const float* query, size_t k, size_t limit, int64_t* ids, float* distances, diskann::QueryStats& stats,
               RerankOverlap* overlap);

struct Result {
    std::array<int64_t, 10> ids;
    std::array<float, 10> distances;
};

int
main(int argc, char** argv) try {
    if (argc != 4)
        return 2;
    if (setenv("ANN_LAYOUT_FILE", argv[1], 1) || setenv("ANN_LAYOUT_PIVOTS", argv[2], 1))
        throw std::runtime_error("could not set fixture paths");
    constexpr size_t depth = 96;
    constexpr unsigned tail = 2;
    ExactReranker rerank(argv[3], 0, 0, tail, 16);
    std::array<float, 1024> query;
    query.fill(47.5f);
    auto search = [&](unsigned width, bool prefetch) {
        Result result{};
        diskann::QueryStats graph{};
        RerankStats rr{};
        RerankOverlap overlap{rerank, rr, result.ids.data(), result.distances.data(), 2, width + 2, tail, .5};
        schedule_reset(0, 0);
        compact_search(query.data(), rerank.candidates.size(), depth, rerank.candidates.data(), rerank.estimates.data(),
                       graph, prefetch ? &overlap : nullptr);
        if (prefetch) {
            if (!rr.prefetch_issued || rr.total_peak > width + 2)
                throw std::runtime_error("fixture did not exercise bounded prefetch");
        } else {
            rerank.run(query.data(), result.ids.data(), result.distances.data(), rr);
        }
        return result;
    };
    schedule_setup("unused", 4);
    const auto expected = search(4, false);
    // A subsequent call on the same thread needs more ring slots, then a new graph window as well.
    for (unsigned width : {4U, 6U}) {
        if (width == 6)
            schedule_setup("unused", width);
        const auto result = search(width, true);
        if (std::memcmp(result.ids.data(), expected.ids.data(), sizeof(result.ids)) ||
            std::memcmp(result.distances.data(), expected.distances.data(), sizeof(result.distances)))
            throw std::runtime_error("worker reuse changed exact fixture results");
    }
    std::cout << "same-thread graph and rerank queue reuse passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
