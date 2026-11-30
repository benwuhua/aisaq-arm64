// Copyright (c) KIOXIA Corporation. All rights reserved.
// AiSAQ best-first traversal and full-inline record interpretation are MIT licensed.
#include <sys/mman.h>

#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <mutex>

#include "compact_format.h"
#include "direct_reads.h"
#include "diskann/aisaq.h"
#include "diskann/aisaq_pq_reader.h"
#include "diskann/pq_flash_aisaq_index.h"
#include "exact_rerank.h"
#include "hot_nodes.h"
#include "l2_neon.h"

namespace schedio {
constexpr size_t fields = 17, bins = 2002;
using Histogram = std::array<uint64_t, bins>;
struct QueryCounters {
    uint64_t values[fields]{};
    bool measure = false;
};
static QueryCounters&
query_counters() {
    static thread_local std::array<QueryCounters, 8> all{};
    return all.at(active_query_lane);
}
static thread_local Histogram* thread_histogram;
static std::mutex hist_lock;
static std::vector<std::unique_ptr<Histogram>> histograms;
static uint64_t
now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct Options {
    HotNodes hot;
    bool packed = false, rolling = false, profile = false;
    unsigned width;
    compact::Geometry graph;
    diskann::FixedChunkPQTable table;
    std::array<uint8_t, 64> entry_code{};
    unsigned block = 1;
    bool demand_pairs = false;
    std::vector<uint32_t> entries;
    std::vector<float> centers;
    int fd = -1;
    Options(const char* prefix, unsigned window) : width(window) {
        const char* schedule = std::getenv("ANN_SCHEDULE");
        if (!schedule || (strcmp(schedule, "batch") && strcmp(schedule, "rolling")))
            throw std::runtime_error("ANN_SCHEDULE must be batch or rolling");
        rolling = !strcmp(schedule, "rolling");
        profile = std::getenv("ANN_SCHED_PROFILE") && !strcmp(std::getenv("ANN_SCHED_PROFILE"), "1");
        if (profile && (rolling || width != 2))
            throw std::runtime_error("pair-gap profiling requires batch W=2");
        const char* layout = std::getenv("ANN_LAYOUT");
        packed = layout && *layout;
        const char* file = std::getenv(packed ? "ANN_LAYOUT_FILE" : "ANN_GRAPH_FILE");
        if (!file || (fd = open(file, O_RDONLY | O_DIRECT | O_CLOEXEC)) < 0)
            throw std::runtime_error("cannot open O_DIRECT graph");
        try {
            alignas(4096) uint8_t header[4096];
            struct stat st {};
            if (fstat(fd, &st) || pread(fd, header, 4096, 0) != 4096)
                throw std::runtime_error("invalid graph file");
            if (packed) {
                graph = compact::Geometry::decode(header, st.st_size);
                unsigned k = !strcmp(layout, "sq64")   ? 64
                             : !strcmp(layout, "fp56") ? 56
                             : !strcmp(layout, "fp48") ? 48
                                                       : 0;
                if (k != graph.width)
                    throw std::runtime_error("layout does not match header");
                std::memcpy(entry_code.data(), header + 64, k);
                auto pivots = std::getenv("ANN_LAYOUT_PIVOTS");
                if (!pivots && k != 64)
                    throw std::runtime_error("missing compact PQ pivots");
                auto name = pivots ? std::string(pivots) : std::string(prefix) + "_pq_pivots.bin";
                table.load_pq_centroid_bin(name.c_str(), k);
                if (table.get_total_dims() != 1024 || table.get_num_chunks() != k)
                    throw std::runtime_error("PQ table shape differs from compact graph");
            } else {
                graph = {64, compact::load<uint64_t>(header + 8), 0, compact::load<uint64_t>(header + 24)};
                graph.validate();
                if (graph.rows > UINT32_MAX || compact::load<uint64_t>(header + 16) != 1024 ||
                    compact::load<uint64_t>(header + 32) != 6276 || compact::load<uint64_t>(header + 40) ||
                    uint64_t(st.st_size) != 4096 + 8192 * graph.rows)
                    throw std::runtime_error("unexpected native BGE geometry");
            }
            const std::string size = std::getenv("ANN_BLOCK_PAGES") ? std::getenv("ANN_BLOCK_PAGES") : "1";
            if (size != "1" && size != "2" && size != "4")
                throw std::runtime_error("invalid read block");
            block = unsigned(std::stoul(size));
            const char* policy = std::getenv("ANN_BLOCK_POLICY");
            if (policy && std::string(policy) != "prefetch" && std::string(policy) != "demand")
                throw std::runtime_error("unknown block policy");
            demand_pairs = policy && std::string(policy) == "demand";
            if (demand_pairs && block != 2)
                throw std::runtime_error("demand pairs require a two-page window");
            if (block != 1 && (!packed || !rolling))
                throw std::runtime_error("block reads require compact rolling search");
            const char* entry_ids = std::getenv("ANN_ENTRY_IDS");
            const char* entry_centers = std::getenv("ANN_ENTRY_CENTERS");
            if (entry_ids || entry_centers) {
                if (!entry_ids || !entry_centers || !packed || graph.external_ids)
                    throw std::runtime_error("invalid entry table");
                std::ifstream ids(entry_ids, std::ios::binary), vectors(entry_centers, std::ios::binary);
                uint32_t a[2]{}, b[2]{};
                ids.read(reinterpret_cast<char*>(a), sizeof a);
                vectors.read(reinterpret_cast<char*>(b), sizeof b);
                if (!ids || !vectors || !a[0] || a[0] > 4096 || a[0] != b[0] || a[1] != 1 || b[1] != 1024)
                    throw std::runtime_error("invalid centroid shapes");
                entries.resize(a[0]);
                centers.resize(size_t(a[0]) * 1024);
                ids.read(reinterpret_cast<char*>(entries.data()), entries.size() * 4);
                vectors.read(reinterpret_cast<char*>(centers.data()), centers.size() * 4);
                if (!ids || !vectors || ids.peek() != EOF || vectors.peek() != EOF ||
                    !std::all_of(entries.begin(), entries.end(), [&](uint32_t id) { return graph.contains(id); }))
                    throw std::runtime_error("invalid centroid entries");
            }
            hot.load(fd, std::getenv("ANN_HOT_IDS"), packed ? &graph : nullptr);
        } catch (...) {
            close(fd);
            throw;
        }
    }
    ~Options() {
        close(fd);
    }
};
static std::unique_ptr<Options> options;

// Keep Knowhere's insertion order for equal PQ scores. visited has already removed duplicates.
struct Node {
    uint64_t id;
    float distance;
    bool expanded = false;
};
struct Frontier {
    std::vector<Node> nodes;
    size_t limit, cursor = 0;
    explicit Frontier(size_t l) : limit(l) {
        nodes.reserve(l + 1);
    }
    void
    insert(uint64_t id, float distance) {
        if (nodes.size() == limit && nodes.back().distance <= distance)
            return;
        auto it = std::upper_bound(nodes.begin(), nodes.end(), distance,
                                   [](float d, const Node& x) { return d < x.distance; });
        cursor = std::min(cursor, size_t(it - nodes.begin()));
        nodes.insert(it, {id, distance});
        if (nodes.size() > limit)
            nodes.pop_back();
    }
    bool
    next(uint64_t& id) {
        if (cursor == nodes.size())
            return false;
        auto& n = nodes[cursor];
        n.expanded = true;
        id = n.id;
        do {
            ++cursor;
        } while (cursor < nodes.size() && nodes[cursor].expanded);
        return true;
    }
    bool
    has_candidate() const {
        return cursor < nodes.size();
    }
};
enum class State { free, pending, following, ready };
class PageCache {
    static constexpr unsigned capacity = 16;
    std::array<uint64_t, capacity> keys;
    std::vector<uint8_t> bytes;
    unsigned next = 0;

 public:
    explicit PageCache(bool enabled) : bytes(enabled ? capacity * 4096 : 0) {
        reset();
    }
    void
    reset() {
        keys.fill(UINT64_MAX);
        next = 0;
    }
    bool
    take(uint64_t id, uint8_t* dst) {
        for (unsigned i = 0; i < capacity; ++i)
            if (keys[i] == id) {
                std::memcpy(dst, bytes.data() + 4096 * i, 4096);
                keys[i] = UINT64_MAX;
                return true;
            }
        return false;
    }
    void
    put(uint64_t id, const uint8_t* src) {
        for (auto key : keys)
            if (key == id)
                return;
        keys[next] = id;
        std::memcpy(bytes.data() + 4096 * next, src, 4096);
        next = (next + 1) % capacity;
    }
};
struct Slot {
    uint64_t id = 0, block_start = 0;
    unsigned pages = 0, leader = 0;
    const uint8_t* hit = nullptr;
    State state = State::free;
};
struct Worker {
    DirectReads io;
    PageCache cache;
    const unsigned bytes, block, capacity;
    const bool cooperative;
    std::vector<uint8_t> held;
    uint8_t*
    hold(unsigned slot) {
        return held.data() + 4096 * slot;
    }
    std::vector<Slot> slots;
    std::vector<unsigned> completions, selected;
    std::deque<unsigned> ready;
    tsl::robin_set<uint64_t> visited;
    std::vector<Node> ranked, prefetch_top;
    Worker(unsigned width, unsigned bytes, unsigned block, unsigned rerank_slots)
        : io(width + rerank_slots, bytes * block),
          cache(block > 1),
          bytes(bytes),
          block(block),
          capacity(width + rerank_slots),
          cooperative(active_read_queue != nullptr),
          held(block > 1 ? width * 4096 : 0),
          slots(width) {
        completions.reserve(capacity);
        selected.reserve(width);
    }
    bool
    fits(unsigned width, unsigned node_bytes, unsigned block_pages, unsigned rerank_slots) const {
        return slots.size() == width && bytes == node_bytes && block == block_pages &&
               capacity >= width + rerank_slots && cooperative == (active_read_queue != nullptr);
    }
};
static thread_local std::array<std::unique_ptr<Worker>, 8> workers;

static void
abort_query(std::unique_ptr<Worker>& worker, RerankOverlap* overlap) {
    worker.reset();  // The queue must retire its reads before their slots can be reused.
    if (overlap)
        overlap->worker.discard_prefetch();
}

template <typename Score>
static void
traverse(const float* lut, uint64_t entry, float entry_dist, size_t limit, size_t k, int64_t* ids, float* distances,
         diskann::QueryStats& stats, Score score, RerankOverlap* overlap = nullptr, const float* query = nullptr) {
    const auto& opt = *options;
    const unsigned bytes = opt.packed ? 4096 : 8192;
    const unsigned rerank_slots = overlap ? std::max(overlap->slots, overlap->tail_width) : 0;
    auto& worker = workers.at(active_query_lane);
    if (!worker || !worker->fits(opt.width, bytes, opt.block, rerank_slots))
        worker = std::make_unique<Worker>(opt.width, bytes, opt.block, rerank_slots);
    auto& w = *worker;
    auto& metric = query_counters().values;
    Frontier frontier(limit);
    frontier.insert(entry, entry_dist);
    w.ranked.clear();
    w.prefetch_top.clear();
    const auto by_distance = [](const Node& a, const Node& b) { return a.distance < b.distance; };
    const size_t gate = overlap ? size_t(std::ceil(overlap->alpha * limit)) : 0;
    w.cache.reset();
    w.visited.clear();
    w.visited.insert(entry);
    unsigned pending = 0;
    bool pair = false;
    uint64_t first = 0;
    auto fill = [&]() {
        unsigned chosen = 0, reads = 0;
        unsigned prefetch_reads = 0, graph_limit = opt.width;
        if (overlap) {
            auto& rerank = overlap->worker;
            auto& rr = overlap->stats;
            if (rr.prefetch_issued < k && (pending || !w.ready.empty() || frontier.has_candidate())) {
                const unsigned width = std::min(overlap->slots, overlap->total_limit - pending);
                for (const auto& candidate : w.prefetch_top) {
                    if (rerank.prefetch_pending() == width || rr.prefetch_issued == k)
                        break;
                    prefetch_reads += rerank.prefetch(w.io, opt.width, width, candidate.id, rr);
                }
            }
            // Shared mode loans a graph credit only while a rerank read holds it.
            graph_limit = std::min(graph_limit, overlap->total_limit - rerank.prefetch_pending());
        }
        w.selected.clear();
        if (opt.demand_pairs) {
            for (unsigned s = 0; s < opt.width; ++s) {
                if (w.slots[s].state != State::free)
                    continue;
                if (!frontier.next(w.slots[s].id))
                    break;
                w.selected.push_back(s);
            }
        }
        for (unsigned position = 0; position < (opt.demand_pairs ? w.selected.size() : opt.width); ++position) {
            if (overlap && pending + reads == graph_limit)
                break;
            unsigned s = opt.demand_pairs ? w.selected[position] : position;
            auto& slot = w.slots[s];
            if (slot.state != State::free)
                continue;
            if (!opt.demand_pairs && !frontier.next(slot.id))
                break;
            ++chosen;
            slot.hit = opt.hot.find(slot.id);
            if (slot.hit) {
                slot.state = State::ready;
                w.ready.push_back(s);
                ++stats.n_cache_hits;
            } else {
                slot.block_start = slot.id;
                slot.pages = 1;
                if (opt.block > 1) {
                    if (w.cache.take(slot.id, w.hold(s))) {
                        slot.hit = w.hold(s);
                        slot.state = State::ready;
                        w.ready.push_back(s);
                        ++metric[12];
                        continue;
                    }
                    const auto row = slot.id - opt.graph.first;
                    bool combine = true;
                    if (opt.demand_pairs) {
                        uint64_t partner = opt.graph.first + (row ^ 1);
                        combine = !opt.hot.find(partner) &&
                                  std::any_of(w.selected.begin(), w.selected.end(),
                                              [&](unsigned index) { return w.slots[index].id == partner; });
                    }
                    if (combine) {
                        slot.block_start = slot.id - row % opt.block;
                        slot.pages = std::min<uint64_t>(opt.block, opt.graph.first + opt.graph.rows - slot.block_start);
                    }
                    unsigned other = 0;
                    while (other < w.slots.size() &&
                           (w.slots[other].state != State::pending || slot.id < w.slots[other].block_start ||
                            slot.id - w.slots[other].block_start >= w.slots[other].pages))
                        ++other;
                    if (other < w.slots.size()) {
                        slot.state = State::following;
                        slot.leader = other;
                        ++metric[13];
                        continue;
                    }
                }
                uint64_t offset = opt.packed ? opt.graph.offset(slot.block_start) : 4096 + 8192 * slot.id;
                w.io.prepare(s, opt.fd, bytes * slot.pages, offset);
                metric[14] += uint64_t(bytes / 4096) * slot.pages;
                metric[15] += slot.pages - 1;
                if (bytes * slot.pages == 4096)
                    ++stats.n_4k;
                if (bytes * slot.pages == 8192)
                    ++stats.n_8k;
                if (bytes * slot.pages == 12288)
                    ++stats.n_12k;
                slot.state = State::pending;
                ++reads;
            }
        }
        unsigned calls = 0;
        if (reads || prefetch_reads) {
            uint64_t start = now_ns();
            calls = w.io.submit();
            stats.io_us += (now_ns() - start) / 1000.;
            if (prefetch_reads)
                overlap->stats.batches += calls;
        }
        if (reads) {
            metric[3] += calls;
            stats.n_hops += calls;
            pending += reads;
            metric[0] += reads;
            metric[2] = std::max<uint64_t>(metric[2], pending);
            if (reads == 2)
                ++metric[5];
            if (reads == 1)
                ++metric[9];
            if (reads > 2) {
                metric[6] += reads;
                ++metric[7];
            }
            stats.n_ios += reads;

            if (opt.profile) {
                pair = reads == 2;
                first = 0;
            }
        }
        if (overlap) {
            const auto total = pending + overlap->worker.prefetch_pending();
            if (total > overlap->total_limit)
                throw std::logic_error("mixed read credits exceeded");
            overlap->stats.total_peak = std::max(overlap->stats.total_peak, total);
        }
        return chosen;
    };
    auto harvest = [&](unsigned min_events) {
        const bool graph_pending = pending != 0;
        uint64_t start = now_ns();
        w.io.reap(min_events, w.completions);
        uint64_t observed = now_ns();
        stats.io_us += (observed - start) / 1000.;
        unsigned graph_completions = 0;
        for (unsigned s : w.completions) {
            if (overlap && w.io.is_rerank(s)) {
                overlap->worker.complete_prefetch(w.io, opt.width, s, query);
                continue;
            }
            ++graph_completions;
            if (w.slots[s].state != State::pending)
                throw std::logic_error("unexpected graph completion");
            if (pair) {
                if (!first)
                    first = observed;
                else {
                    uint64_t gap = observed - first;
                    if (query_counters().measure && thread_histogram) {
                        size_t bin = gap ? std::min<uint64_t>(bins - 1, 1 + gap / 500) : 0;
                        ++(*thread_histogram)[bin];
                    }
                    first = 0;
                }
            }
            auto& completed = w.slots[s];
            completed.state = State::ready;
            w.ready.push_back(s);
            if (opt.block > 1) {
                const auto* data = w.io.buffer(s);
                completed.hit = data + (completed.id - completed.block_start) * 4096;
                for (unsigned i = 0; i < completed.pages; ++i) {
                    auto id = completed.block_start + i;
                    if (id == completed.id)
                        continue;
                    auto sibling = std::find_if(w.slots.begin(), w.slots.end(), [&](const Slot& candidate) {
                        return candidate.state == State::following && candidate.leader == s && candidate.id == id;
                    });
                    const auto* page = data + 4096 * i;
                    if (sibling == w.slots.end()) {
                        w.cache.put(id, page);
                    } else {
                        unsigned n = unsigned(sibling - w.slots.begin());
                        std::memcpy(w.hold(n), page, 4096);
                        sibling->hit = w.hold(n);
                        sibling->state = State::ready;
                        w.ready.push_back(n);
                    }
                }
            }
            --pending;
            ++metric[1];
        }
        if (graph_completions || (graph_pending && w.completions.empty()))
            ++metric[4];
        metric[10] += graph_completions;
        metric[11] += graph_completions == 2;
    };
    auto expand = [&](unsigned s) {
        uint64_t start = now_ns();
        auto& slot = w.slots[s];
        if (slot.state != State::ready)
            throw std::logic_error("graph buffer consumed before completion");
        metric[8] += pending != 0;
        const uint8_t* node = slot.hit ? slot.hit : w.io.buffer(s);
        unsigned count = opt.packed ? opt.graph.check_record(node, slot.id) : compact::load<uint32_t>(node + 4096);
        if (count > opt.graph.max_degree)
            throw std::runtime_error("invalid degree");
        w.ranked.push_back({opt.packed ? opt.graph.external_id(node, slot.id) : slot.id, score(node)});
        if (overlap && w.ranked.size() >= gate && overlap->stats.prefetch_issued < k) {
            auto& top = w.prefetch_top;
            const auto keep = [&](const Node& candidate) {
                if (top.size() == k && !by_distance(candidate, top.back()))
                    return;
                top.insert(std::upper_bound(top.begin(), top.end(), candidate, by_distance), candidate);
                if (top.size() > k)
                    top.pop_back();
            };
            if (w.ranked.size() == gate)
                for (const auto& candidate : w.ranked) keep(candidate);
            else
                keep(w.ranked.back());
        }
        ++stats.n_cmps;
        ++metric[16];
        const auto* edges = node + (opt.packed ? 16 + opt.graph.vector_bytes() : 4100);
        const auto* codes = edges + opt.graph.max_degree * (opt.packed ? 5 : 4);
        float pq[44];
        if (count)
            diskann::pq_dist_lookup(codes, count, opt.graph.width, lut, pq);
        for (unsigned j = 0; j < count; ++j) {
            uint64_t id = opt.packed ? compact::id40(edges + 5 * j) : compact::load<uint32_t>(edges + 4 * j);
            if (!opt.graph.contains(id))
                throw std::runtime_error("edge outside graph");
            if (w.visited.insert(id).second)
                frontier.insert(id, pq[j]);
        }
        slot.state = State::free;
        stats.cpu_us += (now_ns() - start) / 1000.;
    };
    try {
        if (overlap) {
            overlap->worker.start_prefetch(overlap->stats);
            w.prefetch_top.reserve(k + 1);
        }
        if (opt.rolling) {
            for (;;) {
                fill();
                if (pending || (overlap && overlap->worker.prefetch_pending())) {
                    harvest(pending && w.ready.empty() ? 1 : 0);
                    // A rerank-only wakeup cannot advance the graph frontier.
                    while (pending && w.ready.empty()) harvest(1);
                }
                if (w.ready.empty())
                    break;
                unsigned slot = w.ready.front();
                w.ready.pop_front();
                expand(slot);
            }
        } else {
            while (unsigned chosen = fill()) {
                while (pending) harvest(opt.profile ? 1 : pending);
                if (w.ready.size() != chosen)
                    throw std::logic_error("incomplete graph batch");
                w.ready.clear();
                for (unsigned s = 0; s < chosen; ++s) expand(s);
            }
        }
        if (pending || metric[0] != metric[1])
            throw std::logic_error("incomplete graph search");
    } catch (...) {
        abort_query(worker, overlap);
        throw;
    }
    std::sort(w.ranked.begin(), w.ranked.end(), by_distance);
    const size_t n = std::min(k, w.ranked.size());
    for (size_t i = 0; i < n; ++i) {
        ids[i] = w.ranked[i].id;
        if (distances)
            distances[i] = w.ranked[i].distance;
    }
    std::fill(ids + n, ids + k, -1);
    if (distances)
        std::fill(distances + n, distances + k, std::numeric_limits<float>::infinity());
}
}  // namespace schedio

unsigned
schedule_setup(const char* prefix, unsigned width) {
    schedio::options = std::make_unique<schedio::Options>(prefix, width);
    return schedio::options->packed ? schedio::options->graph.width : 0;
}
void
compact_search(const float* query, size_t k, size_t limit, int64_t* ids, float* distances, diskann::QueryStats& stats,
               RerankOverlap* overlap) {
    const auto start = schedio::now_ns();
    auto& opt = *schedio::options;
    static thread_local std::array<std::vector<float>, 8> tables;
    auto& lut = tables.at(active_query_lane);
    lut.resize(256 * opt.graph.width);
    opt.table.populate_chunk_distances(query, lut.data());
    float best;
    diskann::pq_dist_lookup(opt.entry_code.data(), 1, opt.graph.width, lut.data(), &best);
    uint64_t entry = opt.graph.entry;
    if (!opt.entries.empty()) {
        float nearest = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < opt.entries.size(); ++i) {
            float distance = bge_l2::fp32(query, opt.centers.data() + 1024 * i);
            if (distance < nearest) {
                nearest = distance;
                entry = opt.entries[i];
            }
        }
    }
    schedio::traverse(
        lut.data(), entry, best, limit, k, ids, distances, stats,
        [&](const uint8_t* p) {
            if (opt.graph.width != 64)
                return bge_l2::fp16(query, p + 16);
            return bge_l2::sq8(query, p + 16, compact::load<float>(p + 8), compact::load<float>(p + 12));
        },
        overlap, query);
    stats.total_us = (schedio::now_ns() - start) / 1000.;
    if (overlap) {
        auto& worker = schedio::workers.at(active_query_lane);
        try {
            overlap->worker.run(query, overlap->ids, overlap->distances, overlap->stats, &worker->io, opt.width);
        } catch (...) {
            schedio::abort_query(worker, overlap);
            throw;
        }
    }
}

namespace diskann {
template <>
void
PQFlashAisaqIndex<float>::aisaq_cached_beam_search(const float* query, const uint64_t k, const uint64_t limit,
                                                   int64_t* ids, float* distances, const uint64_t width,
                                                   const bool reorder, QueryStats* stats,
                                                   const knowhere::feder::diskann::FederResultUniq& feder,
                                                   const knowhere::BitsetView bitset, const float,
                                                   const struct aisaq_search_config* config) {
    auto& opt = *schedio::options;
    if (opt.packed || width != opt.width || reorder || !bitset.empty() || feder || this->metric != Metric::L2 ||
        this->max_degree != 32 || this->n_chunks != 64 || this->max_node_len != 6276 ||
        _aisaq_inline_pq_vectors != 32 || _aisaq_rearranged_vectors || this->use_disk_index_pq ||
        !this->nhood_cache.empty() || this->count_visited_nodes || (config && config->pq_read_page_cache_size))
        throw std::runtime_error(
            "native benchmark requires unrearranged full-inline BGE with L2 and zero native PQ cache");
    auto start = schedio::now_ns();
    std::fill(ids, ids + k, -1);
    if (distances)
        std::fill(distances, distances + k, std::numeric_limits<float>::infinity());
    auto data = this->thread_data.pop();
    while (!data.scratch.sector_scratch) {
        this->thread_data.wait_for_push_notify();
        data = this->thread_data.pop();
    }
    auto release = [&]() {
        this->thread_data.push(data);
        this->thread_data.push_notify_all();
    };
    try {
        if (this->init_thread_data(data, query).has_value()) {
            auto& scratch = data.scratch;
            scratch.reset();
            auto lut = scratch.aligned_pqtable_dist_scratch;
            this->pq_table.populate_chunk_distances(scratch.aligned_query_float, lut);
            uint32_t entry;
            float best;
            get_entry_point_medoid(entry, best, lut, scratch.aligned_dist_scratch, scratch.aligned_query_float);
            QueryStats dummy{};
            schedio::traverse(lut, entry, best, limit, k, ids, distances, stats ? *stats : dummy,
                              [&](const uint8_t* p) {
                                  return this->dist_cmp(scratch.aligned_query_T, reinterpret_cast<const float*>(p),
                                                        size_t(this->aligned_dim));
                              });
        }
    } catch (...) {
        release();
        throw;
    }
    release();
    if (stats)
        stats->total_us = (schedio::now_ns() - start) / 1000.;
}
}  // namespace diskann

extern "C" void
schedule_reset(int, int measure) {
    using namespace schedio;
    query_counters() = {};
    query_counters().measure = measure != 0;
    if (measure && options->profile && !thread_histogram) {
        std::lock_guard<std::mutex> guard(hist_lock);
        histograms.push_back(std::make_unique<Histogram>());
        thread_histogram = histograms.back().get();
    }
}
extern "C" void
schedule_collect(double* values, size_t n) {
    for (size_t i = 0; i < n; ++i) values[i] = i < schedio::fields ? schedio::query_counters().values[i] : 0;
}
extern "C" void
schedule_dump(const char* prefix) {
    using namespace schedio;
    if (!options->profile)
        return;
    auto path = std::string(prefix) + ".pairs.csv";
    std::ofstream out(path);
    out << "lo_ns,hi_ns,count\n";
    for (size_t i = 0; i < bins; ++i) {
        uint64_t count = 0;
        for (auto& hist : histograms) count += (*hist)[i];
        if (count)
            out << (i == 1 ? 1L
                    : i    ? long(i - 1) * 500
                           : 0L)
                << ','
                << (i == bins - 1 ? -1L
                    : i           ? long(i) * 500
                                  : 1L)
                << ',' << count << '\n';
    }
    out.close();
    if (!out)
        throw std::runtime_error("could not write pair-gap histogram");
}
