#include "biglay_format.h"
#include "direct_reads.h"
#include "tsl/robin_set.h"
#include "window.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <fcntl.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using biglay::dims;
using biglay::empty_id;
using biglay::load;
using biglay::page_bytes;
using biglay::pq_bytes;
using biglay::slot_bytes;
constexpr unsigned centers = 256, rank_size = 10, max_width = 4;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string graph, pivots, query, hot, output;
    uint32_t offset, count, depth;
    unsigned threads, width, page_slots;
    bool matched_hot, free_scores;
};

Options
parse(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc || !argv[i + 1][0] || !args.emplace(argv[i], argv[i + 1]).second)
            throw std::invalid_argument(std::string("missing or repeated value for ") + argv[i]);
    }
    auto take = [&](const char* flag, bool required = true) {
        auto value = args.find(flag);
        if (value == args.end()) {
            if (!required)
                return std::string{};
            throw std::invalid_argument(std::string("missing ") + flag);
        }
        auto result = std::move(value->second);
        args.erase(value);
        return result;
    };
    auto number = [&](const char* flag, uint32_t min, uint32_t max = UINT32_MAX) {
        const auto value = take(flag);
        uint32_t parsed = 0;
        const auto end = value.data() + value.size();
        const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
        if (ec != std::errc{} || ptr != end || parsed < min || parsed > max)
            throw std::invalid_argument(std::string("invalid value for ") + flag);
        return parsed;
    };
    Options opt{};
    opt.graph = take("--graph");
    opt.pivots = take("--pivots");
    opt.query = take("--query");
    opt.hot = take("--hot-pages", false);
    opt.output = take("--out");
    opt.offset = number("--offset", 0);
    opt.count = number("--count", 1);
    opt.depth = number("--depth", rank_size);
    opt.threads = number("--threads", 1, 256);
    opt.width = number("--width", 1, max_width);
    const auto mode = take("--mode");
    if (!args.empty())
        throw std::invalid_argument("unknown argument " + args.begin()->first);
    if (mode != "b0" && mode != "b1" && mode != "b1-equal" && mode != "b2" && mode != "b3")
        throw std::invalid_argument("--mode must be b0, b1, b1-equal, b2, or b3");
    opt.page_slots = mode == "b0" ? 1 : biglay::packed_nodes;
    opt.matched_hot = mode == "b1-equal";
    opt.free_scores = mode == "b3";
    if (opt.hot.empty() && (opt.width != 1 || opt.matched_hot))
        throw std::invalid_argument("--hot-pages is required except for W=1 smoke runs");
    return opt;
}

template <typename T>
std::ifstream
open_matrix(const std::string& path, size_t count, uint32_t columns, uint32_t offset = 0, uint32_t expected_rows = 0) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    std::array<uint32_t, 2> header{};
    file.seekg(0);
    file.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    const auto [rows, dims] = header;
    const uint64_t disk_bytes = sizeof(header) + uint64_t(rows) * columns * sizeof(T);
    if (!file || bytes < 0 || uint64_t(bytes) != disk_bytes || dims != columns ||
        (expected_rows && rows != expected_rows) || offset > rows || count > uint64_t(rows - offset) * dims)
        throw std::runtime_error("invalid matrix shape or requested range: " + path);
    file.seekg(sizeof(header) + uint64_t(offset) * columns * sizeof(T));
    return file;
}

template <typename T>
void
read_matrix(const std::string& path, T* dest, size_t count, uint32_t columns, uint32_t expected_rows) {
    auto file = open_matrix<T>(path, count, columns, 0, expected_rows);
    if (!file.read(reinterpret_cast<char*>(dest), count * sizeof(T)))
        throw std::runtime_error("short matrix read: " + path);
}

class Pivots {
    std::array<float, dims * centers> vectors_{};
    std::array<float, dims> centroid_{};
    std::array<uint32_t, dims> permutation_{};

 public:
    using Lookup = std::array<std::array<float, centers>, pq_bytes>;

    explicit Pivots(const std::string& path) {
        read_matrix(path, vectors_.data(), vectors_.size(), dims, centers);
        read_matrix(path + "_centroid.bin", centroid_.data(), dims, 1, dims);
        read_matrix(path + "_rearrangement_perm.bin", permutation_.data(), dims, 1, dims);
        std::array<uint32_t, pq_bytes + 1> offsets{};
        read_matrix(path + "_chunk_offsets.bin", offsets.data(), offsets.size(), 1, offsets.size());
        std::array<bool, dims> seen{};
        for (auto dim : permutation_) {
            if (dim >= dims || seen[dim])
                throw std::runtime_error("invalid PQ permutation");
            seen[dim] = true;
        }
        for (unsigned i = 0; i < offsets.size(); ++i)
            if (offsets[i] != i * (dims / pq_bytes))
                throw std::runtime_error("invalid M=16 PQ chunk widths");
        auto finite = [](float x) { return std::isfinite(x); };
        if (!std::all_of(vectors_.begin(), vectors_.end(), finite) ||
            !std::all_of(centroid_.begin(), centroid_.end(), finite))
            throw std::runtime_error("nonfinite PQ pivots or centroid");
    }

    void
    prepare(const uint8_t* query, Lookup& lookup) const {
        constexpr unsigned subdim = dims / pq_bytes;
        std::array<float, dims> shifted{};
        for (unsigned d = 0; d < dims; ++d) {
            const auto original = permutation_[d];
            shifted[d] = query[original] - centroid_[original];
        }
        for (unsigned chunk = 0; chunk < pq_bytes; ++chunk) {
            for (unsigned center = 0; center < centers; ++center) {
                float sum = 0;
                for (unsigned d = chunk * subdim; d < (chunk + 1) * subdim; ++d) {
                    const float diff = shifted[d] - vectors_[center * dims + d];
                    sum += diff * diff;
                }
                lookup[chunk][center] = sum;
            }
        }
    }

    static float
    distance(const Lookup& lookup, const uint8_t* code) {
        float result = 0;
        for (unsigned i = 0; i < pq_bytes; ++i) result += lookup[i][code[i]];
        return result;
    }
};

class Graph {
    int fd_;

 public:
    biglay::Geometry layout;
    std::array<uint8_t, pq_bytes> entry_code{};

    Graph(const std::string& path, unsigned slots) : fd_(open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)) {
        if (fd_ < 0)
            throw std::runtime_error("cannot open O_DIRECT graph: " + path + ": " + std::strerror(errno));
        try {
            struct stat st {};
            if (fstat(fd_, &st) || !S_ISREG(st.st_mode))
                throw std::runtime_error("invalid graph file: " + path);
            alignas(page_bytes) std::array<uint8_t, page_bytes> header;
            read(0, header.data());
            layout = biglay::Geometry::decode(header.data(), st.st_size);
            if (layout.nodes_per_page != slots || layout.rows < rank_size)
                throw std::runtime_error("BIGLAY01 graph does not support selected mode or Top-10: " + path);
            std::copy_n(header.data() + biglay::entry_pq_offset, pq_bytes, entry_code.begin());
        } catch (...) {
            close(fd_);
            throw;
        }
    }

    Graph(const Graph&) = delete;
    Graph&
    operator=(const Graph&) = delete;
    ~Graph() {
        close(fd_);
    }
    int
    fd() const {
        return fd_;
    }
    static uint64_t
    offset(uint64_t page) {
        return (page + 1) * page_bytes;
    }
    uint64_t
    page_of(uint64_t id) const {
        return id / layout.nodes_per_page;
    }
    unsigned
    slot_of(uint64_t id) const {
        return id % layout.nodes_per_page;
    }
    unsigned
    populated(uint64_t page) const {
        return std::min<uint64_t>(layout.nodes_per_page, layout.rows - page * layout.nodes_per_page);
    }

    void
    read(uint64_t byte_offset, uint8_t* buf) const {
        ssize_t n;
        do {
            n = pread(fd_, buf, page_bytes, byte_offset);
        } while (n < 0 && errno == EINTR);
        if (n != page_bytes)
            throw std::runtime_error("failed or short graph preload at " + std::to_string(byte_offset));
    }

    uint64_t
    original_id(const uint8_t* node) const {
        const auto id = load<uint64_t>(node + biglay::orig_id_offset);
        if (id >= layout.rows)
            throw std::runtime_error("invalid original node ID in BIGLAY01");
        return id;
    }
};

[[nodiscard]] size_t
hash_index(uint64_t id, unsigned bits) {
    return (id * UINT64_C(11400714819323198485)) >> (64 - bits);
}

class HotCache {
    static constexpr unsigned index_bits = 13;
    static constexpr unsigned table_slots = 1u << index_bits;
    static constexpr unsigned limit = 16 * 1024 * 1024;
    static constexpr unsigned table_bytes = table_slots * sizeof(uint64_t);
    static constexpr unsigned max_pages = (limit - table_bytes) / page_bytes;
    static_assert(max_pages == biglay::hot_pages_limit);
    using Index = std::array<uint64_t, table_slots>;
    std::unique_ptr<Index> index_;
    std::unique_ptr<void, decltype(&std::free)> data_{nullptr, &std::free};
    unsigned pages_ = 0, nodes_ = 0;

    uint8_t*
    data_page(unsigned i) const {
        return static_cast<uint8_t*>(data_.get()) + i * page_bytes;
    }

    size_t
    probe(uint64_t page) const {
        auto index = hash_index(page, index_bits);
        while (const auto key = (*index_)[index]) {
            if ((key >> 16) == page)
                break;
            index = (index + 1) % table_slots;
        }
        return index;
    }

 public:
    HotCache(const Graph& graph, const std::string& path, bool matched_hot) {
        if (path.empty())
            return;
        std::ifstream manifest(path, std::ios::binary | std::ios::ate);
        const auto bytes = manifest.tellg();
        constexpr size_t manifest_record_bytes = 2 * sizeof(uint64_t);
        if (bytes < 0 || uint64_t(bytes) % manifest_record_bytes || uint64_t(bytes) > manifest_record_bytes * max_pages)
            throw std::runtime_error("invalid hot-page manifest size: " + path);
        manifest.seekg(0);
        void* buf = nullptr;
        if (posix_memalign(&buf, page_bytes, max_pages * page_bytes))
            throw std::bad_alloc();
        data_.reset(buf);
        index_ = std::make_unique<Index>();
        const auto count = uint64_t(bytes) / manifest_record_bytes;
        for (size_t n = 0; n < count; ++n) {
            std::array<uint64_t, 2> row{};
            if (!manifest.read(reinterpret_cast<char*>(row.data()), sizeof(row)))
                throw std::runtime_error("short hot-page manifest read: " + path);
            const auto [page, mask] = row;
            if (page >= graph.layout.pages)
                throw std::runtime_error("hot page outside graph");
            const unsigned populated = graph.populated(page);
            const unsigned full_mask = (1u << populated) - 1;
            const auto index = probe(page);
            if (!mask || (mask & ~uint64_t(full_mask)) || (!matched_hot && mask != full_mask) || (*index_)[index])
                throw std::runtime_error("invalid mask or duplicate hot page");
            auto* data = data_page(pages_);
            graph.read(graph.offset(page), data);
            for (unsigned i = 0; i < populated; ++i) {
                auto* node = data + i * slot_bytes;
                if (mask & (1u << i)) {
                    graph.original_id(node);
                    ++nodes_;
                } else {
                    std::memset(node, 0, slot_bytes);
                }
            }
            (*index_)[index] = (page << 16) | (mask << 12) | (++pages_);
        }
    }

    const uint8_t*
    find(uint64_t page, unsigned slot) const {
        if (!index_)
            return nullptr;
        const auto key = (*index_)[probe(page)];
        if (!(key & (1u << (12 + slot))))
            return nullptr;
        return data_page((key & 0xfff) - 1) + slot * slot_bytes;
    }

    unsigned
    pages() const {
        return pages_;
    }
    unsigned
    nodes() const {
        return nodes_;
    }
    unsigned
    allocated_bytes() const {
        return index_ ? limit : 0;
    }
};

uint32_t
exact_distance(const uint8_t* query, const uint8_t* vec) {
#if defined(__aarch64__)
    int32x4_t low = vdupq_n_s32(0), high = low;
    for (unsigned i = 0; i < dims; i += 16) {
        const auto a = vld1q_u8(query + i);
        const auto b = vld1q_u8(vec + i);
        const auto lower = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a), vget_low_u8(b)));
        const auto upper = vreinterpretq_s16_u16(vsubl_high_u8(a, b));
        low = vmlal_s16(low, vget_low_s16(lower), vget_low_s16(lower));
        low = vmlal_high_s16(low, lower, lower);
        high = vmlal_s16(high, vget_low_s16(upper), vget_low_s16(upper));
        high = vmlal_high_s16(high, upper, upper);
    }
    return vaddvq_s32(vaddq_s32(low, high));
#else
    uint32_t score = 0;
    for (unsigned i = 0; i < dims; ++i) {
        const int diff = int(query[i]) - vec[i];
        score += diff * diff;
    }
    return score;
#endif
}

class Frontier {
    struct Node {
        uint64_t id;
        float score;
        bool selected = false;
    };
    std::vector<Node> nodes_;
    size_t limit_, cursor_ = 0;

 public:
    explicit Frontier(size_t limit) : limit_(limit) {
        nodes_.reserve(limit_ + 1);
    }
    void
    clear() {
        nodes_.clear();
        cursor_ = 0;
    }
    void
    add(uint64_t id, float score) {
        if (nodes_.size() == limit_ && nodes_.back().score <= score)
            return;
        // Neighbor visitation order breaks PQ ties across original and remapped layouts.
        auto position =
            std::upper_bound(nodes_.begin(), nodes_.end(), score, [](float x, const Node& y) { return x < y.score; });
        cursor_ = std::min(cursor_, size_t(position - nodes_.begin()));
        nodes_.insert(position, {id, score});
        if (nodes_.size() > limit_)
            nodes_.pop_back();
    }
    bool
    next(uint64_t& id) {
        if (cursor_ == nodes_.size())
            return false;
        auto& node = nodes_[cursor_];
        id = node.id;
        node.selected = true;
        do {
            ++cursor_;
        } while (cursor_ < nodes_.size() && nodes_[cursor_].selected);
        return true;
    }
};

class MicroCache {
    static constexpr unsigned set_bits = 4, ways = 4, sets = 1u << set_bits;
    std::array<std::array<uint64_t, ways>, sets> ids_{};
    std::array<unsigned, sets> next_{};
    alignas(16) std::array<std::array<uint8_t, slot_bytes>, sets * ways> records_{};

 public:
    void
    clear() {
        for (auto& set : ids_) set.fill(empty_id);
        next_.fill(0);
    }
    bool
    take(uint64_t id, uint8_t* dest) {
        const auto set = hash_index(id, set_bits);
        for (unsigned w = 0; w < ways; ++w) {
            if (ids_[set][w] == id) {
                std::memcpy(dest, records_[set * ways + w].data(), slot_bytes);
                ids_[set][w] = empty_id;
                return true;
            }
        }
        return false;
    }
    void
    put(uint64_t id, const uint8_t* source) {
        const auto set = hash_index(id, set_bits);
        auto& keys = ids_[set];
        if (std::find(keys.begin(), keys.end(), id) != keys.end())
            return;
        auto free = std::find(keys.begin(), keys.end(), empty_id);
        unsigned way = next_[set];
        if (free != keys.end()) {
            way = free - keys.begin();
        } else {
            next_[set] = (way + 1) % ways;
        }
        keys[way] = id;
        std::memcpy(records_[set * ways + way].data(), source, slot_bytes);
    }
};

struct Stats {
    uint64_t latency_ns = 0, expansions = 0, reads = 0, static_hits = 0, micro_hits = 0, joined_hits = 0;
    uint64_t co_opportunities = 0, free_scores = 0, submit_calls = 0;
    unsigned peak_inflight = 0;
};

using Neighbor = std::pair<uint32_t, uint64_t>;
struct Result {
    Stats stats;
    std::array<Neighbor, rank_size> top{};
};

enum class State { free, pending, following, ready };
struct Slot {
    State state = State::free;
    unsigned leader = 0;
    uint64_t id = 0, page = 0;
    const uint8_t* node = nullptr;
    alignas(16) std::array<uint8_t, slot_bytes> held{};
};

class Worker {
    const Options& opt_;
    const Graph& graph_;
    const HotCache& hot_;
    const Pivots& pivots_;
    DirectReads io_;
    std::unique_ptr<MicroCache> micro_;
    Frontier frontier_;
    tsl::robin_set<uint64_t> visited_, evaluated_;
    Pivots::Lookup lookup_{};
    std::array<Slot, max_width> slots_{};
    std::deque<unsigned> ready_;
    std::vector<unsigned> completions_;
    unsigned pending_ = 0;

    void
    evaluate(const uint8_t* query, uint64_t id, const uint8_t* node, bool sibling, Result& result) {
        if (opt_.free_scores && !evaluated_.insert(id).second)
            return;
        const Neighbor score{exact_distance(query, node + biglay::raw_offset), graph_.original_id(node)};
        auto& top = result.top;
        auto position = std::lower_bound(top.begin(), top.end(), score);
        if (position != top.end()) {
            std::move_backward(position, top.end() - 1, top.end());
            *position = score;
        }
        result.stats.free_scores += sibling;
    }

    void
    fill(Stats& stats) {
        unsigned staged = 0;
        for (unsigned s = 0; s < opt_.width; ++s) {
            auto& slot = slots_[s];
            if (slot.state != State::free)
                continue;
            if (!frontier_.next(slot.id))
                break;
            slot.page = graph_.page_of(slot.id);
            slot.node = hot_.find(slot.page, graph_.slot_of(slot.id));
            if (slot.node) {
                ++stats.static_hits;
            } else if (micro_ && micro_->take(slot.id, slot.held.data())) {
                slot.node = slot.held.data();
                ++stats.micro_hits;
            }
            if (slot.node) {
                slot.state = State::ready;
                ready_.push_back(s);
                continue;
            }
            auto end = slots_.begin() + opt_.width;
            auto leader = std::find_if(slots_.begin(), end, [&](const Slot& other) {
                return other.state == State::pending && other.page == slot.page;
            });
            if (leader != end) {
                slot.state = State::following;
                slot.leader = leader - slots_.begin();
                ++stats.joined_hits;
                continue;
            }
            slot.state = State::pending;
            io_.prepare(s, graph_.fd(), page_bytes, graph_.offset(slot.page));
            ++staged;
        }
        if (staged) {
            stats.submit_calls += io_.submit();
            pending_ += staged;
            stats.reads += staged;
            stats.peak_inflight = std::max(stats.peak_inflight, pending_);
        }
    }

    void
    harvest(const uint8_t* query, Result& result) {
        io_.reap(ready_.empty() ? 1 : 0, completions_);
        for (unsigned s : completions_) {
            auto& primary = slots_[s];
            if (primary.state != State::pending)
                throw std::logic_error("unexpected BIGANN page completion");
            --pending_;
            const auto* page = io_.buffer(s);
            primary.node = page + graph_.slot_of(primary.id) * slot_bytes;
            primary.state = State::ready;
            ready_.push_back(s);
            if (!micro_)
                continue;
            const auto populated = graph_.populated(primary.page);
            result.stats.co_opportunities += populated - 1;
            for (unsigned i = 0; i < populated; ++i) {
                const uint64_t id = primary.page * graph_.layout.nodes_per_page + i;
                if (id == primary.id)
                    continue;
                const auto* node = page + i * slot_bytes;
                if (opt_.free_scores)
                    evaluate(query, id, node, true, result);
                auto end = slots_.begin() + opt_.width;
                auto follower = std::find_if(slots_.begin(), end, [&](const Slot& other) {
                    return other.state == State::following && other.leader == s && other.id == id;
                });
                if (follower == end) {
                    micro_->put(id, node);
                } else {
                    // The follower can outlive the primary ring buffer.
                    std::memcpy(follower->held.data(), node, slot_bytes);
                    follower->node = follower->held.data();
                    follower->state = State::ready;
                    ready_.push_back(follower - slots_.begin());
                }
            }
        }
    }

    void
    expand(const uint8_t* query, unsigned s, Result& result) {
        auto& slot = slots_[s];
        const auto* node = slot.node;
        const auto degree = load<uint16_t>(node + biglay::degree_offset);
        if (degree > biglay::max_degree)
            throw std::runtime_error("invalid neighbor degree in BIGLAY01");
        evaluate(query, slot.id, node, false, result);
        for (unsigned i = 0; i < degree; ++i) {
            const uint64_t next = biglay::id40(node + biglay::neighbor_ids_offset + 5 * i);
            if (next >= graph_.layout.rows)
                throw std::runtime_error("neighbor outside BIGLAY01 graph");
            if (visited_.insert(next).second)
                frontier_.add(next, Pivots::distance(lookup_, node + biglay::neighbor_pq_offset + pq_bytes * i));
        }
        ++result.stats.expansions;
        slot.state = State::free;
    }

 public:
    Worker(const Options& opt, const Graph& graph, const HotCache& hot, const Pivots& pivots)
        : opt_(opt),
          graph_(graph),
          hot_(hot),
          pivots_(pivots),
          io_(opt.width, page_bytes, true),
          micro_(graph.layout.nodes_per_page > 1 ? std::make_unique<MicroCache>() : nullptr),
          frontier_(opt.depth) {
        completions_.reserve(opt.width);
    }

    void
    search(const uint8_t* query, Result& result) {
        const auto started = Clock::now();
        if (micro_)
            micro_->clear();
        frontier_.clear();
        visited_.clear();
        evaluated_.clear();
        result.top.fill({UINT32_MAX, empty_id});
        pivots_.prepare(query, lookup_);
        visited_.insert(graph_.layout.entry);
        frontier_.add(graph_.layout.entry, Pivots::distance(lookup_, graph_.entry_code.data()));
        for (;;) {
            fill(result.stats);
            if (pending_)
                harvest(query, result);
            if (ready_.empty())
                break;
            const auto s = ready_.front();
            ready_.pop_front();
            expand(query, s, result);
        }
        if (result.top.back().second == empty_id)
            throw std::runtime_error("graph search returned fewer than ten distinct nodes");
        result.stats.latency_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
    }
};

uint64_t
process_read_bytes() {
    std::ifstream file("/proc/self/io");
    std::string field;
    uint64_t value;
    while (file >> field >> value)
        if (field == "read_bytes:")
            return value;
    throw std::runtime_error("cannot read process read_bytes from /proc/self/io");
}

void
save(const Options& opt, const std::vector<Result>& results, uint64_t proc_first, uint64_t proc_last) {
    std::ofstream ids(opt.output + ".ids.u64", std::ios::binary);
    std::ofstream distances(opt.output + ".distances.u32", std::ios::binary);
    std::ofstream stats(opt.output + ".rows.csv");
    std::ofstream proc(opt.output + ".proc");
    stats << "query,latency_us,expansions,reads,static_hits,micro_hits,joined_hits,co_opportunities,"
             "co_reused,free_scores,submit_calls,peak_inflight\n"
          << std::fixed << std::setprecision(3);
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        for (const auto& [distance, id] : result.top) {
            ids.write(reinterpret_cast<const char*>(&id), sizeof(id));
            distances.write(reinterpret_cast<const char*>(&distance), sizeof(distance));
        }
        const auto& row = result.stats;
        stats << uint64_t(opt.offset) + i << ',' << row.latency_ns / 1000.0 << ',' << row.expansions << ',' << row.reads
              << ',' << row.static_hits << ',' << row.micro_hits << ',' << row.joined_hits << ','
              << row.co_opportunities << ',' << row.micro_hits + row.joined_hits << ',' << row.free_scores << ','
              << row.submit_calls << ',' << row.peak_inflight << '\n';
    }
    proc << proc_first << '\n' << proc_last << '\n';
    ids.close();
    distances.close();
    stats.close();
    proc.close();
    if (!ids || !distances || !stats || !proc)
        throw std::runtime_error("cannot write results to " + opt.output);
}

void
run(const Options& opt) {
    const auto* backend = std::getenv("ANN_IO_BACKEND");
    const auto* sqpoll = std::getenv("ANN_SQPOLL");
    if ((backend && std::strcmp(backend, "uring")) || (sqpoll && std::strcmp(sqpoll, "0")) ||
        setenv("ANN_IO_BACKEND", "uring", 0))
        throw std::runtime_error("BIGANN requires io_uring with SQPOLL=0");
    const auto* window = std::getenv("ANN_WINDOW");
    if (window && !*window)
        throw std::invalid_argument("ANN_WINDOW must name a counter file");
    const Graph graph(opt.graph, opt.page_slots);
    if (opt.depth > graph.layout.rows)
        throw std::invalid_argument("--depth exceeds the node count");
    const Pivots pivots(opt.pivots);
    const auto query_bytes = size_t(opt.count) * dims;
    auto query_file = open_matrix<uint8_t>(opt.query, query_bytes, dims, opt.offset);
    std::vector<uint8_t> queries(query_bytes);
    if (!query_file.read(reinterpret_cast<char*>(queries.data()), queries.size()))
        throw std::runtime_error("short query read: " + opt.query);
    query_file.close();
    const HotCache hot(graph, opt.hot, opt.matched_hot);
    std::vector<Result> results(opt.count);
    std::vector<std::exception_ptr> errors(opt.threads);
    std::atomic<bool> failed{false};
    Clock::time_point started, stopped;
    uint64_t proc_first = 0, proc_last = 0;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(opt.threads)
    {
        const auto thread = omp_get_thread_num();
        const auto abort = [&] {
            errors[thread] = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        };
        std::unique_ptr<Worker> worker;
        try {
            if (unsigned(omp_get_num_threads()) != opt.threads)
                throw std::runtime_error("OpenMP team size mismatch");
            worker = std::make_unique<Worker>(opt, graph, hot, pivots);
        } catch (...) {
            abort();
        }
#pragma omp barrier
#pragma omp master
        {
            if (!failed.load(std::memory_order_relaxed)) {
                try {
                    proc_first = process_read_bytes();
                    if (window)
                        capture_window();
                    started = Clock::now();
                } catch (...) {
                    abort();
                }
            }
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (uint32_t i = 0; i < opt.count; ++i) {
            if (failed.load(std::memory_order_relaxed))
                continue;
            try {
                worker->search(queries.data() + uint64_t(i) * dims, results[i]);
            } catch (...) {
                abort();
            }
        }
#pragma omp master
        {
            if (!failed.load(std::memory_order_relaxed)) {
                try {
                    stopped = Clock::now();
                    if (window)
                        capture_window();
                    proc_last = process_read_bytes();
                } catch (...) {
                    abort();
                }
            }
        }
#pragma omp barrier
    }
    for (const auto& failure : errors)
        if (failure)
            std::rethrow_exception(failure);
    if (proc_last < proc_first)
        throw std::runtime_error("process read_bytes moved backwards");
    uint64_t reads = 0;
    for (const auto& result : results) reads += result.stats.reads;
    save(opt, results, proc_first, proc_last);
    const double seconds = std::chrono::duration<double>(stopped - started).count();
    std::cout << std::setprecision(12) << "BIGANN_BENCH queries=" << opt.count << " qps=" << opt.count / seconds
              << " process_read_bytes=" << proc_last - proc_first << " application_read_bytes=" << reads * page_bytes
              << " hot_pages=" << hot.pages() << " hot_nodes=" << hot.nodes() << " hot_bytes=" << hot.allocated_bytes()
              << '\n';
}
}  // namespace

int
main(int argc, char** argv) try {
    if (argc == 2 && !std::strcmp(argv[1], "--help")) {
        std::cout << "Usage: bigann_search --graph G --pivots P --query Q --offset I --count N --depth L "
                     "--threads T --width W --mode b0|b1|b1-equal|b2|b3 [--hot-pages H] --out PREFIX\n";
        return 0;
    }
    run(parse(argc, argv));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "bigann_search: " << e.what() << '\n';
    return 1;
}
