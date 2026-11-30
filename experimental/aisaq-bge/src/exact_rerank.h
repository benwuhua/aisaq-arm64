#pragma once
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <utility>

#include "compact_format.h"
#include "direct_reads.h"
#include "l2_neon.h"

static uint64_t
option_u64(const char* key, uint64_t fallback) {
    const char* value = std::getenv(key);
    if (!value)
        return fallback;
    std::string text(value);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("invalid unsigned value for ") + key);
    return std::stoull(text);
}
static unsigned
bounded_width(const char* key, unsigned fallback) {
    auto n = option_u64(key, fallback);
    if (!n || n > DirectReads::max_width)
        throw std::runtime_error(std::string(key) + " must be 1..256");
    return unsigned(n);
}
struct RerankStats {
    uint32_t reads = 0, batches = 0, peak = 0;
    uint32_t final_candidates = 0, prefetch_issued = 0, prefetch_ready = 0, prefetch_inflight = 0;
    uint32_t total_peak = 0;
    uint64_t bytes = 0;
    double microseconds = 0;
};
class ExactReranker {
    using Match = std::pair<float, int64_t>;
    static constexpr size_t empty_slot = std::numeric_limits<size_t>::max();
    std::vector<Match> ranked_;
    struct Slot {
        size_t candidate = empty_slot;
        unsigned skip = 0;
    };
    struct Prefetched {
        int64_t id;
        float distance = 0;
        bool ready = false;
    };
    std::vector<Prefetched> prefetched_;
    std::array<Slot, 2> prefetch_slots_{};
    std::vector<size_t> prefetch_matches_;
    unsigned prefetch_pending_ = 0;
    std::vector<Slot> slots_;
    std::vector<unsigned> free_, done_;
    int fd_ = -1;
    std::unique_ptr<DirectReads> io_;
    uint64_t count_ = 0, base_ = 0, stride_ = 0, first_ = 0;
    unsigned width_ = 0, read_bytes_ = 4096;
    bool half_ = false, rolling_ = true;

    auto
    find_prefetched(int64_t id) const {
        return std::find_if(prefetched_.begin(), prefetched_.end(), [=](const Prefetched& x) { return x.id == id; });
    }
    bool
    occupied_prefetch_slot(unsigned slot) const {
        return slot < prefetch_slots_.size() && prefetch_slots_[slot].candidate != empty_slot;
    }
    unsigned
    prepare(DirectReads& io, unsigned slot, int64_t id, bool tag, RerankStats& stats) const {
        if (id < 0 || uint64_t(id) < first_ || uint64_t(id) - first_ >= count_)
            throw std::runtime_error("graph candidate outside rerank pool");
        const uint64_t offset = base_ + (uint64_t(id) - first_) * stride_;
        const unsigned skip = offset % read_bytes_;
        io.prepare(slot, fd_, read_bytes_, offset - skip, tag);
        ++stats.reads;
        stats.bytes += read_bytes_;
        return skip;
    }
    float
    score(const float* query, const uint8_t* row) const {
        return half_ ? bge_l2::fp16(query, row) : bge_l2::fp32(query, reinterpret_cast<const float*>(row));
    }

 public:
    std::vector<int64_t> candidates;
    std::vector<float> estimates;
    ExactReranker(const char* vectors, uint64_t offset, uint64_t stride, unsigned width, size_t cap)
        : slots_(width), width_(width), candidates(cap, -1), estimates(cap) {
        if (!cap)
            return;
        if (!vectors || !width || width > DirectReads::max_width)
            throw std::runtime_error("invalid rerank configuration");
        const std::string mode = std::getenv("RR_SCHEDULE") ? std::getenv("RR_SCHEDULE") : "rolling";
        if (mode != "rolling" && mode != "batch")
            throw std::runtime_error("invalid RR_SCHEDULE");
        rolling_ = mode == "rolling";
        const std::string format = std::getenv("RR_FORMAT") ? std::getenv("RR_FORMAT") : "fp32";
        if (format != "fp16" && format != "fp32")
            throw std::runtime_error("invalid RR_FORMAT");
        half_ = format == "fp16";
        fd_ = open(vectors, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd_ < 0)
            throw std::runtime_error("cannot open O_DIRECT rerank pool");
        try {
            struct stat st {};
            if (fstat(fd_, &st) || st.st_size < 4096)
                throw std::runtime_error("invalid rerank pool");
            first_ = option_u64("RR_FIRST_ID", 0);
            if (half_) {
                alignas(4096) uint8_t header[4096];
                if (pread(fd_, header, 4096, 0) != 4096 || std::memcmp(header, "BGEF16V1", 8) ||
                    (offset && offset != 4096) || (stride && stride != 2048))
                    throw std::runtime_error("FP16 pool requires its 4 KiB header and 2 KiB rows");
                count_ = compact::load<uint64_t>(header + 8);
                if (!count_ || first_ >= compact::id_limit || count_ > compact::id_limit - first_ ||
                    uint64_t(st.st_size) != 4096 + ((count_ + 1) / 2) * 4096)
                    throw std::runtime_error("incorrect FP16 pool length");
                base_ = 4096;
                stride_ = 2048;
                // Probe the second half of the first page: tests both length and offset.
                // Odd-sized pools are padded, so even a one-row pool has these bytes.
                ssize_t n;
                do {
                    n = pread(fd_, header, 2048, 6144);
                } while (n < 0 && errno == EINTR);
                if (n == 2048)
                    read_bytes_ = 2048;
                else if (n != -1 || (errno != EINVAL && errno != EOPNOTSUPP))
                    throw std::runtime_error("could not probe FP16 direct-I/O geometry");
            } else {
                base_ = offset;
                stride_ = stride ? stride : 4096;
                if (base_ % 4096 || stride_ % 4096 || stride_ < 4096 || base_ > uint64_t(st.st_size) - 4096)
                    throw std::runtime_error("unaligned FP32 vector pool");
                count_ = (uint64_t(st.st_size) - base_ - 4096) / stride_ + 1;
            }
            ranked_.reserve(cap);
            free_.reserve(width_);
            done_.reserve(width_);
        } catch (...) {
            close(fd_);
            throw;
        }
    }
    ~ExactReranker() {
        io_.reset();
        if (fd_ >= 0)
            close(fd_);
    }
    // Call only after the owning graph queue has retired its outstanding reads.
    void
    discard_prefetch() noexcept {
        prefetch_pending_ = 0;
        prefetched_.clear();
        prefetch_matches_.clear();
        prefetch_slots_.fill({});
    }
    void
    start_prefetch(RerankStats& stats) {
        if (prefetch_pending_)
            throw std::logic_error("rerank prefetch was not drained");
        discard_prefetch();
        stats = {};
        prefetched_.reserve(candidates.size());
    }
    unsigned
    prefetch_pending() const {
        return prefetch_pending_;
    }
    bool
    prefetch(DirectReads& io, unsigned first_slot, unsigned width, int64_t id, RerankStats& stats) {
        if (width > prefetch_slots_.size())
            throw std::logic_error("rerank prefetch width exceeds available slots");
        if (prefetch_pending_ >= width || prefetched_.size() == candidates.size() ||
            find_prefetched(id) != prefetched_.end())
            return false;
        const auto free_slot = std::find_if(prefetch_slots_.begin(), prefetch_slots_.end(),
                                            [](const Slot& s) { return s.candidate == empty_slot; });
        if (free_slot == prefetch_slots_.end())
            throw std::logic_error("no free rerank prefetch slot");
        const unsigned slot = unsigned(free_slot - prefetch_slots_.begin());
        const unsigned skip = prepare(io, first_slot + slot, id, true, stats);
        *free_slot = {prefetched_.size(), skip};
        prefetched_.push_back({id});
        ++prefetch_pending_;
        ++stats.prefetch_issued;
        stats.peak = std::max(stats.peak, prefetch_pending_);
        return true;
    }
    void
    complete_prefetch(DirectReads& io, unsigned first_slot, unsigned slot, const float* query) {
        if (!prefetch_pending_ || !occupied_prefetch_slot(slot - first_slot))
            throw std::logic_error("unexpected rerank prefetch completion");
        auto& request = prefetch_slots_.at(slot - first_slot);
        auto& entry = prefetched_.at(request.candidate);
        entry.distance = score(query, io.buffer(slot) + request.skip);
        entry.ready = true;
        request.candidate = empty_slot;
        --prefetch_pending_;
    }
    void
    run(const float* query, int64_t* ids, float* distances, RerankStats& stats, DirectReads* shared = nullptr,
        unsigned first_slot = 0) {
        const auto start = std::chrono::steady_clock::now();
        if (!shared)
            stats = {};
        const auto end = std::find(candidates.begin(), candidates.end(), int64_t{-1});
        const size_t n = end - candidates.begin();
        if (!std::all_of(end, candidates.end(), [](int64_t id) { return id == -1; }))
            throw std::runtime_error("noncontiguous graph result");
        for (size_t i = 0; i < n; ++i) {
            int64_t id = candidates[i];
            if (id < 0 || uint64_t(id) < first_ || uint64_t(id) - first_ >= count_)
                throw std::runtime_error("graph candidate outside rerank pool");
        }
        ranked_.resize(n);
        stats.final_candidates = n;
        free_.clear();
        for (unsigned i = width_; i; --i)
            if (!shared || !occupied_prefetch_slot(i - 1))
                free_.push_back(i - 1);
        size_t next = 0;
        unsigned pending = 0;
        const auto total_pending = [&] { return pending + (shared ? prefetch_pending_ : 0); };
        // A failed query destroys its queue before a subsequent query can reuse any buffer.
        if (!shared && !io_)
            io_ = std::make_unique<DirectReads>(width_, 4096);
        auto& queue = shared ? *shared : *io_;
        try {
            if (shared) {
                prefetch_matches_.assign(n, empty_slot);
                for (size_t j = 0; j < n; ++j) {
                    const auto entry = find_prefetched(candidates[j]);
                    if (entry == prefetched_.end())
                        continue;
                    prefetch_matches_[j] = size_t(entry - prefetched_.cbegin());
                    if (entry->ready)
                        ++stats.prefetch_ready;
                    else
                        ++stats.prefetch_inflight;
                }
            }
            while (next < n || total_pending()) {
                if (rolling_ || !pending) {
                    while (next < n) {
                        if (shared && prefetch_matches_[next] != empty_slot) {
                            ++next;
                            continue;
                        }
                        // An in-flight prefetch still holds a tail credit and its slot.
                        if (free_.empty() || total_pending() >= width_)
                            break;
                        unsigned s = free_.back();
                        free_.pop_back();
                        unsigned skip = prepare(queue, first_slot + s, candidates[next], shared, stats);
                        slots_[s] = {next++, skip};
                        ++pending;
                    }
                    stats.batches += queue.submit();
                    stats.peak = std::max(stats.peak, total_pending());
                }
                const auto in_flight = total_pending();
                if (!in_flight) {
                    if (next != n)
                        throw std::logic_error("unsubmitted rerank candidates");
                    break;
                }
                queue.reap(rolling_ ? 1 : in_flight, done_);
                for (unsigned buffer : done_) {
                    const unsigned s = buffer - first_slot;
                    if (shared && !queue.is_rerank(buffer))
                        throw std::logic_error("unexpected graph completion during rerank");
                    if (shared && occupied_prefetch_slot(s)) {
                        complete_prefetch(queue, first_slot, buffer, query);
                    } else {
                        if (!pending || s >= width_)
                            throw std::logic_error("unexpected rerank tail completion");
                        auto slot = slots_[s];
                        const float d = score(query, queue.buffer(buffer) + slot.skip);
                        ranked_[slot.candidate] = {d, candidates[slot.candidate]};
                        --pending;
                    }
                    if (s < width_)
                        free_.push_back(s);
                }
            }
            if (shared) {
                for (size_t j = 0; j < n; ++j)
                    if (prefetch_matches_[j] != empty_slot) {
                        const auto& entry = prefetched_[prefetch_matches_[j]];
                        ranked_[j] = {entry.distance, entry.id};
                    }
            }
        } catch (...) {
            if (!shared)
                io_.reset();
            throw;
        }
        size_t k = std::min<size_t>(10, n);
        std::partial_sort(ranked_.begin(), ranked_.begin() + k, ranked_.end());
        for (size_t i = 0; i < k; ++i) {
            distances[i] = ranked_[i].first;
            ids[i] = ranked_[i].second;
        }
        std::fill(ids + k, ids + 10, -1);
        std::fill(distances + k, distances + 10, std::numeric_limits<float>::infinity());
        stats.microseconds =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        stats.total_peak = std::max(stats.total_peak, stats.peak);
    }
};

struct RerankOverlap {
    ExactReranker& worker;
    RerankStats& stats;
    int64_t* ids;
    float* distances;
    unsigned slots, total_limit, tail_width;
    double alpha;
};
