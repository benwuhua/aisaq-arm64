#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <filesystem>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "biglay_format.h"

namespace {
using namespace biglay;
namespace fs = std::filesystem;
constexpr uint32_t native_node_bytes = dims + sizeof(uint32_t) * (1 + max_degree);
constexpr uint32_t native_nodes_per_page = page_bytes / native_node_bytes;

[[noreturn]] void
file_error(const char* operation, const fs::path& path, int error) {
    throw std::runtime_error(std::string(operation) + " " + path.string() + ": " + std::strerror(error));
}

class MappedInput {
    size_t size_ = 0;
    const uint8_t* data_;

 public:
    explicit MappedInput(const fs::path& path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            file_error("open", path, errno);
        struct stat info {};
        int error = fstat(fd, &info) ? errno : 0;
        if (!error && (!S_ISREG(info.st_mode) || info.st_size <= 0 || uint64_t(info.st_size) > SIZE_MAX))
            error = EINVAL;
        void* mapped = MAP_FAILED;
        if (!error) {
            size_ = size_t(info.st_size);
            mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped == MAP_FAILED)
                error = errno;
        }
        close(fd);
        if (error)
            file_error("map", path, error);
        data_ = static_cast<const uint8_t*>(mapped);
    }

    MappedInput(const MappedInput&) = delete;
    MappedInput&
    operator=(const MappedInput&) = delete;
    ~MappedInput() {
        munmap(const_cast<uint8_t*>(data_), size_);
    }
    size_t
    size() const {
        return size_;
    }
    const uint8_t*
    data() const {
        return data_;
    }
};

class OutputFile {
    const fs::path path_, partial_;
    int fd_;

 public:
    OutputFile(const fs::path& path, uint64_t size) : path_(path), partial_(path.string() + ".partial") {
        fd_ = open(partial_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd_ < 0)
            file_error("create", partial_, errno);
        const int rc = posix_fallocate(fd_, 0, size);
        if (rc && rc != EOPNOTSUPP && rc != ENOSYS) {
            close(fd_);
            unlink(partial_.c_str());
            file_error("reserve", partial_, rc);
        }
    }

    OutputFile(const OutputFile&) = delete;
    OutputFile&
    operator=(const OutputFile&) = delete;
    ~OutputFile() {
        close(fd_);
        unlink(partial_.c_str());
    }

    void
    append(const uint8_t* p, size_t bytes) {
        while (bytes) {
            const ssize_t written = write(fd_, p, bytes);
            if (written < 0 && errno == EINTR)
                continue;
            if (written <= 0)
                file_error("write", partial_, written < 0 ? errno : EIO);
            p += written;
            bytes -= written;
        }
    }

    void
    finish() {
        if (fdatasync(fd_))
            file_error("sync", partial_, errno);
        posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        if (link(partial_.c_str(), path_.c_str()))
            file_error("publish", path_, errno);
    }
};

struct NativeGraph {
    MappedInput file;
    uint32_t rows, entry;

    explicit NativeGraph(const fs::path& path) : file(path) {
        const auto* p = file.data();
        if (file.size() < page_bytes || load<uint32_t>(p) != 9 || load<uint32_t>(p + 4) != 1)
            throw std::runtime_error("invalid DiskANN metadata header");
        const uint64_t n = load<uint64_t>(p + 8), e = load<uint64_t>(p + 24);
        if (!n || n > UINT32_MAX || e >= n || load<uint64_t>(p + 16) != dims ||
            load<uint64_t>(p + 32) != native_node_bytes || load<uint64_t>(p + 40) != native_nodes_per_page ||
            load<uint64_t>(p + 48) || load<uint64_t>(p + 64) || load<uint64_t>(p + 72) != file.size() ||
            file.size() != (2 + (n - 1) / native_nodes_per_page) * page_bytes)
            throw std::runtime_error("expected an uncompressed DiskANN uint8 128D R32 graph");
        rows = uint32_t(n);
        entry = uint32_t(e);
    }

    const uint8_t*
    record(uint32_t node) const {
        return file.data() + (uint64_t{1} + node / native_nodes_per_page) * page_bytes +
               (node % native_nodes_per_page) * native_node_bytes;
    }
};

struct Codes {
    MappedInput file;

    Codes(const fs::path& path, uint32_t rows) : file(path) {
        if (file.size() != 8 + uint64_t(rows) * pq_bytes || load<uint32_t>(file.data()) != rows ||
            load<uint32_t>(file.data() + 4) != pq_bytes)
            throw std::runtime_error("expected one 16-byte PQ row per original graph node");
    }

    const uint8_t*
    operator[](uint32_t id) const {
        return file.data() + 8 + uint64_t(id) * pq_bytes;
    }
};

struct Partition {
    std::vector<uint32_t> original_to_physical, physical_to_original;

    Partition(const fs::path& path, uint32_t rows)
        : original_to_physical(rows, UINT32_MAX), physical_to_original(rows) {
        const MappedInput file(path);
        const auto* p = file.data();
        const uint64_t pages = 1 + (uint64_t(rows) - 1) / packed_nodes;
        if (file.size() != 24 + sizeof(uint32_t) * (pages + uint64_t(rows) * 2) || load<uint64_t>(p) != packed_nodes ||
            load<uint64_t>(p + 8) != pages || load<uint64_t>(p + 16) != rows)
            throw std::runtime_error("incompatible Starling partition header");
        p += 24;
        uint32_t physical = 0;
        for (uint64_t page = 0; page < pages; ++page) {
            const uint32_t count = load<uint32_t>(p);
            p += sizeof(uint32_t);
            if (count != std::min(packed_nodes, rows - physical))
                throw std::runtime_error(
                    "expected dense four-node Starling pages with only a possible partial final page");
            for (uint32_t slot = 0; slot < count; ++slot, ++physical, p += sizeof(uint32_t)) {
                const auto original = load<uint32_t>(p);
                if (original >= rows || original_to_physical[original] != UINT32_MAX)
                    throw std::runtime_error("Starling pages do not contain a permutation of the original IDs");
                physical_to_original[physical] = original;
                original_to_physical[original] = physical;
            }
        }
        for (uint32_t original = 0; original < rows; ++original, p += sizeof(uint32_t)) {
            if (load<uint32_t>(p) != original_to_physical[original] / packed_nodes)
                throw std::runtime_error("Starling reverse page table does not match its partition order");
        }
    }
};

std::vector<uint32_t>
rank_hot_nodes(const NativeGraph& graph) {
    std::vector<uint64_t> indegree(graph.rows);
    for (uint32_t id = 0; id < graph.rows; ++id) {
        const auto* node = graph.record(id);
        const auto degree = load<uint32_t>(node + dims);
        if (degree > max_degree)
            throw std::runtime_error("DiskANN degree exceeds 32");
        for (uint32_t j = 0; j < degree; ++j) {
            const auto neighbor = load<uint32_t>(node + dims + 4 + j * 4);
            if (neighbor >= graph.rows)
                throw std::runtime_error("DiskANN edge outside graph");
            ++indegree[neighbor];
        }
    }
    std::vector<uint32_t> order(graph.rows);
    std::iota(order.begin(), order.end(), uint32_t{0});
    const auto limit = std::min(order.size(), size_t(hot_pages_limit) * packed_nodes);
    std::partial_sort(order.begin(), order.begin() + limit, order.end(), [&](uint32_t a, uint32_t b) {
        return indegree[a] == indegree[b] ? a < b : indegree[a] > indegree[b];
    });
    order.resize(limit);
    return order;
}

Geometry
write_graph(const fs::path& path, const NativeGraph& graph, const Codes& codes, uint32_t nodes_per_page,
            const Partition* partition = nullptr) {
    const auto physical_id = [&](uint32_t original) {
        return partition ? partition->original_to_physical[original] : original;
    };
    const Geometry g{graph.rows, 1 + (uint64_t(graph.rows) - 1) / nodes_per_page, physical_id(graph.entry),
                     nodes_per_page};
    std::array<uint8_t, page_bytes> header{};
    g.encode(header.data());
    std::memcpy(header.data() + entry_pq_offset, codes[graph.entry], pq_bytes);
    OutputFile output(path, g.file_bytes());
    output.append(header.data(), header.size());
    constexpr size_t batch_pages = 4096;
    std::vector<uint8_t> batch(batch_pages * page_bytes);
    for (uint64_t first = 0; first < g.pages; first += batch_pages) {
        const size_t count = std::min<uint64_t>(batch_pages, g.pages - first);
        std::fill_n(batch.data(), count * page_bytes, uint8_t{0});
        for (size_t i = 0; i < count; ++i) {
            for (uint32_t slot = 0; slot < nodes_per_page; ++slot) {
                const uint64_t physical = (first + i) * nodes_per_page + slot;
                auto* dest = batch.data() + i * page_bytes + slot * slot_bytes;
                if (physical >= g.rows) {
                    store(dest + orig_id_offset, empty_id);
                    continue;
                }
                const uint32_t original = partition ? partition->physical_to_original[physical] : uint32_t(physical);
                const auto* source = graph.record(original);
                const auto degree = load<uint32_t>(source + dims);
                store(dest + orig_id_offset, uint64_t(original));
                store(dest + degree_offset, uint16_t(degree));
                std::memcpy(dest + raw_offset, source, dims);
                for (uint32_t j = 0; j < degree; ++j) {
                    const auto neighbor = load<uint32_t>(source + dims + 4 + j * 4);
                    put_id40(dest + neighbor_ids_offset + j * 5, physical_id(neighbor));
                    std::memcpy(dest + neighbor_pq_offset + j * pq_bytes, codes[neighbor], pq_bytes);
                }
            }
        }
        output.append(batch.data(), count * page_bytes);
    }
    output.finish();
    std::cout << "BIGANN_PACK_GRAPH file=" << path.filename().string() << " rows=" << g.rows << " pages=" << g.pages
              << " bytes=" << g.file_bytes() << " original_entry=" << graph.entry << " physical_entry=" << g.entry
              << std::endl;
    return g;
}

void
write_hot(const fs::path& path, const Geometry& g, const std::vector<uint32_t>& rank, bool same_nodes_as_b0 = false,
          const Partition* partition = nullptr) {
    std::map<uint64_t, uint64_t> masks;
    for (size_t i = 0; i < rank.size() && masks.size() < hot_pages_limit; ++i) {
        if (same_nodes_as_b0 && i == hot_pages_limit)
            break;
        const uint64_t physical = partition ? partition->original_to_physical[rank[i]] : rank[i];
        const uint64_t page = physical / g.nodes_per_page;
        const uint64_t first = page * g.nodes_per_page;
        const uint64_t valid_slots = std::min<uint64_t>(g.nodes_per_page, g.rows - first);
        if (same_nodes_as_b0)
            masks[page] |= uint64_t{1} << (physical - first);
        else
            masks.emplace(page, (uint64_t{1} << valid_slots) - 1);
    }
    const uint64_t expected = std::min<uint64_t>(hot_pages_limit, same_nodes_as_b0 ? g.rows : g.pages);
    std::vector<uint8_t> bytes(masks.size() * 16);
    size_t i = 0;
    uint64_t eligible_nodes = 0;
    for (const auto& [page, mask] : masks) {
        store(bytes.data() + i, page);
        store(bytes.data() + i + 8, mask);
        i += 16;
        eligible_nodes += __builtin_popcountll(mask);
    }
    if ((same_nodes_as_b0 ? eligible_nodes : masks.size()) != expected)
        throw std::logic_error("short hot list");
    OutputFile output(path, bytes.size());
    output.append(bytes.data(), bytes.size());
    output.finish();
    std::cout << "BIGANN_PACK_HOT file=" << path.filename().string() << " pages=" << masks.size()
              << " eligible_nodes=" << eligible_nodes << " bytes=" << masks.size() * page_bytes << std::endl;
}
}  // namespace

int
main(int argc, char** argv) try {
    if (argc != 5) {
        std::cerr << "usage: pack <DiskANN graph> <16-byte PQ codes> <Starling partition> <output directory>\n";
        return 2;
    }
    const NativeGraph graph(argv[1]);
    const Codes codes(argv[2], graph.rows);
    const Partition partition(argv[3], graph.rows);
    const fs::path out = argv[4];
    fs::create_directories(out);
    for (const char* file : {"b0.biglay", "b1.biglay", "b2.biglay", "b0.hot", "b1.hot", "b1-equal.hot", "b2.hot"}) {
        if (fs::exists(out / file) || fs::exists(out / (std::string(file) + ".partial")))
            throw std::runtime_error("output path already exists: " + (out / file).string());
    }
    const uint64_t packed_pages = 1 + (uint64_t(graph.rows) - 1) / packed_nodes;
    const uint64_t required =
        (uint64_t(graph.rows) + 2 * packed_pages + 3) * page_bytes + 4 * uint64_t(hot_pages_limit) * 16;
    if (fs::space(out).available < required)
        throw std::runtime_error("insufficient space for BIGLAY01 layouts");

    // Use one query-independent ranking for all layouts: descending indegree, then ascending original ID.
    const auto rank = rank_hot_nodes(graph);
    std::cout << "BIGANN_PACK rows=" << graph.rows << " hot_rank=indegree_desc_then_original_id_asc" << std::endl;
    const auto b0 = write_graph(out / "b0.biglay", graph, codes, 1);
    write_hot(out / "b0.hot", b0, rank);
    const auto b1 = write_graph(out / "b1.biglay", graph, codes, packed_nodes);
    write_hot(out / "b1.hot", b1, rank);
    write_hot(out / "b1-equal.hot", b1, rank, true);
    const auto b2 = write_graph(out / "b2.biglay", graph, codes, packed_nodes, &partition);
    write_hot(out / "b2.hot", b2, rank, false, &partition);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
