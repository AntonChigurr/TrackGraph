#include "trackgraph/phase1.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

using namespace trackgraph;
using Clock = std::chrono::steady_clock;

template<class T> void write(std::ofstream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
double elapsed(Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}
std::ofstream output(const std::filesystem::path& path) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    return stream;
}

int main(int argc, char** argv) try {
    if (argc != 15) {
        std::cerr << "Usage: trackgraph_phase1 HITS DETECTORS DIRECTORY indexed|brute FEATURES MAX_EDGES "
                     "MAX_MOTIF_VISITS TRIPLET_NEIGHBORS S0 Z0 S1 Z1 S2 Z2\n";
        return 2;
    }
    const auto started = Clock::now();
    const auto hits = load_hits(argv[1]);
    const auto geometry = load_geometry(argv[2]);
    if (geometry.layers != std::vector<Layer>{{8, 2}, {8, 4}, {8, 6}, {8, 8}}) {
        throw std::runtime_error("Phase 1 requires verified volume 8 topology");
    }
    const double csv_ms = elapsed(started);
    const std::filesystem::path dir(argv[3]);
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("output directory already exists");
    const std::string backend(argv[4]), features(argv[5]);
    if ((backend != "indexed" && backend != "brute") ||
        (features != "0" && features != "1" && features != "2")) {
        throw std::invalid_argument("invalid backend or feature switch");
    }
    const auto max_edges = std::stoull(argv[6]);
    if (!max_edges || max_edges > 5'000'000) throw std::invalid_argument("invalid Phase 1 edge budget");
    constexpr double min_dr = .000001;
    std::vector<Cuts> pair_cuts;
    for (int i = 9; i < argc; i += 2) {
        pair_cuts.push_back({std::stod(argv[i]), std::stod(argv[i + 1]), min_dr, static_cast<std::size_t>(max_edges)});
    }
    const auto graph = build(hits, geometry, pair_cuts.front(),
                             backend == "indexed" ? Backend::indexed : Backend::brute, pair_cuts);
    const auto stats = validate(hits, graph);
    static_assert(sizeof(Edge) == 8 && sizeof(int) == 4 && sizeof(double) == 8);
    const auto export_start = Clock::now();
    {
        auto nodes = output(dir / "nodes.bin");
        for (std::size_t i = 0; i < hits.size(); ++i) {
            const auto& hit = hits[i];
            write(nodes, hit.id);
            write(nodes, hit.x);
            write(nodes, hit.y);
            write(nodes, hit.z);
            write(nodes, graph.ranks[i]);
        }
        auto links = output(dir / "edges.bin");
        links.write(reinterpret_cast<const char*>(graph.edges.data()),
                    static_cast<std::streamsize>(graph.edges.size() * sizeof(Edge)));
        links.close();
        nodes.close();
    }
    const double export_ms = elapsed(export_start);
    double motif_ms = 0, triplet_ms = 0, feature_export_ms = 0;
    std::uint64_t visits = 0;
    if (features != "0") {
        auto start = Clock::now();
        {
            const auto triplets = triplet_features(hits, graph.edges, std::stoull(argv[8]));
            triplet_ms = elapsed(start);
            start = Clock::now();
            auto stream = output(dir / "triplets.bin");
            for (const auto& value : triplets) write(stream, value);
            stream.close();
            feature_export_ms += elapsed(start);
        }
        if (features == "1") {
            start = Clock::now();
            const auto motifs = count_motifs(graph.ranks, graph.edges, std::stoull(argv[7]));
            motif_ms = elapsed(start);
            visits = motifs.visits;
            start = Clock::now();
            auto edges = output(dir / "motifs.bin");
            for (const auto& value : motifs.edge) write(edges, value);
            auto nodes = output(dir / "cycles.bin");
            for (auto value : motifs.vertex_cycles) write(nodes, value);
            edges.close();
            nodes.close();
            feature_export_ms += elapsed(start);
        }
    }
    std::size_t peak_bytes = 0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) peak_bytes = memory.PeakWorkingSetSize;
#endif
    std::cout << "{\"edges\":" << graph.edges.size() << ",\"nodes\":" << stats.nodes
              << ",\"isolated\":" << stats.isolated << ",\"maximum_degree\":" << stats.max_degree
              << ",\"graph_bytes\":" << stats.bytes << ",\"peak_working_set_bytes\":" << peak_bytes
              << ",\"pairs\":" << graph.comparisons << ",\"motif_visits\":" << visits
              << ",\"csv_ms\":" << csv_ms << ",\"graph_ms\":"
              << graph.geometry_ms + graph.index_ms + graph.enumeration_ms + graph.storage_ms
              << ",\"index_ms\":" << graph.index_ms << ",\"enumeration_ms\":" << graph.enumeration_ms
              << ",\"triplet_ms\":" << triplet_ms << ",\"motif_ms\":" << motif_ms
              << ",\"feature_export_ms\":" << feature_export_ms << ",\"export_ms\":" << export_ms
              << ",\"total_ms\":" << elapsed(started) << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
