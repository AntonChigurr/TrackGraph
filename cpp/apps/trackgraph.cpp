#include "trackgraph/core.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

using namespace trackgraph;
int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "Usage: trackgraph HITS.csv DETECTORS.csv brute|indexed SLOPE Z0 MIN_DR MAX_EDGES EDGES.csv|-\n";
        return 2;
    }
    try {
        const auto parse = [](const char* arg) {
            std::size_t used{};
            const double value = std::stod(arg, &used);
            if (arg[used]) throw std::invalid_argument("invalid cut argument");
            return value;
        };
        const auto begin = std::chrono::steady_clock::now();
        const auto event = load_hits(argv[1]);
        const auto geometry = load_geometry(argv[2]);
        const auto csv_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        const std::string backend = argv[3];
        if (backend != "brute" && backend != "indexed") throw std::invalid_argument("invalid backend");
        std::size_t used{};
        const auto limit = std::stoull(argv[7], &used);
        if (argv[7][used] || limit > 10'000'000) throw std::invalid_argument("invalid edge budget");
        const Cuts cuts{parse(argv[4]), parse(argv[5]), parse(argv[6]), static_cast<std::size_t>(limit)};
        const auto graph = build(event, geometry, cuts, backend == "brute" ? Backend::brute : Backend::indexed);
        const auto stats = validate(event, graph);
        const auto export_start = std::chrono::steady_clock::now();
        if (std::string(argv[8]) != "-") {
            std::ofstream out(argv[8]);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << "source_index,target_index,source_hit_id,target_hit_id\n";
            for (auto [i, j] : graph.edges) out << i << ',' << j << ',' << event[i].id << ',' << event[j].id << '\n';
            out.close();
        }
        const auto export_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - export_start).count();
        std::size_t peak_working_set = 0;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS memory{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
            peak_working_set = memory.PeakWorkingSetSize;
        }
#endif
        std::cout << "{\"hits\":" << event.size() << ",\"nodes\":" << stats.nodes
                  << ",\"export_ms\":" << export_ms << ",\"peak_working_set_bytes\":"
                  << (peak_working_set ? std::to_string(peak_working_set) : "null")
                  << ",\"edges\":" << graph.edges.size() << ",\"isolated\":" << stats.isolated
                  << ",\"max_degree\":" << stats.max_degree << ",\"retained_bytes\":" << stats.bytes
                  << ",\"edge_bytes\":" << graph.edges.size() * sizeof(Edge)
                  << ",\"csv_ms\":" << csv_ms << ",\"geometry_ms\":" << graph.geometry_ms
                  << ",\"index_ms\":" << graph.index_ms << ",\"enumeration_ms\":" << graph.enumeration_ms
                  << ",\"storage_ms\":" << graph.storage_ms << ",\"comparisons\":" << graph.comparisons
                  << ",\"layers\":[";
        for (std::size_t i = 0; i < geometry.layers.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << geometry.layers[i].layer;
        }
        std::cout << "]}\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
