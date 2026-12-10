#include "trackgraph/tracks.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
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
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
int main(int argc,char** argv) try {
    if (argc!=6) {
        std::cerr<<"Usage: trackgraph_phase2 NODES.bin RETAINED.bin components|greedy|dp OUTPUT.csv PENALTY\n";
        return 2;
    }
    const std::string mode=argv[3];
    if (mode!="components" && mode!="greedy" && mode!="dp") throw std::invalid_argument("unknown assembly mode");
    const std::filesystem::path nodes_path(argv[1]),edge_path(argv[2]),out_path(argv[4]);
    if (std::filesystem::exists(out_path)) throw std::runtime_error("assignment output already exists");
    static_assert(sizeof(double)==8 && sizeof(int)==4 && sizeof(ScoredEdge)==16);
    const auto start=Clock::now();
    const auto nodes_size=std::filesystem::file_size(nodes_path);
    const auto edges_size=std::filesystem::file_size(edge_path);
    if (nodes_size%36 || edges_size%16 || nodes_size/36>1'000'000 || edges_size/16>5'000'000) {
        throw std::runtime_error("invalid binary dimensions");
    }
    std::ifstream nodes(nodes_path,std::ios::binary),edge_file(edge_path,std::ios::binary);
    nodes.exceptions(std::ios::failbit|std::ios::badbit);
    edge_file.exceptions(std::ios::failbit|std::ios::badbit);
    std::vector<std::uint64_t> ids(static_cast<std::size_t>(nodes_size/36));
    std::vector<int> ranks(ids.size());
    std::vector<ScoredEdge> edges(static_cast<std::size_t>(edges_size/16));
    for (std::size_t i=0;i<ids.size();++i) {
        nodes.read(reinterpret_cast<char*>(&ids[i]),8);
        nodes.seekg(24,std::ios::cur);
        nodes.read(reinterpret_cast<char*>(&ranks[i]),4);
    }
    if (!edges.empty()) edge_file.read(reinterpret_cast<char*>(edges.data()),static_cast<std::streamsize>(edges_size));
    const double input_ms=elapsed(start);
    const auto begin=Clock::now();
    const auto tracks=assemble(ids,ranks,edges,mode=="components"?Assembly::components:
                               mode=="greedy"?Assembly::greedy:Assembly::dp,std::stod(argv[5]));
    const double assembly_ms=elapsed(begin);
    const auto exporting=Clock::now();
    std::ofstream out(out_path);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(17)<<"track_id,hit_id,layer,position,track_hits,score\n";
    for (const auto& track : tracks.tracks) {
        for (std::size_t i=0;i<track.hit_ids.size();++i) {
            out<<track.id<<','<<track.hit_ids[i]<<','<<track.layers[i]<<','<<i<<','
               <<track.hit_ids.size()<<','<<track.score<<'\n';
        }
    }
    out.close();
    const double export_ms=elapsed(exporting);
    std::size_t peak=0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) peak=memory.PeakWorkingSetSize;
#endif
    const auto& d=tracks.diagnostics;
    std::cout<<"{\"input_ms\":"<<input_ms<<",\"assembly_ms\":"<<assembly_ms
             <<",\"serialize_ms\":"<<export_ms<<",\"peak_working_set_bytes\":"<<peak
             <<",\"tracks\":"<<tracks.tracks.size()<<",\"assigned\":"<<d.assigned_hits
             <<",\"largest\":"<<d.largest<<",\"repeated_layers\":"<<d.repeated_layers
             <<",\"oversized\":"<<d.oversized<<",\"dp_recomputations\":"<<d.dp_recomputations<<"}\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
