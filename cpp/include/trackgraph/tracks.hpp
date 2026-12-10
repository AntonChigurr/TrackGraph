#pragma once
#include "trackgraph/core.hpp"
#include <span>

namespace trackgraph {
using TrackScore = double;
struct ScoredEdge { Edge edge; TrackScore weight; };
struct TrackCandidate { std::vector<Index> nodes; TrackScore score{}; };
struct ReconstructedTrack {
    std::uint32_t id{};
    std::vector<std::uint64_t> hit_ids;
    std::vector<int> layers;
    TrackScore score{};
};
struct HitAssignment { Index node; std::uint32_t track; };
struct TrackDiagnostics {
    std::size_t largest{}, repeated_layers{}, oversized{}, assigned_hits{};
    std::uint64_t dp_recomputations{};
};
struct TrackCollection {
    std::vector<ReconstructedTrack> tracks;
    std::vector<HitAssignment> assignments;
    TrackDiagnostics diagnostics;
};
enum class Assembly { components, greedy, dp };
TrackCollection assemble(std::span<const std::uint64_t> hit_ids, std::span<const int> ranks,
                         std::span<const ScoredEdge> edges, Assembly algorithm, TrackScore penalties);
}
