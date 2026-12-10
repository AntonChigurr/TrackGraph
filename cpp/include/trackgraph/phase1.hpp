#pragma once
#include "trackgraph/core.hpp"
#include <array>
#include <span>

namespace trackgraph {
struct Motifs {
    std::vector<std::array<std::uint64_t, 3>> edge;
    std::vector<std::uint64_t> vertex_cycles;
    std::uint64_t visits{};
};
Motifs count_motifs(std::span<const int> ranks, std::span<const Edge> edges, std::uint64_t max_visits);
using TripletFeatures = std::array<float, 5>;
std::vector<TripletFeatures> triplet_features(const Event& hits, std::span<const Edge> edges,
                                             std::size_t neighbors);
}
