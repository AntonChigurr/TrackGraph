#include "trackgraph/phase1.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace trackgraph;
void check(bool condition) {
    if (!condition) throw std::runtime_error("Phase 1 assertion failed");
}

int main() try {
    std::mt19937 rng(194713);
    const std::vector<int> ranks{0,0,1,1,1,2,2,3,3};
    for (int trial = -1; trial < 160; ++trial) {
        std::vector<Edge> edges;
        std::array<std::array<int, 9>, 9> adjacency{};
        for (auto& row : adjacency) row.fill(-1);
        for (Index i = 0; i < ranks.size(); ++i) {
            for (Index j = i+1; j < ranks.size(); ++j) {
                if (ranks[j] != ranks[i]+1 || (trial >= 0 && rng()%3 == 0)) continue;
                adjacency[i][j] = adjacency[j][i] = static_cast<int>(edges.size());
                edges.push_back({i,j});
            }
        }
        std::vector<std::array<std::uint64_t,3>> expected(edges.size());
        std::vector<std::uint64_t> vertices(ranks.size());
        // Four vertices form a four-cycle iff the induced degrees are all two.
        for (Index a=0; a<ranks.size(); ++a) for (Index b=a+1; b<ranks.size(); ++b)
            for (Index c=b+1; c<ranks.size(); ++c) for (Index d=c+1; d<ranks.size(); ++d) {
                const std::array ids{a,b,c,d};
                std::array<int,4> degree{};
                std::vector<int> internal;
                for (std::size_t i=0; i<4; ++i) for (std::size_t j=i+1; j<4; ++j) {
                    int edge = adjacency[ids[i]][ids[j]];
                    if (edge < 0) continue;
                    ++degree[i];
                    ++degree[j];
                    internal.push_back(edge);
                }
                if (!std::ranges::all_of(degree,[](int n){ return n==2; })) continue;
                const bool diamond = ranks[d]-ranks[a]==2;
                for (int edge : internal) ++expected[edge][diamond];
                for (Index i : ids) ++vertices[i];
            }
        // Independent directed path comparison, with one count per other
        // middle hit sharing the same lower and upper endpoints.
        for (const auto [a,b] : edges) for (const auto [m,c] : edges) {
            if (b != m) continue;
            for (Index k=0; k<ranks.size(); ++k) {
                if (k != b && ranks[k] == ranks[b] &&
                    adjacency[a][k] >= 0 && adjacency[k][c] >= 0) {
                    ++expected[adjacency[a][b]][2];
                    ++expected[adjacency[b][c]][2];
                }
            }
        }
        const auto counts = count_motifs(ranks,edges,1'000'000);
        check(counts.edge == expected && counts.vertex_cycles == vertices);
    }
    const std::vector<Edge> edges{{0,1},{1,2}};
    Event hits{{1,10,0,1,{8,2},1},{2,20,0,2,{8,4},1},{3,30,0,3,{8,6},1}};
    auto features = triplet_features(hits,edges,8);
    check(features[0][0] < 1e-6f && features[1][0] < 1e-6f);
    check(features[0][3] == 1 && features[1][4] == 1);
    features = triplet_features(hits,std::span(edges).first(1),8);
    check(features[0][4] == 0);
    bool stopped = false;
    try { count_motifs(std::vector{0,1,2},edges,1); }
    catch (const std::runtime_error&) { stopped = true; }
    check(stopped);
    std::cout << "161 sparse layered motif comparisons, triplet and resource checks passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
