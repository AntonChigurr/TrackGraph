#include "trackgraph/phase1.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trackgraph {
namespace {
struct Neighbor { Index node, edge; };
struct Arc { Index vertex; double quality; };
struct Continuation { std::vector<Arc> previous, next; };
}
Motifs count_motifs(std::span<const int> ranks, std::span<const Edge> edges, std::uint64_t max_visits) {
    if (ranks.size() > std::numeric_limits<Index>::max() ||
        edges.size() > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("motif graph exceeds index range");
    }
    std::vector<std::vector<Neighbor>> adjacent(ranks.size());
    Edge previous{};
    for (Index i = 0; i < edges.size(); ++i) {
        auto [a, b] = edges[i];
        if (a >= ranks.size() || b >= ranks.size() || ranks[a] < 0 || ranks[b] > 3 ||
            ranks[b] <= ranks[a] || ranks[b] - ranks[a] != 1 || (i && !(previous < edges[i]))) {
            throw std::invalid_argument("motifs require canonical adjacent-layer edges");
        }
        adjacent[a].push_back({b, i});
        adjacent[b].push_back({a, i});
        previous = edges[i];
    }
    std::uint64_t visits = 0;
    for (Index a = 0; a < ranks.size(); ++a) {
        const auto degree = static_cast<std::uint64_t>(adjacent[a].size());
        if (degree && degree > (max_visits - visits) / 2 / degree) {
            throw std::runtime_error("motif visit budget exceeded");
        }
        visits += 2 * degree * degree;
    }
    Motifs result{std::vector<std::array<std::uint64_t, 3>>(edges.size()),
                  std::vector<std::uint64_t>(ranks.size()), visits};
    std::vector<std::array<std::uint64_t, 4>> counts(ranks.size());
    std::vector<Index> touched;
    for (Index a = 0; a < ranks.size(); ++a) {
        if (ranks[a] < 0) continue;
        for (auto [middle, edge] : adjacent[a]) {
            for (auto [b, other] : adjacent[middle]) {
                if (b <= a) continue;
                auto& count = counts[b];
                if (count[3]++ == 0) touched.push_back(b);
                // The middle rank can be 0, 1, 2 or 3. A given anchor
                // sees only one parity, so dividing by two indexes its two ranks.
                ++count[static_cast<std::size_t>(ranks[middle] / 2)];
            }
        }
        for (auto [middle, edge] : adjacent[a]) {
            for (auto [b, other] : adjacent[middle]) {
                if (b <= a) continue;
                const auto& count = counts[b];
                if (ranks[a] % 2 == 1) {
                    const auto two_layer = ranks[a] == ranks[b] ?
                        count[static_cast<std::size_t>(ranks[middle] / 2)] - 1 : 0;
                    const auto diamond = count[3] - 1 - two_layer;
                    for (auto id : {edge, other}) {
                        result.edge[id][0] += two_layer;
                        result.edge[id][1] += diamond;
                    }
                }
                // Each middle is visited once for each pair of endpoints.
                if (ranks[a] != ranks[b]) {
                    for (auto id : {edge, other}) result.edge[id][2] += count[3] - 1;
                }
            }
        }
        for (Index b : touched) counts[b] = {};
        touched.clear();
    }
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto [a, b] = edges[i];
        const auto cycles = result.edge[i][0] + result.edge[i][1];
        result.vertex_cycles[a] += cycles;
        result.vertex_cycles[b] += cycles;
    }
    for (auto& count : result.vertex_cycles) count /= 2;
    return result;
}

std::vector<TripletFeatures> triplet_features(const Event& hits, std::span<const Edge> edges,
                                             std::size_t neighbors) {
    if (neighbors == 0 || neighbors > 64) throw std::invalid_argument("invalid triplet neighbor count");
    std::vector<Continuation> next(hits.size());
    std::vector<Position> positions;
    positions.reserve(hits.size());
    for (const auto& hit : hits) positions.push_back(cylindrical(hit.x, hit.y, hit.z));
    for (auto [a,b] : edges) {
        const auto& u = positions.at(a);
        const auto& v = positions.at(b);
        const double dr = v.r - u.r;
        if (!(dr > 0)) throw std::invalid_argument("triplet edges must point outward");
        const double z0 = u.z - u.r * (v.z - u.z) / dr;
        const double quality = std::abs(wrap_phi(v.phi - u.phi) / dr) / .001 + std::abs(z0) / 250.;
        next[a].next.push_back({b, quality});
        next[b].previous.push_back({a, quality});
    }
    const auto trim = [neighbors](std::vector<Arc>& candidates) {
        auto end = candidates.begin() + std::min(neighbors, candidates.size());
        std::partial_sort(candidates.begin(), end, candidates.end(), [](Arc a, Arc b) {
            return std::pair{a.quality, a.vertex} < std::pair{b.quality, b.vertex};
        });
        candidates.erase(end, candidates.end());
    };
    for (auto& options : next) {
        trim(options.previous);
        trim(options.next);
    }
    const auto evaluate = [&](Index a, Index b, Index c, TripletFeatures& out) {
        const auto& u = hits[a];
        const auto& v = hits[b];
        const auto& w = hits[c];
        const double dx1 = v.x - u.x, dy1 = v.y - u.y;
        const double dx2 = w.x - v.x, dy2 = w.y - v.y;
        const double l1 = std::hypot(dx1, dy1), l2 = std::hypot(dx2, dy2);
        const double chord = std::hypot(dx1 + dx2, dy1 + dy2);
        if (std::min({l1, l2, chord}) < 1e-6) return;
        const double cross = dx1 * dy2 - dy1 * dx2;
        const double angle = std::abs(std::atan2(cross, dx1 * dx2 + dy1 * dy2));
        const double circle = std::abs(2 * cross / (l1 * l2 * chord));
        const double longitudinal = std::abs((w.z - v.z) / l2 - (v.z - u.z) / l1);
        const double continuity = std::abs(wrap_phi(positions[c].phi - positions[b].phi) /
                                          (positions[c].r - positions[b].r) -
                                          wrap_phi(positions[b].phi - positions[a].phi) /
                                          (positions[b].r - positions[a].r));
        const double score = longitudinal / .25 + angle / .2 + circle / .01 + continuity / .002;
        if (std::isfinite(score)) {
            if (score < out[0]) {
                out[0] = static_cast<float>(score);
                out[1] = static_cast<float>(longitudinal);
                out[2] = static_cast<float>(circle);
            }
            out[3] += score <= 2;
            out[4] += 1;
        }
    };
    std::vector<TripletFeatures> result;
    result.reserve(edges.size());
    for (auto [a,b] : edges) {
        TripletFeatures features{100, 25, 1, 0, 0};
        for (auto c : next[a].previous) evaluate(c.vertex, a, b, features);
        for (auto c : next[b].next) evaluate(a, b, c.vertex, features);
        result.push_back(features);
    }
    return result;
}
}
