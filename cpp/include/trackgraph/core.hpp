#pragma once
#include <compare>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace trackgraph {
using Index = std::uint32_t;
struct Layer {
    std::uint32_t volume, layer;
    auto operator<=>(const Layer&) const = default;
};
struct Hit {
    std::uint64_t id;
    double x, y, z;
    Layer layer;
    std::uint32_t module;
};
using Event = std::vector<Hit>;
struct Position { double r, phi, z; std::optional<double> eta; };
struct Edge {
    Index source, target;
    auto operator<=>(const Edge&) const = default;
};
struct Geometry {
    std::vector<Layer> layers;
    std::map<Layer, std::vector<std::uint32_t>> modules;
};
struct Cuts { double slope, z0, min_dr; std::size_t max_edges; };
enum class Backend { brute, indexed };
struct Graph {
    std::vector<Edge> edges;
    std::vector<int> ranks;
    double geometry_ms{}, index_ms{}, enumeration_ms{}, storage_ms{};
    std::uint64_t comparisons{};
};
struct Stats { std::size_t nodes{}, isolated{}, max_degree{}, bytes{}; };
Event load_hits(const std::filesystem::path&);
Geometry load_geometry(const std::filesystem::path&);
double wrap_phi(double);
Position cylindrical(double, double, double);
Graph build(const Event&, const Geometry&, Cuts, Backend, std::span<const Cuts> pair_cuts = {});
Stats validate(const Event&, const Graph&);
}
