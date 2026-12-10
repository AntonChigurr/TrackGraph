#include "trackgraph/core.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace trackgraph {
namespace {
constexpr double pi = std::numbers::pi;
constexpr double turn = 2 * pi;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
std::vector<std::string_view> fields(std::string_view line) {
    std::vector<std::string_view> result;
    for (;;) {
        const auto comma = line.find(',');
        result.push_back(line.substr(0, comma));
        if (comma == line.npos) return result;
        line.remove_prefix(comma + 1);
    }
}
template<class T> T number(std::string_view field) {
    if (field.empty()) throw std::runtime_error("empty field");
    T value{};
    const auto end = field.data() + field.size();
    const auto [ptr, ec] = std::from_chars(field.data(), end, value);
    if (ec != std::errc{} || ptr != end) throw std::runtime_error("invalid numeric field");
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite field");
    }
    return value;
}
void csv(const std::filesystem::path& path, std::vector<std::string_view> required, auto read) {
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("missing header: " + path.string());
    if (line.ends_with('\r')) line.pop_back();
    const auto header = fields(line);
    if (std::set(header.begin(), header.end()).size() != header.size()) {
        throw std::runtime_error("duplicate CSV header field");
    }
    std::vector<std::size_t> columns;
    for (auto name : required) {
        auto it = std::ranges::find(header, name);
        if (it == header.end()) throw std::runtime_error("missing column: " + std::string(name));
        columns.push_back(static_cast<std::size_t>(it - header.begin()));
    }
    std::size_t row = 1;
    while (std::getline(input, line)) {
        ++row;
        if (line.ends_with('\r')) line.pop_back();
        try {
            auto values = fields(line);
            if (values.size() != header.size()) throw std::runtime_error("invalid row width");
            read([&](std::size_t i) { return values[columns[i]]; });
        } catch (const std::exception& e) {
            throw std::runtime_error(path.string() + ":" + std::to_string(row) + ": " + e.what());
        }
    }
    if (!input.eof()) throw std::runtime_error("CSV read failed");
}
}
Event load_hits(const std::filesystem::path& path) {
    Event event;
    std::set<std::uint64_t> ids;
    csv(path, {"hit_id","x","y","z","volume_id","layer_id","module_id"}, [&](auto at) {
        Hit hit{number<std::uint64_t>(at(0)), number<double>(at(1)), number<double>(at(2)),
                number<double>(at(3)), {number<std::uint32_t>(at(4)), number<std::uint32_t>(at(5))},
                number<std::uint32_t>(at(6))};
        if (!hit.id || !ids.insert(hit.id).second) throw std::runtime_error("invalid or duplicate hit ID");
        event.push_back(hit);
    });
    return event;
}
Geometry load_geometry(const std::filesystem::path& path) {
    Geometry geometry;
    std::map<Layer, double> radii;
    csv(path, {"volume_id","layer_id","module_id","cx","cy","cz"}, [&](auto at) {
        Layer layer{number<std::uint32_t>(at(0)), number<std::uint32_t>(at(1))};
        const auto module = number<std::uint32_t>(at(2));
        const auto position = cylindrical(number<double>(at(3)), number<double>(at(4)), number<double>(at(5)));
        if (layer.volume == 8) {
            geometry.modules[layer].push_back(module);
            radii[layer] += position.r;
        }
    });
    for (auto& [layer, modules] : geometry.modules) {
        std::ranges::sort(modules);
        if (std::ranges::adjacent_find(modules) != modules.end()) throw std::runtime_error("duplicate module");
        radii.at(layer) /= static_cast<double>(modules.size());
        geometry.layers.push_back(layer);
    }
    std::ranges::sort(geometry.layers, {}, [&](Layer layer) { return radii.at(layer); });
    double previous = 0;
    for (auto layer : geometry.layers) {
        if (!std::isfinite(radii.at(layer)) || !(radii.at(layer) > previous)) {
            throw std::runtime_error("invalid or ambiguous layer radius");
        }
        previous = radii.at(layer);
    }
    if (geometry.layers.size() < 2) throw std::runtime_error("missing barrel layers");
    return geometry;
}
double wrap_phi(double phi) {
    if (!std::isfinite(phi)) throw std::invalid_argument("nonfinite angle");
    const auto wrapped = std::remainder(phi, turn);
    return wrapped >= pi ? wrapped - turn : wrapped;
}
Position cylindrical(double x, double y, double z) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        throw std::invalid_argument("nonfinite coordinates");
    }
    const double r = std::hypot(x, y);
    if (!std::isfinite(r)) throw std::invalid_argument("radius overflow");
    std::optional<double> eta;
    if (r > 1e-9 && std::isfinite(z / r)) eta = std::asinh(z / r);
    return {r, r == 0 ? 0 : wrap_phi(std::atan2(y, x)), z, eta};
}
Graph build(const Event& event, const Geometry& geometry, Cuts cuts, Backend backend,
            std::span<const Cuts> pair_cuts) {
    if (event.size() > std::numeric_limits<Index>::max() ||
        !std::isfinite(cuts.slope) || cuts.slope < 0 || !std::isfinite(cuts.z0) || cuts.z0 < 0 ||
        !std::isfinite(cuts.min_dr) || cuts.min_dr < 1e-9 ||
        cuts.max_edges == 0 || cuts.max_edges > 10'000'000) {
        throw std::invalid_argument("invalid graph cuts or limits");
    }
    if (!pair_cuts.empty() && (pair_cuts.size() + 1 != geometry.layers.size() ||
        std::ranges::any_of(pair_cuts, [&](Cuts pair) {
            return !std::isfinite(pair.slope) || pair.slope < 0 ||
                   !std::isfinite(pair.z0) || pair.z0 < 0 ||
                   pair.min_dr != cuts.min_dr || pair.max_edges != cuts.max_edges;
        }))) {
        throw std::invalid_argument("invalid layer-pair cuts");
    }
    Graph graph;
    auto start = Clock::now();
    std::vector<std::vector<Index>> layers(geometry.layers.size());
    std::vector<Position> positions;
    positions.reserve(event.size());
    graph.ranks.assign(event.size(), -1);
    for (Index i = 0; i < event.size(); ++i) {
        const auto& hit = event[i];
        positions.push_back(cylindrical(hit.x, hit.y, hit.z));
        if (hit.layer.volume != 8) continue;
        const auto it = std::ranges::find(geometry.layers, hit.layer);
        const auto modules = geometry.modules.find(hit.layer);
        if (it == geometry.layers.end() || modules == geometry.modules.end() ||
            !std::ranges::binary_search(modules->second, hit.module)) {
            throw std::runtime_error("unknown barrel layer or module");
        }
        const auto rank = static_cast<std::size_t>(it - geometry.layers.begin());
        if (rank > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("barrel layer rank exceeds graph range");
        }
        graph.ranks[i] = static_cast<int>(rank);
        layers[rank].push_back(i);
    }
    graph.geometry_ms = ms(start);
    start = Clock::now();
    const auto phi = [&](Index i) { return positions[i].phi; };
    const auto radius = [&](Index i) { return positions[i].r; };
    std::vector<double> maximum_radius(layers.size());
    if (backend == Backend::indexed) {
        for (std::size_t k = 0; k < layers.size(); ++k) {
            auto& nodes = layers[k];
            if (nodes.empty()) continue;
            maximum_radius[k] = radius(*std::ranges::max_element(nodes, {}, radius));
            std::ranges::sort(nodes, {}, phi);
        }
    }
    graph.index_ms = ms(start);
    std::vector<Edge> pending;
    pending.reserve(4096);
    const auto flush = [&] {
        auto began = Clock::now();
        const auto required = graph.edges.size() + pending.size();
        if (required > cuts.max_edges) throw std::runtime_error("edge budget exceeded");
        if (required > graph.edges.capacity()) {
            graph.edges.reserve(std::min(cuts.max_edges, std::max(required, graph.edges.capacity() * 2)));
        }
        graph.edges.insert(graph.edges.end(), pending.begin(), pending.end());
        pending.clear();
        graph.storage_ms += ms(began);
    };
    start = Clock::now();
    for (std::size_t k = 1; k < layers.size(); ++k) {
        const auto& outer = layers[k];
        const auto pair = pair_cuts.empty() ? cuts : pair_cuts[k - 1];
        for (Index i : layers[k - 1]) {
            const auto& a = positions[i];
            const auto accept = [&](Index j) {
                ++graph.comparisons;
                const auto& b = positions[j];
                const double dr = b.r - a.r;
                if (a.r <= 1e-9 || dr < pair.min_dr || std::abs(wrap_phi(b.phi - a.phi) / dr) > pair.slope) {
                    return;
                }
                const double z0 = a.z - a.r * ((b.z - a.z) / dr);
                if (!std::isfinite(z0) || std::abs(z0) > pair.z0) return;
                pending.push_back({i, j});
                if (pending.size() == pending.capacity()) flush();
            };
            if (backend == Backend::brute) {
                for (Index j : outer) accept(j);
                continue;
            }
            const double max_dr = maximum_radius[k] - a.r;
            if (a.r <= 1e-9 || max_dr < pair.min_dr) continue;
            // Round the quotient bound and product outward. The angular
            // allowance covers subtraction, wrap and endpoint arithmetic.
            constexpr double margin = 1e-12;
            const double infinity = std::numeric_limits<double>::infinity();
            const double slope_bound = std::nextafter(pair.slope, infinity);
            const double width = std::nextafter(slope_bound * max_dr, infinity) + margin;
            if (width >= pi - margin) {
                for (Index j : outer) accept(j);
                continue;
            }
            const auto scan = [&](double low, double high) {
                auto begin = std::ranges::lower_bound(outer, low, {}, phi);
                auto end = std::ranges::upper_bound(outer, high, {}, phi);
                for (auto it = begin; it != end; ++it) accept(*it);
            };
            const double low = a.phi - width;
            const double high = a.phi + width;
            if (low < -pi) {
                scan(-pi, high);
                scan(low + turn, pi);
            } else if (high >= pi) {
                scan(low, pi);
                scan(-pi, high - turn);
            } else {
                scan(low, high);
            }
        }
    }
    flush();
    graph.enumeration_ms = std::max(0.0, ms(start) - graph.storage_ms);
    start = Clock::now();
    std::ranges::sort(graph.edges);
    graph.storage_ms += ms(start);
    return graph;
}
Stats validate(const Event& event, const Graph& graph) {
    if (graph.ranks.size() != event.size() || !std::ranges::is_sorted(graph.edges) ||
        std::ranges::adjacent_find(graph.edges) != graph.edges.end()) {
        throw std::runtime_error("invalid graph shape or edge order");
    }
    Stats stats;
    stats.bytes = graph.edges.capacity() * sizeof(Edge) + graph.ranks.capacity() * sizeof(int);
    std::vector<std::size_t> degree(event.size());
    for (auto [i, j] : graph.edges) {
        if (i >= event.size() || j >= event.size()) {
            throw std::runtime_error("edge endpoint exceeds event size");
        }
        const int source_rank = graph.ranks[i], target_rank = graph.ranks[j];
        if (source_rank < 0 || target_rank <= source_rank || target_rank - source_rank != 1 ||
            event[i].layer.volume != 8 || event[j].layer.volume != 8 || event[i].layer == event[j].layer) {
            throw std::runtime_error("invalid edge transition");
        }
        ++degree[i];
        ++degree[j];
    }
    for (std::size_t i = 0; i < event.size(); ++i) {
        if (graph.ranks[i] < 0) continue;
        ++stats.nodes;
        stats.isolated += degree[i] == 0;
        stats.max_degree = std::max(stats.max_degree, degree[i]);
    }
    return stats;
}
}
